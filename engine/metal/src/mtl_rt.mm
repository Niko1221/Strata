// metal/src/mtl_rt.mm - see mtl_rt.h.  Built with ARC (-fobjc-arc).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mtl_rt.h"
#include "resource_path.h"

#include <dlfcn.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#if defined(STRATA_DS4_RUNTIME)
#include <execinfo.h>
#include <algorithm>
#include <deque>
#include <mach/mach_time.h>
#include <map>
#include <string>
#include <unordered_map>
#endif
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

namespace mtl {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "mtl: cannot read %s\n", path.c_str());
        std::exit(2);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

#if defined(STRATA_DS4_RUNTIME)
extern "C" void* ds4_gpu_residency_set() __attribute__((weak_import));
#endif
struct Context::Impl {
#if defined(STRATA_DS4_RUNTIME)
    id<MTLCommandBuffer> cb_def = nil;   // the open command buffer single dispatches accumulate in
    id<MTLComputeCommandEncoder> enc_def = nil;
    int def_n = 0;
    std::string def_names, inflight_names;   // (DS4_ERRINFO) the kernels of the open / the committed command buffer
    id<MTLSharedEvent> qev = nil;          // consecutive deferred buffers are chained through it (untracked buffers: the queue alone does not order them)
    uint64_t qev_v = 0;
    id<MTLCommandBuffer> inflight = nil;   // the last committed-but-not-waited deferred buffer (the queue runs them in order)
    std::vector<void*> graveyard;   // buffers freed while the deferred command buffer still references them (it holds none)
    std::recursive_mutex mu;   // helper threads (the stager, the expert cache) flush too: one writer on the open encoder
#endif
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLCommandQueue> q2 = nil;   // run_graph_async's queue
    std::vector<id<MTLLibrary>> libs;
    struct LibArch {
        id<MTLBinaryArchive> arch = nil;
        std::string path;
        bool dirty = false;
    };
    std::vector<LibArch> archs;
    std::mutex arch_mu;
    uint64_t arch_hits = 0, arch_misses = 0;
    id<MTLSharedEvent> ev = nil;   // run_graph_seg's handshake timeline
    id<MTLBuffer> stage = nil;      // upload()'s staging buffer (Shared), two halves
    id<MTLCommandBuffer> stage_cb[2] = {nil, nil};   // the last blit that reads each half
    int stage_half = 0;
    uint64_t ev_v = 0;
    // #6078, the GPU keep-alive.  After about a second with no command buffer, macOS lets go of the process's GPU allocations, and the
    // next command buffer waits before it starts (M5 Ultra: 0.9-1.1 s between commit and GPUStartTime; M5 Max, Q2_0, a 21-token
    // follow-up: prompt 155 ms after a gap of 1 s or less, 440 ms after 2-4 s): an agent's turn after a tool call paid it in its
    // conversation park and its prompt read.  While no command buffer was committed for keepalive_ms, and for at most keepalive_win_s
    // after the last one, a one-thread kernel that names every buffer of the context (useResource) goes to the main queue every
    // keepalive_ms.  A residency set alone (requestResidency) did not hold the allocations, nor did a keep-alive that names no buffer
    // (#6078's own trials).  The cost: the allocations stay wired during that window, as during work; so it ends keepalive_win_s
    // after the last command buffer, and it pauses while macOS reports memory pressure (kern.memorystatus_vm_pressure_level above
    // normal), so wired memory is given back when the Mac needs it.  STRATA_METAL_KEEPALIVE_MS (default 250, 0 = off) and
    // STRATA_METAL_KEEPALIVE_WINDOW_S (default 120) set it.
    std::atomic<double> last_commit{0.0};
    std::atomic<bool> ka_stop{false};
    std::thread ka;
    std::mutex ka_mu;    // held across in-flight keepalive command buffer (acquired before all_mu)
    std::mutex all_mu;
    NSMutableArray<id<MTLBuffer>>* all = [NSMutableArray new];
    NSMutableArray<id<MTLBuffer>>* arena = [NSMutableArray new];
    id residency_set = nil;   // id<MTLResidencySet> when enable_residency_set() is opted in (macOS 15+)
    bool residency_dirty = false;
    static double up_s() { return (double) clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }
    void touch() { last_commit.store(up_s(), std::memory_order_relaxed); }
    void track(id<MTLBuffer> b) {
        if (b == nil) return;
        std::lock_guard<std::mutex> lk(all_mu);
        [all addObject:b];
        if (@available(macOS 15.0, *)) {
            if (residency_set != nil) {
                [(id<MTLResidencySet>)residency_set addAllocation:b];
                residency_dirty = true;
            }
        }
    }
    void untrack(id<MTLBuffer> b) {
        if (b == nil) return;
        std::lock_guard<std::mutex> lk(all_mu);
        [all removeObjectIdenticalTo:b];
        if (@available(macOS 15.0, *)) {
            if (residency_set != nil) {
                [(id<MTLResidencySet>)residency_set removeAllocation:b];
                residency_dirty = true;
            }
        }
    }
    void commit_residency_if_dirty() {
        if (@available(macOS 15.0, *)) {
            if (residency_set == nil) return;
            std::lock_guard<std::mutex> lk(all_mu);
            if (residency_dirty) {
                [(id<MTLResidencySet>)residency_set commit];
                residency_dirty = false;
            }
        }
    }
    static bool under_pressure() {
        int lvl = 0;
        size_t len = sizeof lvl;
        return sysctlbyname("kern.memorystatus_vm_pressure_level", &lvl, &len, nullptr, 0) == 0 && lvl > 1;
    }
    void start_keepalive() {
        const char* e = std::getenv("STRATA_METAL_KEEPALIVE_MS");
        const double ms = e && *e ? std::atof(e) : 250.0;
        if (!(ms > 0)) return;
        const char* w = std::getenv("STRATA_METAL_KEEPALIVE_WINDOW_S");
        const double win = w && *w ? std::atof(w) : 120.0;
        if (!(win > 0)) return;
        NSError* err = nil;
        id<MTLLibrary> l = [dev newLibraryWithSource:@"kernel void strata_keepalive(device uint* b [[buffer(0)]]) { b[0] += 1u; }"
                                             options:nil error:&err];
        id<MTLFunction> f = l ? [l newFunctionWithName:@"strata_keepalive"] : nil;
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
        id<MTLBuffer> one = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (p == nil || one == nil) {
            std::fprintf(stderr, "mtl: the GPU keep-alive kernel did not build; keep-alive off\n");
            return;
        }
        id<MTLCommandQueue> qq = q;
        ka = std::thread([this, ms, win, p, one, qq] {
            while (!ka_stop.load()) {
                std::this_thread::sleep_for(std::chrono::microseconds((long long) (ms * 1000)));
                if (ka_stop.load()) break;
                const double idle = up_s() - last_commit.load(std::memory_order_relaxed);
                if (idle * 1000.0 < ms || idle > win || under_pressure()) continue;
                @autoreleasepool {
                    std::lock_guard<std::mutex> lk_ka(ka_mu);
                    if (ka_stop.load()) break;
                    // a retained command buffer: a buffer freed while it is in flight stays alive until it completes
                    id<MTLCommandBuffer> cb = [qq commandBuffer];
                    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                    [en setComputePipelineState:p];
                    [en setBuffer:one offset:0 atIndex:0];
                    {
                        std::lock_guard<std::mutex> lk(all_mu);
                        for (id<MTLBuffer> x in all) [en useResource:x usage:MTLResourceUsageRead];
                    }
                    [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    [en endEncoding];
                    [cb commit];   // (not a real command buffer: last_commit is not moved)
                    [cb waitUntilCompleted];
                }
            }
        });
        std::fprintf(stderr, "mtl: GPU keep-alive every %.0f ms for %.0f s after the last command buffer (#6078; "
                     "STRATA_METAL_KEEPALIVE_MS=0 turns it off)\n", ms, win);
    }
    MTLSharedEventListener* ev_listener = nil;   // for STRATA_METAL_SEG_WAIT=event (created on first use)
};

static inline id<MTLBuffer> B(const Buffer& b) { return (__bridge id<MTLBuffer>)b.handle; }
// the MTLBuffer and offset that bind byte `off` of b (a chunked buffer: the chunk the offset selects)
static inline id<MTLBuffer> BO(const Buffer& b, size_t off, size_t& o) {
    if (!b.chunks) { o = off + b.bias; return b.twin ? (__bridge id<MTLBuffer>)b.twin : B(b); }   // (bias: a view onto part of a bigger allocation; 0 otherwise)
    if (b.starts) {
        size_t k = b.starts->size() - 1;
        while (k > 0 && (*b.starts)[k] > off) --k;
        o = off - (*b.starts)[k];
        return (__bridge id<MTLBuffer>)(*b.chunks)[k];
    }
    const size_t k = std::min(off / b.stride, b.chunks->size() - 1);
    o = off - k * b.stride;
    return (__bridge id<MTLBuffer>)(*b.chunks)[k];
}
static inline id<MTLComputePipelineState> P(const Pipeline* p) { return (__bridge id<MTLComputePipelineState>)p->handle; }
static std::string g_device_name = "unknown GPU";

#if defined(STRATA_DS4_RUNTIME)

// ---- DS4_TIMELINE=1: every deferred dispatch in its own encoder with start / end GPU timestamps.
static std::atomic<uint64_t> g_disp_count{0};
namespace {
struct Timeline {
    bool on = false;
    id<MTLCounterSet> tset = nil;
    std::vector<id<MTLCounterSampleBuffer>> bufs;
    size_t per = 0, cap = 0, n = 0;
    long after = 0;
    std::vector<std::string> names;
    uint64_t cpu0 = 0, gpu0 = 0;
    bool reg = false;
    bool gate = true;
    bool att = false;
} g_tl;

id<MTLComputeCommandEncoder> tl_make_encoder(id<MTLDevice> dev, id<MTLCommandBuffer> cb, MTLDispatchType dt) {
    g_tl.att = false;
    if (!g_tl.on) return [cb computeCommandEncoderWithDispatchType:dt];
    if (g_tl.tset == nil) {
        for (id<MTLCounterSet> cs in dev.counterSets)
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) g_tl.tset = cs;
        if (g_tl.tset == nil) {
            std::fprintf(stderr, "mtl: DS4_TIMELINE: no timestamp counter set\n");
            g_tl.on = false;
            return [cb computeCommandEncoderWithDispatchType:dt];
        }
        for (size_t c = 4096; c >= 64 && g_tl.per == 0; c /= 2) {
            MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
            d.counterSet = g_tl.tset;
            d.storageMode = MTLStorageModeShared;
            d.sampleCount = c * 2;
            NSError* err = nil;
            id<MTLCounterSampleBuffer> b = [dev newCounterSampleBufferWithDescriptor:d error:&err];
            if (b != nil) {
                g_tl.per = c;
                g_tl.bufs.push_back(b);
            }
        }
        if (g_tl.per == 0) {
            std::fprintf(stderr, "mtl: DS4_TIMELINE: no counter sample buffer\n");
            g_tl.on = false;
            return [cb computeCommandEncoderWithDispatchType:dt];
        }
        g_tl.cap = g_tl.per * 120;
        MTLTimestamp c0 = 0, g0 = 0;
        [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
        g_tl.cpu0 = c0;
        g_tl.gpu0 = g0;
        g_tl.names.assign(g_tl.cap, std::string());
        g_tl.after = std::getenv("DS4_TL_AFTER") ? std::atol(std::getenv("DS4_TL_AFTER")) : 0;
        if (std::getenv("DS4_TL_DRAFT")) g_tl.gate = false;
    }
    if (!g_tl.gate || g_tl.n >= g_tl.cap || (long) g_disp_count.load() < g_tl.after) return [cb computeCommandEncoderWithDispatchType:dt];
    const size_t bi = g_tl.n / g_tl.per, si = g_tl.n % g_tl.per;
    if (bi >= g_tl.bufs.size()) {
        MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = g_tl.tset;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = g_tl.per * 2;
        NSError* err = nil;
        id<MTLCounterSampleBuffer> b = [dev newCounterSampleBufferWithDescriptor:d error:&err];
        if (b == nil) {
            g_tl.cap = g_tl.n;
            return [cb computeCommandEncoderWithDispatchType:dt];
        }
        g_tl.bufs.push_back(b);
    }
    MTLComputePassDescriptor* pd = [MTLComputePassDescriptor computePassDescriptor];
    pd.dispatchType = dt;
    pd.sampleBufferAttachments[0].sampleBuffer = g_tl.bufs[bi];
    pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * si;
    pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * si + 1;
    g_tl.att = true;
    return [cb computeCommandEncoderWithDescriptor:pd];
}

void tl_report(id<MTLDevice> dev) {
    if (!g_tl.on && g_tl.bufs.empty()) return;
    const size_t n = std::min(g_tl.n, g_tl.cap);
    if (n < 2) return;
    std::vector<MTLCounterResultTimestamp> tsv(2 * n);
    for (size_t b = 0; b * g_tl.per < n; ++b) {
        const size_t cnt = std::min(g_tl.per, n - b * g_tl.per);
        NSData* data = [g_tl.bufs[b] resolveCounterRange:NSMakeRange(0, 2 * cnt)];
        if (data == nil) { std::fprintf(stderr, "mtl: DS4_TIMELINE: resolve failed\n"); return; }
        std::memcpy(&tsv[2 * b * g_tl.per], [data bytes], 2 * cnt * sizeof(MTLCounterResultTimestamp));
    }
    const MTLCounterResultTimestamp* ts = tsv.data();
    MTLTimestamp c1 = 0, g1 = 0;
    [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    const double ns_per_gpu = (g1 > g_tl.gpu0) ? (double) (c1 - g_tl.cpu0) / (double) (g1 - g_tl.gpu0) : 1.0;
    std::fprintf(stderr, "timeline: cap %zu n %zu scale %.6f ns/tick first ts %llu %llu last %llu\n", g_tl.cap, g_tl.n, ns_per_gpu, (unsigned long long) ts[0].timestamp, (unsigned long long) ts[1].timestamp, (unsigned long long) ts[2 * n - 1].timestamp);
    size_t from = std::getenv("DS4_TL_FROM") ? (size_t) std::atoll(std::getenv("DS4_TL_FROM")) : 0;
    struct Acc { double busy = 0, gap = 0, gap_big = 0; size_t n = 0, n_big = 0; };
    std::map<std::string, Acc> acc;
    double t_first = 0, t_last = 0, total_busy = 0, total_gap = 0, total_big = 0;
    double prev_end = -1, ovl_us = 0;
    size_t used = 0, n_ovl = 0;
    for (size_t k = from; k < n; ++k) {
        if (g_tl.names[k].empty()) continue;
        const double st = (double) ts[2 * k].timestamp * ns_per_gpu * 1e-3, en = (double) ts[2 * k + 1].timestamp * ns_per_gpu * 1e-3;
        if (!(en >= st)) continue;
        if (prev_end < 0) t_first = st;
        Acc& a = acc[g_tl.names[k]];
        a.busy += en - st;
        ++a.n;
        total_busy += en - st;
        if (prev_end >= 0 && st < prev_end) { ++n_ovl; ovl_us += prev_end - st; }
        if (prev_end >= 0 && st >= prev_end) {
            const double gp = st - prev_end;
            a.gap += gp;
            total_gap += gp;
            if (gp > 300.0) { a.gap_big += gp; ++a.n_big; total_big += gp; }
        }
        prev_end = en;
        t_last = en;
        ++used;
    }
    std::vector<std::pair<double, std::string>> v;
    for (auto& kv : acc) v.emplace_back(kv.second.busy + kv.second.gap, kv.first);
    std::sort(v.begin(), v.end(), [](auto& x, auto& y) { return x.first > y.first; });
    std::fprintf(stderr, "timeline: %zu dispatches, wall %.1f ms, GPU busy %.1f ms, idle gaps %.1f ms (of it > 300 us: %.1f ms)\n", used,
                 (t_last - t_first) / 1000.0, total_busy / 1000.0, total_gap / 1000.0, total_big / 1000.0);
    std::fprintf(stderr, "timeline: %zu dispatches started before the previous one ended (%.1f ms overlapped)\n", n_ovl, ovl_us / 1000.0);
    std::fprintf(stderr, "timeline: kernel                          n   busy ms  us/disp   gap ms  gap/disp  big-gap ms (n)\n");
    for (size_t i = 0; i < v.size() && i < 40; ++i) {
        const Acc& a = acc[v[i].second];
        std::fprintf(stderr, "timeline: %-28s %6zu %9.1f %8.1f %8.1f %8.1f %10.1f (%zu)\n", v[i].second.c_str(), a.n, a.busy / 1000.0, a.busy / (double) a.n,
                     a.gap / 1000.0, a.gap / (double) a.n, a.gap_big / 1000.0, a.n_big);
    }
}
}  // namespace

extern "C" void ds4_timeline_gate(int open) { g_tl.gate = open != 0; }

namespace {
struct Busy {
    bool init = false, ok = false;
    id<MTLCommandQueue> q = nil;
    id<MTLComputePipelineState> ps = nil;
    id<MTLBuffer> flag = nil;
    id<MTLCommandBuffer> last = nil;
    bool running = false;
};
Busy g_busy;
}  // namespace

extern "C" void ds4_busy_begin() {
    static const bool off = std::getenv("DS4_BUSY") && std::string(std::getenv("DS4_BUSY")) == "0";
    if (off) return;
    @autoreleasepool {
        if (!g_busy.init) {
            g_busy.init = true;
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            static const char* kSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void busy_spin(device volatile atomic_uint* flag [[buffer(0)]], constant uint& cap [[buffer(1)]], uint t [[thread_position_in_grid]]) {
    uint x = t;
    float f = (float) t * 1e-9f;
    for (uint i = 0; i < cap; ++i) {
        for (uint j = 0; j < 64; ++j) x = x * 1664525u + 1013904223u;
        for (uint j = 0; j < 16; ++j) f = fma(f, 1.0000001f, 1e-7f);
        x ^= as_type<uint>(f);
        if (atomic_load_explicit(flag, memory_order_relaxed) != 0u) break;
    }
    if (x == 0xdeadbeefu) atomic_store_explicit(flag, 2u, memory_order_relaxed);
}
)MSL";
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:nil error:&err];
            if (lib) g_busy.ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"busy_spin"] error:&err];
            if (g_busy.ps) {
                g_busy.q = [dev newCommandQueue];
                g_busy.flag = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
                g_busy.ok = true;
            }
        }
        if (!g_busy.ok || g_busy.running) return;
        g_busy.running = true;
        if (g_busy.last != nil) [g_busy.last waitUntilCompleted];
        *(volatile uint32_t*) [g_busy.flag contents] = 0;
        uint32_t cap = std::getenv("DS4_BUSY_CAP") ? (uint32_t) std::atoi(std::getenv("DS4_BUSY_CAP")) : 20000u;
        static const uint32_t width = std::getenv("DS4_BUSY_W") ? (uint32_t) std::max(1, std::atoi(std::getenv("DS4_BUSY_W"))) : 1u;
        id<MTLCommandBuffer> cb = [g_busy.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_busy.ps];
        [enc setBuffer:g_busy.flag offset:0 atIndex:0];
        [enc setBytes:&cap length:4 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(256 * width, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        g_busy.last = cb;
    }
}
extern "C" void ds4_busy_end() {
    if (!g_busy.ok || g_busy.last == nil || !g_busy.running) return;
    *(volatile uint32_t*) [g_busy.flag contents] = 1;
    g_busy.running = false;
}

#endif

Context::Context() : impl_(new Impl) {
    impl_->dev = MTLCreateSystemDefaultDevice();
#if defined(STRATA_DS4_RUNTIME)
    if (std::getenv("DS4_TIMELINE") && !g_tl.reg) {
        g_tl.on = true;
        g_tl.reg = true;
        static id<MTLDevice> tl_dev = impl_->dev;
        std::atexit([] { tl_report(tl_dev); });
    }
#endif
    if (!impl_->dev) {
        std::fprintf(stderr, "mtl: no Metal device\n");
        std::exit(2);
    }
    impl_->q = [impl_->dev newCommandQueue];
#if defined(STRATA_DS4_RUNTIME)
    if (ds4_gpu_residency_set && !std::getenv("DS4_NO_RESIDENCY")) {
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)ds4_gpu_residency_set();
        if (rs) [impl_->q addResidencySet:rs];
    }
#else
    impl_->touch();
    impl_->start_keepalive();
#endif
#if defined(STRATA_DS4_RUNTIME)
    ggml_common_path = strata_metal::resource("STRATA_QUANT_COMMON", "strata-quant-common.h", STRATA_GGML_COMMON_DEFAULT);
#else
    // env, then <exe dir>/metal/ (a component package), then the compiled-in source-tree path
    ggml_common_path = strata_metal::resource2("STRATA_GGML_COMMON", "strata-quant-common.h", "ggml-common.h", STRATA_GGML_COMMON_DEFAULT);
#endif
    kernel_dir = strata_metal::resource("STRATA_METAL_KERNELS", "kernels", STRATA_METAL_KERNELS_DEFAULT);
}

// ~Context is defined after the GPU filler, which it has to stop first (see set_seg_fill).

std::string Context::device_name() const { return [[impl_->dev name] UTF8String]; }
bool Context::has_family_apple(int n) const {
    return [impl_->dev supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1 + (n - 1))];
}
bool Context::supports_metal4() const {
    if (@available(macOS 26.0, *)) return [impl_->dev supportsFamily:MTLGPUFamilyMetal4];
    return false;
}
int Context::gpu_core_count() const {
    // Query AGXAccelerator "gpu-core-count" via dlopen(IOKit) to avoid adding an IOKit link dependency.
    void* iok = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY | RTLD_LOCAL);
    if (!iok) return 0;
    using MatchFn = CFMutableDictionaryRef (*)(const char*);
    using GetSvcFn = uint32_t (*)(uint32_t, CFDictionaryRef);
    using PropFn = CFTypeRef (*)(uint32_t, CFStringRef, CFAllocatorRef, uint32_t);
    using RelFn = int (*)(uint32_t);
    auto fn_match = (MatchFn)dlsym(iok, "IOServiceMatching");
    auto fn_get = (GetSvcFn)dlsym(iok, "IOServiceGetMatchingService");
    auto fn_prop = (PropFn)dlsym(iok, "IORegistryEntryCreateCFProperty");
    auto fn_rel = (RelFn)dlsym(iok, "IOObjectRelease");
    int cores = 0;
    if (fn_match && fn_get && fn_prop && fn_rel) {
        CFMutableDictionaryRef dict = fn_match("AGXAccelerator");
        if (dict) {
            uint32_t svc = fn_get(0, dict);   // kIOMainPortDefault == 0
            if (svc) {
                CFTypeRef prop = fn_prop(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
                if (prop) {
                    if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
                        int32_t v = 0;
                        if (CFNumberGetValue((CFNumberRef)prop, kCFNumberSInt32Type, &v) && v > 0) cores = (int)v;
                    }
                    CFRelease(prop);
                }
                fn_rel(svc);
            }
        }
    }
    dlclose(iok);
    return cores;
}
uint64_t Context::physical_memory_bytes() const {
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) return mem;
    return [NSProcessInfo processInfo].physicalMemory;
}
void Context::enable_residency_set() {
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(impl_->all_mu);
        if (impl_->residency_set != nil) return;
        MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = std::max<NSUInteger>(256, impl_->all.count + 128);
        NSError* err = nil;
        id<MTLResidencySet> rs = [impl_->dev newResidencySetWithDescriptor:desc error:&err];
        if (!rs) return;
        for (id<MTLBuffer> b in impl_->all) [rs addAllocation:b];
        [rs commit];
        [rs requestResidency];
        [impl_->q addResidencySet:rs];
        impl_->residency_set = rs;
        impl_->residency_dirty = false;
    }
}
Buffer Context::alloc_untracked(size_t bytes) {
    Buffer r;
    @autoreleasepool {
        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = [impl_->dev newBufferWithLength:bytes options:opts];
        if (!b) {
            std::fprintf(stderr, "mtl: alloc_untracked %zu failed\n", bytes);
            std::exit(4);
        }
        std::memset([b contents], 0, bytes);
#if !defined(STRATA_DS4_RUNTIME)
        impl_->track(b);
#endif
        r.handle = (__bridge_retained void*)b;
        r.ptr = [b contents];
    }
    allocated_ += bytes;
    r.bytes = bytes;
    return r;
}
uint64_t Context::recommended_working_set() const { return [impl_->dev recommendedMaxWorkingSetSize]; }
uint64_t Context::max_buffer_length() const { return [impl_->dev maxBufferLength]; }

// See mtl_rt.h: the switches a deterministic engine must not inherit.
const char* deterministic_env_violation() {
    if (const char* m = std::getenv("STRATA_METAL_MATH"))
        if (std::string(m) == "fast") return "STRATA_METAL_MATH=fast";
    if (const char* v = std::getenv("STRATA_METAL_F16"); v != nullptr && v[0] == '1' && v[1] == '\0') return "STRATA_METAL_F16";
    if (std::getenv("STRATA_METAL_SKIP")) return "STRATA_METAL_SKIP";
    if (std::getenv("STRATA_METAL_GEMV_NR")) return "STRATA_METAL_GEMV_NR";
    return nullptr;
}

void Context::lock_safe_math() {
    if (const char* bad = deterministic_env_violation()) {
        std::fprintf(stderr, "ERR mtl: %s is set, and this engine requires safe math and f32 activations "
                             "(ADR 0001 §2); refusing to run instead of changing the numerics silently\n", bad);
        std::exit(3);
    }
    safe_math_locked_ = true;
}

int Context::compile(const std::vector<std::string>& files, const std::string& prelude, bool fast_math) {
    std::string why;
    const int id = compile_try(files, prelude, fast_math, &why);
    if (id < 0) {
        std::fprintf(stderr, "mtl: compile failed (%s, macOS %s; %s):\n%s\n", [[impl_->dev name] UTF8String],
                     [[[NSProcessInfo processInfo] operatingSystemVersionString] UTF8String],
                     files.empty() ? "?" : files.back().c_str(), why.c_str());
        std::exit(3);
    }
    return id;
}

// The same, and a failure is returned (-1, the compiler's message in *why) instead of ending the process: for a library that has a fallback.
int Context::compile_try(const std::vector<std::string>& files, const std::string& prelude, bool fast_math, std::string* why) {
    std::string src = prelude + "\n#include <metal_stdlib>\nusing namespace metal;\n";
#if defined(STRATA_DS4_RUNTIME)
    if (!ggml_common_path.empty() && prelude.find("NO_QUANT_COMMON") == std::string::npos) {
#else
    if (!ggml_common_path.empty() && prelude.find("NO_GGML_COMMON") == std::string::npos && prelude.find("NO_QUANT_COMMON") == std::string::npos) {
#endif
        src += "#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n";
        src += read_file(ggml_common_path);
        src += "\n";
    }
    for (const auto& f : files) {
        std::string p = (f.size() && f[0] == '/') ? f : kernel_dir + "/" + f;
        src += "#line 1 \"" + f + "\"\n" + read_file(p) + "\n";
    }
    if (const char* e = std::getenv("STRATA_METAL_EMULATE_PRE26"); e && std::atoi(e) != 0 && src.find("MetalPerformancePrimitives/") != std::string::npos) {
        // test hook: a Mac below macOS 26 has no MetalPerformancePrimitives header; a library that includes it does not build there (test_mac_pre26_metal_env)
        if (why) *why = "emulated macOS below 26: <MetalPerformancePrimitives/MetalPerformancePrimitives.h> is not available (STRATA_METAL_EMULATE_PRE26)";
        return -1;
    }
    if (const char* dump = std::getenv("STRATA_METAL_MSL_DUMP")) {   // research: the full text of every library, as the compiler gets it
        static int ndump = 0;
        char name[32];
        std::snprintf(name, sizeof name, "/%03d.msl", ndump++);
        if (std::FILE* f = std::fopen((std::string(dump) + name).c_str(), "wb")) {
            std::fwrite(src.data(), 1, src.size(), f);
            std::fclose(f);
        }
        if (std::FILE* f = std::fopen((std::string(dump) + "/index.txt").c_str(), "ab")) {
            std::fprintf(f, "%s:", name + 1);
            for (const auto& fl : files) std::fprintf(f, " %s", fl.c_str());
            std::fprintf(f, "\n");
            std::fclose(f);
        }
    }
    MTLCompileOptions* o = [MTLCompileOptions new];
    // Safe math by default: no reassociation, so every token of a window is bitwise what a one-token call gives
    // (the kernels write their contractions as explicit fma).
    fast_math = false;
    if (const char* m = std::getenv("STRATA_METAL_MATH")) fast_math = std::string(m) == "fast";
    if (safe_math_locked_) {
        // Re-checked at every compile, not only at lock(): a caller that locks safe math must never get a fast-math
        // library, and the switch is an error rather than a downgrade.
        if (const char* bad = deterministic_env_violation()) {
            std::fprintf(stderr, "ERR mtl: %s is set and this context locked safe math (ADR 0001 §2)\n", bad);
            std::exit(3);
        }
        fast_math = false;
    }
    if (@available(macOS 15.0, *)) {
        o.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
    } else {
        o.fastMathEnabled = fast_math;
    }
    NSError* err = nil;
    id<MTLLibrary> lib = [impl_->dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&err];
    if (!lib) {
        if (why) *why = err ? [[err localizedDescription] UTF8String] : "unknown";
        return -1;
    }
    impl_->libs.push_back(lib);
    Context::Impl::LibArch la;
    const char* aenv = std::getenv("STRATA_METAL_ARCHIVE");
    const bool arch_on = !(aenv && std::string(aenv) == "0");
    if (arch_on) {
        std::string dir;
        if (const char* d = std::getenv("STRATA_METAL_ARCHIVE_DIR"); d && *d) dir = d;
        else if (const char* h = std::getenv("HOME"); h && *h) dir = std::string(h) + "/.cache/strata-metal";
        if (!dir.empty()) {
            [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:dir.c_str()]
                                      withIntermediateDirectories:YES
                                                       attributes:nil
                                                            error:nil];
            char osv[64] = {};
            size_t osl = sizeof(osv) - 1;
            (void) sysctlbyname("kern.osversion", osv, &osl, nullptr, 0);
            std::string key = std::string([[impl_->dev name] UTF8String]) + "|" + osv + "|" + (fast_math ? "fast|" : "safe|");
            uint64_t h = 14695981039346656037ull;
            for (unsigned char c : key) { h ^= c; h *= 1099511628211ull; }
            for (unsigned char c : src) { h ^= c; h *= 1099511628211ull; }
            char hex[32];
            std::snprintf(hex, sizeof(hex), "%016llx.metallib", (unsigned long long) h);
            la.path = dir + "/" + hex;
            MTLBinaryArchiveDescriptor* ad = [MTLBinaryArchiveDescriptor new];
            NSString* ns_path = [NSString stringWithUTF8String:la.path.c_str()];
            if ([[NSFileManager defaultManager] fileExistsAtPath:ns_path]) ad.url = [NSURL fileURLWithPath:ns_path];
            NSError* aerr = nil;
            la.arch = [impl_->dev newBinaryArchiveWithDescriptor:ad error:&aerr];
            if (!la.arch && ad.url != nil) {
                ad.url = nil;
                la.arch = [impl_->dev newBinaryArchiveWithDescriptor:ad error:&aerr];
            }
        }
    }
    impl_->archs.push_back(std::move(la));
    return (int)impl_->libs.size() - 1;
}

#if defined(STRATA_DS4_RUNTIME)

// ---- the keep-alive spin (see mtl_rt.h)
static std::atomic<int64_t> g_last_act_ns{0};
static inline int64_t ka_now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::atomic<bool> g_ka_on{false};

void Context::start_keepalive() {
    if (!std::getenv("DS4_KEEPALIVE") || g_ka_on.exchange(true)) return;   // (measured slower in the decode loop)
    id<MTLDevice> dev = impl_->dev;
    std::thread([dev]() {
        @autoreleasepool {
            static const char* kSpin = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void ka_spin(device atomic_uint* c [[buffer(0)]], constant uint& n [[buffer(1)]], uint t [[thread_position_in_grid]]) {
    uint x = t;
    for (uint i = 0; i < n; ++i) x = x * 1664525u + 1013904223u;
    if (x == 0xdeadbeefu) atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);
}
)MSL";
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSpin] options:nil error:&err];
            if (!lib) return;
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ka_spin"] error:&err];
            if (!ps) return;
            id<MTLCommandQueue> q = [dev newCommandQueue];
            id<MTLBuffer> cbuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            uint32_t iters = std::getenv("DS4_KEEPALIVE_ITERS") ? (uint32_t) std::atoi(std::getenv("DS4_KEEPALIVE_ITERS")) : 20000u;
            for (;;) {
                if (ka_now_ns() - g_last_act_ns.load(std::memory_order_relaxed) > 50000000LL) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    continue;
                }
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps];
                    [enc setBuffer:cbuf offset:0 atIndex:0];
                    [enc setBytes:&iters length:4 atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
            }
        }
    }).detach();
}


// ---- zero-copy weights (see mtl_rt.h)
namespace {
struct ZcBuf { size_t len; void* handle; uint64_t addr; };
std::map<uintptr_t, ZcBuf> g_zc;
std::mutex g_zc_mu;
}  // namespace

uint64_t Context::zc_map(const void* p, size_t bytes) {
    const size_t pg = 16384;
    const uintptr_t lo = (uintptr_t) p & ~(uintptr_t) (pg - 1);
    const uintptr_t hi = ((uintptr_t) p + bytes + pg - 1) & ~(uintptr_t) (pg - 1);
    std::lock_guard<std::mutex> lk(g_zc_mu);
    auto it = g_zc.upper_bound(lo);
    if (it != g_zc.begin()) {
        --it;
        if (it->first <= lo && hi <= it->first + it->second.len) return it->second.addr + ((uintptr_t) p - it->first);
    }
    static const size_t cap = std::getenv("DS4_ZC_MAX") ? (size_t) std::atoll(std::getenv("DS4_ZC_MAX")) : 9000;
    if (g_zc.size() >= cap) return 0;
    id<MTLBuffer> b = [impl_->dev newBufferWithBytesNoCopy:(void*) lo length:hi - lo options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) return 0;
    if (ds4_gpu_residency_set) {
        id<MTLResidencySet> rs = (__bridge id<MTLResidencySet>)ds4_gpu_residency_set();
        if (rs) {
            [rs addAllocation:b];
            [rs commit];
        }
    }
    ZcBuf z{hi - lo, (__bridge_retained void*) b, (uint64_t) [b gpuAddress]};
    g_zc[lo] = z;
    return z.addr + ((uintptr_t) p - lo);
}
size_t Context::zc_count() const { std::lock_guard<std::mutex> lk(g_zc_mu); return g_zc.size(); }

#endif
Pipeline Context::pipeline(int lib, const std::string& fn, const Constants& c) {
#if defined(STRATA_DS4_RUNTIME)
    // (cached: the host helpers ask for the same pipeline a dispatch at a time; newComputePipelineState costs ~0.3 ms and
    // [MTLDevice name] reads the preferences - the prompt path's expert copies (3 a streamed expert) spent seconds there)
    static std::mutex cache_mu;
    static std::map<std::string, Pipeline> cache;
    std::string key = std::to_string(lib) + "|" + fn;
    for (const auto& v : c.vals) key += "|" + std::to_string(v.index) + ":" + std::to_string(v.type) + ":" + std::to_string(v.v);
    key += "|" + std::to_string((uintptr_t) this);
    {
        std::lock_guard<std::mutex> lk(cache_mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }
    Pipeline made = pipeline_uncached(lib, fn, c);
    {
        std::lock_guard<std::mutex> lk(cache_mu);
        cache[key] = made;
    }
    return made;
}

Pipeline Context::pipeline_uncached(int lib, const std::string& fn, const Constants& c) {
#endif
    NSError* err = nil;
    id<MTLFunction> f;
    NSString* name = [NSString stringWithUTF8String:fn.c_str()];
    if (c.vals.empty()) {
        f = [impl_->libs[lib] newFunctionWithName:name];
        // a function with (optional) function constants needs a specialization even when none is set
        if (f && f.functionConstantsDictionary.count > 0)
            f = [impl_->libs[lib] newFunctionWithName:name constantValues:[MTLFunctionConstantValues new] error:&err];
    } else {
        MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
        for (const auto& v : c.vals) {
            int32_t iv = (int32_t)v.v;
            bool bv = v.v != 0;
            uint32_t uv = v.v;
            switch (v.type) {
                case 0: [cv setConstantValue:&iv type:MTLDataTypeInt atIndex:v.index]; break;
                case 1: [cv setConstantValue:&bv type:MTLDataTypeBool atIndex:v.index]; break;
                default: [cv setConstantValue:&uv type:MTLDataTypeUInt atIndex:v.index]; break;
            }
        }
        f = [impl_->libs[lib] newFunctionWithName:name constantValues:cv error:&err];
    }
    if (!f) {
        std::fprintf(stderr, "mtl: no function %s %s\n", fn.c_str(), err ? [[err localizedDescription] UTF8String] : "");
        std::exit(3);
    }
    MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
    d.computeFunction = f;
    d.supportIndirectCommandBuffers = YES;
    id<MTLComputePipelineState> ps = nil;
    if ((size_t) lib < impl_->archs.size() && impl_->archs[lib].arch != nil) {
        d.binaryArchives = @[impl_->archs[lib].arch];
        NSError* merr = nil;
        ps = [impl_->dev newComputePipelineStateWithDescriptor:d
                                                       options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                    reflection:nil
                                                         error:&merr];
        if (ps != nil) {
            std::lock_guard<std::mutex> lk(impl_->arch_mu);
            ++impl_->arch_hits;
        }
    }
    if (!ps) {
        ps = [impl_->dev newComputePipelineStateWithDescriptor:d
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&err];
        if (ps != nil && (size_t) lib < impl_->archs.size() && impl_->archs[lib].arch != nil) {
            std::lock_guard<std::mutex> lk(impl_->arch_mu);
            NSError* aerr = nil;
            if ([impl_->archs[lib].arch addComputePipelineFunctionsWithDescriptor:d error:&aerr])
                impl_->archs[lib].dirty = true;
            ++impl_->arch_misses;
        }
    }
    if (!ps) {
        std::fprintf(stderr, "mtl: pipeline %s: %s\n", fn.c_str(), [[err localizedDescription] UTF8String]);
        std::exit(3);
    }
    Pipeline p;
    p.handle = (__bridge_retained void*)ps;
    p.max_threads = (int)ps.maxTotalThreadsPerThreadgroup;
    if (const char* cap = std::getenv("STRATA_METAL_MAX_THREADS_CAP")) {   // test hook, see require_fit
        const int lim = std::atoi(cap);
        if (lim > 0 && lim < p.max_threads) p.max_threads = lim;
    }
    p.simd_width = (int)ps.threadExecutionWidth;
    p.static_tg_mem = (int)ps.staticThreadgroupMemoryLength;
    p.name = fn;
    if (!c.vals.empty()) {
        p.name += "{";
        for (size_t i = 0; i < c.vals.size(); ++i)
            p.name += (i ? "," : "") + std::to_string(c.vals[i].index) + "=" + std::to_string((int)c.vals[i].v);
        p.name += "}";
    }
#if defined(STRATA_DS4_RUNTIME)
    if (g_device_name == "unknown GPU") g_device_name = [[impl_->dev name] UTF8String];
#else
    g_device_name = [[impl_->dev name] UTF8String];
#endif
    return p;
}

void require_fit(const Pipeline& p, uint32_t threads, const char* where) {
    if (threads == 0 || (int64_t)threads <= (int64_t)p.max_threads) return;
    std::fprintf(stderr,
                 "strata metal: the kernel %s can run at most %d threads per threadgroup on this GPU (%s), but the %s asks "
                 "for %u.\nMetal skips such a dispatch without any error, so every answer would be wrong; stopping here "
                 "instead.  Please report this (the GPU, macOS version and this line) at "
                 "https://github.com/Niko1221/Strata/issues .  (#2323)\n",
                 p.name.empty() ? "?" : p.name.c_str(), p.max_threads, g_device_name.c_str(), where, threads);
    std::fflush(stderr);
    std::exit(6);
}

Buffer Context::alloc(size_t bytes) {
    // Metal returns the new buffer with one more reference parked in the calling thread's autorelease pool.  The engine's host
    // threads have no pool (only Context::run opens one), so without the pool below that reference is never given back: every
    // buffer made here would live for the rest of the process, free() or not.
    Buffer r;
    @autoreleasepool {
        id<MTLBuffer> b = [impl_->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) {
            std::fprintf(stderr, "mtl: alloc %zu failed\n", bytes);
            std::exit(4);
        }
        std::memset([b contents], 0, bytes);
#if !defined(STRATA_DS4_RUNTIME)
        impl_->track(b);
#endif
        r.handle = (__bridge_retained void*)b;
        r.ptr = [b contents];
    }
    allocated_ += bytes;
    r.bytes = bytes;
    return r;
}

// buffers the kernels reach only through an address table: every encoder marks them used, or their pages are not
// resident for the GPU (a queue residency set instead halved decode at a 30 GB arena)
static inline void mark_arena(NSMutableArray* arena, id<MTLComputeCommandEncoder> enc) {
    for (id<MTLBuffer> x in arena) [enc useResource:x usage:MTLResourceUsageRead];
}

uint64_t Context::gpu_address(const Buffer& b) const { return B(b).gpuAddress + b.bias; }
uint64_t Context::gpu_address(const Buffer& b, size_t offset) const {
    if (b.chunks && !b.chunks->empty()) {
        if (b.starts && !b.starts->empty()) {
            size_t k = 0;
            while (k + 1 < b.starts->size() && (*b.starts)[k + 1] <= offset) ++k;
            return [(__bridge id<MTLBuffer>)(*b.chunks)[k] gpuAddress] + (offset - (*b.starts)[k]);
        }
        const size_t k = b.stride > 0 ? std::min(offset / b.stride, b.chunks->size() - 1) : 0;
        return [(__bridge id<MTLBuffer>)(*b.chunks)[k] gpuAddress] + (offset - k * b.stride);
    }
    return B(b).gpuAddress + b.bias + offset;
}
void Context::keep_resident(const Buffer& b, bool on) {
    if (b.chunks && !b.chunks->empty()) {
        for (void* h : *b.chunks) {
            id<MTLBuffer> mb = (__bridge id<MTLBuffer>) h;
            if (on) [impl_->arena addObject:mb];
            else [impl_->arena removeObject:mb];
        }
        return;
    }
    if (on) [impl_->arena addObject:B(b)];
    else [impl_->arena removeObject:B(b)];
}

bool Context::set_volatile(const Buffer& b, bool v) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>) b.handle;
    return [buf setPurgeableState:v ? MTLPurgeableStateVolatile : MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty;
}

bool Context::emptied(const Buffer& b) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>) b.handle;
    return [buf setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty;
}
Buffer Context::wrap_map(void* p, size_t bytes) {
    Buffer r;
    @autoreleasepool {   // (see alloc: the engine's host threads have no pool of their own)
        id<MTLBuffer> b = [impl_->dev newBufferWithBytesNoCopy:p length:bytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!b) {
            std::fprintf(stderr, "mtl: wrap_map %zu failed\n", bytes);
            std::exit(4);
        }
        r.handle = (__bridge_retained void*)b;
    }
    r.ptr = p;
    r.bytes = bytes;
    return r;
}

Buffer Context::wrap(void* p, size_t bytes, size_t max_span) {
    const size_t pg = 16384;
    size_t maxlen = [impl_->dev maxBufferLength] / pg * pg;
    if (const char* ov = std::getenv("STRATA_METAL_TEST_MAXBUF_MB"); ov && *ov) {
        const size_t lim = (size_t) std::strtoull(ov, nullptr, 10) * (1024ull * 1024ull) / pg * pg;
        if (lim >= pg && lim < maxlen) maxlen = lim;
    }
    if (bytes <= maxlen || std::getenv("STRATA_METAL_WRAP_SPLIT") && std::string(std::getenv("STRATA_METAL_WRAP_SPLIT")) == "0")
        return wrap(p, bytes);
    const size_t span = (max_span + pg - 1) / pg * pg;
    if (span >= maxlen / 2) {
        std::fprintf(stderr, "mtl: wrap %zu: a tensor of %zu bytes does not fit the chunks\n", bytes, max_span);
        std::exit(4);
    }
    Buffer r;
    r.chunks = std::make_shared<std::vector<void*>>();
    r.stride = maxlen - span;
    for (size_t base = 0; base < bytes; base += r.stride) {
        const size_t len = std::min(maxlen, (bytes - base + pg - 1) / pg * pg);
        @autoreleasepool {   // as in alloc()
            id<MTLBuffer> b = [impl_->dev newBufferWithBytesNoCopy:(uint8_t*) p + base length:len
                                                            options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) {
                std::fprintf(stderr, "mtl: wrap chunk %zu+%zu failed\n", base, len);
                std::exit(4);
            }
            impl_->track(b);
            r.chunks->push_back((__bridge_retained void*)b);
        }
        if (base + len >= bytes) break;
    }
    allocated_ += bytes;
    r.handle = (*r.chunks)[0];
    r.ptr = p;
    r.bytes = bytes;
    std::fprintf(stderr, "mtl: wrapped %.2f GB as %zu overlapping buffers (maxBufferLength %.2f GB, overlap %.2f GB)\n",
                 bytes / 1e9, r.chunks->size(), maxlen / 1e9, span / 1e9);
    return r;
}

Buffer Context::wrap_ranges(void* p, const std::vector<std::pair<size_t, size_t>>& ranges) {
    Buffer r;
    r.chunks = std::make_shared<std::vector<void*>>();
    r.starts = std::make_shared<std::vector<size_t>>();
    size_t total = 0;
    for (const auto& rg : ranges) {
        @autoreleasepool {   // as in alloc()
            id<MTLBuffer> b = [impl_->dev newBufferWithBytesNoCopy:(uint8_t*) p + rg.first length:rg.second - rg.first
                                                            options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) {
                std::fprintf(stderr, "mtl: wrap range %zu+%zu failed\n", rg.first, rg.second - rg.first);
                std::exit(4);
            }
            impl_->track(b);   // (the #6078 keep-alive names it like every other buffer of the context)
            r.chunks->push_back((__bridge_retained void*)b);
        }
        r.starts->push_back(rg.first);
        total += rg.second - rg.first;
    }
    allocated_ += total;
    r.handle = (*r.chunks)[0];
    r.ptr = p;
    r.bytes = ranges.back().second;
    std::fprintf(stderr, "mtl: wrapped %.2f GB as %zu separate ranges (of %.2f GB)\n", total / 1e9, ranges.size(), r.bytes / 1e9);
    return r;
}

#if defined(STRATA_DS4_RUNTIME)
extern "C" void* ds4_gpu_buffer_for_cpu(const void* cpu, size_t bytes, size_t* off) __attribute__((weak_import));
extern "C" size_t ds4_gpu_alloc_remaining(const void* cpu) __attribute__((weak_import));
#endif
Buffer Context::wrap(void* p, size_t bytes) {
#if defined(STRATA_DS4_RUNTIME)
    if (ds4_gpu_buffer_for_cpu && !std::getenv("DS4_WRAP_COPY")) {
        size_t off = 0;
        if (void* mb = ds4_gpu_buffer_for_cpu(p, bytes, &off)) {
            Buffer r;
            r.handle = (__bridge_retained void*)((__bridge id<MTLBuffer>)mb);
            r.ptr = p;
            r.bytes = bytes;
            r.bias = off;
            return r;
        }
    }
    if (std::getenv("DS4_WRAP_LOG"))
        std::fprintf(stderr, "mtl: wrap FALLBACK p=%p bytes=%zu alloc_remaining=%zu\n", p, bytes, ds4_gpu_alloc_remaining ? ds4_gpu_alloc_remaining(p) : (size_t) 0);
#endif
    Buffer r;
    @autoreleasepool {   // (see alloc: the engine's host threads have no pool of their own)
        id<MTLBuffer> b = [impl_->dev newBufferWithBytesNoCopy:p length:bytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!b) {
            std::fprintf(stderr, "mtl: wrap %zu failed\n", bytes);
            std::exit(4);
        }
#if !defined(STRATA_DS4_RUNTIME)
        impl_->track(b);
#endif
        r.handle = (__bridge_retained void*)b;
    }
    allocated_ += bytes;
    r.ptr = p;
    r.bytes = bytes;
    return r;
}

bool Context::unified_memory() const { return impl_->dev.hasUnifiedMemory; }

static void twin_copy_impl(id<MTLDevice> dev, id<MTLCommandQueue> q, const Buffer& v, bool to_host) {
    if (!v.twin || !v.bytes) return;
    @autoreleasepool {
        id<MTLBuffer> t = (__bridge id<MTLBuffer>) v.twin;
        id<MTLBuffer> tmp = [dev newBufferWithLength:v.bytes options:MTLResourceStorageModeShared];
        if (!tmp) { std::fprintf(stderr, "mtl: twin copy: no staging buffer\n"); std::_Exit(5); }
        if (!to_host) std::memcpy([tmp contents], v.ptr, v.bytes);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (to_host) [bl copyFromBuffer:t sourceOffset:v.bias toBuffer:tmp destinationOffset:0 size:v.bytes];
        else [bl copyFromBuffer:tmp sourceOffset:0 toBuffer:t destinationOffset:v.bias size:v.bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "mtl: twin copy failed\n"); std::_Exit(5); }
        if (to_host) std::memcpy(v.ptr, [tmp contents], v.bytes);
    }
}
void Context::twin_read(const Buffer& v) { twin_copy_impl(impl_->dev, impl_->q, v, true); }
void Context::twin_write(const Buffer& v) { twin_copy_impl(impl_->dev, impl_->q, v, false); }

Buffer Context::wrap_private(void* host, size_t bytes) {
    Buffer r;
    @autoreleasepool {
        id<MTLBuffer> p = [impl_->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!p) return r;
        r.handle = (__bridge_retained void*)p;
    }
    r.ptr = host;
    r.bytes = bytes;
    return r;
}

bool Context::upload(const Buffer& dst, const std::vector<Upload>& items) {
    if (!dst.handle || items.empty()) return dst.handle != nullptr;
    const size_t kStage = (size_t) 512 << 20, kHalf = kStage / 2;
    @autoreleasepool {
        if (impl_->stage == nil) {
            impl_->stage = [impl_->dev newBufferWithLength:kStage options:MTLResourceStorageModeShared];
            if (impl_->stage == nil) return false;
        }
        id<MTLBuffer> d = B(dst);
        size_t i = 0;
        while (i < items.size()) {
            const int h = impl_->stage_half;
            impl_->stage_half ^= 1;
            if (impl_->stage_cb[h] != nil) {   // this half is read by the blit made from it two batches ago, until that is done
                [impl_->stage_cb[h] waitUntilCompleted];
                impl_->stage_cb[h] = nil;
            }
            char* base = (char*) [impl_->stage contents] + (size_t) h * kHalf;
            id<MTLCommandBuffer> cb = [impl_->q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            size_t pos = 0;
            const size_t i0 = i;
            std::vector<size_t> at;   // each item's offset in this half of the staging buffer
            for (; i < items.size() && pos + items[i].len <= kHalf; ++i) {
                at.push_back(pos);
                [bl copyFromBuffer:impl_->stage sourceOffset:(size_t) h * kHalf + pos toBuffer:d destinationOffset:items[i].off size:items[i].len];
                pos += (items[i].len + 255) / 256 * 256;
            }
            // the host slots to the staging buffer, in parallel (one thread moves ~10 GB/s; a window uploads 100-400 MB)
            const char* ep = std::getenv("STRATA_METAL_UPLOAD_PAR");
            const size_t par = std::max<size_t>(1, ep ? (size_t) std::atoi(ep) : 4);
            if (par > 1 && at.size() > 1) {
                dispatch_apply(par, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
                    for (size_t k = w; k < at.size(); k += par) std::memcpy(base + at[k], items[i0 + k].src, items[i0 + k].len);
                });
            } else {
                for (size_t k = 0; k < at.size(); ++k) std::memcpy(base + at[k], items[i0 + k].src, items[i0 + k].len);
            }
            [bl endEncoding];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
                if (c.status != MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr, "mtl: upload failed: %s\n", [[c.error localizedDescription] UTF8String]);
                    std::_Exit(5);
                }
            }];
            [cb commit];
            impl_->touch();
            impl_->stage_cb[h] = cb;
        }
    }
    return true;
}

bool Context::to_vram(Buffer& b) {
    if (impl_->dev.hasUnifiedMemory) return false;   // one memory: nothing to copy
    if (b.chunks || b.twin || !b.handle || b.bias) {
        std::fprintf(stderr, "mtl: to_vram: not applicable (chunks %d twin %d handle %d bias %zu)\n", b.chunks != nullptr, b.twin != nullptr, b.handle != nullptr, b.bias);
        return false;
    }
    @autoreleasepool {
        id<MTLBuffer> src = B(b);
        const size_t n = src.length;
        id<MTLBuffer> dst = [impl_->dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
        if (!dst) { std::fprintf(stderr, "mtl: to_vram: no Private buffer of %.2f GB\n", n / 1e9); return false; }
        const double t0 = now_s();
        const size_t step = (size_t) 256 << 20;
        for (size_t off = 0; off < n; off += step) {
            id<MTLCommandBuffer> cb = [impl_->q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:src sourceOffset:off toBuffer:dst destinationOffset:off size:std::min(step, n - off)];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "mtl: to_vram: the copy failed: %s\n", [[cb.error localizedDescription] UTF8String]);
                return false;
            }
        }
        impl_->touch();
        b.twin = (__bridge_retained void*)dst;
        std::fprintf(stderr, "mtl: %.2f GB of a buffer copied to the card's memory in %.0f ms\n", n / 1e9, (now_s() - t0) * 1e3);
    }
    return true;
}

void Context::free(Buffer& b) {
#if defined(STRATA_DS4_RUNTIME)
    std::lock_guard<std::recursive_mutex> lk_(impl_->mu);
    const bool hold = impl_->cb_def != nil || impl_->inflight != nil;
    if (b.chunks) {
        for (void* h : *b.chunks) {
            if (hold) impl_->graveyard.push_back(h);
            else { id<MTLBuffer> x = (__bridge_transfer id<MTLBuffer>)h; x = nil; }
        }
        b = Buffer{};
        return;
    }
    if (b.twin) { id<MTLBuffer> t = (__bridge_transfer id<MTLBuffer>)b.twin; t = nil; b.twin = nullptr; }
    if (b.handle) {
        if (hold) impl_->graveyard.push_back(b.handle);
        else { id<MTLBuffer> x = (__bridge_transfer id<MTLBuffer>)b.handle; x = nil; }
    }
    b = Buffer{};
    return;
#endif
    if (b.chunks) {
        for (void* h : *b.chunks) { id<MTLBuffer> x = (__bridge_transfer id<MTLBuffer>)h; impl_->untrack(x); x = nil; }
        std::lock_guard<std::mutex> lk_ka(impl_->ka_mu);   // wait out any in-flight keepalive CB before caller munmaps backing
        b = Buffer{};
        return;
    }
    if (b.handle) {
        const bool tracked = !b.bias;
        id<MTLBuffer> x = (__bridge_transfer id<MTLBuffer>)b.handle;
        if (tracked) impl_->untrack(x);   // (a view onto part of an allocation is not the allocation's own entry)
        x = nil;
        if (tracked) std::lock_guard<std::mutex> lk_ka(impl_->ka_mu);
    }
    b = Buffer{};
}

#if defined(STRATA_DS4_RUNTIME)
static std::mutex g_hist_mu;
static std::unordered_map<void*, std::string> g_pipe_names;
static std::unordered_map<std::string, uint64_t> g_kernel_counts;
static std::atomic<uint64_t> g_t_pipe{0}, g_t_args{0}, g_t_disp{0};
#endif
static void encode(id<MTLComputeCommandEncoder> enc, const Dispatch& d) {
    require_fit(d, "dispatch");
#if defined(STRATA_DS4_RUNTIME)
    static const bool enc_times = std::getenv("DS4_ENC_TIMES") != nullptr;
    const auto t_a = std::chrono::steady_clock::now();
#endif
    [enc setComputePipelineState:P(d.p)];
#if defined(STRATA_DS4_RUNTIME)
    const auto t_b = std::chrono::steady_clock::now();
#endif
    for (size_t i = 0; i < d.args.size(); ++i) {
        const Arg& a = d.args[i];
        if (a.buf) {
            size_t o;
            id<MTLBuffer> mb = BO(*a.buf, a.off, o);
#if defined(STRATA_DS4_RUNTIME)
            static const bool chkbuf = std::getenv("DS4_CHECK_BUF") != nullptr;
            if (chkbuf && o >= [mb length]) std::fprintf(stderr, "mtl: %s arg %zu: offset %zu past the buffer (%zu bytes; Buffer.bytes %zu bias %zu off %zu)\n", d.p->name.c_str(), i, o, (size_t) [mb length], a.buf->bytes, a.buf->bias, (size_t) a.off);
#endif
            [enc setBuffer:mb offset:o atIndex:i];
        }
        else
            [enc setBytes:a.bytes.data() length:a.bytes.size() atIndex:i];
    }
#if defined(STRATA_DS4_RUNTIME)
    const auto t_c = std::chrono::steady_clock::now();
#endif
    if (d.tg_mem) [enc setThreadgroupMemoryLength:(d.tg_mem + 15) / 16 * 16 atIndex:0];
    if (d.indirect)
        [enc dispatchThreadgroupsWithIndirectBuffer:B(*d.indirect)
                               indirectBufferOffset:d.ind_off
                              threadsPerThreadgroup:MTLSizeMake(d.tg[0], d.tg[1], d.tg[2])];
    else
        [enc dispatchThreadgroups:MTLSizeMake(d.grid[0], d.grid[1], d.grid[2])
            threadsPerThreadgroup:MTLSizeMake(d.tg[0], d.tg[1], d.tg[2])];
#if defined(STRATA_DS4_RUNTIME)
    if (enc_times) {
        const auto t_d = std::chrono::steady_clock::now();
        g_t_pipe.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_b - t_a).count(), std::memory_order_relaxed);
        g_t_args.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_c - t_b).count(), std::memory_order_relaxed);
        g_t_disp.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t_d - t_c).count(), std::memory_order_relaxed);
    }
#endif
}

#if defined(STRATA_DS4_RUNTIME)
static std::deque<std::string> g_recent;
static std::string recent_str() { std::string r; for (auto& n : g_recent) r += n + " "; return r; }
static double g_gpu_ms = 0.0;
static std::atomic<uint64_t> g_gpu_busy_us{0};
static void add_busy_handler(id<MTLCommandBuffer> cb) {
    static const bool on = std::getenv("DS4_GPU_TOTAL") != nullptr;
    if (on) [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { const double d = c.GPUEndTime - c.GPUStartTime; if (d > 0) g_gpu_busy_us += (uint64_t) (d * 1e6); }];
}
static std::atomic<uint64_t> g_wait_ns{0}, g_enc_ns{0}, g_wait_n{0};
static std::mutex g_prof_mu;
static std::unordered_map<std::string, std::pair<double, uint64_t>> g_prof;
static std::string g_prof_last;
static std::atomic<uint64_t> g_cb_count{0};
static bool g_count_reg = false;
static void ds4_report_counts() {
    if (g_gpu_busy_us.load()) std::fprintf(stderr, "mtl: GPU busy (every command buffer) %.1f ms\n", g_gpu_busy_us.load() / 1000.0);
    std::fprintf(stderr, "mtl: %.1f ms GPU, %llu dispatches, %llu command buffers\n", g_gpu_ms,
                 (unsigned long long) g_disp_count.load(), (unsigned long long) g_cb_count.load());
    std::fprintf(stderr, "mtl: host waited %.1f ms for the GPU in %llu waits; encoding the dispatches took %.1f ms\n", g_wait_ns.load() / 1e6, (unsigned long long) g_wait_n.load(), g_enc_ns.load() / 1e6);
    if (g_t_pipe.load() || g_t_args.load() || g_t_disp.load())
        std::fprintf(stderr, "mtl: of the encoding: pipeline %.1f ms, arguments %.1f ms, dispatch %.1f ms\n",
                     g_t_pipe.load() / 1e6, g_t_args.load() / 1e6, g_t_disp.load() / 1e6);
    if (!g_prof.empty()) {
        std::vector<std::pair<double, std::string>> pv;
        double tot = 0;
        for (auto& kv : g_prof) { pv.emplace_back(kv.second.first, kv.first); tot += kv.second.first; }
        std::sort(pv.begin(), pv.end(), [](auto& a, auto& b) { return a.first > b.first; });
        std::fprintf(stderr, "prof: kernel                          GPU ms    n   us/dispatch   (total %.1f ms)\n", tot / 1000.0);
        for (size_t i = 0; i < pv.size() && i < 30; ++i) {
            auto& e = g_prof[pv[i].second];
            std::fprintf(stderr, "prof: %-30s %8.1f %6llu %8.1f\n", pv[i].second.c_str(), e.first / 1000.0, (unsigned long long) e.second, e.first / (double) e.second);
        }
    }
    std::vector<std::pair<uint64_t, std::string>> v;
    { std::lock_guard<std::mutex> lk(g_hist_mu); for (auto& kv : g_kernel_counts) v.emplace_back(kv.second, kv.first); }
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < v.size() && i < 14; ++i)
        std::fprintf(stderr, "  %6llu  %s\n", (unsigned long long) v[i].first, v[i].second.c_str());
}

extern "C" unsigned long long ds4_dispatch_seq() { return g_disp_count.load(); }

extern "C" void ds4_gpu_sync_all_streams_weak() __asm("_ds4_gpu_sync_all_streams") __attribute__((weak_import));
void Context::split_runs() {
    if (ds4_gpu_sync_all_streams_weak) ds4_gpu_sync_all_streams_weak();
    std::lock_guard<std::recursive_mutex> lk_(impl_->mu);
    if (impl_->cb_def == nil) return;
    ++g_cb_count;
    [impl_->enc_def endEncoding];
    if (impl_->qev == nil) impl_->qev = [impl_->dev newSharedEvent];
    [impl_->cb_def encodeSignalEvent:impl_->qev value:++impl_->qev_v];
    add_busy_handler(impl_->cb_def);
    [impl_->cb_def commit];
    impl_->inflight = impl_->cb_def;
    impl_->inflight_names = std::move(impl_->def_names); impl_->def_names.clear();
    impl_->cb_def = nil;
    impl_->enc_def = nil;
    impl_->def_n = 0;
}

static void wait_spin(id<MTLCommandBuffer> cb) {
    static const bool no_spin = std::getenv("DS4_NO_SPIN") != nullptr;
    static const double budget = std::getenv("DS4_SPIN_US") ? std::atof(std::getenv("DS4_SPIN_US")) * 1e-6 : 20e-3;
    if (!no_spin) {
        const auto t0 = std::chrono::steady_clock::now();
        while (cb.status < MTLCommandBufferStatusCompleted) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > budget) break;
        }
    }
    if (cb.status < MTLCommandBufferStatusCompleted) [cb waitUntilCompleted];
}

void* Context::mark() {
    std::lock_guard<std::recursive_mutex> lk_(impl_->mu);
    if (impl_->cb_def != nil) split_runs();
    if (impl_->inflight == nil) return nullptr;
    return (__bridge_retained void*) impl_->inflight;
}

void Context::drop_mark(void* token) {
    if (token) { id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>) token; cb = nil; }
}

void Context::wait_mark(void* token) {
    id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>) token;
    const auto tw0 = std::chrono::steady_clock::now();
    wait_spin(cb);
    g_wait_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tw0).count();
    ++g_wait_n;
    if (cb.status != MTLCommandBufferStatusCompleted)
        std::fprintf(stderr, "mtl: deferred command buffer failed: %s\n", [[cb.error localizedDescription] UTF8String]);
    if (cb.status != MTLCommandBufferStatusCompleted && std::getenv("DS4_ERRINFO")) std::fprintf(stderr, "mtl: recent: %s\n", recent_str().c_str()), std::fprintf(stderr, "mtl: info: %s\n", [[[cb.error userInfo] description] UTF8String]);
}

void Context::flush_runs() {
    if (std::getenv("DS4_TRACE_DISP") && impl_->cb_def != nil) std::fprintf(stderr, "TRACE flush_runs (%d queued)\n", impl_->def_n);
    static const bool cb_log = std::getenv("DS4_CB_LOG") != nullptr;
    if (cb_log && impl_->cb_def != nil) {
        std::string first, last;
        if (!impl_->def_names.empty()) {
            size_t sp = impl_->def_names.find(' ');
            first = impl_->def_names.substr(0, sp);
            size_t e = impl_->def_names.find_last_not_of(' ');
            size_t b = impl_->def_names.find_last_of(' ', e);
            last = impl_->def_names.substr(b == std::string::npos ? 0 : b + 1, e - (b == std::string::npos ? 0 : b));
        }
        std::fprintf(stderr, "CB %d disp  first=%-24s last=%s\n", impl_->def_n, first.c_str(), last.c_str());
    }
    std::lock_guard<std::recursive_mutex> lk_(impl_->mu);
    if (!g_count_reg) { g_count_reg = true; std::atexit(ds4_report_counts); }
    if (impl_->cb_def != nil) {
        ++g_cb_count;
        [impl_->enc_def endEncoding];
        if (impl_->qev == nil) impl_->qev = [impl_->dev newSharedEvent];
        [impl_->cb_def encodeSignalEvent:impl_->qev value:++impl_->qev_v];
        add_busy_handler(impl_->cb_def);
        [impl_->cb_def commit];
        impl_->inflight = impl_->cb_def;
        impl_->inflight_names = std::move(impl_->def_names); impl_->def_names.clear();
        impl_->cb_def = nil;
        impl_->enc_def = nil;
        impl_->def_n = 0;
    }
    if (impl_->inflight != nil) {
        if (std::getenv("DS4_TRACE_WAIT")) { void* fr[8]; const int nf = backtrace(fr, 8); std::fprintf(stderr, "WAIT flush_runs:\n"); backtrace_symbols_fd(fr + 1, nf - 1, 2); }
        const auto tw0 = std::chrono::steady_clock::now();
        wait_spin(impl_->inflight);
        g_wait_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tw0).count();
        ++g_wait_n;
        { const double d = impl_->inflight.GPUEndTime - impl_->inflight.GPUStartTime; if (d > 0) g_gpu_ms += d * 1000.0;
          if (!g_prof_last.empty()) { std::lock_guard<std::mutex> pl(g_prof_mu); auto& e = g_prof[g_prof_last]; e.first += d * 1e6; e.second += 1; g_prof_last.clear(); } }
        if (impl_->inflight.status != MTLCommandBufferStatusCompleted)
            std::fprintf(stderr, "mtl: deferred command buffer failed: %s\n", [[impl_->inflight.error localizedDescription] UTF8String]);
        if (impl_->inflight.status != MTLCommandBufferStatusCompleted && std::getenv("DS4_ERRINFO")) std::fprintf(stderr, "mtl: failed cb held: %s\n", impl_->inflight_names.c_str());
        impl_->inflight = nil;
    }
    for (void* h : impl_->graveyard) { id<MTLBuffer> x = (__bridge_transfer id<MTLBuffer>)h; x = nil; }
    impl_->graveyard.clear();
}
#endif

double Context::run(const std::vector<Dispatch>& ds, int reps, bool concurrent, bool barrier_between) {
#if defined(STRATA_DS4_RUNTIME)
    std::lock_guard<std::recursive_mutex> lk_(impl_->mu);
#endif
    @autoreleasepool {
#if defined(STRATA_DS4_RUNTIME)
        if (ds.size() == 1 && reps == 1 && !barrier_between) {
            { static const std::string skipk = std::getenv("DS4_SKIP_K") ? std::string(",") + std::getenv("DS4_SKIP_K") + "," : std::string();
              if (!skipk.empty() && skipk.find("," + ds[0].p->name + ",") != std::string::npos) return 0.0; }
            if (impl_->cb_def == nil || impl_->def_n >= 2000000) {
                if (impl_->cb_def != nil) split_runs();
                if (std::getenv("DS4_ERRINFO")) {
                    MTLCommandBufferDescriptor* cd = [MTLCommandBufferDescriptor new];
                    cd.retainedReferences = NO;
                    cd.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
                    impl_->cb_def = [impl_->q commandBufferWithDescriptor:cd];
                } else
                impl_->cb_def = [impl_->q commandBufferWithUnretainedReferences];
                static const bool qev_wait = std::getenv("DS4_NO_QEV_WAIT") == nullptr;
                if (qev_wait && impl_->qev != nil && impl_->qev_v > 0) [impl_->cb_def encodeWaitForEvent:impl_->qev value:impl_->qev_v];
                impl_->enc_def = tl_make_encoder(impl_->dev, impl_->cb_def, std::getenv("DS4_CONCURRENT") ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial);
            }
            const auto te0 = std::chrono::steady_clock::now();
            encode(impl_->enc_def, ds[0]);
            if (g_tl.on && g_tl.att && g_tl.n < g_tl.cap) { g_tl.names[g_tl.n++] = ds[0].p->name; g_tl.att = false; }
            g_last_act_ns.store(ka_now_ns(), std::memory_order_relaxed);
            g_recent.push_back(ds[0].p->name); if (g_recent.size() > 8) g_recent.pop_front();
            if (std::getenv("DS4_ERRINFO")) impl_->def_names += ds[0].p->name + " ";
            g_enc_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - te0).count();
            static const bool trace = std::getenv("DS4_TRACE_DISP") != nullptr;
            if (trace) { std::lock_guard<std::mutex> lk(g_hist_mu); std::fprintf(stderr, "TRACE disp %s\n", ds[0].p->name.c_str()); }
            static const bool no_mb = std::getenv("DS4_NO_MBARRIER") != nullptr;
            if (!no_mb) [impl_->enc_def memoryBarrierWithScope:MTLBarrierScopeBuffers];
            static const bool enc_each = std::getenv("DS4_ENC_EACH") != nullptr || g_tl.on;
            if (enc_each) {
                [impl_->enc_def endEncoding];
                impl_->enc_def = tl_make_encoder(impl_->dev, impl_->cb_def, (std::getenv("DS4_CONCURRENT") ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial));
            }
            ++impl_->def_n;
            ++g_disp_count;
            static const bool prof = std::getenv("DS4_PROF") != nullptr;
            if (prof) { g_prof_last = ds[0].p->name; if (ds4_gpu_sync_all_streams_weak) ds4_gpu_sync_all_streams_weak(); flush_runs(); return 0.0; }
            static const bool each = std::getenv("DS4_FLUSH_EACH") != nullptr;
            static const std::string only = std::getenv("DS4_FLUSH_AFTER") ? std::getenv("DS4_FLUSH_AFTER") : "";
            const bool listed = !only.empty() && only.find("," + ds[0].p->name + ",") != std::string::npos;
            if (each || listed) {
                if (ds4_gpu_sync_all_streams_weak) ds4_gpu_sync_all_streams_weak();
                flush_runs();
            }
            return 0.0;
        }
        flush_runs();
#endif
        id<MTLCommandBuffer> cb = [impl_->q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
        mark_arena(impl_->arena, enc);
        for (int r = 0; r < reps; ++r)
            for (const auto& d : ds) {
                encode(enc, d);
#if defined(STRATA_DS4_RUNTIME)
                ++g_disp_count;
#endif
                if (barrier_between) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        [enc endEncoding];
        [cb commit];
        impl_->touch();
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "mtl: command buffer failed: %s\n", [[cb.error localizedDescription] UTF8String]);
            std::exit(5);
        }
        return cb.GPUEndTime - cb.GPUStartTime;
    }
}

static void encode_flat(id<MTLComputeCommandEncoder> enc, const FlatDispatch& d, id<MTLComputePipelineState> __strong & cur_pso) {
    require_fit(*d.p, d.tg[0] * d.tg[1] * d.tg[2], "flat-dispatch");
    id<MTLComputePipelineState> next_pso = P(d.p);
    if (next_pso != cur_pso) {
        [enc setComputePipelineState:next_pso];
        cur_pso = next_pso;
    }
    for (uint8_t i = 0; i < d.n_args; ++i) {
        const FlatArg& a = d.args[i];
        if (a.buf) {
            size_t o;
            id<MTLBuffer> mb = BO(*a.buf, a.off, o);
            [enc setBuffer:mb offset:o atIndex:i];
        } else {
            [enc setBytes:a.val length:a.val_len atIndex:i];
        }
    }
    if (d.tg_mem) [enc setThreadgroupMemoryLength:(d.tg_mem + 15) / 16 * 16 atIndex:0];
    if (d.indirect)
        [enc dispatchThreadgroupsWithIndirectBuffer:B(*d.indirect)
                               indirectBufferOffset:d.ind_off
                              threadsPerThreadgroup:MTLSizeMake(d.tg[0], d.tg[1], d.tg[2])];
    else
        [enc dispatchThreadgroups:MTLSizeMake(d.grid[0], d.grid[1], d.grid[2])
            threadsPerThreadgroup:MTLSizeMake(d.tg[0], d.tg[1], d.tg[2])];
}

double Context::run_graph_flat(const FlatDispatch* ds, size_t count) {
    if (!ds || count == 0) return 0.0;
    static const bool spin = !(std::getenv("STRATA_METAL_SPIN") && std::string(std::getenv("STRATA_METAL_SPIN")) == "0");
    impl_->commit_residency_if_dirty();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        mark_arena(impl_->arena, enc);
        id<MTLComputePipelineState> cur_pso = nil;
        for (size_t i = 0; i < count; ++i) {
            if (i > 0 && ds[i].barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_flat(enc, ds[i], cur_pso);
        }
        [enc endEncoding];
        [cb commit];
        impl_->touch();
        if (spin) {
            const auto t0 = std::chrono::steady_clock::now();
            while (cb.status < MTLCommandBufferStatusCompleted &&
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 20e-3) {}
        }
        if (cb.status < MTLCommandBufferStatusCompleted) [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "mtl: flat command buffer failed: %s\n", [[cb.error localizedDescription] UTF8String]);
            std::exit(5);
        }
        return cb.GPUEndTime - cb.GPUStartTime;
    }
}

double Context::run_graph(const std::vector<Dispatch>& ds, size_t count) {
    seg_tm_.n_dis_plain += ds.size();
    // The wait spins on the buffer's status for up to 20 ms before it blocks: waitUntilCompleted's thread wake costs ~0.5 ms
    // a window (M5 Max, Q2_0 decode: +5% tok/s, same tokens).  STRATA_METAL_SPIN=0: the blocking wait.
    static const bool spin = !(std::getenv("STRATA_METAL_SPIN") && std::string(std::getenv("STRATA_METAL_SPIN")) == "0");
    impl_->commit_residency_if_dirty();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        mark_arena(impl_->arena, enc);
        const size_t nd = std::min(count, ds.size());
        for (size_t i = 0; i < nd; ++i) {
            if (i > 0 && ds[i].barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode(enc, ds[i]);
        }
        [enc endEncoding];
        [cb commit];
        impl_->touch();
        if (spin) {
            const auto t0 = std::chrono::steady_clock::now();
            while (cb.status < MTLCommandBufferStatusCompleted &&
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 20e-3) {}
        }
        if (cb.status < MTLCommandBufferStatusCompleted) [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "mtl: command buffer failed: %s\n", [[cb.error localizedDescription] UTF8String]);
            std::exit(5);
        }
        return cb.GPUEndTime - cb.GPUStartTime;
    }
}

void* Context::run_graph_async(const std::vector<Dispatch>& ds) {
    seg_tm_.n_dis_plain += ds.size();
    @autoreleasepool {
        if (impl_->q2 == nil) impl_->q2 = [impl_->dev newCommandQueue];
        id<MTLCommandBuffer> cb = [impl_->q2 commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        mark_arena(impl_->arena, enc);
        for (size_t i = 0; i < ds.size(); ++i) {
            if (i > 0 && ds[i].barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode(enc, ds[i]);
        }
        [enc endEncoding];
        [cb commit];
        impl_->touch();
        return (__bridge_retained void*) cb;
    }
}

double Context::wait_async(void* token) {
    if (token == nullptr) return 0.0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>) token;
        if (cb.status < MTLCommandBufferStatusCompleted) [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "mtl: command buffer failed: %s\n", [[cb.error localizedDescription] UTF8String]);
            std::exit(5);
        }
        return cb.GPUEndTime - cb.GPUStartTime;
    }
}

namespace {
// HOW THE HOST WAITS FOR A CUT.  `spin` is the default and the event path is opt-in.  Neither can alter a value: the
// choice only decides when this thread notices a signal the GPU has already sent.
//   STRATA_METAL_SEG_WAIT=event   short spin, then block on the shared event
//   STRATA_METAL_SEG_SPIN_US=N    the spin budget before blocking (default 50)
// Note STRATA_METAL_SPIN belongs to `run_graph` and does not affect `run_graph_seg`.
bool seg_wait_event() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_METAL_SEG_WAIT");
        return e != nullptr && std::string(e) == "event";
    }();
    return on;
}
double spin_budget_s() {
    static const double b = [] {
        const char* e = std::getenv("STRATA_METAL_SEG_SPIN_US");
        const double us = e != nullptr ? std::atof(e) : 50.0;
        return (us > 0 ? us : 0.0) * 1e-6;
    }();
    return b;
}
}  // namespace

double Context::run_graph_seg(const std::vector<Dispatch>& ds, const std::vector<int>& cuts, void (*at_cut)(void*, int),
                              void* user) {
    return run_graph_seg(ds, cuts, {}, at_cut, user);
}

// ---- the GPU filler (see mtl_rt.h: set_seg_fill) ---------------------------------------------------------------
//
// One per Context, created on the first set_seg_fill(non-zero) and joined in ~Context, so it never outlives the
// queue and objects it uses.  Three states for the thread:
//   disarmed (mode 0)  blocked on the condition variable - no CPU, no GPU.  An engine that never calls
//                      set_seg_fill has no thread at all.
//   cut (1)            while the host is inside a cut, a back-to-back stream of short filler buffers; otherwise it
//                      yield-spins, because it has to start within microseconds of the host entering a cut and a
//                      condition-variable wake costs more than that.  So an armed `cut` filler holds one CPU core;
//                      the caller arms it only for decode (hy4-flash: main.cpp, around the generation loop).
//   always (2)         filler buffers while any segmented run happened in the last 50 ms, else 1 ms sleeps.
// A filler buffer is ~250 us of GPU, so at disarm or exit at most one is still in flight; the thread finishes it
// before it parks or returns, and ~Context waits for the thread.
struct Context::Filler {
    std::mutex mu;
    std::condition_variable cv;
    int mode = 0;                         // guarded by mu; mirrored into `armed` for the run_graph_seg fast path
    bool stop = false;                    // guarded by mu
    std::atomic<int> armed{0};
    // its own cache line: the worker writes `mu`'s line on every spin iteration, and the host's increment around
    // each at_cut should not have to pull that line back
    alignas(64) std::atomic<int> want{0};   // cut mode: > 0 while the host is inside at_cut
    std::atomic<int64_t> last_ns{0};      // always mode: the last segmented run's activity
    std::atomic<uint64_t> n{0}, gpu_ns{0};
    std::thread th;
    bool failed = false;                  // guarded by mu: a filler buffer failed, so it stays off
    double one_us = 0;
    uint32_t iters = 4000;
};

namespace {
int64_t fill_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
// ALU only: an LCG per thread, and a store that happens only if the state lands on one value in 2^32 after n
// steps, into a word nothing reads.  No loads, so it takes no bandwidth from the real work and cannot change a
// value anywhere.
const char* kFillSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void seg_fill(device atomic_uint* sink [[buffer(0)]], constant uint& n [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    uint x = t * 2654435761u + 1u;
    for (uint i = 0; i < n; ++i) x = x * 1664525u + 1013904223u;
    if (x == 0xdeadbeefu) atomic_fetch_add_explicit(sink, 1u, memory_order_relaxed);
}
)MSL";
}  // namespace

std::string Context::set_seg_fill(int mode) {
    // The environment wins over the caller, so it can be switched without a rebuild: `off` disables it
    // outright; `cut` / `always` pick the mode, while the caller still decides WHEN it is armed.
    if (const char* e = std::getenv("STRATA_METAL_SEG_FILL")) {
        std::string m(e);
        for (char& c : m) c = (char) std::tolower((unsigned char) c);
        // an unrecognised value is an error, not "leave it on": `OFF` or `false` silently keeping the filler on
        // would put it on both sides of a comparison that was meant to turn it off
        if (m == "off" || m == "0" || m == "false" || m == "no" || m == "none") mode = 0;
        else if (m == "cut" || m == "1") mode = mode == 0 ? 0 : 1;
        else if (m == "always" || m == "2") mode = mode == 0 ? 0 : 2;
        else return "STRATA_METAL_SEG_FILL=" + std::string(e) + " is not off|cut|always";
    }
    if (mode < 0 || mode > 2) mode = 0;
    if (mode != 0 && fill_ == nullptr) {
        auto* f = new Filler;
        // Bounded: a filler buffer cannot be interrupted once submitted, so its length is the bound on how long it
        // can sit in front of real work, and on how long a disarm or ~Context waits.  Hence the range check below:
        // a negative value would wrap into billions of steps.
        if (const char* it = std::getenv("STRATA_METAL_SEG_FILL_ITERS")) {
            const long v = std::atol(it);
            if (v < 1 || v > 100000) {
                delete f;
                return "STRATA_METAL_SEG_FILL_ITERS=" + std::string(it) + " is outside 1..100000";
            }
            f->iters = (uint32_t) v;
        }
        NSError* err = nil;
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.fastMathEnabled = NO;   // nothing here is a value anyone reads, but this runtime never compiles fast-math
        id<MTLLibrary> lib = [impl_->dev newLibraryWithSource:[NSString stringWithUTF8String:kFillSrc] options:o
                                                        error:&err];
        id<MTLComputePipelineState> ps =
            lib ? [impl_->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"seg_fill"] error:&err]
                : nil;
        if (ps == nil) {
            delete f;
            return std::string("the GPU filler did not compile: ") +
                   (err ? [[err localizedDescription] UTF8String] : "?");
        }
        id<MTLCommandQueue> q = [impl_->dev newCommandQueue];
        id<MTLBuffer> sink = [impl_->dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (q == nil || sink == nil) {
            delete f;
            return "the GPU filler could not create its queue or its sink buffer";
        }
        // < 0 = the buffer did not run.  Checked, because an unchecked failure turns the filler into a tight CPU
        // loop that counts buffers the GPU never executed.
        auto submit = [q, ps, sink](uint32_t iters) -> double {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                if (cb == nil) return -1.0;
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc == nil) return -1.0;
                [enc setComputePipelineState:ps];
                [enc setBuffer:sink offset:0 atIndex:0];
                [enc setBytes:&iters length:4 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return -1.0;
                return cb.GPUEndTime - cb.GPUStartTime;
            }
        };
        for (int k = 0; k < 3; ++k) {   // the last of three counts, after the first has warmed the pipeline
            const double g = submit(f->iters);
            if (!(g > 0)) {
                delete f;
                return "the GPU filler's test buffer did not run";
            }
            f->one_us = g * 1e6;
        }
        f->th = std::thread([f, submit] {
            for (;;) {
                {
                    std::unique_lock<std::mutex> lk(f->mu);
                    f->cv.wait(lk, [f] { return f->stop || f->mode != 0; });
                    if (f->stop) return;
                }
                const int m = f->armed.load(std::memory_order_acquire);
                bool on = false;
                if (m == 1) on = f->want.load(std::memory_order_acquire) > 0;
                else if (m == 2) on = fill_now_ns() - f->last_ns.load(std::memory_order_relaxed) < 50000000LL;
                if (!on) {
                    if (m == 1) std::this_thread::yield();
                    else std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    continue;
                }
                const double g = submit(f->iters);
                if (!(g > 0)) {
                    // a failed filler buffer disarms the filler for good rather than spinning on it; decode
                    // carries on without it (it is only a clock aid)
                    std::fprintf(stderr, "mtl: a GPU filler buffer failed; the filler is off for the rest of the run\n");
                    std::lock_guard<std::mutex> lk(f->mu);
                    f->mode = 0;
                    f->armed.store(0, std::memory_order_release);
                    f->failed = true;
                    continue;
                }
                f->n.fetch_add(1, std::memory_order_relaxed);
                f->gpu_ns.fetch_add((uint64_t) (g * 1e9), std::memory_order_relaxed);
            }
        });
        fill_ = f;
    }
    if (fill_ == nullptr) return {};
    {
        std::lock_guard<std::mutex> lk(fill_->mu);
        if (fill_->failed) {
            fill_->mode = 0;
            fill_->armed.store(0, std::memory_order_release);
            return mode == 0 ? std::string() : "a GPU filler buffer failed earlier in this run";
        }
        fill_->mode = mode;
        fill_->armed.store(mode, std::memory_order_release);
        fill_->want.store(0, std::memory_order_release);
    }
    fill_->cv.notify_all();
    return {};
}

int Context::seg_fill_mode() const { return fill_ == nullptr ? 0 : fill_->armed.load(); }
double Context::seg_fill_buffer_us() const { return fill_ == nullptr ? 0.0 : fill_->one_us; }

Context::FillStats Context::fill_stats() const {
    FillStats f;
    if (fill_ != nullptr) {
        f.n = fill_->n.load();
        f.gpu_ms = (double) fill_->gpu_ns.load() / 1e6;
    }
    return f;
}
void Context::reset_fill_stats() {
    if (fill_ == nullptr) return;
    fill_->n = 0;
    fill_->gpu_ns = 0;
}

void Context::flush_archives() {
    std::lock_guard<std::mutex> lk(impl_->arch_mu);
    int saved = 0;
    for (auto& la : impl_->archs) {
        if (!la.dirty || la.arch == nil || la.path.empty()) continue;
        @autoreleasepool {
            const std::string tmp = la.path + ".tmp." + std::to_string((long long) getpid());
            NSURL* tmp_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp.c_str()]];
            NSError* err = nil;
            if ([la.arch serializeToURL:tmp_url error:&err]) {
                if (std::rename(tmp.c_str(), la.path.c_str()) == 0) {
                    la.dirty = false;
                    ++saved;
                } else {
                    std::remove(tmp.c_str());
                }
            } else {
                std::remove(tmp.c_str());
            }
        }
    }
    if (saved > 0)
        std::fprintf(stderr, "mtl: binary archive cache updated (%d lib(s) saved; hits %llu, misses %llu)\n",
                     saved, (unsigned long long) impl_->arch_hits, (unsigned long long) impl_->arch_misses);
}

Context::~Context() {
    flush_archives();
    // the filler first: its thread uses a queue and buffers that must outlive it (see set_seg_fill)
    if (fill_ != nullptr) {
        {
            std::lock_guard<std::mutex> lk(fill_->mu);
            fill_->stop = true;
            fill_->mode = 0;
            fill_->armed.store(0);
        }
        fill_->cv.notify_all();
        if (fill_->th.joinable()) fill_->th.join();
        delete fill_;
        fill_ = nullptr;
    }
    impl_->ka_stop.store(true);          // then the GPU keep-alive thread
    if (impl_->ka.joinable()) impl_->ka.join();
    if (@available(macOS 15.0, *)) {      // main's residency-set teardown (kept in the merge; the PR's destructor did not have it)
        if (impl_->residency_set != nil) {
            id<MTLResidencySet> rs = (id<MTLResidencySet>)impl_->residency_set;
            [impl_->q removeResidencySet:rs];
            [rs endResidency];
            impl_->residency_set = nil;
        }
    }
    delete impl_;
}

double Context::run_graph_seg(const std::vector<Dispatch>& ds, const std::vector<int>& cuts, const std::vector<int>& waits,
                              void (*at_cut)(void*, int), void* user) {
    if (!waits.empty() && waits.size() != cuts.size()) {
        std::fprintf(stderr, "mtl: run_graph_seg: %zu waits for %zu cuts\n", waits.size(), cuts.size());
        std::exit(5);
    }
    for (size_t s = 0; s < waits.size(); ++s) {
        const int hi = s + 1 < cuts.size() ? cuts[s + 1] : (int) ds.size();
        if (waits[s] < cuts[s] || waits[s] > hi) {
            std::fprintf(stderr, "mtl: run_graph_seg: wait %zu at %d is outside [%d, %d]\n", s, waits[s], cuts[s], hi);
            std::exit(5);
        }
    }
    const int fill = fill_ == nullptr ? 0 : fill_->armed.load(std::memory_order_acquire);
    if (fill == 2) fill_->last_ns.store(fill_now_ns(), std::memory_order_relaxed);
    @autoreleasepool {
        // ONE COMMAND BUFFER PER SEGMENT (no shared event).  A driver that cannot order encodeSignalEvent /
        // encodeWaitForEvent inside a command buffer (the RDNA4 one runs every wait first and every signal last: each
        // wait then times out after a second and the GPU runs on with the experts not in place) gets the handshake from
        // the queue instead: segment s is its own command buffer, committed; the work between the old signal and the old
        // wait (waits[s] > cuts[s]) is a second one, committed straight behind it, so it runs while the host takes its
        // turn; the host waits for segment s alone, runs at_cut, and only then is the next segment committed.  A queue
        // runs its command buffers in order, so the next one starts after the overlap work, as the old wait implied.
        // STRATA_METAL_SEG_CB=1/0 forces it on/off; the default is on for a discrete GPU (hasUnifiedMemory == NO).
        static const bool seg_cb = [&] {
            const char* e = std::getenv("STRATA_METAL_SEG_CB");
            if (e != nullptr && *e != 0) return std::string(e) != "0";
            return !impl_->dev.hasUnifiedMemory;
        }();
        if (seg_cb) {
            size_t i = 0;
            std::vector<id<MTLCommandBuffer>> all;
            id<MTLCommandBuffer> last = nil;
            auto make_cb = [&](size_t end) {
                id<MTLCommandBuffer> c = [impl_->q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                const size_t first = i;
                for (; i < end; ++i) {
                    if (i > first && ds[i].barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode(enc, ds[i]);
                }
                [enc endEncoding];
                ++seg_tm_.n_enc;
                return c;
            };
            auto commit_cb = [&](id<MTLCommandBuffer> c) {
                const double t0 = now_s();
                [c commit];
                impl_->touch();
                seg_tm_.commit_ms += (now_s() - t0) * 1e3;
                ++seg_tm_.n_cb;
                all.push_back(c);
            };
            const double t_enc0 = now_s();
            for (size_t s = 0; s < cuts.size(); ++s) {
                if (i < (size_t) cuts[s]) {
                    last = make_cb((size_t) cuts[s]);
                    commit_cb(last);
                }
                if (!waits.empty() && waits[s] > cuts[s]) commit_cb(make_cb((size_t) waits[s]));
                const double t_spin0 = now_s();
                if (last != nil) {
                    while (last.status < MTLCommandBufferStatusCompleted && now_s() - t_spin0 < spin_budget_s()) {}
                    if (last.status < MTLCommandBufferStatusCompleted) [last waitUntilCompleted];
                    if (last.status != MTLCommandBufferStatusCompleted) {
                        std::fprintf(stderr, "mtl: command buffer failed: %s\n", [[last.error localizedDescription] UTF8String]);
                        std::exit(5);
                    }
                }
                seg_tm_.spin_ms += (now_s() - t_spin0) * 1e3;
                const double t_cut0 = now_s();
                if (fill == 1) fill_->want.fetch_add(1, std::memory_order_release);
                at_cut(user, (int) s);
                if (fill == 1) fill_->want.fetch_sub(1, std::memory_order_release);
                if (fill == 2) fill_->last_ns.store(fill_now_ns(), std::memory_order_relaxed);
                const double cut = (now_s() - t_cut0) * 1e3;
                seg_tm_.cut_ms += cut;
                ++seg_tm_.n_cut;
                const size_t k = cut_period_ > 0 ? (seg_tm_.n_cut - 1) % (size_t) cut_period_ : s;
                if (k < (size_t) kMaxCuts) {
                    seg_tm_.spin_at[k] += (now_s() - t_spin0) * 1e3 - cut;
                    seg_tm_.cut_at[k] += cut;
                    ++seg_tm_.n_at[k];
                }
            }
            if (i < ds.size()) commit_cb(make_cb(ds.size()));
            seg_tm_.encode_ms += (now_s() - t_enc0) * 1e3;
            const double t_wait0 = now_s();
            if (!all.empty()) [all.back() waitUntilCompleted];
            seg_tm_.wait_ms += (now_s() - t_wait0) * 1e3;
            double gpu = 0;
            for (id<MTLCommandBuffer> c : all) {
                if (c.status != MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr, "mtl: command buffer failed: %s\n", [[c.error localizedDescription] UTF8String]);
                    std::exit(5);
                }
                gpu += c.GPUEndTime - c.GPUStartTime;
            }
            seg_tm_.n_dis += ds.size();
            seg_tm_.gpu_ms += gpu * 1e3;
            return gpu;
        }
        if (impl_->ev == nil) impl_->ev = [impl_->dev newSharedEvent];
        id<MTLSharedEvent> ev = impl_->ev;
        const uint64_t base = impl_->ev_v;
        id<MTLCommandBuffer> cb = [impl_->q commandBufferWithUnretainedReferences];
        const double t_enc0 = now_s();
        size_t i = 0;
        auto encoder = [&](size_t end) {
            // an empty segment (two cuts at one index: the MoE split's second cut sits where the first one's wait
            // is) gets no encoder at all
            if (i == end && !waits.empty()) return;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            mark_arena(impl_->arena, enc);
            const size_t first = i;
            for (; i < end; ++i) {
                if (i > first && ds[i].barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode(enc, ds[i]);
            }
            [enc endEncoding];
            ++seg_tm_.n_enc;
        };
        for (size_t s = 0; s <= cuts.size(); ++s) {
            encoder(s < cuts.size() ? (size_t) cuts[s] : ds.size());
            if (s < cuts.size()) {
                [cb encodeSignalEvent:ev value:base + 2 * s + 1];
                // the work between the signal and the wait: its own encoder, run while the host takes its turn
                if (!waits.empty() && waits[s] > cuts[s]) encoder((size_t) waits[s]);
                [cb encodeWaitForEvent:ev value:base + 2 * s + 2];
            }
        }
        seg_tm_.encode_ms += (now_s() - t_enc0) * 1e3;
        const double t_commit0 = now_s();
        [cb commit];
        impl_->touch();
        seg_tm_.commit_ms += (now_s() - t_commit0) * 1e3;
        ++seg_tm_.n_cb;
        seg_tm_.n_dis += ds.size();
        for (size_t s = 0; s < cuts.size(); ++s) {
            const uint64_t want = base + 2 * s + 1;
            // THE BUSY-WAIT, timed on its own.  It is the GPU still computing segment s, and it lies INSIDE the
            // command buffer's GPU span - so without this split it reads as "the GPU computed", while
            // `host_cut_ms` covers only the at_cut body below.
            const double t_spin0 = now_s();
            if (seg_wait_event()) {
                // A SHORT SPIN, THEN SLEEP.  The tight loop below burns a core for the whole segment, and on
                // this chip the CPU and the GPU share the memory controller and the power budget, so a spinning
                // core is not free to the thing it is waiting for.  Most cuts are not instant, so the spin
                // budget is short and the common case is the sleep.
                //
                // The listener is created once; `notifyListener:atValue:` fires on its queue when the GPU
                // signals, and the semaphore hands that to this thread.  The wait has a TIMEOUT and rechecks,
                // because a command buffer that failed will never reach `want` and a plain wait would hang
                // the engine instead of reporting the error - the status is only consulted on a timeout, so
                // the fast path does not pay for it.
                const double budget = spin_budget_s();
                while (ev.signaledValue < want && now_s() - t_spin0 < budget) {}
                if (ev.signaledValue < want) {
                    if (impl_->ev_listener == nil)
                        impl_->ev_listener = [[MTLSharedEventListener alloc]
                            initWithDispatchQueue:dispatch_queue_create("strata.seg", DISPATCH_QUEUE_SERIAL)];
                    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                    [ev notifyListener:impl_->ev_listener
                              atValue:want
                                block:^(id<MTLSharedEvent>, uint64_t) { dispatch_semaphore_signal(sem); }];
                    while (ev.signaledValue < want) {
                        if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)) == 0)
                            break;
                        if (cb.status >= MTLCommandBufferStatusCompleted) break;   // failed: reported below
                    }
                }
            } else {
                while (ev.signaledValue < want) {
                    if (cb.status >= MTLCommandBufferStatusCompleted) break;   // an error: the wait below reports it
                }
            }
            const double spin = (now_s() - t_spin0) * 1e3;
            seg_tm_.spin_ms += spin;
            const double t_cut0 = now_s();
            if (fill == 1) fill_->want.fetch_add(1, std::memory_order_release);
            at_cut(user, (int) s);
            if (fill == 1) fill_->want.fetch_sub(1, std::memory_order_release);
            if (fill == 2) fill_->last_ns.store(fill_now_ns(), std::memory_order_relaxed);
            const double cut = (now_s() - t_cut0) * 1e3;
            seg_tm_.cut_ms += cut;
            ++seg_tm_.n_cut;
            // n_cut has already counted this cut, hence the -1: the index is this cut's position in the
            // window, not the next one's.
            const size_t k = cut_period_ > 0 ? (seg_tm_.n_cut - 1) % (size_t) cut_period_ : s;
            if (k < (size_t) kMaxCuts) {
                seg_tm_.spin_at[k] += spin;
                seg_tm_.cut_at[k] += cut;
                ++seg_tm_.n_at[k];
            }
            ev.signaledValue = base + 2 * s + 2;
        }
        impl_->ev_v = base + 2 * cuts.size() + 2;
        const double t_wait0 = now_s();
        [cb waitUntilCompleted];
        seg_tm_.wait_ms += (now_s() - t_wait0) * 1e3;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "mtl: command buffer failed: %s\n", [[cb.error localizedDescription] UTF8String]);
            std::exit(5);
        }
        const double gpu = cb.GPUEndTime - cb.GPUStartTime;
        seg_tm_.gpu_ms += gpu * 1e3;
        return gpu;
    }
}

double Context::run_wall(const std::vector<Dispatch>& ds, int reps, double* gpu_seconds) {
    double gpu = 0;
    const double t0 = now_s();
    for (int r = 0; r < reps; ++r) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [impl_->q commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (const auto& d : ds) encode(enc, d);
            [enc endEncoding];
            [cb commit];
            impl_->touch();
            [cb waitUntilCompleted];
            gpu += cb.GPUEndTime - cb.GPUStartTime;
        }
    }
    if (gpu_seconds) *gpu_seconds = gpu;
    return now_s() - t0;
}

void Context::warm(const std::vector<Dispatch>& ds, double seconds) {
    const double t0 = now_s();
    while (now_s() - t0 < seconds) run(ds);
}

double Context::run_icb(const std::vector<Dispatch>& ds, int reps, bool barrier_between) {
    @autoreleasepool {
        size_t maxb = 1;
        for (const auto& d : ds) maxb = std::max(maxb, d.args.size());
        MTLIndirectCommandBufferDescriptor* desc = [MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers = NO;
        desc.inheritPipelineState = NO;
        desc.maxKernelBufferBindCount = maxb;
        id<MTLIndirectCommandBuffer> icb = [impl_->dev newIndirectCommandBufferWithDescriptor:desc
                                                                              maxCommandCount:ds.size()
                                                                                      options:0];
        NSMutableSet* used = [NSMutableSet new];
        for (size_t i = 0; i < ds.size(); ++i) {
            const Dispatch& d = ds[i];
            require_fit(d, "indirect-command dispatch");
            id<MTLIndirectComputeCommand> c = [icb indirectComputeCommandAtIndex:i];
            [c setComputePipelineState:P(d.p)];
            for (size_t a = 0; a < d.args.size(); ++a) {
                if (!d.args[a].buf) {
                    std::fprintf(stderr, "mtl: run_icb needs buffer arguments only\n");
                    std::exit(5);
                }
                size_t o;
                id<MTLBuffer> mb = BO(*d.args[a].buf, d.args[a].off, o);
                [c setKernelBuffer:mb offset:o atIndex:a];
                [used addObject:mb];
            }
            if (d.tg_mem) [c setThreadgroupMemoryLength:(d.tg_mem + 15) / 16 * 16 atIndex:0];
            [c concurrentDispatchThreadgroups:MTLSizeMake(d.grid[0], d.grid[1], d.grid[2])
                        threadsPerThreadgroup:MTLSizeMake(d.tg[0], d.tg[1], d.tg[2])];
            if (barrier_between) [c setBarrier];
        }
        id<MTLCommandBuffer> cb = [impl_->q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (id<MTLBuffer> b in used) [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        for (int r = 0; r < reps; ++r) {
            [enc executeCommandsInBuffer:icb withRange:NSMakeRange(0, ds.size())];
            if (barrier_between) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding];
        [cb commit];
        impl_->touch();
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "mtl: icb command buffer failed: %s\n", [[cb.error localizedDescription] UTF8String]);
            std::exit(5);
        }
        return cb.GPUEndTime - cb.GPUStartTime;
    }
}

}  // namespace mtl
