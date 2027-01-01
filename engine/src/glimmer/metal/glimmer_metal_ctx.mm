// engine/src/glimmer/metal/glimmer_metal_ctx.mm
// Cleanroom Apple Silicon Metal 3/4 runtime with embedded .metallib & persistent MTLBinaryArchive.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/sysctl.h>
#include <sys/stat.h>

#include "glimmer_metal_ctx.h"
#include "glimmer_metallib_embedded.h"
#include "nc_iq_tables.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace strata::glimmer::metal {

namespace {

uint64_t query_phys_mem() {
    uint64_t mem = 0;
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, nullptr, 0) == 0) return mem;
    return 0;
}

std::string sanitize_filename(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out;
}

std::string resolve_archive_path(const MetalDeviceCaps& caps) {
    const char* home = std::getenv("HOME");
    if (!home || !home[0]) return {};
    std::string dir = std::string(home) + "/.cache/strata/glimmer-metal";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return {};
    std::string hash16 = std::string(kGlimmerMetallibSha256).substr(0, 16);
    std::string tag = sanitize_filename(caps.gpu_name) + "_" + sanitize_filename(caps.os_version) + "_" + hash16;
    return dir + "/pipelines_" + tag + ".metallib.bin";
}

#if defined(GLIMMER_METAL_EMBEDDED_SOURCE) && GLIMMER_METAL_EMBEDDED_SOURCE
id<MTLLibrary> compile_embedded_msl_library(id<MTLDevice> dev, const char* src_utf8, size_t src_len,
                                            const char* label) {
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_1;
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeFast;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
    }
    NSString* src = [[NSString alloc] initWithBytesNoCopy:const_cast<char*>(src_utf8)
                                                   length:src_len
                                                 encoding:NSUTF8StringEncoding
                                             freeWhenDone:NO];
    if (!src) {
        throw std::runtime_error(std::string("MetalCtx: invalid UTF-8 in embedded MSL source: ") + label);
    }
    NSError* lerr = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&lerr];
    if (!lib) {
        std::string msg = lerr ? std::string(lerr.localizedDescription.UTF8String) : "unknown";
        throw std::runtime_error(std::string("MetalCtx: failed to compile embedded MSL (") + label + "): " + msg);
    }
    return lib;
}
#endif

} // namespace

struct MetalCtx::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLLibrary> lib_ops = nil;
    id<MTLBinaryArchive> archive = nil;
    std::string archive_path;
    bool archive_dirty = false;
    bool archive_warm_logged = false;
    int archive_hits = 0;
    int archive_misses = 0;

    id<MTLCommandBuffer> cur_cb = nil;
    id<MTLComputeCommandEncoder> cur_enc = nil;
    id<MTLCommandBuffer> last_cb = nil;

    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_cache;
    std::unordered_set<void*> live_bufs;
    std::mutex pso_mu;
};

MetalCtx::MetalCtx() : impl_(new Impl()) {
    @autoreleasepool {
        impl_->dev = MTLCreateSystemDefaultDevice();
        if (!impl_->dev) {
            throw std::runtime_error("MetalCtx: no Metal GPU device available");
        }
        impl_->queue = [impl_->dev newCommandQueue];
        if (!impl_->queue) {
            throw std::runtime_error("MetalCtx: failed to create MTLCommandQueue");
        }

        caps_.gpu_name = impl_->dev.name ? std::string(impl_->dev.name.UTF8String) : "AppleGPU";
        NSOperatingSystemVersion osv = [[NSProcessInfo processInfo] operatingSystemVersion];
        char osbuf[64];
        std::snprintf(osbuf, sizeof(osbuf), "%ld.%ld.%ld",
                      (long)osv.majorVersion, (long)osv.minorVersion, (long)osv.patchVersion);
        caps_.os_version = osbuf;
        caps_.phys_mem_bytes = query_phys_mem();
        caps_.rec_working_set_bytes = static_cast<uint64_t>(impl_->dev.recommendedMaxWorkingSetSize);
        caps_.max_threads_per_tg = static_cast<int>(impl_->dev.maxThreadsPerThreadgroup.width);
        caps_.tg_mem_bytes = static_cast<int>(impl_->dev.maxThreadgroupMemoryLength);

        // Probe Apple GPU family safely (M1=Apple7, M2=Apple8, M3/M4=Apple9, M5=Apple10+)
        caps_.apple_family = 7;
        for (int f = 10; f >= 7; --f) {
            if ([impl_->dev supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1 + (f - 1))]) {
                caps_.apple_family = f;
                break;
            }
        }
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            caps_.has_metal4 = [impl_->dev supportsFamily:MTLGPUFamilyMetal4];
        }
#endif
        caps_.has_bfloat16 = (caps_.apple_family >= 9);
        caps_.has_simdgroup_mm = (caps_.apple_family >= 7);

        // Load embedded Metal shaders (offline .metallib when built with Xcode, or runtime MSL 3.1 fallback)
#if defined(GLIMMER_METAL_EMBEDDED_SOURCE) && GLIMMER_METAL_EMBEDDED_SOURCE
        impl_->lib = compile_embedded_msl_library(
            impl_->dev, kGlimmerMetalQuantSrc, kGlimmerMetalQuantSrcLen, "glimmer_quant.metal");
        impl_->lib_ops = compile_embedded_msl_library(
            impl_->dev, kGlimmerMetalOpsSrc, kGlimmerMetalOpsSrcLen, "glimmer_ops.metal");
        const char* shader_mode = "embedded-msl31";
#else
        dispatch_data_t ddata = dispatch_data_create(
            kGlimmerMetallibBytes, kGlimmerMetallibSize, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError* lerr = nil;
        impl_->lib = [impl_->dev newLibraryWithData:ddata error:&lerr];
        if (!impl_->lib) {
            std::string msg = lerr ? std::string(lerr.localizedDescription.UTF8String) : "unknown";
            throw std::runtime_error("MetalCtx: failed to load embedded metallib: " + msg);
        }
        const char* shader_mode = "metallib";
#endif

        // Open or create persistent MTLBinaryArchive disk cache for instant warm startup
        impl_->archive_path = resolve_archive_path(caps_);
        if (!impl_->archive_path.empty()) {
            MTLBinaryArchiveDescriptor* ad = [MTLBinaryArchiveDescriptor new];
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:impl_->archive_path.c_str()]];
            struct stat st{};
            if (::stat(impl_->archive_path.c_str(), &st) == 0 && st.st_size > 0) {
                ad.url = url;
            }
            NSError* aerr = nil;
            impl_->archive = [impl_->dev newBinaryArchiveWithDescriptor:ad error:&aerr];
            if (!impl_->archive) {
                ad.url = nil;
                impl_->archive = [impl_->dev newBinaryArchiveWithDescriptor:ad error:&aerr];
            }
        }

        // Upload ~33 KiB IQ codebooks into device-memory MTLBuffer (100% L1/L2 cached, zero constant-cache serialization!)
        {
            struct HostDeviceIqTables {
                uint64_t iq1s_grid[2048];
                uint64_t iq2s_grid[1024];
                uint64_t iq2xs_grid[512];
                uint64_t iq2xxs_grid[256];
                uint32_t iq3s_grid[512];
                uint32_t iq3xxs_grid[256];
                uint8_t  ksigns_iq2xs[128];
                int8_t   kvalues_iq4nl[16];
                int8_t   kvalues_fp4[16];
                uint8_t  kmask_iq2xs[8];
                uint8_t  pad[8];
            };
            static_assert(sizeof(HostDeviceIqTables) == 33968, "DeviceIqTables layout mismatch");
            HostDeviceIqTables htab{};
            using namespace strata::nemochonk::iq;
            std::memcpy(htab.iq1s_grid,    iq1s_grid,     sizeof(htab.iq1s_grid));
            std::memcpy(htab.iq2s_grid,    iq2s_grid,     sizeof(htab.iq2s_grid));
            std::memcpy(htab.iq2xs_grid,   iq2xs_grid,    sizeof(htab.iq2xs_grid));
            std::memcpy(htab.iq2xxs_grid,  iq2xxs_grid,   sizeof(htab.iq2xxs_grid));
            std::memcpy(htab.iq3s_grid,    iq3s_grid,     sizeof(htab.iq3s_grid));
            std::memcpy(htab.iq3xxs_grid,  iq3xxs_grid,   sizeof(htab.iq3xxs_grid));
            std::memcpy(htab.ksigns_iq2xs, ksigns_iq2xs,  sizeof(htab.ksigns_iq2xs));
            std::memcpy(htab.kvalues_iq4nl, kvalues_iq4nl, sizeof(htab.kvalues_iq4nl));
            std::memcpy(htab.kvalues_fp4,  kvalues_fp4,   sizeof(htab.kvalues_fp4));
            std::memcpy(htab.kmask_iq2xs,  kmask_iq2xs,   sizeof(htab.kmask_iq2xs));
            iq_tables_buf_ = upload_shared(&htab, sizeof(htab));
        }

        std::fprintf(stderr,
                     "[glimmer-metal] device=%s macOS=%s AppleFamily=%d Metal4=%d shaders=%s phys=%.1fGiB recWS=%.1fGiB\n",
                     caps_.gpu_name.c_str(), caps_.os_version.c_str(),
                     caps_.apple_family, caps_.has_metal4 ? 1 : 0, shader_mode,
                     caps_.phys_mem_bytes / (1024.0 * 1024.0 * 1024.0),
                     caps_.rec_working_set_bytes / (1024.0 * 1024.0 * 1024.0));
    }
}

MetalCtx::~MetalCtx() {
    @autoreleasepool {
        if (impl_) {
            wait_idle();
            flush_binary_archive();
            for (void* raw : impl_->live_bufs) {
                id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)raw;
                (void)b;
            }
            impl_->live_bufs.clear();
            impl_->pso_cache.clear();
            impl_->archive = nil;
            impl_->lib_ops = nil;
            impl_->lib = nil;
            impl_->queue = nil;
            impl_->dev = nil;
            delete impl_;
            impl_ = nullptr;
        }
    }
}

MetalBuf MetalCtx::alloc_shared(size_t bytes, bool zero_init) {
    if (bytes == 0) return MetalBuf{};
    @autoreleasepool {
        const size_t alloc_sz = (bytes + 15u) & ~size_t(15u);
        id<MTLBuffer> buf = [impl_->dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
        if (!buf) {
            throw std::runtime_error("MetalCtx: failed to allocate shared MTLBuffer of " +
                                     std::to_string(alloc_sz) + " bytes");
        }
        void* cpu = buf.contents;
        if (zero_init && cpu) std::memset(cpu, 0, alloc_sz);
        void* retained = (__bridge_retained void*)buf;
        impl_->live_bufs.insert(retained);
        total_alloc_bytes_ += alloc_sz;
        return MetalBuf{retained, cpu, alloc_sz};
    }
}

MetalBuf MetalCtx::upload_shared(const void* src, size_t bytes) {
    if (bytes == 0) return MetalBuf{};
    MetalBuf mb = alloc_shared(bytes, false);
    if (src && mb.cpu_ptr) std::memcpy(mb.cpu_ptr, src, bytes);
    return mb;
}

void MetalCtx::free_buf(MetalBuf& buf) {
    if (!buf.mtl_buf) return;
    @autoreleasepool {
        auto it = impl_->live_bufs.find(buf.mtl_buf);
        if (it != impl_->live_bufs.end()) {
            impl_->live_bufs.erase(it);
            if (total_alloc_bytes_ >= buf.bytes) total_alloc_bytes_ -= buf.bytes;
            else total_alloc_bytes_ = 0;
            id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)buf.mtl_buf;
            (void)b;
        }
        buf = MetalBuf{};
    }
}

static id<MTLComputePipelineState> build_pso_internal(
    id<MTLDevice> dev, id<MTLLibrary> lib_quant, id<MTLLibrary> lib_ops, id<MTLBinaryArchive> archive,
    const std::string& fn_name, int n_fc, int fc0, int fc1, int fc2,
    bool& dirty, int& hits, int& misses) {

    NSString* ns_name = [NSString stringWithUTF8String:fn_name.c_str()];
    NSError* err = nil;
    auto lookup_fn = [&](id<MTLLibrary> lib) -> id<MTLFunction> {
        if (!lib) return nil;
        if (n_fc > 0) {
            MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
            if (n_fc >= 1) [fcv setConstantValue:&fc0 type:MTLDataTypeInt atIndex:0];
            if (n_fc >= 2) [fcv setConstantValue:&fc1 type:MTLDataTypeInt atIndex:1];
            if (n_fc >= 3) [fcv setConstantValue:&fc2 type:MTLDataTypeInt atIndex:2];
            return [lib newFunctionWithName:ns_name constantValues:fcv error:&err];
        }
        return [lib newFunctionWithName:ns_name];
    };
    id<MTLFunction> fn = lookup_fn(lib_quant);
    if (!fn && lib_ops) {
        err = nil;
        fn = lookup_fn(lib_ops);
    }
    if (!fn) {
        std::string msg = err ? std::string(err.localizedDescription.UTF8String) : "not found";
        throw std::runtime_error("MetalCtx: kernel function '" + fn_name + "' load failed: " + msg);
    }

    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;

    id<MTLComputePipelineState> pso = nil;
    if (archive) {
        desc.binaryArchives = @[archive];
        pso = [dev newComputePipelineStateWithDescriptor:desc
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:nil];
        if (pso) {
            ++hits;
            return pso;
        }
    }

    pso = [dev newComputePipelineStateWithDescriptor:desc
                                             options:MTLPipelineOptionNone
                                          reflection:nil
                                               error:&err];
    if (!pso) {
        std::string msg = err ? std::string(err.localizedDescription.UTF8String) : "unknown";
        throw std::runtime_error("MetalCtx: PSO creation failed for '" + fn_name + "': " + msg);
    }
    ++misses;
    if (archive) {
        NSError* aerr = nil;
        if ([archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
            dirty = true;
        }
    }
    return pso;
}

void* MetalCtx::get_pso(const std::string& fn_name) {
    std::lock_guard<std::mutex> lk(impl_->pso_mu);
    auto it = impl_->pso_cache.find(fn_name);
    if (it != impl_->pso_cache.end()) return (__bridge void*)it->second;
    @autoreleasepool {
        auto pso = build_pso_internal(impl_->dev, impl_->lib, impl_->lib_ops, impl_->archive, fn_name, 0, 0, 0, 0,
                                      impl_->archive_dirty, impl_->archive_hits, impl_->archive_misses);
        impl_->pso_cache[fn_name] = pso;
        return (__bridge void*)pso;
    }
}

void* MetalCtx::get_pso_fc1(const std::string& fn_name, int fc0) {
    std::string key = fn_name + "#" + std::to_string(fc0);
    std::lock_guard<std::mutex> lk(impl_->pso_mu);
    auto it = impl_->pso_cache.find(key);
    if (it != impl_->pso_cache.end()) return (__bridge void*)it->second;
    @autoreleasepool {
        auto pso = build_pso_internal(impl_->dev, impl_->lib, impl_->lib_ops, impl_->archive, fn_name, 1, fc0, 0, 0,
                                      impl_->archive_dirty, impl_->archive_hits, impl_->archive_misses);
        impl_->pso_cache[key] = pso;
        return (__bridge void*)pso;
    }
}

void* MetalCtx::get_pso_fc2(const std::string& fn_name, int fc0, int fc1) {
    std::string key = fn_name + "#" + std::to_string(fc0) + "_" + std::to_string(fc1);
    std::lock_guard<std::mutex> lk(impl_->pso_mu);
    auto it = impl_->pso_cache.find(key);
    if (it != impl_->pso_cache.end()) return (__bridge void*)it->second;
    @autoreleasepool {
        auto pso = build_pso_internal(impl_->dev, impl_->lib, impl_->lib_ops, impl_->archive, fn_name, 2, fc0, fc1, 0,
                                      impl_->archive_dirty, impl_->archive_hits, impl_->archive_misses);
        impl_->pso_cache[key] = pso;
        return (__bridge void*)pso;
    }
}

void* MetalCtx::get_pso_fc3(const std::string& fn_name, int fc0, int fc1, int fc2) {
    std::string key = fn_name + "#" + std::to_string(fc0) + "_" + std::to_string(fc1) + "_" + std::to_string(fc2);
    std::lock_guard<std::mutex> lk(impl_->pso_mu);
    auto it = impl_->pso_cache.find(key);
    if (it != impl_->pso_cache.end()) return (__bridge void*)it->second;
    @autoreleasepool {
        auto pso = build_pso_internal(impl_->dev, impl_->lib, impl_->lib_ops, impl_->archive, fn_name, 3, fc0, fc1, fc2,
                                      impl_->archive_dirty, impl_->archive_hits, impl_->archive_misses);
        impl_->pso_cache[key] = pso;
        return (__bridge void*)pso;
    }
}

void MetalCtx::flush_binary_archive() {
    std::lock_guard<std::mutex> lk(impl_->pso_mu);
    if (!impl_->archive || impl_->archive_path.empty()) return;
    if (!impl_->archive_dirty) {
        if (impl_->archive_hits > 0 && !impl_->archive_warm_logged) {
            impl_->archive_warm_logged = true;
            std::fprintf(stderr, "[glimmer-metal] loaded MTLBinaryArchive cache (hits=%d misses=%d)\n",
                         impl_->archive_hits, impl_->archive_misses);
        }
        return;
    }
    @autoreleasepool {
        std::string tmp_path = impl_->archive_path + ".tmp." + std::to_string(getpid());
        NSURL* tmp_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_path.c_str()]];
        NSError* err = nil;
        if ([impl_->archive serializeToURL:tmp_url error:&err]) {
            ::rename(tmp_path.c_str(), impl_->archive_path.c_str());
            impl_->archive_dirty = false;
            impl_->archive_warm_logged = true;
            std::fprintf(stderr, "[glimmer-metal] saved MTLBinaryArchive cache (hits=%d misses=%d)\n",
                         impl_->archive_hits, impl_->archive_misses);
        } else {
            ::unlink(tmp_path.c_str());
        }
    }
}

void MetalCtx::begin_cmd() {
    if (!impl_->cur_cb) {
        impl_->cur_cb = [impl_->queue commandBufferWithUnretainedReferences];
    }
    if (!impl_->cur_enc) {
        impl_->cur_enc = [impl_->cur_cb computeCommandEncoder];
    }
}

void MetalCtx::end_encoder() {
    if (impl_->cur_enc) {
        [impl_->cur_enc endEncoding];
        impl_->cur_enc = nil;
    }
}

id<MTLCommandBuffer> MetalCtx::command_buffer() {
    if (!impl_->cur_cb) {
        impl_->cur_cb = [impl_->queue commandBufferWithUnretainedReferences];
    }
    return impl_->cur_cb;
}

id<MTLComputeCommandEncoder> MetalCtx::encoder() {
    if (!impl_->cur_enc) begin_cmd();
    return impl_->cur_enc;
}

void MetalCtx::commit_async() {
    if (impl_->cur_enc) {
        [impl_->cur_enc endEncoding];
        impl_->cur_enc = nil;
    }
    if (impl_->cur_cb) {
        [impl_->cur_cb commit];
        impl_->last_cb = impl_->cur_cb;
        impl_->cur_cb = nil;
    }
}

void MetalCtx::commit_and_wait() {
    commit_async();
    wait_idle();
}

void MetalCtx::wait_idle() {
    if (impl_->cur_enc || impl_->cur_cb) {
        commit_async();
    }
    if (impl_->last_cb) {
        [impl_->last_cb waitUntilCompleted];
        if (impl_->last_cb.status == MTLCommandBufferStatusError) {
            std::string msg = impl_->last_cb.error
                ? std::string(impl_->last_cb.error.localizedDescription.UTF8String)
                : "MTLCommandBufferStatusError";
            impl_->last_cb = nil;
            throw std::runtime_error("Metal GPU execution failed: " + msg);
        }
        impl_->last_cb = nil;
    }
}

bool MetalCtx::has_open_cmd() const noexcept {
    return impl_->cur_enc != nil || impl_->cur_cb != nil;
}

id<MTLDevice> MetalCtx::device() const noexcept { return impl_->dev; }
id<MTLCommandQueue> MetalCtx::queue() const noexcept { return impl_->queue; }

} // namespace strata::glimmer::metal
