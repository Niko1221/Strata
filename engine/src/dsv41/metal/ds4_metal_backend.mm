// engine/src/dsv41/metal/ds4_metal_backend.mm
// Cleanroom Apple Silicon Metal 3.1/4 runtime & kernel dispatch for DeepSeek-V4.1-Flash-1214.
// Baseline arm64 ONLY (zero +i8mm flags for M1..M5 safety).
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ds4_metal_backend.hpp"

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#if defined(DS4_METAL_EMBED_LIB)
#include "ds4_mv_metallib_embedded.h"
#endif

#include <cstring>
#include <unordered_map>

namespace strata::ds4::metal {

namespace {

struct Ds4MetalIqTablesHost {
    uint64_t iq1s_grid[2048];
    uint64_t iq2s_grid[1024];
    uint64_t iq2xs_grid[512];
    uint64_t iq2xxs_grid[256];
    uint32_t iq3s_grid[512];
    uint32_t iq3xxs_grid[256];
    uint8_t  ksigns_iq2xs[128];
    int8_t   kvalues_iq4nl[16];
    int8_t   kvalues_fp4[16];
    uint8_t  pad[16];
};

struct QuantQ8Params { uint32_t rows, K; };
struct GemvParams    { uint32_t N, K, T, row_bytes; };
struct GateUpParams  { uint32_t FF, D, T, row_bytes; float limit; };
struct DequantParams { uint32_t rows, K, row_bytes, out_f16; };
struct EngramDeqParams { uint32_t n_rows, hd, fmt, row_stride; };
struct VisionNormParams { uint32_t rows, dim; float eps; };
struct VisionGemmParams { uint32_t M, N, K; };

struct PipeKey {
    std::string name;
    int qt = 0;
    bool operator==(const PipeKey& o) const { return qt == o.qt && name == o.name; }
};
struct PipeKeyHash {
    size_t operator()(const PipeKey& k) const {
        return std::hash<std::string>{}(k.name) ^ (static_cast<size_t>(k.qt) * 2654435761u);
    }
};

}  // namespace

struct MetalBackend::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLBuffer> iq_tables = nil;
    std::string dev_name;
    uint64_t mem_bytes = 0;
    mv::MetalArch arch = mv::MetalArch::Unknown;
    mv::MetalArchTuning tuning = mv::metal_arch_tuning(mv::MetalArch::Unknown);
    std::unordered_map<PipeKey, id<MTLComputePipelineState>, PipeKeyHash> pipes;

    id<MTLComputePipelineState> get_pipe(const char* fn_name, int qt, bool use_qt, std::string* err_out = nullptr) {
        PipeKey key{fn_name, use_qt ? qt : -1};
        auto it = pipes.find(key);
        if (it != pipes.end()) return it->second;

        @autoreleasepool {
            NSError* err = nil;
            id<MTLFunction> fn = nil;
            NSString* ns_name = [NSString stringWithUTF8String:fn_name];
            if (use_qt) {
                MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
                int32_t qt_val = qt;
                [fcv setConstantValue:&qt_val type:MTLDataTypeInt atIndex:0];
                fn = [library newFunctionWithName:ns_name constantValues:fcv error:&err];
            } else {
                fn = [library newFunctionWithName:ns_name];
            }
            if (!fn) {
                if (err_out) *err_out = std::string("Metal function missing: ") + fn_name;
                return nil;
            }
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                if (err_out) {
                    *err_out = std::string("Metal PSO failed for ") + fn_name + ": " +
                               (err ? [[err localizedDescription] UTF8String] : "unknown");
                }
                return nil;
            }
            pipes[key] = pso;
            return pso;
        }
    }
};

MetalBackend::~MetalBackend() { shutdown(); }

bool MetalBackend::init(const std::string& metallib_path, std::string& err) {
    shutdown();
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            err = "No Apple Metal device available";
            return false;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            err = "Failed to create MTLCommandQueue";
            return false;
        }

        NSError* ns_err = nil;
        id<MTLLibrary> lib = nil;
        if (!metallib_path.empty()) {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
            lib = [dev newLibraryWithURL:url error:&ns_err];
        }
#if defined(DS4_METAL_EMBED_LIB)
        if (!lib) {
            dispatch_data_t data = dispatch_data_create(
                kDs4MvMetallibBytes, kDs4MvMetallibSize, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            lib = [dev newLibraryWithData:data error:&ns_err];
        }
#endif
        if (!lib) {
            err = std::string("Failed to load Metal library: ") +
                  (ns_err ? [[ns_err localizedDescription] UTF8String] : metallib_path);
            return false;
        }

        // Populate DeviceIqTables from Strata's cleanroom generated strata-quant-common.h.
        id<MTLBuffer> tbl_buf = [dev newBufferWithLength:sizeof(Ds4MetalIqTablesHost)
                                                 options:MTLResourceStorageModeShared];
        if (!tbl_buf) {
            err = "Failed to allocate Metal IQ tables buffer";
            return false;
        }
        auto* tbl = static_cast<Ds4MetalIqTablesHost*>([tbl_buf contents]);
        std::memset(tbl, 0, sizeof(*tbl));
        std::memcpy(tbl->iq1s_grid, iq1s_grid, sizeof(tbl->iq1s_grid));
        std::memcpy(tbl->iq2s_grid, iq2s_grid, sizeof(tbl->iq2s_grid));
        std::memcpy(tbl->iq2xs_grid, iq2xs_grid, sizeof(tbl->iq2xs_grid));
        std::memcpy(tbl->iq2xxs_grid, iq2xxs_grid, sizeof(tbl->iq2xxs_grid));
        std::memcpy(tbl->iq3s_grid, iq3s_grid, sizeof(tbl->iq3s_grid));
        std::memcpy(tbl->iq3xxs_grid, iq3xxs_grid, sizeof(tbl->iq3xxs_grid));
        std::memcpy(tbl->ksigns_iq2xs, ksigns_iq2xs, sizeof(tbl->ksigns_iq2xs));
        std::memcpy(tbl->kvalues_iq4nl, kvalues_iq4nl, sizeof(tbl->kvalues_iq4nl));
        std::memcpy(tbl->kvalues_fp4, kvalues_fp4, sizeof(tbl->kvalues_fp4));

        impl_ = new Impl();
        impl_->device = dev;
        impl_->queue = q;
        impl_->library = lib;
        impl_->iq_tables = tbl_buf;
        impl_->dev_name = [[dev name] UTF8String];
        impl_->mem_bytes = static_cast<uint64_t>([[NSProcessInfo processInfo] physicalMemory]);
        impl_->arch = mv::classify_metal_device_name(impl_->dev_name.c_str());
        impl_->tuning = mv::metal_arch_tuning(impl_->arch);
        return true;
    }
}

void MetalBackend::shutdown() {
    if (!impl_) return;
    delete impl_;
    impl_ = nullptr;
}

bool MetalBackend::ready() const noexcept { return impl_ != nullptr; }
std::string MetalBackend::device_name() const { return impl_ ? impl_->dev_name : ""; }
uint64_t MetalBackend::unified_memory_bytes() const noexcept { return impl_ ? impl_->mem_bytes : 0; }
mv::MetalArch MetalBackend::arch() const noexcept { return impl_ ? impl_->arch : mv::MetalArch::Unknown; }
mv::MetalArchTuning MetalBackend::tuning() const noexcept { return impl_ ? impl_->tuning : mv::metal_arch_tuning(mv::MetalArch::Unknown); }
bool MetalBackend::vision_use_gpu(mv::VisionMode mode) const noexcept {
    return mv::resolve_vision_use_gpu(mode, unified_memory_bytes(), true);
}

bool MetalBackend::alloc_shared(size_t bytes, MetalBuffer& out, std::string& err) {
    out = MetalBuffer{};
    if (!impl_) { err = "MetalBackend not initialized"; return false; }
    const size_t alloc_sz = bytes > 0 ? bytes : 16u;
    id<MTLBuffer> b = [impl_->device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
    if (!b) { err = "newBufferWithLength failed"; return false; }
    out.impl = (__bridge_retained void*)b;
    out.host_ptr = [b contents];
    out.bytes = bytes;
    return true;
}

void MetalBackend::free_buffer(MetalBuffer& buf) {
    if (buf.impl) {
        id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)buf.impl;
        (void)b;
        buf.impl = nullptr;
        buf.host_ptr = nullptr;
        buf.bytes = 0;
    }
}

static inline id<MTLBuffer> as_mtl(const MetalBuffer& b) {
    return (__bridge id<MTLBuffer>)b.impl;
}

bool MetalBackend::quant_q8_0(const MetalBuffer& x_f32, MetalBuffer& xq, MetalBuffer& xd,
                              uint32_t rows, uint32_t K, double* elapsed_ms) {
    if (!impl_ || (K % 32u) != 0) return false;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipe("ds4_mv_quant_q8_0", 0, false);
        if (!pso) return false;
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        QuantQ8Params p{rows, K};
        [enc setBuffer:as_mtl(x_f32) offset:0 atIndex:0];
        [enc setBuffer:as_mtl(xq)    offset:0 atIndex:1];
        [enc setBuffer:as_mtl(xd)    offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(K / 32u, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (elapsed_ms) *elapsed_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return [cb status] == MTLCommandBufferStatusCompleted;
    }
}

bool MetalBackend::q10_dequant(const MetalBuffer& w, MetalBuffer& out, uint32_t rows, uint32_t K,
                               bool out_f16, double* elapsed_ms) {
    if (!impl_ || (K % 128u) != 0) return false;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipe("ds4_mv_q10_dequant", 0, false);
        if (!pso) return false;
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        DequantParams p{rows, K, static_cast<uint32_t>(mv::qtype_row_bytes(mv::kQtQ1_0, K)), out_f16 ? 1u : 0u};
        [enc setBuffer:as_mtl(w) offset:0 atIndex:0];
        [enc setBuffer:as_mtl(out) offset:0 atIndex:1];
        [enc setBuffer:as_mtl(out) offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(K, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (elapsed_ms) *elapsed_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return [cb status] == MTLCommandBufferStatusCompleted;
    }
}

bool MetalBackend::gemv_q8(int qtype, const MetalBuffer& w, const MetalBuffer& xq, const MetalBuffer& xd,
                           MetalBuffer& y, uint32_t N, uint32_t K, uint32_t T, double* elapsed_ms) {
    if (!impl_) return false;
    const size_t rb = mv::qtype_row_bytes(qtype, K);
    if (rb == 0) return false;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipe("ds4_mv_gemv_q8", qtype, true);
        if (!pso) return false;
        const uint32_t sgs = static_cast<uint32_t>(qtype == mv::kQtQ1_0 ? impl_->tuning.q10_sgs_per_tg
                                                                        : impl_->tuning.gemv_sgs_per_tg);
        const uint32_t tgs_x = (N + sgs - 1u) / sgs;
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        GemvParams p{N, K, T, static_cast<uint32_t>(rb)};
        [enc setBuffer:as_mtl(w) offset:0 atIndex:0];
        [enc setBuffer:as_mtl(xq) offset:0 atIndex:1];
        [enc setBuffer:as_mtl(xd) offset:0 atIndex:2];
        [enc setBuffer:as_mtl(y) offset:0 atIndex:3];
        [enc setBuffer:impl_->iq_tables offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, T, 1)
            threadsPerThreadgroup:MTLSizeMake(sgs * 32u, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (elapsed_ms) *elapsed_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return [cb status] == MTLCommandBufferStatusCompleted;
    }
}

bool MetalBackend::moe_gate_up_q8(int qtype, const MetalBuffer& w1, const MetalBuffer& w3,
                                  const MetalBuffer& xq, const MetalBuffer& xd, MetalBuffer& hid,
                                  uint32_t FF, uint32_t D, uint32_t T, float limit, double* elapsed_ms) {
    if (!impl_) return false;
    const size_t rb = mv::qtype_row_bytes(qtype, D);
    if (rb == 0) return false;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipe("ds4_mv_moe_gate_up_q8", qtype, true);
        if (!pso) return false;
        const uint32_t sgs = static_cast<uint32_t>(qtype == mv::kQtQ1_0 ? impl_->tuning.q10_sgs_per_tg
                                                                        : impl_->tuning.gemv_sgs_per_tg);
        const uint32_t tgs_x = (FF + sgs - 1u) / sgs;
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        GateUpParams p{FF, D, T, static_cast<uint32_t>(rb), limit};
        [enc setBuffer:as_mtl(w1) offset:0 atIndex:0];
        [enc setBuffer:as_mtl(w3) offset:0 atIndex:1];
        [enc setBuffer:as_mtl(xq) offset:0 atIndex:2];
        [enc setBuffer:as_mtl(xd) offset:0 atIndex:3];
        [enc setBuffer:as_mtl(hid) offset:0 atIndex:4];
        [enc setBuffer:impl_->iq_tables offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tgs_x, T, 1)
            threadsPerThreadgroup:MTLSizeMake(sgs * 32u, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (elapsed_ms) *elapsed_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return [cb status] == MTLCommandBufferStatusCompleted;
    }
}

bool MetalBackend::engram_dequant(mv::EngramFormat fmt, const MetalBuffer& rows_buf, const MetalBuffer& scales_buf,
                                  MetalBuffer& out_f32, uint32_t n_rows, uint32_t hd, uint32_t row_stride,
                                  double* elapsed_ms) {
    if (!impl_) return false;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipe("ds4_mv_engram_dequant", 0, false);
        if (!pso) return false;
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        EngramDeqParams p{n_rows, hd, static_cast<uint32_t>(fmt), row_stride};
        [enc setBuffer:as_mtl(rows_buf) offset:0 atIndex:0];
        [enc setBuffer:(scales_buf.impl ? as_mtl(scales_buf) : as_mtl(rows_buf)) offset:0 atIndex:1];
        [enc setBuffer:as_mtl(out_f32) offset:0 atIndex:2];
        [enc setBuffer:impl_->iq_tables offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        const uint32_t tg_x = (hd >= 256u) ? 256u : hd;
        [enc dispatchThreads:MTLSizeMake(hd, n_rows, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (elapsed_ms) *elapsed_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return [cb status] == MTLCommandBufferStatusCompleted;
    }
}

bool MetalBackend::vision_rmsnorm(const MetalBuffer& x_f32, const MetalBuffer& w_bf16, MetalBuffer& out_bf16,
                                  uint32_t rows, uint32_t dim, float eps, double* elapsed_ms) {
    if (!impl_) return false;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipe("ds4_mv_vision_rmsnorm", 0, false);
        if (!pso) return false;
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        VisionNormParams p{rows, dim, eps};
        [enc setBuffer:as_mtl(x_f32) offset:0 atIndex:0];
        [enc setBuffer:as_mtl(w_bf16) offset:0 atIndex:1];
        [enc setBuffer:as_mtl(out_bf16) offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (elapsed_ms) *elapsed_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return [cb status] == MTLCommandBufferStatusCompleted;
    }
}

bool MetalBackend::vision_bf16_gemm(const MetalBuffer& a_bf16, const MetalBuffer& b_bf16, MetalBuffer& c_f32,
                                    uint32_t M, uint32_t N, uint32_t K, double* elapsed_ms) {
    if (!impl_) return false;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipe("ds4_mv_vision_bf16_gemm", 0, false);
        if (!pso) return false;
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        VisionGemmParams p{M, N, K};
        [enc setBuffer:as_mtl(a_bf16) offset:0 atIndex:0];
        [enc setBuffer:as_mtl(b_bf16) offset:0 atIndex:1];
        [enc setBuffer:as_mtl(c_f32) offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (elapsed_ms) *elapsed_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        return [cb status] == MTLCommandBufferStatusCompleted;
    }
}

}  // namespace strata::ds4::metal
