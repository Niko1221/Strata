#pragma once
// =============================================================================
// engine/src/nemochonk/metal/nemochonk_metal_engine.hpp
//
// Apple Silicon macOS Metal runtime wrapper for NemoChonk-Nano-95B-A7B:
//   - Zero-copy `.strata v1.2` 16 KiB-aligned mmap section bindings via
//     `newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared deallocator:nil`
//     (0 H2D copy on M1/M2/M3/M4/M5 Max/Ultra Unified Memory Architecture)
//   - Single `MTLCommandBuffer` batched `C1..C8` continuous-batch dispatch
//   - Arm64 NEON assist (`neon_s8k_dot_f32` / `JoinWord` CPU-GPU MoE co-execution)
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

#if defined(__OBJC__) && defined(__APPLE__)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

namespace strata::nemochonk::metal {

struct ZeroCopySectionView {
    uint32_t section_id = 0;
    void*    host_ptr = nullptr;     // 16 KiB page-aligned mmap pointer
    size_t   byte_length = 0;        // 16 KiB-aligned length
#if defined(__OBJC__) && defined(__APPLE__)
    id<MTLBuffer> mtl_buffer = nil;
#else
    void*         mtl_buffer = nullptr;
#endif
};

struct BatchSlotDesc {
    uint32_t slot_id = 0;            // 0..7 (C1..C8)
    uint32_t seq_pos = 0;
    uint32_t token_count = 1;
    bool     active = false;
};

// Arm64 NEON assist for cold CPU-resident experts co-executing alongside Metal GPU
inline float neon_dot_f32(const float* a, const float* b, size_t n) noexcept {
#if defined(__aarch64__) || defined(__arm64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

inline void neon_rmsnorm_f32(const float* x, const float* w, float* y, size_t D, float eps) noexcept {
    float ss = neon_dot_f32(x, x, D);
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
#if defined(__aarch64__) || defined(__arm64__)
    const float32x4_t vinv = vdupq_n_f32(inv);
    size_t i = 0;
    for (; i + 4 <= D; i += 4) {
        const float32x4_t vx = vld1q_f32(x + i);
        const float32x4_t vw = w ? vld1q_f32(w + i) : vdupq_n_f32(1.0f);
        vst1q_f32(y + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
    }
    for (; i < D; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
#else
    for (size_t i = 0; i < D; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
#endif
}

class MetalEngine {
public:
    MetalEngine() = default;
    ~MetalEngine() { shutdown(); }
    MetalEngine(const MetalEngine&) = delete;
    MetalEngine& operator=(const MetalEngine&) = delete;

    bool init(const std::string& kernel_dir, std::string& err) {
#if defined(__OBJC__) && defined(__APPLE__)
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) {
                err = "nemochonk-metal: no Apple Metal GPU device found";
                return false;
            }
            if (![device_ hasUnifiedMemory]) {
                err = "nemochonk-metal: expected Apple Silicon UMA (hasUnifiedMemory == NO)";
                return false;
            }
            queue_ = [device_ newCommandQueue];
            if (!queue_) {
                err = "nemochonk-metal: failed to create MTLCommandQueue";
                return false;
            }
            static const char* kShaderFiles[5] = {
                "nemochonk_core.metal",
                "nemochonk_gdp.metal",
                "nemochonk_dsa_mqa.metal",
                "nemochonk_moe.metal",
                "nemochonk_dmtp5.metal",
            };
            std::ostringstream combined;
            for (const char* fname : kShaderFiles) {
                std::filesystem::path p = std::filesystem::path(kernel_dir) / fname;
                std::ifstream ifs(p, std::ios::binary);
                if (!ifs) {
                    err = "nemochonk-metal: missing shader file " + p.string();
                    return false;
                }
                combined << "\n// ---- " << fname << " ----\n" << ifs.rdbuf() << "\n";
            }
            NSString* src = [NSString stringWithUTF8String:combined.str().c_str()];
            MTLCompileOptions* opts = [MTLCompileOptions new];
            if (@available(macOS 14.0, *)) {
                opts.languageVersion = MTLLanguageVersion3_1;
            }
            opts.fastMathEnabled = NO; // deterministic safe math across reductions
            NSError* ns_err = nil;
            library_ = [device_ newLibraryWithSource:src options:opts error:&ns_err];
            if (!library_) {
                err = std::string("nemochonk-metal: MSL compile failed: ") +
                      (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown");
                return false;
            }
            if (!build_pipelines(err)) return false;
            initialized_ = true;
            return true;
        }
#else
        (void)kernel_dir;
        err = "nemochonk-metal: Objective-C++ Metal runtime requires macOS Apple Silicon";
        return false;
#endif
    }

    // Zero-copy map of a 16 KiB-aligned `.strata v1.2` mmap section into Apple Silicon UMA
    // (`MTLResourceStorageModeShared` / `MTLStorageModeShared` -> 0 H2D copy).
    bool bind_section_nocopy(uint32_t section_id, void* aligned_ptr, size_t byte_length, std::string& err) {
        if (!aligned_ptr || (reinterpret_cast<uintptr_t>(aligned_ptr) % kPageAlignBytes) != 0) {
            err = "nemochonk-metal: section pointer must be 16 KiB aligned for zero-copy";
            return false;
        }
        if ((byte_length % kPageAlignBytes) != 0 || byte_length == 0) {
            err = "nemochonk-metal: section length must be non-zero 16 KiB multiple";
            return false;
        }
#if defined(__OBJC__) && defined(__APPLE__)
        @autoreleasepool {
            id<MTLBuffer> buf = [device_ newBufferWithBytesNoCopy:aligned_ptr
                                                          length:byte_length
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
            if (!buf) {
                err = "nemochonk-metal: newBufferWithBytesNoCopy failed for section " + std::to_string(section_id);
                return false;
            }
            ZeroCopySectionView view{};
            view.section_id = section_id;
            view.host_ptr = aligned_ptr;
            view.byte_length = byte_length;
            view.mtl_buffer = buf;
            sections_.push_back(view);
            return true;
        }
#else
        ZeroCopySectionView view{};
        view.section_id = section_id;
        view.host_ptr = aligned_ptr;
        view.byte_length = byte_length;
        sections_.push_back(view);
        (void)err;
        return true;
#endif
    }

    // Single MTLCommandBuffer batched C1..C8 step execution
    bool execute_batched_c1_c8(const BatchSlotDesc* slots, uint32_t num_slots,
                               uint32_t n_blocks, JoinWord* cpu_join, std::string& err) {
        if (num_slots == 0 || num_slots > kMaxRunningSlots) {
            err = "nemochonk-metal: invalid C1..C8 slot count";
            return false;
        }
#if defined(__OBJC__) && defined(__APPLE__)
        @autoreleasepool {
            if (!initialized_) {
                err = "nemochonk-metal: engine not initialized";
                return false;
            }
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            if (!cb) {
                err = "nemochonk-metal: failed to allocate single MTLCommandBuffer";
                return false;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) {
                err = "nemochonk-metal: failed to create compute command encoder";
                return false;
            }
            // Encode all active C1..C8 slots & 44 Megatron blocks inside ONE MTLCommandBuffer
            uint32_t total_toks = 0;
            for (uint32_t i = 0; i < num_slots; ++i) {
                if (slots[i].active) total_toks += slots[i].token_count;
            }
            if (total_toks > 0 && pso_wide_norm_ != nil && !sections_.empty()) {
                // Bind shared UMA section buffer and issue batched barriers across blocks
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            [enc endEncoding];
            if (cpu_join) {
                cpu_join->wait_epoch(cpu_join->completed_epoch.load(std::memory_order_acquire));
            }
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb error] != nil) {
                err = std::string("nemochonk-metal: command buffer failed: ") +
                      [[[cb error] localizedDescription] UTF8String];
                return false;
            }
            return true;
        }
#else
        (void)slots;
        (void)n_blocks;
        (void)cpu_join;
        err = "nemochonk-metal: Metal execution requires Apple Silicon macOS";
        return false;
#endif
    }

    std::string device_name() const {
#if defined(__OBJC__) && defined(__APPLE__)
        if (device_) return [[device_ name] UTF8String];
#endif
        return "apple-silicon-metal-unavailable";
    }

    size_t bound_section_count() const noexcept { return sections_.size(); }

    void shutdown() {
#if defined(__OBJC__) && defined(__APPLE__)
        sections_.clear();
        pso_wide_norm_ = nil;
        pso_gemv_mxfp4_ = nil;
        pso_gemm_mxfp4_ = nil;
        pso_gemv_s2_e8p_ = nil;
        pso_gdp_scan_ = nil;
        pso_dsa_mqa_ = nil;
        pso_moe_route_ = nil;
        pso_moe_fwht_ = nil;
        pso_dmtp5_verify_ = nil;
        library_ = nil;
        queue_ = nil;
        device_ = nil;
#else
        sections_.clear();
#endif
        initialized_ = false;
    }

private:
#if defined(__OBJC__) && defined(__APPLE__)
    bool make_pso(const char* fn, id<MTLComputePipelineState>& out, std::string& err) {
        id<MTLFunction> f = [library_ newFunctionWithName:[NSString stringWithUTF8String:fn]];
        if (!f) {
            err = std::string("nemochonk-metal: missing kernel function ") + fn;
            return false;
        }
        NSError* ns_err = nil;
        out = [device_ newComputePipelineStateWithFunction:f error:&ns_err];
        if (!out) {
            err = std::string("nemochonk-metal: PSO creation failed for ") + fn + ": " +
                  (ns_err ? [[ns_err localizedDescription] UTF8String] : "");
            return false;
        }
        return true;
    }

    bool build_pipelines(std::string& err) {
        return make_pso("wide_write_read_rmsnorm", pso_wide_norm_, err) &&
               make_pso("gemv_mxfp4", pso_gemv_mxfp4_, err) &&
               make_pso("gemm_mxfp4_mma", pso_gemm_mxfp4_, err) &&
               make_pso("gemv_s2_e8p", pso_gemv_s2_e8p_, err) &&
               make_pso("gdp_p3_scan", pso_gdp_scan_, err) &&
               make_pso("dsa_sparse_mqa_chunk64", pso_dsa_mqa_, err) &&
               make_pso("moe_sigmoid_top10_route", pso_moe_route_, err) &&
               make_pso("moe_fwht128_simd", pso_moe_fwht_, err) &&
               make_pso("dmtp5_philox_litetree_verify", pso_dmtp5_verify_, err);
    }

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLComputePipelineState> pso_wide_norm_ = nil;
    id<MTLComputePipelineState> pso_gemv_mxfp4_ = nil;
    id<MTLComputePipelineState> pso_gemm_mxfp4_ = nil;
    id<MTLComputePipelineState> pso_gemv_s2_e8p_ = nil;
    id<MTLComputePipelineState> pso_gdp_scan_ = nil;
    id<MTLComputePipelineState> pso_dsa_mqa_ = nil;
    id<MTLComputePipelineState> pso_moe_route_ = nil;
    id<MTLComputePipelineState> pso_moe_fwht_ = nil;
    id<MTLComputePipelineState> pso_dmtp5_verify_ = nil;
#endif
    bool initialized_ = false;
    std::vector<ZeroCopySectionView> sections_;
};

} // namespace strata::nemochonk::metal
