#pragma once
// engine/src/glimmer/metal/glimmer_metal_ctx.h
// Cleanroom Apple Silicon Metal 3/4 runtime for strata-glimmer:
// - Embedded .metallib loader (zero runtime shader-path fragility)
// - Persistent MTLBinaryArchive disk cache (instant warm startup across runs)
// - Apple GPU family detection (M1..M5 / Metal 4)
// - Shared UMA zero-copy MTLBuffer pool & single-command-buffer batching

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace strata::glimmer::metal {

struct MetalDeviceCaps {
    std::string gpu_name;
    std::string os_version;
    uint64_t phys_mem_bytes = 0;
    uint64_t rec_working_set_bytes = 0;
    int apple_family = 7;          // 7=M1, 8=M2, 9=M3/M4, 10=M5+
    bool has_metal4 = false;
    bool has_bfloat16 = false;
    bool has_simdgroup_mm = true;
    int max_threads_per_tg = 1024;
    int tg_mem_bytes = 32768;
};

struct MetalBuf {
    void* mtl_buf = nullptr;       // bridged id<MTLBuffer> (retained via MetalCtx)
    void* cpu_ptr = nullptr;       // [buf contents] for UMA StorageModeShared
    size_t bytes = 0;
    bool valid() const noexcept { return mtl_buf != nullptr; }
};

class MetalCtx {
public:
    MetalCtx();
    ~MetalCtx();

    MetalCtx(const MetalCtx&) = delete;
    MetalCtx& operator=(const MetalCtx&) = delete;

    const MetalDeviceCaps& caps() const noexcept { return caps_; }

    // Allocate a zero-copy UMA shared Metal buffer (owned by this ctx until free_buf or ~MetalCtx).
    MetalBuf alloc_shared(size_t bytes, bool zero_init = false);
    MetalBuf upload_shared(const void* src, size_t bytes);
    void free_buf(MetalBuf& buf);
    size_t total_allocated_bytes() const noexcept { return total_alloc_bytes_; }
    const MetalBuf& iq_tables_buf() const noexcept { return iq_tables_buf_; }

    // Pipeline state lookup (cached in RAM + backed by persistent MTLBinaryArchive on disk).
    void* get_pso(const std::string& fn_name);
    void* get_pso_fc1(const std::string& fn_name, int fc0);
    void* get_pso_fc2(const std::string& fn_name, int fc0, int fc1);
    void* get_pso_fc3(const std::string& fn_name, int fc0, int fc1, int fc2);
    void flush_binary_archive();

    // Command buffer / compute encoder lifecycle (batches full forward pass into 1 CB!).
    void begin_cmd();
    void end_encoder();
    void commit_and_wait();
    void commit_async();
    void wait_idle();
    bool has_open_cmd() const noexcept;

#ifdef __OBJC__
    id<MTLDevice> device() const noexcept;
    id<MTLCommandQueue> queue() const noexcept;
    id<MTLCommandBuffer> command_buffer();
    id<MTLComputeCommandEncoder> encoder();
    static inline id<MTLBuffer> as_buf(const MetalBuf& b) noexcept {
        return (__bridge id<MTLBuffer>)b.mtl_buf;
    }
    static inline id<MTLComputePipelineState> as_pso(void* p) noexcept {
        return (__bridge id<MTLComputePipelineState>)p;
    }
#endif

private:
    struct Impl;
    Impl* impl_ = nullptr;
    MetalDeviceCaps caps_;
    MetalBuf iq_tables_buf_;
    size_t total_alloc_bytes_ = 0;
};

} // namespace strata::glimmer::metal
