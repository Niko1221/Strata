// engine/src/dsv41/metal/ds4_metal_backend.hpp
// Cleanroom Apple Silicon Metal 3.1/4 backend API for DeepSeek-V4.1-Flash-1214 (strata-dsv41).
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.
#pragma once

#include "strata/dsv41/mv_arch.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::ds4::metal {

struct MetalBuffer {
    void* impl = nullptr;  // id<MTLBuffer> retained
    void* host_ptr = nullptr;
    size_t bytes = 0;
};

class MetalBackend {
public:
    MetalBackend() = default;
    ~MetalBackend();
    MetalBackend(const MetalBackend&) = delete;
    MetalBackend& operator=(const MetalBackend&) = delete;

    /// Initialize Metal device, load compiled metallib (from path or embedded bytes), upload IQ tables.
    bool init(const std::string& metallib_path, std::string& err);
    void shutdown();

    bool ready() const noexcept;
    std::string device_name() const;
    uint64_t unified_memory_bytes() const noexcept;
    mv::MetalArch arch() const noexcept;
    mv::MetalArchTuning tuning() const noexcept;
    bool vision_use_gpu(mv::VisionMode mode = mv::VisionMode::Auto) const noexcept;

    /// Allocate zero-copy UMA shared buffer (MTLResourceStorageModeShared).
    bool alloc_shared(size_t bytes, MetalBuffer& out, std::string& err);
    void free_buffer(MetalBuffer& buf);

    /// Quantize FP32 [rows, K] -> Q8_0 (int8 xq[rows, K], float xd[rows, K/32]).
    bool quant_q8_0(const MetalBuffer& x_f32, MetalBuffer& xq, MetalBuffer& xd,
                    uint32_t rows, uint32_t K, double* elapsed_ms = nullptr);

    /// Dequantize Q1_0 [rows, K] -> FP32 or FP16.
    bool q10_dequant(const MetalBuffer& w, MetalBuffer& out, uint32_t rows, uint32_t K,
                     bool out_f16, double* elapsed_ms = nullptr);

    /// Quantized GEMV: y[T, N] = W[N, K] (qtype) * x_q8[T, K].
    bool gemv_q8(int qtype, const MetalBuffer& w, const MetalBuffer& xq, const MetalBuffer& xd,
                 MetalBuffer& y, uint32_t N, uint32_t K, uint32_t T, double* elapsed_ms = nullptr);

    /// Fused SwiGLU MoE Gate+Up: hid[T, FF] = silu(min(W1*x, lim)) * clamp(W3*x, -lim, lim).
    bool moe_gate_up_q8(int qtype, const MetalBuffer& w1, const MetalBuffer& w3,
                        const MetalBuffer& xq, const MetalBuffer& xd, MetalBuffer& hid,
                        uint32_t FF, uint32_t D, uint32_t T, float limit, double* elapsed_ms = nullptr);

    /// Dequantize Engram rows in any of the 4 formats (MXFP8=0, IQ4_NL=2, BF16=4, Q8_0=5).
    bool engram_dequant(mv::EngramFormat fmt, const MetalBuffer& rows_buf, const MetalBuffer& scales_buf,
                        MetalBuffer& out_f32, uint32_t n_rows, uint32_t hd, uint32_t row_stride,
                        double* elapsed_ms = nullptr);

    /// Cleanroom Vision RMSNorm + BF16 GEMM (GPU default on UMA, CPU override available).
    bool vision_rmsnorm(const MetalBuffer& x_f32, const MetalBuffer& w_bf16, MetalBuffer& out_bf16,
                        uint32_t rows, uint32_t dim, float eps, double* elapsed_ms = nullptr);
    bool vision_bf16_gemm(const MetalBuffer& a_bf16, const MetalBuffer& b_bf16, MetalBuffer& c_f32,
                          uint32_t M, uint32_t N, uint32_t K, double* elapsed_ms = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::ds4::metal
