// engine/src/dsv41/hip/ds4_hip_backend.hpp
// Cleanroom AMD HIP Wave32 backend API for DeepSeek-V4.1-Flash-1214 (strata-dsv41).
// Strict 4-architecture separation: RDNA4 (gfx120x) != RDNA3 (gfx110x) != RDNA35 (gfx115x) != RDNA2 (gfx103x).
// Works on both Linux HIP and Windows HIP.
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.
#pragma once

#include "strata/dsv41/mv_arch.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::ds4::hip {

class HipBackend {
public:
    HipBackend() = default;
    ~HipBackend();
    HipBackend(const HipBackend&) = delete;
    HipBackend& operator=(const HipBackend&) = delete;

    bool init(int device_id, std::string& err);
    void shutdown();

    bool ready() const noexcept;
    int device_id() const noexcept;
    std::string device_name() const;
    std::string gcn_arch_name() const;
    uint64_t total_vram_bytes() const noexcept;
    mv::HipArch arch() const noexcept;
    mv::HipArchTuning tuning() const noexcept;
    bool vision_use_gpu(mv::VisionMode mode = mv::VisionMode::Auto) const noexcept;

    bool alloc_device(size_t bytes, void** ptr, std::string& err);
    void free_device(void* ptr);
    bool copy_h2d(void* dst, const void* src, size_t bytes);
    bool copy_d2h(void* dst, const void* src, size_t bytes);
    bool sync();

    /// Quantize FP32 [rows, K] -> Q8_0 (int8 xq[rows, K], float xd[rows, K/32]).
    bool quant_q8_0(const float* d_x, int8_t* d_xq, float* d_xd,
                    uint32_t rows, uint32_t K, double* elapsed_ms = nullptr);

    /// Dequantize Q1_0 [rows, K] -> FP32 or FP16 bits.
    bool q10_dequant(const uint8_t* d_w, void* d_out, uint32_t rows, uint32_t K,
                     bool out_f16, double* elapsed_ms = nullptr);

    /// Quantized GEMV: y[T, N] = W[N, K] (qtype) * x_q8[T, K].
    bool gemv_q8(int qtype, const uint8_t* d_w, const int8_t* d_xq, const float* d_xd,
                 float* d_y, uint32_t N, uint32_t K, uint32_t T, double* elapsed_ms = nullptr);

    /// Fused SwiGLU MoE Gate+Up: hid[T, FF] = silu(min(W1*x, lim)) * clamp(W3*x, -lim, lim).
    bool moe_gate_up_q8(int qtype, const uint8_t* d_w1, const uint8_t* d_w3,
                        const int8_t* d_xq, const float* d_xd, float* d_hid,
                        uint32_t FF, uint32_t D, uint32_t T, float limit, double* elapsed_ms = nullptr);

    /// All-4-format Engram dequantizer (MXFP8=0, IQ4_NL=2, BF16=4, Q8_0=5).
    bool engram_dequant(mv::EngramFormat fmt, const uint8_t* d_rows, const uint8_t* d_scales,
                        float* d_out, uint32_t n_rows, uint32_t hd, uint32_t row_stride,
                        double* elapsed_ms = nullptr);

    /// Cleanroom Vision RMSNorm + BF16 GEMM.
    bool vision_rmsnorm(const float* d_x, const uint16_t* d_w, uint16_t* d_out,
                        uint32_t rows, uint32_t dim, float eps, double* elapsed_ms = nullptr);
    bool vision_bf16_gemm(const uint16_t* d_a, const uint16_t* d_b, float* d_c,
                          uint32_t M, uint32_t N, uint32_t K, double* elapsed_ms = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::ds4::hip
