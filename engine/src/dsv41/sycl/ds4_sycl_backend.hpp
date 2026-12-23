// engine/src/dsv41/sycl/ds4_sycl_backend.hpp
// Cleanroom Intel SYCL (Xe2 Battlemage B70/B580 + portable spir64) backend API for DeepSeek-V4.1-Flash-1214.
// Strict per-architecture separation: Xe2_BMG != Xe_LPG != Xe_HPG.
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.
#pragma once

#include "strata/dsv41/mv_arch.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::ds4::sycl_mv {

class SyclBackend {
public:
    SyclBackend() = default;
    ~SyclBackend();
    SyclBackend(const SyclBackend&) = delete;
    SyclBackend& operator=(const SyclBackend&) = delete;

    bool init(int device_index, std::string& err);
    void shutdown();

    bool ready() const noexcept;
    std::string device_name() const;
    uint64_t total_vram_bytes() const noexcept;
    mv::SyclArch arch() const noexcept;
    mv::SyclArchTuning tuning() const noexcept;
    bool vision_use_gpu(mv::VisionMode mode = mv::VisionMode::Auto) const noexcept;

    bool alloc_device(size_t bytes, void** ptr, std::string& err);
    void free_device(void* ptr);
    bool copy_h2d(void* dst, const void* src, size_t bytes);
    bool copy_d2h(void* dst, const void* src, size_t bytes);
    bool sync();

    bool quant_q8_0(const float* d_x, int8_t* d_xq, float* d_xd,
                    uint32_t rows, uint32_t K, double* elapsed_ms = nullptr);

    bool q10_dequant(const uint8_t* d_w, void* d_out, uint32_t rows, uint32_t K,
                     bool out_f16, double* elapsed_ms = nullptr);

    bool gemv_q8(int qtype, const uint8_t* d_w, const int8_t* d_xq, const float* d_xd,
                 float* d_y, uint32_t N, uint32_t K, uint32_t T, double* elapsed_ms = nullptr);

    bool moe_gate_up_q8(int qtype, const uint8_t* d_w1, const uint8_t* d_w3,
                        const int8_t* d_xq, const float* d_xd, float* d_hid,
                        uint32_t FF, uint32_t D, uint32_t T, float limit, double* elapsed_ms = nullptr);

    bool engram_dequant(mv::EngramFormat fmt, const uint8_t* d_rows, const uint8_t* d_scales,
                        float* d_out, uint32_t n_rows, uint32_t hd, uint32_t row_stride,
                        double* elapsed_ms = nullptr);

    bool vision_rmsnorm(const float* d_x, const uint16_t* d_w, uint16_t* d_out,
                        uint32_t rows, uint32_t dim, float eps, double* elapsed_ms = nullptr);
    bool vision_bf16_gemm(const uint16_t* d_a, const uint16_t* d_b, float* d_c,
                          uint32_t M, uint32_t N, uint32_t K, double* elapsed_ms = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::ds4::sycl_mv
