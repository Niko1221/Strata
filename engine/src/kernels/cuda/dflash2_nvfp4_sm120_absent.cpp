// src/kernels/cuda/dflash2_nvfp4_sm120_absent.cpp - Fallback stub when sm_120a/sm_121a is not in CUDA_ARCHITECTURES.
//
// MIT License
// Copyright (c) 2026 Strata contributors
#include "strata/kernels/dflash2_nvfp4_sm120.hpp"

#include <stdexcept>

namespace strata::kernels {

bool df2_nvfp4_sm120_available() noexcept { return false; }

bool df2_nvfp4_head_type_supported(int) noexcept { return false; }

void df2_nvfp4_repack_q4(const void*, void*, float*, int, int, void*) {
    throw std::runtime_error("df2_nvfp4_repack_q4: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_repack_head(const void*, int, void*, float*, int, int, void*) {
    throw std::runtime_error("df2_nvfp4_repack_head: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_quant_rows(const float*, int, int, void*, void*) {
    throw std::runtime_error("df2_nvfp4_quant_rows: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_quant_rows_head(const float*, int, int, void*, void*) {
    throw std::runtime_error("df2_nvfp4_quant_rows_head: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_quant_planar_int8(const int8_t*, const float*, int, int, void*, void*) {
    throw std::runtime_error("df2_nvfp4_quant_planar_int8: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_rms_quant(const float*, const float*, float*, int, int, float, void*, int8_t*, float*, void*) {
    throw std::runtime_error("df2_nvfp4_rms_quant: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_conv_quant(const float*, const float*, int, const float*, int, int, int, void*, void*) {
    throw std::runtime_error("df2_nvfp4_conv_quant: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_conv_rms_quant(const float*, const float*, int, const float*, float*, const float*, float*, int, int, int,
                              float, void*, bool, void*, void*) {
    throw std::runtime_error("df2_nvfp4_conv_rms_quant: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_attn_merge(const float*, const int32_t*, int, int, void*, void*) {
    throw std::runtime_error("df2_nvfp4_attn_merge: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_gemm(const Df2Nvfp4Mat*, int, const void*, int, int, void*) {
    throw std::runtime_error("df2_nvfp4_gemm: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_gate_up_swiglu(const void*, const float*, const void*, const float*, const void*, int, int, int, void*,
                              void*) {
    throw std::runtime_error("df2_nvfp4_gate_up_swiglu: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_head_topk(const void*, const float*, const void*, int, int, const int32_t*, int, uint32_t*, float*,
                         int32_t*, void*) {
    throw std::runtime_error("df2_nvfp4_head_topk: sm_120a/sm_121a kernels not compiled");
}

void df2_nvfp4_gemm_fp4(const Df2Nvfp4Mat*, int, const void*, int, int, void*) {
    throw std::runtime_error("df2_nvfp4_gemm_fp4: sm_120a/sm_121a kernels not compiled");
}

}  // namespace strata::kernels
