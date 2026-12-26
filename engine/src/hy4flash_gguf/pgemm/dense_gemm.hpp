// Strata's own dequantisation kernels and dense fp16 GEMM for the Hy4-Flash GGUF engine (clean-room: written from
// phaseA-tests/hy4gguf/FORMAT-SPEC.md; the only third-party code involved is NVIDIA's cuBLAS).
//
//  * dequant_f16 / dequant_f32: rows of a Q8_0 / Q4_K / Q6_K (and F32, F16, BF16) matrix into fp16 / float32.
//    A weight is evaluated in float32 exactly as FORMAT-SPEC.md defines it and rounded once to nearest-even
//    (fp16) or left as the float32 (the products d*sc*q and dmin*m of the K-quants are exact in float32, Q8_0's d*q too; Q6_K's
//    d*sc*q is one correctly rounded product), so the float32 result equals float32(exact float64 value).
//  * DenseGemm: y[T][n_out] = x16[T][n_in] * W^T for a quantised W, as dequantise-to-fp16 into a scratch (our kernel) followed by one
//    cuBLAS GEMM (fp16 inputs, fp32 accumulation, fp32 output). Slabs of rows when the scratch is smaller than the matrix.
//    Precision: each weight and each activation is rounded to fp16 (2^-11 relative), so the result differs from the exact
//    product by up to ~1e-3 of sum|w x| (rms ~1e-4); relative to the product of the fp16-rounded inputs it is within
//    1e-5 of sum|terms| (fp32 accumulation).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::hy4_flash::pgemm {

/// GGUF type ids handled: F32 0, F16 1, Q8_0 8, Q4_K 12, Q6_K 14, BF16 30.
bool dequant_supported(int type);

/// Rows [row0, row0 + rows) of the [*, cols] matrix `w` (type as above; `w` points at row 0) as float32, row-major [rows][cols].
/// Returns false (and launches nothing) for an unsupported type or a `cols` that is not a whole number of blocks.
bool dequant_f32(int type, const void* w, std::int64_t row0, std::int64_t rows, std::int64_t cols, float* dst, void* stream);

/// The same as fp16 bit patterns (round to nearest even).
bool dequant_f16(int type, const void* w, std::int64_t row0, std::int64_t rows, std::int64_t cols, std::uint16_t* dst, void* stream);

class DenseGemm {
public:
    DenseGemm();
    ~DenseGemm();
    DenseGemm(const DenseGemm&) = delete;
    DenseGemm& operator=(const DenseGemm&) = delete;
    /// `wscratch` holds `wscratch_elems` fp16 values (the dequantised rows), `workspace` is cuBLAS's. Both are the caller's.
    bool init_external(void* stream, void* wscratch, std::int64_t wscratch_elems, void* workspace, std::size_t ws_bytes,
                       std::string& err);
    /// Rebind the existing cuBLAS handle to a different CUDA stream without destroying/recreating it.
    bool set_stream(void* stream);
    /// x16: [T][n_in] fp16 token-major. y: [T][n_out] float32. Returns false when it cannot run (type, scratch smaller than one row).
    bool native(const std::uint16_t* x16, int type, const void* w, float* y, int T, std::int64_t n_out, std::int64_t n_in);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::hy4_flash::pgemm
