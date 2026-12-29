#pragma once
// engine/src/dsv41/sycl/compat/cublas_v2.h
// Cleanroom Intel SYCL-backed cuBLAS compatibility shim for strata-dsv41.

#include <cuda_runtime.h>
#include <cstddef>

using cublasStatus_t = int;
using cublasHandle_t = void*;

constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
constexpr cublasStatus_t CUBLAS_STATUS_NOT_INITIALIZED = 1;
constexpr cublasStatus_t CUBLAS_STATUS_ALLOC_FAILED = 3;
constexpr cublasStatus_t CUBLAS_STATUS_INVALID_VALUE = 7;
constexpr cublasStatus_t CUBLAS_STATUS_EXECUTION_FAILED = 13;
constexpr cublasStatus_t CUBLAS_STATUS_NOT_SUPPORTED = 15;

enum cublasOperation_t {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2
};

enum cublasComputeType_t {
    CUBLAS_COMPUTE_32F = 68
};

enum cublasGemmAlgo_t {
    CUBLAS_GEMM_DEFAULT = -1,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};

namespace strata::ds4::sycl_rt {
cublasStatus_t blas_create(cublasHandle_t* handle) noexcept;
cublasStatus_t blas_destroy(cublasHandle_t handle) noexcept;
cublasStatus_t blas_set_stream(cublasHandle_t handle, cudaStream_t stream) noexcept;
cublasStatus_t blas_get_stream(cublasHandle_t handle, cudaStream_t* stream) noexcept;
cublasStatus_t blas_set_workspace(cublasHandle_t handle, void* ws, size_t bytes) noexcept;
cublasStatus_t blas_sgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                          int m, int n, int k, const float* alpha,
                          const float* A, int lda, const float* B, int ldb,
                          const float* beta, float* C, int ldc) noexcept;
cublasStatus_t blas_gemm_ex(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                            int m, int n, int k, const void* alpha,
                            const void* A, cudaDataType Atype, int lda,
                            const void* B, cudaDataType Btype, int ldb,
                            const void* beta, void* C, cudaDataType Ctype, int ldc,
                            cublasComputeType_t computeType, cublasGemmAlgo_t algo) noexcept;
}  // namespace strata::ds4::sycl_rt

inline cublasStatus_t cublasCreate(cublasHandle_t* handle) noexcept {
    return strata::ds4::sycl_rt::blas_create(handle);
}
inline cublasStatus_t cublasDestroy(cublasHandle_t handle) noexcept {
    return strata::ds4::sycl_rt::blas_destroy(handle);
}
inline cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t stream) noexcept {
    return strata::ds4::sycl_rt::blas_set_stream(handle, stream);
}
inline cublasStatus_t cublasGetStream(cublasHandle_t handle, cudaStream_t* stream) noexcept {
    return strata::ds4::sycl_rt::blas_get_stream(handle, stream);
}
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void* ws, size_t bytes) noexcept {
    return strata::ds4::sycl_rt::blas_set_workspace(handle, ws, bytes);
}
inline cublasStatus_t cublasSgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                  int m, int n, int k, const float* alpha,
                                  const float* A, int lda, const float* B, int ldb,
                                  const float* beta, float* C, int ldc) noexcept {
    return strata::ds4::sycl_rt::blas_sgemm(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
inline cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                                   int m, int n, int k, const void* alpha,
                                   const void* A, cudaDataType Atype, int lda,
                                   const void* B, cudaDataType Btype, int ldb,
                                   const void* beta, void* C, cudaDataType Ctype, int ldc,
                                   cublasComputeType_t computeType, cublasGemmAlgo_t algo) noexcept {
    return strata::ds4::sycl_rt::blas_gemm_ex(handle, transa, transb, m, n, k, alpha,
                                              A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc,
                                              computeType, algo);
}
