// Workaround for the ROCm 10.2.0a20260930 Windows wheels: rocBLAS/hipBLAS crashes on the host for hipblasGemmEx and
// hipblasSgemm when m == 1 or n == 1 on a Radeon 780M (gfx1103) (issue #9113). m, n >= 2 give correct results; the
// crash does not depend on the output type, which operand is the singleton, or the operand order.
//
// The wrappers pad the singleton side to 2 in a per-stream device scratch buffer, run the same GEMM at size 2 and copy
// back only the real rows/columns. They use host API calls only (stream-ordered copies, no new kernels), so every
// translation unit that includes cublas_v2.h gets the workaround. STRATA_HIP_GEMV_PAD=0 calls hipBLAS directly.
//
// Remove this once the Windows ROCm runtime handles size-1 GEMMs on its own.
#pragma once

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace strata_hip_pad {

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HIP_GEMV_PAD");
        return !(v && v[0] == '0');
    }();
    return on;
}

inline size_t type_bytes(hipDataType t) {
    switch (t) {
        case HIP_R_64F: return 8;
        case HIP_R_32F: case HIP_R_32I: return 4;
        case HIP_R_16F: case HIP_R_16BF: return 2;
        case HIP_R_8I: case HIP_R_8U: return 1;
        default: return 0;
    }
}

// One growing device buffer per stream: calls on one stream are ordered, so reuse is safe.
inline void* scratch(hipStream_t s, size_t bytes) {
    struct Buf {
        void* p = nullptr;
        size_t n = 0;
    };
    static std::mutex mu;
    static std::unordered_map<hipStream_t, Buf> bufs;
    std::lock_guard<std::mutex> lock(mu);
    Buf& b = bufs[s];
    if (b.n >= bytes) return b.p;
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cs) == hipSuccess && cs != hipStreamCaptureStatusNone) return nullptr;   // no allocation inside a capture
    const size_t want = bytes < ((size_t) 64 << 20) ? ((size_t) 64 << 20) : bytes;
    void* p = nullptr;
    if (b.p) {
        (void) hipStreamSynchronize(s);
        (void) hipFree(b.p);
        b.p = nullptr;
        b.n = 0;
    }
    if (hipMalloc(&p, want) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    b.p = p;
    b.n = want;
    return p;
}

struct Padded {
    bool ok = false;
    hipStream_t s = nullptr;
    int m2 = 0, n2 = 0, lda2 = 0, ldb2 = 0;
    hipblasOperation_t ta2 = HIPBLAS_OP_N, tb2 = HIPBLAS_OP_N;
    const void* a2 = nullptr;
    const void* b2 = nullptr;
    void* c2 = nullptr;
};

// Builds the padded operands. op(A) is m x k, op(B) is k x n, C is m x n (column-major, leading dimension ldc).
inline Padded prepare(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k,
                      const void* a, size_t ea, int lda, const void* b, size_t eb, int ldb, const void* c, size_t ec, int ldc) {
    Padded p;
    if (hipblasGetStream(h, &p.s) != HIPBLAS_STATUS_SUCCESS) return p;
    p.m2 = m == 1 ? 2 : m;
    p.n2 = n == 1 ? 2 : n;
    const size_t bytes_a = m == 1 ? 2 * (size_t) k * ea : 0;
    const size_t bytes_b = n == 1 ? 2 * (size_t) k * eb : 0;
    const size_t bytes_c = (size_t) p.m2 * (size_t) p.n2 * ec;
    auto up = [](size_t x) { return (x + 255) & ~(size_t) 255; };
    char* base = (char*) scratch(p.s, up(bytes_a) + up(bytes_b) + up(bytes_c));
    if (!base) return p;
    char* a2 = base;
    char* b2 = base + up(bytes_a);
    char* c2 = b2 + up(bytes_b);
    const hipMemcpyKind dd = hipMemcpyDeviceToDevice;
    if (m == 1) {   // row 0 of op(A), written twice as a transposed (k x 2) operand
        if (ta == HIPBLAS_OP_N) {
            if (hipMemcpy2DAsync(a2, ea, a, (size_t) lda * ea, ea, (size_t) k, dd, p.s) != hipSuccess) return p;
        } else if (hipMemcpyAsync(a2, a, (size_t) k * ea, dd, p.s) != hipSuccess) {
            return p;
        }
        if (hipMemcpyAsync(a2 + (size_t) k * ea, a2, (size_t) k * ea, dd, p.s) != hipSuccess) return p;
        p.a2 = a2;
        p.ta2 = HIPBLAS_OP_T;
        p.lda2 = k;
    } else {
        p.a2 = a;
        p.ta2 = ta;
        p.lda2 = lda;
    }
    if (n == 1) {   // column 0 of op(B), written twice as a (k x 2) operand
        if (tb == HIPBLAS_OP_N) {
            if (hipMemcpyAsync(b2, b, (size_t) k * eb, dd, p.s) != hipSuccess) return p;
        } else if (hipMemcpy2DAsync(b2, eb, b, (size_t) ldb * eb, eb, (size_t) k, dd, p.s) != hipSuccess) {
            return p;
        }
        if (hipMemcpyAsync(b2 + (size_t) k * eb, b2, (size_t) k * eb, dd, p.s) != hipSuccess) return p;
        p.b2 = b2;
        p.tb2 = HIPBLAS_OP_N;
        p.ldb2 = k;
    } else {
        p.b2 = b;
        p.tb2 = tb;
        p.ldb2 = ldb;
    }
    // C's m x n block in, for beta != 0 (the padding row/column is never read back)
    if (hipMemcpy2DAsync(c2, (size_t) p.m2 * ec, c, (size_t) ldc * ec, (size_t) m * ec, (size_t) n, dd, p.s) != hipSuccess) return p;
    p.c2 = c2;
    p.ok = true;
    return p;
}

inline hipblasStatus_t finish(const Padded& p, void* c, size_t ec, int ldc, int m, int n, hipblasStatus_t st) {
    if (st != HIPBLAS_STATUS_SUCCESS) return st;
    if (hipMemcpy2DAsync(c, (size_t) ldc * ec, p.c2, (size_t) p.m2 * ec, (size_t) m * ec, (size_t) n, hipMemcpyDeviceToDevice, p.s) != hipSuccess)
        return HIPBLAS_STATUS_EXECUTION_FAILED;
    return st;
}

inline hipblasStatus_t gemm_ex(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k,
                               const void* alpha, const void* a, hipDataType at, int lda, const void* b, hipDataType bt,
                               int ldb, const void* beta, void* c, hipDataType ct, int ldc, hipblasComputeType_t comp,
                               hipblasGemmAlgo_t algo) {
    const size_t ea = type_bytes(at), eb = type_bytes(bt), ec = type_bytes(ct);
    if ((m == 1 || n == 1) && m > 0 && n > 0 && k > 0 && ea && eb && ec && enabled()) {
        const Padded p = prepare(h, ta, tb, m, n, k, a, ea, lda, b, eb, ldb, c, ec, ldc);
        if (p.ok) {
            return finish(p, c, ec, ldc, m, n,
                          hipblasGemmEx(h, p.ta2, p.tb2, p.m2, p.n2, k, alpha, p.a2, at, p.lda2, p.b2, bt, p.ldb2,
                                        beta, p.c2, ct, p.m2, comp, algo));
        }
    }
    return hipblasGemmEx(h, ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c, ct, ldc, comp, algo);
}

inline hipblasStatus_t sgemm(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k,
                             const float* alpha, const float* a, int lda, const float* b, int ldb, const float* beta,
                             float* c, int ldc) {
    if ((m == 1 || n == 1) && m > 0 && n > 0 && k > 0 && enabled()) {
        const Padded p = prepare(h, ta, tb, m, n, k, a, sizeof(float), lda, b, sizeof(float), ldb, c, sizeof(float), ldc);
        if (p.ok) {
            return finish(p, c, sizeof(float), ldc, m, n,
                          hipblasSgemm(h, p.ta2, p.tb2, p.m2, p.n2, k, alpha, (const float*) p.a2, p.lda2,
                                       (const float*) p.b2, p.ldb2, beta, (float*) p.c2, p.m2));
        }
    }
    return hipblasSgemm(h, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

}  // namespace strata_hip_pad
