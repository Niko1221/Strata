// Workaround for the ROCm 10.2.0a20260930 Windows wheels: rocBLAS/hipBLAS crashes on the host for hipblasGemmEx and
// hipblasSgemm when m == 1 or n == 1 on a Radeon 780M (gfx1103) (issue #9113). m, n >= 2 give correct results; the
// crash does not depend on the output type, which operand is the singleton, or the operand order.
//
// The wrappers pad the singleton side to 2 in a device scratch buffer, run the same GEMM at size 2 and copy back only
// the real rows/columns. They use host API calls only (stream-ordered copies, no new kernels), so every translation unit
// that includes cublas_v2.h gets the workaround. It is on for gfx1103 only; STRATA_HIP_GEMV_PAD=1 forces it on any
// device and STRATA_HIP_GEMV_PAD=0 calls hipBLAS directly.
//
// Scratch lifetime:
//  - a plain call uses one growing buffer per device and stream; its lock is held until the whole copy / GEMM / copy-back
//    sequence is enqueued, so two host threads sharing a stream cannot interleave;
//  - a call recorded into a graph gets a buffer of its own, owned by that graph through a HIP user object: the graph can
//    be replayed at any time on any stream, and the buffer is reused only after the graph and its execs are destroyed.
//
// Remove this once the Windows ROCm runtime handles size-1 GEMMs on its own.
#pragma once

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include <utility>

namespace strata_hip_pad {

inline int device_of(hipStream_t s) {
    hipDevice_t d = 0;
    const bool implicit = s == nullptr || s == hipStreamPerThread;   // both follow the current device
    if ((implicit ? hipGetDevice(&d) : hipStreamGetDevice(s, &d)) != hipSuccess) {
        (void) hipGetLastError();
        return -1;
    }
    return d;
}

inline bool affected(int dev) {
    static std::mutex mu;
    static std::map<int, bool> known;
    std::lock_guard<std::mutex> lock(mu);
    const auto it = known.find(dev);
    if (it != known.end()) return it->second;
    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return known[dev] = std::strncmp(prop.gcnArchName, "gfx1103", 7) == 0;
}

inline bool enabled(hipStream_t s) {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_HIP_GEMV_PAD");
        return !v || !v[0] ? -1 : v[0] == '0' ? 0 : 1;
    }();
    return mode >= 0 ? mode == 1 : affected(device_of(s));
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

// Plain calls: one growing buffer per (device, stream). The null stream is a different queue on every device, and
// hipStreamPerThread a different one on every thread.
struct Live {
    std::mutex mu;
    void* p = nullptr;
    size_t n = 0;
};

inline Live& live_buffer(int dev, hipStream_t s) {
    static std::mutex mu;
    static std::map<std::tuple<int, hipStream_t, std::thread::id>, Live> bufs;
    const std::thread::id t = s == hipStreamPerThread ? std::this_thread::get_id() : std::thread::id();
    std::lock_guard<std::mutex> lock(mu);
    return bufs[std::make_tuple(dev, s, t)];   // map nodes do not move
}

// hipMalloc / hipFree / synchronize are refused inside a stream capture and invalidate the graph being recorded (ours, or
// another thread's in global mode) unless this thread is in relaxed capture mode.
struct Relaxed {
    hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
    Relaxed() { (void) hipThreadExchangeStreamCaptureMode(&mode); }
    ~Relaxed() { (void) hipThreadExchangeStreamCaptureMode(&mode); }
};

inline void* live_scratch(Live& b, hipStream_t s, size_t bytes) {   // the caller holds b.mu
    if (b.n >= bytes) return b.p;
    const Relaxed relaxed;
    const size_t want = bytes < ((size_t) 64 << 20) ? ((size_t) 64 << 20) : bytes;
    if (b.p) {
        (void) hipStreamSynchronize(s);   // only plain calls ever use this buffer, so the stream holds every reference
        (void) hipFree(b.p);
        b.p = nullptr;
        b.n = 0;
    }
    void* p = nullptr;
    if (hipMalloc(&p, want) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    b.p = p;
    b.n = want;
    return p;
}

// Recorded calls: buffers whose graph is gone wait here for the next capture. Leaked on purpose: a graph may be destroyed
// during process teardown.
struct Pool {
    std::mutex mu;
    std::multimap<std::pair<int, size_t>, void*> free;
};

inline Pool& pool() {
    static Pool* const p = new Pool;
    return *p;
}

struct Owned {
    int dev;
    size_t n;
    void* p;
};

inline void release(void* user) {   // user-object destructor: no HIP calls allowed here
    Owned* o = static_cast<Owned*>(user);
    {
        std::lock_guard<std::mutex> lock(pool().mu);
        pool().free.emplace(std::make_pair(o->dev, o->n), o->p);
    }
    delete o;
}

inline void* captured_scratch(int dev, hipStream_t s, size_t bytes) {
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    unsigned long long id = 0;
    hipGraph_t graph = nullptr;
    const hipGraphNode_t* deps = nullptr;
    size_t ndeps = 0;
    if (hipStreamGetCaptureInfo_v2(s, &cs, &id, &graph, &deps, &ndeps) != hipSuccess || !graph) return nullptr;
    const size_t want = (bytes + 4095) & ~(size_t) 4095;
    void* p = nullptr;
    {
        std::lock_guard<std::mutex> lock(pool().mu);
        const auto it = pool().free.find(std::make_pair(dev, want));
        if (it != pool().free.end()) {
            p = it->second;
            pool().free.erase(it);
        }
    }
    if (!p) {
        const Relaxed relaxed;
        if (hipMalloc(&p, want) != hipSuccess) {
            (void) hipGetLastError();
            return nullptr;
        }
    }
    Owned* o = new Owned{dev, want, p};
    hipUserObject_t obj = nullptr;
    if (hipUserObjectCreate(&obj, o, release, 1, hipUserObjectNoDestructorSync) != hipSuccess) {
        release(o);
        return nullptr;
    }
    if (hipGraphRetainUserObject(graph, obj, 1, hipGraphUserObjectMove) != hipSuccess) {
        (void) hipUserObjectRelease(obj, 1);   // runs release()
        return nullptr;
    }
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
    std::unique_lock<std::mutex> hold;   // the live buffer's lock, until the copy-back is enqueued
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
    const size_t bytes = up(bytes_a) + up(bytes_b) + up(bytes_c);
    const int dev = device_of(p.s);
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(p.s, &cs) != hipSuccess) (void) hipGetLastError();
    char* base = nullptr;
    if (cs == hipStreamCaptureStatusActive) {
        base = (char*) captured_scratch(dev, p.s, bytes);
    } else {
        Live& b = live_buffer(dev, p.s);
        p.hold = std::unique_lock<std::mutex>(b.mu);
        base = (char*) live_scratch(b, p.s, bytes);
    }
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
    hipStream_t s = nullptr;
    if ((m == 1 || n == 1) && m > 0 && n > 0 && k > 0 && ea && eb && ec && hipblasGetStream(h, &s) == HIPBLAS_STATUS_SUCCESS && enabled(s)) {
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
    hipStream_t s = nullptr;
    if ((m == 1 || n == 1) && m > 0 && n > 0 && k > 0 && hipblasGetStream(h, &s) == HIPBLAS_STATUS_SUCCESS && enabled(s)) {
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
