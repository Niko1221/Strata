// Own dequantisation kernels and the dense fp16 GEMM (see dense_gemm.hpp). Clean-room, from FORMAT-SPEC.md.
#include "dense_gemm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>

#include "../own/iq4_xs.cuh"

namespace strata::xing4_0::pgemm {

namespace {

constexpr int kF32 = 0, kF16 = 1, kQ8_0 = 8, kQ4_K = 12, kQ6_K = 14, kIQ4_XS = 23, kBF16 = 30;

constexpr __host__ __device__ int block_elems(int t) { return t == kQ8_0 ? 32 : 256; }
constexpr __host__ __device__ int block_bytes(int t) {
    return t == kQ8_0 ? 34 : (t == kQ4_K ? 144 : (t == kQ6_K ? 210 : 136));
}

__device__ __forceinline__ float h2f(const std::uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(p[0] | (p[1] << 8))));
}

/// The elements of one unit of a row: Q8_0 block (32), Q4_K sub-block (32), Q6_K sub-block (16), as float32.
template <int TYPE>
__device__ __forceinline__ void decode_unit(const std::uint8_t* rowp, long u, float* v) {
    if constexpr (TYPE == kQ8_0) {
        const std::uint8_t* b = rowp + u * 34;
        const float d = h2f(b);
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(b[2 + i])));
    } else if constexpr (TYPE == kQ4_K) {
        const std::uint8_t* b = rowp + (u >> 3) * 144;
        const int j = static_cast<int>(u & 7), g = j >> 1, h = j & 1;
        const float d = h2f(b), dmin = h2f(b + 2);
        const std::uint8_t* sc = b + 4;
        int s, m;
        if (j < 4) {
            s = sc[j] & 63;
            m = sc[j + 4] & 63;
        } else {
            s = (sc[j + 4] & 15) + 16 * (sc[j - 4] >> 6);
            m = (sc[j + 4] >> 4) + 16 * (sc[j] >> 6);
        }
        const float ds = __fmul_rn(d, static_cast<float>(s)), mm = __fmul_rn(dmin, static_cast<float>(m));
        const std::uint8_t* qs = b + 16 + 32 * g;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int q = h == 0 ? (qs[l] & 15) : (qs[l] >> 4);
            v[l] = __fsub_rn(__fmul_rn(ds, static_cast<float>(q)), mm);
        }
    } else if constexpr (TYPE == kQ6_K) {
        const std::uint8_t* b = rowp + (u >> 4) * 210;
        const int s16 = static_cast<int>(u & 15), n = s16 >> 3, p = (s16 & 7) >> 1, hh = s16 & 1;
        const float d = h2f(b + 208);
        const float ds = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(b[192 + s16])));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int l = 16 * hh + i;
            const int lo = p < 2 ? (b[64 * n + 32 * (p & 1) + l] & 15) : (b[64 * n + 32 * (p & 1) + l] >> 4);
            const int hi = (b[128 + 32 * n + l] >> (2 * p)) & 3;
            v[i] = __fmul_rn(ds, static_cast<float>(lo + 16 * hi - 32));
        }
    } else {
        const std::uint8_t* b = rowp + (u >> 3) * 136;
        const int ib = static_cast<int>(u & 7);
        const float d = h2f(b);
        const unsigned sh = b[2] | (b[3] << 8);
        const int lo = (b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0f;
        const int hi = (sh >> (2 * ib)) & 3;
        const float ds = __fmul_rn(d, static_cast<float>((lo | (hi << 4)) - 32));
        const std::uint8_t* qs = b + 8 + 16 * ib;
#pragma unroll
        for (int l = 0; l < 16; ++l) {
            v[l] = __fmul_rn(ds, static_cast<float>(own::iq4_xs::value(qs[l] & 0x0f)));
            v[l + 16] = __fmul_rn(ds, static_cast<float>(own::iq4_xs::value(qs[l] >> 4)));
        }
    }
}

template <int TYPE>
constexpr __host__ __device__ int unit_elems() { return TYPE == kQ6_K ? 16 : 32; }

template <int TYPE, bool HALF>
__global__ void dq_k(const std::uint8_t* __restrict__ w, long row0, long rows, long cols, void* dst, bool vec) {
    constexpr int N = unit_elems<TYPE>();
    const long upr = cols / N;
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * upr) return;
    const long r = i / upr, u = i - r * upr;
    const std::uint8_t* rowp = w + (row0 + r) * (cols / block_elems(TYPE)) * block_bytes(TYPE);
    float v[N];
    decode_unit<TYPE>(rowp, u, v);
    if constexpr (HALF) {
        unsigned short* o = static_cast<unsigned short*>(dst) + r * cols + u * N;
        unsigned int pk[N / 2];
#pragma unroll
        for (int k = 0; k < N / 2; ++k)
            pk[k] = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(v[2 * k]))) |
                    (static_cast<unsigned int>(__half_as_ushort(__float2half_rn(v[2 * k + 1]))) << 16);
        if (vec) {
#pragma unroll
            for (int k = 0; k < N / 8; ++k)
                reinterpret_cast<uint4*>(o)[k] = make_uint4(pk[4 * k], pk[4 * k + 1], pk[4 * k + 2], pk[4 * k + 3]);
        } else {
#pragma unroll
            for (int k = 0; k < N / 2; ++k) {
                o[2 * k] = static_cast<unsigned short>(pk[k] & 0xffffu);
                o[2 * k + 1] = static_cast<unsigned short>(pk[k] >> 16);
            }
        }
    } else {
        float* o = static_cast<float*>(dst) + r * cols + u * N;
#pragma unroll
        for (int k = 0; k < N; ++k) o[k] = v[k];
    }
}

template <int TYPE, bool HALF>
__global__ void dq_simple_k(const void* __restrict__ w, long row0, long rows, long cols, void* dst) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const long src = row0 * cols + i;
    float v;
    if constexpr (TYPE == kF32) v = static_cast<const float*>(w)[src];
    else if constexpr (TYPE == kF16) v = __half2float(static_cast<const __half*>(w)[src]);
    else v = __uint_as_float(static_cast<unsigned int>(static_cast<const unsigned short*>(w)[src]) << 16);
    if constexpr (HALF) static_cast<__half*>(dst)[i] = __float2half_rn(v);
    else static_cast<float*>(dst)[i] = v;
}

template <int TYPE, bool HALF>
bool launch_q(const void* w, long row0, long rows, long cols, void* dst, cudaStream_t st) {
    constexpr int N = unit_elems<TYPE>();
    if (cols % block_elems(TYPE) != 0) return false;
    const long units = rows * (cols / N);
    const bool vec = HALF && (reinterpret_cast<std::uintptr_t>(dst) & 15) == 0;   // cols % 32 == 0: every unit stays 16-byte aligned
    dq_k<TYPE, HALF><<<static_cast<unsigned>((units + 127) / 128), 128, 0, st>>>(static_cast<const std::uint8_t*>(w), row0, rows, cols, dst, vec);
    return true;
}

template <int TYPE, bool HALF>
bool launch_simple(const void* w, long row0, long rows, long cols, void* dst, cudaStream_t st) {
    const long n = rows * cols;
    dq_simple_k<TYPE, HALF><<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(w, row0, rows, cols, dst);
    return true;
}

template <bool HALF>
bool dequant_dispatch(int type, const void* w, long row0, long rows, long cols, void* dst, cudaStream_t st) {
    if (rows <= 0 || cols <= 0 || w == nullptr || dst == nullptr) return false;
    switch (type) {
        case kQ8_0: return launch_q<kQ8_0, HALF>(w, row0, rows, cols, dst, st);
        case kQ4_K: return launch_q<kQ4_K, HALF>(w, row0, rows, cols, dst, st);
        case kQ6_K: return launch_q<kQ6_K, HALF>(w, row0, rows, cols, dst, st);
        case kIQ4_XS: return launch_q<kIQ4_XS, HALF>(w, row0, rows, cols, dst, st);
        case kF32: return launch_simple<kF32, HALF>(w, row0, rows, cols, dst, st);
        case kF16: return launch_simple<kF16, HALF>(w, row0, rows, cols, dst, st);
        case kBF16: return launch_simple<kBF16, HALF>(w, row0, rows, cols, dst, st);
        default: return false;
    }
}

}  // namespace

bool dequant_supported(int type) {
    return type == kQ8_0 || type == kQ4_K || type == kQ6_K || type == kIQ4_XS || type == kF32 || type == kF16 ||
           type == kBF16;
}

bool dequant_f32(int type, const void* w, std::int64_t row0, std::int64_t rows, std::int64_t cols, float* dst, void* stream) {
    return dequant_dispatch<false>(type, w, row0, rows, cols, dst, static_cast<cudaStream_t>(stream));
}

bool dequant_f16(int type, const void* w, std::int64_t row0, std::int64_t rows, std::int64_t cols, std::uint16_t* dst, void* stream) {
    return dequant_dispatch<true>(type, w, row0, rows, cols, dst, static_cast<cudaStream_t>(stream));
}

struct DenseGemm::Impl {
    cublasHandle_t h = nullptr;
    cudaStream_t stream = nullptr;
    std::uint16_t* scratch = nullptr;
    std::int64_t scratch_elems = 0;
    ~Impl() {
        if (h != nullptr) cublasDestroy(h);
    }
};

DenseGemm::DenseGemm() : p_(new Impl()) {}
DenseGemm::~DenseGemm() = default;

bool DenseGemm::init_external(void* stream, void* wscratch, std::int64_t wscratch_elems, void* workspace, std::size_t ws_bytes,
                              std::string& err) {
    Impl& s = *p_;
    if (s.h != nullptr) {
        cublasDestroy(s.h);
        s.h = nullptr;
    }
    if (wscratch == nullptr || wscratch_elems <= 0) {
        err = "DenseGemm: no weight scratch";
        return false;
    }
    // cuBLAS allocates a small internal workspace when it creates a handle.  With a 57-slot expert pool the free
    // VRAM can be a few MiB; failing cublasCreate there leaves the handle path poisoned for the next (large)
    // prompt, even after the pool is lent.  Decline cleanly before touching cuBLAS so short chunks use matvecs
    // and a later long prompt can still bring up a fresh handle.
    {
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && free_bytes < (64ull << 20)) {
            err = "DenseGemm: only " + std::to_string(free_bytes >> 20) +
                  " MiB free; skipping the cuBLAS handle";
            return false;
        }
    }
    // Clear any pending CUDA error first: a sticky status makes cublasCreate report NOT_INITIALIZED.
    (void) cudaGetLastError();
    cublasStatus_t rc = cublasCreate(&s.h);
    if (rc != CUBLAS_STATUS_SUCCESS) {
        std::size_t free_bytes = 0, total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);
        std::fprintf(stderr, "DenseGemm: cublasCreate failed (%d), free %zu of %zu MiB; retrying\n",
                     static_cast<int>(rc), free_bytes >> 20, total_bytes >> 20);
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        rc = cublasCreate(&s.h);
    }
    if (rc != CUBLAS_STATUS_SUCCESS) {
        err = "DenseGemm: cublasCreate failed, status " + std::to_string(static_cast<int>(rc));
        s.h = nullptr;
        return false;
    }
    s.stream = static_cast<cudaStream_t>(stream);
    cublasSetStream(s.h, s.stream);
    if (workspace != nullptr && ws_bytes > 0) cublasSetWorkspace(s.h, workspace, ws_bytes);
    s.scratch = static_cast<std::uint16_t*>(wscratch);
    s.scratch_elems = wscratch_elems;
    return true;
}

bool DenseGemm::native(const std::uint16_t* x16, int type, const void* w, float* y, int T, std::int64_t n_out, std::int64_t n_in) {
    Impl& s = *p_;
    if (s.h == nullptr || x16 == nullptr || w == nullptr || y == nullptr || T <= 0 || n_out <= 0 || n_in <= 0) return false;
    if (!dequant_supported(type) || n_in > 2147483647ll || n_out > 2147483647ll) return false;
    const std::int64_t rows_per = s.scratch_elems / n_in;
    if (rows_per <= 0) return false;
    const float one = 1.f, zero = 0.f;
    for (std::int64_t r0 = 0; r0 < n_out; r0 += rows_per) {
        const std::int64_t nr = n_out - r0 < rows_per ? n_out - r0 : rows_per;
        if (!dequant_f16(type, w, r0, nr, n_in, s.scratch, s.stream)) return false;
        const cublasStatus_t rc = cublasGemmEx(s.h, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(nr), T, static_cast<int>(n_in), &one, s.scratch,
                                               CUDA_R_16F, static_cast<int>(n_in), x16, CUDA_R_16F, static_cast<int>(n_in), &zero, y + r0,
                                               CUDA_R_32F, static_cast<int>(n_out), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (rc != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

}  // namespace strata::xing4_0::pgemm
