// mc5_hip.cu — Accelerated MiniCPM5 AMD HIP (gfx1200 RDNA4 Wave32) backend with:
//   * GPU-side SIGMOID top-k router (zero host syncs when all experts are in VRAM)
//   * Fused MoE gate+up+SwiGLU and down+combine kernels (80 -> 5 launches/layer)
//   * Vectorized Wave32 DPP GEMV kernels (Q4_K, Q6_K, Q8_0, F16, BF16, F32)
//   * Fused Q+K+V+Gate, fused dense/shared SwiGLU, fused residual+RMSNorm, fused RoPE+FP16 KV
//   * Persistent CPU worker pool + row-parallel AVX2 cold experts overlapped with GPU hot experts
// Compiles cleanly as CPU-only when MC5_ENABLE_HIP is not defined.
#include "mc5_hip.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

#ifdef MC5_ENABLE_HIP
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <unordered_map>
#include "mc5_hip_kernels.cuh"
#endif

namespace strata::mc5 {

namespace {

uint64_t detect_system_ram_mib() {
#if defined(__linux__)
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    while (f >> key >> kb) {
        if (key == "MemTotal:") return kb / 1024;
        std::string rest;
        std::getline(f, rest);
    }
#endif
    return 65536;  // safe fallback
}

// Persistent low-latency CPU worker pool for hybrid cold-expert execution.
class CpuWorkerPool {
public:
    explicit CpuWorkerPool(int max_workers = 16) {
        const int hw = std::max(1, (int)std::thread::hardware_concurrency());
        n_workers_ = std::clamp(hw, 1, max_workers);
        for (int tid = 1; tid < n_workers_; ++tid) {
            threads_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~CpuWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
    }

    int num_workers() const noexcept { return n_workers_; }

    template <typename Fn>
    void parallel_for(Fn&& fn) {
        if (n_workers_ <= 1) {
            fn(0, 1);
            return;
        }
        auto* ctx = &fn;
        auto thunk = [](void* p, int tid, int nw) {
            (*static_cast<Fn*>(p))(tid, nw);
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ctx_ = ctx;
            fn_ptr_ = thunk;
            remaining_.store(n_workers_ - 1, std::memory_order_release);
            ++gen_;
        }
        cv_.notify_all();

        fn(0, n_workers_);

        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) > 0) {
            if (++spins > 4000) std::this_thread::yield();
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            void (*fn)(void*, int, int) = nullptr;
            void* ctx = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stop_) return;
                fn = fn_ptr_;
                ctx = fn_ctx_;
            }
            fn(ctx, tid, n_workers_);
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_workers_ = 1;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    void* fn_ctx_ = nullptr;
    void (*fn_ptr_)(void*, int, int) = nullptr;
    std::atomic<int> remaining_{0};
};

}  // namespace

#ifdef MC5_ENABLE_HIP

namespace {

#define HIP_CHECK(expr)                                                                 \
    do {                                                                                \
        hipError_t _e = (expr);                                                         \
        if (_e != hipSuccess) {                                                         \
            err = std::string("HIP error at ") + #expr + ": " + hipGetErrorString(_e); \
            return false;                                                               \
        }                                                                               \
    } while (0)

#define HIPBLAS_CHECK(expr)                                                                       \
    do {                                                                                          \
        hipblasStatus_t _bs = (expr);                                                             \
        if (_bs != HIPBLAS_STATUS_SUCCESS) {                                                      \
            err = std::string("hipBLAS error at ") + #expr + ": code " + std::to_string((int)_bs);\
            return false;                                                                         \
        }                                                                                         \
    } while (0)

__device__ __forceinline__ float wsum32(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
#else
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
#endif
}

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}

__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
#else
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
#endif
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t* p) {
    __half h;
    __builtin_memcpy(&h, p, 2);
    return __half2float(h);
}

__device__ __forceinline__ float2 ld_f16x2_f32(const uint8_t* p) {
    __half2 h;
    __builtin_memcpy(&h, p, 4);
    return __half22float2(h);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ int sub32_bytes(uint32_t x) {
    return static_cast<int>((x + 0x60606060u) ^ 0x80808080u);
}

__device__ __forceinline__ float dot_i8x4_f4(int qv, const float4& xv) {
    float s = static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv))) * xv.x;
    s = fmaf(static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 8))), xv.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 16))), xv.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qv >> 24))), xv.w, s);
    return s;
}

__device__ __forceinline__ size_t dev_row_bytes(uint32_t type, size_t n_cols) {
    switch (type) {
        case GGML_F32: return n_cols * 4;
        case GGML_F16: return n_cols * 2;
        case GGML_BF16: return n_cols * 2;
        case GGML_Q8_0: return (n_cols / 32) * 34;
        case GGML_Q4_K: return (n_cols / 256) * 144;
        case GGML_Q6_K: return (n_cols / 256) * 210;
        default: return 0;
    }
}

// ============================================================================
// Vectorized Wave32 Warp Dot Primitives (R rows in parallel, K-split capable)
// ============================================================================

template <int R>
__device__ __forceinline__ void warp_dot_f32(
    const uint8_t* const (&wr)[R], int n_cols, const float* __restrict__ x,
    int lane, int k_start, int k_step, float (&acc)[R]) {
    const int n4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i4 = k_start * 32 + lane; i4 < n4; i4 += k_step * 32) {
        const float4 xv = __ldg(x4 + i4);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4 wv = *reinterpret_cast<const float4*>(wr[r] + (size_t)i4 * 16);
            acc[r] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[r]))));
        }
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + k_start * 32 + lane; i < n_cols; i += k_step * 32) {
        const float xv = __ldg(x + i);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = fmaf(reinterpret_cast<const float*>(wr[r])[i], xv, acc[r]);
        }
    }
}

template <int R>
__device__ __forceinline__ void warp_dot_f16(
    const uint8_t* const (&wr)[R], int n_cols, const float* __restrict__ x,
    int lane, int k_start, int k_step, float (&acc)[R]) {
    const int n4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i4 = k_start * 32 + lane; i4 < n4; i4 += k_step * 32) {
        const float4 xv = __ldg(x4 + i4);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)i4 * 8;
            const float2 w0 = ld_f16x2_f32(p);
            const float2 w1 = ld_f16x2_f32(p + 4);
            acc[r] = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, fmaf(w1.y, xv.w, acc[r]))));
        }
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + k_start * 32 + lane; i < n_cols; i += k_step * 32) {
        const float xv = __ldg(x + i);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = fmaf(ld_f16_f32(wr[r] + (size_t)i * 2), xv, acc[r]);
        }
    }
}

template <int R>
__device__ __forceinline__ void warp_dot_bf16(
    const uint8_t* const (&wr)[R], int n_cols, const float* __restrict__ x,
    int lane, int k_start, int k_step, float (&acc)[R]) {
    const int n4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i4 = k_start * 32 + lane; i4 < n4; i4 += k_step * 32) {
        const float4 xv = __ldg(x4 + i4);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = wr[r] + (size_t)i4 * 8;
            const uint32_t u0 = ld_u32_a2(p);
            const uint32_t u1 = ld_u32_a2(p + 4);
            acc[r] = fmaf(bf16_to_f32((uint16_t)(u0 & 0xFFFFu)), xv.x, acc[r]);
            acc[r] = fmaf(bf16_to_f32((uint16_t)(u0 >> 16)), xv.y, acc[r]);
            acc[r] = fmaf(bf16_to_f32((uint16_t)(u1 & 0xFFFFu)), xv.z, acc[r]);
            acc[r] = fmaf(bf16_to_f32((uint16_t)(u1 >> 16)), xv.w, acc[r]);
        }
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + k_start * 32 + lane; i < n_cols; i += k_step * 32) {
        const float xv = __ldg(x + i);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = fmaf(bf16_to_f32(ld_u16(wr[r] + (size_t)i * 2)), xv, acc[r]);
        }
    }
}

template <int R>
__device__ __forceinline__ void warp_dot_q8_0(
    const uint8_t* const (&wr)[R], int n_cols, const float* __restrict__ x,
    int lane, int k_start, int k_step, float (&acc)[R]) {
    const int nb = n_cols >> 5;
    const int bl = lane >> 1;
    const int hf = lane & 1;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int b0 = 0; b0 < nb; b0 += k_step * 16) {
        const int b = b0 + k_start * 16 + bl;
        if (b < nb) {
            const int x4_base = (b << 3) + (hf << 2);
            const float4 xv0 = __ldg(x4 + x4_base + 0);
            const float4 xv1 = __ldg(x4 + x4_base + 1);
            const float4 xv2 = __ldg(x4 + x4_base + 2);
            const float4 xv3 = __ldg(x4 + x4_base + 3);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)34u * b;
                const float d = ld_f16_f32(p);
                const uint8_t* q = p + 2 + 16 * hf;
                const uint32_t w0 = ld_u32_a2(q + 0);
                const uint32_t w1 = ld_u32_a2(q + 4);
                const uint32_t w2 = ld_u32_a2(q + 8);
                const uint32_t w3 = ld_u32_a2(q + 12);
                float bsum = dot_i8x4_f4((int)w0, xv0);
                bsum += dot_i8x4_f4((int)w1, xv1);
                bsum += dot_i8x4_f4((int)w2, xv2);
                bsum += dot_i8x4_f4((int)w3, xv3);
                acc[r] = fmaf(d, bsum, acc[r]);
            }
        }
    }
}

template <int R>
__device__ __forceinline__ void warp_dot_q4_k(
    const uint8_t* const (&wr)[R], int n_cols, const float* __restrict__ x,
    int lane, int k_start, int k_step, float (&acc)[R]) {
    const int nsb = n_cols >> 8;
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    #pragma unroll 2
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 4) {
        const int sb = sb0 + k_start * 4 + sbl;
        if (sb < nsb) {
            const int xb0 = (sb << 6) + (g << 4) + (hf << 2);
            const int xb1 = xb0 + 8;
            const float4 x00 = __ldg(x4 + xb0 + 0), x01 = __ldg(x4 + xb0 + 1);
            const float4 x02 = __ldg(x4 + xb0 + 2), x03 = __ldg(x4 + xb0 + 3);
            const float4 x10 = __ldg(x4 + xb1 + 0), x11 = __ldg(x4 + xb1 + 1);
            const float4 x12 = __ldg(x4 + xb1 + 2), x13 = __ldg(x4 + xb1 + 3);
            const float sx0 = ((x00.x + x00.y) + (x00.z + x00.w)) + ((x01.x + x01.y) + (x01.z + x01.w)) +
                              ((x02.x + x02.y) + (x02.z + x02.w)) + ((x03.x + x03.y) + (x03.z + x03.w));
            const float sx1 = ((x10.x + x10.y) + (x10.z + x10.w)) + ((x11.x + x11.y) + (x11.z + x11.w)) +
                              ((x12.x + x12.y) + (x12.z + x12.w)) + ((x13.x + x13.y) + (x13.z + x13.w));

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)144u * sb;
                const uint4 hdr = *reinterpret_cast<const uint4*>(p);
                const uint4 qv  = *reinterpret_cast<const uint4*>(p + 16 + 32 * g + 16 * hf);
                const float2 dm = ld_f16x2_f32(p);
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                const float dsc0 = dm.x * static_cast<float>(scp & 0xFFu);
                const float dsc1 = dm.x * static_cast<float>((scp >> 8) & 0xFFu);
                const float mm0  = dm.y * static_cast<float>(mnp & 0xFFu);
                const float mm1  = dm.y * static_cast<float>((mnp >> 8) & 0xFFu);

                float s0 = 0.0f, s1 = 0.0f;
                auto accum_word = [&](uint32_t w, const float4& xv0, const float4& xv1) {
                    s0 = fmaf(static_cast<float>(w & 0x0Fu), xv0.x, s0);
                    s0 = fmaf(static_cast<float>((w >> 8) & 0x0Fu), xv0.y, s0);
                    s0 = fmaf(static_cast<float>((w >> 16) & 0x0Fu), xv0.z, s0);
                    s0 = fmaf(static_cast<float>((w >> 24) & 0x0Fu), xv0.w, s0);
                    s1 = fmaf(static_cast<float>((w >> 4) & 0x0Fu), xv1.x, s1);
                    s1 = fmaf(static_cast<float>((w >> 12) & 0x0Fu), xv1.y, s1);
                    s1 = fmaf(static_cast<float>((w >> 20) & 0x0Fu), xv1.z, s1);
                    s1 = fmaf(static_cast<float>((w >> 28) & 0x0Fu), xv1.w, s1);
                };
                accum_word(qv.x, x00, x10);
                accum_word(qv.y, x01, x11);
                accum_word(qv.z, x02, x12);
                accum_word(qv.w, x03, x13);

                acc[r] = fmaf(dsc0, s0, fmaf(-mm0, sx0, acc[r]));
                acc[r] = fmaf(dsc1, s1, fmaf(-mm1, sx1, acc[r]));
            }
        }
    }
}

template <int R>
__device__ __forceinline__ void warp_dot_q6_k(
    const uint8_t* const (&wr)[R], int n_cols, const float* __restrict__ x,
    int lane, int k_start, int k_step, float (&acc)[R]) {
    const int nsb = n_cols >> 8;
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += k_step * 2) {
        const int sb = sb0 + k_start * 2 + h;
        if (sb < nsb) {
            const int xb = (sb << 6) + (n << 5) + up;
            const float4 xv0 = __ldg(x4 + xb + 0);
            const float4 xv1 = __ldg(x4 + xb + 8);
            const float4 xv2 = __ldg(x4 + xb + 16);
            const float4 xv3 = __ldg(x4 + xb + 24);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)210u * sb;
                const uint32_t qla = ld_u32_a2(p + 64 * n + 4 * up);
                const uint32_t qlb = ld_u32_a2(p + 64 * n + 32 + 4 * up);
                const uint32_t qh  = ld_u32_a2(p + 128 + 32 * n + 4 * up);
                const float d = ld_f16_f32(p + 208);

                const int qv0 = sub32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                const int qv1 = sub32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                const int qv2 = sub32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                const int qv3 = sub32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));

                const uint8_t* scp = p + 192 + 8 * n + sub;
                const float ds0 = d * static_cast<float>(static_cast<int8_t>(scp[0]));
                const float ds1 = d * static_cast<float>(static_cast<int8_t>(scp[2]));
                const float ds2 = d * static_cast<float>(static_cast<int8_t>(scp[4]));
                const float ds3 = d * static_cast<float>(static_cast<int8_t>(scp[6]));

                float bsum = ds0 * dot_i8x4_f4(qv0, xv0);
                bsum = fmaf(ds1, dot_i8x4_f4(qv1, xv1), bsum);
                bsum = fmaf(ds2, dot_i8x4_f4(qv2, xv2), bsum);
                bsum = fmaf(ds3, dot_i8x4_f4(qv3, xv3), bsum);
                acc[r] += bsum;
            }
        }
    }
}

template <uint32_t QT, int R>
__device__ __forceinline__ void warp_dot_qt(
    const uint8_t* const (&wr)[R], int n_cols, const float* __restrict__ x,
    int lane, int k_start, int k_step, float (&acc)[R]) {
    if constexpr (QT == GGML_Q4_K) {
        warp_dot_q4_k<R>(wr, n_cols, x, lane, k_start, k_step, acc);
    } else if constexpr (QT == GGML_Q6_K) {
        warp_dot_q6_k<R>(wr, n_cols, x, lane, k_start, k_step, acc);
    } else if constexpr (QT == GGML_Q8_0) {
        warp_dot_q8_0<R>(wr, n_cols, x, lane, k_start, k_step, acc);
    } else if constexpr (QT == GGML_F16) {
        warp_dot_f16<R>(wr, n_cols, x, lane, k_start, k_step, acc);
    } else if constexpr (QT == GGML_BF16) {
        warp_dot_bf16<R>(wr, n_cols, x, lane, k_start, k_step, acc);
    } else {
        warp_dot_f32<R>(wr, n_cols, x, lane, k_start, k_step, acc);
    }
}

// ============================================================================
// Templated Multi-Row, K-Split, Pair, QKVg, and SwiGLU GEMV Kernels
// ============================================================================

template <uint32_t QT, int WPB, int R>
__global__ void __launch_bounds__(WPB * 32) matvec_multi_kernel(
    const uint8_t* __restrict__ w, int n_rows, int n_cols,
    const float* __restrict__ x, float* __restrict__ y) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * WPB + warp_id) * R;
    if (row0 >= n_rows) return;

    const size_t rb = dev_row_bytes(QT, static_cast<size_t>(n_cols));
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < n_rows) ? (row0 + r) : (n_rows - 1);
        wr[r] = w + static_cast<size_t>(rr) * rb;
    }

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    warp_dot_qt<QT, R>(wr, n_cols, x, lane, 0, 1, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = wsum32(acc[r]);

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < n_rows) y[row0 + r] = acc[r];
        }
    }
}

template <uint32_t QT, int NW_K>
__global__ void __launch_bounds__(NW_K * 32) matvec_ksplit_kernel(
    const uint8_t* __restrict__ w, int n_rows, int n_cols,
    const float* __restrict__ x, float* __restrict__ y) {
    const int row     = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const uint8_t* wr[1] = { w + static_cast<size_t>(row) * dev_row_bytes(QT, static_cast<size_t>(n_cols)) };
    float acc[1] = { 0.0f };
    warp_dot_qt<QT, 1>(wr, n_cols, x, lane, warp_id, NW_K, acc);

    __shared__ float s_part[NW_K];
    const float s = wsum32(acc[0]);
    if (lane == 0) s_part[warp_id] = s;
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < NW_K; ++k) tot += s_part[k];
        y[row] = tot;
    }
}

// Fused Q + K + V + Gate when all 4 share the same quantization type (e.g. Q8_0).
template <uint32_t QT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32) matvec_qkvg_homo_kernel(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_k,
    const uint8_t* __restrict__ w_v,
    const uint8_t* __restrict__ w_g,
    int n_qg, int n_kv, int g_qg, int n_cols,
    const float* __restrict__ x,
    float* __restrict__ y_q, float* __restrict__ y_k, float* __restrict__ y_v, float* __restrict__ y_g) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const size_t rb   = dev_row_bytes(QT, static_cast<size_t>(n_cols));
    const int tile    = static_cast<int>(blockIdx.x);
    __shared__ float s_part[WPB];

    if (tile < g_qg) {
        const int row = tile * WPB + warp_id;
        if (row >= n_qg) return;
        const uint8_t* wr[2] = { w_q + (size_t)row * rb, w_g + (size_t)row * rb };
        float acc[2] = { 0.0f, 0.0f };
        warp_dot_qt<QT, 2>(wr, n_cols, x, lane, 0, 1, acc);
        const float vq = wsum32(acc[0]);
        const float vg = wsum32(acc[1]);
        if (lane == 0) {
            y_q[row] = vq;
            y_g[row] = vg;
        }
    } else if (tile < g_qg + n_kv) {
        const int row = tile - g_qg;
        const uint8_t* wr[1] = { w_k + (size_t)row * rb };
        float acc[1] = { 0.0f };
        warp_dot_qt<QT, 1>(wr, n_cols, x, lane, warp_id, WPB, acc);
        const float s = wsum32(acc[0]);
        if (lane == 0) s_part[warp_id] = s;
        __syncthreads();
        if (warp_id == 0 && lane == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WPB; ++w) tot += s_part[w];
            y_k[row] = tot;
        }
    } else {
        const int row = tile - g_qg - n_kv;
        if (row >= n_kv) return;
        const uint8_t* wr[1] = { w_v + (size_t)row * rb };
        float acc[1] = { 0.0f };
        warp_dot_qt<QT, 1>(wr, n_cols, x, lane, warp_id, WPB, acc);
        const float s = wsum32(acc[0]);
        if (lane == 0) s_part[warp_id] = s;
        __syncthreads();
        if (warp_id == 0 && lane == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WPB; ++w) tot += s_part[w];
            y_v[row] = tot;
        }
    }
}

// Fused Q + Gate + K when Q, Gate, K share the same quant type (e.g. Q4_K_M where V is Q6_K).
template <uint32_t QT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32) matvec_qgk_homo_kernel(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_k,
    const uint8_t* __restrict__ w_g,
    int n_qg, int n_kv, int g_qg, int n_cols,
    const float* __restrict__ x,
    float* __restrict__ y_q, float* __restrict__ y_k, float* __restrict__ y_g) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const size_t rb   = dev_row_bytes(QT, static_cast<size_t>(n_cols));
    const int tile    = static_cast<int>(blockIdx.x);
    __shared__ float s_part[WPB];

    if (tile < g_qg) {
        const int row = tile * WPB + warp_id;
        if (row >= n_qg) return;
        const uint8_t* wr[2] = { w_q + (size_t)row * rb, w_g + (size_t)row * rb };
        float acc[2] = { 0.0f, 0.0f };
        warp_dot_qt<QT, 2>(wr, n_cols, x, lane, 0, 1, acc);
        const float vq = wsum32(acc[0]);
        const float vg = wsum32(acc[1]);
        if (lane == 0) {
            y_q[row] = vq;
            y_g[row] = vg;
        }
    } else {
        const int row = tile - g_qg;
        if (row >= n_kv) return;
        const uint8_t* wr[1] = { w_k + (size_t)row * rb };
        float acc[1] = { 0.0f };
        warp_dot_qt<QT, 1>(wr, n_cols, x, lane, warp_id, WPB, acc);
        const float s = wsum32(acc[0]);
        if (lane == 0) s_part[warp_id] = s;
        __syncthreads();
        if (warp_id == 0 && lane == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WPB; ++w) tot += s_part[w];
            y_k[row] = tot;
        }
    }
}

// Fused gate + up + SwiGLU (same quant type) -> y[row] = silu(dot(w_gate[row], x)) * dot(w_up[row], x)
template <uint32_t QT, int WPB>
__global__ void __launch_bounds__(WPB * 32) matvec_swiglu_homo_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    int n_rows, int n_cols,
    const float* __restrict__ x,
    float* __restrict__ y) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = static_cast<int>(blockIdx.x) * WPB + warp_id;
    if (row >= n_rows) return;
    const size_t rb = dev_row_bytes(QT, static_cast<size_t>(n_cols));
    const uint8_t* wr[2] = { w_gate + (size_t)row * rb, w_up + (size_t)row * rb };
    float acc[2] = { 0.0f, 0.0f };
    warp_dot_qt<QT, 2>(wr, n_cols, x, lane, 0, 1, acc);
    const float g = wsum32(acc[0]);
    const float u = wsum32(acc[1]);
    if (lane == 0) y[row] = (g / (1.0f + expf(-g))) * u;
}

template <uint32_t QT, int NW_K>
__global__ void __launch_bounds__(NW_K * 32) matvec_swiglu_ksplit_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    int n_rows, int n_cols,
    const float* __restrict__ x,
    float* __restrict__ y) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const size_t rb   = dev_row_bytes(QT, static_cast<size_t>(n_cols));
    const uint8_t* wr[2] = { w_gate + (size_t)row * rb, w_up + (size_t)row * rb };
    float acc[2] = { 0.0f, 0.0f };
    warp_dot_qt<QT, 2>(wr, n_cols, x, lane, warp_id, NW_K, acc);
    __shared__ float s_g[NW_K], s_u[NW_K];
    const float sg = wsum32(acc[0]);
    const float su = wsum32(acc[1]);
    if (lane == 0) {
        s_g[warp_id] = sg;
        s_u[warp_id] = su;
    }
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        float tg = 0.0f, tu = 0.0f;
        #pragma unroll
        for (int k = 0; k < NW_K; ++k) {
            tg += s_g[k];
            tu += s_u[k];
        }
        y[row] = (tg / (1.0f + expf(-tg))) * tu;
    }
}

// ============================================================================
// GPU-Side MiniCPM5 MoE Router + Fused Expert Gate/Up/SwiGLU & Down & Combine
// ============================================================================

__global__ void __launch_bounds__(128) router_gemv_kernel(
    const float* __restrict__ rw,
    const float* __restrict__ x,
    int n_expert, int n_cols,
    float* __restrict__ out_logits) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int e       = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (e >= n_expert) return;
    const uint8_t* wr[1] = { reinterpret_cast<const uint8_t*>(rw + (size_t)e * n_cols) };
    float acc[1] = { 0.0f };
    warp_dot_f32<1>(wr, n_cols, x, lane, 0, 1, acc);
    const float sum = wsum32(acc[0]);
    if (lane == 0) out_logits[e] = sum;
}

// Exact match to strata::core::minicpm5_router:
//   p_e = sigmoid(logit_e)
//   selection = p_e + bias_e
//   top-k largest selection (lower expert index wins exact float ties)
//   weight_e = p_e (unbiased!)
//   optional normalize: weights / max(sum, 2^-14)
//   optional scale: weights * scale (scale 0 and 1 mean no scaling)
__global__ void __launch_bounds__(32) minicpm5_router_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int n_expert, int top_k,
    float scale, bool normalize,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w) {
    const int lane = threadIdx.x & 31;
    __shared__ float s_p[1024];
    __shared__ float s_sel[1024];

    for (int e = lane; e < n_expert; e += 32) {
        const float p = 1.0f / (1.0f + expf(-logits[e]));
        s_p[e] = p;
        s_sel[e] = p + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    for (int r = 0; r < top_k; ++r) {
        float best_s = -1e38f;
        int best_e = n_expert;
        for (int e = lane; e < n_expert; e += 32) {
            const float sc = s_sel[e];
            if (sc > best_s || (sc == best_s && e < best_e)) {
                best_s = sc;
                best_e = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor(best_s, off, 32);
            const int oe   = __shfl_xor(best_e, off, 32);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        if (lane == 0) {
            out_ids[r] = best_e;
            s_sel[best_e] = -1e38f;
        }
        __syncthreads();
    }

    if (lane == 0) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) {
            const float v = s_p[out_ids[r]];
            out_w[r] = v;
            sum += v;
        }
        if (normalize) {
            const float denom = fmaxf(sum, 6.103515625e-5f);
            for (int r = 0; r < top_k; ++r) out_w[r] /= denom;
        }
        if (scale != 0.0f && scale != 1.0f) {
            for (int r = 0; r < top_k; ++r) out_w[r] *= scale;
        }
    }
}

// Fused top-k MoE gate+up+SwiGLU: grid=(ceil(FF/(WPB*R)), top_k), block=WPB*32.
// Skips cold experts (pointer == nullptr) cleanly in hybrid mode!
template <uint32_t QT, int WPB = 4, int R = 2>
__global__ void __launch_bounds__(WPB * 32) moe_gate_up_swiglu_homo_kernel(
    const uint8_t* const* __restrict__ exp_gate_ptrs,
    const uint8_t* const* __restrict__ exp_up_ptrs,
    const int32_t* __restrict__ top_ids,
    int n_ff, int n_embd,
    const float* __restrict__ x,
    float* __restrict__ moe_mid) {
    const int r = static_cast<int>(blockIdx.y);
    const int e = top_ids[r];
    const uint8_t* wg = exp_gate_ptrs[e];
    const uint8_t* wu = exp_up_ptrs[e];
    if (!wg || !wu) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * WPB + warp_id) * R;
    if (row0 >= n_ff) return;

    const size_t rb = dev_row_bytes(QT, static_cast<size_t>(n_embd));
    const uint8_t* wr[2 * R];
    #pragma unroll
    for (int k = 0; k < R; ++k) {
        const int rr = (row0 + k < n_ff) ? (row0 + k) : (n_ff - 1);
        wr[2 * k + 0] = wg + static_cast<size_t>(rr) * rb;
        wr[2 * k + 1] = wu + static_cast<size_t>(rr) * rb;
    }
    float acc[2 * R];
    #pragma unroll
    for (int k = 0; k < 2 * R; ++k) acc[k] = 0.0f;
    warp_dot_qt<QT, 2 * R>(wr, n_embd, x, lane, 0, 1, acc);
    #pragma unroll
    for (int k = 0; k < 2 * R; ++k) acc[k] = wsum32(acc[k]);
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < R; ++k) {
            const int row = row0 + k;
            if (row < n_ff) {
                const float g = acc[2 * k + 0];
                const float u = acc[2 * k + 1];
                moe_mid[static_cast<size_t>(r) * n_ff + row] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

// Fused top-k MoE down projection: grid=(ceil(N/(WPB*R)), top_k), block=WPB*32.
// Writes d_moe_parts[r * N + row]. Skips cold experts (pointer == nullptr) in hybrid mode!
template <uint32_t QT, int WPB = 4, int R = 2>
__global__ void __launch_bounds__(WPB * 32) moe_down_kernel(
    const uint8_t* const* __restrict__ exp_down_ptrs,
    const int32_t* __restrict__ top_ids,
    int n_embd, int n_ff,
    const float* __restrict__ moe_mid,
    float* __restrict__ moe_parts) {
    const int r = static_cast<int>(blockIdx.y);
    const int e = top_ids[r];
    const uint8_t* wd = exp_down_ptrs[e];
    if (!wd) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (static_cast<int>(blockIdx.x) * WPB + warp_id) * R;
    if (row0 >= n_embd) return;

    const size_t rb = dev_row_bytes(QT, static_cast<size_t>(n_ff));
    const uint8_t* wr[R];
    #pragma unroll
    for (int k = 0; k < R; ++k) {
        const int rr = (row0 + k < n_embd) ? (row0 + k) : (n_embd - 1);
        wr[k] = wd + (size_t)rr * rb;
    }
    float acc[R];
    #pragma unroll
    for (int k = 0; k < R; ++k) acc[k] = 0.0f;

    warp_dot_qt<QT, R>(wr, n_ff, moe_mid + (size_t)r * n_ff, lane, 0, 1, acc);

    #pragma unroll
    for (int k = 0; k < R; ++k) acc[k] = wsum32(acc[k]);

    if (lane == 0) {
        float* dst = moe_parts + (size_t)r * n_embd;
        #pragma unroll
        for (int k = 0; k < R; ++k) {
            if (row0 + k < n_embd) dst[row0 + k] = acc[k];
        }
    }
}

// Deterministic MoE weighted reduction + shared expert + optional CPU cold-expert accumulation -> d_x.
template <bool CHECK_HYBRID>
__global__ void __launch_bounds__(256) moe_combine_add_kernel(
    float* __restrict__ d_x,
    const float* __restrict__ moe_parts,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_w,
    const uint8_t* const* __restrict__ exp_down_ptrs,
    const float* __restrict__ shared_out,
    const float* __restrict__ cold_out,
    int n_embd, int top_k) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float sum = d_x[i];
    for (int r = 0; r < top_k; ++r) {
        if constexpr (CHECK_HYBRID) {
            if (exp_down_ptrs[top_ids[r]] == nullptr) continue;
        }
        sum = fmaf(top_w[r], moe_parts[(size_t)r * n_embd + i], sum);
    }
    if (cold_out) sum += cold_out[i];
    if (shared_out) sum += shared_out[i];
    d_x[i] = sum;
}

// ============================================================================
// Norm, Residual+Norm, Fused RoPE+KV Store, and Wave32 Online-Softmax GQA
// ============================================================================

__global__ void __launch_bounds__(256) rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    int n, float eps,
    float* __restrict__ out) {
    __shared__ float shared[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.0f;

    if ((n & 3) == 0 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0) {
        const int n4 = n >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* o4 = reinterpret_cast<float4*>(out);
        for (int i = tid; i < n4; i += 256) {
            const float4 v = x4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        ss = wsum32(ss);
        if (lane == 0) shared[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? shared[lane] : 0.0f;
            tot = wsum32(tot);
            if (lane == 0) shared[0] = rsqrtf(tot / static_cast<float>(n) + eps);
        }
        __syncthreads();
        const float inv = shared[0];
        for (int i = tid; i < n4; i += 256) {
            const float4 v = x4[i];
            const float4 wt = __ldg(w4 + i);
            o4[i] = make_float4(v.x * inv * wt.x, v.y * inv * wt.y, v.z * inv * wt.z, v.w * inv * wt.w);
        }
        return;
    }

    for (int i = tid; i < n; i += 256) ss += x[i] * x[i];
    ss = wsum32(ss);
    if (lane == 0) shared[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? shared[lane] : 0.0f;
        tot = wsum32(tot);
        if (lane == 0) shared[0] = rsqrtf(tot / static_cast<float>(n) + eps);
    }
    __syncthreads();
    const float inv = shared[0];
    for (int i = tid; i < n; i += 256) out[i] = x[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) residual_rmsnorm_kernel(
    float* __restrict__ x,
    const float* __restrict__ branch,
    const float* __restrict__ w,
    int n, float eps,
    float* __restrict__ out) {
    __shared__ float shared[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.0f;

    if ((n & 3) == 0 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(branch) |
                          reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0) {
        const int n4 = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(x);
        const float4* b4 = reinterpret_cast<const float4*>(branch);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* o4 = reinterpret_cast<float4*>(out);
        for (int i = tid; i < n4; i += 256) {
            const float4 xv = x4[i];
            const float4 bv = b4[i];
            const float4 u = make_float4(xv.x + bv.x, xv.y + bv.y, xv.z + bv.z, xv.w + bv.w);
            x4[i] = u;
            ss = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, fmaf(u.w, u.w, ss))));
        }
        ss = wsum32(ss);
        if (lane == 0) shared[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? shared[lane] : 0.0f;
            tot = wsum32(tot);
            if (lane == 0) shared[0] = rsqrtf(tot / static_cast<float>(n) + eps);
        }
        __syncthreads();
        const float inv = shared[0];
        for (int i = tid; i < n4; i += 256) {
            const float4 u = x4[i];
            const float4 wt = __ldg(w4 + i);
            o4[i] = make_float4(u.x * inv * wt.x, u.y * inv * wt.y, u.z * inv * wt.z, u.w * inv * wt.w);
        }
        return;
    }

    for (int i = tid; i < n; i += 256) {
        const float u = x[i] + branch[i];
        x[i] = u;
        ss += u * u;
    }
    ss = wsum32(ss);
    if (lane == 0) shared[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? shared[lane] : 0.0f;
        tot = wsum32(tot);
        if (lane == 0) shared[0] = rsqrtf(tot / static_cast<float>(n) + eps);
    }
    __syncthreads();
    const float inv = shared[0];
    for (int i = tid; i < n; i += 256) out[i] = x[i] * inv * w[i];
}

// Fused Q + K RoPE using precomputed inv_freq, storing K and V into FP16 KV cache.
__global__ void __launch_bounds__(256) rope_qk_fp16_kv_kernel(
    float* __restrict__ q,
    const float* __restrict__ k_tmp,
    const float* __restrict__ v_tmp,
    __half* __restrict__ k_cache_pos,
    __half* __restrict__ v_cache_pos,
    const float* __restrict__ inv_freq,
    int n_head, int n_head_kv, int head_dim, int n_rot, int pos) {
    const int h = static_cast<int>(blockIdx.x);
    const int half = n_rot >> 1;
    if (h < n_head) {
        float* qh = q + (size_t)h * head_dim;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float s, c;
            __sincosf(static_cast<float>(pos) * inv_freq[i], &s, &c);
            const float v0 = qh[i];
            const float v1 = qh[i + half];
            qh[i] = v0 * c - v1 * s;
            qh[i + half] = v0 * s + v1 * c;
        }
    } else {
        const int kvh = h - n_head;
        if (kvh >= n_head_kv) return;
        const float* kt = k_tmp + (size_t)kvh * head_dim;
        const float* vt = v_tmp + (size_t)kvh * head_dim;
        __half* kd = k_cache_pos + (size_t)kvh * head_dim;
        __half* vd = v_cache_pos + (size_t)kvh * head_dim;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float s, c;
            __sincosf(static_cast<float>(pos) * inv_freq[i], &s, &c);
            const float v0 = kt[i];
            const float v1 = kt[i + half];
            kd[i] = __float2half(v0 * c - v1 * s);
            kd[i + half] = __float2half(v0 * s + v1 * c);
        }
        for (int i = n_rot + threadIdx.x; i < head_dim; i += blockDim.x) {
            kd[i] = __float2half(kt[i]);
        }
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            vd[i] = __float2half(vt[i]);
        }
    }
}

// 1 Wave32 warp per head, zero shared memory, zero __syncthreads() for head_dim <= 256!
// Supports FP16 KV cache with exact FP32 online softmax + attention gate.
__global__ void __launch_bounds__(32) gqa_gated_attn_fp16_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    int n_head, int n_head_kv, int head_dim, int pos, float scale,
    float* __restrict__ out) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= n_head) return;
    const int lane = threadIdx.x;  // 0..31
    const int kvh = h / (n_head / n_head_kv);
    const size_t kv_dim = static_cast<size_t>(n_head_kv) * head_dim;
    const float* qh = q + (size_t)h * head_dim;
    const float* gh = gate + (size_t)h * head_dim;
    float* oh = out + (size_t)h * head_dim;

    // Cache qh in registers (up to 8 elements/lane for head_dim <= 256).
    float qreg[8];
    float acc[8];
    const int n_chunks = (head_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d = lane + c * 32;
        qreg[c] = (c < n_chunks && d < head_dim) ? qh[d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    const __half* k_base = k_cache + (size_t)kvh * head_dim;
    const __half* v_base = v_cache + (size_t)kvh * head_dim;

    for (int t = 0; t <= pos; ++t) {
        const __half* kt = k_base + (size_t)t * kv_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                const int d = lane + c * 32;
                if (d < head_dim) dot = fmaf(qreg[c], __half2float(kt[d]), dot);
            }
        }
        const float s = wsum32(dot) * scale;
        const float m_new = fmaxf(m, s);
        const float alpha = (t == 0) ? 0.0f : expf(m - m_new);
        const float p = expf(s - m_new);
        l = l * alpha + p;
        m = m_new;

        const __half* vt = v_base + (size_t)t * kv_dim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n_chunks) {
                const int d = lane + c * 32;
                if (d < head_dim) acc[c] = fmaf(p, __half2float(vt[d]), acc[c] * alpha);
            }
        }
    }

    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n_chunks) {
            const int d = lane + c * 32;
            if (d < head_dim) {
                oh[d] = (acc[c] * inv_l) * (1.0f / (1.0f + expf(-gh[d])));
            }
        }
    }
}

__global__ void swiglu_mul_kernel(float* __restrict__ gate, const float* __restrict__ up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    gate[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void add_scaled_kernel(float* __restrict__ dst, const float* __restrict__ src, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = fmaf(scale, src[i], dst[i]);
}

// ============================================================================
// Launch Dispatchers
// ============================================================================

#define MC5_SWITCH_QT(type_val, MACRO_CALL)                     \
    do {                                                        \
        switch (type_val) {                                     \
            case GGML_Q4_K: MACRO_CALL(GGML_Q4_K); break;       \
            case GGML_Q6_K: MACRO_CALL(GGML_Q6_K); break;       \
            case GGML_Q8_0: MACRO_CALL(GGML_Q8_0); break;       \
            case GGML_F16:  MACRO_CALL(GGML_F16);  break;       \
            case GGML_BF16: MACRO_CALL(GGML_BF16); break;       \
            default:        MACRO_CALL(GGML_F32);  break;       \
        }                                                       \
    } while (0)

template <uint32_t QT>
void launch_matvec_typed(const uint8_t* w, int n_rows, int n_cols, const float* x, float* y, hipStream_t s) {
    if (n_rows <= 512 && n_cols >= 1024) {
        matvec_ksplit_kernel<QT, 4><<<(unsigned)n_rows, 128, 0, s>>>(w, n_rows, n_cols, x, y);
    } else if (n_rows >= 256) {
        matvec_multi_kernel<QT, 4, 2><<<(unsigned)((n_rows + 7) / 8), 128, 0, s>>>(w, n_rows, n_cols, x, y);
    } else {
        matvec_multi_kernel<QT, 4, 1><<<(unsigned)((n_rows + 3) / 4), 128, 0, s>>>(w, n_rows, n_cols, x, y);
    }
}

void launch_matvec(const uint8_t* w, uint32_t type, int n_rows, int n_cols, const float* x, float* y, hipStream_t s) {
#define MC5_MV(QT) launch_matvec_typed<QT>(w, n_rows, n_cols, x, y, s)
    MC5_SWITCH_QT(type, MC5_MV);
#undef MC5_MV
}

template <uint32_t QT>
void launch_matvec_swiglu_typed(const uint8_t* wg, const uint8_t* wu, int n_rows, int n_cols,
                                const float* x, float* y, hipStream_t s) {
    if (n_rows <= 1024 && n_cols >= 1024) {
        matvec_swiglu_ksplit_kernel<QT, 4><<<(unsigned)n_rows, 128, 0, s>>>(wg, wu, n_rows, n_cols, x, y);
    } else if (n_rows >= 4096) {
        matvec_swiglu_homo_kernel<QT, 8><<<(unsigned)((n_rows + 7) / 8), 256, 0, s>>>(wg, wu, n_rows, n_cols, x, y);
    } else {
        matvec_swiglu_homo_kernel<QT, 4><<<(unsigned)((n_rows + 3) / 4), 128, 0, s>>>(wg, wu, n_rows, n_cols, x, y);
    }
}

struct DevTensor {
    uint8_t* ptr = nullptr;
    uint32_t type = GGML_F32;
    int n_rows = 0;
    int n_cols = 0;
    size_t bytes = 0;
};

struct DevLoraPair {
    float* a = nullptr;  // [rank, in_features]
    float* b = nullptr;  // [out_features, rank]
    int rank = 0;
    int in_features = 0;
    int out_features = 0;
    float scale = 1.0f;
};

struct DevLayer {
    bool is_dense = false;
    bool all_experts_on_gpu = false;
    int tap_slot = -1;  // >= 0 when this layer is exported to DSpark taps
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    DevTensor attn_q, attn_k, attn_v, attn_output, attn_gate;
    DevTensor ffn_gate, ffn_up, ffn_down;
    DevTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    // Optional LoRAs bound to this layer's projections
    std::vector<DevLoraPair> lora_q, lora_k, lora_v, lora_gate, lora_output;
    std::vector<DevLoraPair> lora_ffn_gate, lora_ffn_up, lora_ffn_down;
    std::vector<DevLoraPair> lora_shexp_gate, lora_shexp_up, lora_shexp_down;
    // GPU router weights (uploaded for all MoE layers)
    float* router_weight = nullptr;
    float* router_bias = nullptr;
    // Per-expert VRAM pointers (host + device mirror)
    std::vector<uint8_t*> exp_gate;
    std::vector<uint8_t*> exp_up;
    std::vector<uint8_t*> exp_down;
    const uint8_t** d_exp_gate_ptrs = nullptr;
    const uint8_t** d_exp_up_ptrs = nullptr;
    const uint8_t** d_exp_down_ptrs = nullptr;
};

struct DevDsparkLayer {
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* attn_q_norm = nullptr;
    float* attn_k_norm = nullptr;
    DevTensor attn_q, attn_k, attn_v, attn_output;
    DevTensor ffn_gate, ffn_up, ffn_down;
};

struct DevDspark {
    bool active = false;
    DevTensor fc;
    float* enc_norm = nullptr;
    float* output_norm = nullptr;
    DevTensor markov_w1;
    DevTensor markov_w2;
    float* conf_w = nullptr;
    float conf_b = 0.0f;
    float* d_rope_inv_freq = nullptr;
    std::vector<DevDsparkLayer> layers;
    std::vector<__half*> k_cache;
    std::vector<__half*> v_cache;
    int kv_cap = 0;
    int kv_dim = 0;
    // Scratch for DSpark context update & block drafting
    float* d_target_taps = nullptr;  // [tap_cap, n_taps * N]
    float* d_x = nullptr;            // [block_size, N]
    float* d_xn = nullptr;           // [max(chunk_cap, block_size), N]
    float* d_h = nullptr;            // [chunk_cap, N]
    float* d_q = nullptr;            // [block_size, QDIM]
    float* d_k = nullptr;            // [max(chunk_cap, block_size), KVDIM]
    float* d_v = nullptr;            // [max(chunk_cap, block_size), KVDIM]
    float* d_attn_out = nullptr;     // [block_size, QDIM]
    float* d_proj = nullptr;         // [block_size, N]
    float* d_g = nullptr;            // [block_size, dspark_n_ff]
    float* d_u = nullptr;            // [block_size, dspark_n_ff]
    float* d_markov_emb = nullptr;   // [markov_rank]
    float* d_markov_bias = nullptr;  // [n_vocab]
    float* d_scalar_f = nullptr;     // [1]
    int32_t* d_scalar_i = nullptr;   // [1]
    float* h_conf_pinned = nullptr;
    int32_t* h_tok_pinned = nullptr;
    std::vector<float> h_block_x;
};

struct LtGemmEngine {
    struct PlanKey {
        uint8_t dtA = 0, dtB = 0, dtC = 0;
        int32_t N = 0, M = 0, K = 0, ldc = 0;
        bool operator==(const PlanKey& o) const noexcept {
            return dtA == o.dtA && dtB == o.dtB && dtC == o.dtC &&
                   N == o.N && M == o.M && K == o.K && ldc == o.ldc;
        }
    };
    struct PlanHash {
        size_t operator()(const PlanKey& k) const noexcept {
            uint64_t h = 14695981039346656037ull;
            auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
            mix(k.dtA); mix(k.dtB); mix(k.dtC);
            mix(static_cast<uint32_t>(k.N)); mix(static_cast<uint32_t>(k.M));
            mix(static_cast<uint32_t>(k.K)); mix(static_cast<uint32_t>(k.ldc));
            return static_cast<size_t>(h);
        }
    };
    struct Plan {
        bool valid = false;
        hipblasLtMatmulDesc_t opDesc = nullptr;
        hipblasLtMatrixLayout_t aDesc = nullptr;
        hipblasLtMatrixLayout_t bDesc = nullptr;
        hipblasLtMatrixLayout_t cDesc = nullptr;
        hipblasLtMatmulAlgo_t algo{};
    };

    hipblasLtHandle_t handle = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 32ull * 1024 * 1024;
    std::unordered_map<PlanKey, Plan, PlanHash> cache;

    bool init(std::string& err) {
        if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
            err = "hipblasLtCreate failed";
            return false;
        }
        if (hipMalloc(&ws, ws_bytes) != hipSuccess) {
            err = "hipMalloc failed for hipblasLt workspace";
            return false;
        }
        return true;
    }

    void destroy() {
        for (auto& kv : cache) {
            if (kv.second.aDesc) (void)hipblasLtMatrixLayoutDestroy(kv.second.aDesc);
            if (kv.second.bDesc) (void)hipblasLtMatrixLayoutDestroy(kv.second.bDesc);
            if (kv.second.cDesc) (void)hipblasLtMatrixLayoutDestroy(kv.second.cDesc);
            if (kv.second.opDesc) (void)hipblasLtMatmulDescDestroy(kv.second.opDesc);
        }
        cache.clear();
        if (ws) { (void)hipFree(ws); ws = nullptr; }
        if (handle) { (void)hipblasLtDestroy(handle); handle = nullptr; }
    }

    const Plan& get_or_create(hipDataType dtA, hipDataType dtB, hipDataType dtC,
                              int N, int M, int K, int ldc) {
        const PlanKey key{
            static_cast<uint8_t>(dtA), static_cast<uint8_t>(dtB), static_cast<uint8_t>(dtC),
            N, M, K, ldc};
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        Plan p;
        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulDescCreate(&p.opDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS) {
            hipblasOperation_t tA = HIPBLAS_OP_T, tB = HIPBLAS_OP_N;
            (void)hipblasLtMatmulDescSetAttribute(p.opDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA));
            (void)hipblasLtMatmulDescSetAttribute(p.opDesc, HIPBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB));
            if (hipblasLtMatrixLayoutCreate(&p.aDesc, dtA, K, N, K) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&p.bDesc, dtB, K, M, K) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&p.cDesc, dtC, N, M, ldc) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
                (void)hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                hipblasLtMatmulHeuristicResult_t heur{};
                int returned = 0;
                if (hipblasLtMatmulAlgoGetHeuristic(handle, p.opDesc, p.aDesc, p.bDesc, p.cDesc, p.cDesc, pref, 1, &heur, &returned) == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                    p.algo = heur.algo;
                    p.valid = true;
                }
            }
        }
        if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
        if (!p.valid) {
            if (p.aDesc) { (void)hipblasLtMatrixLayoutDestroy(p.aDesc); p.aDesc = nullptr; }
            if (p.bDesc) { (void)hipblasLtMatrixLayoutDestroy(p.bDesc); p.bDesc = nullptr; }
            if (p.cDesc) { (void)hipblasLtMatrixLayoutDestroy(p.cDesc); p.cDesc = nullptr; }
            if (p.opDesc) { (void)hipblasLtMatmulDescDestroy(p.opDesc); p.opDesc = nullptr; }
        }
        return cache.emplace(key, p).first->second;
    }

    bool matmul(hipblasHandle_t fallback_blas,
                hipDataType dtA, hipDataType dtB, hipDataType dtC,
                int N, int M, int K,
                const void* A, const void* B, float* C, int ldc,
                hipStream_t s, std::string& err) {
        const Plan& plan = get_or_create(dtA, dtB, dtC, N, M, K, ldc);
        const float alpha = 1.0f, beta = 0.0f;
        if (plan.valid) {
            if (hipblasLtMatmul(handle, plan.opDesc, &alpha,
                                A, plan.aDesc, B, plan.bDesc,
                                &beta, C, plan.cDesc, C, plan.cDesc,
                                &plan.algo, ws, ws_bytes, s) != HIPBLAS_STATUS_SUCCESS) {
                err = "hipblasLtMatmul failed";
                return false;
            }
            return true;
        }
        HIPBLAS_CHECK(hipblasGemmEx(
            fallback_blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            N, M, K, &alpha, A, dtA, K, B, dtB, K, &beta, C, dtC, ldc,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        return true;
    }
};

template <uint32_t QT>
void launch_matvec_m_typed(const uint8_t* w, int n_rows, int n_cols, const float* X, int M, float* Y, hipStream_t s) {
    const unsigned grid = static_cast<unsigned>((n_rows + 3) / 4);
    if (M <= 4) {
        hip_k::matvec_m8_kernel<QT, 4, 4><<<grid, 128, 0, s>>>(w, n_rows, n_cols, X, M, Y);
    } else {
        hip_k::matvec_m8_kernel<QT, 4, 8><<<grid, 128, 0, s>>>(w, n_rows, n_cols, X, M, Y);
    }
}

void launch_matvec_m(const uint8_t* w, uint32_t type, int n_rows, int n_cols, const float* X, int M, float* Y,
                     LtGemmEngine* lt, hipblasHandle_t blas, __half* d_x_scratch, hipStream_t s) {
    if (M >= 2 && lt && lt->handle && d_x_scratch && (type == GGML_BF16 || type == GGML_F16)) {
        const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(n_cols);
        std::string ignored;
        if (type == GGML_BF16) {
            hip_k::f32_to_bf16_kernel<<<static_cast<unsigned>((x_elems + 1023) / 1024), 256, 0, s>>>(
                X, reinterpret_cast<uint16_t*>(d_x_scratch), x_elems);
            if (lt->matmul(blas, HIP_R_16BF, HIP_R_16BF, HIP_R_32F, n_rows, M, n_cols, w, d_x_scratch, Y, n_rows, s, ignored)) return;
        } else {
            hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((x_elems + 1023) / 1024), 256, 0, s>>>(
                X, d_x_scratch, x_elems);
            if (lt->matmul(blas, HIP_R_16F, HIP_R_16F, HIP_R_32F, n_rows, M, n_cols, w, d_x_scratch, Y, n_rows, s, ignored)) return;
        }
    }
#define MC5_MVM(QT) launch_matvec_m_typed<QT>(w, n_rows, n_cols, X, M, Y, s)
    MC5_SWITCH_QT(type, MC5_MVM);
#undef MC5_MVM
}

template <uint32_t QT>
void launch_matvec_qkvg_m_typed(
    const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wg,
    int qdim, int kvdim, int n_cols, const float* X, int M,
    float* yq, float* yk, float* yv, float* yg, hipStream_t s) {
    const int total = (wg ? 2 * qdim : qdim) + 2 * kvdim;
    const unsigned grid = static_cast<unsigned>((total + 3) / 4);
    if (M <= 4) {
        hip_k::matvec_qkvg_m8_kernel<QT, 4, 4><<<grid, 128, 0, s>>>(
            wq, wk, wv, wg, qdim, kvdim, n_cols, X, M, yq, yk, yv, yg);
    } else {
        hip_k::matvec_qkvg_m8_kernel<QT, 4, 8><<<grid, 128, 0, s>>>(
            wq, wk, wv, wg, qdim, kvdim, n_cols, X, M, yq, yk, yv, yg);
    }
}

void launch_matvec_qkvg_m(
    const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wg,
    uint32_t type, int qdim, int kvdim, int n_cols, const float* X, int M,
    float* yq, float* yk, float* yv, float* yg, hipStream_t s) {
#define MC5_QKVG_M(QT) launch_matvec_qkvg_m_typed<QT>(wq, wk, wv, wg, qdim, kvdim, n_cols, X, M, yq, yk, yv, yg, s)
    MC5_SWITCH_QT(type, MC5_QKVG_M);
#undef MC5_QKVG_M
}

template <uint32_t QT>
void launch_matvec_swiglu_m_typed(
    const uint8_t* wg, const uint8_t* wu, int n_ff, int n_cols,
    const float* X, int M, float* Y, hipStream_t s) {
    const unsigned grid = static_cast<unsigned>((n_ff + 3) / 4);
    if (M <= 4) {
        hip_k::matvec_swiglu_m8_kernel<QT, 4, 4><<<grid, 128, 0, s>>>(wg, wu, n_ff, n_cols, X, M, Y);
    } else {
        hip_k::matvec_swiglu_m8_kernel<QT, 4, 8><<<grid, 128, 0, s>>>(wg, wu, n_ff, n_cols, X, M, Y);
    }
}

void launch_matvec_swiglu_m(
    const uint8_t* wg, const uint8_t* wu, uint32_t type, int n_ff, int n_cols,
    const float* X, int M, float* Y, hipStream_t s) {
#define MC5_SWIGLU_M(QT) launch_matvec_swiglu_m_typed<QT>(wg, wu, n_ff, n_cols, X, M, Y, s)
    MC5_SWITCH_QT(type, MC5_SWIGLU_M);
#undef MC5_SWIGLU_M
}

void launch_gqa_attn(
    const float* q, const __half* k_cache, const __half* v_cache, const float* gate,
    int H, int HKV, int HD, int M, int start_pos, int kv_total_len, bool causal, float scale,
    float* out, float* split_ml, float* split_o, int max_split, hipStream_t s) {
    if (kv_total_len >= 64 && split_ml && split_o && max_split > 1) {
        const int n_split = std::min(max_split, std::max(2, (kv_total_len + 63) / 64));
        hip_k::gqa_attn_split_k_kernel<<<dim3(static_cast<unsigned>(H), static_cast<unsigned>(M), static_cast<unsigned>(n_split)), 32, 0, s>>>(
            q, k_cache, v_cache, H, HKV, HD, start_pos, kv_total_len, causal, n_split, scale, split_ml, split_o);
        hip_k::gqa_attn_split_reduce_kernel<<<dim3(static_cast<unsigned>(H), static_cast<unsigned>(M)), 32, 0, s>>>(
            split_ml, split_o, gate, H, HD, n_split, out);
    } else {
        hip_k::gqa_attn_fp16_warp_batch_kernel<<<dim3(static_cast<unsigned>(H), static_cast<unsigned>(M)), 32, 0, s>>>(
            q, k_cache, v_cache, gate, H, HKV, HD, start_pos, kv_total_len, causal, scale, out);
    }
}

const __half* dequant_to_f16(const uint8_t* w, uint32_t type, int n_rows, int n_cols, __half* scratch, hipStream_t s) {
    if (type == GGML_F16) return reinterpret_cast<const __half*>(w);
    const size_t n_elems = static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols);
    if (type == GGML_F32) {
        hip_k::dequant_f32_to_f16_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, s>>>(
            reinterpret_cast<const float*>(w), scratch, n_elems);
    } else if (type == GGML_BF16) {
        hip_k::dequant_bf16_to_f16_kernel<<<static_cast<unsigned>((n_elems + 1023) / 1024), 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(w), scratch, n_elems);
    } else if (type == GGML_Q8_0) {
        const size_t nb = n_elems / 32;
        hip_k::dequant_q8_0_to_f16_kernel<<<static_cast<unsigned>((nb * 4 + 255) / 256), 256, 0, s>>>(w, scratch, nb);
    } else if (type == GGML_Q4_K) {
        const size_t nsb = n_elems / 256;
        hip_k::dequant_q4_k_to_f16_kernel<<<static_cast<unsigned>((nsb * 32 + 255) / 256), 256, 0, s>>>(w, scratch, nsb);
    } else if (type == GGML_Q6_K) {
        const size_t nsb = n_elems / 256;
        hip_k::dequant_q6_k_to_f16_kernel<<<static_cast<unsigned>((nsb * 32 + 255) / 256), 256, 0, s>>>(w, scratch, nsb);
    }
    return scratch;
}

bool gemm_quant_batch(
    LtGemmEngine& lt, hipblasHandle_t blas, const uint8_t* w, uint32_t w_type, int n_rows, int n_cols,
    const __half* X_f16, int M, float* Y_f32, int ldy,
    __half* w_f16_scratch, size_t w_scratch_elems, hipStream_t s, std::string& err) {
    const size_t needed = static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols);
    if (w_type == GGML_F16 || needed <= w_scratch_elems) {
        const __half* wf16 = dequant_to_f16(w, w_type, n_rows, n_cols, w_f16_scratch, s);
        return lt.matmul(blas, HIP_R_16F, HIP_R_16F, HIP_R_32F, n_rows, M, n_cols, wf16, X_f16, Y_f32, ldy, s, err);
    }
    const int tile_rows = std::max(1, static_cast<int>(w_scratch_elems / static_cast<size_t>(n_cols)));
    const size_t rb = row_bytes(w_type, static_cast<size_t>(n_cols));
    for (int r0 = 0; r0 < n_rows; r0 += tile_rows) {
        const int cur_rows = std::min(tile_rows, n_rows - r0);
        const __half* wf16 = dequant_to_f16(w + static_cast<size_t>(r0) * rb, w_type, cur_rows, n_cols, w_f16_scratch, s);
        if (!lt.matmul(blas, HIP_R_16F, HIP_R_16F, HIP_R_32F, cur_rows, M, n_cols, wf16, X_f16, Y_f32 + r0, ldy, s, err)) {
            return false;
        }
    }
    return true;
}

void apply_lora_gpu(
    const std::vector<DevLoraPair>& pairs,
    const float* X, float* Y, int M,
    float* d_lora_h, int max_rank_elems, hipStream_t s) {
    if (pairs.empty()) return;
    for (const auto& lp : pairs) {
        if (M * lp.rank <= max_rank_elems) {
            hip_k::lora_a_proj_kernel<<<dim3(static_cast<unsigned>(lp.rank), static_cast<unsigned>(M)), 256, 0, s>>>(
                lp.a, X, lp.rank, lp.in_features, lp.scale, d_lora_h);
            hip_k::lora_b_add_kernel<<<dim3(static_cast<unsigned>((lp.out_features + 255) / 256), static_cast<unsigned>(M)), 256, 0, s>>>(
                lp.b, d_lora_h, lp.out_features, lp.rank, Y);
        }
    }
}

}  // namespace

struct Mc5Runner::HipState {
    hipStream_t stream = nullptr;
    hipblasHandle_t hipblas = nullptr;
    LtGemmEngine lt;
    bool has_wmma = false;
    hipEvent_t ev_router_done = nullptr;
    DevTensor output_weight;
    float* output_norm = nullptr;
    float* d_rope_inv_freq = nullptr;
    std::vector<DevLayer> layers;
    std::vector<DevLoraPair> lora_output;
    std::vector<__half*> k_cache;
    std::vector<__half*> v_cache;
    int kv_cap = 0;
    int kv_dim = 0;
    int kv_max_ctx = 0;
    // Single-token scratch buffers on GPU
    float* d_x = nullptr;
    float* d_xn = nullptr;
    float* d_q = nullptr;
    float* d_k_tmp = nullptr;
    float* d_v_tmp = nullptr;
    float* d_gate = nullptr;
    float* d_attn_out = nullptr;
    float* d_proj = nullptr;
    float* d_ffn_g = nullptr;
    float* d_ffn_u = nullptr;
    float* d_ffn_tmp = nullptr;
    float* d_cold_tmp = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_top_ids = nullptr;
    float* d_top_w = nullptr;
    float* d_moe_mid = nullptr;
    float* d_moe_parts = nullptr;
    float* d_logits = nullptr;
    // Batched prefill & M=1..8 verify scratch buffers on GPU
    int chunk_cap = 256;
    int max_lora_rank = 256;
    size_t w_f16_scratch_elems = 0;
    __half* d_w_f16 = nullptr;
    __half* d_x_f16 = nullptr;
    __half* d_attn_out_f16 = nullptr;
    __half* d_ffn_g_f16 = nullptr;
    float* d_x_batch = nullptr;
    float* d_xn_batch = nullptr;
    float* d_q_batch = nullptr;
    float* d_k_batch = nullptr;
    float* d_v_batch = nullptr;
    float* d_gate_batch = nullptr;
    float* d_attn_out_batch = nullptr;
    float* d_proj_batch = nullptr;
    float* d_ffn_g_batch = nullptr;
    float* d_ffn_u_batch = nullptr;
    float* d_ffn_tmp_batch = nullptr;
    float* d_cold_tmp_batch = nullptr;
    float* d_router_logits_batch = nullptr;
    int32_t* d_top_ids_batch = nullptr;
    float* d_top_w_batch = nullptr;
    float* d_moe_mid_batch = nullptr;
    __half* d_moe_mid_f16_batch = nullptr;
    float* d_moe_parts_batch = nullptr;
    __half* d_moe_x_f16 = nullptr;
    float* d_moe_out_grouped = nullptr;
    float* d_logits_batch = nullptr;  // [8, n_vocab]
    float* d_lora_h = nullptr;        // [chunk_cap * max_lora_rank]
    int attn_max_split = 32;
    float* d_attn_split_ml = nullptr;
    float* d_attn_split_o = nullptr;
    // M=1..8 and prefill MoE grouping buffers
    int32_t* d_m8_uniq_exp = nullptr;
    int32_t* d_m8_uniq_cnt = nullptr;
    int32_t* d_m8_uniq_toks = nullptr;
    int32_t* d_m8_uniq_slots = nullptr;
    int32_t* d_m8_n_uniq = nullptr;
    int32_t* d_exp_count = nullptr;
    int32_t* d_exp_offset = nullptr;
    int32_t* d_sorted_tok = nullptr;
    int32_t* d_sorted_slot = nullptr;
    hip_k::MoeWorkTile* d_work_tiles = nullptr;
    int32_t* d_n_work_tiles = nullptr;
    int max_work_tiles = 0;
    // DSpark state
    DevDspark dspark;
    int last_forward_ntok = 0;
    // Pinned host buffers
    float* h_xn_pinned = nullptr;
    int32_t* h_top_ids_pinned = nullptr;
    float* h_top_w_pinned = nullptr;
    float* h_cold_acc_pinned = nullptr;
    float* h_logits_pinned = nullptr;
    float* h_xn_batch_pinned = nullptr;
    int32_t* h_top_ids_batch_pinned = nullptr;
    float* h_top_w_batch_pinned = nullptr;
    float* h_cold_acc_batch_pinned = nullptr;
    float* h_logits_batch_pinned = nullptr;
    std::vector<float> h_x;
    std::vector<float> h_x_batch;
    std::vector<std::vector<float>> h_cold_mid;
    std::vector<std::vector<float>> h_cold_out;
    std::unique_ptr<CpuWorkerPool> pool;
    std::vector<void*> owned_allocs;
    size_t bytes_allocated = 0;

    static constexpr int kKvGrowChunk = 16384;

    static bool grow_kv_buffers(std::vector<__half*>& k_buf, std::vector<__half*>& v_buf,
                                int& cur_cap, int dim, int max_ctx, int needed_len,
                                size_t& bytes_allocated, hipStream_t stream,
                                bool& grew, std::string& err) {
        grew = false;
        if (needed_len <= cur_cap) return true;
        if (needed_len > max_ctx) {
            err = "KV cache request exceeds max_ctx";
            return false;
        }
        int new_cap = ((needed_len + kKvGrowChunk - 1) / kKvGrowChunk) * kKvGrowChunk;
        if (new_cap < cur_cap + kKvGrowChunk) new_cap = cur_cap + kKvGrowChunk;
        new_cap = std::min(new_cap, max_ctx);
        const size_t old_bytes = static_cast<size_t>(cur_cap) * static_cast<size_t>(dim) * sizeof(__half);
        const size_t new_bytes = static_cast<size_t>(new_cap) * static_cast<size_t>(dim) * sizeof(__half);
        const size_t n_layers = k_buf.size();
        if (stream) (void)hipStreamSynchronize(stream);

        std::vector<__half*> new_k(n_layers, nullptr);
        std::vector<__half*> new_v(n_layers, nullptr);
        auto cleanup_new = [&]() {
            for (size_t l = 0; l < n_layers; ++l) {
                if (new_k[l]) (void)hipFree(new_k[l]);
                if (new_v[l]) (void)hipFree(new_v[l]);
            }
        };
        for (size_t l = 0; l < n_layers; ++l) {
            if (hipMalloc(&new_k[l], new_bytes) != hipSuccess ||
                hipMalloc(&new_v[l], new_bytes) != hipSuccess) {
                cleanup_new();
                err = "hipMalloc failed growing KV cache to " + std::to_string(new_cap) + " tokens";
                return false;
            }
            if (old_bytes > 0) {
                if (hipMemcpy(new_k[l], k_buf[l], old_bytes, hipMemcpyDeviceToDevice) != hipSuccess ||
                    hipMemcpy(new_v[l], v_buf[l], old_bytes, hipMemcpyDeviceToDevice) != hipSuccess) {
                    cleanup_new();
                    err = "hipMemcpy failed growing KV cache";
                    return false;
                }
            }
            if (new_bytes > old_bytes) {
                (void)hipMemset(reinterpret_cast<uint8_t*>(new_k[l]) + old_bytes, 0, new_bytes - old_bytes);
                (void)hipMemset(reinterpret_cast<uint8_t*>(new_v[l]) + old_bytes, 0, new_bytes - old_bytes);
            }
        }
        for (size_t l = 0; l < n_layers; ++l) {
            if (k_buf[l]) (void)hipFree(k_buf[l]);
            if (v_buf[l]) (void)hipFree(v_buf[l]);
            k_buf[l] = new_k[l];
            v_buf[l] = new_v[l];
        }
        const size_t total_old = n_layers * 2u * old_bytes;
        const size_t total_new = n_layers * 2u * new_bytes;
        if (bytes_allocated >= total_old) bytes_allocated -= total_old;
        else bytes_allocated = 0;
        bytes_allocated += total_new;
        cur_cap = new_cap;
        grew = true;
        return true;
    }

    bool ensure_kv_cap(int needed_pos, bool& grew, std::string& err) {
        return grow_kv_buffers(k_cache, v_cache, kv_cap, kv_dim, kv_max_ctx, needed_pos, bytes_allocated, stream, grew, err);
    }

    bool ensure_dspark_kv_cap(int needed_pos, bool& grew, std::string& err) {
        grew = false;
        if (!dspark.active) return true;
        return grow_kv_buffers(dspark.k_cache, dspark.v_cache, dspark.kv_cap, dspark.kv_dim, kv_max_ctx, needed_pos, bytes_allocated, stream, grew, err);
    }

    void* alloc(size_t bytes, std::string& err) {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) {
            err = "hipMalloc failed (" + std::to_string(bytes / (1024 * 1024)) + " MiB)";
            return nullptr;
        }
        owned_allocs.push_back(p);
        bytes_allocated += bytes;
        return p;
    }

    bool upload_tensor(const TensorView& tv, DevTensor& out, std::string& err) {
        out.type = tv.type;
        out.n_rows = static_cast<int>(tv.n_rows);
        out.n_cols = static_cast<int>(tv.n_cols);
        out.bytes = row_bytes(tv.type, tv.n_cols) * tv.n_rows;
        out.ptr = reinterpret_cast<uint8_t*>(alloc(out.bytes, err));
        if (!out.ptr) return false;
        HIP_CHECK(hipMemcpy(out.ptr, tv.data, out.bytes, hipMemcpyHostToDevice));
        return true;
    }

    // On-the-fly BF16/F16/F32 -> Q8_0 quantization for DSpark drafter weights (cuts VRAM & bandwidth ~47%).
    bool upload_tensor_q8_0(const TensorView& tv, DevTensor& out, std::string& err) {
        if ((tv.type != GGML_BF16 && tv.type != GGML_F16 && tv.type != GGML_F32) ||
            (tv.n_cols & 31u) != 0 || tv.n_rows * tv.n_cols < 65536u) {
            return upload_tensor(tv, out, err);
        }
        const size_t n_rows = tv.n_rows;
        const size_t n_cols = tv.n_cols;
        const size_t n_blocks_per_row = n_cols >> 5;
        const size_t dst_rb = n_blocks_per_row * 34u;
        const size_t src_rb = row_bytes(tv.type, n_cols);
        std::vector<uint8_t> qbuf(n_rows * dst_rb);

        auto quant_rows = [&](int tid, int nw) {
            const size_t chunk = (n_rows + static_cast<size_t>(nw) - 1u) / static_cast<size_t>(nw);
            const size_t r0 = static_cast<size_t>(tid) * chunk;
            const size_t r1 = std::min(n_rows, r0 + chunk);
            std::vector<float> tmp(n_cols);
            for (size_t r = r0; r < r1; ++r) {
                dequant_row(tv.data + r * src_rb, tv.type, static_cast<int>(n_cols), tmp.data());
                uint8_t* dr = qbuf.data() + r * dst_rb;
                for (size_t b = 0; b < n_blocks_per_row; ++b) {
                    const float* src = tmp.data() + (b << 5);
                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const float av = std::fabs(src[i]);
                        if (av > amax) amax = av;
                    }
                    const float d = amax / 127.0f;
                    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    uint8_t* blk = dr + b * 34u;
                    const __half dh = __float2half(d);
                    std::memcpy(blk, &dh, 2);
                    int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
                    for (int i = 0; i < 32; ++i) {
                        int q = static_cast<int>(std::lrintf(src[i] * inv_d));
                        if (q > 127) q = 127;
                        else if (q < -127) q = -127;
                        qs[i] = static_cast<int8_t>(q);
                    }
                }
            }
        };
        if (pool) pool->parallel_for([&](int tid, int nw) { quant_rows(tid, nw); });
        else quant_rows(0, 1);

        out.type = GGML_Q8_0;
        out.n_rows = static_cast<int>(n_rows);
        out.n_cols = static_cast<int>(n_cols);
        out.bytes = qbuf.size();
        out.ptr = reinterpret_cast<uint8_t*>(alloc(out.bytes, err));
        if (!out.ptr) return false;
        HIP_CHECK(hipMemcpy(out.ptr, qbuf.data(), out.bytes, hipMemcpyHostToDevice));
        return true;
    }

    ~HipState() {
        pool.reset();
        if (ev_router_done) (void)hipEventDestroy(ev_router_done);
        if (h_xn_pinned) (void)hipHostFree(h_xn_pinned);
        if (h_top_ids_pinned) (void)hipHostFree(h_top_ids_pinned);
        if (h_top_w_pinned) (void)hipHostFree(h_top_w_pinned);
        if (h_cold_acc_pinned) (void)hipHostFree(h_cold_acc_pinned);
        if (h_logits_pinned) (void)hipHostFree(h_logits_pinned);
        if (h_xn_batch_pinned) (void)hipHostFree(h_xn_batch_pinned);
        if (h_top_ids_batch_pinned) (void)hipHostFree(h_top_ids_batch_pinned);
        if (h_top_w_batch_pinned) (void)hipHostFree(h_top_w_batch_pinned);
        if (h_cold_acc_batch_pinned) (void)hipHostFree(h_cold_acc_batch_pinned);
        if (h_logits_batch_pinned) (void)hipHostFree(h_logits_batch_pinned);
        if (dspark.h_conf_pinned) (void)hipHostFree(dspark.h_conf_pinned);
        if (dspark.h_tok_pinned) (void)hipHostFree(dspark.h_tok_pinned);
        lt.destroy();
        if (hipblas) (void)hipblasDestroy(hipblas);
        for (__half* p : k_cache) if (p) (void)hipFree(p);
        for (__half* p : v_cache) if (p) (void)hipFree(p);
        for (__half* p : dspark.k_cache) if (p) (void)hipFree(p);
        for (__half* p : dspark.v_cache) if (p) (void)hipFree(p);
        for (void* p : owned_allocs) (void)hipFree(p);
        if (stream) (void)hipStreamDestroy(stream);
    }
};

bool matvec_hip_test(const uint8_t* w_host, uint32_t type, int n_rows, int n_cols,
                     const float* x_host, float* y_host, std::string& err) {
    const size_t w_bytes = row_bytes(type, static_cast<size_t>(n_cols)) * static_cast<size_t>(n_rows);
    uint8_t* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    if (hipMalloc(&d_w, w_bytes) != hipSuccess ||
        hipMalloc(&d_x, static_cast<size_t>(n_cols) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_y, static_cast<size_t>(n_rows) * sizeof(float)) != hipSuccess) {
        if (d_w) (void)hipFree(d_w);
        if (d_x) (void)hipFree(d_x);
        if (d_y) (void)hipFree(d_y);
        err = "hipMalloc failed in matvec_hip_test";
        return false;
    }
    bool ok = hipMemcpy(d_w, w_host, w_bytes, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_x, x_host, static_cast<size_t>(n_cols) * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
    if (ok) {
        launch_matvec(d_w, type, n_rows, n_cols, d_x, d_y, nullptr);
        ok = hipGetLastError() == hipSuccess &&
             hipMemcpy(y_host, d_y, static_cast<size_t>(n_rows) * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess;
    }
    (void)hipFree(d_w);
    (void)hipFree(d_x);
    (void)hipFree(d_y);
    if (!ok) err = "HIP execution failed in matvec_hip_test";
    return ok;
}

#else

struct Mc5Runner::HipState {};

#endif  // MC5_ENABLE_HIP

Mc5Runner::~Mc5Runner() {
    delete hip_;
    hip_ = nullptr;
}

bool Mc5Runner::init(const Mc5Model& model, const RunnerOptions& opts, std::string& err) {
    delete hip_;
    hip_ = nullptr;
    loras_.clear();
    dspark_.reset();
    cpu_last_taps_.clear();
    model_ = &model;
    opts_ = opts;
    stats_ = RuntimeStats{};
    stats_.ram_total_mib = detect_system_ram_mib();
    stats_.gpu_usage_limit = opts.gpu_usage_limit > 0 ? std::clamp(opts.gpu_usage_limit, 1, 100) : 100;
    stats_.mmapped = model.is_mmapped;
    stats_.load_ms = model.load_ms;

    // Load optional LoRA adapters
    for (const auto& lp : opts.lora_paths) {
        if (lp.empty()) continue;
        strata::core::LoraAdapter adapter;
        if (!adapter.load(lp, err)) return false;
        loras_.push_back(std::move(adapter));
    }
    stats_.lora_count = static_cast<int>(loras_.size());

    // Load optional DSpark block drafter
    if (!opts.draft_path.empty()) {
        auto ds = std::make_unique<Mc5DsparkModel>();
        if (!ds->load(opts.draft_path, model.cfg, err, model.is_mmapped)) return false;
        dspark_ = std::move(ds);
    }
    if (dspark_) {
        stats_.has_drafter = true;
        stats_.draft_window = opts.draft_window > 0 ? std::min(opts.draft_window, dspark_->cfg.block_size)
                                                    : dspark_->cfg.block_size;
        stats_.draft_conf = opts.draft_conf;
    }

    const auto& cfg = model.cfg;
    const int moe_layers = std::max(0, cfg.n_layers - cfg.n_dense_layers);
    stats_.experts_total = moe_layers * cfg.n_expert;

    limiter_.set_limit_percent(stats_.gpu_usage_limit);

    const uint64_t footprint_mib = (model.total_tensor_bytes + (1024 * 1024 - 1)) / (1024 * 1024);

#ifdef MC5_ENABLE_HIP
    int device_count = 0;
    if (!opts.cpu_only && hipGetDeviceCount(&device_count) == hipSuccess && device_count > 0) {
        const int dev = std::clamp(opts.device_id, 0, device_count - 1);
        if (hipSetDevice(dev) == hipSuccess) {
            hipDeviceProp_t prop{};
            HIP_CHECK(hipGetDeviceProperties(&prop, dev));
            size_t free_b = 0, total_b = 0;
            HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
            const uint64_t total_vram_mib = total_b / (1024 * 1024);
            const uint64_t free_vram_mib = free_b / (1024 * 1024);

            plan_ = strata::core::plan_minicpm5_runtime(
                free_vram_mib, stats_.ram_total_mib, footprint_mib,
                opts.vram_cap_mib, opts.vram_reserve_mib, opts.gpu_usage_limit);

            stats_.using_hip = true;
            stats_.device_name = prop.name;
            stats_.hip_arch = prop.gcnArchName;
            stats_.vram_total_mib = total_vram_mib;
            stats_.vram_reserve_mib = plan_.reserve_vram_mib;
            stats_.vram_budget_mib = plan_.engine_vram_budget_mib;
            stats_.gpu_usage_limit = plan_.gpu_usage_limit_percent;
            stats_.plan_note = plan_.note;
            limiter_.set_limit_percent(stats_.gpu_usage_limit);

            hip_ = new HipState();
            hip_->has_wmma = strata::kernels::hip_unsloth::gcn_has_wmma(prop.gcnArchName);
            HIP_CHECK(hipStreamCreate(&hip_->stream));
            HIP_CHECK(hipEventCreateWithFlags(&hip_->ev_router_done, hipEventDisableTiming));
            HIPBLAS_CHECK(hipblasCreate(&hip_->hipblas));
            HIPBLAS_CHECK(hipblasSetStream(hip_->hipblas, hip_->stream));
            if (!hip_->lt.init(err)) return false;

            // Upload global LM head + final norm + precomputed RoPE inverse frequencies
            hip_->output_norm = reinterpret_cast<float*>(hip_->alloc(cfg.n_embd * sizeof(float), err));
            if (!hip_->output_norm) return false;
            HIP_CHECK(hipMemcpy(hip_->output_norm, model.output_norm.data(), cfg.n_embd * sizeof(float), hipMemcpyHostToDevice));
            if (!hip_->upload_tensor(model.output_weight, hip_->output_weight, err)) return false;

            const int half_rot = std::max(1, cfg.n_rot / 2);
            std::vector<float> h_inv_freq(half_rot);
            for (int i = 0; i < half_rot; ++i) {
                h_inv_freq[i] = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * i) / static_cast<float>(cfg.n_rot));
            }
            hip_->d_rope_inv_freq = reinterpret_cast<float*>(hip_->alloc(half_rot * sizeof(float), err));
            if (!hip_->d_rope_inv_freq) return false;
            HIP_CHECK(hipMemcpy(hip_->d_rope_inv_freq, h_inv_freq.data(), half_rot * sizeof(float), hipMemcpyHostToDevice));

            // Allocate FP16 KV caches lazily (start at min(max_ctx, 16384), grow on demand in 16384-token chunks)
            hip_->kv_max_ctx = opts.max_ctx;
            hip_->kv_dim = cfg.n_head_kv * cfg.head_dim;
            hip_->kv_cap = std::min(opts.max_ctx, HipState::kKvGrowChunk);
            const size_t kv_bytes = static_cast<size_t>(hip_->kv_cap) * static_cast<size_t>(hip_->kv_dim) * sizeof(__half);
            hip_->k_cache.resize(cfg.n_layers, nullptr);
            hip_->v_cache.resize(cfg.n_layers, nullptr);
            for (int l = 0; l < cfg.n_layers; ++l) {
                if (hipMalloc(&hip_->k_cache[l], kv_bytes) != hipSuccess ||
                    hipMalloc(&hip_->v_cache[l], kv_bytes) != hipSuccess) {
                    err = "hipMalloc failed allocating initial KV cache (" + std::to_string(hip_->kv_cap) + " tokens)";
                    return false;
                }
                hip_->bytes_allocated += kv_bytes * 2u;
                HIP_CHECK(hipMemset(hip_->k_cache[l], 0, kv_bytes));
                HIP_CHECK(hipMemset(hip_->v_cache[l], 0, kv_bytes));
            }

            // Allocate single-token GPU scratch buffers
            const int N = cfg.n_embd;
            const int QDIM = cfg.n_head * cfg.head_dim;
            const int KVDIM = cfg.n_head_kv * cfg.head_dim;
            const int max_ff = std::max({cfg.n_ff_dense, cfg.n_ff, cfg.n_ff_shexp, 1});
            const int tk = std::max(cfg.top_k, 1);
            const int ne = std::max(cfg.n_expert, 1);

            hip_->d_x = reinterpret_cast<float*>(hip_->alloc(N * sizeof(float), err));
            hip_->d_xn = reinterpret_cast<float*>(hip_->alloc(N * sizeof(float), err));
            hip_->d_q = reinterpret_cast<float*>(hip_->alloc(QDIM * sizeof(float), err));
            hip_->d_k_tmp = reinterpret_cast<float*>(hip_->alloc(KVDIM * sizeof(float), err));
            hip_->d_v_tmp = reinterpret_cast<float*>(hip_->alloc(KVDIM * sizeof(float), err));
            hip_->d_gate = reinterpret_cast<float*>(hip_->alloc(QDIM * sizeof(float), err));
            hip_->d_attn_out = reinterpret_cast<float*>(hip_->alloc(QDIM * sizeof(float), err));
            hip_->d_proj = reinterpret_cast<float*>(hip_->alloc(N * sizeof(float), err));
            hip_->d_ffn_g = reinterpret_cast<float*>(hip_->alloc(max_ff * sizeof(float), err));
            hip_->d_ffn_u = reinterpret_cast<float*>(hip_->alloc(max_ff * sizeof(float), err));
            hip_->d_ffn_tmp = reinterpret_cast<float*>(hip_->alloc(N * sizeof(float), err));
            hip_->d_cold_tmp = reinterpret_cast<float*>(hip_->alloc(N * sizeof(float), err));
            hip_->d_router_logits = reinterpret_cast<float*>(hip_->alloc(ne * sizeof(float), err));
            hip_->d_top_ids = reinterpret_cast<int32_t*>(hip_->alloc(tk * sizeof(int32_t), err));
            hip_->d_top_w = reinterpret_cast<float*>(hip_->alloc(tk * sizeof(float), err));
            hip_->d_moe_mid = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(tk) * std::max(cfg.n_ff, 1) * sizeof(float), err));
            hip_->d_moe_parts = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(tk) * N * sizeof(float), err));
            hip_->d_logits = reinterpret_cast<float*>(hip_->alloc(cfg.n_vocab * sizeof(float), err));
            if (!hip_->d_logits) return false;

            // Allocate batched prefill & M=1..8 verify GPU scratch buffers
            const uint64_t budget_bytes = plan_.engine_vram_budget_mib * 1024ull * 1024ull;
            int chunk_cap = (budget_bytes >= 11ull * 1024 * 1024 * 1024 && model.total_tensor_bytes <= 12ull * 1024 * 1024 * 1024) ? 512 : 256;
            chunk_cap = std::max(16, std::min(chunk_cap, std::max(16, opts.max_ctx)));
            hip_->chunk_cap = chunk_cap;

            const size_t max_w_elems = std::max<size_t>({
                static_cast<size_t>(QDIM) * N,
                static_cast<size_t>(max_ff) * N,
                static_cast<size_t>(std::min(cfg.n_vocab, 16384)) * N,
                16384u});
            hip_->w_f16_scratch_elems = max_w_elems;
            size_t max_x_f16_elems = static_cast<size_t>(chunk_cap) * std::max({N, QDIM, max_ff});
            if (dspark_) {
                const auto& dc = dspark_->cfg;
                const size_t ds_taps = dc.target_layer_ids.size() * static_cast<size_t>(dc.n_embd);
                max_x_f16_elems = std::max(max_x_f16_elems, static_cast<size_t>(std::max(chunk_cap, dc.block_size)) * std::max<size_t>({static_cast<size_t>(dc.n_embd), static_cast<size_t>(dc.n_ff), ds_taps}));
            }
            const int P_max = chunk_cap * tk;
            hip_->max_work_tiles = (P_max / 32) + ne + 16;

            hip_->d_w_f16 = reinterpret_cast<__half*>(hip_->alloc(max_w_elems * sizeof(__half), err));
            hip_->d_x_f16 = reinterpret_cast<__half*>(hip_->alloc(max_x_f16_elems * sizeof(__half), err));
            hip_->d_attn_out_f16 = reinterpret_cast<__half*>(hip_->alloc(static_cast<size_t>(chunk_cap) * QDIM * sizeof(__half), err));
            hip_->d_ffn_g_f16 = reinterpret_cast<__half*>(hip_->alloc(static_cast<size_t>(chunk_cap) * max_ff * sizeof(__half), err));
            hip_->d_x_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * N * sizeof(float), err));
            hip_->d_xn_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * N * sizeof(float), err));
            hip_->d_q_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * QDIM * sizeof(float), err));
            hip_->d_k_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * KVDIM * sizeof(float), err));
            hip_->d_v_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * KVDIM * sizeof(float), err));
            hip_->d_gate_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * QDIM * sizeof(float), err));
            hip_->d_attn_out_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * QDIM * sizeof(float), err));
            hip_->d_proj_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * N * sizeof(float), err));
            hip_->d_ffn_g_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * max_ff * sizeof(float), err));
            hip_->d_ffn_u_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * max_ff * sizeof(float), err));
            hip_->d_ffn_tmp_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * N * sizeof(float), err));
            hip_->d_cold_tmp_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * N * sizeof(float), err));
            hip_->d_router_logits_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * ne * sizeof(float), err));
            hip_->d_top_ids_batch = reinterpret_cast<int32_t*>(hip_->alloc(static_cast<size_t>(P_max) * sizeof(int32_t), err));
            hip_->d_top_w_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(P_max) * sizeof(float), err));
            hip_->d_moe_mid_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(8 * tk) * std::max(cfg.n_ff, 1) * sizeof(float), err));
            hip_->d_moe_mid_f16_batch = reinterpret_cast<__half*>(hip_->alloc(static_cast<size_t>(P_max) * std::max(cfg.n_ff, 1) * sizeof(__half), err));
            hip_->d_moe_parts_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(P_max) * N * sizeof(float), err));
            hip_->d_moe_x_f16 = reinterpret_cast<__half*>(hip_->alloc(static_cast<size_t>(P_max) * N * sizeof(__half), err));
            hip_->d_moe_out_grouped = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(P_max) * N * sizeof(float), err));
            hip_->d_logits_batch = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(8) * cfg.n_vocab * sizeof(float), err));
            if (!hip_->d_logits_batch) return false;
            {
                const int max_h = std::max(cfg.n_head, dspark_ ? dspark_->cfg.n_head : 0);
                const int max_hd = std::max(cfg.head_dim, dspark_ ? dspark_->cfg.head_dim : 0);
                const int split_slots = 8 * max_h * hip_->attn_max_split;
                hip_->d_attn_split_ml = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(split_slots) * 2 * sizeof(float), err));
                hip_->d_attn_split_o = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(split_slots) * max_hd * sizeof(float), err));
                if (!hip_->d_attn_split_o) return false;
            }

            int max_r = 64;
            for (const auto& ad : loras_) {
                for (const auto& p : ad.pairs()) max_r = std::max(max_r, p.rank);
            }
            hip_->max_lora_rank = max_r;
            hip_->d_lora_h = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(chunk_cap) * max_r * sizeof(float), err));

            hip_->d_m8_uniq_exp = reinterpret_cast<int32_t*>(hip_->alloc(static_cast<size_t>(8 * tk) * sizeof(int32_t), err));
            hip_->d_m8_uniq_cnt = reinterpret_cast<int32_t*>(hip_->alloc(static_cast<size_t>(8 * tk) * sizeof(int32_t), err));
            hip_->d_m8_uniq_toks = reinterpret_cast<int32_t*>(hip_->alloc(static_cast<size_t>(8 * tk * 8) * sizeof(int32_t), err));
            hip_->d_m8_uniq_slots = reinterpret_cast<int32_t*>(hip_->alloc(static_cast<size_t>(8 * tk * 8) * sizeof(int32_t), err));
            hip_->d_m8_n_uniq = reinterpret_cast<int32_t*>(hip_->alloc(sizeof(int32_t), err));
            hip_->d_exp_count = reinterpret_cast<int32_t*>(hip_->alloc(ne * sizeof(int32_t), err));
            hip_->d_exp_offset = reinterpret_cast<int32_t*>(hip_->alloc((ne + 1) * sizeof(int32_t), err));
            hip_->d_sorted_tok = reinterpret_cast<int32_t*>(hip_->alloc(P_max * sizeof(int32_t), err));
            hip_->d_sorted_slot = reinterpret_cast<int32_t*>(hip_->alloc(P_max * sizeof(int32_t), err));
            hip_->d_work_tiles = reinterpret_cast<hip_k::MoeWorkTile*>(hip_->alloc(hip_->max_work_tiles * sizeof(hip_k::MoeWorkTile), err));
            hip_->d_n_work_tiles = reinterpret_cast<int32_t*>(hip_->alloc(sizeof(int32_t), err));
            if (!hip_->d_n_work_tiles) return false;

            // Pinned host DMA & scratch buffers
            HIP_CHECK(hipHostMalloc(&hip_->h_xn_pinned, N * sizeof(float), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&hip_->h_top_ids_pinned, tk * sizeof(int32_t), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&hip_->h_top_w_pinned, tk * sizeof(float), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&hip_->h_cold_acc_pinned, N * sizeof(float), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&hip_->h_logits_pinned, cfg.n_vocab * sizeof(float), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&hip_->h_xn_batch_pinned, static_cast<size_t>(chunk_cap) * N * sizeof(float), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&hip_->h_top_ids_batch_pinned, static_cast<size_t>(P_max) * sizeof(int32_t), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&hip_->h_top_w_batch_pinned, static_cast<size_t>(P_max) * sizeof(float), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&hip_->h_cold_acc_batch_pinned, static_cast<size_t>(chunk_cap) * N * sizeof(float), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&hip_->h_logits_batch_pinned, static_cast<size_t>(8) * cfg.n_vocab * sizeof(float), hipHostMallocDefault));
            hip_->h_x.assign(N, 0.0f);
            hip_->h_x_batch.assign(static_cast<size_t>(chunk_cap) * N, 0.0f);
            hip_->h_cold_mid.assign(tk, std::vector<float>(std::max(cfg.n_ff, 1), 0.0f));
            hip_->h_cold_out.assign(tk, std::vector<float>(N, 0.0f));

            // Upload LoRA pairs matching a canonical name
            auto upload_lora = [&](const std::string& canon, int in_f, int out_f, std::vector<DevLoraPair>& dst) -> bool {
                for (const auto& ad : loras_) {
                    const auto* p = ad.find(canon);
                    if (!p || p->in_features != in_f || p->out_features != out_f || p->rank <= 0) continue;
                    DevLoraPair dlp;
                    dlp.rank = p->rank;
                    dlp.in_features = p->in_features;
                    dlp.out_features = p->out_features;
                    dlp.scale = p->scale;
                    dlp.a = reinterpret_cast<float*>(hip_->alloc(p->a.size() * sizeof(float), err));
                    dlp.b = reinterpret_cast<float*>(hip_->alloc(p->b.size() * sizeof(float), err));
                    if (!dlp.a || !dlp.b) return false;
                    HIP_CHECK(hipMemcpy(dlp.a, p->a.data(), p->a.size() * sizeof(float), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dlp.b, p->b.data(), p->b.size() * sizeof(float), hipMemcpyHostToDevice));
                    dst.push_back(dlp);
                    ++stats_.lora_tensors_bound;
                }
                return true;
            };
            if (!upload_lora("output", N, cfg.n_vocab, hip_->lora_output)) return false;

            // Upload dense trunk + shared experts + router weights + pointer tables per layer
            hip_->layers.resize(cfg.n_layers);
            for (int l = 0; l < cfg.n_layers; ++l) {
                const auto& lw = model.layers[l];
                auto& dl = hip_->layers[l];
                dl.is_dense = lw.is_dense;
                if (dspark_) {
                    for (size_t t = 0; t < dspark_->cfg.target_layer_ids.size(); ++t) {
                        if (dspark_->cfg.target_layer_ids[t] == l) {
                            dl.tap_slot = static_cast<int>(t);
                            break;
                        }
                    }
                }
                dl.attn_norm = reinterpret_cast<float*>(hip_->alloc(N * sizeof(float), err));
                dl.ffn_norm = reinterpret_cast<float*>(hip_->alloc(N * sizeof(float), err));
                if (!dl.attn_norm || !dl.ffn_norm) return false;
                HIP_CHECK(hipMemcpy(dl.attn_norm, lw.attn_norm.data(), N * sizeof(float), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(dl.ffn_norm, lw.ffn_norm.data(), N * sizeof(float), hipMemcpyHostToDevice));
                if (!hip_->upload_tensor(lw.attn_q, dl.attn_q, err)) return false;
                if (!hip_->upload_tensor(lw.attn_k, dl.attn_k, err)) return false;
                if (!hip_->upload_tensor(lw.attn_v, dl.attn_v, err)) return false;
                if (!hip_->upload_tensor(lw.attn_output, dl.attn_output, err)) return false;
                if (!hip_->upload_tensor(lw.attn_gate, dl.attn_gate, err)) return false;

                const std::string pfx = "blk." + std::to_string(l) + ".";
                if (!upload_lora(pfx + "attn_q", N, QDIM, dl.lora_q)) return false;
                if (!upload_lora(pfx + "attn_k", N, KVDIM, dl.lora_k)) return false;
                if (!upload_lora(pfx + "attn_v", N, KVDIM, dl.lora_v)) return false;
                if (!upload_lora(pfx + "attn_gate", N, QDIM, dl.lora_gate)) return false;
                if (!upload_lora(pfx + "attn_output", QDIM, N, dl.lora_output)) return false;

                if (lw.is_dense) {
                    if (!hip_->upload_tensor(lw.ffn_gate, dl.ffn_gate, err)) return false;
                    if (!hip_->upload_tensor(lw.ffn_up, dl.ffn_up, err)) return false;
                    if (!hip_->upload_tensor(lw.ffn_down, dl.ffn_down, err)) return false;
                    if (!upload_lora(pfx + "ffn_gate", N, cfg.n_ff_dense, dl.lora_ffn_gate)) return false;
                    if (!upload_lora(pfx + "ffn_up", N, cfg.n_ff_dense, dl.lora_ffn_up)) return false;
                    if (!upload_lora(pfx + "ffn_down", cfg.n_ff_dense, N, dl.lora_ffn_down)) return false;
                } else {
                    if (!hip_->upload_tensor(lw.ffn_gate_shexp, dl.ffn_gate_shexp, err)) return false;
                    if (!hip_->upload_tensor(lw.ffn_up_shexp, dl.ffn_up_shexp, err)) return false;
                    if (!hip_->upload_tensor(lw.ffn_down_shexp, dl.ffn_down_shexp, err)) return false;
                    if (!upload_lora(pfx + "ffn_gate_shexp", N, cfg.n_ff_shexp, dl.lora_shexp_gate)) return false;
                    if (!upload_lora(pfx + "ffn_up_shexp", N, cfg.n_ff_shexp, dl.lora_shexp_up)) return false;
                    if (!upload_lora(pfx + "ffn_down_shexp", cfg.n_ff_shexp, N, dl.lora_shexp_down)) return false;

                    const size_t rw_bytes = static_cast<size_t>(cfg.n_expert) * N * sizeof(float);
                    dl.router_weight = reinterpret_cast<float*>(hip_->alloc(rw_bytes, err));
                    if (!dl.router_weight) return false;
                    HIP_CHECK(hipMemcpy(dl.router_weight, lw.router_weight.data(), rw_bytes, hipMemcpyHostToDevice));
                    if (!lw.router_bias.empty()) {
                        const size_t rb_bytes = static_cast<size_t>(cfg.n_expert) * sizeof(float);
                        dl.router_bias = reinterpret_cast<float*>(hip_->alloc(rb_bytes, err));
                        if (!dl.router_bias) return false;
                        HIP_CHECK(hipMemcpy(dl.router_bias, lw.router_bias.data(), rb_bytes, hipMemcpyHostToDevice));
                    }

                    dl.exp_gate.assign(cfg.n_expert, nullptr);
                    dl.exp_up.assign(cfg.n_expert, nullptr);
                    dl.exp_down.assign(cfg.n_expert, nullptr);
                    const size_t ptr_bytes = static_cast<size_t>(cfg.n_expert) * sizeof(uint8_t*);
                    dl.d_exp_gate_ptrs = reinterpret_cast<const uint8_t**>(hip_->alloc(ptr_bytes, err));
                    dl.d_exp_up_ptrs = reinterpret_cast<const uint8_t**>(hip_->alloc(ptr_bytes, err));
                    dl.d_exp_down_ptrs = reinterpret_cast<const uint8_t**>(hip_->alloc(ptr_bytes, err));
                    if (!dl.d_exp_gate_ptrs || !dl.d_exp_up_ptrs || !dl.d_exp_down_ptrs) return false;
                }
            }

            // Upload DSpark drafter BEFORE MoE expert placement so VRAM budget accounts for it cleanly
            if (dspark_) {
                auto& ds = hip_->dspark;
                const auto& dc = dspark_->cfg;
                ds.active = true;
                if (!hip_->upload_tensor_q8_0(dspark_->fc, ds.fc, err)) return false;
                ds.enc_norm = reinterpret_cast<float*>(hip_->alloc(dc.n_embd * sizeof(float), err));
                ds.output_norm = reinterpret_cast<float*>(hip_->alloc(dc.n_embd * sizeof(float), err));
                if (!ds.enc_norm || !ds.output_norm) return false;
                HIP_CHECK(hipMemcpy(ds.enc_norm, dspark_->enc_norm.data(), dc.n_embd * sizeof(float), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(ds.output_norm, dspark_->output_norm.data(), dc.n_embd * sizeof(float), hipMemcpyHostToDevice));

                if (dspark_->markov_w1.data && dspark_->markov_w2.data) {
                    if (!hip_->upload_tensor(dspark_->markov_w1, ds.markov_w1, err)) return false;
                    if (!hip_->upload_tensor_q8_0(dspark_->markov_w2, ds.markov_w2, err)) return false;
                }
                if (dc.has_confidence_head && !dspark_->conf_w.empty()) {
                    ds.conf_w = reinterpret_cast<float*>(hip_->alloc(dspark_->conf_w.size() * sizeof(float), err));
                    if (!ds.conf_w) return false;
                    HIP_CHECK(hipMemcpy(ds.conf_w, dspark_->conf_w.data(), dspark_->conf_w.size() * sizeof(float), hipMemcpyHostToDevice));
                    ds.conf_b = dspark_->conf_b;
                }

                const int ds_half_rot = std::max(1, dc.n_rot / 2);
                std::vector<float> ds_inv_freq(ds_half_rot);
                for (int i = 0; i < ds_half_rot; ++i) {
                    ds_inv_freq[i] = 1.0f / std::pow(dc.rope_theta, static_cast<float>(2 * i) / static_cast<float>(dc.n_rot));
                }
                ds.d_rope_inv_freq = reinterpret_cast<float*>(hip_->alloc(ds_half_rot * sizeof(float), err));
                if (!ds.d_rope_inv_freq) return false;
                HIP_CHECK(hipMemcpy(ds.d_rope_inv_freq, ds_inv_freq.data(), ds_half_rot * sizeof(float), hipMemcpyHostToDevice));

                ds.kv_dim = dc.n_head_kv * dc.head_dim;
                ds.kv_cap = std::min(opts.max_ctx, HipState::kKvGrowChunk);
                const size_t ds_kv_bytes = static_cast<size_t>(ds.kv_cap) * static_cast<size_t>(ds.kv_dim) * sizeof(__half);
                ds.k_cache.resize(dc.n_layers, nullptr);
                ds.v_cache.resize(dc.n_layers, nullptr);
                ds.layers.resize(dc.n_layers);
                for (int l = 0; l < dc.n_layers; ++l) {
                    if (hipMalloc(&ds.k_cache[l], ds_kv_bytes) != hipSuccess ||
                        hipMalloc(&ds.v_cache[l], ds_kv_bytes) != hipSuccess) {
                        err = "hipMalloc failed allocating initial DSpark KV cache (" + std::to_string(ds.kv_cap) + " tokens)";
                        return false;
                    }
                    hip_->bytes_allocated += ds_kv_bytes * 2u;
                    HIP_CHECK(hipMemset(ds.k_cache[l], 0, ds_kv_bytes));
                    HIP_CHECK(hipMemset(ds.v_cache[l], 0, ds_kv_bytes));

                    const auto& sl = dspark_->layers[l];
                    auto& dl = ds.layers[l];
                    dl.attn_norm = reinterpret_cast<float*>(hip_->alloc(dc.n_embd * sizeof(float), err));
                    dl.ffn_norm = reinterpret_cast<float*>(hip_->alloc(dc.n_embd * sizeof(float), err));
                    dl.attn_q_norm = reinterpret_cast<float*>(hip_->alloc(dc.head_dim * sizeof(float), err));
                    dl.attn_k_norm = reinterpret_cast<float*>(hip_->alloc(dc.head_dim * sizeof(float), err));
                    if (!dl.attn_norm || !dl.ffn_norm || !dl.attn_q_norm || !dl.attn_k_norm) return false;
                    HIP_CHECK(hipMemcpy(dl.attn_norm, sl.attn_norm.data(), dc.n_embd * sizeof(float), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dl.ffn_norm, sl.ffn_norm.data(), dc.n_embd * sizeof(float), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dl.attn_q_norm, sl.attn_q_norm.data(), dc.head_dim * sizeof(float), hipMemcpyHostToDevice));
                    HIP_CHECK(hipMemcpy(dl.attn_k_norm, sl.attn_k_norm.data(), dc.head_dim * sizeof(float), hipMemcpyHostToDevice));
                    if (!hip_->upload_tensor_q8_0(sl.attn_q, dl.attn_q, err)) return false;
                    if (!hip_->upload_tensor_q8_0(sl.attn_k, dl.attn_k, err)) return false;
                    if (!hip_->upload_tensor_q8_0(sl.attn_v, dl.attn_v, err)) return false;
                    if (!hip_->upload_tensor_q8_0(sl.attn_output, dl.attn_output, err)) return false;
                    if (!hip_->upload_tensor_q8_0(sl.ffn_gate, dl.ffn_gate, err)) return false;
                    if (!hip_->upload_tensor_q8_0(sl.ffn_up, dl.ffn_up, err)) return false;
                    if (!hip_->upload_tensor_q8_0(sl.ffn_down, dl.ffn_down, err)) return false;
                }

                const int ds_qdim = dc.n_head * dc.head_dim;
                const int ds_kvdim = dc.n_head_kv * dc.head_dim;
                const int ds_rows_max = std::max(chunk_cap, dc.block_size);
                const size_t taps_dim = dc.target_layer_ids.size() * static_cast<size_t>(dc.n_embd);
                ds.d_target_taps = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(ds_rows_max) * taps_dim * sizeof(float), err));
                ds.d_x = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(dc.block_size) * dc.n_embd * sizeof(float), err));
                ds.d_xn = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(ds_rows_max) * dc.n_embd * sizeof(float), err));
                ds.d_h = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(ds_rows_max) * dc.n_embd * sizeof(float), err));
                ds.d_q = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(dc.block_size) * ds_qdim * sizeof(float), err));
                ds.d_k = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(ds_rows_max) * ds_kvdim * sizeof(float), err));
                ds.d_v = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(ds_rows_max) * ds_kvdim * sizeof(float), err));
                ds.d_attn_out = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(dc.block_size) * ds_qdim * sizeof(float), err));
                ds.d_proj = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(dc.block_size) * dc.n_embd * sizeof(float), err));
                ds.d_g = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(dc.block_size) * dc.n_ff * sizeof(float), err));
                ds.d_u = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(dc.block_size) * dc.n_ff * sizeof(float), err));
                ds.d_markov_emb = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(dc.markov_rank) * sizeof(float), err));
                ds.d_markov_bias = reinterpret_cast<float*>(hip_->alloc(static_cast<size_t>(cfg.n_vocab) * sizeof(float), err));
                ds.d_scalar_f = reinterpret_cast<float*>(hip_->alloc(sizeof(float), err));
                ds.d_scalar_i = reinterpret_cast<int32_t*>(hip_->alloc(sizeof(int32_t), err));
                if (!ds.d_scalar_i) return false;
                HIP_CHECK(hipHostMalloc(&ds.h_conf_pinned, sizeof(float), hipHostMallocDefault));
                HIP_CHECK(hipHostMalloc(&ds.h_tok_pinned, sizeof(int32_t), hipHostMallocDefault));
                ds.h_block_x.assign(static_cast<size_t>(dc.block_size) * dc.n_embd, 0.0f);
            }

            // Place MoE experts in VRAM using ONE contiguous 16B-aligned slab per layer.
            auto align16 = [](size_t v) -> size_t { return (v + 15u) & ~size_t(15u); };
            int on_gpu = 0;
            for (int l = 0; l < cfg.n_layers; ++l) {
                const auto& lw = model.layers[l];
                auto& dl = hip_->layers[l];
                if (lw.is_dense) continue;

                const size_t eg = lw.ffn_gate_exps.expert_bytes;
                const size_t eu = lw.ffn_up_exps.expert_bytes;
                const size_t ed = lw.ffn_down_exps.expert_bytes;
                const size_t eg_a = align16(eg);
                const size_t eu_a = align16(eu);
                const size_t ed_a = align16(ed);
                const size_t per_exp = eg_a + eu_a + ed_a;

                int max_fit = cfg.n_expert;
                if (opts.force_vram_experts_per_layer >= 0) {
                    max_fit = std::min(max_fit, opts.force_vram_experts_per_layer);
                }
                if (per_exp == 0 || hip_->bytes_allocated >= budget_bytes) {
                    max_fit = 0;
                } else {
                    const uint64_t rem = budget_bytes - hip_->bytes_allocated;
                    const int fit_by_budget = static_cast<int>(rem / per_exp);
                    max_fit = std::min(max_fit, fit_by_budget);
                }

                if (max_fit > 0) {
                    const size_t slab_bytes = static_cast<size_t>(max_fit) * per_exp;
                    uint8_t* slab = reinterpret_cast<uint8_t*>(hip_->alloc(slab_bytes, err));
                    if (!slab) {
                        err.clear();
                        max_fit /= 2;
                        if (max_fit > 0) {
                            slab = reinterpret_cast<uint8_t*>(hip_->alloc(static_cast<size_t>(max_fit) * per_exp, err));
                            if (!slab) { err.clear(); max_fit = 0; }
                        }
                    }
                    if (slab && max_fit > 0) {
                        uint8_t* cur = slab;
                        for (int e = 0; e < max_fit; ++e) {
                            uint8_t* pg = cur; cur += eg_a;
                            uint8_t* pu = cur; cur += eu_a;
                            uint8_t* pd = cur; cur += ed_a;
                            HIP_CHECK(hipMemcpy(pg, lw.ffn_gate_exps.expert_ptr(e), eg, hipMemcpyHostToDevice));
                            HIP_CHECK(hipMemcpy(pu, lw.ffn_up_exps.expert_ptr(e), eu, hipMemcpyHostToDevice));
                            HIP_CHECK(hipMemcpy(pd, lw.ffn_down_exps.expert_ptr(e), ed, hipMemcpyHostToDevice));
                            dl.exp_gate[e] = pg;
                            dl.exp_up[e] = pu;
                            dl.exp_down[e] = pd;
                            ++on_gpu;
                        }
                    }
                }

                dl.all_experts_on_gpu = (max_fit == cfg.n_expert);
                const size_t ptr_bytes = static_cast<size_t>(cfg.n_expert) * sizeof(uint8_t*);
                HIP_CHECK(hipMemcpy(dl.d_exp_gate_ptrs, dl.exp_gate.data(), ptr_bytes, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(dl.d_exp_up_ptrs, dl.exp_up.data(), ptr_bytes, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(dl.d_exp_down_ptrs, dl.exp_down.data(), ptr_bytes, hipMemcpyHostToDevice));
            }

            stats_.experts_on_gpu = on_gpu;
            stats_.experts_on_cpu = stats_.experts_total - on_gpu;
            stats_.cpu_expert_offload = stats_.experts_on_cpu > 0;
            stats_.vram_used_mib = (hip_->bytes_allocated + (1024 * 1024 - 1)) / (1024 * 1024);
            if (stats_.cpu_expert_offload) {
                hip_->pool = std::make_unique<CpuWorkerPool>(16);
            }
            // Pre-warm our own HIP module (.co fatbinary) AND hipblasLt heuristics so first forward_batch runs at full speed
            {
                hip_k::rms_norm_batch_kernel<<<1, 256, 0, hip_->stream>>>(
                    hip_->d_x_batch, hip_->output_norm, N, cfg.rms_eps, hip_->d_xn_batch);
                hip_k::f32_to_f16_kernel<<<1, 256, 0, hip_->stream>>>(
                    hip_->d_xn_batch, hip_->d_x_f16, static_cast<size_t>(N));
                const int cc = hip_->chunk_cap;
                std::string werr;
                (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16F, HIP_R_16F, HIP_R_32F, QDIM, cc, N,
                                      hip_->d_w_f16, hip_->d_x_f16, hip_->d_q_batch, QDIM, hip_->stream, werr);
                (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16F, HIP_R_16F, HIP_R_32F, KVDIM, cc, N,
                                      hip_->d_w_f16, hip_->d_x_f16, hip_->d_k_batch, KVDIM, hip_->stream, werr);
                (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16F, HIP_R_16F, HIP_R_32F, N, cc, QDIM,
                                      hip_->d_w_f16, hip_->d_attn_out_f16, hip_->d_proj_batch, N, hip_->stream, werr);
                if (cfg.n_ff_dense > 0) {
                    (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16F, HIP_R_16F, HIP_R_32F, cfg.n_ff_dense, cc, N,
                                          hip_->d_w_f16, hip_->d_x_f16, hip_->d_ffn_g_batch, cfg.n_ff_dense, hip_->stream, werr);
                    (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16F, HIP_R_16F, HIP_R_32F, N, cc, cfg.n_ff_dense,
                                          hip_->d_w_f16, hip_->d_ffn_g_f16, hip_->d_ffn_tmp_batch, N, hip_->stream, werr);
                }
                if (cfg.n_ff_shexp > 0) {
                    (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16F, HIP_R_16F, HIP_R_32F, cfg.n_ff_shexp, cc, N,
                                          hip_->d_w_f16, hip_->d_x_f16, hip_->d_ffn_g_batch, cfg.n_ff_shexp, hip_->stream, werr);
                    (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16F, HIP_R_16F, HIP_R_32F, N, cc, cfg.n_ff_shexp,
                                          hip_->d_w_f16, hip_->d_ffn_g_f16, hip_->d_ffn_tmp_batch, N, hip_->stream, werr);
                }
                if (cfg.n_expert > 0 && cfg.n_dense_layers < cfg.n_layers && hip_->layers[cfg.n_dense_layers].router_weight) {
                    (void)hip_->lt.matmul(hip_->hipblas, HIP_R_32F, HIP_R_32F, HIP_R_32F, cfg.n_expert, cc, N,
                                          hip_->layers[cfg.n_dense_layers].router_weight, hip_->d_xn_batch,
                                          hip_->d_router_logits_batch, cfg.n_expert, hip_->stream, werr);
                }
                if (dspark_ && hip_->dspark.active) {
                    const auto& dc = dspark_->cfg;
                    const auto& ds = hip_->dspark;
                    const auto& dl0 = ds.layers[0];
                    const int B = dc.block_size;
                    const int taps_cols = static_cast<int>(dc.target_layer_ids.size()) * dc.n_embd;
                    if (dl0.attn_q.type == GGML_BF16) {
                        (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16BF, HIP_R_16BF, HIP_R_32F, dc.n_head * dc.head_dim, B, dc.n_embd,
                                              dl0.attn_q.ptr, hip_->d_x_f16, ds.d_q, dc.n_head * dc.head_dim, hip_->stream, werr);
                        (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16BF, HIP_R_16BF, HIP_R_32F, dc.n_head_kv * dc.head_dim, B, dc.n_embd,
                                              dl0.attn_k.ptr, hip_->d_x_f16, ds.d_k, dc.n_head_kv * dc.head_dim, hip_->stream, werr);
                        (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16BF, HIP_R_16BF, HIP_R_32F, dc.n_embd, B, dc.n_head * dc.head_dim,
                                              dl0.attn_output.ptr, hip_->d_x_f16, ds.d_proj, dc.n_embd, hip_->stream, werr);
                        (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16BF, HIP_R_16BF, HIP_R_32F, dc.n_ff, B, dc.n_embd,
                                              dl0.ffn_gate.ptr, hip_->d_x_f16, ds.d_g, dc.n_ff, hip_->stream, werr);
                        (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16BF, HIP_R_16BF, HIP_R_32F, dc.n_embd, B, dc.n_ff,
                                              dl0.ffn_down.ptr, hip_->d_x_f16, ds.d_proj, dc.n_embd, hip_->stream, werr);
                    }
                    if (ds.fc.type == GGML_BF16) {
                        for (int m = 2; m <= B + 1; ++m) {
                            (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16BF, HIP_R_16BF, HIP_R_32F, dc.n_embd, m, taps_cols,
                                                  ds.fc.ptr, hip_->d_x_f16, ds.d_h, dc.n_embd, hip_->stream, werr);
                            (void)hip_->lt.matmul(hip_->hipblas, HIP_R_16BF, HIP_R_16BF, HIP_R_32F, dc.n_head_kv * dc.head_dim, m, dc.n_embd,
                                                  dl0.attn_k.ptr, hip_->d_x_f16, ds.d_k, dc.n_head_kv * dc.head_dim, hip_->stream, werr);
                        }
                    }
                }
                (void)hipStreamSynchronize(hip_->stream);
            }
            return true;
        }
    }
#endif

    // CPU fallback
    cpu_kv_.init(cfg, opts.max_ctx);
    if (dspark_) {
        ModelConfig ds_kv_cfg = cfg;
        ds_kv_cfg.n_layers = dspark_->cfg.n_layers;
        ds_kv_cfg.n_head_kv = dspark_->cfg.n_head_kv;
        ds_kv_cfg.head_dim = dspark_->cfg.head_dim;
        dspark_cpu_kv_.init(ds_kv_cfg, opts.max_ctx);
    }
    for (const auto& ad : loras_) {
        for (const auto& p : ad.pairs()) {
            if (p.rank > 0) ++stats_.lora_tensors_bound;
        }
    }
    plan_ = strata::core::plan_minicpm5_runtime(
        0, stats_.ram_total_mib, footprint_mib,
        opts.vram_cap_mib, opts.vram_reserve_mib, opts.gpu_usage_limit);
    stats_.using_hip = false;
    stats_.device_name = "CPU";
    stats_.experts_on_gpu = 0;
    stats_.experts_on_cpu = stats_.experts_total;
    stats_.cpu_expert_offload = stats_.experts_total > 0;
    stats_.plan_note = "running on CPU reference path";
    return true;
}

void Mc5Runner::reset_kv() {
    cpu_last_taps_.clear();
#ifdef MC5_ENABLE_HIP
    if (hip_) {
        const size_t kv_bytes = static_cast<size_t>(hip_->kv_cap) * static_cast<size_t>(hip_->kv_dim) * sizeof(__half);
        for (int l = 0; l < model_->cfg.n_layers; ++l) {
            (void)hipMemset(hip_->k_cache[l], 0, kv_bytes);
            (void)hipMemset(hip_->v_cache[l], 0, kv_bytes);
        }
        if (hip_->dspark.active) {
            const size_t ds_kv_bytes = static_cast<size_t>(hip_->dspark.kv_cap) * static_cast<size_t>(hip_->dspark.kv_dim) * sizeof(__half);
            for (int l = 0; l < dspark_->cfg.n_layers; ++l) {
                (void)hipMemset(hip_->dspark.k_cache[l], 0, ds_kv_bytes);
                (void)hipMemset(hip_->dspark.v_cache[l], 0, ds_kv_bytes);
            }
            hip_->last_forward_ntok = 0;
        }
        return;
    }
#endif
    cpu_kv_.init(model_->cfg, opts_.max_ctx);
    if (dspark_) {
        ModelConfig ds_kv_cfg = model_->cfg;
        ds_kv_cfg.n_layers = dspark_->cfg.n_layers;
        ds_kv_cfg.n_head_kv = dspark_->cfg.n_head_kv;
        ds_kv_cfg.head_dim = dspark_->cfg.head_dim;
        dspark_cpu_kv_.init(ds_kv_cfg, opts_.max_ctx);
    }
}

bool Mc5Runner::forward_token(int32_t token_id, int pos, std::vector<float>& logits, std::string& err) {
    if (!model_) {
        err = "runner not initialized";
        return false;
    }
    if (pos < 0 || pos >= opts_.max_ctx) {
        err = "position exceeds max_ctx";
        return false;
    }

#ifdef MC5_ENABLE_HIP
    if (hip_) {
        bool kv_grew = false;
        if (!hip_->ensure_kv_cap(pos + 1, kv_grew, err)) return false;
        if (kv_grew) {
            stats_.vram_used_mib = (hip_->bytes_allocated + (1024 * 1024 - 1)) / (1024 * 1024);
        }
        const auto& cfg = model_->cfg;
        const int N = cfg.n_embd;
        const int H = cfg.n_head;
        const int HKV = cfg.n_head_kv;
        const int HD = cfg.head_dim;
        const int QDIM = H * HD;
        const int KVDIM = HKV * HD;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        hipStream_t s = hip_->stream;
        const bool has_loras = !loras_.empty();
        const int max_lr = hip_->max_lora_rank;

        auto& h_x = hip_->h_x;
        float* h_xn = hip_->h_xn_pinned;
        int32_t* h_top_ids = hip_->h_top_ids_pinned;
        float* h_top_w = hip_->h_top_w_pinned;
        float* h_cold_acc = hip_->h_cold_acc_pinned;

        const int32_t tid = std::clamp(token_id, 0, cfg.n_vocab - 1);
        dequant_row(
            model_->token_embd.data + static_cast<size_t>(tid) * row_bytes(model_->token_embd.type, N),
            model_->token_embd.type, N, h_x.data());
        HIP_CHECK(hipMemcpyAsync(hip_->d_x, h_x.data(), N * sizeof(float), hipMemcpyHostToDevice, s));

        const int blocks_n = (N + 255) / 256;
        const int rope_threads = std::max(64, std::min(256, HD));

        for (int l = 0; l < cfg.n_layers; ++l) {
            if (limiter_.enabled() && (l % 7 == 0)) {
                limiter_.begin_slice();
            }
            const auto& lw = model_->layers[l];
            auto& dl = hip_->layers[l];

            // 1. Pre-attention RMSNorm
            rms_norm_kernel<<<1, 256, 0, s>>>(hip_->d_x, dl.attn_norm, N, cfg.rms_eps, hip_->d_xn);

            // 2. Q, K, V, Gate projections (fused 1-launch or 2-launch path)
            if (dl.attn_q.type == dl.attn_gate.type && dl.attn_q.type == dl.attn_k.type && dl.attn_q.type == dl.attn_v.type) {
                const int g_qg = (QDIM + 3) / 4;
                const unsigned grid = static_cast<unsigned>(g_qg + 2 * KVDIM);
#define MC5_QKVG(QT) matvec_qkvg_homo_kernel<QT, 4><<<grid, 128, 0, s>>>( \
    dl.attn_q.ptr, dl.attn_k.ptr, dl.attn_v.ptr, dl.attn_gate.ptr, \
    QDIM, KVDIM, g_qg, N, hip_->d_xn, hip_->d_q, hip_->d_k_tmp, hip_->d_v_tmp, hip_->d_gate)
                MC5_SWITCH_QT(dl.attn_q.type, MC5_QKVG);
#undef MC5_QKVG
            } else if (dl.attn_q.type == dl.attn_gate.type && dl.attn_q.type == dl.attn_k.type) {
                const int g_qg = (QDIM + 3) / 4;
                const unsigned grid = static_cast<unsigned>(g_qg + KVDIM);
#define MC5_QGK(QT) matvec_qgk_homo_kernel<QT, 4><<<grid, 128, 0, s>>>( \
    dl.attn_q.ptr, dl.attn_k.ptr, dl.attn_gate.ptr, \
    QDIM, KVDIM, g_qg, N, hip_->d_xn, hip_->d_q, hip_->d_k_tmp, hip_->d_gate)
                MC5_SWITCH_QT(dl.attn_q.type, MC5_QGK);
#undef MC5_QGK
                launch_matvec(dl.attn_v.ptr, dl.attn_v.type, KVDIM, N, hip_->d_xn, hip_->d_v_tmp, s);
            } else {
                launch_matvec(dl.attn_q.ptr, dl.attn_q.type, QDIM, N, hip_->d_xn, hip_->d_q, s);
                launch_matvec(dl.attn_k.ptr, dl.attn_k.type, KVDIM, N, hip_->d_xn, hip_->d_k_tmp, s);
                launch_matvec(dl.attn_v.ptr, dl.attn_v.type, KVDIM, N, hip_->d_xn, hip_->d_v_tmp, s);
                launch_matvec(dl.attn_gate.ptr, dl.attn_gate.type, QDIM, N, hip_->d_xn, hip_->d_gate, s);
            }

            if (has_loras) {
                apply_lora_gpu(dl.lora_q, hip_->d_xn, hip_->d_q, 1, hip_->d_lora_h, max_lr, s);
                apply_lora_gpu(dl.lora_k, hip_->d_xn, hip_->d_k_tmp, 1, hip_->d_lora_h, max_lr, s);
                apply_lora_gpu(dl.lora_v, hip_->d_xn, hip_->d_v_tmp, 1, hip_->d_lora_h, max_lr, s);
                apply_lora_gpu(dl.lora_gate, hip_->d_xn, hip_->d_gate, 1, hip_->d_lora_h, max_lr, s);
            }

            // 3. Fused RoPE (Q + K) & FP16 KV cache store
            __half* d_kpos = hip_->k_cache[l] + static_cast<size_t>(pos) * KVDIM;
            __half* d_vpos = hip_->v_cache[l] + static_cast<size_t>(pos) * KVDIM;
            rope_qk_fp16_kv_kernel<<<H + HKV, rope_threads, 0, s>>>(
                hip_->d_q, hip_->d_k_tmp, hip_->d_v_tmp, d_kpos, d_vpos,
                hip_->d_rope_inv_freq, H, HKV, HD, cfg.n_rot, pos);

            // 4. Online-softmax GQA (Split-K FlashDecoding for long ctx) + attention gate
            launch_gqa_attn(
                hip_->d_q, hip_->k_cache[l], hip_->v_cache[l], hip_->d_gate,
                H, HKV, HD, 1, pos, pos + 1, true, attn_scale, hip_->d_attn_out,
                hip_->d_attn_split_ml, hip_->d_attn_split_o, hip_->attn_max_split, s);

            // 5. Attention output projection + fused residual add & pre-FFN RMSNorm
            launch_matvec(dl.attn_output.ptr, dl.attn_output.type, N, QDIM, hip_->d_attn_out, hip_->d_proj, s);
            if (has_loras) {
                apply_lora_gpu(dl.lora_output, hip_->d_attn_out, hip_->d_proj, 1, hip_->d_lora_h, max_lr, s);
            }
            residual_rmsnorm_kernel<<<1, 256, 0, s>>>(hip_->d_x, hip_->d_proj, dl.ffn_norm, N, cfg.rms_eps, hip_->d_xn);

            if (dl.is_dense) {
                const int FF = cfg.n_ff_dense;
                if (dl.ffn_gate.type == dl.ffn_up.type && dl.lora_ffn_gate.empty() && dl.lora_ffn_up.empty()) {
#define MC5_SWIGLU_D(QT) launch_matvec_swiglu_typed<QT>(dl.ffn_gate.ptr, dl.ffn_up.ptr, FF, N, hip_->d_xn, hip_->d_ffn_g, s)
                    MC5_SWITCH_QT(dl.ffn_gate.type, MC5_SWIGLU_D);
#undef MC5_SWIGLU_D
                } else {
                    launch_matvec(dl.ffn_gate.ptr, dl.ffn_gate.type, FF, N, hip_->d_xn, hip_->d_ffn_g, s);
                    launch_matvec(dl.ffn_up.ptr, dl.ffn_up.type, FF, N, hip_->d_xn, hip_->d_ffn_u, s);
                    if (has_loras) {
                        apply_lora_gpu(dl.lora_ffn_gate, hip_->d_xn, hip_->d_ffn_g, 1, hip_->d_lora_h, max_lr, s);
                        apply_lora_gpu(dl.lora_ffn_up, hip_->d_xn, hip_->d_ffn_u, 1, hip_->d_lora_h, max_lr, s);
                    }
                    swiglu_mul_kernel<<<(FF + 255) / 256, 256, 0, s>>>(hip_->d_ffn_g, hip_->d_ffn_u, FF);
                }
                launch_matvec(dl.ffn_down.ptr, dl.ffn_down.type, N, FF, hip_->d_ffn_g, hip_->d_ffn_tmp, s);
                if (has_loras) {
                    apply_lora_gpu(dl.lora_ffn_down, hip_->d_ffn_g, hip_->d_ffn_tmp, 1, hip_->d_lora_h, max_lr, s);
                }
                add_scaled_kernel<<<blocks_n, 256, 0, s>>>(hip_->d_x, hip_->d_ffn_tmp, 1.0f, N);
            } else {
                // 6. GPU-side router
                router_gemv_kernel<<<(cfg.n_expert + 3) / 4, 128, 0, s>>>(
                    dl.router_weight, hip_->d_xn, cfg.n_expert, N, hip_->d_router_logits);
                minicpm5_router_topk_kernel<<<1, 32, 0, s>>>(
                    hip_->d_router_logits, dl.router_bias, cfg.n_expert, cfg.top_k,
                    cfg.expert_weights_scale, cfg.expert_weights_norm,
                    hip_->d_top_ids, hip_->d_top_w);

                if (!dl.all_experts_on_gpu) {
                    HIP_CHECK(hipMemcpyAsync(h_xn, hip_->d_xn, N * sizeof(float), hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipMemcpyAsync(h_top_ids, hip_->d_top_ids, cfg.top_k * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipMemcpyAsync(h_top_w, hip_->d_top_w, cfg.top_k * sizeof(float), hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipEventRecord(hip_->ev_router_done, s));
                }

                // 7. Batched/fused GPU MoE experts
                const int FF = cfg.n_ff;
                const int FS = cfg.n_ff_shexp;
                if (lw.ffn_gate_exps.type == lw.ffn_up_exps.type) {
                    const dim3 grid_gu(static_cast<unsigned>((FF + 7) / 8), static_cast<unsigned>(cfg.top_k));
#define MC5_MOE_GU(QT) moe_gate_up_swiglu_homo_kernel<QT, 4, 2><<<grid_gu, 128, 0, s>>>( \
    dl.d_exp_gate_ptrs, dl.d_exp_up_ptrs, hip_->d_top_ids, FF, N, hip_->d_xn, hip_->d_moe_mid)
                    MC5_SWITCH_QT(lw.ffn_gate_exps.type, MC5_MOE_GU);
#undef MC5_MOE_GU
                } else {
                    const int tk = cfg.top_k;
                    HIP_CHECK(hipMemcpyAsync(h_top_ids, hip_->d_top_ids, tk * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    for (int r = 0; r < tk; ++r) {
                        const int e = h_top_ids[r];
                        if (!dl.exp_gate[e] || !dl.exp_up[e]) continue;
                        launch_matvec(dl.exp_gate[e], lw.ffn_gate_exps.type, FF, N, hip_->d_xn, hip_->d_moe_mid + static_cast<size_t>(r) * FF, s);
                        launch_matvec(dl.exp_up[e], lw.ffn_up_exps.type, FF, N, hip_->d_xn, hip_->d_ffn_u, s);
                        swiglu_mul_kernel<<<(FF + 255) / 256, 256, 0, s>>>(hip_->d_moe_mid + static_cast<size_t>(r) * FF, hip_->d_ffn_u, FF);
                    }
                }

                {
                    const dim3 grid_dn(static_cast<unsigned>((N + 7) / 8), static_cast<unsigned>(cfg.top_k));
#define MC5_MOE_DN(QT) moe_down_kernel<QT, 4, 2><<<grid_dn, 128, 0, s>>>( \
    dl.d_exp_down_ptrs, hip_->d_top_ids, N, FF, hip_->d_moe_mid, hip_->d_moe_parts)
                    MC5_SWITCH_QT(lw.ffn_down_exps.type, MC5_MOE_DN);
#undef MC5_MOE_DN
                }

                // 8. Ungated shared expert on GPU
                if (dl.ffn_gate_shexp.type == dl.ffn_up_shexp.type && dl.lora_shexp_gate.empty() && dl.lora_shexp_up.empty()) {
#define MC5_SWIGLU_S(QT) launch_matvec_swiglu_typed<QT>(dl.ffn_gate_shexp.ptr, dl.ffn_up_shexp.ptr, FS, N, hip_->d_xn, hip_->d_ffn_g, s)
                    MC5_SWITCH_QT(dl.ffn_gate_shexp.type, MC5_SWIGLU_S);
#undef MC5_SWIGLU_S
                } else {
                    launch_matvec(dl.ffn_gate_shexp.ptr, dl.ffn_gate_shexp.type, FS, N, hip_->d_xn, hip_->d_ffn_g, s);
                    launch_matvec(dl.ffn_up_shexp.ptr, dl.ffn_up_shexp.type, FS, N, hip_->d_xn, hip_->d_ffn_u, s);
                    if (has_loras) {
                        apply_lora_gpu(dl.lora_shexp_gate, hip_->d_xn, hip_->d_ffn_g, 1, hip_->d_lora_h, max_lr, s);
                        apply_lora_gpu(dl.lora_shexp_up, hip_->d_xn, hip_->d_ffn_u, 1, hip_->d_lora_h, max_lr, s);
                    }
                    swiglu_mul_kernel<<<(FS + 255) / 256, 256, 0, s>>>(hip_->d_ffn_g, hip_->d_ffn_u, FS);
                }
                launch_matvec(dl.ffn_down_shexp.ptr, dl.ffn_down_shexp.type, N, FS, hip_->d_ffn_g, hip_->d_ffn_tmp, s);
                if (has_loras) {
                    apply_lora_gpu(dl.lora_shexp_down, hip_->d_ffn_g, hip_->d_ffn_tmp, 1, hip_->d_lora_h, max_lr, s);
                }

                if (dl.all_experts_on_gpu) {
                    moe_combine_add_kernel<false><<<blocks_n, 256, 0, s>>>(
                        hip_->d_x, hip_->d_moe_parts, hip_->d_top_ids, hip_->d_top_w,
                        dl.d_exp_down_ptrs, hip_->d_ffn_tmp, nullptr, N, cfg.top_k);
                } else {
                    HIP_CHECK(hipEventSynchronize(hip_->ev_router_done));
                    int cold_slots[64];
                    int n_cold = 0;
                    for (int r = 0; r < cfg.top_k; ++r) {
                        if (dl.exp_gate[h_top_ids[r]] == nullptr) {
                            cold_slots[n_cold++] = r;
                        }
                    }

                    const float* d_cold_ptr = nullptr;
                    if (n_cold > 0) {
                        const int total_mid = n_cold * FF;
                        const int total_out = n_cold * N;
                        const uint8_t* g_base = lw.ffn_gate_exps.data;
                        const uint8_t* u_base = lw.ffn_up_exps.data;
                        const uint8_t* d_base = lw.ffn_down_exps.data;
                        const size_t g_eb = lw.ffn_gate_exps.expert_bytes;
                        const size_t u_eb = lw.ffn_up_exps.expert_bytes;
                        const size_t d_eb = lw.ffn_down_exps.expert_bytes;
                        const uint32_t g_t = lw.ffn_gate_exps.type;
                        const uint32_t u_t = lw.ffn_up_exps.type;
                        const uint32_t d_t = lw.ffn_down_exps.type;

                        hip_->pool->parallel_for([&](int tid_w, int nw) {
                            const int chunk = (total_mid + nw - 1) / nw;
                            const int lo = tid_w * chunk;
                            const int hi = std::min(total_mid, lo + chunk);
                            int cur = lo;
                            while (cur < hi) {
                                const int c = cur / FF;
                                const int r0 = cur - c * FF;
                                const int r1 = std::min(FF, r0 + (hi - cur));
                                const int slot = cold_slots[c];
                                const int e = h_top_ids[slot];
                                matvec_swiglu_range(
                                    g_base + static_cast<size_t>(e) * g_eb, g_t,
                                    u_base + static_cast<size_t>(e) * u_eb, u_t,
                                    r0, r1, N, h_xn, hip_->h_cold_mid[slot].data());
                                cur += (r1 - r0);
                            }
                        });

                        hip_->pool->parallel_for([&](int tid_w, int nw) {
                            const int chunk = (total_out + nw - 1) / nw;
                            const int lo = tid_w * chunk;
                            const int hi = std::min(total_out, lo + chunk);
                            int cur = lo;
                            while (cur < hi) {
                                const int c = cur / N;
                                const int r0 = cur - c * N;
                                const int r1 = std::min(N, r0 + (hi - cur));
                                const int slot = cold_slots[c];
                                const int e = h_top_ids[slot];
                                matvec_range(
                                    d_base + static_cast<size_t>(e) * d_eb, d_t,
                                    r0, r1, FF, hip_->h_cold_mid[slot].data(), hip_->h_cold_out[slot].data());
                                cur += (r1 - r0);
                            }
                        });

                        std::memset(h_cold_acc, 0, static_cast<size_t>(N) * sizeof(float));
                        for (int c = 0; c < n_cold; ++c) {
                            const int slot = cold_slots[c];
                            const float w = h_top_w[slot];
                            const float* src = hip_->h_cold_out[slot].data();
                            for (int i = 0; i < N; ++i) h_cold_acc[i] += w * src[i];
                        }
                        HIP_CHECK(hipMemcpyAsync(hip_->d_cold_tmp, h_cold_acc, N * sizeof(float), hipMemcpyHostToDevice, s));
                        d_cold_ptr = hip_->d_cold_tmp;
                    }

                    moe_combine_add_kernel<true><<<blocks_n, 256, 0, s>>>(
                        hip_->d_x, hip_->d_moe_parts, hip_->d_top_ids, hip_->d_top_w,
                        dl.d_exp_down_ptrs, hip_->d_ffn_tmp, d_cold_ptr, N, cfg.top_k);
                }
            }

            if (dl.tap_slot >= 0 && hip_->dspark.active) {
                HIP_CHECK(hipMemcpyAsync(
                    hip_->dspark.d_target_taps + static_cast<size_t>(dl.tap_slot) * N,
                    hip_->d_x, N * sizeof(float), hipMemcpyDeviceToDevice, s));
            }

            if (limiter_.enabled() && ((l % 7 == 6) || (l == cfg.n_layers - 1))) {
                HIP_CHECK(hipStreamSynchronize(s));
                (void)limiter_.end_slice();
            }
        }

        if (hip_->dspark.active) hip_->last_forward_ntok = 1;

        rms_norm_kernel<<<1, 256, 0, s>>>(hip_->d_x, hip_->output_norm, N, cfg.rms_eps, hip_->d_xn);
        launch_matvec(hip_->output_weight.ptr, hip_->output_weight.type, cfg.n_vocab, N, hip_->d_xn, hip_->d_logits, s);
        if (has_loras) {
            apply_lora_gpu(hip_->lora_output, hip_->d_xn, hip_->d_logits, 1, hip_->d_lora_h, max_lr, s);
        }
        logits.resize(cfg.n_vocab);
        HIP_CHECK(hipMemcpyAsync(hip_->h_logits_pinned, hip_->d_logits, cfg.n_vocab * sizeof(float), hipMemcpyDeviceToHost, s));
        HIP_CHECK(hipStreamSynchronize(s));
        std::memcpy(logits.data(), hip_->h_logits_pinned, cfg.n_vocab * sizeof(float));
        return true;
    }
#endif

    forward_token_cpu(
        *model_, token_id, pos, cpu_kv_, logits,
        loras_.empty() ? nullptr : &loras_,
        dspark_ ? &dspark_->cfg.target_layer_ids : nullptr,
        dspark_ ? &cpu_last_taps_ : nullptr);
    return true;
}

bool Mc5Runner::forward_batch(
    const int32_t* tokens, int n_tok, int start_pos,
    std::vector<float>& logits_out, bool return_all_logits, std::string& err) {
    return forward_batch_impl(tokens, n_tok, start_pos, &logits_out, nullptr, return_all_logits, err);
}

bool Mc5Runner::forward_batch_greedy_ids(
    const int32_t* tokens, int n_tok, int start_pos,
    std::vector<int32_t>& greedy_ids_out, std::string& err) {
    return forward_batch_impl(tokens, n_tok, start_pos, nullptr, &greedy_ids_out, true, err);
}

bool Mc5Runner::forward_batch_impl(
    const int32_t* tokens, int n_tok, int start_pos,
    std::vector<float>* logits_out, std::vector<int32_t>* greedy_ids_out,
    bool return_all_logits, std::string& err) {
    if (!model_) {
        err = "runner not initialized";
        return false;
    }
    if (n_tok <= 0) {
        if (logits_out) logits_out->clear();
        if (greedy_ids_out) greedy_ids_out->clear();
        return true;
    }
    if (start_pos < 0 || start_pos + n_tok > opts_.max_ctx) {
        err = "batch exceeds max_ctx";
        return false;
    }

#ifdef MC5_ENABLE_HIP
    if (hip_) {
        bool kv_grew = false;
        bool ds_grew = false;
        if (!hip_->ensure_kv_cap(start_pos + n_tok, kv_grew, err)) return false;
        if (hip_->dspark.active && !hip_->ensure_dspark_kv_cap(start_pos + n_tok, ds_grew, err)) return false;
        if (kv_grew || ds_grew) {
            stats_.vram_used_mib = (hip_->bytes_allocated + (1024 * 1024 - 1)) / (1024 * 1024);
        }
        if (n_tok == 1 && !greedy_ids_out) {
            if (!forward_token(tokens[0], start_pos, *logits_out, err)) return false;
            if (!return_all_logits && hip_->dspark.active) {
                return dspark_update_from_last_forward(1, start_pos, err);
            }
            return true;
        }

        const auto& cfg = model_->cfg;
        const int N = cfg.n_embd;
        const int H = cfg.n_head;
        const int HKV = cfg.n_head_kv;
        const int HD = cfg.head_dim;
        const int QDIM = H * HD;
        const int KVDIM = HKV * HD;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        hipStream_t s = hip_->stream;
        const bool has_loras = !loras_.empty();
        const int max_lr = hip_->max_lora_rank;
        const int n_taps = hip_->dspark.active ? static_cast<int>(dspark_->cfg.target_layer_ids.size()) : 0;

        if (greedy_ids_out) {
            greedy_ids_out->resize(static_cast<size_t>(n_tok));
        } else if (return_all_logits) {
            logits_out->resize(static_cast<size_t>(n_tok) * cfg.n_vocab);
        } else {
            logits_out->resize(cfg.n_vocab);
        }

        auto run_dspark_kv_chunk = [&](int c_len, int c_start_pos) -> bool {
            if (!hip_->dspark.active) return true;
            auto& ds = hip_->dspark;
            const auto& dc = dspark_->cfg;
            const int ds_N = dc.n_embd;
            const int ds_HKV = dc.n_head_kv;
            const int ds_HD = dc.head_dim;
            const int ds_KVDIM = ds_HKV * ds_HD;
            const int taps_cols = static_cast<int>(dc.target_layer_ids.size()) * ds_N;
            if (c_len <= 8) {
                launch_matvec_m(ds.fc.ptr, ds.fc.type, ds_N, taps_cols, ds.d_target_taps, c_len, ds.d_h,
                                &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
            } else {
                hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(c_len) * taps_cols + 1023) / 1024), 256, 0, s>>>(
                    ds.d_target_taps, hip_->d_x_f16, static_cast<size_t>(c_len) * taps_cols);
                if (!gemm_quant_batch(hip_->lt, hip_->hipblas, ds.fc.ptr, ds.fc.type, ds_N, taps_cols,
                                      hip_->d_x_f16, c_len, ds.d_h, ds_N,
                                      hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
            }
            hip_k::rms_norm_batch_kernel<<<static_cast<unsigned>(c_len), 256, 0, s>>>(
                ds.d_h, ds.enc_norm, ds_N, dc.rms_eps, ds.d_xn);
            if (c_len > 8) {
                hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(c_len) * ds_N + 1023) / 1024), 256, 0, s>>>(
                    ds.d_xn, hip_->d_x_f16, static_cast<size_t>(c_len) * ds_N);
            }
            for (int dl_idx = 0; dl_idx < dc.n_layers; ++dl_idx) {
                const auto& dl = ds.layers[dl_idx];
                if (c_len <= 8) {
                    launch_matvec_m(dl.attn_k.ptr, dl.attn_k.type, ds_KVDIM, ds_N, ds.d_xn, c_len, ds.d_k,
                                    &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                    launch_matvec_m(dl.attn_v.ptr, dl.attn_v.type, ds_KVDIM, ds_N, ds.d_xn, c_len, ds.d_v,
                                    &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                } else {
                    if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.attn_k.ptr, dl.attn_k.type, ds_KVDIM, ds_N,
                                          hip_->d_x_f16, c_len, ds.d_k, ds_KVDIM,
                                          hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                    if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.attn_v.ptr, dl.attn_v.type, ds_KVDIM, ds_N,
                                          hip_->d_x_f16, c_len, ds.d_v, ds_KVDIM,
                                          hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                }
                hip_k::head_rms_norm_batch_kernel<<<dim3(static_cast<unsigned>(ds_HKV), static_cast<unsigned>(c_len)), 128, 0, s>>>(
                    ds.d_k, dl.attn_k_norm, ds_HKV, ds_HD, dc.rms_eps);
                hip_k::rope_qk_fp16_kv_batch_kernel<<<dim3(static_cast<unsigned>(ds_HKV), static_cast<unsigned>(c_len)), 128, 0, s>>>(
                    nullptr, ds.d_k, ds.d_v, ds.k_cache[dl_idx], ds.v_cache[dl_idx],
                    ds.d_rope_inv_freq, 0, ds_HKV, ds_HD, dc.n_rot, c_start_pos);
            }
            return true;
        };

        for (int offset = 0; offset < n_tok; offset += hip_->chunk_cap) {
            const int c_len = std::min(hip_->chunk_cap, n_tok - offset);
            const int c_pos = start_pos + offset;
            const bool is_verify = (c_len <= 8);

            // 1. Dequantize token embeddings on host & upload [c_len, N]
            const size_t emb_rb = row_bytes(model_->token_embd.type, N);
            for (int t = 0; t < c_len; ++t) {
                const int32_t tid = std::clamp(tokens[offset + t], 0, cfg.n_vocab - 1);
                dequant_row(model_->token_embd.data + static_cast<size_t>(tid) * emb_rb,
                            model_->token_embd.type, N, hip_->h_x_batch.data() + static_cast<size_t>(t) * N);
            }
            HIP_CHECK(hipMemcpyAsync(hip_->d_x_batch, hip_->h_x_batch.data(),
                                     static_cast<size_t>(c_len) * N * sizeof(float), hipMemcpyHostToDevice, s));

            const int blocks_n = (N + 255) / 256;
            const int rope_threads = std::max(64, std::min(128, HD));

            for (int l = 0; l < cfg.n_layers; ++l) {
                if (limiter_.enabled() && (l % 7 == 0)) {
                    limiter_.begin_slice();
                }
                const auto& lw = model_->layers[l];
                auto& dl = hip_->layers[l];

                // Pre-attention RMSNorm
                hip_k::rms_norm_batch_kernel<<<static_cast<unsigned>(c_len), 256, 0, s>>>(
                    hip_->d_x_batch, dl.attn_norm, N, cfg.rms_eps, hip_->d_xn_batch);

                // Q, K, V, Gate projections
                if (is_verify) {
                    if (dl.attn_q.type == dl.attn_k.type && dl.attn_q.type == dl.attn_v.type && dl.attn_q.type == dl.attn_gate.type &&
                        dl.attn_q.type != GGML_BF16 && dl.attn_q.type != GGML_F16) {
                        launch_matvec_qkvg_m(
                            dl.attn_q.ptr, dl.attn_k.ptr, dl.attn_v.ptr, dl.attn_gate.ptr,
                            dl.attn_q.type, QDIM, KVDIM, N, hip_->d_xn_batch, c_len,
                            hip_->d_q_batch, hip_->d_k_batch, hip_->d_v_batch, hip_->d_gate_batch, s);
                    } else {
                        launch_matvec_m(dl.attn_q.ptr, dl.attn_q.type, QDIM, N, hip_->d_xn_batch, c_len, hip_->d_q_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                        launch_matvec_m(dl.attn_k.ptr, dl.attn_k.type, KVDIM, N, hip_->d_xn_batch, c_len, hip_->d_k_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                        launch_matvec_m(dl.attn_v.ptr, dl.attn_v.type, KVDIM, N, hip_->d_xn_batch, c_len, hip_->d_v_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                        launch_matvec_m(dl.attn_gate.ptr, dl.attn_gate.type, QDIM, N, hip_->d_xn_batch, c_len, hip_->d_gate_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                    }
                } else {
                    hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(c_len) * N + 1023) / 1024), 256, 0, s>>>(
                        hip_->d_xn_batch, hip_->d_x_f16, static_cast<size_t>(c_len) * N);
                    if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.attn_q.ptr, dl.attn_q.type, QDIM, N,
                                          hip_->d_x_f16, c_len, hip_->d_q_batch, QDIM,
                                          hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                    if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.attn_k.ptr, dl.attn_k.type, KVDIM, N,
                                          hip_->d_x_f16, c_len, hip_->d_k_batch, KVDIM,
                                          hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                    if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.attn_v.ptr, dl.attn_v.type, KVDIM, N,
                                          hip_->d_x_f16, c_len, hip_->d_v_batch, KVDIM,
                                          hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                    if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.attn_gate.ptr, dl.attn_gate.type, QDIM, N,
                                          hip_->d_x_f16, c_len, hip_->d_gate_batch, QDIM,
                                          hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                }

                if (has_loras) {
                    apply_lora_gpu(dl.lora_q, hip_->d_xn_batch, hip_->d_q_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                    apply_lora_gpu(dl.lora_k, hip_->d_xn_batch, hip_->d_k_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                    apply_lora_gpu(dl.lora_v, hip_->d_xn_batch, hip_->d_v_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                    apply_lora_gpu(dl.lora_gate, hip_->d_xn_batch, hip_->d_gate_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                }

                // RoPE + FP16 KV write
                hip_k::rope_qk_fp16_kv_batch_kernel<<<dim3(static_cast<unsigned>(H + HKV), static_cast<unsigned>(c_len)), rope_threads, 0, s>>>(
                    hip_->d_q_batch, hip_->d_k_batch, hip_->d_v_batch,
                    hip_->k_cache[l], hip_->v_cache[l],
                    hip_->d_rope_inv_freq, H, HKV, HD, cfg.n_rot, c_pos);

                // Causal GQA + attention gate
                if (is_verify || HD > 128 || (HD & 15) != 0) {
                    launch_gqa_attn(
                        hip_->d_q_batch, hip_->k_cache[l], hip_->v_cache[l], hip_->d_gate_batch,
                        H, HKV, HD, c_len, c_pos, c_pos + c_len, true, attn_scale, hip_->d_attn_out_batch,
                        hip_->d_attn_split_ml, hip_->d_attn_split_o, hip_->attn_max_split, s);
                } else if (HD == 128 && hip_->has_wmma) {
                    hip_k::gqa_gated_flash_prefill_wmma128_kernel<<<dim3(static_cast<unsigned>(H), static_cast<unsigned>((c_len + 63) / 64)), 128, 0, s>>>(
                        hip_->d_q_batch, hip_->k_cache[l], hip_->v_cache[l], hip_->d_gate_batch,
                        H, HKV, c_len, c_pos, attn_scale, hip_->d_attn_out_batch);
                } else {
                    hip_k::gqa_gated_flash_prefill_kernel<<<dim3(static_cast<unsigned>(H), static_cast<unsigned>((c_len + 15) / 16)), 128, 0, s>>>(
                        hip_->d_q_batch, hip_->k_cache[l], hip_->v_cache[l], hip_->d_gate_batch,
                        H, HKV, HD, c_len, c_pos, attn_scale, hip_->d_attn_out_batch);
                }

                // Output projection + fused residual add & pre-FFN RMSNorm
                if (is_verify) {
                    launch_matvec_m(dl.attn_output.ptr, dl.attn_output.type, N, QDIM, hip_->d_attn_out_batch, c_len, hip_->d_proj_batch,
                                    &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                } else {
                    hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(c_len) * QDIM + 1023) / 1024), 256, 0, s>>>(
                        hip_->d_attn_out_batch, hip_->d_attn_out_f16, static_cast<size_t>(c_len) * QDIM);
                    if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.attn_output.ptr, dl.attn_output.type, N, QDIM,
                                          hip_->d_attn_out_f16, c_len, hip_->d_proj_batch, N,
                                          hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                }
                if (has_loras) {
                    apply_lora_gpu(dl.lora_output, hip_->d_attn_out_batch, hip_->d_proj_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                }
                hip_k::residual_rmsnorm_batch_kernel<<<static_cast<unsigned>(c_len), 256, 0, s>>>(
                    hip_->d_x_batch, hip_->d_proj_batch, dl.ffn_norm, N, cfg.rms_eps, hip_->d_xn_batch);

                if (dl.is_dense) {
                    const int FF = cfg.n_ff_dense;
                    const bool fused_dense = is_verify && dl.ffn_gate.type == dl.ffn_up.type &&
                                             dl.ffn_gate.type != GGML_BF16 && dl.ffn_gate.type != GGML_F16 &&
                                             dl.lora_ffn_gate.empty() && dl.lora_ffn_up.empty();
                    if (fused_dense) {
                        launch_matvec_swiglu_m(dl.ffn_gate.ptr, dl.ffn_up.ptr, dl.ffn_gate.type, FF, N,
                                               hip_->d_xn_batch, c_len, hip_->d_ffn_g_batch, s);
                    } else if (is_verify) {
                        launch_matvec_m(dl.ffn_gate.ptr, dl.ffn_gate.type, FF, N, hip_->d_xn_batch, c_len, hip_->d_ffn_g_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                        launch_matvec_m(dl.ffn_up.ptr, dl.ffn_up.type, FF, N, hip_->d_xn_batch, c_len, hip_->d_ffn_u_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                    } else {
                        hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(c_len) * N + 1023) / 1024), 256, 0, s>>>(
                            hip_->d_xn_batch, hip_->d_x_f16, static_cast<size_t>(c_len) * N);
                        if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.ffn_gate.ptr, dl.ffn_gate.type, FF, N,
                                              hip_->d_x_f16, c_len, hip_->d_ffn_g_batch, FF,
                                              hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                        if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.ffn_up.ptr, dl.ffn_up.type, FF, N,
                                              hip_->d_x_f16, c_len, hip_->d_ffn_u_batch, FF,
                                              hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                    }
                    const int tot_ff = c_len * FF;
                    if (!fused_dense) {
                        if (has_loras) {
                            apply_lora_gpu(dl.lora_ffn_gate, hip_->d_xn_batch, hip_->d_ffn_g_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                            apply_lora_gpu(dl.lora_ffn_up, hip_->d_xn_batch, hip_->d_ffn_u_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                        }
                        swiglu_mul_kernel<<<(tot_ff + 255) / 256, 256, 0, s>>>(hip_->d_ffn_g_batch, hip_->d_ffn_u_batch, tot_ff);
                    }
                    if (is_verify) {
                        launch_matvec_m(dl.ffn_down.ptr, dl.ffn_down.type, N, FF, hip_->d_ffn_g_batch, c_len, hip_->d_ffn_tmp_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                    } else {
                        hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(tot_ff) + 1023) / 1024), 256, 0, s>>>(
                            hip_->d_ffn_g_batch, hip_->d_ffn_g_f16, static_cast<size_t>(tot_ff));
                        if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.ffn_down.ptr, dl.ffn_down.type, N, FF,
                                              hip_->d_ffn_g_f16, c_len, hip_->d_ffn_tmp_batch, N,
                                              hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                    }
                    if (has_loras) {
                        apply_lora_gpu(dl.lora_ffn_down, hip_->d_ffn_g_batch, hip_->d_ffn_tmp_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                    }
                    hip_k::add_vecs_kernel<<<(c_len * N + 255) / 256, 256, 0, s>>>(hip_->d_x_batch, hip_->d_ffn_tmp_batch, c_len * N);
                } else {
                    // Batched GPU router
                    if (is_verify) {
                        launch_matvec_m(reinterpret_cast<const uint8_t*>(dl.router_weight), GGML_F32,
                                        cfg.n_expert, N, hip_->d_xn_batch, c_len, hip_->d_router_logits_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                    } else {
                        if (!hip_->lt.matmul(hip_->hipblas, HIP_R_32F, HIP_R_32F, HIP_R_32F,
                                             cfg.n_expert, c_len, N,
                                             dl.router_weight, hip_->d_xn_batch, hip_->d_router_logits_batch,
                                             cfg.n_expert, s, err)) return false;
                    }
                    hip_k::minicpm5_router_topk_batch_kernel<<<static_cast<unsigned>(c_len), 32, 0, s>>>(
                        hip_->d_router_logits_batch, dl.router_bias, cfg.n_expert, cfg.top_k,
                        cfg.expert_weights_scale, cfg.expert_weights_norm,
                        hip_->d_top_ids_batch, hip_->d_top_w_batch);

                    if (!dl.all_experts_on_gpu) {
                        HIP_CHECK(hipMemcpyAsync(hip_->h_xn_batch_pinned, hip_->d_xn_batch,
                                                 static_cast<size_t>(c_len) * N * sizeof(float), hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipMemcpyAsync(hip_->h_top_ids_batch_pinned, hip_->d_top_ids_batch,
                                                 static_cast<size_t>(c_len) * cfg.top_k * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipMemcpyAsync(hip_->h_top_w_batch_pinned, hip_->d_top_w_batch,
                                                 static_cast<size_t>(c_len) * cfg.top_k * sizeof(float), hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipEventRecord(hip_->ev_router_done, s));
                    }

                    const int FF = cfg.n_ff;
                    const int FS = cfg.n_ff_shexp;

                    if (is_verify) {
                        // Fast M=2..8 grouped multi-row MoE verify path (weights loaded ONCE per unique expert!)
                        hip_k::moe_group_m8_kernel<<<1, 256, 0, s>>>(
                            hip_->d_top_ids_batch, dl.d_exp_gate_ptrs, c_len, cfg.top_k, cfg.n_expert,
                            hip_->d_m8_uniq_exp, hip_->d_m8_uniq_cnt, hip_->d_m8_uniq_toks, hip_->d_m8_uniq_slots, hip_->d_m8_n_uniq);
                        const unsigned max_uniq = static_cast<unsigned>(c_len * cfg.top_k);
                        if (lw.ffn_gate_exps.type == lw.ffn_up_exps.type) {
                            const dim3 grid_gu(static_cast<unsigned>((FF + 3) / 4), max_uniq);
#define MC5_M8_GU(QT) hip_k::moe_gate_up_swiglu_m8_kernel<QT, 4><<<grid_gu, 128, 0, s>>>( \
    dl.d_exp_gate_ptrs, dl.d_exp_up_ptrs, hip_->d_m8_uniq_exp, hip_->d_m8_uniq_cnt, \
    hip_->d_m8_uniq_toks, hip_->d_m8_uniq_slots, hip_->d_m8_n_uniq, FF, N, hip_->d_xn_batch, hip_->d_moe_mid_batch)
                            MC5_SWITCH_QT(lw.ffn_gate_exps.type, MC5_M8_GU);
#undef MC5_M8_GU
                        } else {
                            // Rare mixed gate/up fallback
                            const int tot_slots = c_len * cfg.top_k;
                            HIP_CHECK(hipMemcpyAsync(hip_->h_top_ids_batch_pinned, hip_->d_top_ids_batch,
                                                     static_cast<size_t>(tot_slots) * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                            HIP_CHECK(hipStreamSynchronize(s));
                            for (int slot = 0; slot < tot_slots; ++slot) {
                                const int e = hip_->h_top_ids_batch_pinned[slot];
                                if (!dl.exp_gate[e] || !dl.exp_up[e]) continue;
                                const int tok = slot / cfg.top_k;
                                launch_matvec(dl.exp_gate[e], lw.ffn_gate_exps.type, FF, N,
                                              hip_->d_xn_batch + static_cast<size_t>(tok) * N,
                                              hip_->d_moe_mid_batch + static_cast<size_t>(slot) * FF, s);
                                launch_matvec(dl.exp_up[e], lw.ffn_up_exps.type, FF, N,
                                              hip_->d_xn_batch + static_cast<size_t>(tok) * N, hip_->d_ffn_u, s);
                                swiglu_mul_kernel<<<(FF + 255) / 256, 256, 0, s>>>(
                                    hip_->d_moe_mid_batch + static_cast<size_t>(slot) * FF, hip_->d_ffn_u, FF);
                            }
                        }
                        {
                            const dim3 grid_dn(static_cast<unsigned>((N + 3) / 4), max_uniq);
#define MC5_M8_DN(QT) hip_k::moe_down_m8_kernel<QT, 4><<<grid_dn, 128, 0, s>>>( \
    dl.d_exp_down_ptrs, hip_->d_m8_uniq_exp, hip_->d_m8_uniq_cnt, hip_->d_m8_uniq_slots, \
    hip_->d_m8_n_uniq, N, FF, hip_->d_moe_mid_batch, hip_->d_moe_parts_batch)
                            MC5_SWITCH_QT(lw.ffn_down_exps.type, MC5_M8_DN);
#undef MC5_M8_DN
                        }
                    } else {
                        // Batched Prefill Grouped WMMA MoE (c_len > 8)
                        const int P = c_len * cfg.top_k;
                        hip_k::moe_group_prefill_kernel<<<1, 256, 0, s>>>(
                            hip_->d_top_ids_batch, dl.d_exp_gate_ptrs, c_len, cfg.top_k, cfg.n_expert,
                            hip_->d_exp_count, hip_->d_exp_offset, hip_->d_sorted_tok, hip_->d_sorted_slot,
                            hip_->d_work_tiles, hip_->d_n_work_tiles);
                        hip_k::gather_f32_to_f16_rows_kernel<<<static_cast<unsigned>(P), 256, 0, s>>>(
                            hip_->d_xn_batch, hip_->d_sorted_tok, P, N, hip_->d_moe_x_f16);
                        const int max_wt = std::min(hip_->max_work_tiles, (P / 32) + std::min(cfg.n_expert, P) + 1);
                        if (lw.ffn_gate_exps.type == lw.ffn_up_exps.type) {
                            const dim3 grid_gu(static_cast<unsigned>(max_wt), static_cast<unsigned>((FF + 63) / 64));
#define MC5_PF_GU(QT) hip_k::moe_grouped_gate_up_swiglu_wmma_kernel<QT><<<grid_gu, 256, 0, s>>>( \
    dl.d_exp_gate_ptrs, dl.d_exp_up_ptrs, hip_->d_exp_count, hip_->d_exp_offset, \
    hip_->d_work_tiles, hip_->d_n_work_tiles, hip_->d_moe_x_f16, FF, N, hip_->d_moe_mid_f16_batch)
                            MC5_SWITCH_QT(lw.ffn_gate_exps.type, MC5_PF_GU);
#undef MC5_PF_GU
                        } else {
                            // Rare mixed gate/up fallback
                            HIP_CHECK(hipMemcpyAsync(hip_->h_top_ids_batch_pinned, hip_->d_top_ids_batch,
                                                     static_cast<size_t>(P) * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                            HIP_CHECK(hipStreamSynchronize(s));
                            std::vector<int32_t> h_off(cfg.n_expert + 1), h_cnt(cfg.n_expert), h_tok(P);
                            HIP_CHECK(hipMemcpy(h_off.data(), hip_->d_exp_offset, (cfg.n_expert + 1) * sizeof(int32_t), hipMemcpyDeviceToHost));
                            HIP_CHECK(hipMemcpy(h_cnt.data(), hip_->d_exp_count, cfg.n_expert * sizeof(int32_t), hipMemcpyDeviceToHost));
                            HIP_CHECK(hipMemcpy(h_tok.data(), hip_->d_sorted_tok, P * sizeof(int32_t), hipMemcpyDeviceToHost));
                            for (int e = 0; e < cfg.n_expert; ++e) {
                                if (h_cnt[e] == 0 || !dl.exp_gate[e] || !dl.exp_up[e]) continue;
                                const __half* xe = hip_->d_moe_x_f16 + static_cast<size_t>(h_off[e]) * N;
                                if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.exp_gate[e], lw.ffn_gate_exps.type, FF, N,
                                                      xe, h_cnt[e], hip_->d_ffn_g_batch, FF,
                                                      hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                                if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.exp_up[e], lw.ffn_up_exps.type, FF, N,
                                                      xe, h_cnt[e], hip_->d_ffn_u_batch, FF,
                                                      hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                                swiglu_mul_kernel<<<(h_cnt[e] * FF + 255) / 256, 256, 0, s>>>(
                                    hip_->d_ffn_g_batch, hip_->d_ffn_u_batch, h_cnt[e] * FF);
                                hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(h_cnt[e]) * FF + 1023) / 1024), 256, 0, s>>>(
                                    hip_->d_ffn_g_batch, hip_->d_moe_mid_f16_batch + static_cast<size_t>(h_off[e]) * FF,
                                    static_cast<size_t>(h_cnt[e]) * FF);
                            }
                        }
                        {
                            const dim3 grid_dn(static_cast<unsigned>(max_wt), static_cast<unsigned>((N + 63) / 64));
#define MC5_PF_DN(QT) hip_k::moe_grouped_down_wmma_kernel<QT><<<grid_dn, 256, 0, s>>>( \
    dl.d_exp_down_ptrs, hip_->d_exp_count, hip_->d_exp_offset, \
    hip_->d_work_tiles, hip_->d_n_work_tiles, hip_->d_sorted_slot, hip_->d_moe_mid_f16_batch, N, FF, hip_->d_moe_parts_batch)
                            MC5_SWITCH_QT(lw.ffn_down_exps.type, MC5_PF_DN);
#undef MC5_PF_DN
                        }
                    }

                    // Shared expert (batched)
                    const bool fused_sh = is_verify && dl.ffn_gate_shexp.type == dl.ffn_up_shexp.type &&
                                          dl.ffn_gate_shexp.type != GGML_BF16 && dl.ffn_gate_shexp.type != GGML_F16 &&
                                          dl.lora_shexp_gate.empty() && dl.lora_shexp_up.empty();
                    if (fused_sh) {
                        launch_matvec_swiglu_m(dl.ffn_gate_shexp.ptr, dl.ffn_up_shexp.ptr, dl.ffn_gate_shexp.type, FS, N,
                                               hip_->d_xn_batch, c_len, hip_->d_ffn_g_batch, s);
                    } else if (is_verify) {
                        launch_matvec_m(dl.ffn_gate_shexp.ptr, dl.ffn_gate_shexp.type, FS, N, hip_->d_xn_batch, c_len, hip_->d_ffn_g_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                        launch_matvec_m(dl.ffn_up_shexp.ptr, dl.ffn_up_shexp.type, FS, N, hip_->d_xn_batch, c_len, hip_->d_ffn_u_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                    } else {
                        hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(c_len) * N + 1023) / 1024), 256, 0, s>>>(
                            hip_->d_xn_batch, hip_->d_x_f16, static_cast<size_t>(c_len) * N);
                        if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.ffn_gate_shexp.ptr, dl.ffn_gate_shexp.type, FS, N,
                                              hip_->d_x_f16, c_len, hip_->d_ffn_g_batch, FS,
                                              hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                        if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.ffn_up_shexp.ptr, dl.ffn_up_shexp.type, FS, N,
                                              hip_->d_x_f16, c_len, hip_->d_ffn_u_batch, FS,
                                              hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                    }
                    const int tot_fs = c_len * FS;
                    if (!fused_sh) {
                        if (has_loras) {
                            apply_lora_gpu(dl.lora_shexp_gate, hip_->d_xn_batch, hip_->d_ffn_g_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                            apply_lora_gpu(dl.lora_shexp_up, hip_->d_xn_batch, hip_->d_ffn_u_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                        }
                        swiglu_mul_kernel<<<(tot_fs + 255) / 256, 256, 0, s>>>(hip_->d_ffn_g_batch, hip_->d_ffn_u_batch, tot_fs);
                    }
                    if (is_verify) {
                        launch_matvec_m(dl.ffn_down_shexp.ptr, dl.ffn_down_shexp.type, N, FS, hip_->d_ffn_g_batch, c_len, hip_->d_ffn_tmp_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                    } else {
                        hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(tot_fs) + 1023) / 1024), 256, 0, s>>>(
                            hip_->d_ffn_g_batch, hip_->d_ffn_g_f16, static_cast<size_t>(tot_fs));
                        if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.ffn_down_shexp.ptr, dl.ffn_down_shexp.type, N, FS,
                                              hip_->d_ffn_g_f16, c_len, hip_->d_ffn_tmp_batch, N,
                                              hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                    }
                    if (has_loras) {
                        apply_lora_gpu(dl.lora_shexp_down, hip_->d_ffn_g_batch, hip_->d_ffn_tmp_batch, c_len, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                    }

                    const int blocks_comb = ((N & 3) == 0) ? (((N >> 2) + 255) / 256) : blocks_n;
                    if (dl.all_experts_on_gpu) {
                        hip_k::moe_combine_add_batch_kernel<false><<<dim3(static_cast<unsigned>(blocks_comb), static_cast<unsigned>(c_len)), 256, 0, s>>>(
                            hip_->d_x_batch, hip_->d_moe_parts_batch, hip_->d_top_ids_batch, hip_->d_top_w_batch,
                            dl.d_exp_down_ptrs, hip_->d_ffn_tmp_batch, nullptr, c_len, N, cfg.top_k);
                    } else {
                        HIP_CHECK(hipEventSynchronize(hip_->ev_router_done));
                        struct ColdTask { int tok; int slot; int exp; float w; };
                        std::vector<ColdTask> cold_tasks;
                        cold_tasks.reserve(static_cast<size_t>(c_len) * cfg.top_k);
                        for (int t = 0; t < c_len; ++t) {
                            for (int r = 0; r < cfg.top_k; ++r) {
                                const int slot = t * cfg.top_k + r;
                                const int e = hip_->h_top_ids_batch_pinned[slot];
                                if (dl.exp_gate[e] == nullptr) {
                                    cold_tasks.push_back({t, slot, e, hip_->h_top_w_batch_pinned[slot]});
                                }
                            }
                        }

                        const float* d_cold_ptr = nullptr;
                        if (!cold_tasks.empty()) {
                            const int n_cold = static_cast<int>(cold_tasks.size());
                            std::vector<std::vector<float>> cold_mid(n_cold, std::vector<float>(FF, 0.0f));
                            std::vector<std::vector<float>> cold_out(n_cold, std::vector<float>(N, 0.0f));
                            const uint8_t* g_base = lw.ffn_gate_exps.data;
                            const uint8_t* u_base = lw.ffn_up_exps.data;
                            const uint8_t* d_base = lw.ffn_down_exps.data;
                            const size_t g_eb = lw.ffn_gate_exps.expert_bytes;
                            const size_t u_eb = lw.ffn_up_exps.expert_bytes;
                            const size_t d_eb = lw.ffn_down_exps.expert_bytes;
                            const uint32_t g_t = lw.ffn_gate_exps.type;
                            const uint32_t u_t = lw.ffn_up_exps.type;
                            const uint32_t d_t = lw.ffn_down_exps.type;

                            hip_->pool->parallel_for([&](int tid_w, int nw) {
                                const int chunk = (n_cold + nw - 1) / nw;
                                const int lo = tid_w * chunk;
                                const int hi = std::min(n_cold, lo + chunk);
                                for (int idx = lo; idx < hi; ++idx) {
                                    const auto& ct = cold_tasks[idx];
                                    const float* x_row = hip_->h_xn_batch_pinned + static_cast<size_t>(ct.tok) * N;
                                    matvec_swiglu_range(
                                        g_base + static_cast<size_t>(ct.exp) * g_eb, g_t,
                                        u_base + static_cast<size_t>(ct.exp) * u_eb, u_t,
                                        0, FF, N, x_row, cold_mid[idx].data());
                                    matvec_range(
                                        d_base + static_cast<size_t>(ct.exp) * d_eb, d_t,
                                        0, N, FF, cold_mid[idx].data(), cold_out[idx].data());
                                }
                            });

                            std::memset(hip_->h_cold_acc_batch_pinned, 0, static_cast<size_t>(c_len) * N * sizeof(float));
                            for (int idx = 0; idx < n_cold; ++idx) {
                                const auto& ct = cold_tasks[idx];
                                float* dst = hip_->h_cold_acc_batch_pinned + static_cast<size_t>(ct.tok) * N;
                                const float* src = cold_out[idx].data();
                                const float w = ct.w;
                                for (int i = 0; i < N; ++i) dst[i] += w * src[i];
                            }
                            HIP_CHECK(hipMemcpyAsync(hip_->d_cold_tmp_batch, hip_->h_cold_acc_batch_pinned,
                                                     static_cast<size_t>(c_len) * N * sizeof(float), hipMemcpyHostToDevice, s));
                            d_cold_ptr = hip_->d_cold_tmp_batch;
                        }

                        hip_k::moe_combine_add_batch_kernel<true><<<dim3(static_cast<unsigned>(blocks_comb), static_cast<unsigned>(c_len)), 256, 0, s>>>(
                            hip_->d_x_batch, hip_->d_moe_parts_batch, hip_->d_top_ids_batch, hip_->d_top_w_batch,
                            dl.d_exp_down_ptrs, hip_->d_ffn_tmp_batch, d_cold_ptr, c_len, N, cfg.top_k);
                    }
                }

                if (dl.tap_slot >= 0 && hip_->dspark.active) {
                    hip_k::copy_tap_batch_kernel<<<static_cast<unsigned>(c_len), 256, 0, s>>>(
                        hip_->d_x_batch, hip_->dspark.d_target_taps, c_len, N, n_taps, dl.tap_slot);
                }

                if (limiter_.enabled() && ((l % 7 == 6) || (l == cfg.n_layers - 1))) {
                    HIP_CHECK(hipStreamSynchronize(s));
                    (void)limiter_.end_slice();
                }
            }

            if (hip_->dspark.active && !return_all_logits) {
                if (!run_dspark_kv_chunk(c_len, c_pos)) return false;
            }

            // Final norm & LM head
            if (return_all_logits) {
                hip_k::rms_norm_batch_kernel<<<static_cast<unsigned>(c_len), 256, 0, s>>>(
                    hip_->d_x_batch, hip_->output_norm, N, cfg.rms_eps, hip_->d_xn_batch);
                for (int t0 = 0; t0 < c_len; t0 += 8) {
                    const int sub_m = std::min(8, c_len - t0);
                    const float* x_sub = hip_->d_xn_batch + static_cast<size_t>(t0) * N;
                    if (sub_m <= 8 && is_verify) {
                        launch_matvec_m(hip_->output_weight.ptr, hip_->output_weight.type,
                                        cfg.n_vocab, N, x_sub, sub_m, hip_->d_logits_batch,
                                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                    } else {
                        hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(sub_m) * N + 1023) / 1024), 256, 0, s>>>(
                            x_sub, hip_->d_x_f16, static_cast<size_t>(sub_m) * N);
                        if (!gemm_quant_batch(hip_->lt, hip_->hipblas, hip_->output_weight.ptr, hip_->output_weight.type,
                                              cfg.n_vocab, N, hip_->d_x_f16, sub_m, hip_->d_logits_batch, cfg.n_vocab,
                                              hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                    }
                    if (has_loras) {
                        apply_lora_gpu(hip_->lora_output, x_sub, hip_->d_logits_batch, sub_m, hip_->d_lora_h, max_lr * hip_->chunk_cap, s);
                    }
                    if (greedy_ids_out) {
                        for (int b = 0; b < sub_m; ++b) {
                            hip_k::argmax_add_two_stage1_kernel<<<128, 256, 0, s>>>(
                                hip_->d_logits_batch + static_cast<size_t>(b) * cfg.n_vocab, nullptr, cfg.n_vocab,
                                hip_->d_attn_split_ml, reinterpret_cast<int32_t*>(hip_->d_attn_split_o));
                            hip_k::argmax_add_two_stage2_kernel<<<1, 128, 0, s>>>(
                                hip_->d_attn_split_ml, reinterpret_cast<int32_t*>(hip_->d_attn_split_o), 128,
                                hip_->d_m8_uniq_exp + b);
                        }
                        HIP_CHECK(hipMemcpyAsync(hip_->h_top_ids_batch_pinned, hip_->d_m8_uniq_exp,
                                                 static_cast<size_t>(sub_m) * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipStreamSynchronize(s));
                        for (int b = 0; b < sub_m; ++b) {
                            (*greedy_ids_out)[static_cast<size_t>(offset + t0 + b)] = hip_->h_top_ids_batch_pinned[b];
                        }
                    } else {
                        const size_t copy_floats = static_cast<size_t>(sub_m) * cfg.n_vocab;
                        HIP_CHECK(hipMemcpyAsync(hip_->h_logits_batch_pinned, hip_->d_logits_batch,
                                                 copy_floats * sizeof(float), hipMemcpyDeviceToHost, s));
                        HIP_CHECK(hipStreamSynchronize(s));
                        std::memcpy(logits_out->data() + static_cast<size_t>(offset + t0) * cfg.n_vocab,
                                    hip_->h_logits_batch_pinned, copy_floats * sizeof(float));
                    }
                }
            } else if (offset + c_len == n_tok) {
                // Prompt prefill only needs logits for the last token!
                const float* d_x_last = hip_->d_x_batch + static_cast<size_t>(c_len - 1) * N;
                rms_norm_kernel<<<1, 256, 0, s>>>(d_x_last, hip_->output_norm, N, cfg.rms_eps, hip_->d_xn);
                launch_matvec(hip_->output_weight.ptr, hip_->output_weight.type, cfg.n_vocab, N, hip_->d_xn, hip_->d_logits, s);
                if (has_loras) {
                    apply_lora_gpu(hip_->lora_output, hip_->d_xn, hip_->d_logits, 1, hip_->d_lora_h, max_lr, s);
                }
                HIP_CHECK(hipMemcpyAsync(hip_->h_logits_pinned, hip_->d_logits,
                                         cfg.n_vocab * sizeof(float), hipMemcpyDeviceToHost, s));
                HIP_CHECK(hipStreamSynchronize(s));
                std::memcpy(logits_out->data(), hip_->h_logits_pinned, cfg.n_vocab * sizeof(float));
            }
        }

        if (hip_->dspark.active) hip_->last_forward_ntok = n_tok;
        return true;
    }
#endif

    // CPU reference fallback
    std::vector<float> tmp_logits;
    if (greedy_ids_out) greedy_ids_out->resize(static_cast<size_t>(n_tok));
    else if (return_all_logits) logits_out->resize(static_cast<size_t>(n_tok) * model_->cfg.n_vocab);
    cpu_last_taps_.clear();
    std::vector<float> row_taps;
    for (int i = 0; i < n_tok; ++i) {
        forward_token_cpu(
            *model_, tokens[i], start_pos + i, cpu_kv_, tmp_logits,
            loras_.empty() ? nullptr : &loras_,
            dspark_ ? &dspark_->cfg.target_layer_ids : nullptr,
            dspark_ ? &row_taps : nullptr);
        if (dspark_) cpu_last_taps_.insert(cpu_last_taps_.end(), row_taps.begin(), row_taps.end());
        if (greedy_ids_out) {
            int32_t best_i = 0;
            float best_v = -1e38f;
            for (int v = 0; v < model_->cfg.n_vocab; ++v) {
                if (tmp_logits[v] > best_v) { best_v = tmp_logits[v]; best_i = v; }
            }
            (*greedy_ids_out)[static_cast<size_t>(i)] = best_i;
        } else if (return_all_logits) {
            std::memcpy(logits_out->data() + static_cast<size_t>(i) * model_->cfg.n_vocab,
                        tmp_logits.data(), tmp_logits.size() * sizeof(float));
        }
    }
    if (!return_all_logits && logits_out) *logits_out = std::move(tmp_logits);
    if (dspark_ && !return_all_logits) {
        return dspark_update_from_last_forward(n_tok, start_pos, err);
    }
    return true;
}

bool Mc5Runner::dspark_update_from_last_forward(int n_accepted, int start_pos, std::string& err) {
    if (!dspark_ || n_accepted <= 0) return true;
    if (start_pos < 0 || start_pos + n_accepted > opts_.max_ctx) {
        err = "DSpark KV update exceeds max_ctx";
        return false;
    }

#ifdef MC5_ENABLE_HIP
    if (hip_ && hip_->dspark.active) {
        auto& ds = hip_->dspark;
        const auto& dc = dspark_->cfg;
        hipStream_t s = hip_->stream;
        const int ds_N = dc.n_embd;
        const int ds_HKV = dc.n_head_kv;
        const int ds_HD = dc.head_dim;
        const int ds_KVDIM = ds_HKV * ds_HD;
        const int taps_cols = static_cast<int>(dc.target_layer_ids.size()) * ds_N;

        bool ds_grew = false;
        if (!hip_->ensure_dspark_kv_cap(start_pos + n_accepted, ds_grew, err)) return false;
        if (ds_grew) {
            stats_.vram_used_mib = (hip_->bytes_allocated + (1024 * 1024 - 1)) / (1024 * 1024);
        }

        if (n_accepted <= 8) {
            launch_matvec_m(ds.fc.ptr, ds.fc.type, ds_N, taps_cols, ds.d_target_taps, n_accepted, ds.d_h,
                            &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
        } else {
            hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(n_accepted) * taps_cols + 1023) / 1024), 256, 0, s>>>(
                ds.d_target_taps, hip_->d_x_f16, static_cast<size_t>(n_accepted) * taps_cols);
            if (!gemm_quant_batch(hip_->lt, hip_->hipblas, ds.fc.ptr, ds.fc.type, ds_N, taps_cols,
                                  hip_->d_x_f16, n_accepted, ds.d_h, ds_N,
                                  hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
        }
        hip_k::rms_norm_batch_kernel<<<static_cast<unsigned>(n_accepted), 256, 0, s>>>(
            ds.d_h, ds.enc_norm, ds_N, dc.rms_eps, ds.d_xn);
        if (n_accepted > 8) {
            hip_k::f32_to_f16_kernel<<<static_cast<unsigned>((static_cast<size_t>(n_accepted) * ds_N + 1023) / 1024), 256, 0, s>>>(
                ds.d_xn, hip_->d_x_f16, static_cast<size_t>(n_accepted) * ds_N);
        }
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = ds.layers[l];
            if (n_accepted <= 8) {
                launch_matvec_m(dl.attn_k.ptr, dl.attn_k.type, ds_KVDIM, ds_N, ds.d_xn, n_accepted, ds.d_k,
                                &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                launch_matvec_m(dl.attn_v.ptr, dl.attn_v.type, ds_KVDIM, ds_N, ds.d_xn, n_accepted, ds.d_v,
                                &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
            } else {
                if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.attn_k.ptr, dl.attn_k.type, ds_KVDIM, ds_N,
                                      hip_->d_x_f16, n_accepted, ds.d_k, ds_KVDIM,
                                      hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
                if (!gemm_quant_batch(hip_->lt, hip_->hipblas, dl.attn_v.ptr, dl.attn_v.type, ds_KVDIM, ds_N,
                                      hip_->d_x_f16, n_accepted, ds.d_v, ds_KVDIM,
                                      hip_->d_w_f16, hip_->w_f16_scratch_elems, s, err)) return false;
            }
            hip_k::head_rms_norm_batch_kernel<<<dim3(static_cast<unsigned>(ds_HKV), static_cast<unsigned>(n_accepted)), 128, 0, s>>>(
                ds.d_k, dl.attn_k_norm, ds_HKV, ds_HD, dc.rms_eps);
            hip_k::rope_qk_fp16_kv_batch_kernel<<<dim3(static_cast<unsigned>(ds_HKV), static_cast<unsigned>(n_accepted)), 128, 0, s>>>(
                nullptr, ds.d_k, ds.d_v, ds.k_cache[l], ds.v_cache[l],
                ds.d_rope_inv_freq, 0, ds_HKV, ds_HD, dc.n_rot, start_pos);
        }
        return true;
    }
#endif

    // CPU reference DSpark KV update
    const auto& dc = dspark_->cfg;
    const int ds_N = dc.n_embd;
    const int taps_cols = static_cast<int>(dc.target_layer_ids.size()) * ds_N;
    if (static_cast<int>(cpu_last_taps_.size()) < n_accepted * taps_cols) return true;
    std::vector<float> h(ds_N), xn(ds_N);
    for (int t = 0; t < n_accepted; ++t) {
        const float* row = cpu_last_taps_.data() + static_cast<size_t>(t) * taps_cols;
        matvec(dspark_->fc.data, dspark_->fc.type, ds_N, taps_cols, row, h.data());
        rms_norm(h.data(), dspark_->enc_norm.data(), ds_N, dc.rms_eps, xn.data());
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = dspark_->layers[l];
            float* kc = dspark_cpu_kv_.k_ptr(l, start_pos + t);
            float* vc = dspark_cpu_kv_.v_ptr(l, start_pos + t);
            matvec(dl.attn_k.data, dl.attn_k.type, dc.n_head_kv * dc.head_dim, ds_N, xn.data(), kc);
            matvec(dl.attn_v.data, dl.attn_v.type, dc.n_head_kv * dc.head_dim, ds_N, xn.data(), vc);
            for (int h_i = 0; h_i < dc.n_head_kv; ++h_i) {
                rms_norm(kc + static_cast<size_t>(h_i) * dc.head_dim, dl.attn_k_norm.data(),
                         dc.head_dim, dc.rms_eps, kc + static_cast<size_t>(h_i) * dc.head_dim);
            }
            apply_rope(kc, dc.n_head_kv, dc.head_dim, dc.n_rot, start_pos + t, dc.rope_theta);
        }
    }
    return true;
}

bool Mc5Runner::dspark_draft(
    int32_t anchor_token, int ctx_len, int max_window, float conf_thresh,
    std::vector<int32_t>& draft_tokens, std::string& err) {
    draft_tokens.clear();
    if (!dspark_) {
        err = "no DSpark drafter attached";
        return false;
    }
    const auto& dc = dspark_->cfg;
    const int B = dc.block_size;
    if (ctx_len + B > opts_.max_ctx) return true;
    const int start_row = dc.sample_from_anchor ? 0 : 1;
    const int W = std::clamp(max_window, 0, B - start_row);
    if (W == 0) return true;

#ifdef MC5_ENABLE_HIP
    if (hip_ && hip_->dspark.active) {
        bool ds_grew = false;
        if (!hip_->ensure_dspark_kv_cap(ctx_len + B, ds_grew, err)) return false;
        if (ds_grew) {
            stats_.vram_used_mib = (hip_->bytes_allocated + (1024 * 1024 - 1)) / (1024 * 1024);
        }
        auto& ds = hip_->dspark;
        hipStream_t s = hip_->stream;
        const int ds_N = dc.n_embd;
        const int ds_H = dc.n_head;
        const int ds_HKV = dc.n_head_kv;
        const int ds_HD = dc.head_dim;
        const int ds_QDIM = ds_H * ds_HD;
        const int ds_KVDIM = ds_HKV * ds_HD;
        const int ds_FF = dc.n_ff;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(ds_HD));
        const size_t emb_rb = row_bytes(model_->token_embd.type, ds_N);

        // 1. Build block embeddings [anchor, mask, ..., mask]
        const int32_t a_id = std::clamp(anchor_token, 0, model_->cfg.n_vocab - 1);
        const int32_t m_id = std::clamp(dc.mask_token_id, 0, model_->cfg.n_vocab - 1);
        dequant_row(model_->token_embd.data + static_cast<size_t>(a_id) * emb_rb,
                    model_->token_embd.type, ds_N, ds.h_block_x.data());
        for (int b = 1; b < B; ++b) {
            dequant_row(model_->token_embd.data + static_cast<size_t>(m_id) * emb_rb,
                        model_->token_embd.type, ds_N, ds.h_block_x.data() + static_cast<size_t>(b) * ds_N);
        }
        HIP_CHECK(hipMemcpyAsync(ds.d_x, ds.h_block_x.data(),
                                 static_cast<size_t>(B) * ds_N * sizeof(float), hipMemcpyHostToDevice, s));

        // 2. 5 DSpark transformer layers (bidirectional within block, attending over ctx_len + B)
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = ds.layers[l];
            hip_k::rms_norm_batch_kernel<<<static_cast<unsigned>(B), 256, 0, s>>>(
                ds.d_x, dl.attn_norm, ds_N, dc.rms_eps, ds.d_xn);
            if (dl.attn_q.type == dl.attn_k.type && dl.attn_q.type == dl.attn_v.type &&
                dl.attn_q.type != GGML_BF16 && dl.attn_q.type != GGML_F16) {
                launch_matvec_qkvg_m(
                    dl.attn_q.ptr, dl.attn_k.ptr, dl.attn_v.ptr, nullptr,
                    dl.attn_q.type, ds_QDIM, ds_KVDIM, ds_N, ds.d_xn, B,
                    ds.d_q, ds.d_k, ds.d_v, nullptr, s);
            } else {
                launch_matvec_m(dl.attn_q.ptr, dl.attn_q.type, ds_QDIM, ds_N, ds.d_xn, B, ds.d_q,
                                &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                launch_matvec_m(dl.attn_k.ptr, dl.attn_k.type, ds_KVDIM, ds_N, ds.d_xn, B, ds.d_k,
                                &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                launch_matvec_m(dl.attn_v.ptr, dl.attn_v.type, ds_KVDIM, ds_N, ds.d_xn, B, ds.d_v,
                                &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
            }
            hip_k::head_rms_norm_batch_kernel<<<dim3(static_cast<unsigned>(ds_H), static_cast<unsigned>(B)), 128, 0, s>>>(
                ds.d_q, dl.attn_q_norm, ds_H, ds_HD, dc.rms_eps);
            hip_k::head_rms_norm_batch_kernel<<<dim3(static_cast<unsigned>(ds_HKV), static_cast<unsigned>(B)), 128, 0, s>>>(
                ds.d_k, dl.attn_k_norm, ds_HKV, ds_HD, dc.rms_eps);
            hip_k::rope_qk_fp16_kv_batch_kernel<<<dim3(static_cast<unsigned>(ds_H + ds_HKV), static_cast<unsigned>(B)), 128, 0, s>>>(
                ds.d_q, ds.d_k, ds.d_v, ds.k_cache[l], ds.v_cache[l],
                ds.d_rope_inv_freq, ds_H, ds_HKV, ds_HD, dc.n_rot, ctx_len);
            launch_gqa_attn(
                ds.d_q, ds.k_cache[l], ds.v_cache[l], nullptr,
                ds_H, ds_HKV, ds_HD, B, ctx_len, ctx_len + B, false, attn_scale, ds.d_attn_out,
                hip_->d_attn_split_ml, hip_->d_attn_split_o, hip_->attn_max_split, s);
            launch_matvec_m(dl.attn_output.ptr, dl.attn_output.type, ds_N, ds_QDIM, ds.d_attn_out, B, ds.d_proj,
                            &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
            hip_k::residual_rmsnorm_batch_kernel<<<static_cast<unsigned>(B), 256, 0, s>>>(
                ds.d_x, ds.d_proj, dl.ffn_norm, ds_N, dc.rms_eps, ds.d_xn);
            if (dl.ffn_gate.type == dl.ffn_up.type && dl.ffn_gate.type != GGML_BF16 && dl.ffn_gate.type != GGML_F16) {
                launch_matvec_swiglu_m(dl.ffn_gate.ptr, dl.ffn_up.ptr, dl.ffn_gate.type, ds_FF, ds_N,
                                       ds.d_xn, B, ds.d_g, s);
            } else {
                launch_matvec_m(dl.ffn_gate.ptr, dl.ffn_gate.type, ds_FF, ds_N, ds.d_xn, B, ds.d_g,
                                &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                launch_matvec_m(dl.ffn_up.ptr, dl.ffn_up.type, ds_FF, ds_N, ds.d_xn, B, ds.d_u,
                                &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
                swiglu_mul_kernel<<<(B * ds_FF + 255) / 256, 256, 0, s>>>(ds.d_g, ds.d_u, B * ds_FF);
            }
            launch_matvec_m(dl.ffn_down.ptr, dl.ffn_down.type, ds_N, ds_FF, ds.d_g, B, ds.d_proj,
                            &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);
            hip_k::add_vecs_kernel<<<(B * ds_N + 255) / 256, 256, 0, s>>>(ds.d_x, ds.d_proj, B * ds_N);
        }

        // 3. Final norm + shared target LM head for W rows
        hip_k::rms_norm_batch_kernel<<<static_cast<unsigned>(B), 256, 0, s>>>(
            ds.d_x, ds.output_norm, ds_N, dc.rms_eps, ds.d_xn);
        const int V = model_->cfg.n_vocab;
        launch_matvec_m(hip_->output_weight.ptr, hip_->output_weight.type, V, ds_N,
                        ds.d_xn + static_cast<size_t>(start_row) * ds_N, W, hip_->d_logits_batch,
                        &hip_->lt, hip_->hipblas, hip_->d_x_f16, s);

        // 4. Sequential Markov bigram head + optional confidence head
        int32_t prev_tok = a_id;
        const int m_vocab = ds.markov_w2.ptr ? std::min(V, ds.markov_w2.n_rows) : V;
        for (int b = 0; b < W; ++b) {
            if (ds.markov_w1.ptr && ds.markov_w2.ptr) {
                const int clamped_prev = std::clamp(prev_tok, 0, ds.markov_w1.n_rows - 1);
                hip_k::lookup_bf16_f32_row_kernel<<<1, 256, 0, s>>>(
                    ds.markov_w1.ptr, clamped_prev, dc.markov_rank, ds.d_markov_emb);
                if (conf_thresh > 0.0f && ds.conf_w) {
                    hip_k::dspark_conf_kernel<<<1, 256, 0, s>>>(
                        ds.d_xn + static_cast<size_t>(start_row + b) * ds_N,
                        ds.d_markov_emb, ds.conf_w, ds.conf_b, ds_N, dc.markov_rank, ds.d_scalar_f);
                    HIP_CHECK(hipMemcpyAsync(ds.h_conf_pinned, ds.d_scalar_f, sizeof(float), hipMemcpyDeviceToHost, s));
                    HIP_CHECK(hipStreamSynchronize(s));
                    if (*ds.h_conf_pinned < conf_thresh) break;
                }
                launch_matvec(ds.markov_w2.ptr, ds.markov_w2.type, m_vocab, dc.markov_rank,
                              ds.d_markov_emb, ds.d_markov_bias, s);
                hip_k::argmax_add_two_stage1_kernel<<<128, 256, 0, s>>>(
                    hip_->d_logits_batch + static_cast<size_t>(b) * V, ds.d_markov_bias, m_vocab,
                    hip_->d_attn_split_ml, reinterpret_cast<int32_t*>(hip_->d_attn_split_o));
                hip_k::argmax_add_two_stage2_kernel<<<1, 128, 0, s>>>(
                    hip_->d_attn_split_ml, reinterpret_cast<int32_t*>(hip_->d_attn_split_o), 128, ds.d_scalar_i);
            } else {
                hip_k::argmax_add_two_stage1_kernel<<<128, 256, 0, s>>>(
                    hip_->d_logits_batch + static_cast<size_t>(b) * V, nullptr, V,
                    hip_->d_attn_split_ml, reinterpret_cast<int32_t*>(hip_->d_attn_split_o));
                hip_k::argmax_add_two_stage2_kernel<<<1, 128, 0, s>>>(
                    hip_->d_attn_split_ml, reinterpret_cast<int32_t*>(hip_->d_attn_split_o), 128, ds.d_scalar_i);
            }
            HIP_CHECK(hipMemcpyAsync(ds.h_tok_pinned, ds.d_scalar_i, sizeof(int32_t), hipMemcpyDeviceToHost, s));
            HIP_CHECK(hipStreamSynchronize(s));
            const int32_t tok = *ds.h_tok_pinned;
            draft_tokens.push_back(tok);
            prev_tok = tok;
        }
        return true;
    }
#endif

    // CPU reference DSpark draft
    const int ds_N = dc.n_embd;
    const int ds_H = dc.n_head;
    const int ds_HKV = dc.n_head_kv;
    const int ds_HD = dc.head_dim;
    const int ds_QDIM = ds_H * ds_HD;
    const int ds_KVDIM = ds_HKV * ds_HD;
    const int group = ds_H / ds_HKV;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(ds_HD));
    const size_t emb_rb = row_bytes(model_->token_embd.type, ds_N);

    std::vector<float> x(static_cast<size_t>(B) * ds_N, 0.0f);
    std::vector<float> xn(static_cast<size_t>(B) * ds_N, 0.0f);
    const int32_t a_id = std::clamp(anchor_token, 0, model_->cfg.n_vocab - 1);
    const int32_t m_id = std::clamp(dc.mask_token_id, 0, model_->cfg.n_vocab - 1);
    dequant_row(model_->token_embd.data + static_cast<size_t>(a_id) * emb_rb, model_->token_embd.type, ds_N, x.data());
    for (int b = 1; b < B; ++b) {
        dequant_row(model_->token_embd.data + static_cast<size_t>(m_id) * emb_rb,
                    model_->token_embd.type, ds_N, x.data() + static_cast<size_t>(b) * ds_N);
    }

    std::vector<float> q(static_cast<size_t>(B) * ds_QDIM), k(static_cast<size_t>(B) * ds_KVDIM),
                       v(static_cast<size_t>(B) * ds_KVDIM), attn_out(static_cast<size_t>(B) * ds_QDIM),
                       proj(ds_N), fg(dc.n_ff), fu(dc.n_ff);
    std::vector<float> scores(ctx_len + B);

    for (int l = 0; l < dc.n_layers; ++l) {
        const auto& dl = dspark_->layers[l];
        for (int b = 0; b < B; ++b) {
            rms_norm(x.data() + static_cast<size_t>(b) * ds_N, dl.attn_norm.data(), ds_N, dc.rms_eps,
                     xn.data() + static_cast<size_t>(b) * ds_N);
            float* qb = q.data() + static_cast<size_t>(b) * ds_QDIM;
            float* kb = k.data() + static_cast<size_t>(b) * ds_KVDIM;
            float* vb = v.data() + static_cast<size_t>(b) * ds_KVDIM;
            matvec(dl.attn_q.data, dl.attn_q.type, ds_QDIM, ds_N, xn.data() + static_cast<size_t>(b) * ds_N, qb);
            matvec(dl.attn_k.data, dl.attn_k.type, ds_KVDIM, ds_N, xn.data() + static_cast<size_t>(b) * ds_N, kb);
            matvec(dl.attn_v.data, dl.attn_v.type, ds_KVDIM, ds_N, xn.data() + static_cast<size_t>(b) * ds_N, vb);
            for (int h = 0; h < ds_H; ++h)
                rms_norm(qb + static_cast<size_t>(h) * ds_HD, dl.attn_q_norm.data(), ds_HD, dc.rms_eps, qb + static_cast<size_t>(h) * ds_HD);
            for (int h = 0; h < ds_HKV; ++h)
                rms_norm(kb + static_cast<size_t>(h) * ds_HD, dl.attn_k_norm.data(), ds_HD, dc.rms_eps, kb + static_cast<size_t>(h) * ds_HD);
            apply_rope(qb, ds_H, ds_HD, dc.n_rot, ctx_len + b, dc.rope_theta);
            apply_rope(kb, ds_HKV, ds_HD, dc.n_rot, ctx_len + b, dc.rope_theta);
            std::memcpy(dspark_cpu_kv_.k_ptr(l, ctx_len + b), kb, static_cast<size_t>(ds_KVDIM) * sizeof(float));
            std::memcpy(dspark_cpu_kv_.v_ptr(l, ctx_len + b), vb, static_cast<size_t>(ds_KVDIM) * sizeof(float));
        }
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < ds_H; ++h) {
                const int kvh = h / group;
                const float* qh = q.data() + static_cast<size_t>(b) * ds_QDIM + static_cast<size_t>(h) * ds_HD;
                float max_s = -1e30f;
                for (int t = 0; t < ctx_len + B; ++t) {
                    const float* kt = dspark_cpu_kv_.k_ptr(l, t) + static_cast<size_t>(kvh) * ds_HD;
                    float s_v = 0.0f;
                    for (int d = 0; d < ds_HD; ++d) s_v += qh[d] * kt[d];
                    s_v *= attn_scale;
                    scores[t] = s_v;
                    if (s_v > max_s) max_s = s_v;
                }
                float sum_e = 0.0f;
                for (int t = 0; t < ctx_len + B; ++t) { scores[t] = std::exp(scores[t] - max_s); sum_e += scores[t]; }
                const float inv_e = 1.0f / sum_e;
                float* oh = attn_out.data() + static_cast<size_t>(b) * ds_QDIM + static_cast<size_t>(h) * ds_HD;
                std::fill(oh, oh + ds_HD, 0.0f);
                for (int t = 0; t < ctx_len + B; ++t) {
                    const float p = scores[t] * inv_e;
                    const float* vt = dspark_cpu_kv_.v_ptr(l, t) + static_cast<size_t>(kvh) * ds_HD;
                    for (int d = 0; d < ds_HD; ++d) oh[d] += p * vt[d];
                }
            }
            matvec(dl.attn_output.data, dl.attn_output.type, ds_N, ds_QDIM,
                   attn_out.data() + static_cast<size_t>(b) * ds_QDIM, proj.data());
            float* xb = x.data() + static_cast<size_t>(b) * ds_N;
            for (int i = 0; i < ds_N; ++i) xb[i] += proj[i];
            rms_norm(xb, dl.ffn_norm.data(), ds_N, dc.rms_eps, xn.data() + static_cast<size_t>(b) * ds_N);
            run_swiglu_cpu(dl.ffn_gate.data, dl.ffn_gate.type, dl.ffn_up.data, dl.ffn_up.type,
                           dl.ffn_down.data, dl.ffn_down.type, ds_N, dc.n_ff,
                           xn.data() + static_cast<size_t>(b) * ds_N, fg.data(), fu.data(), proj.data());
            for (int i = 0; i < ds_N; ++i) xb[i] += proj[i];
        }
    }
    for (int b = 0; b < B; ++b) {
        rms_norm(x.data() + static_cast<size_t>(b) * ds_N, dspark_->output_norm.data(), ds_N, dc.rms_eps,
                 xn.data() + static_cast<size_t>(b) * ds_N);
    }

    const int V = model_->cfg.n_vocab;
    std::vector<float> base_l(V), m_emb(dc.markov_rank), m_bias(V, 0.0f);
    int32_t prev_tok = a_id;
    for (int b = 0; b < W; ++b) {
        const float* sb = xn.data() + static_cast<size_t>(start_row + b) * ds_N;
        matvec(model_->output_weight.data, model_->output_weight.type, V, ds_N, sb, base_l.data());
        if (dspark_->markov_w1.data && dspark_->markov_w2.data) {
            const int cp = std::clamp(prev_tok, 0, static_cast<int>(dspark_->markov_w1.n_rows) - 1);
            dequant_row(dspark_->markov_w1.data + static_cast<size_t>(cp) * row_bytes(dspark_->markov_w1.type, dc.markov_rank),
                        dspark_->markov_w1.type, dc.markov_rank, m_emb.data());
            if (conf_thresh > 0.0f && !dspark_->conf_w.empty()) {
                float z = dspark_->conf_b;
                for (int i = 0; i < ds_N; ++i) z += sb[i] * dspark_->conf_w[i];
                for (int i = 0; i < dc.markov_rank; ++i) z += m_emb[i] * dspark_->conf_w[ds_N + i];
                if (sigmoidf_fast(z) < conf_thresh) break;
            }
            const int mv = std::min(V, static_cast<int>(dspark_->markov_w2.n_rows));
            matvec(dspark_->markov_w2.data, dspark_->markov_w2.type, mv, dc.markov_rank, m_emb.data(), m_bias.data());
        }
        int32_t best_i = 0;
        float best_v = -1e38f;
        for (int i = 0; i < V; ++i) {
            const float val = base_l[i] + m_bias[i];
            if (val > best_v) { best_v = val; best_i = i; }
        }
        draft_tokens.push_back(best_i);
        prev_tok = best_i;
    }
    return true;
}

}  // namespace strata::mc5
