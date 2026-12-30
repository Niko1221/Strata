// Cleanroom multi-GPU peer tier implementation for hy4flash_gguf (Wave 8C: PeerDenseTP).
// Holds complete MoE layers + optional Tensor-Parallel dense weights (50/50 BF16 LM head,
// shadow attn_gate, 50/50 split Q8_0 attn_output) permanently on a secondary CUDA device
// (--hy4-peer-device N) and serves both:
//   - Single-token decode: lock-free mapped portable mailboxes + coalesced float4/uint4 PCIe
//     transfers + whole-token peer CUDA graph (zero cudaMemcpyAsync, zero CPU sync per layer)
//   - Batched prefill: resident INT8 Tensor Core latent_moe_experts_mmq + peer FP16 DenseGemm
//     overlapped asynchronously with the primary GPU.

#include "strata/hy4flash_gguf/peer_tier.hpp"

#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/act_quant.cuh"
#include "own/sm120_backend.hpp"
#include "pgemm/dense_gemm.hpp"
#include "strata/hy4flash_gguf/prefill_moe.hpp"
#include "strata/hy4flash_gguf/window.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define PEER_CPU_PAUSE() _mm_pause()
#else
#define PEER_CPU_PAUSE() std::this_thread::yield()
#endif

namespace strata::hy4_flash {
namespace {

struct ScopedDev {
    int prev = 0;
    bool switched = false;
    explicit ScopedDev(int target) {
        cudaGetDevice(&prev);
        if (target >= 0 && target != prev) {
            cudaSetDevice(target);
            switched = true;
        }
    }
    ~ScopedDev() {
        if (switched) cudaSetDevice(prev);
    }
};

inline uint32_t load_acq(const volatile uint32_t* p) {
#if defined(_MSC_VER)
    const uint32_t v = *p;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#else
    return __atomic_load_n(const_cast<const uint32_t*>(reinterpret_cast<const volatile uint32_t*>(p)),
                           __ATOMIC_ACQUIRE);
#endif
}
inline void store_rel(volatile uint32_t* p, uint32_t v) {
#if defined(_MSC_VER)
    std::atomic_thread_fence(std::memory_order_release);
    *p = v;
#else
    __atomic_store_n(const_cast<uint32_t*>(reinterpret_cast<volatile uint32_t*>(p)), v, __ATOMIC_RELEASE);
#endif
}

inline std::size_t align256(std::size_t n) { return (n + 255u) & ~std::size_t(255u); }

bool pread_parallel_fn(const PeerReadFn& reader, void* dst, std::size_t bytes, uint64_t off, int nthreads = 8) {
    if (bytes < (4u << 20) || nthreads <= 1) return reader(off, dst, bytes);
    std::atomic<bool> ok{true};
    std::vector<std::thread> ts;
    ts.reserve(static_cast<std::size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        const std::size_t lo = (bytes * static_cast<std::size_t>(t)) / static_cast<std::size_t>(nthreads);
        const std::size_t hi = (bytes * static_cast<std::size_t>(t + 1)) / static_cast<std::size_t>(nthreads);
        if (hi <= lo) continue;
        ts.emplace_back([&, lo, hi]() {
            if (!reader(off + lo, static_cast<uint8_t*>(dst) + lo, hi - lo))
                ok.store(false, std::memory_order_relaxed);
        });
    }
    for (auto& th : ts) th.join();
    return ok.load(std::memory_order_relaxed);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#define STRATA_PEER_NAP(ns) __nanosleep(ns)
__device__ __forceinline__ uint32_t peer_ld_acq_sys(const volatile uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ void peer_st_rel_sys(volatile uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}
#else
#define STRATA_PEER_NAP(ns) do {} while (0)
__device__ __forceinline__ uint32_t peer_ld_acq_sys(const volatile uint32_t* ptr) {
    uint32_t v = *ptr;
    __threadfence_system();
    return v;
}
__device__ __forceinline__ void peer_st_rel_sys(volatile uint32_t* ptr, uint32_t v) {
    __threadfence_system();
    *ptr = v;
}
#endif

// ============================================================================
// MoE Decode Peer Kernels (Wave 8C-1: float4 coalesced PCIe bursts, 0-ULP!)
// ============================================================================

__global__ void peer_wait_and_fetch_k(PeerDecodeMailbox* m, uint32_t* d_served,
                                      const float* __restrict__ host_in,
                                      int32_t* __restrict__ d_ids, float* __restrict__ d_rw,
                                      float* __restrict__ d_in, int width, int k) {
    __shared__ uint32_t failed;
    if (threadIdx.x == 0) {
        const uint32_t want = *d_served + 1u;
        while (peer_ld_acq_sys(&m->request) < want && !peer_ld_acq_sys(&m->error)) STRATA_PEER_NAP(32);
        failed = peer_ld_acq_sys(&m->error);
        if (!failed) *d_served = want;
    }
    __syncthreads();
    if (failed) return;
    if (threadIdx.x < k) {
        d_ids[threadIdx.x] = m->ids[threadIdx.x];
        d_rw[threadIdx.x] = m->rw[threadIdx.x];
    }
    if ((width & 3) == 0) {
        const int w4 = width >> 2;
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(host_in);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(d_in);
        for (int i = threadIdx.x; i < w4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) d_in[i] = host_in[i];
    }
}

__global__ void peer_fetch_k(const PeerDecodeMailbox* m, const float* __restrict__ host_in,
                             int32_t* __restrict__ d_ids, float* __restrict__ d_rw,
                             float* __restrict__ d_in, int width, int k) {
    if (threadIdx.x < k) {
        d_ids[threadIdx.x] = m->ids[threadIdx.x];
        d_rw[threadIdx.x] = m->rw[threadIdx.x];
    }
    if ((width & 3) == 0) {
        const int w4 = width >> 2;
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(host_in);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(d_in);
        for (int i = threadIdx.x; i < w4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) d_in[i] = host_in[i];
    }
}

/// Fused GPU1 spin-wait + fetch(ids, rw) + float4 burst PCIe load into SMEM + warp Q8_1 quantize (0-ULP!).
__global__ void __launch_bounds__(256) peer_wait_and_quant_k(
    PeerDecodeMailbox* m, uint32_t* d_served, const float* __restrict__ host_in,
    int32_t* __restrict__ d_ids, float* __restrict__ d_rw,
    char* __restrict__ d_q8_in, int width, int k, size_t dsz) {
    __shared__ float4 s_in4[512];
    __shared__ uint32_t failed;
    if (d_served != nullptr) {
        if (threadIdx.x == 0) {
            const uint32_t want = *d_served + 1u;
            while (peer_ld_acq_sys(&m->request) < want && !peer_ld_acq_sys(&m->error)) STRATA_PEER_NAP(32);
            failed = peer_ld_acq_sys(&m->error);
            if (!failed) *d_served = want;
        }
        __syncthreads();
        if (failed) return;
    }
    if (threadIdx.x < k) {
        d_ids[threadIdx.x] = m->ids[threadIdx.x];
        d_rw[threadIdx.x] = m->rw[threadIdx.x];
    }
    const bool use_smem = (width <= 2048 && (width & 3) == 0);
    if (use_smem) {
        const int w4 = width >> 2;
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(host_in);
        float4* __restrict__ sm4 = s_in4;
        for (int i = threadIdx.x; i < w4; i += 256) sm4[i] = src4[i];
        __syncthreads();
    }
    const float* __restrict__ src = use_smem ? reinterpret_cast<const float*>(s_in4) : host_in;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nblk = width >> 5;
    for (int b = wid; b < nblk; b += 8) {
        const int c = (b << 5) + lane;
        const float v = src[c];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const bool live = amax >= own::kActFlush;
        const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
        float rf = own::round_half_away_dev(__fmul_rn(v, id));
        rf = fminf(127.0f, fmaxf(-127.0f, rf));
        const int qi = static_cast<int>(rf);
        int sum_q = qi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
        d_q8_in[c] = static_cast<char>(qi);
        if (lane == 0) {
            const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
            reinterpret_cast<float*>(d_q8_in + width)[b] = d;
            reinterpret_cast<float*>(d_q8_in + width + dsz)[b] = __fmul_rn(d, static_cast<float>(sum_q));
        }
    }
}

/// Fused GPU1 moe_combine_multi + 16-byte coalesced float4 PCIe store + system-fence signal (0-ULP!).
__global__ void __launch_bounds__(512) peer_combine_and_signal_f4_k(
    PeerDecodeMailbox* m, const float* __restrict__ parts, const float* __restrict__ rw,
    float* __restrict__ host_out, int width, int k) {
    __shared__ float s_rw[32];
    if (threadIdx.x < k) s_rw[threadIdx.x] = rw[threadIdx.x];
    __syncthreads();
    const int w4 = width >> 2;
    const float4* __restrict__ p4 = reinterpret_cast<const float4*>(parts);
    float4* __restrict__ h4 = reinterpret_cast<float4*>(host_out);
    for (int i = threadIdx.x; i < w4; i += 512) {
        const float4 v0 = __ldg(p4 + i);
        const float w0 = s_rw[0];
        float ax = __fmul_rn(v0.x, w0);
        float ay = __fmul_rn(v0.y, w0);
        float az = __fmul_rn(v0.z, w0);
        float aw = __fmul_rn(v0.w, w0);
        for (int j = 1; j < k; ++j) {
            const float4 vj = __ldg(p4 + static_cast<long long>(j) * w4 + i);
            const float wj = s_rw[j];
            ax = __fmaf_rn(vj.x, wj, ax);
            ay = __fmaf_rn(vj.y, wj, ay);
            az = __fmaf_rn(vj.z, wj, az);
            aw = __fmaf_rn(vj.w, wj, aw);
        }
        h4[i] = make_float4(ax, ay, az, aw);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t r = m->request;
        peer_st_rel_sys(&m->ready, r);
    }
}

__global__ void peer_store_and_signal_k(PeerDecodeMailbox* m, const float* __restrict__ d_out,
                                        float* __restrict__ host_out, int width) {
    if ((width & 3) == 0) {
        const int w4 = width >> 2;
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(d_out);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(host_out);
        for (int i = threadIdx.x; i < w4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) host_out[i] = d_out[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t r = m->request;
        peer_st_rel_sys(&m->ready, r);
    }
}

// ============================================================================
// Wave 8C Dense TP Decode Kernels (LM Head + Shadow attn_gate + Split wo)
// ============================================================================

__global__ void __launch_bounds__(256) peer_sig_publish_f4_k(
    PeerSignalMailbox* m, const float* __restrict__ src, float* __restrict__ dst, int n) {
    const int n4 = n >> 2;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
    float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
    for (int i = threadIdx.x; i < n4; i += 256) d4[i] = s4[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t next = m->request + 1u;
        peer_st_rel_sys(&m->request, next);
    }
}

__global__ void __launch_bounds__(256) peer_sig_publish_u4_k(
    PeerSignalMailbox* m, const void* __restrict__ src, void* __restrict__ dst, int n_bytes) {
    const int n16 = n_bytes >> 4;
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < n16; i += 256) d4[i] = s4[i];
    const int tail_off = n16 << 4;
    for (int i = tail_off + threadIdx.x; i < n_bytes; i += 256)
        static_cast<uint8_t*>(dst)[i] = static_cast<const uint8_t*>(src)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t next = m->request + 1u;
        peer_st_rel_sys(&m->request, next);
    }
}

__global__ void __launch_bounds__(256) peer_sig_wait_fetch_f4_k(
    PeerSignalMailbox* m, uint32_t* d_served, const float* __restrict__ src, float* __restrict__ dst, int n) {
    __shared__ uint32_t failed;
    if (threadIdx.x == 0) {
        const uint32_t want = *d_served + 1u;
        while (peer_ld_acq_sys(&m->request) < want && !peer_ld_acq_sys(&m->error)) STRATA_PEER_NAP(32);
        failed = peer_ld_acq_sys(&m->error);
        if (!failed) *d_served = want;
    }
    __syncthreads();
    if (failed) return;
    const int n4 = n >> 2;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
    float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
    for (int i = threadIdx.x; i < n4; i += 256) d4[i] = s4[i];
}

__global__ void __launch_bounds__(256) peer_sig_wait_fetch_u4_k(
    PeerSignalMailbox* m, uint32_t* d_served, const void* __restrict__ src, void* __restrict__ dst, int n_bytes) {
    __shared__ uint32_t failed;
    if (threadIdx.x == 0) {
        const uint32_t want = *d_served + 1u;
        while (peer_ld_acq_sys(&m->request) < want && !peer_ld_acq_sys(&m->error)) STRATA_PEER_NAP(32);
        failed = peer_ld_acq_sys(&m->error);
        if (!failed) *d_served = want;
    }
    __syncthreads();
    if (failed) return;
    const int n16 = n_bytes >> 4;
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < n16; i += 256) d4[i] = s4[i];
    const int tail_off = n16 << 4;
    for (int i = tail_off + threadIdx.x; i < n_bytes; i += 256)
        static_cast<uint8_t*>(dst)[i] = static_cast<const uint8_t*>(src)[i];
}

__global__ void __launch_bounds__(256) peer_copy_f4_k(
    const float* __restrict__ src, float* __restrict__ dst, int n) {
    const int n4 = n >> 2;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
    float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
    const int stride = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n4; i += stride) d4[i] = s4[i];
}

__global__ void __launch_bounds__(32) peer_sig_done_k(PeerSignalMailbox* m) {
    if (threadIdx.x == 0) {
        const uint32_t r = m->request;
        peer_st_rel_sys(&m->ready, r);
    }
}

__global__ void __launch_bounds__(32) peer_sig_wait_k(PeerSignalMailbox* m) {
    if (threadIdx.x == 0) {
        const uint32_t want = m->request;
        while (peer_ld_acq_sys(&m->ready) < want && !peer_ld_acq_sys(&m->error)) STRATA_PEER_NAP(32);
    }
}

__global__ void __launch_bounds__(512) peer_store_f4_signal_k(
    PeerSignalMailbox* m, const float* __restrict__ src, float* __restrict__ dst, int n) {
    const int n4 = n >> 2;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
    float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
    for (int i = threadIdx.x; i < n4; i += 512) d4[i] = s4[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t r = m->request;
        peer_st_rel_sys(&m->ready, r);
    }
}

/// GPU 0: Publish kqv[half..full) to GPU 1 immediately, THEN confirm shadow attn_gate ready (0 ns spin!).
__global__ void __launch_bounds__(32) peer_wo_sig_and_wait_gate_k(
    PeerSignalMailbox* wo_mb, PeerSignalMailbox* gate_mb) {
    if (threadIdx.x == 0) {
        const uint32_t wnext = wo_mb->request + 1u;
        peer_st_rel_sys(&wo_mb->request, wnext);
        const uint32_t gwant = gate_mb->request;
        while (peer_ld_acq_sys(&gate_mb->ready) < gwant && !peer_ld_acq_sys(&gate_mb->error)) STRATA_PEER_NAP(32);
    }
}

__global__ void __launch_bounds__(32) peer_sig_wait_dev_k(
    PeerSignalMailbox* m, uint32_t* d_served) {
    if (threadIdx.x == 0) {
        const uint32_t want = *d_served + 1u;
        while (peer_ld_acq_sys(&m->request) < want && !peer_ld_acq_sys(&m->error)) STRATA_PEER_NAP(32);
        if (!peer_ld_acq_sys(&m->error)) *d_served = want;
    }
}

/// GPU 0: Fused sigmoid(gate0) * kqv0 -> direct warp-coalesced Q8_1 quantize (0-ULP!).
__global__ void __launch_bounds__(256) peer_sigmoid_gate_quant_warp_k(
    const float* __restrict__ kqv0, const float* __restrict__ gate0,
    char* __restrict__ q8_out, int width, size_t dsz) {
    const int wid = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nblk = width >> 5;
    if (wid >= nblk) return;
    const int c = (wid << 5) + lane;
    const float g = gate0[c];
    const float v = kqv0[c] * __fdividef(1.f, 1.f + __expf(-g));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const bool live = amax >= own::kActFlush;
    const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
    float rf = own::round_half_away_dev(__fmul_rn(v, id));
    rf = fminf(127.0f, fmaxf(-127.0f, rf));
    const int qi = static_cast<int>(rf);
    int sum_q = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
    q8_out[c] = static_cast<char>(qi);
    if (lane == 0) {
        const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
        reinterpret_cast<float*>(q8_out + width)[wid] = d;
        reinterpret_cast<float*>(q8_out + width + dsz)[wid] = __fmul_rn(d, static_cast<float>(sum_q));
    }
}

/// GPU 0: Spin-wait wo_mb.ready + (wo0 + wo1) + 1-sync RMS norm (* pan) + 4-stream hc_post (1 fused kernel!).
__global__ void __launch_bounds__(512) peer_wo_receive_post_rms_k(
    PeerSignalMailbox* m, const float* __restrict__ wo0, const float* __restrict__ wo1_mapped,
    const float* __restrict__ norm_w, const float* __restrict__ residual, const float* __restrict__ post,
    float* __restrict__ out, int hidden, float eps) {
    __shared__ uint32_t failed;
    __shared__ float s_wsum[16];
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t want = m->request;
        while (peer_ld_acq_sys(&m->ready) < want && !peer_ld_acq_sys(&m->error)) STRATA_PEER_NAP(32);
        failed = peer_ld_acq_sys(&m->error);
    }
    __syncthreads();
    if (failed) return;

    const int n4 = hidden >> 2;
    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(wo0);
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(wo1_mapped);
    const float4* __restrict__ w4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
    float4 rv[2];
    int k = 0;
    float acc = 0.0f;
    for (int i = tid; i < n4; i += 512) {
        const float4 va = __ldg(a4 + i);
        const float4 vb = b4[i];
        const float4 v = make_float4(__fadd_rn(va.x, vb.x), __fadd_rn(va.y, vb.y),
                                     __fadd_rn(va.z, vb.z), __fadd_rn(va.w, vb.w));
        rv[k++] = v;
        acc = __fmaf_rn(v.x, v.x, acc);
        acc = __fmaf_rn(v.y, v.y, acc);
        acc = __fmaf_rn(v.z, v.z, acc);
        acc = __fmaf_rn(v.w, v.w, acc);
    }
    const int wid = tid >> 5;
    const int lane = tid & 31;
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) s_wsum[wid] = acc;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot = __fadd_rn(tot, s_wsum[i]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, static_cast<float>(hidden)), eps)));

    const float p0 = __ldg(post + 0), p1 = __ldg(post + 1), p2 = __ldg(post + 2), p3 = __ldg(post + 3);
    const float4* r0 = reinterpret_cast<const float4*>(residual);
    const float4* r1 = reinterpret_cast<const float4*>(residual + hidden);
    const float4* r2 = reinterpret_cast<const float4*>(residual + 2 * hidden);
    const float4* r3 = reinterpret_cast<const float4*>(residual + 3 * hidden);
    float4* o0 = reinterpret_cast<float4*>(out);
    float4* o1 = reinterpret_cast<float4*>(out + hidden);
    float4* o2 = reinterpret_cast<float4*>(out + 2 * hidden);
    float4* o3 = reinterpret_cast<float4*>(out + 3 * hidden);
    k = 0;
    for (int i = tid; i < n4; i += 512) {
        float4 v = rv[k++];
        v.x = __fmul_rn(v.x, inv); v.y = __fmul_rn(v.y, inv);
        v.z = __fmul_rn(v.z, inv); v.w = __fmul_rn(v.w, inv);
        if (w4) {
            const float4 ww = __ldg(w4 + i);
            v.x = __fmul_rn(v.x, ww.x); v.y = __fmul_rn(v.y, ww.y);
            v.z = __fmul_rn(v.z, ww.z); v.w = __fmul_rn(v.w, ww.w);
        }
        auto add_s = [](float4 r, float4 yv, float p) {
            return make_float4(r.x + yv.x * p, r.y + yv.y * p, r.z + yv.z * p, r.w + yv.w * p);
        };
        o0[i] = add_s(__ldg(r0 + i), v, p0);
        o1[i] = add_s(__ldg(r1 + i), v, p1);
        o2[i] = add_s(__ldg(r2 + i), v, p2);
        o3[i] = add_s(__ldg(r3 + i), v, p3);
    }
}

/// GPU 0: Post-Task-20 AllReduce RMSNorm (* pan) + 4-stream hc_post over already-summed wo_sum (0-ULP!).
__global__ void __launch_bounds__(512) peer_wo_post_rms_only_k(
    const float* __restrict__ wo_sum, const float* __restrict__ norm_w,
    const float* __restrict__ residual, const float* __restrict__ post,
    float* __restrict__ out, int hidden, float eps) {
    __shared__ float s_wsum[16];
    const int tid = threadIdx.x;
    const int n4 = hidden >> 2;
    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(wo_sum);
    const float4* __restrict__ w4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
    float4 rv[2];
    int k = 0;
    float acc = 0.0f;
    for (int i = tid; i < n4; i += 512) {
        const float4 v = __ldg(a4 + i);
        rv[k++] = v;
        acc = __fmaf_rn(v.x, v.x, acc);
        acc = __fmaf_rn(v.y, v.y, acc);
        acc = __fmaf_rn(v.z, v.z, acc);
        acc = __fmaf_rn(v.w, v.w, acc);
    }
    const int wid = tid >> 5;
    const int lane = tid & 31;
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) s_wsum[wid] = acc;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot = __fadd_rn(tot, s_wsum[i]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, static_cast<float>(hidden)), eps)));

    const float p0 = __ldg(post + 0), p1 = __ldg(post + 1), p2 = __ldg(post + 2), p3 = __ldg(post + 3);
    const float4* r0 = reinterpret_cast<const float4*>(residual);
    const float4* r1 = reinterpret_cast<const float4*>(residual + hidden);
    const float4* r2 = reinterpret_cast<const float4*>(residual + 2 * hidden);
    const float4* r3 = reinterpret_cast<const float4*>(residual + 3 * hidden);
    float4* o0 = reinterpret_cast<float4*>(out);
    float4* o1 = reinterpret_cast<float4*>(out + hidden);
    float4* o2 = reinterpret_cast<float4*>(out + 2 * hidden);
    float4* o3 = reinterpret_cast<float4*>(out + 3 * hidden);
    k = 0;
    for (int i = tid; i < n4; i += 512) {
        float4 v = rv[k++];
        v.x = __fmul_rn(v.x, inv); v.y = __fmul_rn(v.y, inv);
        v.z = __fmul_rn(v.z, inv); v.w = __fmul_rn(v.w, inv);
        if (w4) {
            const float4 ww = __ldg(w4 + i);
            v.x = __fmul_rn(v.x, ww.x); v.y = __fmul_rn(v.y, ww.y);
            v.z = __fmul_rn(v.z, ww.z); v.w = __fmul_rn(v.w, ww.w);
        }
        auto add_s = [](float4 r, float4 yv, float p) {
            return make_float4(r.x + yv.x * p, r.y + yv.y * p, r.z + yv.z * p, r.w + yv.w * p);
        };
        o0[i] = add_s(__ldg(r0 + i), v, p0);
        o1[i] = add_s(__ldg(r1 + i), v, p1);
        o2[i] = add_s(__ldg(r2 + i), v, p2);
        o3[i] = add_s(__ldg(r3 + i), v, p3);
    }
}

// ============================================================================
// Prefill Helper Kernels (to_f16, half-extract, sigmoid-gate, add, 2D scatter)
// ============================================================================

__global__ void __launch_bounds__(256) peer_to_f16_k(const float* __restrict__ x, __half* __restrict__ y, long long n) {
    for (long long i = blockIdx.x * 256LL + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * 256LL)
        y[i] = __float2half(x[i]);
}

__global__ void __launch_bounds__(256) peer_extract_half_k(
    const float* __restrict__ src, float* __restrict__ dst, int n_tok, int full_w, int col_off, int half_w) {
    const long long total = static_cast<long long>(n_tok) * half_w;
    for (long long i = blockIdx.x * 256LL + threadIdx.x; i < total; i += static_cast<long long>(gridDim.x) * 256LL) {
        const long long t = i / half_w;
        const long long c = i - t * half_w;
        dst[i] = src[t * full_w + col_off + c];
    }
}

__global__ void __launch_bounds__(256) peer_sigmoid_strided_k(
    float* __restrict__ x_half, const float* __restrict__ g_full, int n_tok, int full_w, int col_off, int half_w) {
    const long long total = static_cast<long long>(n_tok) * half_w;
    for (long long i = blockIdx.x * 256LL + threadIdx.x; i < total; i += static_cast<long long>(gridDim.x) * 256LL) {
        const long long t = i / half_w;
        const long long c = i - t * half_w;
        const float g = g_full[t * full_w + col_off + c];
        x_half[i] *= __fdividef(1.f, 1.f + __expf(-g));
    }
}

__global__ void __launch_bounds__(256) peer_extract_sigmoid_half0_k(
    const float* __restrict__ kqv_full, const float* __restrict__ gate0, float* __restrict__ dst,
    int n_tok, int full_w, int half_w) {
    const long long total = static_cast<long long>(n_tok) * half_w;
    for (long long i = blockIdx.x * 256LL + threadIdx.x; i < total; i += static_cast<long long>(gridDim.x) * 256LL) {
        const long long t = i / half_w;
        const long long c = i - t * half_w;
        const float g = gate0[i];
        dst[i] = kqv_full[t * full_w + c] * __fdividef(1.f, 1.f + __expf(-g));
    }
}


// BF16 PCIe transport for pre-gate kqv/gate0 (-50% PCIe bytes with full FP32 exponent range: prevents FP16 overflow on pre-gate outliers!)
__global__ void __launch_bounds__(256) peer_extract_half_bf16_k(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n_tok, int full_w, int col_off, int half_w) {
    const long long total = static_cast<long long>(n_tok) * half_w;
    for (long long i = blockIdx.x * 256LL + threadIdx.x; i < total; i += static_cast<long long>(gridDim.x) * 256LL) {
        const long long t = i / half_w;
        const long long c = i - t * half_w;
        dst[i] = __float2bfloat16(src[t * full_w + col_off + c]);
    }
}

__global__ void __launch_bounds__(256) peer_sigmoid_strided_bf16_to_f16_k(
    const __nv_bfloat16* __restrict__ x_bf16, const float* __restrict__ g_full, __half* __restrict__ dst_f16,
    int n_tok, int full_w, int col_off, int half_w) {
    const long long total = static_cast<long long>(n_tok) * half_w;
    for (long long i = blockIdx.x * 256LL + threadIdx.x; i < total; i += static_cast<long long>(gridDim.x) * 256LL) {
        const long long t = i / half_w;
        const long long c = i - t * half_w;
        const float g = g_full[t * full_w + col_off + c];
        const float v = __bfloat162float(x_bf16[i]) * __fdividef(1.f, 1.f + __expf(-g));
        dst_f16[i] = __float2half(v);
    }
}

__global__ void __launch_bounds__(256) peer_extract_sigmoid_half0_bf16_k(
    const float* __restrict__ kqv_full, const __nv_bfloat16* __restrict__ gate0_h, float* __restrict__ dst,
    int n_tok, int full_w, int half_w) {
    const long long total = static_cast<long long>(n_tok) * half_w;
    for (long long i = blockIdx.x * 256LL + threadIdx.x; i < total; i += static_cast<long long>(gridDim.x) * 256LL) {
        const long long t = i / half_w;
        const long long c = i - t * half_w;
        const float g = __bfloat162float(gate0_h[i]);
        dst[i] = kqv_full[t * full_w + c] * __fdividef(1.f, 1.f + __expf(-g));
    }
}

/// GPU 0 fallback: Spin-wait shexp_mb.ready, optionally copy to shexp_copy, and add into out.
__global__ void __launch_bounds__(512) peer_shexp_receive_add_k(
    PeerSignalMailbox* m, float* __restrict__ out, float* __restrict__ shexp_copy,
    const float* __restrict__ shexp_mapped, int hidden) {
    __shared__ uint32_t failed;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t want = m->request;
        while (peer_ld_acq_sys(&m->ready) < want && !peer_ld_acq_sys(&m->error)) STRATA_PEER_NAP(32);
        failed = peer_ld_acq_sys(&m->error);
    }
    __syncthreads();
    if (failed) return;
    const int n4 = hidden >> 2;
    float4* __restrict__ o4 = reinterpret_cast<float4*>(out);
    float4* __restrict__ c4 = shexp_copy ? reinterpret_cast<float4*>(shexp_copy) : nullptr;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(shexp_mapped);
    for (int i = tid; i < n4; i += 512) {
        const float4 sv = s4[i];
        if (c4) c4[i] = sv;
        const float4 ov = o4[i];
        o4[i] = make_float4(__fadd_rn(ov.x, sv.x), __fadd_rn(ov.y, sv.y),
                            __fadd_rn(ov.z, sv.z), __fadd_rn(ov.w, sv.w));
    }
}

__global__ void __launch_bounds__(256) peer_add_inplace_k(float* __restrict__ dst, const float* __restrict__ src, long long n) {
    for (long long i = blockIdx.x * 256LL + threadIdx.x; i < n; i += static_cast<long long>(gridDim.x) * 256LL)
        dst[i] += src[i];
}

__global__ void __launch_bounds__(256) peer_scatter_2d_k(
    const float* __restrict__ src, float* __restrict__ dst, int rows, int src_cols, int dst_cols, int dst_col_off) {
    const long long total = static_cast<long long>(rows) * src_cols;
    for (long long i = blockIdx.x * 256LL + threadIdx.x; i < total; i += static_cast<long long>(gridDim.x) * 256LL) {
        const long long r = i / src_cols;
        const long long c = i - r * src_cols;
        dst[r * dst_cols + dst_col_off + c] = src[i];
    }
}

bool peer_async_sync_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PEER_ASYNC_SYNC");
        return !v || std::atoi(v) != 0;
    }();
    return on;
}

__global__ void peer_repeat_q8_k(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                 int row_u32, int top_k, int n_tok) {
    const int total = n_tok * top_k * row_u32;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const int g = i / row_u32;
        const int off = i - g * row_u32;
        const int t = g / top_k;
        dst[i] = src[t * row_u32 + off];
    }
}

unsigned grid_256(long long n) {
    const long long g = (n + 255) / 256;
    return static_cast<unsigned>(g < 1 ? 1 : (g > 65535 ? 65535 : g));
}

}  // namespace

struct PeerExpertTier::Impl {
    int peer_dev = -1;
    int primary_dev = 0;
    int n_blocks = 0;
    int n_embd = 0;
    int n_expert = 0;
    int top_k = 0;
    int expert_dim = 0;
    int expert_ff = 0;
    float swiglu_clamp = 0.f;

    struct LayerSlot {
        int block = -1;
        int gate_type = 0, up_type = 0, down_type = 0;
        std::size_t gate_per = 0, up_per = 0, down_per = 0;
        uint64_t gate_off = 0, up_off = 0, down_off = 0;
        std::size_t slot_bytes = 0;
        void* d_gate = nullptr;
        void* d_up = nullptr;
        void* d_down = nullptr;

        PeerDecodeMailbox* h_mailbox = nullptr;
        float* h_in = nullptr;
        float* h_out = nullptr;
        PeerDecodeMailbox* d1_mailbox = nullptr;
        float* d1_in = nullptr;
        float* d1_out = nullptr;
        uint32_t served = 0;

        cudaGraphExec_t decode_graph = nullptr;
        bool decode_warmed = false;
        PeerLayerHandle handle{};
    };

    struct AttnBlockSlot {
        int block = -1;
        int attn_width = 0;
        int half0 = 0;  ///< GPU 0 columns (9/16 = 56.25% to hide PCIe latency)
        int half1 = 0;  ///< GPU 1 columns (7/16 = 43.75%)
        int gate_type = 0;
        int wo_type = 0;
        void* d1_gate = nullptr;
        void* d1_wo1 = nullptr;
        void* d0_wo0 = nullptr;

        PeerSignalMailbox* h_gate_mb = nullptr;
        PeerSignalMailbox* d0_gate_mb = nullptr;
        PeerSignalMailbox* d1_gate_mb = nullptr;
        void* h_gate_in = nullptr;
        void* d0_gate_in = nullptr;
        void* d1_gate_in = nullptr;
        float* h_gate_out0 = nullptr;
        float* d0_gate_out0 = nullptr;
        float* d1_gate_out0 = nullptr;

        PeerSignalMailbox* h_wo_mb = nullptr;
        PeerSignalMailbox* d0_wo_mb = nullptr;
        PeerSignalMailbox* d1_wo_mb = nullptr;
        float* h_wo_in = nullptr;
        float* d0_wo_in = nullptr;
        float* d1_wo_in = nullptr;
        float* h_wo_out = nullptr;
        float* d0_wo_out = nullptr;
        float* d1_wo_out = nullptr;
    };

    struct ShexpSlot {
        int block = -1;
        int gate_type = 0, up_type = 0, down_type = 0;
        void* d1_gate = nullptr;
        void* d1_up = nullptr;
        void* d1_down = nullptr;

        PeerSignalMailbox* h_mb = nullptr;
        PeerSignalMailbox* d0_mb = nullptr;
        PeerSignalMailbox* d1_mb = nullptr;
        void* h_in = nullptr;
        void* d0_in = nullptr;
        void* d1_in = nullptr;
        float* h_out = nullptr;
        float* d0_out = nullptr;
        float* d1_out = nullptr;

        PeerShexpHandle handle{};
    };

    // Weight arenas
    void* d_weight_arena = nullptr;
    std::size_t weight_arena_bytes = 0;
    void* d1_dense_arena = nullptr;
    std::size_t d1_dense_bytes = 0;
    void* d0_dense_arena = nullptr;
    std::size_t d0_dense_bytes = 0;

    // LM Head 50/50 split state
    bool lm_tp_active = false;
    // Task 20: Dual-Blackwell fused AllReduce channel (opt-in STRATA_HY4_FLASH_SM120_ALLREDUCE=1)
    own::Sm120AllReduce sm120_ar;
    bool sm120_ar_active = false;
    int vocab = 0;
    int vocab0 = 0;
    int vocab1 = 0;
    uint16_t* d0_ow0 = nullptr;
    uint16_t* d1_ow1 = nullptr;
    PeerSignalMailbox* h_lm_mb = nullptr;
    PeerSignalMailbox* d0_lm_mb = nullptr;
    PeerSignalMailbox* d1_lm_mb = nullptr;
    float* h_lm_in = nullptr;
    float* d0_lm_in = nullptr;
    float* d1_lm_in = nullptr;
    float* h_lm_out = nullptr;
    float* d0_lm_out = nullptr;
    float* d1_lm_out = nullptr;
    float* d1_lm_reduced = nullptr;
    float* d1_lm_out_dev = nullptr;
    uint32_t* d1_lm_served = nullptr;
    cudaGraphExec_t lm_head_graph = nullptr;
    bool lm_graph_warmed = false;
    uint32_t lm_served = 0;
    // Multi-row LM prefill scratch (allocated lazily)
    static constexpr int kLmPfBatch = 16;
    float* h_pf_lm_in = nullptr;
    float* h_pf_lm_out = nullptr;
    float* d1_pf_lm_in = nullptr;
    float* d1_pf_lm_out = nullptr;
    float* d0_pf_lm_tmp0 = nullptr;
    float* d0_pf_lm_tmp1 = nullptr;

    // Attn Gate + WO TP state
    bool attn_tp_active = false;
    int max_attn_width = 0;
    std::size_t cur_q8_bytes = 0;
    std::vector<AttnBlockSlot> attn_blocks;
    void* d1_q8_cur = nullptr;
    float* d1_gate_buf = nullptr;
    void* d1_q8_wo = nullptr;
    float* d1_wo_out_dev = nullptr;
    uint32_t* d_gate_served = nullptr;
    uint32_t* d_wo_served = nullptr;

    // Peer DenseGemm + prefill scratch for attn_gate / wo1
    std::unique_ptr<pgemm::DenseGemm> d1_dense_gemm;
    void* d1_dg_wscratch = nullptr;
    void* d1_dg_workspace = nullptr;
    int pf_attn_cap_tok = 0;
    float* h_pf_reduced = nullptr;
    float* h_pf_gate0 = nullptr;
    float* h_pf_wo_in = nullptr;
    float* h_pf_wo_out = nullptr;
    uint16_t* d0_pf_f16 = nullptr;
    void* d0_pf_gate0 = nullptr;
    void* d0_pf_wo_in_tmp = nullptr;
    float* d0_pf_wo_out = nullptr;
    cudaStream_t d0_attn_dma_stream = nullptr;
    cudaStream_t d0_moe_dma_stream = nullptr;
    cudaEvent_t d0_attn_f16_ready = nullptr;
    cudaEvent_t d0_gate0_ready = nullptr;
    cudaEvent_t d0_wo_in_ready = nullptr;
    cudaEvent_t d0_wo_out_ready = nullptr;
    cudaEvent_t d0_moe_in_ready[2] = {nullptr, nullptr};
    cudaEvent_t d0_moe_out_ready[2] = {nullptr, nullptr};
    float* d1_pf_reduced = nullptr;
    uint16_t* d1_pf_f16 = nullptr;
    void* d1_pf_q8 = nullptr;
    float* d1_pf_gate = nullptr;
    float* d1_pf_gate0 = nullptr;
    float* d1_pf_wo_in = nullptr;
    float* d1_pf_wo_out = nullptr;
    cudaEvent_t pf_gate_done = nullptr;
    cudaEvent_t pf_wo_done = nullptr;
    cudaEvent_t pf_lm_done = nullptr;

    cudaStream_t decode_stream = nullptr;
    cudaStream_t prefill_stream = nullptr;
    cudaStream_t moe_prefill_stream = nullptr;
    cudaEvent_t prefill_done[2] = {nullptr, nullptr};
    cudaEvent_t primary_d2h_done[2] = {nullptr, nullptr};
    int pf_ev_slot = 0;
    int pf_last_done_slot = 0;
    bool pf_ever_ran = false;
    cudaEvent_t primary_attn_d2h_done = nullptr;
    cudaEvent_t primary_wo_d2h_done = nullptr;
    cudaEvent_t primary_lm_d2h_done = nullptr;

    // Peer GPU MoE decode scratch
    int32_t* d_dec_ids = nullptr;
    float* d_dec_rw = nullptr;
    float* d_dec_in = nullptr;
    void* d_dec_q8_in = nullptr;
    float* d_dec_gate = nullptr;
    float* d_dec_up = nullptr;
    void* d_dec_q8_ff = nullptr;
    float* d_dec_parts = nullptr;
    float* d_dec_latent = nullptr;
    uint32_t* d_dec_served = nullptr;
    void* d_dec_arena = nullptr;
    cudaGraphExec_t token_decode_graph = nullptr;
    bool token_decode_warmed = false;
    uint32_t token_served = 0;

    // Peer GPU MoE prefill scratch
    int prefill_cap_tok = 0;
    float* h_pf_in = nullptr;
    int32_t* h_pf_ids = nullptr;
    float* h_pf_rw = nullptr;
    float* h_pf_latent = nullptr;
    float* d_pf_in = nullptr;
    int32_t* d_pf_ids = nullptr;
    float* d_pf_rw = nullptr;
    float* d_pf_latent = nullptr;
    void* d_pf_mmq_scratch = nullptr;
    std::size_t d_pf_mmq_bytes = 0;
    bool d_pf_mmq_borrowed = false;
    float* d_pf_parts = nullptr;
    std::size_t d_pf_parts_bytes = 0;
    int d_pf_row_cap = 0;

    // Wave 10 Stage 10B+10C: Borrowed tail layer slots (layers[N-3], layers[N-2] streaming; layers[N-1] MMQ scratch)
    bool borrowed_scratch_active = false;
    bool borrowed_dirty[3] = {false, false, false};  // [0]=N-3, [1]=N-2, [2]=N-1
    bool borrowed_prefill_held = false;
    cudaStream_t stream_copy_stream = nullptr;
    cudaEvent_t stream_ready_ev[2] = {nullptr, nullptr};
    cudaEvent_t stream_slot_done_ev[2] = {nullptr, nullptr};
    bool stream_slot_done_rec[2] = {false, false};
    void* h_stream_pin[2] = {nullptr, nullptr};
    cudaEvent_t stream_pin_ev[2] = {nullptr, nullptr};
    static constexpr std::size_t kStreamPinChunk = 16u << 20;
    std::thread stream_thread;
    int stream_thread_slot = -1;  // 0, 1 for prefetch; 2 for restore; -1 idle
    std::atomic<bool> stream_ok{true};
    std::atomic<bool> restore_ok{true};
    ExpertGroup stream_grp[2]{};
    int stream_types[2][3] = {};
    int stream_block[2] = {-1, -1};
    bool restore_in_flight = false;
    bool restore_failed = false;
    std::mutex stream_mtx;

    // Persistent GPU 1 MoE submission thread: keeps latent_moe_experts_mmq's 4-byte max_rows readback
    // off the main CPU thread so GPU 0 stays 100% fed with zero main-thread cudaStreamSynchronize!
    struct MoeSubmitJob {
        ExpertGroup grp{};
        int gate_type = 0, up_type = 0, down_type = 0;
        int track_slot_idx = -1;
        bool wait_stream_ready = false;
        int n_tok = 0;
        int evi = 0;
    };
    std::mutex moe_mtx;
    std::condition_variable moe_cv;
    std::thread moe_thread;
    bool moe_stop = false;
    bool moe_job_pending = false;
    MoeSubmitJob moe_job{};
    bool moe_slot_ready[2] = {true, true};
    bool moe_slot_ok[2] = {true, true};

    void ensure_moe_thread() {
        if (moe_thread.joinable()) return;
        moe_stop = false;
        moe_thread = std::thread([this]() { moe_submit_loop(); });
    }

    void stop_moe_thread() {
        if (!moe_thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(moe_mtx);
            moe_stop = true;
        }
        moe_cv.notify_all();
        moe_thread.join();
    }

    void wait_moe_submit_all() {
        std::unique_lock<std::mutex> lk(moe_mtx);
        moe_cv.wait(lk, [&]() { return !moe_job_pending && moe_slot_ready[0] && moe_slot_ready[1]; });
    }

    void moe_submit_loop() {
        cudaSetDevice(peer_dev);
        for (;;) {
            MoeSubmitJob j{};
            {
                std::unique_lock<std::mutex> lk(moe_mtx);
                moe_cv.wait(lk, [&]() { return moe_stop || moe_job_pending; });
                if (moe_stop && !moe_job_pending) return;
                j = moe_job;
                moe_job_pending = false;
            }
            bool ok = true;
            if (j.wait_stream_ready && j.track_slot_idx >= 0 && j.track_slot_idx < 2) {
                std::lock_guard<std::mutex> slk(stream_mtx);
                if (stream_thread_slot == j.track_slot_idx) {
                    if (stream_thread.joinable()) stream_thread.join();
                    stream_thread_slot = -1;
                }
                if (!stream_ok.load(std::memory_order_acquire)) ok = false;
            }
            if (ok) {
                ok = execute_moe_on_peer_dev(j.grp, j.gate_type, j.up_type, j.down_type,
                                             j.track_slot_idx, j.wait_stream_ready, j.n_tok, j.evi);
            }
            {
                std::lock_guard<std::mutex> lk(moe_mtx);
                moe_slot_ok[j.evi] = ok;
                moe_slot_ready[j.evi] = true;
                if (ok) {
                    pf_last_done_slot = j.evi;
                    pf_ever_ran = true;
                }
            }
            moe_cv.notify_all();
        }
    }

    bool ensure_stream_hw() {
        if (stream_copy_stream && stream_ready_ev[0] && h_stream_pin[0]) return true;
        for (int i = 0; i < 2; ++i) {
            if (!h_stream_pin[i] && cudaHostAlloc(&h_stream_pin[i], kStreamPinChunk, cudaHostAllocPortable) != cudaSuccess)
                return false;
        }
        ScopedDev dg(peer_dev);
        if (!stream_copy_stream && cudaStreamCreateWithFlags(&stream_copy_stream, cudaStreamNonBlocking) != cudaSuccess)
            return false;
        for (int i = 0; i < 2; ++i) {
            if (!stream_ready_ev[i] && cudaEventCreateWithFlags(&stream_ready_ev[i], cudaEventDisableTiming) != cudaSuccess)
                return false;
            if (!stream_slot_done_ev[i] && cudaEventCreateWithFlags(&stream_slot_done_ev[i], cudaEventDisableTiming) != cudaSuccess)
                return false;
            if (!stream_pin_ev[i] && cudaEventCreateWithFlags(&stream_pin_ev[i], cudaEventDisableTiming) != cudaSuccess)
                return false;
        }
        return true;
    }

    void join_stream_thread() {
        std::lock_guard<std::mutex> slk(stream_mtx);
        if (stream_thread.joinable()) stream_thread.join();
        stream_thread_slot = -1;
    }

    bool copy_host_blob_to_peer(void* dst, uint64_t off, std::size_t bytes,
                                const PeerExpertTier::BorrowedHostSource& src,
                                int& bi, bool in_fl[2]) {
        const void* ptr = src.map_at ? src.map_at(off, bytes) : nullptr;
        auto* db = static_cast<char*>(dst);
        if (ptr && src.is_pinned && src.copy_pinned_async && src.is_pinned(ptr, bytes)) {
            const auto* sb = static_cast<const char*>(ptr);
            for (std::size_t pos = 0; pos < bytes; pos += kStreamPinChunk) {
                const std::size_t take_b = std::min(kStreamPinChunk, bytes - pos);
                if (src.copy_pinned_async(db + pos, sb + pos, take_b, stream_copy_stream) != 0 ||
                    cudaEventRecord(stream_pin_ev[0], stream_copy_stream) != cudaSuccess ||
                    cudaEventSynchronize(stream_pin_ev[0]) != cudaSuccess) {
                    return false;
                }
            }
            return true;
        }
        for (std::size_t pos = 0; pos < bytes; pos += kStreamPinChunk) {
            const std::size_t take_b = std::min(kStreamPinChunk, bytes - pos);
            if (ptr) {
                const auto* sb = static_cast<const char*>(ptr) + pos;
                if (take_b >= (4u << 20)) {
                    constexpr int kParts = 4;
                    std::thread ts[kParts];
                    for (int t = 0; t < kParts; ++t) {
                        const std::size_t lo = take_b * static_cast<std::size_t>(t) / kParts;
                        const std::size_t hi = take_b * static_cast<std::size_t>(t + 1) / kParts;
                        ts[t] = std::thread([=, dst_p = static_cast<char*>(h_stream_pin[0])]() {
                            if (hi > lo) std::memcpy(dst_p + lo, sb + lo, hi - lo);
                        });
                    }
                    for (int t = 0; t < kParts; ++t) ts[t].join();
                } else {
                    std::memcpy(h_stream_pin[0], sb, take_b);
                }
            } else if (!src.pread_at || !pread_parallel_fn(src.pread_at, h_stream_pin[0], take_b, off + pos)) {
                return false;
            }
            if (cudaMemcpyAsync(db + pos, h_stream_pin[0], take_b, cudaMemcpyHostToDevice, stream_copy_stream) != cudaSuccess ||
                cudaEventRecord(stream_pin_ev[0], stream_copy_stream) != cudaSuccess ||
                cudaEventSynchronize(stream_pin_ev[0]) != cudaSuccess) {
                return false;
            }
        }
        (void)bi; (void)in_fl;
        return true;
    }

    bool wait_restore_impl() {
        if (!restore_in_flight) {
            return !restore_failed && !(borrowed_dirty[0] || borrowed_dirty[1] || borrowed_dirty[2]);
        }
        join_stream_thread();
        bool ok = restore_ok.load(std::memory_order_acquire);
        if (ok && stream_copy_stream) {
            ScopedDev dg(peer_dev);
            if (cudaStreamSynchronize(stream_copy_stream) != cudaSuccess) ok = false;
        }
        restore_in_flight = false;
        if (ok) {
            borrowed_dirty[0] = borrowed_dirty[1] = borrowed_dirty[2] = false;
            restore_failed = false;
            stream_ok.store(true, std::memory_order_release);
            if (borrowed_prefill_held) {
                borrowed_prefill_held = false;
                leave_prefill();
            }
            return true;
        }
        // Preserve dirty flags and keep the peer decode worker paused until a retry succeeds.
        restore_failed = true;
        return false;
    }

    std::vector<LayerSlot> layers;
    std::vector<ShexpSlot> shexp_slots;
    std::vector<int> block_to_slot;
    std::vector<int> block_to_shexp;
    bool shexp_tp_active = false;
    uint32_t* d_shexp_served = nullptr;

    std::atomic<bool> stop_flag{false};
    std::atomic<int> prefill_busy_cnt{0};
    void enter_prefill() noexcept { prefill_busy_cnt.fetch_add(1, std::memory_order_acq_rel); }
    void leave_prefill() noexcept {
        int prev = prefill_busy_cnt.fetch_sub(1, std::memory_order_acq_rel);
        if (prev <= 0) prefill_busy_cnt.store(0, std::memory_order_release);
    }
    std::atomic<bool> decode_dirty{false};
    std::thread worker;

    std::atomic<uint64_t> decode_calls{0};
    std::atomic<uint64_t> decode_us{0};
    uint64_t prefill_calls = 0;
    uint64_t prefill_tokens = 0;
    double prefill_ms = 0.0;
    std::chrono::steady_clock::time_point pf_t0{};

    void sync_decode_if_dirty() {
        if (decode_dirty.exchange(false, std::memory_order_acq_rel)) {
            ScopedDev dg(peer_dev);
            cudaStreamSynchronize(decode_stream);
        }
    }

    bool ensure_prefill_buffers(int n_tok) {
        if (n_tok <= prefill_cap_tok) return true;
        const int cap = std::max(n_tok, 1024);
        const std::size_t in_b = static_cast<std::size_t>(cap) * expert_dim * sizeof(float);
        const std::size_t id_b = static_cast<std::size_t>(cap) * top_k * sizeof(int32_t);
        const std::size_t rw_b = static_cast<std::size_t>(cap) * top_k * sizeof(float);
        const std::size_t full_mmq_b = latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, n_expert, top_k, cap, 0);

        auto free_all = [&]() {
            wait_moe_submit_all();
            if (prefill_cap_tok > 0) {
                cudaDeviceSynchronize();
                ScopedDev dg_sync(peer_dev);
                if (prefill_stream) cudaStreamSynchronize(prefill_stream);
                if (moe_prefill_stream) cudaStreamSynchronize(moe_prefill_stream);
            }
            if (h_pf_in) { cudaFreeHost(h_pf_in); h_pf_in = nullptr; }
            if (h_pf_ids) { cudaFreeHost(h_pf_ids); h_pf_ids = nullptr; }
            if (h_pf_rw) { cudaFreeHost(h_pf_rw); h_pf_rw = nullptr; }
            if (h_pf_latent) { cudaFreeHost(h_pf_latent); h_pf_latent = nullptr; }
            ScopedDev dg(peer_dev);
            if (d_pf_in) { cudaFree(d_pf_in); d_pf_in = nullptr; }
            if (d_pf_ids) { cudaFree(d_pf_ids); d_pf_ids = nullptr; }
            if (d_pf_rw) { cudaFree(d_pf_rw); d_pf_rw = nullptr; }
            if (d_pf_latent) { cudaFree(d_pf_latent); d_pf_latent = nullptr; }
            if (d_pf_mmq_scratch) {
                if (!d_pf_mmq_borrowed) cudaFree(d_pf_mmq_scratch);
                d_pf_mmq_scratch = nullptr;
                d_pf_mmq_borrowed = false;
            }
            if (d_pf_parts) { cudaFree(d_pf_parts); d_pf_parts = nullptr; }
            if (d1_pf_aliased_mmq) {
                d1_pf_reduced = nullptr; d1_pf_f16 = nullptr; d1_pf_q8 = nullptr;
                d1_pf_gate = nullptr; d1_pf_gate0 = nullptr; d1_pf_wo_in = nullptr; d1_pf_wo_out = nullptr;
                d1_pf_aliased_mmq = false;
                pf_attn_cap_tok = 0;
            }
            d_pf_mmq_bytes = 0;
            d_pf_parts_bytes = 0;
            d_pf_row_cap = 0;
            prefill_cap_tok = 0;
        };
        free_all();

        const unsigned hflags = cudaHostAllocPortable;
        if (cudaHostAlloc(&h_pf_in, in_b, hflags) != cudaSuccess ||
            cudaHostAlloc(&h_pf_ids, id_b, hflags) != cudaSuccess ||
            cudaHostAlloc(&h_pf_rw, rw_b, hflags) != cudaSuccess ||
            cudaHostAlloc(&h_pf_latent, in_b, hflags) != cudaSuccess) {
            free_all();
            return false;
        }
        {
            ScopedDev dg(peer_dev);
            if (cudaMalloc(&d_pf_in, in_b) != cudaSuccess ||
                cudaMalloc(&d_pf_ids, id_b) != cudaSuccess ||
                cudaMalloc(&d_pf_rw, rw_b) != cudaSuccess ||
                cudaMalloc(&d_pf_latent, in_b) != cudaSuccess) {
                free_all();
                return false;
            }
            std::size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            constexpr std::size_t kHeadroom = 128u << 20;
            if (borrowed_scratch_active && layers.size() >= 4 && layers.back().slot_bytes >= full_mmq_b) {
                d_pf_mmq_scratch = layers.back().d_gate;
                d_pf_mmq_bytes = layers.back().slot_bytes;
                d_pf_mmq_borrowed = true;
                d_pf_row_cap = 0;
                std::fprintf(stderr, "HY4_FLASH_PEER_SUPER_MOE cap=%d borrowed-slot(L%d) full-pass packed=%zuMiB slot=%zuMiB free_after=%zuMiB\n",
                             cap, layers.back().block, full_mmq_b >> 20, layers.back().slot_bytes >> 20, free_b >> 20);
            } else if (cap <= 1024 || (full_mmq_b + kHeadroom <= free_b)) {
                if (full_mmq_b > 0 && cudaMalloc(&d_pf_mmq_scratch, full_mmq_b) != cudaSuccess) {
                    free_all();
                    return false;
                }
                d_pf_mmq_bytes = full_mmq_b;
                d_pf_row_cap = 0;
                if (cap > 1024)
                    std::fprintf(stderr, "HY4_FLASH_PEER_SUPER_MOE cap=%d full-pass packed=%zuMiB free_before=%zuMiB\n",
                                 cap, full_mmq_b >> 20, free_b >> 20);
            } else {
                const std::size_t parts_b = static_cast<std::size_t>(cap) * top_k * expert_dim * sizeof(float);
                int chosen_rc = 0;
                std::size_t chosen_mmq = 0;
                if (free_b > parts_b + kHeadroom) {
                    const std::size_t avail = free_b - parts_b - kHeadroom;
                    for (int rc : {32768, 24000, 22000, 20000, 18000, 16384, 12288, 8192}) {
                        const std::size_t mb = latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, n_expert, top_k, cap, rc);
                        if (mb <= avail) { chosen_rc = rc; chosen_mmq = mb; break; }
                    }
                }
                if (chosen_rc > 0 &&
                    cudaMalloc(&d_pf_parts, parts_b) == cudaSuccess &&
                    cudaMalloc(&d_pf_mmq_scratch, chosen_mmq) == cudaSuccess) {
                    d_pf_parts_bytes = parts_b;
                    d_pf_mmq_bytes = chosen_mmq;
                    d_pf_row_cap = chosen_rc;
                    std::fprintf(stderr, "HY4_FLASH_PEER_SUPER_MOE cap=%d sliced row_cap=%d parts=%zuMiB packed=%zuMiB free_before=%zuMiB\n",
                                 cap, chosen_rc, parts_b >> 20, chosen_mmq >> 20, free_b >> 20);
                } else {
                    cudaGetLastError();
                    if (d_pf_parts) { cudaFree(d_pf_parts); d_pf_parts = nullptr; }
                    const std::size_t mmq_1k = latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, n_expert, top_k, 1024, 0);
                    if (mmq_1k > 0 && cudaMalloc(&d_pf_mmq_scratch, mmq_1k) != cudaSuccess) {
                        free_all();
                        return false;
                    }
                    d_pf_mmq_bytes = mmq_1k;
                    d_pf_row_cap = -1;
                    std::fprintf(stderr, "HY4_FLASH_PEER_SUPER_MOE cap=%d fallback 1k-chunked (free=%zuMiB)\n",
                                 cap, free_b >> 20);
                }
            }
        }
        prefill_cap_tok = cap;
        return true;
    }

    bool d1_pf_aliased_mmq = false;

    bool ensure_attn_prefill_buffers(int n_tok) {
        if (n_tok <= pf_attn_cap_tok && (!d1_pf_aliased_mmq || d_pf_mmq_scratch != nullptr)) return true;
        const int cap = std::max(n_tok, 1024);
        const int max_half0 = ((max_attn_width & 511) == 0) ? ((max_attn_width * 9) / 16) : (max_attn_width / 2);
        const int max_half1 = max_attn_width - max_half0;
        const std::size_t red_b = static_cast<std::size_t>(cap) * n_embd * sizeof(float);
        const std::size_t gfull_b = static_cast<std::size_t>(cap) * max_attn_width * sizeof(float);
        const std::size_t half0_b = static_cast<std::size_t>(cap) * max_half0 * sizeof(float);
        const std::size_t half1_b = static_cast<std::size_t>(cap) * max_half1 * sizeof(float);
        const std::size_t f16_b = static_cast<std::size_t>(cap) * std::max(n_embd, max_half1) * sizeof(uint16_t);
        const std::size_t q8_b = own::act_size(std::max(n_embd, max_half1), cap);

        auto free_all = [&]() {
            if (pf_attn_cap_tok > 0) {
                cudaDeviceSynchronize();
                ScopedDev dg_sync(peer_dev);
                if (prefill_stream) cudaStreamSynchronize(prefill_stream);
            }
            if (d0_attn_dma_stream) cudaStreamSynchronize(d0_attn_dma_stream);
            if (d0_pf_f16) { cudaFree(d0_pf_f16); d0_pf_f16 = nullptr; }
            if (d0_pf_gate0) { cudaFree(d0_pf_gate0); d0_pf_gate0 = nullptr; }
            if (d0_pf_wo_in_tmp) { cudaFree(d0_pf_wo_in_tmp); d0_pf_wo_in_tmp = nullptr; }
            if (d0_pf_wo_out) { cudaFree(d0_pf_wo_out); d0_pf_wo_out = nullptr; }
            if (h_pf_reduced) { cudaFreeHost(h_pf_reduced); h_pf_reduced = nullptr; }
            if (h_pf_gate0) { cudaFreeHost(h_pf_gate0); h_pf_gate0 = nullptr; }
            if (h_pf_wo_in) { cudaFreeHost(h_pf_wo_in); h_pf_wo_in = nullptr; }
            if (h_pf_wo_out) { cudaFreeHost(h_pf_wo_out); h_pf_wo_out = nullptr; }
            if (!d1_pf_aliased_mmq) {
                ScopedDev dg(peer_dev);
                if (d1_pf_reduced) { cudaFree(d1_pf_reduced); }
                if (d1_pf_f16) { cudaFree(d1_pf_f16); }
                if (d1_pf_q8) { cudaFree(d1_pf_q8); }
                if (d1_pf_gate) { cudaFree(d1_pf_gate); }
                if (d1_pf_gate0) { cudaFree(d1_pf_gate0); }
                if (d1_pf_wo_in) { cudaFree(d1_pf_wo_in); }
                if (d1_pf_wo_out) { cudaFree(d1_pf_wo_out); }
            }
            d1_pf_reduced = nullptr; d1_pf_f16 = nullptr; d1_pf_q8 = nullptr;
            d1_pf_gate = nullptr; d1_pf_gate0 = nullptr; d1_pf_wo_in = nullptr; d1_pf_wo_out = nullptr;
            d1_pf_aliased_mmq = false;
            pf_attn_cap_tok = 0;
        };
        free_all();

        const std::size_t d0_f16_b = static_cast<std::size_t>(cap) * n_embd * sizeof(uint16_t);
        const std::size_t d0_g0_b = static_cast<std::size_t>(cap) * max_half0 * sizeof(uint16_t);
        const std::size_t d0_wi_b = static_cast<std::size_t>(cap) * max_half1 * sizeof(uint16_t);
        const unsigned hflags = cudaHostAllocPortable;
        // Optional GPU 0 async DMA overlap buffers (~38 MiB total); degrade cleanly to st0 if tight.
        if (cudaMalloc(&d0_pf_gate0, d0_g0_b) != cudaSuccess ||
            cudaMalloc(&d0_pf_wo_in_tmp, d0_wi_b) != cudaSuccess ||
            cudaMalloc(&d0_pf_wo_out, red_b) != cudaSuccess) {
            cudaGetLastError();
            if (d0_pf_gate0) { cudaFree(d0_pf_gate0); d0_pf_gate0 = nullptr; }
            if (d0_pf_wo_in_tmp) { cudaFree(d0_pf_wo_in_tmp); d0_pf_wo_in_tmp = nullptr; }
            if (d0_pf_wo_out) { cudaFree(d0_pf_wo_out); d0_pf_wo_out = nullptr; }
        }
        if (cudaMalloc(&d0_pf_f16, d0_f16_b) != cudaSuccess ||
            cudaHostAlloc(&h_pf_reduced, red_b, hflags) != cudaSuccess ||
            cudaHostAlloc(&h_pf_gate0, half0_b, hflags) != cudaSuccess ||
            cudaHostAlloc(&h_pf_wo_in, half1_b, hflags) != cudaSuccess ||
            cudaHostAlloc(&h_pf_wo_out, red_b, hflags) != cudaSuccess) {
            free_all();
            return false;
        }
        // Allocate dedicated non-aliased d1_pf_* when GPU 1 has room so attn_gate/wo and MoE overlap concurrently!
        const std::size_t need_dev = align256(red_b) + align256(f16_b) + align256(q8_b) + align256(gfull_b) +
                                     align256(half0_b) + align256(half1_b) + align256(red_b);
        {
            ScopedDev dg(peer_dev);
            std::size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const bool want_separate = (free_b > need_dev + (128u << 20));
            bool sep_ok = false;
            if (want_separate) {
                sep_ok = (cudaMalloc(&d1_pf_reduced, red_b) == cudaSuccess &&
                          cudaMalloc(&d1_pf_f16, f16_b) == cudaSuccess &&
                          cudaMalloc(&d1_pf_q8, q8_b) == cudaSuccess &&
                          cudaMalloc(&d1_pf_gate, gfull_b) == cudaSuccess &&
                          cudaMalloc(&d1_pf_gate0, half0_b) == cudaSuccess &&
                          cudaMalloc(&d1_pf_wo_in, half1_b) == cudaSuccess &&
                          cudaMalloc(&d1_pf_wo_out, red_b) == cudaSuccess);
                if (!sep_ok) {
                    cudaGetLastError();
                    if (d1_pf_reduced) { cudaFree(d1_pf_reduced); d1_pf_reduced = nullptr; }
                    if (d1_pf_f16) { cudaFree(d1_pf_f16); d1_pf_f16 = nullptr; }
                    if (d1_pf_q8) { cudaFree(d1_pf_q8); d1_pf_q8 = nullptr; }
                    if (d1_pf_gate) { cudaFree(d1_pf_gate); d1_pf_gate = nullptr; }
                    if (d1_pf_gate0) { cudaFree(d1_pf_gate0); d1_pf_gate0 = nullptr; }
                    if (d1_pf_wo_in) { cudaFree(d1_pf_wo_in); d1_pf_wo_in = nullptr; }
                    if (d1_pf_wo_out) { cudaFree(d1_pf_wo_out); d1_pf_wo_out = nullptr; }
                }
            }
            if (!sep_ok) {
                if (ensure_prefill_buffers(cap) && d_pf_mmq_scratch != nullptr && d_pf_mmq_bytes >= need_dev) {
                    char* base = static_cast<char*>(d_pf_mmq_scratch);
                    std::size_t off = 0;
                    auto carve = [&](std::size_t sz) -> void* { void* p = base + off; off += align256(sz); return p; };
                    d1_pf_reduced = static_cast<float*>(carve(red_b));
                    d1_pf_f16 = static_cast<uint16_t*>(carve(f16_b));
                    d1_pf_q8 = carve(q8_b);
                    d1_pf_gate = static_cast<float*>(carve(gfull_b));
                    d1_pf_gate0 = static_cast<float*>(carve(half0_b));
                    d1_pf_wo_in = static_cast<float*>(carve(half1_b));
                    d1_pf_wo_out = static_cast<float*>(carve(red_b));
                    d1_pf_aliased_mmq = true;
                } else {
                    free_all();
                    return false;
                }
            }
            if (!d1_dense_gemm) {
                constexpr std::int64_t kWScratchElems = 24LL * 1024 * 1024;  // 48 MiB fp16
                constexpr std::size_t kWsBytes = 32u << 20;
                if (cudaMalloc(&d1_dg_wscratch, kWScratchElems * sizeof(uint16_t)) == cudaSuccess &&
                    cudaMalloc(&d1_dg_workspace, kWsBytes) == cudaSuccess) {
                    auto dg_ptr = std::make_unique<pgemm::DenseGemm>();
                    std::string derr;
                    if (dg_ptr->init_external(prefill_stream, d1_dg_wscratch, kWScratchElems,
                                              d1_dg_workspace, kWsBytes, derr)) {
                        d1_dense_gemm = std::move(dg_ptr);
                    } else {
                        cudaFree(d1_dg_wscratch); d1_dg_wscratch = nullptr;
                        cudaFree(d1_dg_workspace); d1_dg_workspace = nullptr;
                    }
                } else {
                    cudaGetLastError();
                    if (d1_dg_wscratch) { cudaFree(d1_dg_wscratch); d1_dg_wscratch = nullptr; }
                    if (d1_dg_workspace) { cudaFree(d1_dg_workspace); d1_dg_workspace = nullptr; }
                }
            }
        }
        pf_attn_cap_tok = cap;
        return true;
    }

    bool ensure_lm_prefill_buffers(bool multi_row) {
        if (h_pf_lm_in != nullptr && h_pf_lm_out != nullptr &&
            d1_pf_lm_in != nullptr && d1_pf_lm_out != nullptr &&
            (!multi_row || (d0_pf_lm_tmp0 != nullptr && d0_pf_lm_tmp1 != nullptr))) {
            return true;
        }
        const std::size_t in_b = static_cast<std::size_t>(kLmPfBatch) * n_embd * sizeof(float);
        const std::size_t out1_b = static_cast<std::size_t>(kLmPfBatch) * vocab1 * sizeof(float);
        const std::size_t out0_b = static_cast<std::size_t>(kLmPfBatch) * vocab0 * sizeof(float);
        auto cleanup_partial = [&]() {
            if (h_pf_lm_in) { cudaFreeHost(h_pf_lm_in); h_pf_lm_in = nullptr; }
            if (h_pf_lm_out) { cudaFreeHost(h_pf_lm_out); h_pf_lm_out = nullptr; }
            {
                ScopedDev dg(peer_dev);
                if (d1_pf_lm_in) { cudaFree(d1_pf_lm_in); d1_pf_lm_in = nullptr; }
                if (d1_pf_lm_out) { cudaFree(d1_pf_lm_out); d1_pf_lm_out = nullptr; }
            }
            {
                ScopedDev dg0(primary_dev);
                if (d0_pf_lm_tmp0) { cudaFree(d0_pf_lm_tmp0); d0_pf_lm_tmp0 = nullptr; }
                if (d0_pf_lm_tmp1) { cudaFree(d0_pf_lm_tmp1); d0_pf_lm_tmp1 = nullptr; }
            }
            (void) cudaGetLastError();
        };
        if (!h_pf_lm_in || !h_pf_lm_out || !d1_pf_lm_in || !d1_pf_lm_out) {
            if ((!h_pf_lm_in && cudaHostAlloc(&h_pf_lm_in, in_b, cudaHostAllocPortable) != cudaSuccess) ||
                (!h_pf_lm_out && cudaHostAlloc(&h_pf_lm_out, out1_b, cudaHostAllocPortable) != cudaSuccess)) {
                cleanup_partial();
                return false;
            }
            ScopedDev dg(peer_dev);
            if ((!d1_pf_lm_in && cudaMalloc(&d1_pf_lm_in, in_b) != cudaSuccess) ||
                (!d1_pf_lm_out && cudaMalloc(&d1_pf_lm_out, out1_b) != cudaSuccess)) {
                cleanup_partial();
                return false;
            }
        }
        if (multi_row && (!d0_pf_lm_tmp0 || !d0_pf_lm_tmp1)) {
            ScopedDev dg0(primary_dev);
            if ((!d0_pf_lm_tmp0 && cudaMalloc(&d0_pf_lm_tmp0, out0_b) != cudaSuccess) ||
                (!d0_pf_lm_tmp1 && cudaMalloc(&d0_pf_lm_tmp1, out1_b) != cudaSuccess)) {
                if (d0_pf_lm_tmp0) { cudaFree(d0_pf_lm_tmp0); d0_pf_lm_tmp0 = nullptr; }
                if (d0_pf_lm_tmp1) { cudaFree(d0_pf_lm_tmp1); d0_pf_lm_tmp1 = nullptr; }
                (void) cudaGetLastError();
                return false;
            }
        }
        return true;
    }

    void emit_moe_decode_ops(LayerSlot& ls, uint32_t* d_served_ptr = nullptr) {
        const std::size_t q8_col = own::act_size(expert_ff, 1);
        if ((expert_dim & 31) == 0 && top_k <= 32) {
            peer_wait_and_quant_k<<<1, 256, 0, decode_stream>>>(
                ls.d1_mailbox, d_served_ptr, ls.d1_in, d_dec_ids, d_dec_rw,
                static_cast<char*>(d_dec_q8_in), expert_dim, top_k, own::row_dsz(expert_dim));
        } else {
            if (d_served_ptr != nullptr) {
                peer_wait_and_fetch_k<<<1, 256, 0, decode_stream>>>(ls.d1_mailbox, d_served_ptr, ls.d1_in, d_dec_ids,
                                                                    d_dec_rw, d_dec_in, expert_dim, top_k);
            } else {
                peer_fetch_k<<<1, 256, 0, decode_stream>>>(ls.d1_mailbox, ls.d1_in, d_dec_ids, d_dec_rw,
                                                           d_dec_in, expert_dim, top_k);
            }
            own::quantize_act(d_dec_in, d_dec_q8_in, expert_dim, 1, decode_stream);
        }
        if (ls.gate_type != ls.up_type ||
            !own::mmvq_grouped_pair(ls.gate_type, ls.d_gate, ls.gate_per, ls.d_up, ls.up_per,
                                    d_dec_q8_in, 0, d_dec_gate, d_dec_up, expert_dim, expert_ff,
                                    top_k, decode_stream, d_dec_ids, 1)) {
            own::mmvq_grouped_context(ls.gate_type, ls.d_gate, ls.gate_per, d_dec_q8_in, 0,
                                      d_dec_gate, expert_dim, expert_ff, top_k, decode_stream, d_dec_ids, 1);
            own::mmvq_grouped_context(ls.up_type, ls.d_up, ls.up_per, d_dec_q8_in, 0,
                                      d_dec_up, expert_dim, expert_ff, top_k, decode_stream, d_dec_ids, 1);
        }
        own::swiglu_clamp_quantize_act(d_dec_gate, d_dec_up, d_dec_q8_ff, expert_ff, top_k, swiglu_clamp,
                                       decode_stream);
        own::mmvq_grouped_context(ls.down_type, ls.d_down, ls.down_per, d_dec_q8_ff, q8_col,
                                  d_dec_parts, expert_ff, expert_dim, top_k, decode_stream, d_dec_ids, 1);
        if (top_k <= 32 && (expert_dim & 3) == 0) {
            peer_combine_and_signal_f4_k<<<1, 512, 0, decode_stream>>>(
                ls.d1_mailbox, d_dec_parts, d_dec_rw, ls.d1_out, expert_dim, top_k);
        } else {
            own::moe_combine_multi(d_dec_parts, d_dec_rw, nullptr, d_dec_latent, expert_dim, top_k, 1, decode_stream);
            peer_store_and_signal_k<<<1, 256, 0, decode_stream>>>(ls.d1_mailbox, d_dec_latent, ls.d1_out, expert_dim);
        }
    }

    void emit_attn_block_decode_ops(AttnBlockSlot& ab, int il) {
        // 1. Shadow attn_gate: wait cur_q8 -> full mmvq(attn_gate) -> multi-block float4 publish half0 -> signal ready
        peer_sig_wait_fetch_u4_k<<<1, 256, 0, decode_stream>>>(
            ab.d1_gate_mb, d_gate_served + il, ab.d1_gate_in, d1_q8_cur, static_cast<int>(cur_q8_bytes));
        own::mmvq(ab.gate_type, ab.d1_gate, d1_q8_cur, d1_gate_buf, n_embd, ab.attn_width, 1, decode_stream);
        peer_copy_f4_k<<<8, 256, 0, decode_stream>>>(d1_gate_buf, ab.d1_gate_out0, ab.half0);
        peer_sig_done_k<<<1, 32, 0, decode_stream>>>(ab.d1_gate_mb);
        // 2. Split attn_output (7/16 on GPU 1): 1-warp wait -> multi-block coalesced sigmoid+Q8 -> mmvq(wo1) -> store+signal
        peer_sig_wait_dev_k<<<1, 32, 0, decode_stream>>>(ab.d1_wo_mb, d_wo_served + il);
        const unsigned nblk_q1 = static_cast<unsigned>(((ab.half1 >> 5) + 7) / 8);
        peer_sigmoid_gate_quant_warp_k<<<nblk_q1, 256, 0, decode_stream>>>(
            ab.d1_wo_in, d1_gate_buf + ab.half0, static_cast<char*>(d1_q8_wo), ab.half1, own::row_dsz(ab.half1));
        own::mmvq(ab.wo_type, ab.d1_wo1, d1_q8_wo, d1_wo_out_dev, ab.half1, n_embd, 1, decode_stream);
        if (sm120_ar_active) {
            (void) sm120_ar.launch(1, d1_wo_out_dev, nullptr, nullptr, nullptr, nullptr,
                                   1, n_embd, 1e-6f, decode_stream, false);
            peer_sig_done_k<<<1, 32, 0, decode_stream>>>(ab.d1_wo_mb);
        } else {
            peer_store_f4_signal_k<<<1, 512, 0, decode_stream>>>(
                ab.d1_wo_mb, d1_wo_out_dev, ab.d1_wo_out, n_embd);
        }
    }

    void emit_shexp_decode_ops(ShexpSlot& sh, int si) {
        peer_sig_wait_fetch_u4_k<<<1, 256, 0, decode_stream>>>(
            sh.d1_mb, d_shexp_served + si, sh.d1_in, d1_q8_cur, static_cast<int>(cur_q8_bytes));
        if (sh.gate_type != sh.up_type ||
            !own::mmvq_pair(sh.gate_type, sh.d1_gate, sh.d1_up, d1_q8_cur,
                            d_dec_gate, d_dec_up, n_embd, expert_ff, 1, decode_stream)) {
            own::mmvq(sh.gate_type, sh.d1_gate, d1_q8_cur, d_dec_gate, n_embd, expert_ff, 1, decode_stream);
            own::mmvq(sh.up_type, sh.d1_up, d1_q8_cur, d_dec_up, n_embd, expert_ff, 1, decode_stream);
        }
        own::swiglu_quantize_act(d_dec_gate, d_dec_up, d_dec_q8_ff, expert_ff, 1, decode_stream);
        own::mmvq(sh.down_type, sh.d1_down, d_dec_q8_ff, d1_wo_out_dev, expert_ff, n_embd, 1, decode_stream);
        peer_store_f4_signal_k<<<1, 512, 0, decode_stream>>>(
            sh.d1_mb, d1_wo_out_dev, sh.d1_out, n_embd);
    }

    void emit_full_token_ops() {
        for (int il = 0; il < n_blocks; ++il) {
            if (attn_tp_active) emit_attn_block_decode_ops(attn_blocks[il], il);
            const int si = block_to_slot[il];
            if (si >= 0) {
                emit_moe_decode_ops(layers[si], d_dec_served + si);
            } else if (shexp_tp_active && il < static_cast<int>(block_to_shexp.size()) && block_to_shexp[il] >= 0) {
                const int shi = block_to_shexp[il];
                emit_shexp_decode_ops(shexp_slots[shi], shi);
            }
        }
    }

    void emit_lm_head_ops() {
        peer_sig_wait_fetch_f4_k<<<1, 256, 0, decode_stream>>>(
            d1_lm_mb, d1_lm_served, d1_lm_in, d1_lm_reduced, n_embd);
        own::bf16_gemv_cols(d1_lm_reduced, d1_ow1, d1_lm_out_dev, n_embd, vocab1, 1, decode_stream);
        peer_copy_f4_k<<<32, 256, 0, decode_stream>>>(d1_lm_out_dev, d1_lm_out, vocab1);
        peer_sig_done_k<<<1, 32, 0, decode_stream>>>(d1_lm_mb);
    }

    void worker_loop() {
        cudaSetDevice(peer_dev);
        static const bool use_peer_graphs = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_GRAPHS");
            return !v || std::atoi(v) != 0;
        }();
        static const bool use_token_graph = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_TOKEN_GRAPH");
            return !v || std::atoi(v) != 0;
        }();

        int idle_spins = 0;
        const std::size_t n_moe = layers.size();
        const bool have_token_work = attn_tp_active || shexp_tp_active || (n_moe > 0);
        const volatile uint32_t* first_trigger_req = nullptr;
        const volatile uint32_t* final_ready_ptr = nullptr;
        const volatile uint32_t* final_err_ptr = nullptr;
        for (int il = 0; il < n_blocks; ++il) {
            if (attn_tp_active) {
                if (!first_trigger_req) first_trigger_req = &attn_blocks[il].h_gate_mb->request;
                final_ready_ptr = &attn_blocks[il].h_wo_mb->ready;
                final_err_ptr = &attn_blocks[il].h_wo_mb->error;
            }
            const int si = block_to_slot[il];
            if (si >= 0) {
                if (!first_trigger_req) first_trigger_req = &layers[si].h_mailbox->request;
                final_ready_ptr = &layers[si].h_mailbox->ready;
                final_err_ptr = &layers[si].h_mailbox->error;
            } else if (shexp_tp_active && il < static_cast<int>(block_to_shexp.size()) && block_to_shexp[il] >= 0) {
                const int shi = block_to_shexp[il];
                if (!first_trigger_req) first_trigger_req = &shexp_slots[shi].h_mb->request;
                final_ready_ptr = &shexp_slots[shi].h_mb->ready;
                final_err_ptr = &shexp_slots[shi].h_mb->error;
            }
        }

        while (!stop_flag.load(std::memory_order_relaxed)) {
            if (prefill_busy_cnt.load(std::memory_order_acquire) > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            bool did_work = false;

            // 1. Check whole-token decode trigger
            if (have_token_work && first_trigger_req != nullptr &&
                (attn_tp_active || shexp_tp_active || (use_peer_graphs && use_token_graph && n_moe > 1 && d_dec_served))) {
                const volatile uint32_t* trigger_req = first_trigger_req;
                const uint32_t req = load_acq(trigger_req);
                if (req != token_served) {
                    const auto t0 = std::chrono::steady_clock::now();
                    decode_dirty.store(true, std::memory_order_relaxed);
                    cudaError_t ce = cudaSuccess;
                    if (use_peer_graphs && use_token_graph && token_decode_graph != nullptr) {
                        ce = cudaGraphLaunch(token_decode_graph, decode_stream);
                    } else if (use_peer_graphs && use_token_graph && token_decode_warmed) {
                        cudaGraph_t gr = nullptr;
                        ce = cudaStreamBeginCapture(decode_stream, cudaStreamCaptureModeThreadLocal);
                        if (ce == cudaSuccess) {
                            emit_full_token_ops();
                            ce = cudaStreamEndCapture(decode_stream, &gr);
                        }
                        if (ce == cudaSuccess && gr != nullptr) {
                            ce = cudaGraphInstantiate(&token_decode_graph, gr, nullptr, nullptr, 0);
                            cudaGraphDestroy(gr);
                            if (ce == cudaSuccess) ce = cudaGraphLaunch(token_decode_graph, decode_stream);
                        } else {
                            if (gr) cudaGraphDestroy(gr);
                            emit_full_token_ops();
                            ce = cudaGetLastError();
                        }
                    } else {
                        emit_full_token_ops();
                        ce = cudaGetLastError();
                        token_decode_warmed = true;
                    }
                    if (ce != cudaSuccess) {
                        for (auto& ls : layers) {
                            store_rel(&ls.h_mailbox->error, 1u);
                            store_rel(&ls.h_mailbox->ready, req);
                        }
                        for (auto& ab : attn_blocks) {
                            store_rel(&ab.h_gate_mb->error, 1u); store_rel(&ab.h_gate_mb->ready, req);
                            store_rel(&ab.h_wo_mb->error, 1u);   store_rel(&ab.h_wo_mb->ready, req);
                        }
                        for (auto& sh : shexp_slots) {
                            store_rel(&sh.h_mb->error, 1u); store_rel(&sh.h_mb->ready, req);
                        }
                    } else {
                        // Wait cleanly for the final op in the token graph to publish ready.
                        const volatile uint32_t* last_ready = final_ready_ptr;
                        const volatile uint32_t* last_err = final_err_ptr;
                        while (load_acq(last_ready) < req &&
                               !stop_flag.load(std::memory_order_relaxed) &&
                               !load_acq(last_err)) {
                            PEER_CPU_PAUSE();
                        }
                    }
                    token_served = req;
                    for (auto& ls : layers) ls.served = req;
                    decode_calls.fetch_add(1, std::memory_order_relaxed);
                    decode_us.fetch_add(
                        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                  std::chrono::steady_clock::now() - t0)
                                                  .count()),
                        std::memory_order_relaxed);
                    did_work = true;
                    idle_spins = 0;
                }
            } else if (!attn_tp_active && n_moe > 0) {
                // Fallback per-layer loop when token_graph is explicitly disabled
                for (std::size_t idx = 0; idx < n_moe; ++idx) {
                    LayerSlot& ls = layers[idx];
                    const uint32_t req = load_acq(&ls.h_mailbox->request);
                    if (req == ls.served) continue;
                    decode_dirty.store(true, std::memory_order_relaxed);
                    cudaError_t ce = cudaSuccess;
                    if (use_peer_graphs && ls.decode_graph != nullptr) {
                        ce = cudaGraphLaunch(ls.decode_graph, decode_stream);
                    } else if (use_peer_graphs && ls.decode_warmed) {
                        cudaGraph_t gr = nullptr;
                        ce = cudaStreamBeginCapture(decode_stream, cudaStreamCaptureModeThreadLocal);
                        if (ce == cudaSuccess) {
                            emit_moe_decode_ops(ls);
                            ce = cudaStreamEndCapture(decode_stream, &gr);
                        }
                        if (ce == cudaSuccess && gr != nullptr) {
                            ce = cudaGraphInstantiate(&ls.decode_graph, gr, nullptr, nullptr, 0);
                            cudaGraphDestroy(gr);
                            if (ce == cudaSuccess) ce = cudaGraphLaunch(ls.decode_graph, decode_stream);
                        } else {
                            if (gr) cudaGraphDestroy(gr);
                            emit_moe_decode_ops(ls);
                            ce = cudaGetLastError();
                        }
                    } else {
                        emit_moe_decode_ops(ls);
                        ce = cudaGetLastError();
                        ls.decode_warmed = true;
                    }
                    if (ce != cudaSuccess) {
                        store_rel(&ls.h_mailbox->error, 1u);
                        store_rel(&ls.h_mailbox->ready, req);
                    }
                    ls.served = req;
                    did_work = true;
                    idle_spins = 0;
                    break;
                }
            }

            // 2. Check independent 50/50 split LM head trigger (safe even when want_logits == false!)
            if (lm_tp_active) {
                const uint32_t lreq = load_acq(&h_lm_mb->request);
                if (lreq != lm_served) {
                    decode_dirty.store(true, std::memory_order_relaxed);
                    cudaError_t ce = cudaSuccess;
                    if (use_peer_graphs && lm_head_graph != nullptr) {
                        ce = cudaGraphLaunch(lm_head_graph, decode_stream);
                    } else if (use_peer_graphs && lm_graph_warmed) {
                        cudaGraph_t gr = nullptr;
                        ce = cudaStreamBeginCapture(decode_stream, cudaStreamCaptureModeThreadLocal);
                        if (ce == cudaSuccess) {
                            emit_lm_head_ops();
                            ce = cudaStreamEndCapture(decode_stream, &gr);
                        }
                        if (ce == cudaSuccess && gr != nullptr) {
                            ce = cudaGraphInstantiate(&lm_head_graph, gr, nullptr, nullptr, 0);
                            cudaGraphDestroy(gr);
                            if (ce == cudaSuccess) ce = cudaGraphLaunch(lm_head_graph, decode_stream);
                        } else {
                            if (gr) cudaGraphDestroy(gr);
                            emit_lm_head_ops();
                            ce = cudaGetLastError();
                        }
                    } else {
                        emit_lm_head_ops();
                        ce = cudaGetLastError();
                        lm_graph_warmed = true;
                    }
                    if (ce != cudaSuccess) {
                        store_rel(&h_lm_mb->error, 1u);
                        store_rel(&h_lm_mb->ready, lreq);
                    } else {
                        while (load_acq(&h_lm_mb->ready) < lreq &&
                               !stop_flag.load(std::memory_order_relaxed) &&
                               !load_acq(&h_lm_mb->error)) {
                            PEER_CPU_PAUSE();
                        }
                    }
                    lm_served = lreq;
                    did_work = true;
                    idle_spins = 0;
                }
            }

            if (!did_work) {
                if (++idle_spins < 250000) {
                    PEER_CPU_PAUSE();
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
    }

    static void shexp_kick_cb(void* ctx, int block, const void* cur_q8_d0, void* stream0) {
        auto* self = static_cast<Impl*>(ctx);
        const int si = self->block_to_shexp[block];
        const auto& sh = self->shexp_slots[si];
        auto st0 = static_cast<cudaStream_t>(stream0);
        peer_sig_publish_u4_k<<<1, 256, 0, st0>>>(sh.d0_mb, cur_q8_d0, sh.d0_in,
                                                  static_cast<int>(self->cur_q8_bytes));
    }

    static void shexp_receive_post_rms_cb(void* ctx, int block, float* out_d0, const float* post_norm_d0,
                                          const float* residual_d0, const float* hc_post_d0, float* hc_out_d0,
                                          float rms_eps, void* stream0) {
        auto* self = static_cast<Impl*>(ctx);
        const int si = self->block_to_shexp[block];
        const auto& sh = self->shexp_slots[si];
        auto st0 = static_cast<cudaStream_t>(stream0);
        peer_wo_receive_post_rms_k<<<1, 512, 0, st0>>>(
            sh.d0_mb, out_d0, sh.d0_out, post_norm_d0, residual_d0, hc_post_d0, hc_out_d0, self->n_embd, rms_eps);
    }

    static void shexp_receive_add_rms_cb(void* ctx, int block, float* out_d0, float* shexp_copy_d0,
                                         const float* post_norm_d0, float rms_eps, void* stream0) {
        auto* self = static_cast<Impl*>(ctx);
        const int si = self->block_to_shexp[block];
        const auto& sh = self->shexp_slots[si];
        auto st0 = static_cast<cudaStream_t>(stream0);
        peer_shexp_receive_add_k<<<1, 512, 0, st0>>>(sh.d0_mb, out_d0, shexp_copy_d0, sh.d0_out, self->n_embd);
        if (post_norm_d0 != nullptr)
            own::rms_norm_weighted_wide(out_d0, post_norm_d0, 1, self->n_embd, rms_eps, stream0);
    }

    bool execute_moe_on_peer_dev(const ExpertGroup& grp, int gate_type, int up_type, int down_type,
                                 int track_slot_idx, bool wait_stream_ready, int n_tok, int evi) {
        const std::size_t in_b = static_cast<std::size_t>(n_tok) * expert_dim * sizeof(float);
        const std::size_t id_b = static_cast<std::size_t>(n_tok) * top_k * sizeof(int32_t);
        const std::size_t rw_b = static_cast<std::size_t>(n_tok) * top_k * sizeof(float);
        const bool async_ev = peer_async_sync_enabled();
        bool ok = true;
        {
            ScopedDev dg(peer_dev);
            cudaStream_t mst = (!d1_pf_aliased_mmq && moe_prefill_stream) ? moe_prefill_stream : prefill_stream;
            if (async_ev && cudaStreamWaitEvent(mst, primary_d2h_done[evi], 0) != cudaSuccess) {
                ok = false;
            }
            if (ok && wait_stream_ready && track_slot_idx >= 0 && track_slot_idx < 2) {
                if (cudaStreamWaitEvent(mst, stream_ready_ev[track_slot_idx], 0) != cudaSuccess) {
                    ok = false;
                }
            }
            if (ok && (cudaMemcpyAsync(d_pf_in, h_pf_in, in_b, cudaMemcpyHostToDevice, mst) != cudaSuccess ||
                cudaMemcpyAsync(d_pf_ids, h_pf_ids, id_b, cudaMemcpyHostToDevice, mst) != cudaSuccess ||
                cudaMemcpyAsync(d_pf_rw, h_pf_rw, rw_b, cudaMemcpyHostToDevice, mst) != cudaSuccess)) {
                ok = false;
            }
            if (ok) {
                bool used_mmq = false;
                if (n_tok >= kMoeBatchMin && d_pf_mmq_scratch != nullptr) {
                    if (d_pf_row_cap > 0 && d_pf_parts != nullptr) {
                        used_mmq = latent_moe_experts_mmq_sliced(
                            d_pf_in, grp, gate_type, up_type, down_type,
                            expert_dim, expert_ff, n_expert, top_k, n_tok,
                            d_pf_ids, d_pf_rw, swiglu_clamp, d_pf_latent,
                            d_pf_parts, d_pf_row_cap,
                            d_pf_mmq_scratch, d_pf_mmq_bytes, mst);
                    } else if (d_pf_row_cap == 0) {
                        used_mmq = latent_moe_experts_mmq(
                            d_pf_in, grp, 0, gate_type, up_type, down_type,
                            expert_dim, expert_ff, n_expert, top_k, n_tok,
                            d_pf_ids, d_pf_rw, swiglu_clamp, d_pf_latent,
                            d_pf_mmq_scratch, d_pf_mmq_bytes, mst);
                    } else {
                        used_mmq = true;
                        for (int off = 0; off < n_tok && used_mmq; off += 1024) {
                            const int nt = std::min(1024, n_tok - off);
                            used_mmq = latent_moe_experts_mmq(
                                d_pf_in + static_cast<std::size_t>(off) * expert_dim,
                                grp, 0, gate_type, up_type, down_type,
                                expert_dim, expert_ff, n_expert, top_k, nt,
                                d_pf_ids + static_cast<std::size_t>(off) * top_k,
                                d_pf_rw + static_cast<std::size_t>(off) * top_k,
                                swiglu_clamp,
                                d_pf_latent + static_cast<std::size_t>(off) * expert_dim,
                                d_pf_mmq_scratch, d_pf_mmq_bytes, mst);
                        }
                    }
                }
                if (!used_mmq) {
                    const std::size_t in_col = own::act_size(expert_dim, 1);
                    const std::size_t q8_col = own::act_size(expert_ff, 1);
                    const int G = n_tok * top_k;
                    const std::size_t b_q8_all = align256(own::act_size(expert_dim, n_tok));
                    const std::size_t b_q8_rep = align256(static_cast<std::size_t>(G) * in_col);
                    const std::size_t b_gu = align256(static_cast<std::size_t>(G) * expert_ff * sizeof(float));
                    const std::size_t b_q8_ff = align256(static_cast<std::size_t>(G) * q8_col);
                    const std::size_t b_parts = align256(static_cast<std::size_t>(G) * expert_dim * sizeof(float));
                    const std::size_t need = b_q8_all + b_q8_rep + 2u * b_gu + b_q8_ff + b_parts;
                    if (n_tok > 1 && (in_col % 4 == 0) && d_pf_mmq_scratch != nullptr && need <= d_pf_mmq_bytes) {
                        char* base = static_cast<char*>(d_pf_mmq_scratch);
                        void* wq8_all = base; base += b_q8_all;
                        void* wq8_rep = base; base += b_q8_rep;
                        float* we_gate = reinterpret_cast<float*>(base); base += b_gu;
                        float* we_up = reinterpret_cast<float*>(base); base += b_gu;
                        void* wq8_ff = base; base += b_q8_ff;
                        float* wparts = reinterpret_cast<float*>(base);
                        own::quantize_act(d_pf_in, wq8_all, expert_dim, n_tok, mst);
                        const int row_u32 = static_cast<int>(in_col / 4u);
                        peer_repeat_q8_k<<<grid_256(static_cast<long long>(G) * row_u32), 256, 0, mst>>>(
                            static_cast<const uint32_t*>(wq8_all), static_cast<uint32_t*>(wq8_rep),
                            row_u32, top_k, n_tok);
                        if (gate_type != up_type ||
                            !own::mmvq_grouped_pair(gate_type, grp.gate, grp.gate_stride, grp.up, grp.up_stride,
                                                    wq8_rep, in_col, we_gate, we_up,
                                                    expert_dim, expert_ff, G, mst, d_pf_ids, 1)) {
                            own::mmvq_grouped_context(gate_type, grp.gate, grp.gate_stride, wq8_rep, in_col,
                                                      we_gate, expert_dim, expert_ff, G, mst, d_pf_ids, 1);
                            own::mmvq_grouped_context(up_type, grp.up, grp.up_stride, wq8_rep, in_col,
                                                      we_up, expert_dim, expert_ff, G, mst, d_pf_ids, 1);
                        }
                        own::swiglu_clamp_quantize_act(we_gate, we_up, wq8_ff, expert_ff, G, swiglu_clamp, mst);
                        own::mmvq_grouped_context(down_type, grp.down, grp.down_stride, wq8_ff, q8_col,
                                                  wparts, expert_ff, expert_dim, G, mst, d_pf_ids, 1);
                        own::moe_combine_multi(wparts, d_pf_rw, nullptr, d_pf_latent, expert_dim, top_k, n_tok, mst);
                    } else {
                        for (int t = 0; t < n_tok; ++t) {
                            const float* xt = d_pf_in + static_cast<std::size_t>(t) * expert_dim;
                            const int32_t* it = d_pf_ids + static_cast<std::size_t>(t) * top_k;
                            const float* rwt = d_pf_rw + static_cast<std::size_t>(t) * top_k;
                            float* lt = d_pf_latent + static_cast<std::size_t>(t) * expert_dim;
                            own::quantize_act(xt, d_dec_q8_in, expert_dim, 1, mst);
                            if (gate_type != up_type ||
                                !own::mmvq_grouped_pair(gate_type, grp.gate, grp.gate_stride, grp.up, grp.up_stride,
                                                        d_dec_q8_in, 0, d_dec_gate, d_dec_up,
                                                        expert_dim, expert_ff, top_k, mst, it, 1)) {
                                own::mmvq_grouped_context(gate_type, grp.gate, grp.gate_stride, d_dec_q8_in, 0,
                                                          d_dec_gate, expert_dim, expert_ff, top_k, mst, it, 1);
                                own::mmvq_grouped_context(up_type, grp.up, grp.up_stride, d_dec_q8_in, 0,
                                                          d_dec_up, expert_dim, expert_ff, top_k, mst, it, 1);
                            }
                            own::swiglu_clamp_quantize_act(d_dec_gate, d_dec_up, d_dec_q8_ff,
                                                           expert_ff, top_k, swiglu_clamp, mst);
                            own::mmvq_grouped_context(down_type, grp.down, grp.down_stride, d_dec_q8_ff, q8_col,
                                                      d_dec_parts, expert_ff, expert_dim, top_k, mst, it, 1);
                            own::moe_combine_multi(d_dec_parts, rwt, nullptr, lt, expert_dim, top_k, 1, mst);
                        }
                    }
                }
                if (track_slot_idx >= 0 && track_slot_idx < 2 && stream_slot_done_ev[track_slot_idx]) {
                    cudaEventRecord(stream_slot_done_ev[track_slot_idx], mst);
                    stream_slot_done_rec[track_slot_idx] = true;
                }
                if (cudaMemcpyAsync(h_pf_latent, d_pf_latent, in_b, cudaMemcpyDeviceToHost, mst) != cudaSuccess ||
                    cudaEventRecord(prefill_done[evi], mst) != cudaSuccess) {
                    ok = false;
                }
            }
        }
        return ok;
    }

    bool prefill_moe_launch_group(const ExpertGroup& grp, int gate_type, int up_type, int down_type,
                                  int track_slot_idx, bool wait_stream_ready,
                                  const float* routed_in_d0, const int32_t* ids_d0,
                                  const float* rw_d0, int n_tok, void* stream0) {
        if (n_tok <= 0) return false;
        enter_prefill();
        sync_decode_if_dirty();
        pf_t0 = std::chrono::steady_clock::now();
        if (!ensure_prefill_buffers(n_tok)) {
            leave_prefill();
            return false;
        }
        const std::size_t in_b = static_cast<std::size_t>(n_tok) * expert_dim * sizeof(float);
        const std::size_t id_b = static_cast<std::size_t>(n_tok) * top_k * sizeof(int32_t);
        const std::size_t rw_b = static_cast<std::size_t>(n_tok) * top_k * sizeof(float);

        const int evi = pf_ev_slot;
        const bool async_ev = peer_async_sync_enabled();
        auto st0 = static_cast<cudaStream_t>(stream0);
        const bool use_d0_moe_dma = async_ev && (d0_moe_dma_stream != nullptr) &&
                                    (d0_moe_in_ready[evi] != nullptr) && (d0_moe_out_ready[evi] != nullptr);
        cudaStream_t d2h_st = use_d0_moe_dma ? d0_moe_dma_stream : st0;
        if (use_d0_moe_dma &&
            (cudaEventRecord(d0_moe_in_ready[evi], st0) != cudaSuccess ||
             cudaStreamWaitEvent(d0_moe_dma_stream, d0_moe_in_ready[evi], 0) != cudaSuccess)) {
            leave_prefill();
            return false;
        }
        if (cudaMemcpyAsync(h_pf_in, routed_in_d0, in_b, cudaMemcpyDeviceToHost, d2h_st) != cudaSuccess ||
            cudaMemcpyAsync(h_pf_ids, ids_d0, id_b, cudaMemcpyDeviceToHost, d2h_st) != cudaSuccess ||
            cudaMemcpyAsync(h_pf_rw, rw_d0, rw_b, cudaMemcpyDeviceToHost, d2h_st) != cudaSuccess ||
            cudaEventRecord(primary_d2h_done[evi], d2h_st) != cudaSuccess ||
            (!async_ev && cudaEventSynchronize(primary_d2h_done[evi]) != cudaSuccess)) {
            leave_prefill();
            return false;
        }

        if (async_ev) {
            ensure_moe_thread();
            {
                std::unique_lock<std::mutex> lk(moe_mtx);
                moe_cv.wait(lk, [&]() { return !moe_job_pending; });
                moe_slot_ready[evi] = false;
                moe_slot_ok[evi] = true;
                moe_job = MoeSubmitJob{grp, gate_type, up_type, down_type, track_slot_idx, wait_stream_ready, n_tok, evi};
                moe_job_pending = true;
            }
            moe_cv.notify_all();
            return true;
        }
        const bool ok = execute_moe_on_peer_dev(grp, gate_type, up_type, down_type,
                                                track_slot_idx, wait_stream_ready, n_tok, evi);
        if (ok) {
            pf_last_done_slot = evi;
            pf_ever_ran = true;
        } else {
            leave_prefill();
        }
        return ok;
    }

    static bool prefill_begin_cb(void* ctx, int block, const float* routed_in_d0, const int32_t* ids_d0,
                                 const float* rw_d0, int n_tok, void* stream0) {
        auto* self = static_cast<Impl*>(ctx);
        const int si = (block >= 0 && block < self->n_blocks) ? self->block_to_slot[block] : -1;
        if (si < 0 || n_tok <= 0) return false;
        if (self->borrowed_scratch_active && si == static_cast<int>(self->layers.size()) - 1) return false;
        LayerSlot& ls = self->layers[si];
        ExpertGroup grp{};
        grp.gate = ls.d_gate; grp.gate_stride = ls.gate_per;
        grp.up = ls.d_up;     grp.up_stride = ls.up_per;
        grp.down = ls.d_down; grp.down_stride = ls.down_per;
        grp.index = nullptr;
        int track_slot = -1;
        if (self->borrowed_scratch_active && self->layers.size() >= 4) {
            const int n = static_cast<int>(self->layers.size());
            if (si == n - 3) track_slot = 0;
            else if (si == n - 2) track_slot = 1;
        }
        return self->prefill_moe_launch_group(grp, ls.gate_type, ls.up_type, ls.down_type,
                                              track_slot, false,
                                              routed_in_d0, ids_d0, rw_d0, n_tok, stream0);
    }

    static bool prefill_end_cb(void* ctx, float* latent_d0, int n_tok, void* stream0) {
        auto* self = static_cast<Impl*>(ctx);
        const int evi = self->pf_ev_slot;
        self->pf_ev_slot ^= 1;
        const bool async_ev = peer_async_sync_enabled();
        auto st0 = static_cast<cudaStream_t>(stream0);
        const std::size_t out_b = static_cast<std::size_t>(n_tok) * self->expert_dim * sizeof(float);
        bool ok = true;
        if (async_ev) {
            bool sub_ok = true;
            {
                std::unique_lock<std::mutex> lk(self->moe_mtx);
                self->moe_cv.wait(lk, [&]() { return self->moe_slot_ready[evi]; });
                sub_ok = self->moe_slot_ok[evi];
            }
            if (!sub_ok) {
                self->leave_prefill();
                return false;
            }
            const bool use_d0_moe_dma = (self->d0_moe_dma_stream != nullptr) && (self->d0_moe_out_ready[evi] != nullptr);
            if (use_d0_moe_dma) {
                if (cudaStreamWaitEvent(self->d0_moe_dma_stream, self->prefill_done[evi], 0) != cudaSuccess ||
                    cudaMemcpyAsync(latent_d0, self->h_pf_latent, out_b, cudaMemcpyHostToDevice, self->d0_moe_dma_stream) != cudaSuccess ||
                    cudaEventRecord(self->d0_moe_out_ready[evi], self->d0_moe_dma_stream) != cudaSuccess ||
                    cudaStreamWaitEvent(st0, self->d0_moe_out_ready[evi], 0) != cudaSuccess) {
                    ok = false;
                }
            } else {
                if (cudaStreamWaitEvent(st0, self->prefill_done[evi], 0) != cudaSuccess ||
                    cudaMemcpyAsync(latent_d0, self->h_pf_latent, out_b, cudaMemcpyHostToDevice, st0) != cudaSuccess) {
                    ok = false;
                }
            }
        } else {
            ScopedDev dg(self->peer_dev);
            if (cudaEventSynchronize(self->prefill_done[evi]) != cudaSuccess) {
                self->leave_prefill();
                return false;
            }
            ok = cudaMemcpyAsync(latent_d0, self->h_pf_latent, out_b, cudaMemcpyHostToDevice, st0) == cudaSuccess;
        }
        self->prefill_calls += 1;
        self->prefill_tokens += static_cast<uint64_t>(n_tok);
        self->prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - self->pf_t0).count();
        self->leave_prefill();
        return ok;
    }

    void cleanup() {
        stop_flag.store(true, std::memory_order_release);
        for (auto& ls : layers) {
            if (ls.h_mailbox) store_rel(&ls.h_mailbox->error, 1u);
        }
        for (auto& ab : attn_blocks) {
            if (ab.h_gate_mb) store_rel(&ab.h_gate_mb->error, 1u);
            if (ab.h_wo_mb) store_rel(&ab.h_wo_mb->error, 1u);
        }
        if (h_lm_mb) store_rel(&h_lm_mb->error, 1u);
        stop_moe_thread();
        join_stream_thread();
        if (worker.joinable()) worker.join();
        if (sm120_ar_active) {
            sm120_ar.destroy();
            sm120_ar_active = false;
        }
        for (int i = 0; i < 2; ++i) {
            if (h_stream_pin[i]) { cudaFreeHost(h_stream_pin[i]); h_stream_pin[i] = nullptr; }
        }

        {
            ScopedDev dg0(primary_dev);
            for (int i = 0; i < 2; ++i) {
            if (primary_d2h_done[i]) { cudaEventDestroy(primary_d2h_done[i]); primary_d2h_done[i] = nullptr; }
        }
            if (primary_attn_d2h_done) { cudaEventDestroy(primary_attn_d2h_done); primary_attn_d2h_done = nullptr; }
            if (primary_wo_d2h_done) { cudaEventDestroy(primary_wo_d2h_done); primary_wo_d2h_done = nullptr; }
            if (primary_lm_d2h_done) { cudaEventDestroy(primary_lm_d2h_done); primary_lm_d2h_done = nullptr; }
            if (d0_dense_arena) { cudaFree(d0_dense_arena); d0_dense_arena = nullptr; }
            if (d0_pf_lm_tmp0) { cudaFree(d0_pf_lm_tmp0); d0_pf_lm_tmp0 = nullptr; }
            if (d0_pf_lm_tmp1) { cudaFree(d0_pf_lm_tmp1); d0_pf_lm_tmp1 = nullptr; }
            if (d0_attn_dma_stream) { cudaStreamSynchronize(d0_attn_dma_stream); cudaStreamDestroy(d0_attn_dma_stream); d0_attn_dma_stream = nullptr; }
            if (d0_moe_dma_stream) { cudaStreamSynchronize(d0_moe_dma_stream); cudaStreamDestroy(d0_moe_dma_stream); d0_moe_dma_stream = nullptr; }
            if (d0_attn_f16_ready) { cudaEventDestroy(d0_attn_f16_ready); d0_attn_f16_ready = nullptr; }
            if (d0_gate0_ready) { cudaEventDestroy(d0_gate0_ready); d0_gate0_ready = nullptr; }
            if (d0_wo_in_ready) { cudaEventDestroy(d0_wo_in_ready); d0_wo_in_ready = nullptr; }
            if (d0_wo_out_ready) { cudaEventDestroy(d0_wo_out_ready); d0_wo_out_ready = nullptr; }
            for (int i = 0; i < 2; ++i) {
                if (d0_moe_in_ready[i]) { cudaEventDestroy(d0_moe_in_ready[i]); d0_moe_in_ready[i] = nullptr; }
                if (d0_moe_out_ready[i]) { cudaEventDestroy(d0_moe_out_ready[i]); d0_moe_out_ready[i] = nullptr; }
            }
            if (d0_pf_f16) { cudaFree(d0_pf_f16); d0_pf_f16 = nullptr; }
            if (d0_pf_gate0) { cudaFree(d0_pf_gate0); d0_pf_gate0 = nullptr; }
            if (d0_pf_wo_in_tmp) { cudaFree(d0_pf_wo_in_tmp); d0_pf_wo_in_tmp = nullptr; }
            if (d0_pf_wo_out) { cudaFree(d0_pf_wo_out); d0_pf_wo_out = nullptr; }
        }
        if (peer_dev >= 0) {
            ScopedDev dg(peer_dev);
            if (decode_stream) cudaStreamSynchronize(decode_stream);
            if (prefill_stream) cudaStreamSynchronize(prefill_stream);
            if (moe_prefill_stream) cudaStreamSynchronize(moe_prefill_stream);
            if (token_decode_graph) { cudaGraphExecDestroy(token_decode_graph); token_decode_graph = nullptr; }
            if (lm_head_graph) { cudaGraphExecDestroy(lm_head_graph); lm_head_graph = nullptr; }
            for (auto& ls : layers) {
                if (ls.decode_graph) { cudaGraphExecDestroy(ls.decode_graph); ls.decode_graph = nullptr; }
            }
            d1_dense_gemm.reset();
            if (d1_dg_wscratch) { cudaFree(d1_dg_wscratch); d1_dg_wscratch = nullptr; }
            if (d1_dg_workspace) { cudaFree(d1_dg_workspace); d1_dg_workspace = nullptr; }
            for (int i = 0; i < 2; ++i) {
                if (prefill_done[i]) { cudaEventDestroy(prefill_done[i]); prefill_done[i] = nullptr; }
                if (stream_ready_ev[i]) { cudaEventDestroy(stream_ready_ev[i]); stream_ready_ev[i] = nullptr; }
                if (stream_slot_done_ev[i]) { cudaEventDestroy(stream_slot_done_ev[i]); stream_slot_done_ev[i] = nullptr; }
                if (stream_pin_ev[i]) { cudaEventDestroy(stream_pin_ev[i]); stream_pin_ev[i] = nullptr; }
            }
            if (stream_copy_stream) { cudaStreamSynchronize(stream_copy_stream); cudaStreamDestroy(stream_copy_stream); stream_copy_stream = nullptr; }
            if (pf_gate_done) { cudaEventDestroy(pf_gate_done); pf_gate_done = nullptr; }
            if (pf_wo_done) { cudaEventDestroy(pf_wo_done); pf_wo_done = nullptr; }
            if (pf_lm_done) { cudaEventDestroy(pf_lm_done); pf_lm_done = nullptr; }
            if (decode_stream) { cudaStreamDestroy(decode_stream); decode_stream = nullptr; }
            if (prefill_stream) { cudaStreamSynchronize(prefill_stream); cudaStreamDestroy(prefill_stream); prefill_stream = nullptr; }
            if (moe_prefill_stream) { cudaStreamSynchronize(moe_prefill_stream); cudaStreamDestroy(moe_prefill_stream); moe_prefill_stream = nullptr; }
            if (d_dec_arena) { cudaFree(d_dec_arena); d_dec_arena = nullptr; }
            if (d_pf_in) { cudaFree(d_pf_in); d_pf_in = nullptr; }
            if (d_pf_ids) { cudaFree(d_pf_ids); d_pf_ids = nullptr; }
            if (d_pf_rw) { cudaFree(d_pf_rw); d_pf_rw = nullptr; }
            if (d_pf_latent) { cudaFree(d_pf_latent); d_pf_latent = nullptr; }
            if (d_pf_mmq_scratch) {
                if (!d_pf_mmq_borrowed) cudaFree(d_pf_mmq_scratch);
                d_pf_mmq_scratch = nullptr;
                d_pf_mmq_borrowed = false;
            }
            if (d_pf_parts) { cudaFree(d_pf_parts); d_pf_parts = nullptr; d_pf_parts_bytes = 0; d_pf_row_cap = 0; }
            if (d1_pf_lm_in) { cudaFree(d1_pf_lm_in); d1_pf_lm_in = nullptr; }
            if (d1_pf_lm_out) { cudaFree(d1_pf_lm_out); d1_pf_lm_out = nullptr; }
            if (!d1_pf_aliased_mmq) {
                if (d1_pf_reduced) { cudaFree(d1_pf_reduced); }
                if (d1_pf_f16) { cudaFree(d1_pf_f16); }
                if (d1_pf_q8) { cudaFree(d1_pf_q8); }
                if (d1_pf_gate) { cudaFree(d1_pf_gate); }
                if (d1_pf_gate0) { cudaFree(d1_pf_gate0); }
                if (d1_pf_wo_in) { cudaFree(d1_pf_wo_in); }
                if (d1_pf_wo_out) { cudaFree(d1_pf_wo_out); }
            }
            d1_pf_reduced = nullptr; d1_pf_f16 = nullptr; d1_pf_q8 = nullptr;
            d1_pf_gate = nullptr; d1_pf_gate0 = nullptr; d1_pf_wo_in = nullptr; d1_pf_wo_out = nullptr;
            d1_pf_aliased_mmq = false;
            if (d1_dense_arena) { cudaFree(d1_dense_arena); d1_dense_arena = nullptr; }
            if (d_weight_arena) { cudaFree(d_weight_arena); d_weight_arena = nullptr; }
        }
        for (auto& ls : layers) {
            if (ls.h_mailbox) { cudaFreeHost(ls.h_mailbox); ls.h_mailbox = nullptr; }
            if (ls.h_in) { cudaFreeHost(ls.h_in); ls.h_in = nullptr; }
            if (ls.h_out) { cudaFreeHost(ls.h_out); ls.h_out = nullptr; }
        }
        for (auto& ab : attn_blocks) {
            if (ab.h_gate_mb) { cudaFreeHost(ab.h_gate_mb); ab.h_gate_mb = nullptr; }
            if (ab.h_gate_in) { cudaFreeHost(ab.h_gate_in); ab.h_gate_in = nullptr; }
            if (ab.h_gate_out0) { cudaFreeHost(ab.h_gate_out0); ab.h_gate_out0 = nullptr; }
            if (ab.h_wo_mb) { cudaFreeHost(ab.h_wo_mb); ab.h_wo_mb = nullptr; }
            if (ab.h_wo_in) { cudaFreeHost(ab.h_wo_in); ab.h_wo_in = nullptr; }
            if (ab.h_wo_out) { cudaFreeHost(ab.h_wo_out); ab.h_wo_out = nullptr; }
        }
        if (h_lm_mb) { cudaFreeHost(h_lm_mb); h_lm_mb = nullptr; }
        if (h_lm_in) { cudaFreeHost(h_lm_in); h_lm_in = nullptr; }
        if (h_lm_out) { cudaFreeHost(h_lm_out); h_lm_out = nullptr; }
        if (h_pf_lm_in) { cudaFreeHost(h_pf_lm_in); h_pf_lm_in = nullptr; }
        if (h_pf_lm_out) { cudaFreeHost(h_pf_lm_out); h_pf_lm_out = nullptr; }
        if (h_pf_in) { cudaFreeHost(h_pf_in); h_pf_in = nullptr; }
        if (h_pf_ids) { cudaFreeHost(h_pf_ids); h_pf_ids = nullptr; }
        if (h_pf_rw) { cudaFreeHost(h_pf_rw); h_pf_rw = nullptr; }
        if (h_pf_latent) { cudaFreeHost(h_pf_latent); h_pf_latent = nullptr; }
        if (h_pf_reduced) { cudaFreeHost(h_pf_reduced); h_pf_reduced = nullptr; }
        if (h_pf_gate0) { cudaFreeHost(h_pf_gate0); h_pf_gate0 = nullptr; }
        if (h_pf_wo_in) { cudaFreeHost(h_pf_wo_in); h_pf_wo_in = nullptr; }
        if (h_pf_wo_out) { cudaFreeHost(h_pf_wo_out); h_pf_wo_out = nullptr; }
        layers.clear();
        attn_blocks.clear();
        shexp_slots.clear();
        block_to_slot.clear();
        block_to_shexp.clear();
        shexp_tp_active = false;
        d_shexp_served = nullptr;
        weight_arena_bytes = 0;
        d1_dense_bytes = 0;
        d0_dense_bytes = 0;
        lm_tp_active = false;
        attn_tp_active = false;
        token_decode_warmed = false;
        lm_graph_warmed = false;
        token_served = 0;
        lm_served = 0;
        prefill_cap_tok = 0;
        pf_attn_cap_tok = 0;
        borrowed_scratch_active = false;
        borrowed_dirty[0] = borrowed_dirty[1] = borrowed_dirty[2] = false;
        borrowed_prefill_held = false;
        prefill_busy_cnt.store(0, std::memory_order_release);
        restore_in_flight = false;
        restore_failed = false;
        restore_ok.store(true, std::memory_order_release);
        stream_ok.store(true, std::memory_order_release);
    }

    ~Impl() { cleanup(); }
};

PeerExpertTier::PeerExpertTier() : p_(new Impl()) {}
PeerExpertTier::~PeerExpertTier() = default;

bool PeerExpertTier::init(int peer_dev, int primary_dev, const PeerReadFn& reader,
                          const std::vector<PeerLayerSpec>& candidates,
                          const PeerLmHeadSpec* lm_spec,
                          const std::vector<PeerDenseBlockSpec>* attn_specs,
                          int n_blocks, int n_embd, int n_expert, int top_k, int expert_dim, int expert_ff,
                          float swiglu_clamp, std::string& err,
                          const std::vector<PeerShexpSpec>* shexp_specs) {
    p_->cleanup();
    if (peer_dev < 0 || peer_dev == primary_dev || !reader) return true;
    if (top_k > 32) {
        err = "peer_tier: top_k > 32 unsupported";
        return false;
    }
    p_->peer_dev = peer_dev;
    p_->primary_dev = primary_dev;
    p_->n_blocks = n_blocks;
    p_->n_embd = n_embd;
    p_->n_expert = n_expert;
    p_->top_k = top_k;
    p_->expert_dim = expert_dim;
    p_->expert_ff = expert_ff;
    p_->swiglu_clamp = swiglu_clamp;
    p_->block_to_slot.assign(static_cast<std::size_t>(n_blocks), -1);
    p_->block_to_shexp.assign(static_cast<std::size_t>(n_blocks), -1);

    const bool dense_tp_en = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PEER_DENSE_TP");
        return !v || std::atoi(v) != 0;
    }();
    const bool want_lm_tp = dense_tp_en && [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PEER_LM_TP");
        return !v || std::atoi(v) != 0;
    }();
    const bool want_attn_tp = dense_tp_en && [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PEER_ATTN_TP");
        return !v || std::atoi(v) != 0;
    }();
    const bool want_shexp_tp = dense_tp_en && [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PEER_SHEXP_TP");
        return !v || std::atoi(v) != 0;
    }();

    int max_layers = -1;
    if (const char* v = std::getenv("STRATA_HY4_FLASH_PEER_MAX_LAYERS")) max_layers = std::atoi(v);

    std::size_t free_b = 0, total_b = 0;
    {
        ScopedDev dg(peer_dev);
        if (cudaFree(nullptr) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            err = "peer_tier: cannot initialize peer CUDA device " + std::to_string(peer_dev);
            return false;
        }
    }

    // Validate LM head TP eligibility (BF16 [n_embd, vocab] with vocab % 4 == 0)
    bool do_lm_tp = false;
    std::size_t lm0_bytes = 0, lm1_bytes = 0;
    if (want_lm_tp && lm_spec != nullptr && lm_spec->type == 30 &&
        lm_spec->n_embd == n_embd && (n_embd & 3) == 0 && lm_spec->vocab >= 8 && (lm_spec->vocab & 3) == 0) {
        const std::size_t expect = static_cast<std::size_t>(lm_spec->vocab) * lm_spec->n_embd * 2u;
        if (lm_spec->bytes == expect) {
            p_->vocab = lm_spec->vocab;
            p_->vocab0 = ((lm_spec->vocab * 52) / 100) & ~3;
            p_->vocab1 = lm_spec->vocab - p_->vocab0;
            lm0_bytes = static_cast<std::size_t>(p_->vocab0) * n_embd * 2u;
            lm1_bytes = static_cast<std::size_t>(p_->vocab1) * n_embd * 2u;
            do_lm_tp = true;
        }
    }

    // Validate Attn Gate + WO TP eligibility (Q8_0, all n_blocks present, attn_width % 64 == 0)
    bool do_attn_tp = false;
    std::size_t d1_attn_bytes = 0, d0_wo_bytes = 0;
    int max_aw = 0;
    if (want_attn_tp && attn_specs != nullptr && static_cast<int>(attn_specs->size()) == n_blocks &&
        (n_embd & 31) == 0 && n_embd <= 4096) {
        bool all_ok = true;
        for (int il = 0; il < n_blocks; ++il) {
            const auto& sp = (*attn_specs)[il];
            if (sp.block != il || sp.gate_type != 8 || sp.wo_type != 8 || (sp.attn_width & 63) != 0) {
                all_ok = false; break;
            }
            const std::size_t exp_gate = static_cast<std::size_t>(sp.attn_width) * (n_embd / 32) * 34u;
            const std::size_t exp_wo = static_cast<std::size_t>(n_embd) * (sp.attn_width / 32) * 34u;
            if (sp.gate_bytes != exp_gate || sp.wo_bytes != exp_wo) {
                all_ok = false; break;
            }
            const int h0 = ((sp.attn_width & 511) == 0) ? ((sp.attn_width * 9) / 16) : (sp.attn_width / 2);
            const int h1 = sp.attn_width - h0;
            const std::size_t wo0_b = static_cast<std::size_t>(n_embd) * (h0 / 32) * 34u;
            const std::size_t wo1_b = static_cast<std::size_t>(n_embd) * (h1 / 32) * 34u;
            d1_attn_bytes += align256(sp.gate_bytes) + align256(wo1_b);
            d0_wo_bytes += align256(wo0_b);
            max_aw = std::max(max_aw, sp.attn_width);
        }
        if (all_ok) do_attn_tp = true;
    }

    const std::size_t d1_dense_need = (do_lm_tp ? align256(lm1_bytes) : 0u) + (do_attn_tp ? d1_attn_bytes : 0u);
    const std::size_t d0_dense_need = (do_lm_tp ? align256(lm0_bytes) : 0u) + (do_attn_tp ? d0_wo_bytes : 0u);
    const std::size_t mmq_1k = latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, n_expert, top_k, 1024);
    const std::size_t dense_pf_reserve = do_attn_tp ? (96u << 20) : 0u;   // DenseGemm 80M (attn pf buffers alias mmq_1k!)
    const std::size_t reserve_mib = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_PEER_RESERVE_MIB");
        return v ? static_cast<std::size_t>(std::max(0, std::atoi(v))) : std::size_t(128);
    }();
    const std::size_t reserve_b = mmq_1k + dense_pf_reserve + (reserve_mib << 20);
    std::size_t budget = free_b > (reserve_b + d1_dense_need) ? (free_b - reserve_b - d1_dense_need) : 0u;
    if (d1_dense_need > 0 && free_b <= reserve_b + d1_dense_need + (512u << 20)) {
        // Peer GPU too small to hold Dense TP + MoE cleanly; disable Dense TP gracefully
        do_lm_tp = false;
        do_attn_tp = false;
        budget = free_b > (mmq_1k + (reserve_mib << 20)) ? (free_b - mmq_1k - (reserve_mib << 20)) : 0u;
    }
    if (const char* v = std::getenv("STRATA_HY4_FLASH_PEER_VRAM_GIB")) {
        const double gib = std::atof(v);
        if (gib >= 0.0) budget = std::min(budget, static_cast<std::size_t>(gib * 1024.0 * 1024.0 * 1024.0));
    }

    // Select MoE layers (heaviest first: all IQ3_S + as many IQ2_S as fit; keep last_moe_block on GPU 0).
    std::vector<PeerLayerSpec> chosen;
    std::size_t used = 0;
    if (max_layers != 0 && !candidates.empty()) {
        int last_moe_block = -1;
        for (const auto& c : candidates) last_moe_block = std::max(last_moe_block, c.block);
        std::vector<PeerLayerSpec> sorted = candidates;
        const char* sel_env = std::getenv("STRATA_HY4_FLASH_PEER_SELECT");
        const std::string sel_mode = sel_env ? sel_env : "late";
        std::sort(sorted.begin(), sorted.end(), [&sel_mode](const PeerLayerSpec& a, const PeerLayerSpec& b) {
            if (sel_mode == "early") return a.block < b.block;
            if (sel_mode == "late")  return a.block > b.block;
            const std::size_t sa = a.gate_per + a.up_per + a.down_per;
            const std::size_t sb = b.gate_per + b.up_per + b.down_per;
            if (sa != sb) return (sel_mode == "light") ? (sa < sb) : (sa > sb);
            return a.block < b.block;
        });
        for (const auto& c : sorted) {
            if (c.block == last_moe_block && sorted.size() > 1) continue;
            if (max_layers > 0 && static_cast<int>(chosen.size()) >= max_layers) break;
            const std::size_t need = align256(c.gate_per * n_expert) + align256(c.up_per * n_expert) +
                                     align256(c.down_per * n_expert);
            if (used + need > budget) continue;
            used += need;
            chosen.push_back(c);
        }
        std::sort(chosen.begin(), chosen.end(),
                  [](const PeerLayerSpec& a, const PeerLayerSpec& b) { return a.block < b.block; });
    }

    // Select Shadow shared_expert (gate+up+down) on GPU 1 for GPU-0 MoE blocks using leftover VRAM!
    // Never displaces a peer MoE layer: uses strictly (budget - used), ~344 MiB for 24 blocks!
    std::vector<PeerShexpSpec> chosen_shexp;
    std::size_t d1_shexp_bytes = 0;
    if (want_shexp_tp && shexp_specs != nullptr && !shexp_specs->empty() &&
        (n_embd & 3) == 0 && n_embd <= 4096 && (expert_ff & 31) == 0) {
        std::vector<uint8_t> is_peer_blk(static_cast<std::size_t>(n_blocks), 0);
        for (const auto& c : chosen) is_peer_blk[c.block] = 1;
        const std::size_t shexp_budget = budget > used ? (budget - used) : 0u;
        for (const auto& sp : *shexp_specs) {
            if (sp.block < 0 || sp.block >= n_blocks || is_peer_blk[sp.block]) continue;
            if (!own::mmvq_supported(sp.gate_type) || !own::mmvq_supported(sp.up_type) ||
                !own::mmvq_supported(sp.down_type)) continue;
            const std::size_t need = align256(sp.gate_bytes) + align256(sp.up_bytes) + align256(sp.down_bytes);
            if (d1_shexp_bytes + need > shexp_budget) continue;
            d1_shexp_bytes += need;
            chosen_shexp.push_back(sp);
        }
        std::sort(chosen_shexp.begin(), chosen_shexp.end(),
                  [](const PeerShexpSpec& a, const PeerShexpSpec& b) { return a.block < b.block; });
    }
    const bool do_shexp_tp = !chosen_shexp.empty();

    if (chosen.empty() && !do_lm_tp && !do_attn_tp && !do_shexp_tp) {
        std::fprintf(stderr, "HY4_FLASH_PEER_TIER dev=%d layers=0 free_mib=%zu reserve_mib=%zu\n",
                     peer_dev, free_b >> 20, reserve_b >> 20);
        return true;
    }

    const auto t_start = std::chrono::steady_clock::now();
    {
        int p0_lo = 0, p0_hi = 0;
        cudaDeviceGetStreamPriorityRange(&p0_lo, &p0_hi);
        cudaStreamCreateWithPriority(&p_->d0_attn_dma_stream, cudaStreamNonBlocking, p0_hi);
        cudaStreamCreateWithPriority(&p_->d0_moe_dma_stream, cudaStreamNonBlocking, p0_hi);
        cudaEventCreateWithFlags(&p_->d0_attn_f16_ready, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&p_->d0_gate0_ready, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&p_->d0_wo_in_ready, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&p_->d0_wo_out_ready, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&p_->d0_moe_in_ready[0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&p_->d0_moe_in_ready[1], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&p_->d0_moe_out_ready[0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&p_->d0_moe_out_ready[1], cudaEventDisableTiming);
    }
    if (cudaEventCreateWithFlags(&p_->primary_d2h_done[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&p_->primary_d2h_done[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&p_->primary_attn_d2h_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&p_->primary_wo_d2h_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&p_->primary_lm_d2h_done, cudaEventDisableTiming) != cudaSuccess) {
        p_->cleanup();
        err = "peer_tier: primary event create failed";
        return false;
    }

    p_->lm_tp_active = do_lm_tp;
    p_->attn_tp_active = do_attn_tp;
    p_->shexp_tp_active = do_shexp_tp;
    p_->max_attn_width = max_aw;
    p_->cur_q8_bytes = own::act_size(n_embd, 1);

    // Allocate GPU 0 dense TP arena (wo0 + ow0)
    if (d0_dense_need > 0 && (do_lm_tp || do_attn_tp)) {
        const std::size_t real_d0 = (do_lm_tp ? align256(lm0_bytes) : 0u) + (do_attn_tp ? d0_wo_bytes : 0u);
        if (cudaMalloc(&p_->d0_dense_arena, real_d0) != cudaSuccess) {
            p_->cleanup();
            err = "peer_tier: GPU0 dense TP arena allocation failed";
            return false;
        }
        p_->d0_dense_bytes = real_d0;
    }

    // Allocate GPU 1 streams, events, arenas, and decode scratch
    {
        own::prepare_decode_mv_device();
        ScopedDev dg(peer_dev);
        own::prepare_decode_mv_device();
        int prio_lo = 0, prio_hi = 0;
        cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        if (cudaStreamCreateWithFlags(&p_->decode_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithPriority(&p_->prefill_stream, cudaStreamNonBlocking, prio_hi) != cudaSuccess ||
            cudaStreamCreateWithPriority(&p_->moe_prefill_stream, cudaStreamNonBlocking, prio_lo) != cudaSuccess ||
            cudaEventCreateWithFlags(&p_->prefill_done[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&p_->prefill_done[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&p_->pf_gate_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&p_->pf_wo_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&p_->pf_lm_done, cudaEventDisableTiming) != cudaSuccess) {
            p_->cleanup();
            err = "peer_tier: peer stream/event create failed";
            return false;
        }
        if (used > 0) {
            if (cudaMalloc(&p_->d_weight_arena, used) != cudaSuccess) {
                p_->cleanup();
                err = "peer_tier: peer VRAM MoE arena allocation failed";
                return false;
            }
            p_->weight_arena_bytes = used;
        }
        const std::size_t real_d1 = (do_lm_tp ? align256(lm1_bytes) : 0u) + (do_attn_tp ? d1_attn_bytes : 0u) + (do_shexp_tp ? d1_shexp_bytes : 0u);
        if (real_d1 > 0) {
            if (cudaMalloc(&p_->d1_dense_arena, real_d1) != cudaSuccess) {
                p_->cleanup();
                err = "peer_tier: peer VRAM dense TP arena allocation failed";
                return false;
            }
            p_->d1_dense_bytes = real_d1;
        }

        // Unified GPU 1 decode scratch arena (MoE + LM head + Attn Gate/WO)
        const std::size_t sz_ids = align256(static_cast<std::size_t>(top_k) * sizeof(int32_t));
        const std::size_t sz_rw = align256(static_cast<std::size_t>(top_k) * sizeof(float));
        const std::size_t sz_in = align256(static_cast<std::size_t>(expert_dim) * sizeof(float));
        const std::size_t sz_q8i = align256(own::act_size(expert_dim, 1));
        const std::size_t sz_gu = align256(static_cast<std::size_t>(top_k) * expert_ff * sizeof(float));
        const std::size_t sz_q8f = align256(own::act_size(expert_ff, top_k));
        const std::size_t sz_parts = align256(static_cast<std::size_t>(top_k) * expert_dim * sizeof(float));
        const std::size_t sz_lat = align256(static_cast<std::size_t>(expert_dim) * sizeof(float));
        const std::size_t sz_srv = align256(std::max<std::size_t>(1, chosen.size()) * sizeof(uint32_t));
        const std::size_t sz_lm_red = do_lm_tp ? align256(static_cast<std::size_t>(n_embd) * sizeof(float)) : 0u;
        const std::size_t sz_lm_out = do_lm_tp ? align256(static_cast<std::size_t>(p_->vocab1) * sizeof(float)) : 0u;
        const std::size_t sz_lm_srv = do_lm_tp ? 256u : 0u;
        const std::size_t sz_q8cur = (do_attn_tp || do_shexp_tp) ? align256(p_->cur_q8_bytes) : 0u;
        const std::size_t sz_gbuf = do_attn_tp ? align256(static_cast<std::size_t>(max_aw) * sizeof(float)) : 0u;
        const std::size_t sz_q8wo = do_attn_tp ? align256(own::act_size(max_aw / 2, 1)) : 0u;
        const std::size_t sz_woout = (do_attn_tp || do_shexp_tp) ? align256(static_cast<std::size_t>(n_embd) * sizeof(float)) : 0u;
        const std::size_t sz_gsrv = do_attn_tp ? align256(static_cast<std::size_t>(n_blocks) * sizeof(uint32_t)) : 0u;
        const std::size_t sz_shsrv = do_shexp_tp ? align256(chosen_shexp.size() * sizeof(uint32_t)) : 0u;

        const std::size_t total_dec = sz_ids + sz_rw + sz_in + sz_q8i + 2 * sz_gu + sz_q8f + sz_parts + sz_lat +
                                      sz_srv + sz_lm_red + sz_lm_out + sz_lm_srv + sz_q8cur + sz_gbuf + sz_q8wo +
                                      sz_woout + 2 * sz_gsrv + sz_shsrv;
        if (cudaMalloc(&p_->d_dec_arena, total_dec) != cudaSuccess) {
            p_->cleanup();
            err = "peer_tier: peer decode scratch allocation failed";
            return false;
        }
        char* cur = static_cast<char*>(p_->d_dec_arena);
        p_->d_dec_ids = reinterpret_cast<int32_t*>(cur); cur += sz_ids;
        p_->d_dec_rw = reinterpret_cast<float*>(cur); cur += sz_rw;
        p_->d_dec_in = reinterpret_cast<float*>(cur); cur += sz_in;
        p_->d_dec_q8_in = cur; cur += sz_q8i;
        p_->d_dec_gate = reinterpret_cast<float*>(cur); cur += sz_gu;
        p_->d_dec_up = reinterpret_cast<float*>(cur); cur += sz_gu;
        p_->d_dec_q8_ff = cur; cur += sz_q8f;
        p_->d_dec_parts = reinterpret_cast<float*>(cur); cur += sz_parts;
        p_->d_dec_latent = reinterpret_cast<float*>(cur); cur += sz_lat;
        p_->d_dec_served = reinterpret_cast<uint32_t*>(cur); cur += sz_srv;
        cudaMemset(p_->d_dec_served, 0, sz_srv);
        if (do_lm_tp) {
            p_->d1_lm_reduced = reinterpret_cast<float*>(cur); cur += sz_lm_red;
            p_->d1_lm_out_dev = reinterpret_cast<float*>(cur); cur += sz_lm_out;
            p_->d1_lm_served = reinterpret_cast<uint32_t*>(cur); cur += sz_lm_srv;
            cudaMemset(p_->d1_lm_served, 0, sz_lm_srv);
        }
        if (do_attn_tp || do_shexp_tp) {
            p_->d1_q8_cur = cur; cur += sz_q8cur;
            p_->d1_wo_out_dev = reinterpret_cast<float*>(cur); cur += sz_woout;
        }
        if (do_attn_tp) {
            p_->d1_gate_buf = reinterpret_cast<float*>(cur); cur += sz_gbuf;
            p_->d1_q8_wo = cur; cur += sz_q8wo;
            p_->d_gate_served = reinterpret_cast<uint32_t*>(cur); cur += sz_gsrv;
            p_->d_wo_served = reinterpret_cast<uint32_t*>(cur); cur += sz_gsrv;
            cudaMemset(p_->d_gate_served, 0, sz_gsrv);
            cudaMemset(p_->d_wo_served, 0, sz_gsrv);
        }
        if (do_shexp_tp) {
            p_->d_shexp_served = reinterpret_cast<uint32_t*>(cur); cur += sz_shsrv;
            cudaMemset(p_->d_shexp_served, 0, sz_shsrv);
        }
    }

    // Double-buffered pinned staging for multi-shard parallel pread + H2D upload
    constexpr std::size_t kChunk = 32u << 20;
    void* stage[2] = {nullptr, nullptr};
    cudaEvent_t ev_stage[2] = {nullptr, nullptr};
    bool stage_ok = cudaHostAlloc(&stage[0], kChunk, cudaHostAllocPortable) == cudaSuccess &&
                    cudaHostAlloc(&stage[1], kChunk, cudaHostAllocPortable) == cudaSuccess;
    {
        ScopedDev dg(peer_dev);
        if (stage_ok) {
            stage_ok = cudaEventCreateWithFlags(&ev_stage[0], cudaEventDisableTiming) == cudaSuccess &&
                       cudaEventCreateWithFlags(&ev_stage[1], cudaEventDisableTiming) == cudaSuccess;
        }
    }
    if (!stage_ok) {
        if (stage[0]) cudaFreeHost(stage[0]);
        if (stage[1]) cudaFreeHost(stage[1]);
        {
            ScopedDev dg(peer_dev);
            if (ev_stage[0]) cudaEventDestroy(ev_stage[0]);
            if (ev_stage[1]) cudaEventDestroy(ev_stage[1]);
        }
        p_->cleanup();
        err = "peer_tier: staging allocation failed";
        return false;
    }

    int ring = 0;
    bool in_fl[2] = {false, false};
    auto upload_peer_blob = [&](void* dst, uint64_t off, std::size_t bytes) -> bool {
        auto* d = static_cast<char*>(dst);
        std::size_t pos = 0;
        while (pos < bytes) {
            const std::size_t take = std::min(kChunk, bytes - pos);
            if (in_fl[ring]) {
                ScopedDev dg(peer_dev);
                if (cudaEventSynchronize(ev_stage[ring]) != cudaSuccess) return false;
            }
            if (!pread_parallel_fn(reader, stage[ring], take, off + pos)) return false;
            {
                ScopedDev dg(peer_dev);
                if (cudaMemcpyAsync(d + pos, stage[ring], take, cudaMemcpyHostToDevice, p_->prefill_stream) != cudaSuccess ||
                    cudaEventRecord(ev_stage[ring], p_->prefill_stream) != cudaSuccess)
                    return false;
            }
            in_fl[ring] = true;
            ring ^= 1;
            pos += take;
        }
        return true;
    };

    auto upload_primary_blob = [&](void* dst, uint64_t off, std::size_t bytes) -> bool {
        auto* d = static_cast<char*>(dst);
        std::size_t pos = 0;
        while (pos < bytes) {
            const std::size_t take = std::min(kChunk, bytes - pos);
            if (in_fl[ring]) {
                ScopedDev dg(peer_dev);
                if (cudaEventSynchronize(ev_stage[ring]) != cudaSuccess) return false;
                in_fl[ring] = false;
            }
            if (!pread_parallel_fn(reader, stage[ring], take, off + pos)) return false;
            if (cudaMemcpy(d + pos, stage[ring], take, cudaMemcpyHostToDevice) != cudaSuccess) return false;
            pos += take;
        }
        return true;
    };

    const unsigned mflags = cudaHostAllocMapped | cudaHostAllocPortable;
    bool upload_ok = true;
    char* d0_dense_ptr = static_cast<char*>(p_->d0_dense_arena);
    char* d1_dense_ptr = static_cast<char*>(p_->d1_dense_arena);

    // 1. Upload 50/50 split LM head (output.weight BF16)
    if (do_lm_tp && upload_ok) {
        p_->d0_ow0 = reinterpret_cast<uint16_t*>(d0_dense_ptr); d0_dense_ptr += align256(lm0_bytes);
        p_->d1_ow1 = reinterpret_cast<uint16_t*>(d1_dense_ptr); d1_dense_ptr += align256(lm1_bytes);
        if (!upload_primary_blob(p_->d0_ow0, lm_spec->off, lm0_bytes) ||
            !upload_peer_blob(p_->d1_ow1, lm_spec->off + lm0_bytes, lm1_bytes)) {
            upload_ok = false;
        }
        if (upload_ok) {
            const std::size_t in_b = static_cast<std::size_t>(n_embd) * sizeof(float);
            const std::size_t out_b = static_cast<std::size_t>(p_->vocab1) * sizeof(float);
            if (cudaHostAlloc(&p_->h_lm_mb, sizeof(PeerSignalMailbox), mflags) != cudaSuccess ||
                cudaHostAlloc(&p_->h_lm_in, in_b, mflags) != cudaSuccess ||
                cudaHostAlloc(&p_->h_lm_out, out_b, mflags) != cudaSuccess) {
                upload_ok = false;
            } else {
                std::memset(p_->h_lm_mb, 0, sizeof(PeerSignalMailbox));
                if (cudaHostGetDevicePointer(&p_->d0_lm_mb, p_->h_lm_mb, 0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&p_->d0_lm_in, p_->h_lm_in, 0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&p_->d0_lm_out, p_->h_lm_out, 0) != cudaSuccess) {
                    upload_ok = false;
                } else {
                    ScopedDev dg(peer_dev);
                    if (cudaHostGetDevicePointer(&p_->d1_lm_mb, p_->h_lm_mb, 0) != cudaSuccess ||
                        cudaHostGetDevicePointer(&p_->d1_lm_in, p_->h_lm_in, 0) != cudaSuccess ||
                        cudaHostGetDevicePointer(&p_->d1_lm_out, p_->h_lm_out, 0) != cudaSuccess) {
                        upload_ok = false;
                    }
                }
            }
        }
    }

    // 2. Upload Shadow attn_gate (GPU 1) + 50/50 split attn_output (wo0 GPU 0, wo1 GPU 1)
    if (do_attn_tp && upload_ok) {
        p_->attn_blocks.resize(static_cast<std::size_t>(n_blocks));
        std::size_t max_wo_bytes = 0;
        for (const auto& sp : *attn_specs) max_wo_bytes = std::max(max_wo_bytes, sp.wo_bytes);
        std::vector<uint8_t> wo_raw(max_wo_bytes);
        uint8_t* h_wo0 = nullptr;
        uint8_t* h_wo1 = nullptr;
        if (cudaHostAlloc(&h_wo0, max_wo_bytes, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc(&h_wo1, max_wo_bytes, cudaHostAllocPortable) != cudaSuccess) {
            upload_ok = false;
        }
        if (upload_ok) {
            ScopedDev dg(peer_dev);
            cudaStreamSynchronize(p_->prefill_stream);
            in_fl[0] = in_fl[1] = false;
        }
        for (int il = 0; il < n_blocks && upload_ok; ++il) {
            const auto& sp = (*attn_specs)[il];
            auto& ab = p_->attn_blocks[il];
            ab.block = il;
            ab.attn_width = sp.attn_width;
            ab.half0 = ((sp.attn_width & 511) == 0) ? ((sp.attn_width * 9) / 16) : (sp.attn_width / 2);
            ab.half1 = sp.attn_width - ab.half0;
            ab.gate_type = sp.gate_type;
            ab.wo_type = sp.wo_type;
            const std::size_t row_b = sp.wo_bytes / static_cast<std::size_t>(n_embd);
            const std::size_t h0_row_b = static_cast<std::size_t>(ab.half0 / 32) * 34u;
            const std::size_t h1_row_b = static_cast<std::size_t>(ab.half1 / 32) * 34u;
            const std::size_t wo0_b = static_cast<std::size_t>(n_embd) * h0_row_b;
            const std::size_t wo1_b = static_cast<std::size_t>(n_embd) * h1_row_b;
            ab.d1_gate = d1_dense_ptr; d1_dense_ptr += align256(sp.gate_bytes);
            ab.d1_wo1 = d1_dense_ptr;  d1_dense_ptr += align256(wo1_b);
            ab.d0_wo0 = d0_dense_ptr;  d0_dense_ptr += align256(wo0_b);

            if (!upload_peer_blob(ab.d1_gate, sp.gate_off, sp.gate_bytes)) { upload_ok = false; break; }
            if (!pread_parallel_fn(reader, wo_raw.data(), sp.wo_bytes, sp.wo_off)) { upload_ok = false; break; }
            {
                constexpr int kT = 8;
                std::vector<std::thread> ts;
                ts.reserve(kT);
                for (int t = 0; t < kT; ++t) {
                    const int r0 = (n_embd * t) / kT;
                    const int r1 = (n_embd * (t + 1)) / kT;
                    ts.emplace_back([&, r0, r1]() {
                        for (int r = r0; r < r1; ++r) {
                            const uint8_t* src = wo_raw.data() + static_cast<std::size_t>(r) * row_b;
                            std::memcpy(h_wo0 + static_cast<std::size_t>(r) * h0_row_b, src, h0_row_b);
                            std::memcpy(h_wo1 + static_cast<std::size_t>(r) * h1_row_b, src + h0_row_b, h1_row_b);
                        }
                    });
                }
                for (auto& th : ts) th.join();
            }
            if (cudaMemcpy(ab.d0_wo0, h_wo0, wo0_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                upload_ok = false; break;
            }
            {
                ScopedDev dg(peer_dev);
                if (cudaMemcpyAsync(ab.d1_wo1, h_wo1, wo1_b, cudaMemcpyHostToDevice, p_->prefill_stream) != cudaSuccess ||
                    cudaStreamSynchronize(p_->prefill_stream) != cudaSuccess) {
                    upload_ok = false; break;
                }
            }

            // Allocate mapped portable mailboxes + transfer buffers for block il
            const std::size_t q8_b = align256(p_->cur_q8_bytes);
            const std::size_t hf0_b = static_cast<std::size_t>(ab.half0) * sizeof(float);
            const std::size_t hf1_b = static_cast<std::size_t>(ab.half1) * sizeof(float);
            const std::size_t em_b = static_cast<std::size_t>(n_embd) * sizeof(float);
            if (cudaHostAlloc(&ab.h_gate_mb, sizeof(PeerSignalMailbox), mflags) != cudaSuccess ||
                cudaHostAlloc(&ab.h_gate_in, q8_b, mflags) != cudaSuccess ||
                cudaHostAlloc(&ab.h_gate_out0, hf0_b, mflags) != cudaSuccess ||
                cudaHostAlloc(&ab.h_wo_mb, sizeof(PeerSignalMailbox), mflags) != cudaSuccess ||
                cudaHostAlloc(&ab.h_wo_in, hf1_b, mflags) != cudaSuccess ||
                cudaHostAlloc(&ab.h_wo_out, em_b, mflags) != cudaSuccess) {
                upload_ok = false; break;
            }
            std::memset(ab.h_gate_mb, 0, sizeof(PeerSignalMailbox));
            std::memset(ab.h_wo_mb, 0, sizeof(PeerSignalMailbox));
            if (cudaHostGetDevicePointer(&ab.d0_gate_mb, ab.h_gate_mb, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&ab.d0_gate_in, ab.h_gate_in, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&ab.d0_gate_out0, ab.h_gate_out0, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&ab.d0_wo_mb, ab.h_wo_mb, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&ab.d0_wo_in, ab.h_wo_in, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&ab.d0_wo_out, ab.h_wo_out, 0) != cudaSuccess) {
                upload_ok = false; break;
            }
            {
                ScopedDev dg(peer_dev);
                if (cudaHostGetDevicePointer(&ab.d1_gate_mb, ab.h_gate_mb, 0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&ab.d1_gate_in, ab.h_gate_in, 0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&ab.d1_gate_out0, ab.h_gate_out0, 0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&ab.d1_wo_mb, ab.h_wo_mb, 0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&ab.d1_wo_in, ab.h_wo_in, 0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&ab.d1_wo_out, ab.h_wo_out, 0) != cudaSuccess) {
                    upload_ok = false; break;
                }
            }
        }
        if (h_wo0) cudaFreeHost(h_wo0);
        if (h_wo1) cudaFreeHost(h_wo1);
    }

    // 2b. Upload Shadow shared_expert weights for GPU-0 MoE blocks to GPU 1
    if (do_shexp_tp && upload_ok) {
        p_->shexp_slots.resize(chosen_shexp.size());
        const std::size_t q8_b = align256(p_->cur_q8_bytes);
        const std::size_t em_b = static_cast<std::size_t>(n_embd) * sizeof(float);
        for (std::size_t i = 0; i < chosen_shexp.size() && upload_ok; ++i) {
            const auto& sp = chosen_shexp[i];
            auto& sh = p_->shexp_slots[i];
            sh.block = sp.block;
            sh.gate_type = sp.gate_type; sh.up_type = sp.up_type; sh.down_type = sp.down_type;
            p_->block_to_shexp[sp.block] = static_cast<int>(i);

            sh.d1_gate = d1_dense_ptr; d1_dense_ptr += align256(sp.gate_bytes);
            sh.d1_up = d1_dense_ptr;   d1_dense_ptr += align256(sp.up_bytes);
            sh.d1_down = d1_dense_ptr; d1_dense_ptr += align256(sp.down_bytes);

            if (!upload_peer_blob(sh.d1_gate, sp.gate_off, sp.gate_bytes) ||
                !upload_peer_blob(sh.d1_up, sp.up_off, sp.up_bytes) ||
                !upload_peer_blob(sh.d1_down, sp.down_off, sp.down_bytes)) {
                upload_ok = false; break;
            }
            if (cudaHostAlloc(&sh.h_mb, sizeof(PeerSignalMailbox), mflags) != cudaSuccess ||
                cudaHostAlloc(&sh.h_in, q8_b, mflags) != cudaSuccess ||
                cudaHostAlloc(&sh.h_out, em_b, mflags) != cudaSuccess) {
                upload_ok = false; break;
            }
            std::memset(sh.h_mb, 0, sizeof(PeerSignalMailbox));
            if (cudaHostGetDevicePointer(&sh.d0_mb, sh.h_mb, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&sh.d0_in, sh.h_in, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&sh.d0_out, sh.h_out, 0) != cudaSuccess) {
                upload_ok = false; break;
            }
            {
                ScopedDev dg(peer_dev);
                if (cudaHostGetDevicePointer(&sh.d1_mb, sh.h_mb, 0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&sh.d1_in, sh.h_in, 0) != cudaSuccess ||
                    cudaHostGetDevicePointer(&sh.d1_out, sh.h_out, 0) != cudaSuccess) {
                    upload_ok = false; break;
                }
            }
            sh.handle.block = sp.block;
            sh.handle.ctx = p_.get();
            sh.handle.kick = &Impl::shexp_kick_cb;
            sh.handle.receive_post_rms = &Impl::shexp_receive_post_rms_cb;
            sh.handle.receive_add_rms = &Impl::shexp_receive_add_rms_cb;
        }
    }

    // 3. Upload full MoE layers to GPU 1
    p_->layers.resize(chosen.size());
    char* wptr = static_cast<char*>(p_->d_weight_arena);
    const std::size_t vec_b = static_cast<std::size_t>(expert_dim) * sizeof(float);
    for (std::size_t i = 0; i < chosen.size() && upload_ok; ++i) {
        const auto& c = chosen[i];
        auto& ls = p_->layers[i];
        ls.block = c.block;
        ls.gate_type = c.gate_type; ls.up_type = c.up_type; ls.down_type = c.down_type;
        ls.gate_per = c.gate_per;   ls.up_per = c.up_per;   ls.down_per = c.down_per;
        ls.gate_off = c.gate_off;   ls.up_off = c.up_off;   ls.down_off = c.down_off;
        p_->block_to_slot[c.block] = static_cast<int>(i);

        const std::size_t gb = c.gate_per * n_expert;
        const std::size_t ub = c.up_per * n_expert;
        const std::size_t db = c.down_per * n_expert;
        ls.slot_bytes = align256(gb) + align256(ub) + align256(db);
        ls.d_gate = wptr; wptr += align256(gb);
        ls.d_up = wptr;   wptr += align256(ub);
        ls.d_down = wptr; wptr += align256(db);

        if (!upload_peer_blob(ls.d_gate, c.gate_off, gb) ||
            !upload_peer_blob(ls.d_up, c.up_off, ub) ||
            !upload_peer_blob(ls.d_down, c.down_off, db)) {
            upload_ok = false;
            break;
        }
        if (cudaHostAlloc(&ls.h_mailbox, sizeof(PeerDecodeMailbox), mflags) != cudaSuccess ||
            cudaHostAlloc(&ls.h_in, vec_b, mflags) != cudaSuccess ||
            cudaHostAlloc(&ls.h_out, vec_b, mflags) != cudaSuccess) {
            upload_ok = false; break;
        }
        std::memset(ls.h_mailbox, 0, sizeof(PeerDecodeMailbox));
        if (cudaHostGetDevicePointer(&ls.handle.mailbox_dev0, ls.h_mailbox, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&ls.handle.host_in_dev0, ls.h_in, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&ls.handle.host_out_dev0, ls.h_out, 0) != cudaSuccess) {
            upload_ok = false; break;
        }
        {
            ScopedDev dg(peer_dev);
            if (cudaHostGetDevicePointer(&ls.d1_mailbox, ls.h_mailbox, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&ls.d1_in, ls.h_in, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&ls.d1_out, ls.h_out, 0) != cudaSuccess) {
                upload_ok = false; break;
            }
        }
        ls.handle.block = c.block;
        ls.handle.ctx = p_.get();
        ls.handle.prefill_begin = &Impl::prefill_begin_cb;
        ls.handle.prefill_end = &Impl::prefill_end_cb;
    }

    {
        ScopedDev dg(peer_dev);
        if (upload_ok && cudaStreamSynchronize(p_->prefill_stream) != cudaSuccess) upload_ok = false;
        cudaEventDestroy(ev_stage[0]);
        cudaEventDestroy(ev_stage[1]);
    }
    cudaFreeHost(stage[0]);
    cudaFreeHost(stage[1]);

    if (!upload_ok) {
        p_->cleanup();
        err = "peer_tier: weight upload or mailbox allocation failed";
        return false;
    }

    // #12341: Preallocate MoE 1024-token scratch FIRST so ensure_attn_prefill_buffers() can
    // alias d_pf_mmq_scratch when peer VRAM is tight instead of stealing headroom before MoE alloc.
    if (!chosen.empty() && !p_->ensure_prefill_buffers(1024)) {
        std::fprintf(stderr, "HY4_FLASH_PEER_TIER warning: 1024-token MoE prefill scratch prealloc failed\n");
    }
    if (do_attn_tp && !p_->ensure_attn_prefill_buffers(1024)) {
        std::fprintf(stderr, "HY4_FLASH_PEER_TIER warning: 1024-token attn prefill scratch prealloc failed\n");
    }
    // #12333: Preallocate multi-row LM prefill buffers during init so DFly rounds never trigger
    // lazy cudaMalloc/cudaHostAlloc mid-request.
    if (do_lm_tp && !p_->ensure_lm_prefill_buffers(true)) {
        std::fprintf(stderr, "HY4_FLASH_PEER_TIER warning: LM prefill scratch prealloc failed\n");
    }

    if (do_attn_tp && own::sm120_allreduce_enabled()) {
        if (p_->sm120_ar.init(primary_dev, peer_dev, /*max_rows=*/8, /*try_peer=*/true)) {
            p_->sm120_ar_active = true;
            std::fprintf(stderr, "HY4_FLASH_PEER_SM120_AR active: dev0=%d dev1=%d transport=%s\n",
                         primary_dev, peer_dev, p_->sm120_ar.using_peer() ? "peer" : "pinned");
        }
    }

    p_->stop_flag.store(false, std::memory_order_relaxed);
    p_->worker = std::thread([impl = p_.get()] { impl->worker_loop(); });

    const double upload_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    const std::size_t total_up = used + p_->d1_dense_bytes + p_->d0_dense_bytes;
    std::fprintf(stderr,
                 "HY4_FLASH_PEER_TIER dev=%d layers=%zu/%zu moe=%.2fGiB dense_tp=(lm:%d attn:%d shexp:%zu d1=%.2fGiB d0=%.2fGiB) "
                 "upload_ms=%.1f (%.1f GB/s) blocks=[%d..%d]\n",
                 peer_dev, chosen.size(), candidates.size(),
                 static_cast<double>(used) / (1024.0 * 1024.0 * 1024.0),
                 do_lm_tp ? 1 : 0, do_attn_tp ? 1 : 0, chosen_shexp.size(),
                 static_cast<double>(p_->d1_dense_bytes) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(p_->d0_dense_bytes) / (1024.0 * 1024.0 * 1024.0),
                 upload_ms, (static_cast<double>(total_up) / 1e9) / std::max(1e-3, upload_ms / 1e3),
                 chosen.empty() ? -1 : chosen.front().block,
                 chosen.empty() ? -1 : chosen.back().block);
    return true;
}

bool PeerExpertTier::active() const noexcept {
    return !p_->layers.empty() || p_->lm_tp_active || p_->attn_tp_active || p_->shexp_tp_active;
}
bool PeerExpertTier::has_block(int block) const noexcept {
    return block >= 0 && block < p_->n_blocks && p_->block_to_slot[block] >= 0;
}
bool PeerExpertTier::has_lm_head_tp() const noexcept { return p_->lm_tp_active; }
bool PeerExpertTier::has_attn_tp() const noexcept { return p_->attn_tp_active; }
bool PeerExpertTier::has_shexp(int block) const noexcept {
    return p_->shexp_tp_active && block >= 0 && block < p_->n_blocks && p_->block_to_shexp[block] >= 0;
}
bool PeerExpertTier::has_shexp_tp() const noexcept { return p_->shexp_tp_active; }
int PeerExpertTier::layer_count() const noexcept { return static_cast<int>(p_->layers.size()); }
std::size_t PeerExpertTier::vram_bytes() const noexcept { return p_->weight_arena_bytes + p_->d1_dense_bytes; }
const PeerLayerHandle* PeerExpertTier::handle(int block) const noexcept {
    if (!has_block(block)) return nullptr;
    return &p_->layers[p_->block_to_slot[block]].handle;
}
const PeerShexpHandle* PeerExpertTier::shexp_handle(int block) const noexcept {
    if (!has_shexp(block)) return nullptr;
    return &p_->shexp_slots[p_->block_to_shexp[block]].handle;
}

void PeerExpertTier::lm_head_decode(const float* reduced_d0, float* logits_d0, void* stream0) const {
    auto st0 = static_cast<cudaStream_t>(stream0);
    peer_sig_publish_f4_k<<<1, 256, 0, st0>>>(p_->d0_lm_mb, reduced_d0, p_->d0_lm_in, p_->n_embd);
    own::bf16_gemv_cols(reduced_d0, p_->d0_ow0, logits_d0, p_->n_embd, p_->vocab0, 1, stream0);
    peer_sig_wait_k<<<1, 32, 0, st0>>>(p_->d0_lm_mb);
    peer_copy_f4_k<<<32, 256, 0, st0>>>(p_->d0_lm_out, logits_d0 + p_->vocab0, p_->vocab1);
}

bool PeerExpertTier::lm_head_prefill(const float* reduced_d0, float* logits_d0, int logits_rows, void* stream0) const {
    if (!p_->lm_tp_active || logits_rows <= 0) return false;
    auto st0 = static_cast<cudaStream_t>(stream0);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st0, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        std::fprintf(stderr, "HY4_FLASH_PEER_TIER error: lm_head_prefill called during stream capture (rows=%d)\n",
                     logits_rows);
        return false;
    }
    p_->enter_prefill();
    p_->sync_decode_if_dirty();
    const bool multi = logits_rows > 1;
    if (!p_->ensure_lm_prefill_buffers(multi)) {
        std::fprintf(stderr, "HY4_FLASH_PEER_TIER error: ensure_lm_prefill_buffers(multi=%d) failed (cudaErr=%d)\n",
                     multi ? 1 : 0, (int) cudaGetLastError());
        p_->leave_prefill();
        return false;
    }
    const bool async_ev = peer_async_sync_enabled();
    bool ok = true;
    for (int r0 = 0; r0 < logits_rows && ok; r0 += Impl::kLmPfBatch) {
        const int b = std::min(Impl::kLmPfBatch, logits_rows - r0);
        const float* x_in = reduced_d0 + static_cast<std::size_t>(r0) * p_->n_embd;
        const std::size_t in_b = static_cast<std::size_t>(b) * p_->n_embd * sizeof(float);
        const std::size_t out1_b = static_cast<std::size_t>(b) * p_->vocab1 * sizeof(float);
        if (cudaMemcpyAsync(p_->h_pf_lm_in, x_in, in_b, cudaMemcpyDeviceToHost, st0) != cudaSuccess ||
            cudaEventRecord(p_->primary_lm_d2h_done, st0) != cudaSuccess ||
            (!async_ev && cudaEventSynchronize(p_->primary_lm_d2h_done) != cudaSuccess)) {
            ok = false; break;
        }
        {
            ScopedDev dg(p_->peer_dev);
            if ((async_ev && cudaStreamWaitEvent(p_->prefill_stream, p_->primary_lm_d2h_done, 0) != cudaSuccess) ||
                cudaMemcpyAsync(p_->d1_pf_lm_in, p_->h_pf_lm_in, in_b, cudaMemcpyHostToDevice, p_->prefill_stream) != cudaSuccess) {
                ok = false;
            } else {
                own::bf16_gemv_cols(p_->d1_pf_lm_in, p_->d1_ow1, p_->d1_pf_lm_out, p_->n_embd, p_->vocab1, b, p_->prefill_stream);
                if (cudaMemcpyAsync(p_->h_pf_lm_out, p_->d1_pf_lm_out, out1_b, cudaMemcpyDeviceToHost, p_->prefill_stream) != cudaSuccess ||
                    cudaEventRecord(p_->pf_lm_done, p_->prefill_stream) != cudaSuccess) {
                    ok = false;
                }
            }
        }
        if (!ok) break;
        if (!multi) {
            own::bf16_gemv_cols(x_in, p_->d0_ow0, logits_d0, p_->n_embd, p_->vocab0, 1, stream0);
        } else {
            own::bf16_gemv_cols(x_in, p_->d0_ow0, p_->d0_pf_lm_tmp0, p_->n_embd, p_->vocab0, b, stream0);
            peer_scatter_2d_k<<<grid_256(static_cast<long long>(b) * p_->vocab0), 256, 0, st0>>>(
                p_->d0_pf_lm_tmp0, logits_d0 + static_cast<std::size_t>(r0) * p_->vocab, b, p_->vocab0, p_->vocab, 0);
        }
        if (async_ev) {
            if (cudaStreamWaitEvent(st0, p_->pf_lm_done, 0) != cudaSuccess) { ok = false; break; }
        } else {
            ScopedDev dg(p_->peer_dev);
            if (cudaEventSynchronize(p_->pf_lm_done) != cudaSuccess) { ok = false; break; }
        }
        if (!multi) {
            if (cudaMemcpyAsync(logits_d0 + p_->vocab0, p_->h_pf_lm_out, out1_b, cudaMemcpyHostToDevice, st0) != cudaSuccess)
                ok = false;
        } else {
            if (cudaMemcpyAsync(p_->d0_pf_lm_tmp1, p_->h_pf_lm_out, out1_b, cudaMemcpyHostToDevice, st0) != cudaSuccess) {
                ok = false; break;
            }
            peer_scatter_2d_k<<<grid_256(static_cast<long long>(b) * p_->vocab1), 256, 0, st0>>>(
                p_->d0_pf_lm_tmp1, logits_d0 + static_cast<std::size_t>(r0) * p_->vocab, b, p_->vocab1, p_->vocab, p_->vocab0);
        }
    }
    p_->leave_prefill();
    return ok;
}

void PeerExpertTier::attn_gate_decode_kick(int block, const void* cur_q8_d0, void* stream0) const {
    const auto& ab = p_->attn_blocks[block];
    auto st0 = static_cast<cudaStream_t>(stream0);
    peer_sig_publish_u4_k<<<1, 256, 0, st0>>>(ab.d0_gate_mb, cur_q8_d0, ab.d0_gate_in,
                                              static_cast<int>(p_->cur_q8_bytes));
}

void PeerExpertTier::attn_wo_decode_fused(int block, const float* kqv_d0, const float* pan_d0,
                                          const float* residual_d0, const float* post_d0, float rms_eps,
                                          float* attn_out_d0, void* q8_wo0_d0, float* next_d0, void* stream0) const {
    const auto& ab = p_->attn_blocks[block];
    auto st0 = static_cast<cudaStream_t>(stream0);
    // 1. Multi-block coalesced PCIe copy of kqv[half0..full) + 1-warp signal wo1 & confirm shadow gate0 ready!
    peer_copy_f4_k<<<8, 256, 0, st0>>>(kqv_d0 + ab.half0, ab.d0_wo_in, ab.half1);
    peer_wo_sig_and_wait_gate_k<<<1, 32, 0, st0>>>(ab.d0_wo_mb, ab.d0_gate_mb);
    // 2. Fused sigmoid(gate0) * kqv[0..half0) -> Q8_1
    const unsigned nblk_q = static_cast<unsigned>(((ab.half0 >> 5) + 7) / 8);
    peer_sigmoid_gate_quant_warp_k<<<nblk_q, 256, 0, st0>>>(
        kqv_d0, ab.d0_gate_out0, static_cast<char*>(q8_wo0_d0), ab.half0, own::row_dsz(ab.half0));
    // 3. GPU 0 9/16 slice of attn_output (runs 100% in parallel with GPU 1's 7/16 slice!)
    own::mmvq(ab.wo_type, ab.d0_wo0, q8_wo0_d0, attn_out_d0, ab.half0, p_->n_embd, 1, stream0);
    // 4. Fused spin-wait wo1 (0us wait!) + (wo0 + wo1) + 1-sync RMS norm (* pan) + 4-stream hc_post!
    if (p_->sm120_ar_active) {
        (void) p_->sm120_ar.launch(0, attn_out_d0, nullptr, pan_d0, attn_out_d0, nullptr,
                                   1, p_->n_embd, rms_eps, stream0, false);
        peer_wo_post_rms_only_k<<<1, 512, 0, st0>>>(
            attn_out_d0, pan_d0, residual_d0, post_d0, next_d0, p_->n_embd, rms_eps);
    } else {
        peer_wo_receive_post_rms_k<<<1, 512, 0, st0>>>(
            ab.d0_wo_mb, attn_out_d0, ab.d0_wo_out, pan_d0, residual_d0, post_d0, next_d0, p_->n_embd, rms_eps);
    }
}

bool PeerExpertTier::attn_gate_prefill_begin(int block, const float* reduced_d0, const void* /*cur_q8_d0*/,
                                             int n_tok, void* stream0) const {
    if (!p_->attn_tp_active || block < 0 || block >= p_->n_blocks || n_tok <= 0) return false;
    const auto& ab = p_->attn_blocks[block];
    p_->enter_prefill();
    p_->sync_decode_if_dirty();
    if (!p_->ensure_attn_prefill_buffers(n_tok)) {
        std::fprintf(stderr, "HY4_FLASH_PEER_TIER error: ensure_attn_prefill_buffers(n_tok=%d) failed at block=%d (cudaErr=%d)\n",
                     n_tok, block, (int) cudaGetLastError());
        p_->leave_prefill();
        return false;
    }
    const bool use_gemm = (n_tok > gemm_t()) && (p_->d1_dense_gemm != nullptr) && !mat_decode_equivalent();
    const std::size_t red_b = static_cast<std::size_t>(n_tok) * p_->n_embd * (use_gemm ? sizeof(uint16_t) : sizeof(float));
    const std::size_t half0_b = static_cast<std::size_t>(n_tok) * ab.half0 * (use_gemm ? sizeof(uint16_t) : sizeof(float));
    const bool async_ev = peer_async_sync_enabled();
    auto st0 = static_cast<cudaStream_t>(stream0);
    const long long ne_red = static_cast<long long>(n_tok) * p_->n_embd;
    if (use_gemm) {
        peer_to_f16_k<<<grid_256(ne_red), 256, 0, st0>>>(
            reduced_d0, reinterpret_cast<__half*>(p_->d0_pf_f16), ne_red);
    }
    const bool use_d0_dma = async_ev && use_gemm &&
                            p_->d0_attn_dma_stream != nullptr && p_->d0_pf_gate0 != nullptr &&
                            p_->d0_pf_wo_in_tmp != nullptr && p_->d0_pf_wo_out != nullptr;
    const void* d0_src = use_gemm ? static_cast<const void*>(p_->d0_pf_f16) : static_cast<const void*>(reduced_d0);
    cudaStream_t ag_d2h_st = use_d0_dma ? p_->d0_attn_dma_stream : st0;
    if (use_d0_dma &&
        (cudaEventRecord(p_->d0_attn_f16_ready, st0) != cudaSuccess ||
         cudaStreamWaitEvent(p_->d0_attn_dma_stream, p_->d0_attn_f16_ready, 0) != cudaSuccess)) {
        p_->leave_prefill();
        return false;
    }
    if (cudaMemcpyAsync(p_->h_pf_reduced, d0_src, red_b, cudaMemcpyDeviceToHost, ag_d2h_st) != cudaSuccess ||
        cudaEventRecord(p_->primary_attn_d2h_done, ag_d2h_st) != cudaSuccess ||
        (!async_ev && cudaEventSynchronize(p_->primary_attn_d2h_done) != cudaSuccess)) {
        p_->leave_prefill();
        return false;
    }
    bool ok = true;
    {
        ScopedDev dg(p_->peer_dev);
        void* d1_dst = use_gemm ? static_cast<void*>(p_->d1_pf_f16) : static_cast<void*>(p_->d1_pf_reduced);
        if ((async_ev && cudaStreamWaitEvent(p_->prefill_stream, p_->primary_attn_d2h_done, 0) != cudaSuccess) ||
            cudaMemcpyAsync(d1_dst, p_->h_pf_reduced, red_b, cudaMemcpyHostToDevice, p_->prefill_stream) != cudaSuccess) {
            ok = false;
        }
        if (ok) {
            if (use_gemm) {
                if (!p_->d1_dense_gemm->native(p_->d1_pf_f16, ab.gate_type, ab.d1_gate, p_->d1_pf_gate,
                                               n_tok, ab.attn_width, p_->n_embd)) {
                    ok = false;
                }
            } else {
                own::quantize_act(p_->d1_pf_reduced, p_->d1_pf_q8, p_->n_embd, n_tok, p_->prefill_stream);
                own::mmvq(ab.gate_type, ab.d1_gate, p_->d1_pf_q8, p_->d1_pf_gate, p_->n_embd, ab.attn_width, n_tok,
                          p_->prefill_stream);
            }
        }
        if (ok) {
            const long long nh = static_cast<long long>(n_tok) * ab.half0;
            if (use_gemm) {
                peer_extract_half_bf16_k<<<grid_256(nh), 256, 0, p_->prefill_stream>>>(
                    p_->d1_pf_gate, reinterpret_cast<__nv_bfloat16*>(p_->d1_pf_gate0), n_tok, ab.attn_width, 0, ab.half0);
            } else {
                peer_extract_half_k<<<grid_256(nh), 256, 0, p_->prefill_stream>>>(
                    p_->d1_pf_gate, p_->d1_pf_gate0, n_tok, ab.attn_width, 0, ab.half0);
            }
            if (cudaMemcpyAsync(p_->h_pf_gate0, p_->d1_pf_gate0, half0_b, cudaMemcpyDeviceToHost, p_->prefill_stream) != cudaSuccess ||
                cudaEventRecord(p_->pf_gate_done, p_->prefill_stream) != cudaSuccess) {
                ok = false;
            }
        }
    }
    // Pre-stage gate0 (18 MiB) back into GPU 0 HBM asynchronously during mla_tc_kernel (~5ms free window)!
    if (ok && use_d0_dma) {
        if (cudaStreamWaitEvent(p_->d0_attn_dma_stream, p_->pf_gate_done, 0) != cudaSuccess ||
            cudaMemcpyAsync(p_->d0_pf_gate0, p_->h_pf_gate0, half0_b, cudaMemcpyHostToDevice, p_->d0_attn_dma_stream) != cudaSuccess ||
            cudaEventRecord(p_->d0_gate0_ready, p_->d0_attn_dma_stream) != cudaSuccess) {
            ok = false;
        }
    }
    if (!ok) p_->leave_prefill();
    return ok;
}

bool PeerExpertTier::attn_wo_prefill(int block, float* kqv_d0, const float* pan_d0, int n_tok, float rms_eps,
                                     float* attn_out_d0, void* o_sc_d0, MatCtx* mc, void* stream0) const {
    if (!p_->attn_tp_active || block < 0 || block >= p_->n_blocks || n_tok <= 0) {
        p_->leave_prefill();
        return false;
    }
    const auto& ab = p_->attn_blocks[block];
    auto st0 = static_cast<cudaStream_t>(stream0);
    const std::size_t h0_elems = static_cast<std::size_t>(n_tok) * ab.half0;
    const std::size_t h1_elems = static_cast<std::size_t>(n_tok) * ab.half1;
    const std::size_t h0_b = h0_elems * sizeof(float);
    const std::size_t h1_b = h1_elems * sizeof(float);
    const std::size_t full_b = static_cast<std::size_t>(n_tok) * ab.attn_width * sizeof(float);
    const std::size_t out_b = static_cast<std::size_t>(n_tok) * p_->n_embd * sizeof(float);

    // Note: o_sc_d0 has full_b (= h0_b + h1_b) + act_size(attn_width, n_tok) bytes.
    // Since h0_b > full_b/2, we keep gate0 in buf_a [0..h0_b) and write sigmoid*kqv0 IN-PLACE into kqv_d0[0..h0_elems)
    // AFTER extracting kqv[:, half0..full) into buf_b (size h1_b) for D2H!
    char* op = static_cast<char*>(o_sc_d0);
    float* buf_a = reinterpret_cast<float*>(op);
    float* buf_b = reinterpret_cast<float*>(op + h0_b);
    void* q8_buf = static_cast<void*>(op + ((full_b + 15u) & ~std::size_t(15u)));

    const bool use_gemm = (n_tok > gemm_t()) && (p_->d1_dense_gemm != nullptr) && !mat_decode_equivalent();
    const std::size_t h0_xfer = use_gemm ? (h0_elems * sizeof(uint16_t)) : h0_b;
    const std::size_t h1_xfer = use_gemm ? (h1_elems * sizeof(uint16_t)) : h1_b;

    const bool async_ev = peer_async_sync_enabled();
    const bool use_d0_dma = async_ev && use_gemm &&
                            p_->d0_attn_dma_stream != nullptr && p_->d0_pf_gate0 != nullptr &&
                            p_->d0_pf_wo_in_tmp != nullptr && p_->d0_pf_wo_out != nullptr;

    // 1. Extract kqv[:, half0..full) -> dedicated d0_pf_wo_in_tmp (or buf_b) -> async D2H on d0_attn_dma_stream!
    if (use_gemm) {
        void* wi_dst = use_d0_dma ? p_->d0_pf_wo_in_tmp : static_cast<void*>(buf_b);
        peer_extract_half_bf16_k<<<grid_256(static_cast<long long>(h1_elems)), 256, 0, st0>>>(
            kqv_d0, reinterpret_cast<__nv_bfloat16*>(wi_dst), n_tok, ab.attn_width, ab.half0, ab.half1);
    } else {
        peer_extract_half_k<<<grid_256(static_cast<long long>(h1_elems)), 256, 0, st0>>>(
            kqv_d0, buf_b, n_tok, ab.attn_width, ab.half0, ab.half1);
    }
    if (use_d0_dma) {
        if (cudaEventRecord(p_->d0_wo_in_ready, st0) != cudaSuccess ||
            cudaStreamWaitEvent(p_->d0_attn_dma_stream, p_->d0_wo_in_ready, 0) != cudaSuccess ||
            cudaMemcpyAsync(p_->h_pf_wo_in, p_->d0_pf_wo_in_tmp, h1_xfer, cudaMemcpyDeviceToHost, p_->d0_attn_dma_stream) != cudaSuccess ||
            cudaEventRecord(p_->primary_wo_d2h_done, p_->d0_attn_dma_stream) != cudaSuccess) {
            p_->leave_prefill();
            return false;
        }
    } else if (cudaMemcpyAsync(p_->h_pf_wo_in, buf_b, h1_xfer, cudaMemcpyDeviceToHost, st0) != cudaSuccess ||
               cudaEventRecord(p_->primary_wo_d2h_done, st0) != cudaSuccess ||
               (!async_ev && cudaEventSynchronize(p_->primary_wo_d2h_done) != cudaSuccess)) {
        p_->leave_prefill();
        return false;
    }

    bool ok = true;
    {
        ScopedDev dg(p_->peer_dev);
        if ((async_ev && cudaStreamWaitEvent(p_->prefill_stream, p_->primary_wo_d2h_done, 0) != cudaSuccess) ||
            cudaMemcpyAsync(p_->d1_pf_wo_in, p_->h_pf_wo_in, h1_xfer, cudaMemcpyHostToDevice, p_->prefill_stream) != cudaSuccess) {
            ok = false;
        }
        if (ok) {
            if (use_gemm) {
                peer_sigmoid_strided_bf16_to_f16_k<<<grid_256(static_cast<long long>(h1_elems)), 256, 0, p_->prefill_stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(p_->d1_pf_wo_in), p_->d1_pf_gate,
                    reinterpret_cast<__half*>(p_->d1_pf_f16), n_tok, ab.attn_width, ab.half0, ab.half1);
                if (!p_->d1_dense_gemm->native(p_->d1_pf_f16, ab.wo_type, ab.d1_wo1, p_->d1_pf_wo_out,
                                               n_tok, p_->n_embd, ab.half1)) {
                    ok = false;
                }
            } else {
                peer_sigmoid_strided_k<<<grid_256(static_cast<long long>(h1_elems)), 256, 0, p_->prefill_stream>>>(
                    p_->d1_pf_wo_in, p_->d1_pf_gate, n_tok, ab.attn_width, ab.half0, ab.half1);
                own::quantize_act(p_->d1_pf_wo_in, p_->d1_pf_q8, ab.half1, n_tok, p_->prefill_stream);
                own::mmvq(ab.wo_type, ab.d1_wo1, p_->d1_pf_q8, p_->d1_pf_wo_out, ab.half1, p_->n_embd, n_tok,
                          p_->prefill_stream);
            }
        }
        if (ok) {
            if (cudaMemcpyAsync(p_->h_pf_wo_out, p_->d1_pf_wo_out, out_b, cudaMemcpyDeviceToHost, p_->prefill_stream) != cudaSuccess ||
                cudaEventRecord(p_->pf_wo_done, p_->prefill_stream) != cudaSuccess) {
                ok = false;
            }
        }
        if (ok && !async_ev && cudaEventSynchronize(p_->pf_gate_done) != cudaSuccess) ok = false;
    }
    if (ok && use_d0_dma) {
        // Queue wo_out H2D on d0_attn_dma_stream right away (overlaps with GPU 0 wo0 GEMM!)
        if (cudaStreamWaitEvent(p_->d0_attn_dma_stream, p_->pf_wo_done, 0) != cudaSuccess ||
            cudaMemcpyAsync(p_->d0_pf_wo_out, p_->h_pf_wo_out, out_b, cudaMemcpyHostToDevice, p_->d0_attn_dma_stream) != cudaSuccess ||
            cudaEventRecord(p_->d0_wo_out_ready, p_->d0_attn_dma_stream) != cudaSuccess) {
            ok = false;
        }
        // gate0 was ALREADY pre-staged into d0_pf_gate0 during mla_tc_kernel (~5ms ago)!
        if (ok && cudaStreamWaitEvent(st0, p_->d0_gate0_ready, 0) != cudaSuccess) ok = false;
    } else if (ok && async_ev) {
        if (cudaStreamWaitEvent(st0, p_->pf_gate_done, 0) != cudaSuccess) ok = false;
    }
    if (!ok) {
        p_->leave_prefill();
        return false;
    }

    // 2. GPU 0 runs wo0 (9/16) IN PARALLEL with GPU 0 D2H(wo_in) + GPU 1 wo1 (7/16) + GPU 0 H2D(wo_out)!
    if (use_d0_dma) {
        peer_extract_sigmoid_half0_bf16_k<<<grid_256(static_cast<long long>(h0_elems)), 256, 0, st0>>>(
            kqv_d0, reinterpret_cast<const __nv_bfloat16*>(p_->d0_pf_gate0), buf_a, n_tok, ab.attn_width, ab.half0);
    } else if (use_gemm) {
        if (cudaMemcpyAsync(buf_b, p_->h_pf_gate0, h0_xfer, cudaMemcpyHostToDevice, st0) != cudaSuccess) {
            p_->leave_prefill();
            return false;
        }
        peer_extract_sigmoid_half0_bf16_k<<<grid_256(static_cast<long long>(h0_elems)), 256, 0, st0>>>(
            kqv_d0, reinterpret_cast<const __nv_bfloat16*>(buf_b), buf_a, n_tok, ab.attn_width, ab.half0);
    } else {
        if (cudaMemcpyAsync(buf_a, p_->h_pf_gate0, h0_b, cudaMemcpyHostToDevice, st0) != cudaSuccess) {
            p_->leave_prefill();
            return false;
        }
        peer_extract_sigmoid_half0_k<<<grid_256(static_cast<long long>(h0_elems)), 256, 0, st0>>>(
            kqv_d0, buf_a, buf_a, n_tok, ab.attn_width, ab.half0);
    }
    const MatIn kqv0 = mat_stage(mc, buf_a, q8_buf, ab.half0, n_tok, stream0, kSiteWO);
    mat_apply(kqv0, ab.wo_type, ab.d0_wo0, attn_out_d0, ab.half0, p_->n_embd, n_tok, stream0, kSiteWO);

    // 3. Join GPU 1 wo1 result and apply post_attention_norm
    if (use_d0_dma) {
        if (cudaStreamWaitEvent(st0, p_->d0_wo_out_ready, 0) != cudaSuccess) ok = false;
        if (ok) {
            peer_add_inplace_k<<<grid_256(static_cast<long long>(n_tok) * p_->n_embd), 256, 0, st0>>>(
                attn_out_d0, p_->d0_pf_wo_out, static_cast<long long>(n_tok) * p_->n_embd);
        }
    } else {
        if (async_ev) {
            if (cudaStreamWaitEvent(st0, p_->pf_wo_done, 0) != cudaSuccess) ok = false;
        } else {
            ScopedDev dg(p_->peer_dev);
            if (cudaEventSynchronize(p_->pf_wo_done) != cudaSuccess) ok = false;
        }
        if (ok && cudaMemcpyAsync(buf_a, p_->h_pf_wo_out, out_b, cudaMemcpyHostToDevice, st0) != cudaSuccess) ok = false;
        if (ok) {
            peer_add_inplace_k<<<grid_256(static_cast<long long>(n_tok) * p_->n_embd), 256, 0, st0>>>(
                attn_out_d0, buf_a, static_cast<long long>(n_tok) * p_->n_embd);
        }
    }
    if (ok && pan_d0 != nullptr)
        own::rms_norm_weighted_wide(attn_out_d0, pan_d0, n_tok, p_->n_embd, rms_eps, stream0);
    p_->leave_prefill();
    return ok;
}

bool PeerExpertTier::prefill_moe_begin(int block, const float* routed_in_d0, const int32_t* ids_d0,
                                       const float* rw_d0, int n_tok, void* stream0) const {
    return Impl::prefill_begin_cb(p_.get(), block, routed_in_d0, ids_d0, rw_d0, n_tok, stream0);
}

bool PeerExpertTier::prefill_moe_end(float* latent_d0, int n_tok, void* stream0) const {
    return Impl::prefill_end_cb(p_.get(), latent_d0, n_tok, stream0);
}

bool PeerExpertTier::can_overlap_moe_attn() const noexcept {
    return p_ != nullptr && !p_->d1_pf_aliased_mmq && p_->moe_prefill_stream != nullptr;
}

bool PeerExpertTier::begin_prefill_borrow(int super_tok) {
    if (!p_ || !active() || p_->layers.size() < 4 || super_tok <= 0) return false;
    if (p_->restore_in_flight && !p_->wait_restore_impl()) return false;
    if (p_->restore_failed) return false;
    p_->sync_decode_if_dirty();
    const int cap = std::max(super_tok, 1024);
    const std::size_t full_mmq_b = latent_moe_mmq_scratch_bytes(
        p_->expert_dim, p_->expert_ff, p_->n_expert, p_->top_k, cap, 0);
    if (full_mmq_b == 0 || p_->layers.back().slot_bytes < full_mmq_b) return false;
    if (!p_->ensure_stream_hw()) return false;
    if (p_->borrowed_scratch_active) {
        p_->wait_moe_submit_all();
        p_->join_stream_thread();
        if (!p_->stream_ok.load(std::memory_order_acquire)) return false;
        ScopedDev dg(p_->peer_dev);
        if (p_->moe_prefill_stream && cudaStreamSynchronize(p_->moe_prefill_stream) != cudaSuccess) return false;
        if (p_->stream_copy_stream && cudaStreamSynchronize(p_->stream_copy_stream) != cudaSuccess) return false;
    }
    if (!p_->borrowed_prefill_held) {
        p_->enter_prefill();
        p_->borrowed_prefill_held = true;
    }
    p_->borrowed_scratch_active = true;
    p_->borrowed_dirty[2] = true;
    p_->stream_slot_done_rec[0] = false;
    p_->stream_slot_done_rec[1] = false;
    if (!p_->borrowed_dirty[0]) p_->stream_block[0] = p_->layers[p_->layers.size() - 3].block;
    if (!p_->borrowed_dirty[1]) p_->stream_block[1] = p_->layers[p_->layers.size() - 2].block;
    // Force re-bind of prefill buffers using the borrowed L17 slot if not already bound at >= cap.
    if (!p_->d_pf_mmq_borrowed || p_->prefill_cap_tok < cap) {
        p_->prefill_cap_tok = 0;
        if (!p_->ensure_prefill_buffers(cap)) {
            p_->borrowed_scratch_active = false;
            return false;
        }
    }
    return true;
}

bool PeerExpertTier::has_borrowed_scratch() const noexcept {
    return p_ != nullptr && p_->borrowed_scratch_active && p_->d_pf_mmq_borrowed;
}

bool PeerExpertTier::has_borrowed_dirty() const noexcept {
    return p_ != nullptr && (p_->borrowed_dirty[0] || p_->borrowed_dirty[1] || p_->borrowed_dirty[2] ||
                             p_->restore_in_flight || p_->restore_failed);
}

bool PeerExpertTier::borrowed_restore_failed() const noexcept {
    return p_ != nullptr && p_->restore_failed;
}

bool PeerExpertTier::is_stream_slot_dirty(int slot_idx) const noexcept {
    return p_ != nullptr && slot_idx >= 0 && slot_idx <= 1 && p_->borrowed_dirty[slot_idx];
}

int PeerExpertTier::borrowed_scratch_block() const noexcept {
    if (!has_borrowed_scratch() || p_->layers.size() < 4) return -1;
    return p_->layers.back().block;
}

int PeerExpertTier::borrowed_stream_slot_block(int slot_idx) const noexcept {
    if (!has_borrowed_scratch() || p_->layers.size() < 4 || slot_idx < 0 || slot_idx > 1) return -1;
    return p_->layers[p_->layers.size() - 3 + static_cast<std::size_t>(slot_idx)].block;
}

bool PeerExpertTier::can_stream_borrowed_layer(int slot_idx, std::size_t total_bytes) const noexcept {
    if (!has_borrowed_scratch() || p_->layers.size() < 4 || slot_idx < 0 || slot_idx > 1) return false;
    return total_bytes <= p_->layers[p_->layers.size() - 3 + static_cast<std::size_t>(slot_idx)].slot_bytes;
}

bool PeerExpertTier::prefetch_borrowed_layer(int slot_idx, int block,
                                             uint64_t gate_off, std::size_t gate_per, int gate_type,
                                             uint64_t up_off, std::size_t up_per, int up_type,
                                             uint64_t down_off, std::size_t down_per, int down_type,
                                             const BorrowedHostSource& src) {
    if (!has_borrowed_scratch() || slot_idx < 0 || slot_idx > 1 || p_->layers.size() < 4) return false;
    const std::size_t gb = gate_per * static_cast<std::size_t>(p_->n_expert);
    const std::size_t ub = up_per * static_cast<std::size_t>(p_->n_expert);
    const std::size_t db = down_per * static_cast<std::size_t>(p_->n_expert);
    const std::size_t need = align256(gb) + align256(ub) + align256(db);
    auto& slot_ls = p_->layers[p_->layers.size() - 3 + static_cast<std::size_t>(slot_idx)];
    if (need > slot_ls.slot_bytes) return false;

    p_->join_stream_thread();
    if (!p_->stream_ok.load(std::memory_order_acquire)) return false;

    char* base = static_cast<char*>(slot_ls.d_gate);
    void* dst_g = base;
    void* dst_u = base + align256(gb);
    void* dst_d = base + align256(gb) + align256(ub);

    p_->stream_grp[slot_idx].gate = dst_g; p_->stream_grp[slot_idx].gate_stride = gate_per;
    p_->stream_grp[slot_idx].up   = dst_u; p_->stream_grp[slot_idx].up_stride   = up_per;
    p_->stream_grp[slot_idx].down = dst_d; p_->stream_grp[slot_idx].down_stride = down_per;
    p_->stream_grp[slot_idx].index = nullptr;
    p_->stream_types[slot_idx][0] = gate_type;
    p_->stream_types[slot_idx][1] = up_type;
    p_->stream_types[slot_idx][2] = down_type;
    p_->stream_block[slot_idx] = block;
    p_->borrowed_dirty[slot_idx] = true;

    const bool wait_done = p_->stream_slot_done_rec[slot_idx];
    std::lock_guard<std::mutex> slk(p_->stream_mtx);
    p_->stream_thread_slot = slot_idx;
    Impl* self = p_.get();
    p_->stream_thread = std::thread([self, slot_idx, dst_g, dst_u, dst_d,
                                     gate_off, gb, up_off, ub, down_off, db,
                                     wait_done, src]() {
        cudaSetDevice(self->peer_dev);
        if (wait_done && cudaStreamWaitEvent(self->stream_copy_stream, self->stream_slot_done_ev[slot_idx], 0) != cudaSuccess) {
            self->stream_ok.store(false, std::memory_order_release);
            return;
        }
        int bi = 0;
        bool in_fl[2] = {false, false};
        bool ok = self->copy_host_blob_to_peer(dst_g, gate_off, gb, src, bi, in_fl) &&
                  self->copy_host_blob_to_peer(dst_u, up_off, ub, src, bi, in_fl) &&
                  self->copy_host_blob_to_peer(dst_d, down_off, db, src, bi, in_fl);
        if (ok && cudaEventRecord(self->stream_ready_ev[slot_idx], self->stream_copy_stream) != cudaSuccess) ok = false;
        for (int i = 0; i < 2; ++i) {
            if (in_fl[i] && cudaEventSynchronize(self->stream_pin_ev[i]) != cudaSuccess) ok = false;
        }
        if (!ok) self->stream_ok.store(false, std::memory_order_release);
    });
    return true;
}

bool PeerExpertTier::prefill_moe_borrowed_begin(int slot_idx, const float* routed_in_d0, const int32_t* ids_d0,
                                                const float* rw_d0, int n_tok, void* stream0) const {
    if (!p_ || !has_borrowed_scratch() || slot_idx < 0 || slot_idx > 1) return false;
    if (!peer_async_sync_enabled()) {
        std::lock_guard<std::mutex> slk(p_->stream_mtx);
        if (p_->stream_thread_slot == slot_idx) {
            if (p_->stream_thread.joinable()) p_->stream_thread.join();
            p_->stream_thread_slot = -1;
        }
    }
    if (!p_->stream_ok.load(std::memory_order_acquire)) return false;
    return p_->prefill_moe_launch_group(
        p_->stream_grp[slot_idx],
        p_->stream_types[slot_idx][0], p_->stream_types[slot_idx][1], p_->stream_types[slot_idx][2],
        slot_idx, true,
        routed_in_d0, ids_d0, rw_d0, n_tok, stream0);
}

bool PeerExpertTier::restore_borrowed_layers_async(const BorrowedHostSource& src) {
    if (!p_ || !has_borrowed_dirty()) return true;
    if (p_->restore_in_flight) return true;
    p_->wait_moe_submit_all();
    p_->join_stream_thread();
    if (p_->layers.size() < 4 || !p_->ensure_stream_hw()) {
        p_->restore_failed = true;
        return false;
    }

    // Detach borrowed MMQ scratch pointer BEFORE overwriting layers[N-1] back to its decode weights!
    if (p_->d_pf_mmq_borrowed) {
        p_->d_pf_mmq_scratch = nullptr;
        p_->d_pf_mmq_bytes = 0;
        p_->d_pf_mmq_borrowed = false;
        p_->prefill_cap_tok = 0;
    }
    p_->borrowed_scratch_active = false;

    struct RestoreItem {
        void *d_gate, *d_up, *d_down;
        uint64_t gate_off, up_off, down_off;
        std::size_t gb, ub, db;
    };
    std::vector<RestoreItem> items;
    const std::size_t base_idx = p_->layers.size() - 3;
    for (int k = 0; k < 3; ++k) {
        if (!p_->borrowed_dirty[k]) continue;
        const auto& ls = p_->layers[base_idx + static_cast<std::size_t>(k)];
        items.push_back({
            ls.d_gate, ls.d_up, ls.d_down,
            ls.gate_off, ls.up_off, ls.down_off,
            ls.gate_per * static_cast<std::size_t>(p_->n_expert),
            ls.up_per * static_cast<std::size_t>(p_->n_expert),
            ls.down_per * static_cast<std::size_t>(p_->n_expert)
        });
    }
    if (items.empty()) {
        if (p_->borrowed_dirty[0] || p_->borrowed_dirty[1] || p_->borrowed_dirty[2]) {
            p_->restore_failed = true;
            return false;
        }
        p_->restore_failed = false;
        if (p_->borrowed_prefill_held) {
            p_->borrowed_prefill_held = false;
            p_->leave_prefill();
        }
        return true;
    }
    const bool wait_pf = p_->pf_ever_ran;
    const int last_evi = p_->pf_last_done_slot;
    p_->restore_ok.store(true, std::memory_order_release);
    p_->restore_in_flight = true;
    p_->stream_thread_slot = 2;
    Impl* self = p_.get();
    p_->stream_thread = std::thread([self, items = std::move(items), wait_pf, last_evi, src]() {
        cudaSetDevice(self->peer_dev);
        if (wait_pf && self->prefill_done[last_evi] &&
            cudaStreamWaitEvent(self->stream_copy_stream, self->prefill_done[last_evi], 0) != cudaSuccess) {
            self->restore_ok.store(false, std::memory_order_release);
            return;
        }
        int bi = 0;
        bool in_fl[2] = {false, false};
        bool ok = true;
        for (const auto& it : items) {
            if (!self->copy_host_blob_to_peer(it.d_gate, it.gate_off, it.gb, src, bi, in_fl) ||
                !self->copy_host_blob_to_peer(it.d_up, it.up_off, it.ub, src, bi, in_fl) ||
                !self->copy_host_blob_to_peer(it.d_down, it.down_off, it.db, src, bi, in_fl)) {
                ok = false;
                break;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (in_fl[i] && cudaEventSynchronize(self->stream_pin_ev[i]) != cudaSuccess) ok = false;
        }
        if (!ok) self->restore_ok.store(false, std::memory_order_release);
    });
    return true;
}

bool PeerExpertTier::wait_restore_borrowed_layers() {
    if (!p_) return true;
    return p_->wait_restore_impl();
}

bool run_peer_borrow_restore_self_test(std::string& err) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        err = "no CUDA device available";
        return false;
    }
    PeerExpertTier tier;
    auto& impl = *tier.p_;
    impl.peer_dev = 0;
    impl.primary_dev = 0;
    impl.n_blocks = 4;
    impl.n_expert = 1;
    impl.top_k = 1;
    impl.expert_dim = 16;
    impl.expert_ff = 16;
    impl.block_to_slot.assign(4, -1);

    constexpr std::size_t kPartBytes = 4096;
    constexpr std::size_t kSlotBytes = 3 * kPartBytes;
    const std::size_t total_bytes = 4 * kSlotBytes;
    if (cudaMalloc(&impl.d_weight_arena, total_bytes) != cudaSuccess) {
        err = "cudaMalloc for synthetic weight arena failed";
        return false;
    }
    std::vector<uint8_t> good_buf(total_bytes, 0xA5);
    std::vector<uint8_t> scratch_buf(kSlotBytes, 0x5A);
    if (cudaMemcpy(impl.d_weight_arena, good_buf.data(), total_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cudaMemcpy initial weights failed";
        return false;
    }
    impl.layers.resize(4);
    for (int i = 0; i < 4; ++i) {
        auto& ls = impl.layers[static_cast<std::size_t>(i)];
        auto* base = static_cast<char*>(impl.d_weight_arena) + static_cast<std::size_t>(i) * kSlotBytes;
        ls.block = i;
        ls.gate_per = ls.up_per = ls.down_per = kPartBytes;
        ls.gate_off = static_cast<uint64_t>(i) * kSlotBytes;
        ls.up_off = ls.gate_off + kPartBytes;
        ls.down_off = ls.up_off + kPartBytes;
        ls.slot_bytes = kSlotBytes;
        ls.d_gate = base;
        ls.d_up = base + kPartBytes;
        ls.d_down = base + 2 * kPartBytes;
        impl.block_to_slot[static_cast<std::size_t>(i)] = i;
    }
    if (!impl.ensure_stream_hw()) {
        err = "ensure_stream_hw failed";
        return false;
    }

    // Overwrite tail slots [1..3] with scratch data and mark them dirty with prefill held.
    for (int i = 1; i <= 3; ++i) {
        if (cudaMemcpy(impl.layers[static_cast<std::size_t>(i)].d_gate, scratch_buf.data(), kSlotBytes,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cudaMemcpy scratch overwrite failed";
            return false;
        }
    }
    impl.borrowed_dirty[0] = impl.borrowed_dirty[1] = impl.borrowed_dirty[2] = true;
    impl.borrowed_prefill_held = true;
    impl.enter_prefill();

    // Phase 1: forced restore failure must preserve dirty/failed flags and pause decode worker.
    PeerExpertTier::BorrowedHostSource fail_src{};
    fail_src.pread_at = [](uint64_t, void*, std::size_t) { return false; };
    if (!tier.restore_borrowed_layers_async(fail_src)) {
        err = "forced-failure restore_borrowed_layers_async failed to launch";
        return false;
    }
    if (tier.wait_restore_borrowed_layers()) {
        err = "forced-failure wait_restore_borrowed_layers unexpectedly succeeded";
        return false;
    }
    if (!tier.has_borrowed_dirty()) {
        err = "has_borrowed_dirty cleared after failed restore";
        return false;
    }
    if (!tier.borrowed_restore_failed()) {
        err = "borrowed_restore_failed not set after failed restore";
        return false;
    }
    if (tier.wait_restore_borrowed_layers()) {
        err = "subsequent wait_restore_borrowed_layers unexpectedly succeeded after failed restore";
        return false;
    }
    if (impl.prefill_busy_cnt.load(std::memory_order_acquire) <= 0) {
        err = "prefill_busy_cnt released despite failed restore";
        return false;
    }
    if (tier.begin_prefill_borrow(1024)) {
        err = "begin_prefill_borrow succeeded despite failed restore";
        return false;
    }

    // Phase 2: retry with valid host source must clear state and restore every byte bit-for-bit.
    PeerExpertTier::BorrowedHostSource good_src{};
    good_src.pread_at = [&good_buf](uint64_t off, void* dst, std::size_t bytes) {
        if (off + bytes > good_buf.size()) return false;
        std::memcpy(dst, good_buf.data() + off, bytes);
        return true;
    };
    if (!tier.restore_borrowed_layers_async(good_src)) {
        err = "recovery restore_borrowed_layers_async failed to launch";
        return false;
    }
    if (!tier.wait_restore_borrowed_layers()) {
        err = "recovery wait_restore_borrowed_layers failed";
        return false;
    }
    if (tier.has_borrowed_dirty() || tier.borrowed_restore_failed()) {
        err = "dirty/failed flags still set after successful restore";
        return false;
    }
    if (impl.prefill_busy_cnt.load(std::memory_order_acquire) != 0) {
        err = "prefill_busy_cnt not released after successful restore";
        return false;
    }
    std::vector<uint8_t> readback(total_bytes, 0);
    if (cudaMemcpy(readback.data(), impl.d_weight_arena, total_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "cudaMemcpy readback failed";
        return false;
    }
    if (std::memcmp(readback.data(), good_buf.data(), total_bytes) != 0) {
        err = "restored peer weights do not match original bytes";
        return false;
    }
    tier.shutdown();
    return true;
}

void PeerExpertTier::report_stats() const {
    if (!active()) return;
    const uint64_t dc = p_->decode_calls.load(std::memory_order_relaxed);
    const uint64_t du = p_->decode_us.load(std::memory_order_relaxed);
    std::fprintf(stderr,
                 "HY4_FLASH_PEER_STATS dev=%d layers=%zu moe=%.2fGiB dense_tp=(lm:%d attn:%d d1=%.2fGiB) "
                 "decode_tokens=%llu decode_avg_us=%.1f prefill_calls=%llu prefill_tokens=%llu prefill_ms=%.1f\n",
                 p_->peer_dev, p_->layers.size(),
                 static_cast<double>(p_->weight_arena_bytes) / (1024.0 * 1024.0 * 1024.0),
                 p_->lm_tp_active ? 1 : 0, p_->attn_tp_active ? 1 : 0,
                 static_cast<double>(p_->d1_dense_bytes) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<unsigned long long>(dc),
                 dc ? static_cast<double>(du) / static_cast<double>(dc) : 0.0,
                 static_cast<unsigned long long>(p_->prefill_calls),
                 static_cast<unsigned long long>(p_->prefill_tokens),
                 p_->prefill_ms);
}
void PeerExpertTier::shutdown() { p_->cleanup(); }

}  // namespace strata::hy4_flash
