// engine/src/glimmer/glimmer_engine.cu - Cleanroom Muse-Glimmer 1.5 GGUF + DFlash-2 + C1-C64 + Hybrid CPU/GPU CUDA engine

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "glimmer_ada_attn.cuh"
#include "glimmer_ada_sm89.cuh"
#include "glimmer_ampere_sm86.cuh"
#include "glimmer_attn70.cuh"
#include "glimmer_bitplane_head.cuh"
#include "glimmer_cond_loop.cuh"
#include "glimmer_cpu_ffn.hpp"
#include "glimmer_cpu_selector.hpp"
#include "glimmer_dp4a_pp.cuh"
#include "glimmer_dp4a_t16.cuh"
#include "glimmer_engine.hpp"
#include "glimmer_flash_attn_tc.cuh"
#include "glimmer_fp4_tc.cuh"
#include "glimmer_gb10_sm121.cuh"
#include "glimmer_host_pool.hpp"
#include "glimmer_iq_repack.cuh"
#include "glimmer_kernels.cuh"
#include "glimmer_kv_pool.hpp"
#include "glimmer_mxfp8_prefill.cuh"
#include "glimmer_nvfp4_fast.cuh"
#include "glimmer_nvfp4_prefill.cuh"
#include "glimmer_pascal_sm61.cuh"
#include "glimmer_sm120_wave2.hpp"
#include "glimmer_planner.hpp"
#include "glimmer_prefill70.cuh"
#include "glimmer_protocol.hpp"
#include "glimmer_rank1.cuh"
#include "glimmer_runtime_flags.hpp"
#include "glimmer_slot_cache.hpp"
#include "glimmer_bpe_codec.hpp"
#include "glimmer_suffix.hpp"
#include "glimmer_tc16.cuh"
#include "glimmer_tiled_iq_inplace.cuh"
#include "glimmer_tiled_prefill.cuh"
#include "glimmer_tiled_sm86.cuh"
#include "glimmer_tiles70.hpp"
#include "glimmer_tree.hpp"
#include "glimmer_turing_sm75.cuh"
#include "glimmer_v70.hpp"
#include "glimmer_volta_sm70.cuh"
#include "glimmer_vision.hpp"
#include "nc_image_ids.hpp"
#include "nc_kernels.cuh"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer {

namespace {

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// IEEE-754 exact vectorized elementwise dst[i] += src[i] for async TP=2 AllReduce (#12392).
__global__ void k_tp_add_inplace_f32(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t n4 = n >> 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    auto* d4 = reinterpret_cast<float4*>(dst);
    const auto* s4 = reinterpret_cast<const float4*>(src);
    for (size_t i = idx; i < n4; i += stride) {
        float4 a = d4[i];
        const float4 b = s4[i];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
        d4[i] = a;
    }
    if (idx == 0) {
        for (size_t i = n4 << 2; i < n; ++i) dst[i] += src[i];
    }
}

// ---- Dynamic CUDA Driver VMM loader (zero static CUDA::cuda_driver link dependency) ----

struct VmmApi {
    bool ok = false;
    decltype(&cuDeviceGetAttribute)          dev_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) get_gran = nullptr;
    decltype(&cuMemAddressReserve)           reserve  = nullptr;
    decltype(&cuMemAddressFree)              free_va  = nullptr;
    decltype(&cuMemCreate)                   create   = nullptr;
    decltype(&cuMemRelease)                  release  = nullptr;
    decltype(&cuMemMap)                      map      = nullptr;
    decltype(&cuMemUnmap)                    unmap    = nullptr;
    decltype(&cuMemSetAccess)                access   = nullptr;

    template <class F>
    static bool resolve(const char* name, F& f) {
        cudaDriverEntryPointQueryResult q{};
        void* p = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12050)
        const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
        const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
        if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        f = reinterpret_cast<F>(p);
        return true;
    }

    static const VmmApi& get() {
        static VmmApi a;
        static std::once_flag once;
        std::call_once(once, [] {
            if (!resolve("cuDeviceGetAttribute", a.dev_attr) ||
                !resolve("cuMemGetAllocationGranularity", a.get_gran) ||
                !resolve("cuMemAddressReserve", a.reserve) ||
                !resolve("cuMemAddressFree", a.free_va) ||
                !resolve("cuMemCreate", a.create) ||
                !resolve("cuMemRelease", a.release) ||
                !resolve("cuMemMap", a.map) ||
                !resolve("cuMemUnmap", a.unmap) ||
                !resolve("cuMemSetAccess", a.access)) {
                return;
            }
            a.ok = true;
        });
        return a;
    }
};

struct VmmBuffer {
    int dev = 0;
    CUdeviceptr base = 0;
    size_t reserved_bytes = 0;
    size_t mapped_bytes = 0;
    size_t gran = 0;
    std::vector<CUmemGenericAllocationHandle> handles;

    size_t rounded_bytes(size_t bytes) const noexcept {
        if (gran == 0 || bytes == 0) return 0;
        const size_t blocks = bytes / gran + (bytes % gran != 0 ? 1u : 0u);
        if (blocks > std::numeric_limits<size_t>::max() / gran) return 0;
        return blocks * gran;
    }

    size_t growth_bytes(size_t bytes) const noexcept {
        const size_t target = rounded_bytes(bytes);
        return target > mapped_bytes ? (target - mapped_bytes) : 0u;
    }

    bool init(int device, size_t max_bytes, size_t initial_bytes) {
        dev = device;
        if (cudaSetDevice(dev) != cudaSuccess) return false;
        (void)cudaFree(nullptr); // Ensure CUDA primary context is active before driver calls.
        const auto& api = VmmApi::get();
        if (!api.ok) return false;
        int vmm_supported = 0;
        if (api.dev_attr(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                         static_cast<CUdevice>(dev)) != CUDA_SUCCESS ||
            !vmm_supported) {
            return false;
        }
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        if (api.get_gran(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
            return false;
        }
        reserved_bytes = rounded_bytes(max_bytes);
        if (reserved_bytes == 0) return false;
        if (api.reserve(&base, reserved_bytes, gran, 0, 0) != CUDA_SUCCESS) {
            base = 0;
            reserved_bytes = 0;
            return false;
        }
        return ensure_mapped(initial_bytes);
    }

    bool ensure_mapped(size_t needed_bytes) {
        if (!base || gran == 0) return false;
        const auto& api = VmmApi::get();
        if (!api.ok) return false;
        const size_t target = rounded_bytes(needed_bytes);
        if ((needed_bytes > 0 && target == 0) || target > reserved_bytes) return false;
        if (target <= mapped_bytes) return true;
        if (cudaSetDevice(dev) != cudaSuccess) return false;

        // Allocate and map physical backing in `gran`-sized (2 MiB) chunks so Windows WDDM
        // VidMm does not stall or fragment trying to satisfy a single multi-tens-of-MiB block.
        const size_t old_chunks = mapped_bytes / gran;
        const size_t new_chunks = target / gran;
        handles.reserve(new_chunks);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;

        auto rollback = [&](size_t mapped_end) {
            for (size_t c = mapped_end; c > old_chunks; --c) {
                const size_t idx = c - 1;
                (void)api.unmap(base + idx * gran, gran);
                (void)api.release(handles[idx]);
                handles.pop_back();
            }
        };

        for (size_t c = old_chunks; c < new_chunks; ++c) {
            CUmemGenericAllocationHandle h{};
            if (api.create(&h, gran, &prop, 0) != CUDA_SUCCESS) {
                rollback(c);
                return false;
            }
            if (api.map(base + c * gran, gran, 0, h, 0) != CUDA_SUCCESS) {
                (void)api.release(h);
                rollback(c);
                return false;
            }
            handles.push_back(h);
        }

        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = dev;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (api.access(base + mapped_bytes, target - mapped_bytes, &desc, 1) != CUDA_SUCCESS) {
            rollback(new_chunks);
            return false;
        }
        mapped_bytes = target;
        return true;
    }

    void release() {
        if (!base) return;
        (void)cudaSetDevice(dev);
        const auto& api = VmmApi::get();
        if (api.ok) {
            for (size_t i = 0; i < handles.size(); ++i) {
                const CUresult ru = api.unmap(base + i * gran, gran);
                if (ru != CUDA_SUCCESS) {
                    std::fprintf(stderr, "[glimmer] cuMemUnmap failed: %d\n", static_cast<int>(ru));
                }
                const CUresult rr = api.release(handles[i]);
                if (rr != CUDA_SUCCESS) {
                    std::fprintf(stderr, "[glimmer] cuMemRelease failed: %d\n", static_cast<int>(rr));
                }
            }
            const CUresult rf = api.free_va(base, reserved_bytes);
            if (rf != CUDA_SUCCESS) {
                std::fprintf(stderr, "[glimmer] cuMemAddressFree failed: %d\n", static_cast<int>(rf));
            }
        }
        handles.clear();
        base = 0;
        reserved_bytes = 0;
        mapped_bytes = 0;
    }
};

// ---- Small RAII CUDA Helpers ----

template <typename T>
struct PinnedBuf {
    T* ptr = nullptr;
    size_t count_ = 0;
    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void alloc(size_t count, unsigned flags = cudaHostAllocPortable) {
        reset();
        if (count == 0) return;
        GLIMMER_CUDA_CHECK(cudaHostAlloc(&ptr, count * sizeof(T), flags));
        count_ = count;
    }

    void reset() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            count_ = 0;
        }
    }

    T* get() const { return ptr; }
    size_t count() const { return count_; }
    explicit operator bool() const { return ptr != nullptr; }
};

// Zero-copy host-mapped memory buffer for spilled global NoPE KV layers (0 bytes VRAM).
// Respects safe OS/cgroup pin ceilings: uses cudaHostAllocMapped within pin_remaining,
// and cleanly falls back to page-aligned pageable RAM + cudaHostRegisterMapped beyond the ceiling.
struct HostMappedBuf {
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
    size_t bytes = 0;
    bool is_pinned = false;
    bool is_registered = false;
    std::vector<uint8_t> pageable_backing;

    HostMappedBuf() = default;
    ~HostMappedBuf() { reset(); }
    HostMappedBuf(const HostMappedBuf&) = delete;
    HostMappedBuf& operator=(const HostMappedBuf&) = delete;

    bool alloc(int dev, size_t nbytes, size_t& pin_remaining) {
        reset();
        if (nbytes == 0) return true;
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        if (pin_remaining >= nbytes) {
            void* hp = nullptr;
            if (cudaHostAlloc(&hp, nbytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && hp) {
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp) {
                    host_ptr = hp;
                    dev_ptr = dp;
                    bytes = nbytes;
                    is_pinned = true;
                    pin_remaining -= nbytes;
                    return true;
                }
                (void)cudaGetLastError();
                cudaFreeHost(hp);
            } else {
                (void)cudaGetLastError();
            }
        }
        // Safe pageable RAM fallback + zero-copy mapping (respects Windows WDDM pin ceiling & Linux cgroup).
        pageable_backing.resize(nbytes + 4096u);
        const uintptr_t raw = reinterpret_cast<uintptr_t>(pageable_backing.data());
        const uintptr_t aligned = (raw + 4095u) & ~uintptr_t{4095u};
        void* hp = reinterpret_cast<void*>(aligned);
        if (cudaHostRegister(hp, nbytes, cudaHostRegisterMapped) == cudaSuccess) {
            void* dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp) {
                host_ptr = hp;
                dev_ptr = dp;
                bytes = nbytes;
                is_registered = true;
                return true;
            }
            (void)cudaGetLastError();
            (void)cudaHostUnregister(hp);
        } else {
            (void)cudaGetLastError();
        }
        pageable_backing.clear();
        return false;
    }

    void reset() {
        if (is_pinned && host_ptr) {
            cudaFreeHost(host_ptr);
        } else if (is_registered && host_ptr) {
            cudaHostUnregister(host_ptr);
        }
        host_ptr = nullptr;
        dev_ptr = nullptr;
        bytes = 0;
        is_pinned = false;
        is_registered = false;
        pageable_backing.clear();
    }
};

struct CudaEventGuard {
    cudaEvent_t ev = nullptr;
    int dev = -1;
    CudaEventGuard() = default;
    ~CudaEventGuard() { reset(); }
    CudaEventGuard(const CudaEventGuard&) = delete;
    CudaEventGuard& operator=(const CudaEventGuard&) = delete;

    void create(int device, unsigned flags = cudaEventDefault) {
        reset();
        GLIMMER_CUDA_CHECK(cudaSetDevice(device));
        GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&ev, flags));
        dev = device;
    }

    void reset() {
        if (ev) {
            if (dev >= 0) cudaSetDevice(dev);
            cudaEventDestroy(ev);
            ev = nullptr;
            dev = -1;
        }
    }

    cudaEvent_t get() const { return ev; }
    explicit operator bool() const { return ev != nullptr; }
};

// ---- Cleanroom Type & KV Format Converters ----

inline bool is_float_qtype(int qt) noexcept {
    return qt == 0 || qt == 1 || qt == 30;
}

inline cudaDataType_t qtype_to_cuda_dtype(int qt) {
    if (qt == 0) return CUDA_R_32F;
    if (qt == 1) return CUDA_R_16F;
    if (qt == 30) return CUDA_R_16BF;
    throw std::runtime_error("Unsupported float matrix qtype for cuBLAS: " + std::to_string(qt));
}

inline GlimmerKvFormat kv_mode_to_planner_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return GlimmerKvFormat::Fp16;
        case KvMode::Q8_0:  return GlimmerKvFormat::Q8_0;
        case KvMode::Q5_0:  return GlimmerKvFormat::Q5_0;
        case KvMode::Q4_0:  return GlimmerKvFormat::Q4_0;
        case KvMode::Q4_1:  return GlimmerKvFormat::Q4_1;
        case KvMode::NvFp4: return GlimmerKvFormat::Nvfp4;
        default:            return GlimmerKvFormat::Auto;
    }
}

inline KvMode planner_fmt_to_kv_mode(GlimmerKvFormat f) noexcept {
    switch (f) {
        case GlimmerKvFormat::Fp16:  return KvMode::Fp16;
        case GlimmerKvFormat::Q8_0:  return KvMode::Q8_0;
        case GlimmerKvFormat::Q5_0:  return KvMode::Q5_0;
        case GlimmerKvFormat::Q4_0:  return KvMode::Q4_0;
        case GlimmerKvFormat::Q4_1:  return KvMode::Q4_1;
        case GlimmerKvFormat::Nvfp4: return KvMode::NvFp4;
        default:                     return KvMode::Fp16;
    }
}

inline kernels::KvCacheFmt kv_mode_to_kernel_fmt(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return kernels::KvCacheFmt::Fp16;
        case KvMode::Q8_0:  return kernels::KvCacheFmt::Q8_0;
        case KvMode::Q5_0:  return kernels::KvCacheFmt::Q5_0;
        case KvMode::Q4_0:  return kernels::KvCacheFmt::Q4_0;
        case KvMode::Q4_1:  return kernels::KvCacheFmt::Q4_1;
        case KvMode::NvFp4: return kernels::KvCacheFmt::NvFp4;
        default:            return kernels::KvCacheFmt::Fp16;
    }
}

inline const char* kv_mode_name(KvMode m) noexcept {
    switch (m) {
        case KvMode::Fp16:  return "fp16";
        case KvMode::Q8_0:  return "q8_0";
        case KvMode::Q5_0:  return "q5_0";
        case KvMode::Q4_0:  return "q4_0";
        case KvMode::Q4_1:  return "q4_1";
        case KvMode::NvFp4: return "nvfp4";
        default:            return "auto";
    }
}

inline size_t kv_row_bytes_for_mode(KvMode m, int n_kv, int head_dim) noexcept {
    switch (m) {
        case KvMode::Q8_0:  return static_cast<size_t>(kernels::kv8_stride(n_kv, head_dim));
        case KvMode::Q5_0:  return static_cast<size_t>(kernels::kvq_stride(n_kv, head_dim, true));
        case KvMode::Q4_0:  return static_cast<size_t>(kernels::kvq_stride(n_kv, head_dim, false));
        case KvMode::Q4_1:  return static_cast<size_t>(kernels::kv_q4_1_stride(n_kv, head_dim));
        case KvMode::NvFp4: return static_cast<size_t>(kernels::kv_nvfp4_stride(n_kv, head_dim));
        case KvMode::Fp16:
        default:            return static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim) * sizeof(__half);
    }
}

inline int width_to_graph_idx(int W) noexcept {
    switch (W) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return -1;
    }
}

inline int batch_bucket(int B) noexcept {
    if (B <= 1)  return 1;
    if (B <= 2)  return 2;
    if (B <= 4)  return 4;
    if (B <= 8)  return 8;
    if (B <= 16) return 16;
    if (B <= 32) return 32;
    return 64;
}

inline int batch_bucket_idx(int B_pad) noexcept {
    switch (B_pad) {
        case 1:  return 0;
        case 2:  return 1;
        case 4:  return 2;
        case 8:  return 3;
        case 16: return 4;
        case 32: return 5;
        case 64: return 6;
        default: return -1;
    }
}

// ---- Small Device Utility Kernels ----

__global__ void k_scale_f32(float* __restrict__ y, int64_t n, float scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= scale;
}

__global__ void k_scale_f32_dev(float* __restrict__ y, int64_t n, const float* __restrict__ d_scale) {
    const float s = *d_scale;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= s;
}

__global__ void k_zero_u32(uint32_t* __restrict__ p) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *p = 0u;
}

__global__ void __launch_bounds__(256) k_fp8_amax_reduce(
    const float* __restrict__ x, int64_t n, uint32_t* __restrict__ d_amax_u32) {
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    float local_max = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + tid; i < n; i += stride) {
        const float v = fabsf(x[i]);
        if (isfinite(v) && v > local_max) local_max = v;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, d));
    }
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        }
        if (lane == 0 && m > 0.0f) {
            // IEEE-754 non-negative floats are strictly monotonic under uint32 atomicMax.
            atomicMax(d_amax_u32, __float_as_uint(m));
        }
    }
}

__global__ void __launch_bounds__(256) k_f32_to_fp8_scaled(
    const float* __restrict__ in, __nv_fp8_e4m3* __restrict__ out, int64_t n,
    const uint32_t* __restrict__ d_amax_u32, float* __restrict__ d_act_scale) {
    const float amax = __uint_as_float(*d_amax_u32);
    const float scale = fmaxf(amax * (1.0f / 440.0f), 1e-6f);
    const float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_act_scale = scale;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        out[i] = __nv_fp8_e4m3(in[i] * inv_scale);
    }
}

__global__ void k_interleave_kv_rows(
    const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ kv_out, int T, int kv_dim) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= T || c >= kv_dim) return;
    const size_t src_off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + c;
    const size_t dst_row = static_cast<size_t>(t) * static_cast<size_t>(2 * kv_dim);
    kv_out[dst_row + c] = k[src_off];
    kv_out[dst_row + kv_dim + c] = v[src_off];
}

// Bytes per 256-element superblock for token_embd qtypes gathered by k_gather_embed_superblock_f32; 0 = not a superblock type.
__host__ __device__ __forceinline__ constexpr size_t embed_superblock_bytes(int qtype) noexcept {
    return qtype == 10 ? 84u    // Q2_K
         : qtype == 12 ? 144u   // Q4_K
         : qtype == 14 ? 210u   // Q6_K
         : qtype == 18 ? 98u    // IQ3_XXS
                       : 0u;
}

// True when token_embd rows of this qtype / width can be gathered zero-copy on the GPU.
inline bool embed_qtype_gpu_supported(int qtype, int n_embd) noexcept {
    if (embed_superblock_bytes(qtype) != 0u) return n_embd >= 256 && (n_embd & 255) == 0;
    if (qtype == 8) return n_embd >= 32 && (n_embd & 31) == 0;
    return qtype == 0 || qtype == 1 || qtype == 30;
}

// Cleanroom zero-copy GPU embedding gather for Q2_K (10), Q4_K (12), Q6_K (14) and IQ3_XXS (18) token_embd tables
// (0 extra VRAM, 0 spills).
// Grid: (T), Block: (512). Supports optional unit RMSNorm matching launch_gather_embed_f32.
__global__ void __launch_bounds__(512) k_gather_embed_superblock_f32(
    const uint8_t* __restrict__ emb_table,
    int emb_qtype,
    const int32_t* __restrict__ d_tok_ids,
    float* __restrict__ out_f32,
    int n_embd,
    int vocab_size,
    bool rms_norm,
    float rms_eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int32_t tok = d_tok_ids[t];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const int n_sb = n_embd >> 8;
    const size_t sb_bytes = embed_superblock_bytes(emb_qtype);
    const uint8_t* row = emb_table + static_cast<size_t>(tok) * static_cast<size_t>(n_sb) * sb_bytes;
    float* dst = out_f32 + static_cast<size_t>(t) * static_cast<size_t>(n_embd);

    // Double accumulation + exact 1/sqrt match dequant_embeddings_to_f32, so GPU rows equal the host path.
    double sq_sum = 0.0;
    for (int col = tid; col < n_embd; col += 512) {
        const int sb = col >> 8;
        const int el = col & 255;
        const uint8_t* blk = row + static_cast<size_t>(sb) * sb_bytes;
        float v = 0.0f;
        if (emb_qtype == 12) {
            const uint16_t d_u16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const uint16_t m_u16 = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
            const float d = __half2float(__ushort_as_half(d_u16));
            const float dmin = __half2float(__ushort_as_half(m_u16));
            const int b = el >> 5; // 0..7
            const int j = b >> 1;  // 0..3
            const int hi = b & 1;
            const int l = el & 31;
            int sc = 0, mn = 0;
            if (b < 4) {
                sc = blk[4 + b] & 63;
                mn = blk[4 + b + 4] & 63;
            } else {
                sc = (blk[4 + b + 4] & 0xF) | ((blk[4 + b - 4] >> 6) << 4);
                mn = (blk[4 + b + 4] >> 4) | ((blk[4 + b] >> 6) << 4);
            }
            const uint8_t qb = blk[16 + 32 * j + l];
            const int q = hi ? (qb >> 4) : (qb & 0xF);
            v = fmaf(d * static_cast<float>(sc), static_cast<float>(q), -dmin * static_cast<float>(mn));
        } else if (emb_qtype == 10) { // Q2_K: 16 B 4-bit scale/min pairs, 64 B 2-bit quants, fp16 d, fp16 dmin
            const uint16_t d_u16 = static_cast<uint16_t>(blk[80]) | (static_cast<uint16_t>(blk[81]) << 8);
            const uint16_t m_u16 = static_cast<uint16_t>(blk[82]) | (static_cast<uint16_t>(blk[83]) << 8);
            const float d = __half2float(__ushort_as_half(d_u16));
            const float dmin = __half2float(__ushort_as_half(m_u16));
            const uint8_t sm = blk[el >> 4];
            const uint8_t qb = blk[16 + 32 * (el >> 7) + (el & 31)];
            const int q = (qb >> (2 * ((el >> 5) & 3))) & 3;
            // Separately rounded (no FMA contraction) so rows match the host dequantizer exactly.
            v = __fsub_rn(__fmul_rn(d * static_cast<float>(sm & 0xF), static_cast<float>(q)),
                          __fmul_rn(dmin, static_cast<float>(sm >> 4)));
        } else if (emb_qtype == 18) { // IQ3_XXS: fp16 d, 64 B grid indices, 8 x u32 (4-bit scale + 4 x 7-bit signs)
            const uint16_t d_u16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const float d = __half2float(__ushort_as_half(d_u16));
            const uint8_t* ss = blk + 66 + 4 * (el >> 5); // only 2-byte aligned
            const uint32_t aux = static_cast<uint32_t>(ss[0]) | (static_cast<uint32_t>(ss[1]) << 8) |
                                 (static_cast<uint32_t>(ss[2]) << 16) | (static_cast<uint32_t>(ss[3]) << 24);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint32_t grid = strata::nemochonk::iq::c_iq3xxs_grid[blk[2 + (el >> 2)]];
            const uint8_t sgn = strata::nemochonk::iq::c_ksigns_iq2xs[(aux >> (7 * ((el >> 3) & 3))) & 127u];
            const float mag = db * static_cast<float>((grid >> (8 * (el & 3))) & 0xFFu);
            v = ((sgn >> (el & 7)) & 1) ? -mag : mag;
        } else {
            const uint16_t d_u16 = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
            const float d = __half2float(__ushort_as_half(d_u16));
            const int n = el >> 7;
            const int rem = el & 127;
            const int q_id = rem >> 5;
            const int l = rem & 31;
            const uint8_t ql = blk[64 * n + ((q_id & 1) ? 32 : 0) + l];
            const int q4 = (q_id >= 2) ? (ql >> 4) : (ql & 0xF);
            const uint8_t qh = blk[128 + 32 * n + l];
            const int q2 = (qh >> (2 * q_id)) & 3;
            const int sc = static_cast<int8_t>(blk[192 + 8 * n + 2 * q_id + (l >> 4)]);
            v = d * static_cast<float>(sc) * static_cast<float>((q4 | (q2 << 4)) - 32);
        }
        dst[col] = v;
        if (rms_norm) sq_sum += static_cast<double>(v) * static_cast<double>(v);
    }

    if (!rms_norm) return;
    __shared__ double s_warp[16];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, off);
    if (lane == 0) s_warp[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        double tot = (lane < 16) ? s_warp[lane] : 0.0;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) s_warp[0] = tot;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(static_cast<float>(s_warp[0] / n_embd) + rms_eps);
    for (int col = tid; col < n_embd; col += 512) {
        dst[col] *= inv;
    }
}

inline void launch_gather_embed_any_f32(
    const void* emb_table, int emb_qtype, const int32_t* d_tok_ids, float* out_f32,
    int T, int n_embd, int vocab_size, cudaStream_t stream,
    bool rms_norm = false, float rms_eps = 1e-5f) {
    if (embed_superblock_bytes(emb_qtype) != 0u) {
        if (T <= 0 || n_embd <= 0 || (n_embd & 255) != 0) return;
        k_gather_embed_superblock_f32<<<static_cast<unsigned>(T), 512, 0, stream>>>(
            static_cast<const uint8_t*>(emb_table), emb_qtype, d_tok_ids, out_f32,
            n_embd, vocab_size, rms_norm, rms_eps);
        return;
    }
    if (T == 1 && !rms_norm) {
        kernels::launch_gather_embed_one_f32(emb_table, emb_qtype, d_tok_ids, out_f32, n_embd, vocab_size, stream);
    } else {
        kernels::launch_gather_embed_f32(emb_table, emb_qtype, d_tok_ids, out_f32, T, n_embd, vocab_size, stream, rms_norm, rms_eps);
    }
}

// ---- Per-Device RAII cuBLASLt FP8 Strided GEMM Cache ----

struct Fp8LtPlanCache {
    struct CachedPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lW = nullptr;
        cublasLtMatrixLayout_t lA = nullptr;
        cublasLtMatrixLayout_t lY = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool ok = false;
    };
    struct Key {
        int T = 0;
        int tile_n = 0;
        int K = 0;
        int ldc = 0;
        bool operator==(const Key& o) const noexcept {
            return T == o.T && tile_n == o.tile_n && K == o.K && ldc == o.ldc;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            size_t h = static_cast<size_t>(k.T) * 2654435761u;
            h ^= (static_cast<size_t>(k.tile_n) << 16) ^ static_cast<size_t>(k.K);
            h ^= (static_cast<size_t>(k.ldc) << 32);
            return h;
        }
    };

    std::unordered_map<Key, CachedPlan, KeyHash> plans;

    void clear() {
        for (auto& kv : plans) {
            if (kv.second.lY) cublasLtMatrixLayoutDestroy(kv.second.lY);
            if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
            if (kv.second.lW) cublasLtMatrixLayoutDestroy(kv.second.lW);
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
        }
        plans.clear();
    }

    ~Fp8LtPlanCache() { clear(); }

    bool run(cublasLtHandle_t lt, void* ws_buf, size_t ws_bytes,
             const __nv_fp8_e4m3* W_fp8, const __nv_fp8_e4m3* A_fp8,
             float* Y_f32, int T, int tile_n, int K, int ldc,
             float alpha, cudaStream_t s) {
        if (!lt || !W_fp8 || !A_fp8 || !Y_f32 || T <= 0 || tile_n <= 0 || K <= 0 || ldc < tile_n) {
            return false;
        }
        const Key key{T, tile_n, K, ldc};
        auto it = plans.find(key);
        if (it == plans.end()) {
            CachedPlan plan;
            cublasOperation_t opT = CUBLAS_OP_T;
            cublasOperation_t opN = CUBLAS_OP_N;
            if (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                if (cublasLtMatrixLayoutCreate(&plan.lW, CUDA_R_8F_E4M3, K, tile_n, K) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, K, T, K) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&plan.lY, CUDA_R_32F, tile_n, T, ldc) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreference_t pref = nullptr;
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        cublasLtMatmulPreferenceSetAttribute(
                            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                        cublasLtMatmulHeuristicResult_t heur{};
                        int returned = 0;
                        if (cublasLtMatmulAlgoGetHeuristic(
                                lt, plan.desc, plan.lW, plan.lA, plan.lY, plan.lY,
                                pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS &&
                            returned > 0) {
                            plan.algo = heur.algo;
                            plan.ok = true;
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                    }
                }
            }
            it = plans.emplace(key, plan).first;
        }
        const CachedPlan& plan = it->second;
        if (!plan.ok) return false;
        const float beta = 0.0f;
        return cublasLtMatmul(lt, plan.desc, &alpha, W_fp8, plan.lW, A_fp8, plan.lA, &beta,
                              Y_f32, plan.lY, Y_f32, plan.lY, &plan.algo, ws_buf, ws_bytes, s) ==
               CUBLAS_STATUS_SUCCESS;
    }
};


// ---- Ampere sm_86 High-Throughput Prefill Helpers (Scaled FP16-16F 142T & Per-Row/Per-Tok INT8 IMMA 284T) ----
__global__ void k_f32_to_f16_rowscale(const float* __restrict__ x, __half* __restrict__ y,
                                      float* __restrict__ row_scale, int T, int K) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(K);
    __half* yr = y + static_cast<size_t>(t) * static_cast<size_t>(K);
    float amax = 0.0f;
    if ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0) {
        const auto* xr4 = reinterpret_cast<const float4*>(xr);
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            const float4 v = xr4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) amax = fmaxf(amax, fabsf(xr[i]));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        const float sc = (m > 1e-12f) ? (m * (1.0f / 16.0f)) : 1.0f;
        row_scale[t] = sc;
        sm[0] = (m > 1e-12f) ? (16.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv = sm[0];
    if ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0 && (reinterpret_cast<uintptr_t>(yr) & 7u) == 0) {
        const auto* xr4 = reinterpret_cast<const float4*>(xr);
        auto* yr2 = reinterpret_cast<__half2*>(yr);
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            const float4 v = xr4[i];
            yr2[2 * i]     = __floats2half2_rn(v.x * inv, v.y * inv);
            yr2[2 * i + 1] = __floats2half2_rn(v.z * inv, v.w * inv);
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) yr[i] = __float2half_rn(xr[i] * inv);
    }
}

__global__ void k_f16_to_f32_rowscale(const __half* __restrict__ y16, float* __restrict__ y32,
                                      const float* __restrict__ s_x, float extra_s,
                                      int tile_n, int T, int N, int row0) {
    const int total = T * tile_n;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = idx / tile_n;
    const int r = idx - t * tile_n;
    y32[static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(row0 + r)] =
        __half2float(y16[idx]) * (s_x[t] * extra_s);
}

// #11340: Scatter-SwiGLU & scatter-cols for GPU-streamed host FFN during prefill (T >= 16).
__global__ void k_swiglu_scatter_cols(const float* __restrict__ g, const float* __restrict__ u,
                                      float* __restrict__ dst, int T, int cur_r, int total_r, int r0) {
    const int total = T * cur_r;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = idx / cur_r;
    const int j = idx - t * cur_r;
    const float gv = g[idx];
    const float sig = 1.0f / (1.0f + __expf(-gv));
    dst[static_cast<size_t>(t) * static_cast<size_t>(total_r) + static_cast<size_t>(r0 + j)] = (gv * sig) * u[idx];
}

__global__ void k_scatter_cols(const float* __restrict__ src, float* __restrict__ dst,
                               int T, int cur_r, int total_cols, int r0) {
    const int total = T * cur_r;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = idx / cur_r;
    const int j = idx - t * cur_r;
    dst[static_cast<size_t>(t) * static_cast<size_t>(total_cols) + static_cast<size_t>(r0 + j)] = src[idx];
}

__global__ void k_f32_to_i8_rowscale(const float* __restrict__ x, int8_t* __restrict__ y,
                                     float* __restrict__ row_scale, int T, int K) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(K);
    int8_t* yr = y + static_cast<size_t>(t) * static_cast<size_t>(K);
    float amax = 0.0f;
    const bool vec4 = ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(xr) & 15u) == 0 &&
                       (reinterpret_cast<uintptr_t>(yr) & 3u) == 0);
    if (vec4) {
        const auto* xr4 = reinterpret_cast<const float4*>(xr);
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            const float4 v = xr4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) amax = fmaxf(amax, fabsf(xr[i]));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        const float sc = (m > 1e-12f) ? (m * (1.0f / 127.0f)) : 1.0f;
        row_scale[t] = sc;
        sm[0] = (m > 1e-12f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv = sm[0];
    if (vec4) {
        const auto* xr4 = reinterpret_cast<const float4*>(xr);
        auto* yr4 = reinterpret_cast<char4*>(yr);
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            const float4 v = xr4[i];
            const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
            const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
            const int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
            const int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
            yr4[i] = make_char4(static_cast<signed char>(q0), static_cast<signed char>(q1),
                                static_cast<signed char>(q2), static_cast<signed char>(q3));
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            yr[i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(xr[i] * inv))));
        }
    }
}

// One row (token) of the residual as 16-bit floats, scaled down only if it would not fit; the row scales follow the rows.
__global__ void k_hop_pack(const float* __restrict__ x, __half* __restrict__ y, float* __restrict__ scale, int K) {
    const int r = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    const float* xr = x + static_cast<size_t>(r) * K;
    __half* yr = y + static_cast<size_t>(r) * K;
    float m = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) m = fmaxf(m, fabsf(xr[i]));
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 0.0f;
        for (int w = 0; w < 8; ++w) a = fmaxf(a, sm[w]);
        const float s = (isfinite(a) && a > 60000.0f) ? a / 60000.0f : 1.0f;   // Inf/NaN pass through as before
        scale[r] = s;
        sm[0] = 1.0f / s;
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = threadIdx.x; i < K; i += blockDim.x) yr[i] = __float2half_rn(xr[i] * inv);
}

__global__ void k_hop_unpack(const __half* __restrict__ y, const float* __restrict__ scale, float* __restrict__ x, int K, int stride) {
    const int r = static_cast<int>(blockIdx.x);
    const __half* yr = y + static_cast<size_t>(r) * K;
    float* xr = x + static_cast<size_t>(r) * stride;
    const float s = scale[r];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xr[i] = __half2float(yr[i]) * s;
}

__global__ void k_bf16_to_i8_rowscale(const __nv_bfloat16* __restrict__ w_bf16, int8_t* __restrict__ w_i8,
                                      float* __restrict__ w_scale, int tile_n, int K) {
    const int r = blockIdx.x;
    if (r >= tile_n) return;
    const __nv_bfloat16* wr = w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K);
    int8_t* yr = w_i8 + static_cast<size_t>(r) * static_cast<size_t>(K);
    float amax = 0.0f;
    const int K8 = K >> 3;
    const auto* wr8 = reinterpret_cast<const uint4*>(wr);
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        const uint4 p = wr8[i];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&p.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&p.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&p.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&p.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        const float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        const float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
        amax = fmaxf(amax, fmaxf(m0, m1));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        w_scale[r] = (m > 1e-12f) ? (m * (1.0f / 127.0f)) : 1.0f;
        sm[0] = (m > 1e-12f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv = sm[0];
    auto* yr8 = reinterpret_cast<uint2*>(yr);
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        const uint4 p = wr8[i];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.w));
        const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0.x * inv))))))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0.y * inv)))))) << 8)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1.x * inv)))))) << 16)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1.y * inv)))))) << 24);
        const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2.x * inv))))))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2.y * inv)))))) << 8)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f3.x * inv)))))) << 16)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(f3.y * inv)))))) << 24);
        yr8[i] = make_uint2(q0, q1);
    }
}


__global__ void k_dequant_q4k_tile_i8_rowscale(const uint8_t* __restrict__ src, int8_t* __restrict__ dst_i8,
                                               float* __restrict__ w_scale, int row0, int tile_n, int K) {
    const int r = blockIdx.x;
    if (r >= tile_n) return;
    const int nsb_row = K >> 8;
    const uint8_t* row_src = src + static_cast<size_t>(row0 + r) * static_cast<size_t>(nsb_row) * 144u;
    int8_t* row_dst = dst_i8 + static_cast<size_t>(r) * static_cast<size_t>(K);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float amax = 0.0f;
    for (int sb = warp; sb < nsb_row; sb += 8) {
        const uint8_t* p = row_src + static_cast<size_t>(sb) * 144u;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
        const float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16)));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const bool hi = (g >= 2);
            const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
            const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
            const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
            const float d0 = d * static_cast<float>(scp & 0xFFu), n0 = dmin * static_cast<float>(mnp & 0xFFu);
            const float d1 = d * static_cast<float>((scp >> 8) & 0xFFu), n1 = dmin * static_cast<float>((mnp >> 8) & 0xFFu);
            const uint8_t v = __ldg(p + 16 + 32 * g + lane);
            amax = fmaxf(amax, fmaxf(fabsf(fmaf(d0, static_cast<float>(v & 15u), -n0)),
                                     fabsf(fmaf(d1, static_cast<float>(v >> 4),  -n1))));
        }
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        w_scale[r] = (m > 1e-12f) ? (m * (1.0f / 127.0f)) : 1.0f;
        sm[0] = (m > 1e-12f) ? (127.0f / m) : 0.0f;
    }
    __syncthreads();
    const float inv = sm[0];

    for (int sb = warp; sb < nsb_row; sb += 8) {
        const uint8_t* p = row_src + static_cast<size_t>(sb) * 144u;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
        const float d    = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu))) * inv;
        const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16))) * inv;
        int8_t* y = row_dst + static_cast<size_t>(sb) * 256u;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const bool hi = (g >= 2);
            const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
            const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
            const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
            const float d0 = d * static_cast<float>(scp & 0xFFu), n0 = dmin * static_cast<float>(mnp & 0xFFu);
            const float d1 = d * static_cast<float>((scp >> 8) & 0xFFu), n1 = dmin * static_cast<float>((mnp >> 8) & 0xFFu);
            const uint8_t v = __ldg(p + 16 + 32 * g + lane);
            y[64 * g + lane]      = static_cast<int8_t>(max(-127, min(127, __float2int_rn(fmaf(d0, static_cast<float>(v & 15u), -n0)))));
            y[64 * g + 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(fmaf(d1, static_cast<float>(v >> 4),  -n1)))));
        }
    }
}

__global__ void k_i32_to_f32_scale_inplace(float* __restrict__ y_f32, const float* __restrict__ s_w,
                                           const float* __restrict__ s_x, float extra_s,
                                           int tile_n, int T, int N, int row0) {
    const int tile_n4 = tile_n >> 2;
    const int total4 = T * tile_n4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int t = idx / tile_n4;
    const int r4 = idx - t * tile_n4;
    const int r = r4 << 2;
    const size_t off = static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(row0 + r);
    const int4 vi = *reinterpret_cast<const int4*>(y_f32 + off);
    const float4 sw = *reinterpret_cast<const float4*>(s_w + r);
    const float sx = s_x[t] * extra_s;
    float4 vf;
    vf.x = static_cast<float>(vi.x) * (sw.x * sx);
    vf.y = static_cast<float>(vi.y) * (sw.y * sx);
    vf.z = static_cast<float>(vi.z) * (sw.z * sx);
    vf.w = static_cast<float>(vi.w) * (sw.w * sx);
    *reinterpret_cast<float4*>(y_f32 + off) = vf;
}

enum class ActBufFormat { Invalid, Fp16, Fp16Perm, Bf16, Fp8, NvFp4, MxFp8, NvFp4Lt, NvFp4Act48, Fp16Scaled, Int8Row };
enum class LogitMode { None, LastRaw, AllRaw, LastGreedyArgmax, AllGreedyArgmax };

struct DeviceWorkspace {
    static constexpr size_t kTileDeqPanelBytes = 16ull * 1024ull * 1024ull; // baseline 16 MiB x 2 = 32 MiB
    static constexpr size_t kLtWsBytes = 8ull * 1024ull * 1024ull;
    static constexpr int kMaxKvSplits = 64;

    int dev = 0;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    bool is_uma = false;
    bool volta_prefill70_ok = false;
    bool volta_split70_ok = false;
    bool volta_tables_init = false;
    bool volta_v70_scratch_init = false;
    cudaStream_t stream = nullptr;
    CudaEventGuard ev_emb_h2d;
    CudaEventGuard ev_tok_h2d;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    Fp8LtPlanCache fp8_cache;
    ada_sm89::Fp8LtAdaPlanCache fp8_ada_cache;
    mxfp8::MxFp8PlanCache mxfp8_cache;
    nvfp4lt::NvFp4PlanCache nvfp4_cache;
    sm120w2::Context sm120_w2;

    // Dynamic tile dequantization pool (32 MiB tight GPUs, 96-160 MiB single-shot full-matrix Blackwell)
    uint8_t* tile_deq_buf = nullptr;
    size_t tile_deq_pool_bytes = 2ull * kTileDeqPanelBytes;
    size_t tile_deq_panel_bytes = kTileDeqPanelBytes;
    uint8_t* mxfp8_act_sf = nullptr; // Blackwell MXFP8/NVFP4 swizzled activation scale factors (~5.2 MiB)
    uint32_t* d_amax_u32 = nullptr;
    float* d_act_scale = nullptr;
    int32_t* d_tok_ids = nullptr; // [max(kMaxChunk, 64)] token IDs for zero-copy GPU embedding gather

    float* res = nullptr;       // [max_t, H]
    float* x_norm = nullptr;    // [max_t, H]
    float* cvec_dir = nullptr;  // [n_layers, H] opt-in control-vector directions on this device
    float* q = nullptr;         // [max_t, 4096]
    float* k = nullptr;         // [max_t, 1024] (holds stacked K+V [max_t, 512] or draft K [max_t, 1024])
    float* v = nullptr;         // [max_t, 1024]
    float* attn_gate = nullptr; // [max_t, 4096]
    float* attn_out = nullptr;  // [max_t, 4096]
    float* branch = nullptr;    // [max_t, H]
    float* ffn_g = nullptr;     // [max_t, I]
    float* ffn_u = nullptr;     // [max_t, I]
    float* ffn_act = nullptr;   // [max_t, I]
    void*  ffn_q8_1 = nullptr;  // [3, (I+31)/32] dedicated non-aliasing Q8_1 buffer for T=1..3 fused SwiGLU->down
    float* logits = nullptr;    // [max_logit_rows, V]
    int32_t* argmax_ids = nullptr; // [max_logit_rows]
    kernels::DraftCand* topk_part = nullptr; // 2-stage argmax & topk16 scratch
    uint8_t* topk_part_cnt = nullptr;        // [15 * 16] valid candidate counts per topk16 split
    float* topk_part_lse_m = nullptr;        // [15 * 16] per-split max logit for full-vocab logZ
    float* topk_part_lse_s = nullptr;        // [15 * 16] per-split scaled sum exp for full-vocab logZ
    int* d_pos = nullptr;       // [1] device position for CUDA Graph capture

    void* q8_1 = nullptr;       // shared activation scratch: Q8_1 / FP16 / BF16 / FP8
    __half* x_f16 = nullptr;
    bool q8_1_valid = false;
    ActBufFormat x_f16_fmt = ActBufFormat::Invalid;
    bool nvfp4_act_has_dyn_scale = false;

    // Hybrid CPU+GPU FFN overlapped execution resources (allocated only if any layer on this device is split)
    bool has_hybrid_ffn = false;
    cudaStream_t copy_out_stream = nullptr;
    cudaStream_t copy_in_stream = nullptr;
    CudaEventGuard ev_x_ready;
    CudaEventGuard ev_d2h_done;
    CudaEventGuard ev_h2d_done;
    CudaEventGuard ev_h2d_slot_done[2];
    CudaEventGuard ev_cpu_y_consumed[2];
    CudaEventGuard ev_ffn_stage_ready[2];
    CudaEventGuard ev_ffn_stage_done[2];
    bool slot_h2d_pending[2] = {false, false};
    bool slot_y_consumed_pending[2] = {false, false};
    float* d_y_cpu[2] = {nullptr, nullptr}; // 2 private non-aliased [kMaxChunk, H] device slots
    uint8_t* d_ffn_stage[2] = {nullptr, nullptr}; // 2x 8 MiB ping-pong GPU staging for host FFN prefill (#11340)
    size_t ffn_stage_bytes = 0;
    PinnedBuf<float> h_ffn_x[2];
    PinnedBuf<float> h_ffn_y[2];
    std::vector<float> cpu_ffn_act_mid;
    CpuFfnActBuf cpu_ffn_x_act;
    CpuFfnActBuf cpu_ffn_a_act;

    // DFlash-2 tap & scratch buffers (only on draft / tail device when draft enabled)
    float* tap_stage = nullptr; // [max_t, H] staging on GPU0 for stall-free cross-device tap copies
    bool tap_stage_busy = false;
    float* taps = nullptr;      // [max_t, 5 * H]
    float* df_ctx = nullptr;    // aliases Arena B
    float* df_delta = nullptr;  // [16, 1664]
    float* df_prep = nullptr;   // [16, H]
    float* df_x = nullptr;      // [16, H]
    float* df_mask_emb = nullptr; // [H] pre-uploaded mask token embedding
    float* df_norm = nullptr;   // [16, H]
    float* df_gate = nullptr;   // [15, selector_rank]
    kernels::DraftCand* df_cands = nullptr; // [15, 16]
    uint8_t* df_cand_cnt = nullptr; // [15]
    float* df_cand_q = nullptr; // [15, 16]
    int32_t* df_ids = nullptr;  // [16]
    int32_t* df_accept = nullptr; // [16]
    int32_t* df_anchor = nullptr; // [1]
    int* df_d_kv_len = nullptr; // [1]
    int* df_d_min_pos = nullptr; // [1] lower bound on valid draft KV positions (#11186)
    float* df_surv = nullptr;    // [16] cumulative survival probs for adaptive width
    int32_t* df_tree_parent = nullptr; // [16] tree parent indices (-1 root, -2 pad)
    int32_t* df_tree_depth = nullptr;  // [16] tree node depths
    uint16_t* df_tree_mask = nullptr;  // [16] ancestor bitmasks over [0..15]
    float* df_tree_prob = nullptr;     // [16] cumulative path probabilities
    float* df_row_alpha = nullptr;     // [15] exact top-16/full-vocab probability coverage ratio
    float* df_prob_lattice = nullptr;  // [15 * 16 * 16] precomputed transition probability lattice
    TreeCompactIndices* df_tree_compact = nullptr; // [1] device compaction plan for cond_loop
    int32_t* df_compact_pos0 = nullptr;            // [1] old_pos for cond_loop KV compaction
    void** d_kv_k_ptrs = nullptr;      // [n_layers] solo KV K base pointers for tree compaction
    void** d_kv_v_ptrs = nullptr;      // [n_layers] solo KV V base pointers for tree compaction
    int32_t* d_kv_caps = nullptr;      // [n_layers] solo KV ring caps (0 = linear)
    int32_t* d_kv_row_bytes = nullptr; // [n_layers] solo KV bytes per token row

    // Solo KV caches per layer on this device (when !paged_batch_active)
    std::vector<__half*> cache_k;
    std::vector<__half*> cache_v;
    std::vector<int8_t*> cache_k8;
    std::vector<int8_t*> cache_v8;
    std::vector<VmmBuffer> vmm_k;
    std::vector<VmmBuffer> vmm_v;

    // Paged batching KV pools (single GPU, when paged_batch_active)
    std::vector<void*> batch_swa_k;      // [n_layers] non-null for SWA layers: [parallel_slots * batch_swa_cap]
    std::vector<void*> batch_swa_v;
    std::vector<void*> paged_global_k;   // [n_global_layers] [total_phys_pages * 64]
    std::vector<void*> paged_global_v;
    int32_t* d_page_tables = nullptr;    // [parallel_slots * max_pages_per_slot]
    int32_t* d_slot_ids = nullptr;       // [64] fixed decode batch slot ids
    int32_t* d_slot_pos = nullptr;       // [64] fixed decode batch slot positions
    int32_t* d_prefill_slot_ids = nullptr; // [kMaxChunk] paged prefill slot ids
    int32_t* d_prefill_slot_pos = nullptr; // [kMaxChunk] paged prefill positions
    int32_t* d_batch_argmax = nullptr;   // [64] fixed decode argmax output

    // Split-KV + TC16 Split-K scratch
    float* kv_part_o = nullptr;
    size_t kv_part_o_floats = 0;
    float* kv_part_m = nullptr;
    float* kv_part_l = nullptr;

    // Draft KV ring buffers
    std::vector<__half*> df_cache_k;
    std::vector<__half*> df_cache_v;

    // Zero-copy host-mapped global KV allocations (0 VRAM bytes)
    std::vector<std::unique_ptr<HostMappedBuf>> host_kv_bufs;
    size_t host_kv_bytes = 0;
    size_t host_kv_pinned_bytes = 0;

    size_t alloc_bytes = 0;

    template <typename T>
    T* alloc(size_t count) {
        ptrs_.reserve(ptrs_.size() + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        T* p = nullptr;
        const size_t bytes = count * sizeof(T);
        GLIMMER_CUDA_CHECK(cudaMalloc(&p, bytes));
        alloc_bytes += bytes;
        ptrs_.push_back(p);
        return p;
    }

    template <typename T>
    T* alloc_host_mapped_kv(size_t nbytes, size_t& pin_remaining) {
        auto buf = std::make_unique<HostMappedBuf>();
        if (!buf->alloc(dev, nbytes, pin_remaining)) return nullptr;
        T* dp = static_cast<T*>(buf->dev_ptr);
        host_kv_bytes += nbytes;
        if (buf->is_pinned) host_kv_pinned_bytes += nbytes;
        host_kv_bufs.push_back(std::move(buf));
        return dp;
    }

    void free_ptr(void* p, size_t bytes) {
        if (!p) return;
        cudaSetDevice(dev);
        for (auto it = ptrs_.begin(); it != ptrs_.end(); ++it) {
            if (*it == p) {
                ptrs_.erase(it);
                break;
            }
        }
        (void)cudaFree(p);
        if (alloc_bytes >= bytes) alloc_bytes -= bytes;
        else alloc_bytes = 0;
    }

    ~DeviceWorkspace() { free_all(); }

    void free_all() {
        const bool any_gpu = (stream || copy_out_stream || copy_in_stream || cublas || lt ||
                              ev_emb_h2d || ev_tok_h2d || !ptrs_.empty() || !vmm_k.empty() || !vmm_v.empty());
        if (any_gpu) cudaSetDevice(dev);
        fp8_cache.clear();
        fp8_ada_cache.clear();
        mxfp8_cache.clear();
        nvfp4_cache.clear();
        sm120_w2.release();
        ev_emb_h2d.reset();
        ev_tok_h2d.reset();
        ev_x_ready.reset();
        ev_d2h_done.reset();
        ev_h2d_done.reset();
        ev_h2d_slot_done[0].reset();
        ev_h2d_slot_done[1].reset();
        ev_cpu_y_consumed[0].reset();
        ev_cpu_y_consumed[1].reset();
        ev_ffn_stage_ready[0].reset();
        ev_ffn_stage_ready[1].reset();
        ev_ffn_stage_done[0].reset();
        ev_ffn_stage_done[1].reset();
        for (int s = 0; s < 2; ++s) {
            if (d_ffn_stage[s]) { cudaFree(d_ffn_stage[s]); d_ffn_stage[s] = nullptr; }
        }
        ffn_stage_bytes = 0;
        h_ffn_x[0].reset();
        h_ffn_x[1].reset();
        h_ffn_y[0].reset();
        h_ffn_y[1].reset();
        for (auto& b : vmm_k) b.release();
        for (auto& b : vmm_v) b.release();
        vmm_k.clear();
        vmm_v.clear();
        host_kv_bufs.clear();
        host_kv_bytes = 0;
        host_kv_pinned_bytes = 0;
        for (void* p : ptrs_) cudaFree(p);
        ptrs_.clear();
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (copy_out_stream) { cudaStreamDestroy(copy_out_stream); copy_out_stream = nullptr; }
        if (copy_in_stream) { cudaStreamDestroy(copy_in_stream); copy_in_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        alloc_bytes = 0;
    }

private:
    std::vector<void*> ptrs_;
};

int32_t sample_from_logits(const float* logits, int vocab, const SampleOptions& opts, std::mt19937_64& rng) {
    if (opts.temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    struct Cand { int id; float p; };
    std::vector<Cand> cands;
    cands.reserve(opts.top_k > 0 ? std::min(opts.top_k, vocab) : 256);

    float max_l = logits[0];
    for (int i = 1; i < vocab; ++i) max_l = std::max(max_l, logits[i]);

    const float inv_t = 1.0f / opts.temperature;
    for (int i = 0; i < vocab; ++i) {
        cands.push_back({i, (logits[i] - max_l) * inv_t});
    }
    if (opts.top_k > 0 && opts.top_k < vocab) {
        std::nth_element(cands.begin(), cands.begin() + opts.top_k, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.p > b.p; });
        cands.resize(static_cast<size_t>(opts.top_k));
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });

    double sum = 0.0;
    for (auto& c : cands) {
        c.p = std::exp(c.p);
        sum += c.p;
    }
    const double inv_sum = 1.0 / sum;
    for (auto& c : cands) c.p = static_cast<float>(c.p * inv_sum);

    if (opts.min_p > 0.0f && !cands.empty()) {
        const float thresh = opts.min_p * cands[0].p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
        cands.resize(keep);
    }
    if (opts.top_p < 1.0f && !cands.empty()) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].p;
            if (cum >= opts.top_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
    }

    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += c.p;
    std::uniform_real_distribution<double> dist(0.0, final_sum);
    const double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += c.p;
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}

// Pre-scan GGUF tensor byte counts so plan_glimmer_placement() gets exact per-layer sizes before GPU upload.
void prescan_gguf_for_planner(const std::string& target_gguf, const std::string& draft_gguf,
                              GlimmerPlacementRequest& req, bool& out_selector_bf16_ok) {
    out_selector_bf16_ok = false;
    auto gm = GgufReader::open(target_gguf);
    req.swa_window = gm.get_i32("muse-glimmer.attention.sliding_window", kGlimmerSwaWindow);
    const int n_layers = gm.get_i32("muse-glimmer.block_count", kGlimmerLayers);
    const int lim = std::min(n_layers, kGlimmerLayers);
    uint64_t total_active = 0;

    auto tbytes = [&](const GgufReader& r, const std::string& name) -> uint64_t {
        const auto* ti = r.find_tensor(name);
        if (!ti) return 0ull;
        return tensor_payload_bytes(ti->qtype, ti->dims);
    };

    for (int l = 0; l < lim; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint64_t ffn =
            tbytes(gm, p + "ffn_gate.weight") +
            tbytes(gm, p + "ffn_up.weight") +
            tbytes(gm, p + "ffn_down.weight");
        const uint64_t non_ffn =
            tbytes(gm, p + "attn_q.weight") +
            tbytes(gm, p + "attn_k.weight") +
            tbytes(gm, p + "attn_v.weight") +
            tbytes(gm, p + "attn_gate.weight") +
            tbytes(gm, p + "attn_output.weight") +
            6ull * 6656ull * sizeof(float); // norm vectors
        req.layer_ffn_bytes[static_cast<size_t>(l)] = ffn;
        req.layer_non_ffn_bytes[static_cast<size_t>(l)] = non_ffn;
        total_active += ffn + non_ffn;
    }
    const std::string out_name = gm.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    const auto* out_ti = gm.find_tensor(out_name);
    req.output_weight_qtype = out_ti ? out_ti->qtype : -1;
    req.head_and_norms_bytes = tbytes(gm, out_name) + 6656ull * sizeof(float);
    req.total_active_bytes = total_active + req.head_and_norms_bytes;

    if (!draft_gguf.empty()) {
        auto dm = GgufReader::open(draft_gguf);
        const auto* tp = dm.find_tensor("selector_predecessor.weight");
        const auto* ts = dm.find_tensor("selector_successor.weight");
        out_selector_bf16_ok = (tp != nullptr && ts != nullptr);
        uint64_t sel_raw_b = 0;
        uint64_t sel_bf16_b = 0;
        for (const auto* t : {tp, ts}) {
            if (!t) continue;
            sel_raw_b += tensor_payload_bytes(t->qtype, t->dims);
            if (t->dims.size() >= 2) sel_bf16_b += t->dims[0] * t->dims[1] * sizeof(uint16_t);
            else sel_bf16_b += tensor_payload_bytes(t->qtype, t->dims);
        }
        const uint64_t dm_tot = static_cast<uint64_t>(dm.total_tensor_bytes());
        req.selector_bytes = sel_bf16_b;
        req.draft_bytes = (dm_tot > sel_raw_b) ? (dm_tot - sel_raw_b) : 0ull;
    } else {
        req.selector_bytes = 0ull;
        req.draft_bytes = 0ull;
    }
}

struct BatchSlotRuntime {
    bool parked = false;   // a part-read prompt: all_tokens[0..pos) are in the slot's KV, no request runs (#11028)
    bool active = false;
    int pos = 0;
    int generated = 0;
    int max_tokens = 1;
    int32_t last_token = 0;
    SampleOptions opts{};
    std::mt19937_64 rng{42ULL};
    uint64_t ze_seed = 42ULL;
    double decode_start_s = 0.0;
    std::vector<int32_t> pen_hist;
    std::vector<int32_t> all_tokens; // prompt + generated tokens held in this slot
    int64_t swa_oldest = 0;          // earliest token still intact in this slot's SWA ring
    uint64_t last_used = 0;
};

} // namespace

struct GlimmerCvecHostTables {
    std::vector<float> dir;
    std::vector<float> s;
    int first = 0;
    int last = -1;
    int single = -1;
    int steered = 0;
};

GlimmerCvecHostTables load_glimmer_control_vectors(const GlimmerEngineOptions& opts,
                                                    int n_layers, int n_embd) {
    GlimmerCvecHostTables out;
    out.dir.assign(static_cast<size_t>(n_layers) * static_cast<size_t>(n_embd), 0.0f);
    out.s.assign(static_cast<size_t>(n_layers), 0.0f);
    if (opts.control_vectors.empty()) return out;

    std::vector<float> data(static_cast<size_t>(n_layers) * static_cast<size_t>(n_embd), 0.0f);
    std::vector<bool> have(static_cast<size_t>(n_layers), false);
    for (const auto& cv : opts.control_vectors) {
        GgufReader f = GgufReader::open(cv.path);
        const auto* arch = f.get_meta("general.architecture");
        if (arch == nullptr || arch->type != GgufValType::STRING || arch->s != "controlvector") {
            throw std::runtime_error(cv.path +
                                     ": not a control vector GGUF (general.architecture is not 'controlvector')");
        }
        int found = 0;
        for (int l = 1; l < n_layers; ++l) {
            const std::string name = "direction." + std::to_string(l);
            const GgufTensorInfo* ti = f.find_tensor(name);
            if (ti == nullptr) continue;
            if (ti->qtype != 0) {
                throw std::runtime_error(cv.path + ": " + name + " must be F32");
            }
            uint64_t elems = 1;
            for (uint64_t d : ti->dims) {
                if (d != 0 && elems > std::numeric_limits<uint64_t>::max() / d) {
                    throw std::runtime_error(cv.path + ": " + name + " element count overflow");
                }
                elems *= d;
            }
            if (elems != static_cast<uint64_t>(n_embd)) {
                throw std::runtime_error(cv.path + ": " + name + " must contain " +
                                         std::to_string(n_embd) + " f32 elements");
            }
            std::vector<uint8_t> raw;
            f.read_tensor_bytes(name, raw);
            if (raw.size() != static_cast<size_t>(n_embd) * sizeof(float)) {
                throw std::runtime_error(cv.path + ": " + name + " is truncated");
            }
            std::vector<float> row(static_cast<size_t>(n_embd));
            std::memcpy(row.data(), raw.data(), raw.size());
            float* dst = data.data() + static_cast<size_t>(l) * static_cast<size_t>(n_embd);
            for (int j = 0; j < n_embd; ++j) dst[j] += cv.scale * row[static_cast<size_t>(j)];
            have[static_cast<size_t>(l)] = true;
            ++found;
        }
        if (found == 0) {
            throw std::runtime_error(cv.path + ": no direction.<layer> tensors");
        }
    }

    const int first = (opts.control_vector_first <= 0) ? 1 : opts.control_vector_first;
    const int last = (opts.control_vector_last <= 0 || opts.control_vector_last >= n_layers)
                         ? (n_layers - 1)
                         : opts.control_vector_last;
    const int single = (opts.cvec_mode == 0) ? opts.control_vector_single : -1;
    if (single >= 0 && (single >= n_layers || !have[static_cast<size_t>(single)])) {
        throw std::runtime_error("--cvec-dir single:" + std::to_string(single) +
                                 ": the vector has no direction for that layer");
    }
    for (int l = first; l <= last; ++l) {
        const int src = (single >= 0) ? single : l;
        if (src < 0 || src >= n_layers || !have[static_cast<size_t>(src)]) continue;
        const float* d = data.data() + static_cast<size_t>(src) * static_cast<size_t>(n_embd);
        if (opts.cvec_mode == 0) {
            double nrm = 0.0;
            for (int j = 0; j < n_embd; ++j) nrm += static_cast<double>(d[j]) * d[j];
            nrm = std::sqrt(nrm);
            if (!(nrm > 0.0)) continue;
            out.s[static_cast<size_t>(l)] = static_cast<float>(nrm);
            float* dst = out.dir.data() + static_cast<size_t>(l) * static_cast<size_t>(n_embd);
            for (int j = 0; j < n_embd; ++j) dst[j] = static_cast<float>(d[j] / nrm);
        } else {
            out.s[static_cast<size_t>(l)] = 1.0f;
            std::copy(d, d + n_embd,
                      out.dir.begin() + static_cast<size_t>(l) * static_cast<size_t>(n_embd));
        }
        ++out.steered;
    }
    if (out.steered == 0) {
        throw std::runtime_error("the control vector has no direction in layers " +
                                 std::to_string(first) + ".." + std::to_string(last));
    }
    out.first = first;
    out.last = last;
    out.single = single;
    return out;
}

struct GlimmerEngine::Impl {
    static constexpr int kMaxDraft = 16;
    static constexpr int kMaxSoloVerify = 64;   // Wide-64 linear suffix max verify width
    static constexpr int kGraphWidthCount = 7;  // W in {1, 2, 4, 8, 16, 32, 64}
    static constexpr int kBatchBucketCount = 7; // B in {1, 2, 4, 8, 16, 32, 64}

    GlimmerEngineOptions options;
    GlimmerRuntimeFlags flags;
    static constexpr int kMaxGpus = GlimmerModelData::kMaxGpus;
    std::shared_ptr<GlimmerModelData> model_owner;   // lanes share the weights of the engine that loaded them
    GlimmerModelData& model;
    const bool is_lane;
    GlimmerPlacementPlan saved_plan{};
    EngineRuntimeInfo rt_info;

    int max_ctx = 4096;
    int parallel_slots = 1;
    KvMode global_kv_mode = KvMode::Fp16;
    KvMode swa_kv_mode = KvMode::Fp16;
    kernels::KvCacheFmt global_kv_fmt = kernels::KvCacheFmt::Fp16;
    kernels::KvCacheFmt swa_kv_fmt = kernels::KvCacheFmt::Fp16;
    bool elastic = false;
    bool use_kv_split = true;
    int kv_init_tokens = 4096;
    int kv_mapped_tokens = 0;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    std::unique_ptr<GlimmerVision> vision;
    uint64_t vram_cap_bytes = 0;
    NcImageCache image_cache;

    int kMaxChunk = 256;
    int kv_splits_t1 = 64;
    int kv_splits_t16 = 32;
    bool use_fast_exp2 = false;
    bool disable_tc16 = false;
    bool disable_nvfp4_fast = false;
    struct DispatchCounters {
        uint64_t tiled_tc = 0;
        uint64_t tiled_ext_tc = 0;
        uint64_t tiled_gemv = 0;
        uint64_t tiled_ffn = 0;
        uint64_t tiled_qkvg = 0;
        uint64_t r4t_tc = 0;
        uint64_t nvfp4_tc = 0;
        uint64_t nvfp4_qkvg = 0;
        uint64_t nvfp4_ffn = 0;
        uint64_t tiled_pf = 0;
        uint64_t kv_split_rs = 0;
        uint64_t cond_bursts = 0;
        uint64_t tree_rounds = 0;
        uint64_t shadow_hits = 0;
        uint64_t pascal_dp4a = 0;
        uint64_t pascal_i8_pf = 0;
        uint64_t volta_i8h = 0;
        uint64_t volta_4p8c = 0;
        uint64_t volta_fused = 0;
        uint64_t turing_imma = 0;
        uint64_t turing_pf16f = 0;
        uint64_t turing_pfi8 = 0;
    };
    DispatchCounters dispatch_cnt;
    bool use_q4k_group_repack = false;
    bool use_kvq_tc_split = false;
    bool use_kv_split_rs = false;
    bool use_batch_sync_consolidate = false;
    bool volta_pack_q4k = true;
    bool volta_tiles70 = true;
    int volta_target_blocks = v70::kDefaultTargetBlocks;
    int volta_tiles70_warps = tiles70::kDefaultWarps;
    GlimmerArchClass arch_class = GlimmerArchClass::Unknown;
    bool use_fp8_prefill = false;
    bool use_sm86_fast_prefill = false;
    bool use_sm75_fast_prefill = false;
    bool use_nvfp4_prefill = true;
    bool use_suffix = true;
    bool suffix_strict = true;
    bool use_ze_spec = false;
    int draft_offer_k = 15;
    Df2SelectorMode df2_selector = Df2SelectorMode::Tree;
    float df2_tau = 1.5f;
    float df2_beta0 = 0.5f;
    float df2_beta_deep = 0.5f;
    float df2_gamma = 1.0f;
    float df2_logz = 0.0f;
    float df2_tau_ramp = 0.0f;
    bool df2_adaptive = false;
    bool active_tree_verify = false;
    int tc16_bm_mode = 0;
    bool prof_ops = false;
    bool prof_rounds = false;
    bool cvec_active = false;
    int cvec_mode = 1;
    std::vector<float> cvec_dir_host;
    std::vector<float> cvec_s_host;
    bool tap_pinned = false;           // Auto-enabled on dual-GPU without P2P (zero user env vars!)
    bool enable_kv_flash_fp32 = false; // Auto-enabled on Turing/Volta/Pascal (sm < 8.0)
    bool enable_sm61_dp4a = false;     // Auto-enabled on Pascal (sm_61) / Volta (sm_70)
    int kv_resident_layers = kGlimmerGlobalLayers; // 0..13 global NoPE layers in VRAM; rest host-mapped
    bool allow_sm61_dp4a(const DeviceWorkspace& w) const {
        return enable_sm61_dp4a && ((w.sm_major == 6 && w.sm_minor >= 1) || w.sm_major >= 7);
    }

    SuffixDrafter suffix;
    GlimmerBpeCodec shadow_codec_bpe;
    HostDFlashSelector host_selector;
    std::unique_ptr<HostFfnPool> host_ffn_pool;
    bool has_cpu_ffn = false;
    uint64_t host_job_req_id = 1;

    // Paged multi-request continuous batching state
    bool paged_batch_active = false;
    int n_global_layers = 0;
    std::vector<int> global_layer_idx; // [n_layers] -> 0..n_global_layers-1 or -1 for SWA
    int batch_prefill_chunk = 256;
    int batch_swa_cap = 2304;
    int max_pages_per_slot = 0;
    int64_t total_phys_pages = 0;
    SharedKvPageCore kv_pool;
    TieredKvTracker tiered_kv;
    uint64_t batch_fence = 1;
    uint64_t batch_use_seq = 0;
    int solo_slot = 0;
    int admitting_slot = -1;
    std::vector<BatchSlotRuntime> batch_slots_state;
    PinnedBuf<int32_t> h_slot_ids;
    PinnedBuf<int32_t> h_slot_pos;
    PinnedBuf<int32_t> h_batch_tokens;
    std::vector<int32_t> h_prefill_slot_ids;
    std::vector<int32_t> h_prefill_slot_pos;

    // Host selector pinned staging (~17 KiB D2H + ~1 KiB H2D)
    PinnedBuf<kernels::DraftCand> h_df_cands;
    PinnedBuf<uint8_t> h_df_cand_cnt;
    PinnedBuf<float> h_df_gate;
    PinnedBuf<int32_t> h_df_ids_sel;
    PinnedBuf<float> h_df_cand_q_sel;

    // Profiling state
    struct OpStat { double ms = 0.0; uint64_t calls = 0; double bytes = 0.0; };
    OpStat op_stats[8];          // 0=qkvg, 1=attn, 2=wo, 3=ffn_gu, 4=ffn_dn, 5=lm_head, 6=norm_misc, 7=draft
    OpStat qtype_stats[64];      // indexed by qtype (0..63)
    int prof_op_cat = -1;
    int prof_op_t_filter = 16;
    bool prof_ops_active = false;
    CudaEventGuard ev_op0;
    CudaEventGuard ev_op1;

    // Compact modulo ring capacities (no power-of-2 4096 rounding)
    int target_sw_win = 0;
    int target_swa_alloc_cap = 0;
    int target_swa_ring_cap = 0;
    int draft_sw_win = 0;
    int draft_kv_alloc_cap = 0;
    int draft_kv_ring_cap = 0;
    int max_k = 0;
    int max_logit_rows = kMaxDraft;

    // Universal exact 2-stage bit-plane LM head (on tail device model.num_gpus - 1)
    bphead::BitplaneHead bp_head;
    bool use_bitplane_head = false;

    // Zero-copy host-mapped token_embd table for GPU batched embedding gather
    void* d_emb_table = nullptr;
    bool emb_table_registered = false;
    PinnedBuf<int32_t> h_tok_ids;
    bool h_tok_busy = false;

    DeviceWorkspace ws[kMaxGpus];
    PinnedBuf<float> h_emb;
    PinnedBuf<float> h_batch_logits;
    size_t h_batch_logits_cap = 0;
    PinnedBuf<int32_t> h_out_ids;
    PinnedBuf<int32_t> h_out_acc;
    bool h_emb_busy = false;
    int h_emb_busy_dev = 0;
    std::vector<float> h_logits;
    std::vector<int32_t> h_ids;

    // Penalty sparse buffers on tail device
    int32_t* d_pen_rows = nullptr;
    int32_t* d_pen_ids = nullptr;
    int32_t* d_pen_cnts = nullptr;
    float* d_pen_rep = nullptr;
    float* d_pen_freq = nullptr;
    float* d_pen_pres = nullptr;
    size_t pen_cap = 0;
    int pen_param_cap = 0;
    std::vector<int32_t> h_pen_rows;
    std::vector<int32_t> h_pen_ids;
    std::vector<int32_t> h_pen_cnts;
    std::vector<float> h_pen_rep;
    std::vector<float> h_pen_freq;
    std::vector<float> h_pen_pres;

    // Solo prompt prefix cache state
    std::vector<int32_t> cached_prompt;
    bool kv_corrupted = false;
    int kv_valid_end = 0;
    int cur_pos0 = 0;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;

    // #11615: 2-slot host-RAM SWA tail checkpoints (0 B VRAM) so rollbacks past target_swa_ring_cap
    // restore the live SWA window instead of wiping the entire prefix cache to 0.
    struct SwaHostCheckpoint {
        SwaCheckpointRange range{};
        int buf_rows = 0;
        size_t row_bytes = 0;
        std::vector<uint8_t> k_data;
        std::vector<uint8_t> v_data;
        void clear() { range = {}; buf_rows = 0; row_bytes = 0; k_data.clear(); v_data.clear(); }
        bool covers(int matched, int sw_win) const noexcept {
            return !k_data.empty() && !v_data.empty() && buf_rows > 0 && range.covers(matched, sw_win);
        }
        int best_match(int raw_matched, int sw_win) const noexcept {
            if (k_data.empty() || v_data.empty() || buf_rows <= 0) return 0;
            return range.best_match(raw_matched, sw_win);
        }
    };
    SwaHostCheckpoint swa_ckpt[2];
    bool swa_ckpt_allowed = false;

    void clear_swa_checkpoints() {
        swa_ckpt[0].clear();
        swa_ckpt[1].clear();
    }

    void trim_swa_checkpoints(int write_pos) {
        bool need_sync = false;
        for (int i = 0; i < 2; ++i) {
            if (!swa_ckpt[i].range.valid() || write_pos >= swa_ckpt[i].range.anchor_pos) continue;
            SwaCheckpointRange probe = swa_ckpt[i].range;
            if (!probe.trim_to(write_pos, target_sw_win)) need_sync = true;
        }
        if (need_sync) {
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (!swa_ckpt[i].range.valid() || write_pos >= swa_ckpt[i].range.anchor_pos) continue;
            if (!swa_ckpt[i].range.trim_to(write_pos, target_sw_win)) {
                swa_ckpt[i].clear();
            }
        }
    }

    void promote_swa_checkpoint_if_needed(int resume_pos) {
        if (!swa_ckpt_allowed || paged_batch_active || tp_active) return;
        if (should_promote_swa_checkpoint(swa_ckpt[0].range, swa_ckpt[1].range, resume_pos, target_sw_win)) {
            std::swap(swa_ckpt[0], swa_ckpt[1]);
            swa_ckpt[1].clear();
        }
    }

    bool can_restore_swa_checkpoint(int raw_matched) const noexcept {
        if (!swa_ckpt_allowed || paged_batch_active || tp_active || raw_matched <= 0) return false;
        return swa_ckpt[1].covers(raw_matched, target_sw_win) ||
               swa_ckpt[0].covers(raw_matched, target_sw_win);
    }

    int best_swa_checkpoint_match(int raw_matched) const noexcept {
        if (!swa_ckpt_allowed || paged_batch_active || tp_active || raw_matched <= 0) return 0;
        return std::max(swa_ckpt[1].best_match(raw_matched, target_sw_win),
                        swa_ckpt[0].best_match(raw_matched, target_sw_win));
    }

    void save_swa_checkpoint(int slot, int anchor_pos) {
        if (!swa_ckpt_allowed || paged_batch_active || tp_active || slot < 0 || slot > 1) return;
        const int ring_cap = target_swa_ring_cap;
        if (ring_cap <= 0 || ring_cap >= max_ctx || target_sw_win <= 0 || anchor_pos < target_sw_win) return;
        // #12314: Capture the full available SWA ring (up to ring_cap) so growing sessions keep maximum
        // rollback coverage (e.g. 2,048 tokens on swa_ring=6144 instead of truncating at sw_win+1024).
        const int rows = std::min(anchor_pos, ring_cap);
        const int oldest = anchor_pos - rows;
        if (oldest < static_cast<int>(target_swa_oldest)) return;
        const auto& cfg = model.cfg;
        const size_t rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        int n_swa = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) ++n_swa;
        }
        if (n_swa <= 0 || rb == 0) return;
        auto& ck = swa_ckpt[slot];
        if (!ck.k_data.empty() || !ck.v_data.empty()) {
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
            }
        }
        const size_t layer_bytes = static_cast<size_t>(rows) * rb;
        const size_t total_bytes = static_cast<size_t>(n_swa) * layer_bytes;
        try {
            ck.k_data.resize(total_bytes);
            ck.v_data.resize(total_bytes);
        } catch (...) {
            ck.clear();
            return;
        }
        const int s0 = oldest % ring_cap;
        const int n1 = std::min(rows, ring_cap - s0);
        const int n2 = rows - n1;
        int sw_i = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            const uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                                    ? reinterpret_cast<const uint8_t*>(w.cache_k[l])
                                    : reinterpret_cast<const uint8_t*>(w.cache_k8[l]);
            const uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                                    ? reinterpret_cast<const uint8_t*>(w.cache_v[l])
                                    : reinterpret_cast<const uint8_t*>(w.cache_v8[l]);
            uint8_t* hk = ck.k_data.data() + static_cast<size_t>(sw_i) * layer_bytes;
            uint8_t* hv = ck.v_data.data() + static_cast<size_t>(sw_i) * layer_bytes;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(hk, dk + static_cast<size_t>(s0) * rb,
                                               static_cast<size_t>(n1) * rb, cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(hv, dv + static_cast<size_t>(s0) * rb,
                                               static_cast<size_t>(n1) * rb, cudaMemcpyDeviceToHost, w.stream));
            if (n2 > 0) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(hk + static_cast<size_t>(n1) * rb, dk,
                                                   static_cast<size_t>(n2) * rb, cudaMemcpyDeviceToHost, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(hv + static_cast<size_t>(n1) * rb, dv,
                                                   static_cast<size_t>(n2) * rb, cudaMemcpyDeviceToHost, w.stream));
            }
            ++sw_i;
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        ck.buf_rows = rows;
        ck.row_bytes = rb;
        ck.range = SwaCheckpointRange{anchor_pos, oldest};
    }

    int restore_swa_checkpoint_for(int raw_matched) {
        if (!swa_ckpt_allowed || paged_batch_active || tp_active || raw_matched <= 0) return 0;
        const int m1 = swa_ckpt[1].best_match(raw_matched, target_sw_win);
        const int m0 = swa_ckpt[0].best_match(raw_matched, target_sw_win);
        const SwaHostCheckpoint* ck = nullptr;
        int matched = 0;
        if (m1 > 0 && m1 >= m0) {
            ck = &swa_ckpt[1];
            matched = m1;
        } else if (m0 > 0) {
            ck = &swa_ckpt[0];
            matched = m0;
        }
        if (!ck || matched <= 0) return 0;
        const int ring_cap = target_swa_ring_cap;
        if (ring_cap <= 0 || ring_cap >= max_ctx) return 0;
        const int earliest = std::max(0, matched + 1 - target_sw_win);
        const int rows = matched - earliest;
        if (rows <= 0) return matched;
        const int src_off = earliest - ck->range.oldest_pos;
        const size_t rb = ck->row_bytes;
        const size_t layer_bytes = static_cast<size_t>(ck->buf_rows) * rb;
        const int d0 = earliest % ring_cap;
        const int n1 = std::min(rows, ring_cap - d0);
        const int n2 = rows - n1;
        const auto& cfg = model.cfg;
        int sw_i = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                              ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                              : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
            uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                              ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                              : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
            const uint8_t* hk = ck->k_data.data() + static_cast<size_t>(sw_i) * layer_bytes + static_cast<size_t>(src_off) * rb;
            const uint8_t* hv = ck->v_data.data() + static_cast<size_t>(sw_i) * layer_bytes + static_cast<size_t>(src_off) * rb;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(d0) * rb, hk,
                                               static_cast<size_t>(n1) * rb, cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(d0) * rb, hv,
                                               static_cast<size_t>(n1) * rb, cudaMemcpyHostToDevice, w.stream));
            if (n2 > 0) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, hk + static_cast<size_t>(n1) * rb,
                                                   static_cast<size_t>(n2) * rb, cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, hv + static_cast<size_t>(n1) * rb,
                                                   static_cast<size_t>(n2) * rb, cudaMemcpyHostToDevice, w.stream));
            }
            ++sw_i;
        }
        target_swa_oldest = earliest;
        return matched;
    }

    // Dedicated pre-penalty pinned host logits snapshot so next_token's D2H cannot clobber LP (#11761).
    PinnedBuf<float> h_raw_logits;
    std::string last_lp_line;
    std::vector<int32_t> lp_ord;

    // Dual-GPU synchronization & staging
    // A host buffer between two cards: the source fills it (ev_out), the target empties it (ev_in).  Each card boundary has
    // its own and each card with a tap layer a ring, so several prompt chunks can be on different cards at the same time.
    struct StageXfer {
        PinnedBuf<float> h;
        // Long chunks: device buffers on both sides and a copy stream on each card, so neither card stops computing meanwhile.
        float* d_out = nullptr;
        float* d_in = nullptr;
        cudaStream_t cs_out = nullptr;
        cudaStream_t cs_in = nullptr;
        CudaEventGuard ev_filled;   // d_out holds the chunk (source card)
        CudaEventGuard ev_sent;     // d_out is free again (source card)
        CudaEventGuard ev_arrived;  // d_in holds the chunk (target card)
        CudaEventGuard ev_used;     // d_in is free again (target card)
        bool sent = false;
        bool used = false;
        CudaEventGuard ev_out;
        CudaEventGuard ev_in;
        bool pending = false;
        void create(int src, int dst, size_t floats) {
            h.alloc(floats);
            ev_out.create(src, cudaEventDisableTiming);
            ev_in.create(dst, cudaEventDisableTiming);
        }
        void reset() { ev_out.reset(); ev_in.reset(); h.reset(); pending = false; }
    };
    static constexpr int kTapRing = 3;
    // The queue of each card, shared by all requests: a turn starts on the card when the one handed out before it is over.
    struct CardQueue { std::mutex m; cudaEvent_t last = nullptr; };
    struct CardQueues { CardQueue q[kMaxGpus][3]; };   // 0 writing, 1 reading, 2 the drafter
    std::shared_ptr<CardQueues> queues;
    CudaEventGuard ev_turn[kMaxGpus][3];
    struct Turn {
        Impl* im = nullptr;
        int dev = 0, kind = 0;
        cudaStream_t s = nullptr;
        std::unique_lock<std::mutex> hold;
        void take(Impl* i, int d, int k, cudaStream_t stream) {
            give();
            if (!i->queues || !i->ev_turn[d][k]) return;
            im = i; dev = d; kind = k; s = stream;
            auto& q = i->queues->q[d][k];
            hold = std::unique_lock<std::mutex>(q.m);
            if (q.last && q.last != i->ev_turn[d][k].get()) GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(s, q.last, 0));
        }
        void give() {
            if (!hold.owns_lock()) return;
            (void)cudaSetDevice(dev);
            const cudaError_t e = cudaEventRecord(im->ev_turn[dev][kind].get(), s);
            if (e == cudaSuccess) im->queues->q[dev][kind].last = im->ev_turn[dev][kind].get();
            hold.unlock();
            GLIMMER_CUDA_CHECK(e);
        }
        ~Turn() { if (hold.owns_lock()) { (void)cudaSetDevice(dev); if (cudaEventRecord(im->ev_turn[dev][kind].get(), s) == cudaSuccess) im->queues->q[dev][kind].last = im->ev_turn[dev][kind].get(); } }
    };
    static constexpr int kWaveDeep = 2;          // steps handed out ahead of the cards
    CudaEventGuard ev_stage[kMaxGpus][kWaveDeep];
    float* d_tap_out[kMaxGpus] = {};             // tap layer output (16 bits with hop16), on its own card
    float* d_tap_in = nullptr;                   // the same on the drafter's card
    bool hop16 = false;                          // 16-bit hand-off between cards: opt-in (STRATA_GLIMMER_HOP16=1), 3+ cards only
    size_t hop_bytes(int T, int H) const {
        return hop16 ? static_cast<size_t>(T) * (static_cast<size_t>(H) * sizeof(__half) + sizeof(float))
                     : static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
    }
    static float* hop_scale(float* buf, int T, int H) {   // the row scales behind the rows
        return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(buf) + static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(__half));
    }
    void hop_pack(const float* x, float* buf, int T, int H, cudaStream_t s) {
        if (!hop16) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(buf, x, hop_bytes(T, H), cudaMemcpyDeviceToDevice, s));
            return;
        }
        k_hop_pack<<<static_cast<unsigned>(T), 256, 0, s>>>(x, reinterpret_cast<__half*>(buf), hop_scale(buf, T, H), H);
    }
    void hop_unpack(float* buf, float* x, int T, int H, int stride, cudaStream_t s) {
        if (!hop16) {
            const size_t row = static_cast<size_t>(H) * sizeof(float);
            GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(x, static_cast<size_t>(stride) * sizeof(float), buf, row, row, static_cast<size_t>(T),
                                                 cudaMemcpyDeviceToDevice, s));
            return;
        }
        k_hop_unpack<<<static_cast<unsigned>(T), 256, 0, s>>>(reinterpret_cast<const __half*>(buf), hop_scale(buf, T, H), x, H, stride);
    }
    static constexpr int kAsyncHopTokens = 128;
    StageXfer hop[kMaxGpus];
    StageXfer tapx[kMaxGpus][kTapRing];
    // Staggered prefill: what the drafter needs of a chunk waits in host memory, per tapped layer, until the chunk is through the last GPU.
    // A layer on GPU d has num_gpus - d chunks waiting at most.
    struct TapHold { PinnedBuf<float> h; CudaEventGuard ev_out, ev_in; bool used = false; };
    std::vector<std::vector<TapHold>> tap_hold;
    int tap_hold_rows = 0;
    bool tap_hold_off = false;   // no pinned memory for it
    static constexpr size_t kTapHoldMax = 1ull << 30;
    int hold_chunk = -1;   // >= 0: forward_target_body leaves the drafter's data of this chunk there
    bool init_tap_hold(int T) {
        const auto& tl = model.df_cfg.target_layers;
        if (!tap_pinned || tap_hold_off || !model.df_cfg.enabled || tl.empty()) return false;
        if (T <= tap_hold_rows) return true;
        const auto waiting = [&](size_t i) { return static_cast<size_t>(model.draft_device - model.layers[static_cast<size_t>(tl[i] - 1)].device); };
        size_t n = 0;
        for (size_t i = 0; i < tl.size(); ++i) n += waiting(i) ? waiting(i) + 1 : 0;
        if (n * hop_bytes(T, model.cfg.n_embd) > kTapHoldMax) return false;
        try {
            tap_hold = std::vector<std::vector<TapHold>>(tl.size());
            for (size_t i = 0; i < tl.size(); ++i) {
                if (!waiting(i)) continue;
                tap_hold[i] = std::vector<TapHold>(waiting(i) + 1);
                for (auto& x : tap_hold[i]) {
                    x.h.alloc((hop_bytes(T, model.cfg.n_embd) + sizeof(float) - 1) / sizeof(float));
                    x.ev_out.create(model.layers[static_cast<size_t>(tl[i] - 1)].device, cudaEventDisableTiming);
                    x.ev_in.create(model.draft_device, cudaEventDisableTiming);
                }
            }
        } catch (const std::exception&) {
            tap_hold.clear();
            tap_hold_rows = 0;
            tap_hold_off = true;
            return false;
        }
        tap_hold_rows = T;
        return true;
    }
    void load_tap_hold(int chunk, int T) {
        const int H = model.cfg.n_embd;
        auto& tw = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        for (size_t i = 0; i < tap_hold.size(); ++i) {
            if (tap_hold[i].empty()) continue;   // the layer is on the drafter's card
            auto& x = tap_hold[i][static_cast<size_t>(chunk) % tap_hold[i].size()];
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, x.ev_out.get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_tap_in, x.h.get(), hop_bytes(T, H), cudaMemcpyHostToDevice, tw.stream));
            hop_unpack(d_tap_in, tw.taps + i * static_cast<size_t>(H), T, H, 5 * H, tw.stream);
            GLIMMER_CUDA_CHECK(cudaEventRecord(x.ev_in.get(), tw.stream));
            x.used = true;
        }
    }
    int tapx_next[kMaxGpus] = {};
    bool p2p_ok = false;
    bool tp_active = false;
    sm120w2::TpAllReduceChannel tp_ar;
    PinnedBuf<float> h_tp_ar[2];
    CudaEventGuard ev_tp_d2h[2];
    CudaEventGuard ev_tp_h2d[2];
    bool tp_ar_events_primed = false;
    bool tp_force_sync_host = false;

    // Task 18c opt-in head-major FP16 global KV (`STRATA_GLIMMER_KV_HEADMAJOR=1`) -> `launch_gqa128_fp16`
    bool kv_headmajor_fp16 = false;
    int graph_hm_kv_len = 0;
    int cur_hm_len = 0;

    // #11341/#11286 Host-RAM conversation slot KV cache (`--slot-cache-mib`)
    HostSlotCache slot_cache;

    int tail_device() const noexcept { return tp_active ? 0 : (model.num_gpus - 1); }
    int local_n_head() const noexcept { return tp_active ? (model.cfg.n_head / 2) : model.cfg.n_head; }
    int local_n_kv() const noexcept { return tp_active ? (model.cfg.n_kv / 2) : model.cfg.n_kv; }
    int local_n_ff() const noexcept { return tp_active ? (model.cfg.n_ff / 2) : model.cfg.n_ff; }

    void check_tp_ar_ok() const {
        if (!tp_active || !tp_ar.available()) return;
        int bad_rank = -1;
        uint32_t bad_code = 0;
        if (!tp_ar.check_ok(&bad_rank, &bad_code)) {
            throw std::runtime_error("sm120 TP AllReduce channel error on rank " +
                                     std::to_string(bad_rank) + " code=" + std::to_string(bad_code));
        }
    }

    ParkedSlotKey make_slot_cache_key() const noexcept {
        ParkedSlotKey k{};
        k.global_kv_mode = static_cast<int>(global_kv_mode);
        k.swa_kv_mode = static_cast<int>(swa_kv_mode);
        k.sw_win = target_sw_win;
        k.kv_headmajor = kv_headmajor_fp16;
        k.tp_active = tp_active;
        k.n_global_layers = n_global_layers;
        k.n_swa_layers = model.cfg.n_layers - n_global_layers;
        k.max_ctx = max_ctx;
        k.n_kv_local = local_n_kv();
        return k;
    }

    void park_live_solo_slot(const ParkedSlotEntry* restoring = nullptr) {
        if (!slot_cache.enabled() || paged_batch_active || kv_corrupted) return;
        const int kv_len = std::min(kv_valid_end, static_cast<int>(cached_prompt.size()));
        if (kv_len <= 0) return;

        const auto& cfg = model.cfg;
        const int n_kv_l = local_n_kv();
        const int ring_cap = target_swa_ring_cap;
        const int swa_old = std::min<int>(kv_len, static_cast<int>(std::max<int64_t>(0, target_swa_oldest)));
        const int swa_rows = std::max(0, kv_len - swa_old);
        const size_t g_rb = kv_row_bytes_for_mode(global_kv_mode, n_kv_l, cfg.head_dim);
        const size_t s_rb = kv_row_bytes_for_mode(swa_kv_mode, n_kv_l, cfg.head_dim);
        const int n_swa = cfg.n_layers - n_global_layers;

        const size_t g_layer_bytes = static_cast<size_t>(kv_len) * g_rb;
        const size_t s_layer_bytes = static_cast<size_t>(swa_rows) * s_rb;
        const size_t g_total = static_cast<size_t>(n_global_layers) * g_layer_bytes;
        const size_t s_total = static_cast<size_t>(n_swa) * s_layer_bytes;

        auto snapshot_rank = [&](int rank,
                                 std::vector<uint8_t>& gk, std::vector<uint8_t>& gv,
                                 std::vector<uint8_t>& sk, std::vector<uint8_t>& sv) {
            int gi = 0, si = 0;
            for (int l = 0; l < cfg.n_layers; ++l) {
                const int d = tp_active ? rank : model.layers[l].device;
                auto& w = ws[d];
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                if (cfg.sw_pattern[l] == 0) {
                    const uint8_t* dk = (global_kv_mode == KvMode::Fp16)
                                            ? reinterpret_cast<const uint8_t*>(w.cache_k[l])
                                            : reinterpret_cast<const uint8_t*>(w.cache_k8[l]);
                    const uint8_t* dv = (global_kv_mode == KvMode::Fp16)
                                            ? reinterpret_cast<const uint8_t*>(w.cache_v[l])
                                            : reinterpret_cast<const uint8_t*>(w.cache_v8[l]);
                    uint8_t* hk = gk.data() + static_cast<size_t>(gi) * g_layer_bytes;
                    uint8_t* hv = gv.data() + static_cast<size_t>(gi) * g_layer_bytes;
                    if (kv_headmajor_fp16 && global_kv_mode == KvMode::Fp16) {
                        const size_t head_row_b = static_cast<size_t>(cfg.head_dim) * sizeof(__half);
                        const size_t head_cap_b = static_cast<size_t>(max_ctx) * head_row_b;
                        const size_t head_len_b = static_cast<size_t>(kv_len) * head_row_b;
                        for (int h = 0; h < n_kv_l; ++h) {
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hk + static_cast<size_t>(h) * head_len_b,
                                                          dk + static_cast<size_t>(h) * head_cap_b,
                                                          head_len_b, cudaMemcpyDeviceToHost));
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hv + static_cast<size_t>(h) * head_len_b,
                                                          dv + static_cast<size_t>(h) * head_cap_b,
                                                          head_len_b, cudaMemcpyDeviceToHost));
                        }
                    } else {
                        GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk, g_layer_bytes, cudaMemcpyDeviceToHost));
                        GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv, g_layer_bytes, cudaMemcpyDeviceToHost));
                    }
                    ++gi;
                } else {
                    if (swa_rows > 0) {
                        const uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                                                ? reinterpret_cast<const uint8_t*>(w.cache_k[l])
                                                : reinterpret_cast<const uint8_t*>(w.cache_k8[l]);
                        const uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                                                ? reinterpret_cast<const uint8_t*>(w.cache_v[l])
                                                : reinterpret_cast<const uint8_t*>(w.cache_v8[l]);
                        uint8_t* hk = sk.data() + static_cast<size_t>(si) * s_layer_bytes;
                        uint8_t* hv = sv.data() + static_cast<size_t>(si) * s_layer_bytes;
                        if (ring_cap > 0 && ring_cap < max_ctx) {
                            const int s0 = swa_old % ring_cap;
                            const int n1 = std::min(swa_rows, ring_cap - s0);
                            const int n2 = swa_rows - n1;
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk + static_cast<size_t>(s0) * s_rb,
                                                          static_cast<size_t>(n1) * s_rb, cudaMemcpyDeviceToHost));
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv + static_cast<size_t>(s0) * s_rb,
                                                          static_cast<size_t>(n1) * s_rb, cudaMemcpyDeviceToHost));
                            if (n2 > 0) {
                                GLIMMER_CUDA_CHECK(cudaMemcpy(hk + static_cast<size_t>(n1) * s_rb, dk,
                                                              static_cast<size_t>(n2) * s_rb, cudaMemcpyDeviceToHost));
                                GLIMMER_CUDA_CHECK(cudaMemcpy(hv + static_cast<size_t>(n1) * s_rb, dv,
                                                              static_cast<size_t>(n2) * s_rb, cudaMemcpyDeviceToHost));
                            }
                        } else {
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hk, dk + static_cast<size_t>(swa_old) * s_rb,
                                                          s_layer_bytes, cudaMemcpyDeviceToHost));
                            GLIMMER_CUDA_CHECK(cudaMemcpy(hv, dv + static_cast<size_t>(swa_old) * s_rb,
                                                          s_layer_bytes, cudaMemcpyDeviceToHost));
                        }
                    }
                    ++si;
                }
            }
        };

        auto snapshot = [&](ParkedSlotEntry& e) {
            e.swa_oldest = swa_old;
            e.swa_rows = swa_rows;
            e.global_row_bytes = g_rb;
            e.swa_row_bytes = s_rb;
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
            }
            snapshot_rank(0, e.global_k, e.global_v, e.swa_k, e.swa_v);
            if (tp_active) snapshot_rank(1, e.tp1_global_k, e.tp1_global_v, e.tp1_swa_k, e.tp1_swa_v);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        };
        const std::span<const int32_t> ids(cached_prompt.data(), static_cast<size_t>(kv_len));
        if (slot_cache.park(make_slot_cache_key(), ids, g_total, s_total, restoring, snapshot)) {
            std::fprintf(stderr, "[glimmer] slot_cache parked %d tokens (%.1f MiB used / %.1f MiB budget, entries=%zu)\n",
                         kv_len,
                         static_cast<double>(slot_cache.used_bytes()) / (1024.0 * 1024.0),
                         static_cast<double>(slot_cache.budget_bytes()) / (1024.0 * 1024.0),
                         slot_cache.entry_count());
        }
    }

    bool restore_parked_solo_slot(const ParkedSlotEntry& e, int matched) {
        if (paged_batch_active || matched <= 0 || matched > e.kv_len) return false;
        const auto& cfg = model.cfg;
        const int n_kv_l = local_n_kv();
        const int ring_cap = target_swa_ring_cap;
        const int earliest = (target_sw_win > 0)
                                 ? std::max(e.swa_oldest, std::max(0, matched + 1 - target_sw_win))
                                 : e.swa_oldest;
        if (earliest < e.swa_oldest || earliest > matched) return false;
        const int restore_swa_rows = matched - earliest;
        const int src_swa_off = earliest - e.swa_oldest;
        if (src_swa_off + restore_swa_rows > e.swa_rows) return false;

        ensure_kv_mapped(matched);

        const size_t g_rb = e.global_row_bytes;
        const size_t s_rb = e.swa_row_bytes;
        const size_t g_src_layer_b = static_cast<size_t>(e.kv_len) * g_rb;
        const size_t g_copy_b = static_cast<size_t>(matched) * g_rb;
        const size_t s_src_layer_b = static_cast<size_t>(e.swa_rows) * s_rb;

        auto restore_rank = [&](int rank,
                                const std::vector<uint8_t>& gk, const std::vector<uint8_t>& gv,
                                const std::vector<uint8_t>& sk, const std::vector<uint8_t>& sv) {
            int gi = 0, si = 0;
            for (int l = 0; l < cfg.n_layers; ++l) {
                const int d = tp_active ? rank : model.layers[l].device;
                auto& w = ws[d];
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                if (cfg.sw_pattern[l] == 0) {
                    uint8_t* dk = (global_kv_mode == KvMode::Fp16)
                                      ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                                      : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                    uint8_t* dv = (global_kv_mode == KvMode::Fp16)
                                      ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                                      : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                    const uint8_t* hk = gk.data() + static_cast<size_t>(gi) * g_src_layer_b;
                    const uint8_t* hv = gv.data() + static_cast<size_t>(gi) * g_src_layer_b;
                    if (kv_headmajor_fp16 && global_kv_mode == KvMode::Fp16) {
                        const size_t head_row_b = static_cast<size_t>(cfg.head_dim) * sizeof(__half);
                        const size_t head_cap_b = static_cast<size_t>(max_ctx) * head_row_b;
                        const size_t head_src_b = static_cast<size_t>(e.kv_len) * head_row_b;
                        const size_t head_cpy_b = static_cast<size_t>(matched) * head_row_b;
                        for (int h = 0; h < n_kv_l; ++h) {
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(h) * head_cap_b,
                                                               hk + static_cast<size_t>(h) * head_src_b,
                                                               head_cpy_b, cudaMemcpyHostToDevice, w.stream));
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(h) * head_cap_b,
                                                               hv + static_cast<size_t>(h) * head_src_b,
                                                               head_cpy_b, cudaMemcpyHostToDevice, w.stream));
                        }
                    } else {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, hk, g_copy_b, cudaMemcpyHostToDevice, w.stream));
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, hv, g_copy_b, cudaMemcpyHostToDevice, w.stream));
                    }
                    ++gi;
                } else {
                    if (restore_swa_rows > 0) {
                        uint8_t* dk = (swa_kv_mode == KvMode::Fp16)
                                          ? reinterpret_cast<uint8_t*>(w.cache_k[l])
                                          : reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                        uint8_t* dv = (swa_kv_mode == KvMode::Fp16)
                                          ? reinterpret_cast<uint8_t*>(w.cache_v[l])
                                          : reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                        const uint8_t* hk = sk.data() + static_cast<size_t>(si) * s_src_layer_b +
                                            static_cast<size_t>(src_swa_off) * s_rb;
                        const uint8_t* hv = sv.data() + static_cast<size_t>(si) * s_src_layer_b +
                                            static_cast<size_t>(src_swa_off) * s_rb;
                        if (ring_cap > 0 && ring_cap < max_ctx) {
                            const int d0 = earliest % ring_cap;
                            const int n1 = std::min(restore_swa_rows, ring_cap - d0);
                            const int n2 = restore_swa_rows - n1;
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(d0) * s_rb, hk,
                                                               static_cast<size_t>(n1) * s_rb, cudaMemcpyHostToDevice, w.stream));
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(d0) * s_rb, hv,
                                                               static_cast<size_t>(n1) * s_rb, cudaMemcpyHostToDevice, w.stream));
                            if (n2 > 0) {
                                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk, hk + static_cast<size_t>(n1) * s_rb,
                                                                   static_cast<size_t>(n2) * s_rb, cudaMemcpyHostToDevice, w.stream));
                                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv, hv + static_cast<size_t>(n1) * s_rb,
                                                                   static_cast<size_t>(n2) * s_rb, cudaMemcpyHostToDevice, w.stream));
                            }
                        } else {
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dk + static_cast<size_t>(earliest) * s_rb, hk,
                                                               static_cast<size_t>(restore_swa_rows) * s_rb,
                                                               cudaMemcpyHostToDevice, w.stream));
                            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dv + static_cast<size_t>(earliest) * s_rb, hv,
                                                               static_cast<size_t>(restore_swa_rows) * s_rb,
                                                               cudaMemcpyHostToDevice, w.stream));
                        }
                    }
                    ++si;
                }
            }
        };

        restore_rank(0, e.global_k, e.global_v, e.swa_k, e.swa_v);
        if (tp_active) {
            restore_rank(1, e.tp1_global_k, e.tp1_global_v, e.tp1_swa_k, e.tp1_swa_v);
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));

        clear_swa_checkpoints();
        cached_prompt.assign(e.tokens.begin(), e.tokens.begin() + matched);
        kv_valid_end = matched;
        target_swa_oldest = earliest;
        draft_kv_oldest = matched;
        draft_kv_valid_from = matched;
        kv_corrupted = false;
        std::fprintf(stderr, "[glimmer] slot_cache restored %d/%d tokens from host RAM (swa_oldest=%d)\n",
                     matched, e.kv_len, earliest);
        return true;
    }

    CudaEventGuard ev_tap[kMaxGpus];
    CudaEventGuard ev_tap_done;
    CudaEventGuard ev_draft_out;

    // CUDA Graphs: solo per-width W in {1, 2, 4, 8, 16, 32, 64}, draft, and batched decode B in {1, 2, 4, 8, 16, 32, 64}
    // State: 0 = cold (eager warmup to populate cuBLASLt caches), 1 = warm (capture+launch), 2 = captured/attempted.
    cudaGraphExec_t graph_greedy_no_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_no_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_greedy_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_greedy_tree_taps[kGraphWidthCount] = {};
    uint8_t graph_greedy_tree_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_raw_tree_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_tree_taps_state[kGraphWidthCount] = {};
    cudaGraph_t graph_verify16_raw = nullptr;
    cudaGraphExec_t graph_raw_no_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_no_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_raw_taps[kGraphWidthCount] = {};
    uint8_t graph_raw_taps_state[kGraphWidthCount] = {};
    cudaGraphExec_t graph_draft = nullptr;
    cudaGraph_t graph_draft_raw = nullptr;
    uint8_t graph_draft_state = 0;
    cudaGraphExec_t graph_draft_linear = nullptr;
    uint8_t graph_draft_linear_state = 0;
    cudaGraph_t graph_tap_ingest16_raw = nullptr;
    cudaGraphExec_t graph_tap_ingest16 = nullptr;
    uint8_t graph_tap_ingest16_state = 0;
    bool graph_tap_ingest16_tried = false;
    condloop::CondLoopRunner cond_loop;
    bool cond_loop_tried = false;
    rank1::Rank1Bank rank1_bank;
    cudaGraphExec_t graph_batch_greedy[kBatchBucketCount] = {};
    uint8_t graph_batch_greedy_state[kBatchBucketCount] = {};
    cudaGraphExec_t graph_batch_raw[kBatchBucketCount] = {};
    uint8_t graph_batch_raw_state[kBatchBucketCount] = {};
    PinnedBuf<int32_t> h_df_anchor;
    PinnedBuf<float> h_df_surv;
    PinnedBuf<int32_t> h_tree_parent;
    PinnedBuf<int32_t> h_tree_depth;
    PinnedBuf<uint16_t> h_tree_mask;
    PinnedBuf<float> h_tree_prob;

    struct RepackedEntry {
        GpuMatrix* mat = nullptr;
        int dev = 0;
        int priority = 0;
        size_t bytes = 0;
    };
    std::vector<RepackedEntry> repacked_entries;

    struct CacheInvalidateGuard {
        Impl* impl = nullptr;
        bool active = false;
        explicit CacheInvalidateGuard(Impl* p) : impl(p), active(p != nullptr) {}
        ~CacheInvalidateGuard() {
            if (active && impl) impl->invalidate_cache();
        }
        void disarm() { active = false; }
    };

    void fetch_raw_logits_host(int row_idx) {
        const int td = tail_device();
        auto& w = ws[td];
        const size_t vocab = static_cast<size_t>(model.cfg.vocab_size);
        if (h_raw_logits.count() < vocab) h_raw_logits.alloc(vocab);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            h_raw_logits.get(),
            w.logits + static_cast<size_t>(row_idx) * vocab,
            vocab * sizeof(float),
            cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
    }

    void format_lp_line_from_host_logits(int32_t token, const SampleOptions& opts) {
        last_lp_line = format_lp_line(
            h_raw_logits.get(), model.cfg.vocab_size, token,
            opts.logprobs_k, opts.allowed_token_ids, lp_ord);
    }

    void invalidate_cache() {
        cached_prompt.clear();
        clear_swa_checkpoints();
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_valid_end = 0;
        kv_corrupted = true;
    }

    bool allow_tc16(const DeviceWorkspace& w) const noexcept {
        return ((w.sm_major > 7) || (w.sm_major == 7 && w.sm_minor >= 5)) && !disable_tc16;
    }

    bool allow_fp8_tc(const DeviceWorkspace& w) const noexcept {
        return w.sm_major > 8 || (w.sm_major == 8 && w.sm_minor >= 9);
    }

    bool can_gpu_embed() const noexcept {
        return d_emb_table != nullptr && embed_qtype_gpu_supported(model.tok_embd.qtype, model.cfg.n_embd);
    }

    void gather_embed_gpu(DeviceWorkspace& w, const int32_t* d_ids, float* out_f32,
                          int T, bool rms_norm) const {
        const int qt = model.tok_embd.qtype;
        const int H = model.cfg.n_embd;
        const int V = model.cfg.vocab_size;
        if (qt == 12 && ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor)) {
            ada_sm89::launch_ada_gather_embed_q4k(
                d_emb_table, d_ids, out_f32, T, H, V, rms_norm, model.cfg.rms_eps, w.stream);
            return;
        }
        launch_gather_embed_any_f32(
            d_emb_table, qt, d_ids, out_f32, T, H, V, w.stream, rms_norm, model.cfg.rms_eps);
    }

    bool use_nvfp4_fast(const DeviceWorkspace& w) const noexcept {
        return !disable_nvfp4_fast && nvfp4fast::available(w.sm_major, w.sm_minor);
    }

    int nvfp4_fast_max_t(const DeviceWorkspace& w) const noexcept {
        return gb10::nvfp4_fast_max_t(w.sm_major, w.sm_minor);
    }

    bool sm120_w2_handles_decode(const DeviceWorkspace& w, const GpuMatrix& mat, int T) const noexcept {
        return w.sm120_w2.available() && !mat.packed && !mat.nvfp4_prepacked &&
               mat.nvfp4_scale == 1.0f && !d_ptr_is_tiled(mat) && (r4_tiled_ptr(mat) == nullptr) &&
               w.sm120_w2.supports_decode(mat.qtype, T, mat.n_out, mat.n_in, mat.d_ptr);
    }

    bool sm120_w2_handles_prefill(const DeviceWorkspace& w, const GpuMatrix& mat, int T) const noexcept {
        return w.sm120_w2.available() && !mat.packed && !mat.nvfp4_prepacked &&
               mat.nvfp4_scale == 1.0f && !d_ptr_is_tiled(mat) && (r4_tiled_ptr(mat) == nullptr) &&
               w.sm120_w2.supports_prefill(mat.qtype, T, mat.n_out, mat.n_in, mat.d_ptr);
    }

    bool will_use_nvfp4_lt(const DeviceWorkspace& w, const GpuMatrix& mat, int T,
                           bool is_batched_decode = false) const noexcept {
        if (!use_fp8_prefill || !nvfp4lt::available(w.sm_major, w.sm_minor) ||
            w.mxfp8_act_sf == nullptr || ((mat.n_in & 31) != 0) || ((mat.n_out & 15) != 0)) {
            return false;
        }
        // Native NVFP4 (qtype=40): prepacked uses Blackwell cuBLASLt above nvfp4_fast_max_t
        // (T>=8 on sm_120; T>=17 on 48-SM GB10 sm_121), nvfp4fast fused TC below, and Q8_1 GEMV at T=1..3.
        if (mat.qtype == 40) {
            const int prepacked_min_t = use_nvfp4_fast(w) ? (nvfp4_fast_max_t(w) + 1) : 8;
            return (mat.nvfp4_prepacked ? (T >= prepacked_min_t) : (T >= 16)) &&
                   mat.n_in >= 64 && ((mat.n_in & 63) == 0);
        }
        // Non-NVFP4 <= 4.5 bpw quantized packs: keep T <= 32 on 1-pass tc16_wide; use NVFP4 cuBLASLt for T >= 64 (C=64 & prefill).
        if (!use_nvfp4_prefill || is_float_qtype(mat.qtype) || bphead::is_beneficial_for_qtype(mat.qtype)) {
            return false;
        }
        if (mat.qtype == 42 && ((mat.n_in & 63) != 0)) return false;
        // #12774: On BwSmall (e.g. RTX 5060 Ti / 5070 / 5080), keep NVFP4 cuBLASLt enabled across all
        // T >= 64 chunks (matches 0.1.94 fast path on IQ3_XXS/IQ2_*/Q4_K; GLIMMER_PREFILL_MXFP8=1 opts into MXFP8).
        return (T >= 64) && (mat.n_out >= 1024 || !is_batched_decode);
    }

    bool will_use_mxfp8_lt(const DeviceWorkspace& w, const GpuMatrix& mat, int T,
                           bool is_batched_decode = false) const noexcept {
        if (!use_fp8_prefill || !mxfp8::available(w.sm_major, w.sm_minor) ||
            w.mxfp8_act_sf == nullptr || is_float_qtype(mat.qtype) ||
            mat.nvfp4_prepacked ||
            ((mat.n_in & 31) != 0) || ((mat.n_out & 15) != 0)) {
            return false;
        }
        if (will_use_nvfp4_lt(w, mat, T, is_batched_decode)) return false;
        // Keep T <= 64 on 1-pass tc16_wide when enabled; use MXFP8 cuBLASLt for dense prefill (T > 64) or non-TC16 fallback.
        if (T > 64 || (!allow_tc16(w) && T >= 32)) {
            return true;
        }
        return false;
    }

    bool will_use_fp4_tc(const DeviceWorkspace& w, const GpuMatrix& mat, int T) const noexcept {
        if (mat.nvfp4_prepacked || will_use_nvfp4_lt(w, mat, T, false)) return false;
        return mat.qtype == 40 && T >= 16 &&
               fp4tc::available(w.sm_major, w.sm_minor) &&
               mat.n_in >= fp4tc::kStepK && ((mat.n_in & 63) == 0) && ((mat.n_out & 15) == 0);
    }

    bool will_use_q8_1_proj(const DeviceWorkspace& w, const GpuMatrix& mat, int T,
                            bool is_batched_decode) const noexcept {
        if (mat.packed) return T == 1 && mat.packed_q4k();
        if (is_float_qtype(mat.qtype) || ((mat.n_in & 31) != 0)) return false;
        if (mat.nvfp4_prepacked) return use_nvfp4_fast(w) ? (T <= 3) : (T <= 7);
        if (mat.qtype == 40 && T <= 3 && ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor) && ((mat.n_in & 63) == 0)) {
            return false;
        }
        if (will_use_nvfp4_lt(w, mat, T, is_batched_decode)) return false;
        if (will_use_mxfp8_lt(w, mat, T, is_batched_decode)) return false;
        if (will_use_fp4_tc(w, mat, T)) return false;
        return (T <= 16) || (T <= 64 && (is_batched_decode || allow_tc16(w)));
    }

    void wait_h_emb() {
        if (!h_emb_busy) return;
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[h_emb_busy_dev].ev_emb_h2d.get()));
        h_emb_busy = false;
    }

    void wait_h_tok() {
        if (!h_tok_busy) return;
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(ws[0].ev_tok_h2d.get()));
        h_tok_busy = false;
    }

    int active_target_swa_ring_cap() const noexcept {
        return paged_batch_active ? batch_swa_cap : target_swa_ring_cap;
    }

    void note_target_kv_write(int pos0, int T) {
        const int cap = active_target_swa_ring_cap();
        if (cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - cap;
            if (evicted > target_swa_oldest) target_swa_oldest = evicted;
        }
    }

    void note_draft_kv_write(int pos0, int T) {
        if (draft_kv_ring_cap > 0 && T > 0) {
            const int64_t evicted = static_cast<int64_t>(pos0) + T - draft_kv_ring_cap;
            if (evicted > draft_kv_oldest) draft_kv_oldest = evicted;
        }
    }

    template <typename Fn>
    bool run_or_capture_graph(int dev, cudaStream_t stream,
                              cudaGraphExec_t& exec, uint8_t& state, Fn&& body,
                              cudaGraph_t* out_raw_graph = nullptr,
                              bool warmup_first = false) {
        if (state == 0 && warmup_first) {
            // Run 1 eager pass first so cuBLASLt heuristic caches & lazy modules initialize outside capture.
            state = 1;
            body();
            return true;
        }
        if (state < 2) {
            state = 2;
#ifdef _WIN32
            // #11509 / #12774: Keep 768 MiB WDDM graph capture guard on <= 12 GB cards to avoid Shared GPU Memory
            // thrashing, while allowing 16+ GB cards to capture ~25 MiB solo graphs down to 384 MiB free.
            {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return false;
                }
                const size_t min_graph_free = (total_b <= (13ull << 30)) ? (768ull << 20) : (384ull << 20);
                if (free_b < min_graph_free) {
                    return false;
                }
            }
#endif
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try {
                    body();
                } catch (...) {
                    cudaStreamEndCapture(stream, &g);
                    if (g) cudaGraphDestroy(g);
                    throw;
                }
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g) {
                    const cudaError_t inst_err = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
                    if (inst_err != cudaSuccess) {
                        cudaGetLastError();
                        cudaGraphDestroy(g);
                        exec = nullptr;
                    } else if (exec) {
                        const cudaError_t up_err = cudaGraphUpload(exec, stream);
                        if (up_err != cudaSuccess) {
                            cudaGetLastError();
                            cudaSetDevice(dev);
                            cudaGraphExecDestroy(exec);
                            cudaGraphDestroy(g);
                            exec = nullptr;
                        } else if (out_raw_graph != nullptr) {
                            if (*out_raw_graph) cudaGraphDestroy(*out_raw_graph);
                            *out_raw_graph = g;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    } else {
                        cudaGraphDestroy(g);
                    }
                } else {
                    cudaGetLastError();
                    if (g) cudaGraphDestroy(g);
                }
            } else {
                cudaGetLastError();
            }
        }
        if (exec) {
            if (cudaGraphLaunch(exec, stream) == cudaSuccess) {
                return true;
            }
            cudaGetLastError();
            cudaSetDevice(dev);
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        return false;
    }

    static void compute_compact_ring_caps(int max_ctx_v, int sw_win, int max_write_t,
                                          int& out_alloc_cap, int& out_ring_cap) noexcept {
        if (sw_win <= 0 || sw_win >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
            return;
        }
        const int64_t need = static_cast<int64_t>(sw_win) + static_cast<int64_t>(max_write_t);
        if (need >= max_ctx_v) {
            out_alloc_cap = max_ctx_v;
            out_ring_cap = 0;
        } else {
            out_alloc_cap = static_cast<int>(need);
            out_ring_cap = static_cast<int>(need);
        }
    }

    explicit Impl(const GlimmerEngineOptions& opts, const Impl* primary = nullptr)
        : model_owner(primary ? primary->model_owner : std::make_shared<GlimmerModelData>()),
          model(*model_owner),
          is_lane(primary != nullptr),
          options(opts),
          flags(GlimmerRuntimeFlags::from_process_env()),
          max_ctx(std::max(64, opts.max_context)),
          parallel_slots(std::clamp(opts.parallel_slots, 1, 64)),
          elastic(opts.elastic),
          use_kv_split(flags.kv_split),
          kv_init_tokens(std::max(256, std::min(max_ctx, opts.kv_init_tokens))),
          mmproj_path(opts.mmproj_path),
          mmproj_keep_ram(opts.mmproj_keep_ram),
          use_fast_exp2(opts.fast_exp2 || flags.fast_exp2),
          disable_tc16(opts.disable_tc16 || flags.no_tc16),
          disable_nvfp4_fast(parse_env_bool(std::getenv("GLIMMER_DISABLE_NVFP4_FAST"), false)),
          use_q4k_group_repack(flags.q4k_group_repack),
          use_kvq_tc_split(flags.kvq_tc_split),
          use_kv_split_rs(flags.kv_split_rs_override != 0),
          use_batch_sync_consolidate(flags.batch_sync_consolidate),
          volta_pack_q4k(flags.pack_q4k),
          volta_tiles70(flags.tiles70),
          volta_target_blocks(flags.v70_blocks),
          volta_tiles70_warps(flags.tiles70_warps),
          draft_offer_k((opts.draft_offer_k == 4 || opts.draft_offer_k == 7 || opts.draft_offer_k == 8 || opts.draft_offer_k == 15)
                            ? opts.draft_offer_k
                            : 15),
          df2_selector((opts.df2_selector >= 0 && opts.df2_selector <= 3)
                           ? static_cast<Df2SelectorMode>(opts.df2_selector)
                           : flags.df2_selector),
          df2_tau((opts.df2_tau > 0.0f) ? std::clamp(opts.df2_tau, 0.1f, 10.0f) : flags.df2_tau),
          df2_beta0((opts.df2_beta0 >= 0.0f) ? std::clamp(opts.df2_beta0, 0.0f, 2.0f) : flags.df2_beta0),
          df2_beta_deep((opts.df2_beta_deep >= 0.0f) ? std::clamp(opts.df2_beta_deep, 0.0f, 2.0f) : flags.df2_beta_deep),
          df2_gamma((opts.df2_gamma > 0.0f) ? std::clamp(opts.df2_gamma, 0.1f, 1.0f) : flags.df2_gamma),
          df2_logz((opts.df2_logz >= 0.0f) ? std::clamp(opts.df2_logz, 0.0f, 2.0f) : flags.df2_logz),
          df2_tau_ramp((opts.df2_tau_ramp >= 0.0f) ? std::clamp(opts.df2_tau_ramp, 0.0f, 1.0f) : flags.df2_tau_ramp),
          df2_adaptive((opts.df2_adaptive >= 0) ? (opts.df2_adaptive != 0) : flags.df2_adaptive),
          suffix_strict((opts.suffix_strict >= 0) ? (opts.suffix_strict != 0) : flags.suffix_strict),
          prof_ops(opts.profile_ops || flags.profile_ops),
          prof_rounds(opts.profile_rounds || flags.profile) {
        if (df2_adaptive && df2_selector == Df2SelectorMode::Greedy) {
            // Upgrade to Bellman DP so cumulative survival probabilities are populated for adaptive width.
            df2_selector = Df2SelectorMode::Bellman;
        }

        if (opts.gpus < 1 || opts.gpus > kMaxGpus) {
            throw std::runtime_error("strata-glimmer supports --gpus 1 to 8");
        }
        if (parallel_slots > 1 && opts.gpus > 1) {
            throw std::runtime_error("Multi-request continuous batching (--parallel > 1) requires --gpus 1");
        }
        // Match T=1 and T=16 Global KV split count (32) on <= 32K contexts for tighter greedy parity.
        kv_splits_t1 = flags.has_kv_splits_t1
                           ? std::clamp(flags.kv_splits_t1, 1, DeviceWorkspace::kMaxKvSplits)
                           : ((max_ctx <= 32768) ? 32 : 64);
        if (flags.has_kv_splits_t16) {
            kv_splits_t16 = std::clamp(flags.kv_splits_t16, 1, DeviceWorkspace::kMaxKvSplits);
        }
        use_ze_spec = flags.ze_spec();
        tc16_bm_mode = flags.tc16_bm_mode;

        // 1. Probe CUDA devices & Host RAM for whole-PC placement planning.
        int dev_count = 0;
        GLIMMER_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (dev_count < opts.gpus) {
            throw std::runtime_error("Requested --gpus " + std::to_string(opts.gpus) +
                                     " but only " + std::to_string(dev_count) + " CUDA device(s) available");
        }

        GlimmerPlacementRequest preq{};
        preq.n_gpus = opts.gpus;
        preq.requested_ctx = max_ctx;
        preq.requested_parallel = parallel_slots;
        preq.kv_override = kv_mode_to_planner_fmt(opts.kv_mode);
        preq.swa_kv_override = kv_mode_to_planner_fmt(opts.swa_kv_mode);
        if (opts.vram_reserve_mib > 0) {
            preq.vram_reserve_override_bytes = static_cast<uint64_t>(opts.vram_reserve_mib) * kMiB;
            preq.vram_reserve_is_floor = true;
        } else if (flags.vram_reserve_mib >= GlimmerRuntimeFlags::kMinVramReserveMib) {
            preq.vram_reserve_override_bytes = static_cast<uint64_t>(flags.vram_reserve_mib) * kMiB;
            preq.vram_reserve_is_floor = false;
        }
        preq.draft_policy = opts.draft_gguf.empty() ? GlimmerDraftPolicy::Off : GlimmerDraftPolicy::On;
        preq.has_vision = !mmproj_path.empty();
        preq.vision_policy = (opts.vision_mode == VisionDeviceMode::Cpu) ? GlimmerVisionPolicy::Cpu
                           : (opts.vision_mode == VisionDeviceMode::Gpu) ? GlimmerVisionPolicy::Gpu
                                                                         : GlimmerVisionPolicy::Auto;
#ifdef _WIN32
        preq.is_windows = true;
#else
        preq.is_windows = false;
#endif
        const HostRamBudget host_ram = probe_host_ram_budget();
        preq.host_ram_available_bytes = host_ram.usable_budget_bytes;
        preq.host_pin_ceiling_bytes = host_ram.safe_pin_ceiling_bytes;
        if (flags.kv_resident_override >= 0) {
            preq.kv_resident_override = std::clamp(flags.kv_resident_override, 0, kGlimmerGlobalLayers);
        }
        uint64_t vram_cap_override_bytes = 0ull;
        const double eff_vram_cap_gib =
            (opts.vram_gib_cap >= GlimmerRuntimeFlags::kMinVramGibCap)
                ? opts.vram_gib_cap
                : flags.vram_gib_cap;
        if (eff_vram_cap_gib >= GlimmerRuntimeFlags::kMinVramGibCap) {
            vram_cap_override_bytes = static_cast<uint64_t>(eff_vram_cap_gib * static_cast<double>(kGiB));
        }
        vram_cap_bytes = vram_cap_override_bytes;

        bool any_pre_ampere = false;
        bool any_sm61 = false;
        bool any_sm86 = false;
        bool any_sm80_plus = false;
        for (int d = 0; d < opts.gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            cudaDeviceProp prop{};
            GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            size_t free_b = 0, total_b = 0;
            GLIMMER_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            if (d == 0) {
                preq.sm_major = prop.major;
                preq.sm_minor = prop.minor;
                preq.sm_count = prop.multiProcessorCount;
                preq.is_uma = (prop.integrated != 0);
            }
            if (prop.major < 8) any_pre_ampere = true;
            if (prop.major == 6 && prop.minor >= 1) any_sm61 = true;
            if (prop.major == 8 && prop.minor == 6) any_sm86 = true;
            if (prop.major >= 8) any_sm80_plus = true;
            const uint64_t safety_b = glimmer_vram_safety_reserve(static_cast<uint64_t>(total_b), prop.integrated != 0, preq.is_windows);
            const uint64_t res_b = glimmer_effective_vram_reserve(
                static_cast<uint64_t>(total_b), prop.integrated != 0, preq.is_windows,
                preq.vram_reserve_override_bytes, preq.vram_reserve_is_floor);
            const uint64_t add_b = std::min(safety_b, res_b);
            uint64_t eff_total = std::min<uint64_t>(
                static_cast<uint64_t>(total_b),
                static_cast<uint64_t>(free_b) + add_b);
            if (vram_cap_override_bytes > 0) {
                eff_total = std::min<uint64_t>(eff_total, vram_cap_override_bytes);
            }
            preq.vram_bytes[d] = (eff_total > 0) ? eff_total : static_cast<uint64_t>(total_b);
        }

        // Auto-enable per-generation optimal paths across ALL active GPUs (fixes mixed Ada+Turing #11094).
        // Each kernel dispatch site already gates on the executing device's w.sm_major / w.sm_minor.
        if (flags.kv_flash_fp32_override >= 0) {
            enable_kv_flash_fp32 = (flags.kv_flash_fp32_override != 0);
        } else {
            enable_kv_flash_fp32 = any_pre_ampere;
        }
        if (flags.sm61_dp4a_override >= 0) {
            enable_sm61_dp4a = (flags.sm61_dp4a_override != 0);
        } else {
            // Auto-ON on Pascal (sm_61) which lacks Tensor Cores; Volta (sm_70) uses 125-TFLOPS FP16 TC!
            enable_sm61_dp4a = any_sm61;
        }
        if (any_sm86) {
            if (flags.q4k_group_repack_override < 0) {
                use_q4k_group_repack = true;
            }
        }
        // SM80+ (Ampere/Ada/Hopper/Blackwell): split-stage Q4_0/Q5_0 KV-cache TC attention
        // delivers +55%..+67% faster 32K DFlash-2 decode and +3%..+10% faster quantized-KV
        // prefill with 100% bit-exact parity; GLIMMER_KVQ_TC_SPLIT=0 opts out.
        if (any_sm80_plus && flags.kvq_tc_split_override < 0) {
            use_kvq_tc_split = true;
        }

        bool selector_bf16_ok = false;
        prescan_gguf_for_planner(opts.target_gguf, opts.draft_gguf, preq, selector_bf16_ok);
        // A lane follows the plan made before the weights took the memory.
        GlimmerPlacementPlan plan = primary ? primary->saved_plan : plan_glimmer_placement(preq);
        arch_class = plan.arch;
        const uint64_t chunk_1024_shortfall = plan.chunk_1024_shortfall_bytes;

        // 2. Resolve final runtime options (honoring explicit user overrides over Auto).
        if (opts.kv_mode != KvMode::Auto) {
            global_kv_mode = opts.kv_mode;
        } else {
            global_kv_mode = planner_fmt_to_kv_mode(plan.global_kv_format);
        }
        global_kv_fmt = kv_mode_to_kernel_fmt(global_kv_mode);

        swa_kv_mode = planner_fmt_to_kv_mode(plan.swa_kv_format);
        swa_kv_fmt = kv_mode_to_kernel_fmt(swa_kv_mode);

        // Prefill chunk size (honor planner dynamic chunk 256/512/1024/2048/4096; always >= 64 for C64).
        if (opts.prefill_chunk > 0) {
            kMaxChunk = std::clamp(opts.prefill_chunk, 64, 4096);
        } else if (flags.prefill_chunk > 0) {
            kMaxChunk = std::clamp(flags.prefill_chunk, 64, 8192);
        } else {
            uint64_t total_usable = 0;
            for (uint64_t u : plan.usable_vram_bytes) total_usable += u;
            const bool tight_vram = (!preq.is_uma && total_usable <= 13ull * kGiB);
            const int min_auto_chunk =
                (plan.arch == GlimmerArchClass::Ada && parallel_slots > 1 && parallel_slots <= 8 && total_usable >= 20ull * kGiB)
                    ? 1024
                    : ((parallel_slots > 1 && parallel_slots < 16 && !tight_vram) ? 256 : 64);
            kMaxChunk = std::clamp(plan.prefill_chunk, min_auto_chunk, 4096);
            if (parallel_slots == 1 && tight_vram && plan.total_cpu_ffn_bytes > 0 && kMaxChunk > 128) {
                kMaxChunk = 128; // Saves ~180 MiB activation scratch on 12 GB spilled cards
            }
        }
        kMaxChunk = std::min(kMaxChunk, std::max(64, max_ctx));
        if (kMaxChunk < parallel_slots) kMaxChunk = std::max(64, batch_bucket(parallel_slots));
        // #12364: Re-budget final SWA ring, KV residency, and CPU FFN against actual resolved chunk & KV formats.
        if (!primary) {
            plan = plan_glimmer_buffers(preq, kMaxChunk, kv_mode_to_planner_fmt(global_kv_mode),
                                        kv_mode_to_planner_fmt(swa_kv_mode), opts.cpu_ffn_groups <= 0);
        }
        saved_plan = plan;
        kv_resident_layers = std::clamp(plan.kv_resident_layers, 0, kGlimmerGlobalLayers);
        if (opts.prefill_chunk == 0 && flags.prefill_chunk == 0 && kMaxChunk < 1024 && chunk_1024_shortfall > 0) {
            std::fprintf(stderr,
                         "[glimmer] prefill_chunk=%d (%.0f MiB short of chunk=1024; "
                         "use --kv q4_1/nvfp4 or reduce --ctx/--vram-reserve-mib for larger chunks)\n",
                         kMaxChunk, static_cast<double>(chunk_1024_shortfall) / (1024.0 * 1024.0));
        }

        // Suffix Lookahead policy (default ON standalone & chained unless explicitly disabled).
        if (opts.suffix_mode == 0) {
            use_suffix = false;
        } else if (opts.suffix_mode == 1) {
            use_suffix = true;
        } else {
            use_suffix = flags.suffix;
        }
        // Lazily load GGUF tokenizer metadata for SuffixDrafter ShadowCodec ONLY when suffix is enabled.
        if (use_suffix) {
            try {
                auto tr = GgufReader::open(opts.target_gguf, /*use_mmap=*/false);
                std::vector<std::string> tokens = tr.get_str_array("tokenizer.ggml.tokens");
                std::vector<std::string> merges = tr.get_str_array("tokenizer.ggml.merges");
                const std::string pre = tr.get_str("tokenizer.ggml.pre", "inkling2");
                std::vector<int32_t> tok_types;
                if (const auto* ty_meta = tr.get_meta("tokenizer.ggml.token_type");
                    ty_meta && ty_meta->type == GgufValType::ARRAY) {
                    tok_types.reserve(ty_meta->items.size());
                    for (const auto& item : ty_meta->items) tok_types.push_back(static_cast<int32_t>(item.as_i64()));
                }
                std::string sc_err;
                if (!tokens.empty() &&
                    shadow_codec_bpe.load_from_memory(tokens, std::move(merges), pre, /*ignore_merges=*/true,
                                                      tok_types.empty() ? nullptr : &tok_types, &sc_err)) {
                    ShadowCodec sc;
                    sc.ctx = &shadow_codec_bpe;
                    sc.piece = [](void* ctx, int32_t id, const char** data, size_t* len) -> bool {
                        return static_cast<const GlimmerBpeCodec*>(ctx)->piece(id, data, len);
                    };
                    sc.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
                        return static_cast<const GlimmerBpeCodec*>(ctx)->decode(ids, n, out);
                    };
                    sc.encode = [](void* ctx, const char* data, size_t len, std::vector<int32_t>& out) -> bool {
                        return static_cast<const GlimmerBpeCodec*>(ctx)->encode(data, len, out);
                    };
                    suffix.set_shadow_codec(sc);
                    std::fprintf(stderr, "[glimmer] ShadowCodec bound from GGUF metadata (vocab=%zu pre=%s)\n",
                                 shadow_codec_bpe.vocab_size(), pre.c_str());
                } else if (!sc_err.empty()) {
                    std::fprintf(stderr, "[glimmer] ShadowCodec skipped: %s\n", sc_err.c_str());
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[glimmer] ShadowCodec skipped: %s\n", e.what());
            }
        }

        // FP8 / MXFP8 / NVFP4 tiled TC prefill policy (SM89/90/120/121).
        const bool sm_has_fp8 = (preq.sm_major > 8) || (preq.sm_major == 8 && preq.sm_minor >= 9);
        if (opts.prefill_fp8 == 0) {
            use_fp8_prefill = false;
        } else if (opts.prefill_fp8 == 1) {
            use_fp8_prefill = sm_has_fp8;
        } else {
            use_fp8_prefill = sm_has_fp8 && plan.tuning.supports_fp8_tc && !flags.bf16_prefill;
        }
        // Ampere sm_86 (RTX 3090/3080): Per-Token Scaled FP16-16F (142 TFLOPS, Pos0KL < 0.0015) by default;
        // respects --prefill-fp8 0 and GLIMMER_BF16_PREFILL=1 for bit-exact BF16+FP32 fallback.
        use_sm86_fast_prefill = any_sm86 && (opts.prefill_fp8 != 0) && !flags.bf16_prefill;
        // Turing sm_75 (RTX 2080 Ti/2080/2070/2060): Per-Token Scaled FP16-16F (107.6 TFLOPS = 2x FP32-acc)
        // or opt-in INT8 IMMA (215 TOPS) by default; respects --prefill-fp8 0 and GLIMMER_BF16_PREFILL=1.
        use_sm75_fast_prefill = turing75::is_turing_sm75(preq.sm_major, preq.sm_minor) &&
                                (opts.prefill_fp8 != 0) && !flags.bf16_prefill;
        // DGX Spark GB10 (sm_121, 48 SMs, 273 GB/s LPDDR5X UMA): calibrate T=1 KV splits to 1 exact SM wave.
        if (!flags.has_kv_splits_t1 && gb10::is_gb10(preq.sm_major, preq.sm_minor)) {
            kv_splits_t1 = gb10::preferred_kv_splits_t1(
                preq.sm_major, preq.sm_minor, preq.sm_count, kGlimmerKvHeads, kv_splits_t1);
        }
        // GB10 (sm_121) keeps MXFP8 default for generic quantized prefill (bit-exact & fast) unless
        // explicitly A/B tested via GLIMMER_GB10_NVFP4_PREFILL=1.
        // On discrete SM120a (both BwBig and BwSmall), NVFP4 beats MXFP8 by +43% to +55% across pp512..pp32768 on Q4_K & IQ3_XXS.
        const bool default_nvfp4 = true;
        use_nvfp4_prefill = use_fp8_prefill &&
                            gb10::allow_cublaslt_nvfp4_prefill(preq.sm_major, preq.sm_minor) &&
                            ((flags.prefill_mxfp8_override >= 0)
                                 ? (flags.prefill_mxfp8_override == 0)
                                 : default_nvfp4);

        // Host-RAM DFlash-2 selector & CPU FFN load options.
        GlimmerLoadOptions load_opts{};
        if (opts.host_selector == 1) {
            load_opts.host_selector = selector_bf16_ok;
        } else if (opts.host_selector == 0) {
            load_opts.host_selector = false;
        } else {
            load_opts.host_selector = plan.selector_on_host && selector_bf16_ok;
        }
        if (opts.cpu_ffn_groups >= 0) {
            const int g = std::clamp(opts.cpu_ffn_groups, 0, kGlimmerFfnGroups);
            int planned_groups = 0;
            int planned_layers = 0;
            for (int l = 0; l < kGlimmerLayers; ++l) {
                load_opts.cpu_ffn_groups[l] = g;
                if (plan.cpu_ffn_groups[static_cast<size_t>(l)] > 0) {
                    ++planned_layers;
                    planned_groups += plan.cpu_ffn_groups[static_cast<size_t>(l)];
                }
            }
            const int forced_total = g * kGlimmerLayers;
            if (planned_groups > forced_total && plan.total_cpu_ffn_bytes > 0) {
                std::fprintf(stderr,
                             "[glimmer] WARNING: explicit --cpu-ffn %d overrides planner CPU FFN split "
                             "(planned %d layers / %d groups, %.2f GiB) to stay within the %.0f MiB VRAM reserve; "
                             "this can oversubscribe VRAM and trigger WDDM stalls/OOM (#11509). Use --cpu-ffn auto.\n",
                             g, planned_layers, planned_groups,
                             static_cast<double>(plan.total_cpu_ffn_bytes) / (1024.0 * 1024.0 * 1024.0),
                             static_cast<double>(plan.vram_safety_reserve_bytes) / (1024.0 * 1024.0));
            }
        } else {
            for (int l = 0; l < kGlimmerLayers; ++l) {
                load_opts.cpu_ffn_groups[l] = std::clamp(plan.cpu_ffn_groups[static_cast<size_t>(l)], 0, kGlimmerFfnGroups);
            }
        }

        const int split_override = (opts.split_layer > 0)
                                       ? opts.split_layer
                                       : ((opts.gpus == 2) ? plan.split_layer : 0);
        if (!opts.layer_counts.empty()) {
            if (static_cast<int>(opts.layer_counts.size()) != opts.gpus) {
                throw std::runtime_error("--layer-split needs one layer count per card");
            }
            for (int d = 0; d < opts.gpus; ++d) {
                load_opts.layer_dev.insert(load_opts.layer_dev.end(),
                                           static_cast<size_t>(std::max(0, opts.layer_counts[static_cast<size_t>(d)])), d);
            }
        } else if (opts.gpus > 2) {
            load_opts.layer_dev.assign(plan.layer_dev.begin(), plan.layer_dev.end());
        }

        // 3. Load optional CPU vision encoder & image caches.
        if (opts.image_cache_mib > 0) {
            image_cache.budget = static_cast<size_t>(opts.image_cache_mib) * 1024ULL * 1024ULL;
        }
        if (!mmproj_path.empty()) {
            vision = std::make_unique<GlimmerVision>();
            std::string verr;
            if (!vision->load(mmproj_path, verr)) {
                throw std::runtime_error("Failed to load --mmproj: " + verr);
            }
            const bool vision_gpu = (plan.vision_mode == GlimmerVisionMode::GpuLazy);
            const bool sm80_plus = (preq.sm_major >= 8);
            const bool vision_gpu_fast = vision_gpu &&
                                         ((flags.vision_gpu_fast_override >= 0)
                                              ? (flags.vision_gpu_fast_override == 1)
                                              : sm80_plus);
            vision->set_use_gpu(vision_gpu);
            vision->set_cpu_thread_cap_pct(70);
            if (flags.vision_gpu_fast_override >= 0 || flags.vision_gpu_resident) {
                vision->set_gpu_options(vision_gpu_fast, flags.vision_gpu_resident);
            } else {
                // Default-ON zero-env Universal ALL-GPU Dynamic Elastic Vision:
                // Stream2Slot BF16 TC on sm_80+ (0 MiB idle VRAM), upgraded to Warm-Keep Resident
                // only when prepare_image() sees >= ViT + 1 GiB spare VRAM; clean tower/CPU fallback.
                vision->set_gpu_auto_resident(false);
            }
            const char* vision_label = !vision_gpu ? "CPU/RAM (70%-cap, 0 VRAM)"
                                     : !vision_gpu_fast ? "GPU (elastic tower BF16, CPU fallback)"
                                     : flags.vision_gpu_resident ? "GPU (cuBLAS BF16, resident)"
                                     : "GPU (elastic stream-2slot BF16 TC, 0 MiB idle)";
            std::fprintf(stderr, "[glimmer] vision mmproj loaded on %s: %s (image_size=%d, proj_dim=%d)\n",
                         vision_label,
                         mmproj_path.c_str(), vision->image_size(), vision->proj_dim());
            if (!opts.image_cache_dir.empty() && opts.image_cache_disk_mib > 0) {
                const uint64_t ident = NcImageDiskCache::identity(
                    mmproj_path, vision->image_size(), 16, 2, vision->proj_dim());
                const std::string log_line = nc_image_disk().open(
                    opts.image_cache_dir, ident,
                    static_cast<size_t>(opts.image_cache_disk_mib) * 1024ULL * 1024ULL,
                    opts.image_cache_disk_days, vision->proj_dim());
                std::fprintf(stderr, "[glimmer] %s\n", log_line.c_str());
            }
        }

        load_opts.pack_q4k_sm70 = volta_pack_q4k;
        load_opts.tiles70_sm70 = volta_tiles70;
        // Decide 2-GPU Tensor Parallelism (`--tp 1` or auto on identical 2x sm_120 without CPU FFN split).
        bool want_tp = false;
        if (opts.gpus == 2 && parallel_slots == 1 && opts.lanes <= 1 && opts.split_layer == 0 && opts.layer_counts.empty()) {
            if (opts.tp_mode == 1) {
                want_tp = true;
            } else if (opts.tp_mode < 0 && plan.total_cpu_ffn_bytes == 0) {
                cudaDeviceProp p0{}, p1{};
                if (cudaGetDeviceProperties(&p0, 0) == cudaSuccess &&
                    cudaGetDeviceProperties(&p1, 1) == cudaSuccess &&
                    p0.major == 12 && p0.minor == 0 && p1.major == 12 && p1.minor == 0 &&
                    p0.multiProcessorCount == p1.multiProcessorCount) {
                    want_tp = true;
                }
            }
        }
        load_opts.tp_mode = want_tp;
        // 4. Load target (+ optional DFlash-2 draft) weights with placement options.
        if (!is_lane) model.load(opts.target_gguf, opts.draft_gguf, opts.gpus, split_override, load_opts);
        tp_active = model.tp_mode;
        if (!opts.rank1_adapter_path.empty()) {
            if (tp_active) {
                throw std::runtime_error("strata-glimmer: --rank1-adapter is not supported in 2-GPU tensor-parallel mode");
            }
            rank1::load_rank1_bank(
                rank1_bank, opts.rank1_adapter_path, model.cfg.n_layers, opts.rank1_scale,
                [&](int l, bool is_wo, int& dev, int& exp_in, int& exp_out) {
                    const auto& lw = model.layers[static_cast<size_t>(l)];
                    dev = lw.device;
                    const auto& mat = is_wo ? lw.wo : lw.wgate;
                    exp_in = mat.n_in;
                    exp_out = mat.n_out;
                });
        }
        if (opts.slot_cache_mib > 0) {
            slot_cache.set_budget_mib(std::max(1, opts.slot_cache_mib / std::max(1, opts.lanes)));   // the lanes share it
        }

        // 5. Validate loaded model dimensions & contracts.
        const auto& cfg = model.cfg;
        if (cfg.n_layers <= 0 ||
            static_cast<int>(model.layers.size()) != cfg.n_layers ||
            static_cast<int>(cfg.sw_pattern.size()) != cfg.n_layers) {
            throw std::runtime_error("strata-glimmer invalid target layer count/pattern");
        }
        if (cfg.n_embd <= 0 || (cfg.n_embd % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_embd divisible by 32 (got " +
                                     std::to_string(cfg.n_embd) + ")");
        }
        if (cfg.n_ff <= 0 || (cfg.n_ff % 32) != 0) {
            throw std::runtime_error("strata-glimmer requires positive n_ff divisible by 32 (got " +
                                     std::to_string(cfg.n_ff) + ")");
        }
        if (cfg.head_dim != 128) {
            throw std::runtime_error("strata-glimmer requires head_dim == 128 (got " +
                                     std::to_string(cfg.head_dim) + ")");
        }
        if (cfg.n_head <= 0 || cfg.n_kv <= 0 || (cfg.n_head % cfg.n_kv) != 0) {
            throw std::runtime_error("strata-glimmer invalid target head counts (n_head=" +
                                     std::to_string(cfg.n_head) + ", n_kv=" + std::to_string(cfg.n_kv) + ")");
        }
        if (cfg.n_kv * cfg.head_dim > 1024) {
            throw std::runtime_error("strata-glimmer requires target n_kv * head_dim <= 1024 (got " +
                                     std::to_string(cfg.n_kv * cfg.head_dim) + ")");
        }
        if (cfg.vocab_size <= 0) {
            throw std::runtime_error("strata-glimmer requires positive vocab_size (got " +
                                     std::to_string(cfg.vocab_size) + ")");
        }
        if (cfg.sliding_window < 0) {
            throw std::runtime_error("strata-glimmer requires non-negative target sliding_window");
        }
        if (model.output_weight.n_in != cfg.n_embd || model.output_weight.n_out != cfg.vocab_size) {
            throw std::runtime_error("strata-glimmer output_weight shape mismatch");
        }
        const size_t expected_emb_row_bytes =
            (model.tok_embd.qtype >= 0)
                ? row_byte_size(static_cast<uint32_t>(model.tok_embd.qtype), cfg.n_embd)
                : 0;
        if (model.tok_embd.n_embd != cfg.n_embd || model.tok_embd.vocab_size != cfg.vocab_size ||
            expected_emb_row_bytes == 0 || model.tok_embd.row_bytes != expected_emb_row_bytes ||
            model.tok_embd.data.size() % expected_emb_row_bytes != 0 ||
            model.tok_embd.data.size() / expected_emb_row_bytes != static_cast<size_t>(cfg.vocab_size)) {
            throw std::runtime_error("strata-glimmer token_embd shape/stride/payload mismatch");
        }

        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            if (dc.block_size != kMaxDraft) {
                throw std::runtime_error("strata-glimmer requires draft block_size == 16 (got " +
                                         std::to_string(dc.block_size) + ")");
            }
            if (dc.n_layers <= 0 || static_cast<int>(model.df_layers.size()) != dc.n_layers) {
                throw std::runtime_error("strata-glimmer invalid draft layer count");
            }
            if (dc.n_embd != cfg.n_embd) {
                throw std::runtime_error("strata-glimmer requires draft n_embd == target n_embd");
            }
            if (dc.conv_kernel != 2 || dc.conv_groups != 16 ||
                (dc.n_embd % dc.conv_groups) != 0 || (dc.n_embd / dc.conv_groups) != 416) {
                throw std::runtime_error("strata-glimmer requires draft conv_kernel==2, conv_groups==16, n_embd==6656");
            }
            if (dc.n_ff <= 0 || dc.n_ff > cfg.n_ff || (dc.n_ff % 32) != 0) {
                throw std::runtime_error("strata-glimmer invalid draft n_ff");
            }
            if (dc.head_dim != 128) {
                throw std::runtime_error("strata-glimmer requires draft head_dim == 128");
            }
            if (dc.n_head <= 0 || dc.n_kv <= 0 || (dc.n_head % dc.n_kv) != 0 ||
                dc.n_kv * dc.head_dim > 1024 ||
                dc.n_head * dc.head_dim > cfg.n_head * cfg.head_dim) {
                throw std::runtime_error("strata-glimmer invalid draft attention head dimensions");
            }
            if (dc.sliding_window < 0 || dc.target_layers.size() != 5) {
                throw std::runtime_error("strata-glimmer invalid draft sliding_window or target_layers");
            }
            for (size_t i = 0; i < dc.target_layers.size(); ++i) {
                const int tl = dc.target_layers[i];
                if (tl < 1 || tl > cfg.n_layers || (i > 0 && tl <= dc.target_layers[i - 1])) {
                    throw std::runtime_error("strata-glimmer invalid/unsorted draft target_layers");
                }
            }
            if (dc.selector_rank <= 0 || dc.selector_topk != 16 ||
                dc.mask_id < 0 || dc.mask_id >= cfg.vocab_size) {
                throw std::runtime_error("strata-glimmer invalid draft selector/mask parameters");
            }
            const size_t min_sel_bytes = static_cast<size_t>(dc.selector_rank) *
                                         static_cast<size_t>(cfg.vocab_size) * sizeof(uint16_t);
            if (model.df_sel_pred.qtype != 30 || model.df_sel_succ.qtype != 30 ||
                model.df_sel_pred.bytes < min_sel_bytes || model.df_sel_succ.bytes < min_sel_bytes) {
                throw std::runtime_error("strata-glimmer requires BF16 (qtype=30) draft selector tables");
            }
            if (model.selector_on_host) {
                if (!model.h_sel_pred || !model.h_sel_succ) {
                    throw std::runtime_error("strata-glimmer host_selector active but pinned selector tables null");
                }
                host_selector.bind(model.h_sel_pred, model.h_sel_succ, dc.selector_rank, cfg.vocab_size);
                h_df_cands.alloc(15u * 16u);
                h_df_cand_cnt.alloc(15u);
                h_df_gate.alloc(15u * static_cast<size_t>(dc.selector_rank));
                h_df_ids_sel.alloc(static_cast<size_t>(kMaxDraft));
                h_df_cand_q_sel.alloc(15u * 16u);
            }
        }

        // 5b. Load opt-in runtime control vectors (validated before workspace allocation).
        if (!opts.control_vectors.empty()) {
            GlimmerCvecHostTables cvec = load_glimmer_control_vectors(opts, cfg.n_layers, cfg.n_embd);
            cvec_active = true;
            cvec_mode = opts.cvec_mode;
            cvec_dir_host = std::move(cvec.dir);
            cvec_s_host = std::move(cvec.s);
            std::fprintf(stderr,
                         "[glimmer] control vector mode = %s, dir = %s, layers %d..%d (%d steered)\n",
                         opts.cvec_mode == 0 ? "project" : "add",
                         cvec.single >= 0 ? "single" : "per-layer",
                         cvec.first, cvec.last, cvec.steered);
        }

        // 6. Inspect CPU FFN splits & spin up HostFfnPool if any layer is split.
        int cpu_ffn_layers_split = 0;
        int total_cpu_ffn_groups = 0;
        size_t host_ffn_bytes = 0;
        int max_cpu_ff_dev[kMaxGpus] = {};
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& hf = model.layers[l].host_ffn;
            if (hf.active()) {
                ++cpu_ffn_layers_split;
                total_cpu_ffn_groups += hf.n_cpu_groups;
                host_ffn_bytes += hf.gate.size() + hf.up.size() + hf.down.size();
                const int d = model.layers[l].device;
                max_cpu_ff_dev[d] = std::max(max_cpu_ff_dev[d], hf.cpu_ff);
            }
        }
        has_cpu_ffn = (total_cpu_ffn_groups > 0);
        if (has_cpu_ffn) {
            const int n_workers = recommended_host_worker_count();
            host_ffn_pool = std::make_unique<HostFfnPool>(n_workers, /*pin_threads=*/true);
            std::fprintf(stderr,
                         "[glimmer] hybrid CPU+GPU FFN active: %d layers split (%d groups, %.1f MiB RAM, %d CPU workers)\n",
                         cpu_ffn_layers_split, total_cpu_ffn_groups,
                         static_cast<double>(host_ffn_bytes) / (1024.0 * 1024.0), n_workers);
        }

        // 7. Compute compact modulo SWA & draft KV ring capacities (NO power-of-2 4096 rounding!).
        const int max_write_t = std::max(kMaxChunk, kMaxDraft);
        target_sw_win = (cfg.sliding_window > 0) ? std::min(max_ctx, cfg.sliding_window) : 0;
        // #12364: Honor planner-budgeted SWA rollback slack so optional history never forces FFN/KV spill.
        const bool ample_swa_headroom = plan.swa_rollback;
        swa_ckpt_allowed = (parallel_slots == 1 && host_ram.usable_budget_bytes >= 8ull * kGiB);
        const int swa_slack = (ample_swa_headroom && parallel_slots == 1) ? std::max(max_write_t, 2048) : max_write_t;
        compute_compact_ring_caps(max_ctx, target_sw_win, swa_slack,
                                  target_swa_alloc_cap, target_swa_ring_cap);
        if (model.df_cfg.enabled) {
            draft_sw_win = (model.df_cfg.sliding_window > 0)
                               ? std::min(max_ctx, model.df_cfg.sliding_window)
                               : 0;
            // Draft KV ring needs >= sliding_window + 32 (2080) for fixed-T=16 CondLoop tap ingest;
            // give up to 2048 rollback slack on ample-VRAM solo setups (#11186).
            const bool ample_draft_headroom = (opts.prefill_chunk == 0 && !has_cpu_ffn && kMaxChunk >= 512 && draft_sw_win >= 256);
            const int df_slack = (ample_draft_headroom && parallel_slots == 1)
                                     ? std::max(2 * kMaxDraft, std::min(2048, swa_slack))
                                     : (2 * kMaxDraft);
            compute_compact_ring_caps(max_ctx, draft_sw_win, df_slack,
                                      draft_kv_alloc_cap, draft_kv_ring_cap);
        }

        // Classify global vs SWA layers.
        global_layer_idx.assign(static_cast<size_t>(cfg.n_layers), -1);
        n_global_layers = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) {
                global_layer_idx[static_cast<size_t>(l)] = n_global_layers++;
            }
        }

        paged_batch_active = (parallel_slots > 1 && model.num_gpus == 1);
        batch_slots_state.resize(static_cast<size_t>(parallel_slots));
        if (paged_batch_active) {
            batch_prefill_chunk = (parallel_slots >= 16) ? std::min(kMaxChunk, 64) : kMaxChunk;
            batch_swa_cap = plan.swa_ring_tokens;
            max_pages_per_slot = (max_ctx + 63) / 64;
        }

        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim_i = cfg.n_head * cfg.head_dim;
        max_k = std::max({I, q_dim_i, cfg.n_embd * 5});
        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            max_k = std::max({max_k, dc.n_ff, dc.n_head * dc.head_dim, dc.selector_rank});
        }
        if (max_k > INT32_MAX - 31) throw std::runtime_error("strata-glimmer max_k overflow");
        max_k = (max_k + 31) & ~31;

        // 8. Dual-GPU peer access & events.
        if (model.num_gpus > 2) tap_pinned = true;   // every hop through host memory: no peer access needed
        // 16-bit hand-off changes numerics, so it is opt-in: STRATA_GLIMMER_HOP16=1, 3+ cards only.
        // It mainly helps slow links (PCIe x1); the default fp32 hand-off is unchanged.
        if (const char* h16 = std::getenv("STRATA_GLIMMER_HOP16"); model.num_gpus > 2 && h16 != nullptr && std::atoi(h16) != 0)
            hop16 = true;
        if (model.num_gpus == 2) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, 0, 1);
            cudaDeviceCanAccessPeer(&can10, 1, 0);
            if (can01 && can10) {
                cudaSetDevice(0);
                const cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                cudaSetDevice(1);
                const cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                p2p_ok = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                         (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
            }
            if (flags.tap_pinned_override >= 0) {
                tap_pinned = (flags.tap_pinned_override != 0);
            } else {
                // Auto-enable pinned host bounce on non-P2P dual-GPU topologies (avoids ~150ms PCIe cudaMemcpyDefault stalls).
                tap_pinned = !p2p_ok;
            }
        }
        if (model.num_gpus >= 2) {
            queues = primary ? primary->queues : std::make_shared<CardQueues>();
            const size_t floats = static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H);
            const int td = model.num_gpus - 1;
            for (int d = 0; d < model.num_gpus; ++d) {
                ev_tap[d].create(d, cudaEventDisableTiming);
                for (auto& e : ev_stage[d]) e.create(d, cudaEventDisableTiming | cudaEventBlockingSync);
                for (auto& e : ev_turn[d]) e.create(d, cudaEventDisableTiming);
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                if (d < td) hop[d].create(d, d + 1, floats);
            }
            for (int d = 0; d < td; ++d) {
                auto& hx = hop[d];
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                ws[d].dev = d; ws[d + 1].dev = d + 1;   // alloc() goes by this number, set for good only further down
                hx.d_out = ws[d].alloc<float>(floats);
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&hx.cs_out, cudaStreamNonBlocking));
                hx.ev_filled.create(d, cudaEventDisableTiming);
                hx.ev_sent.create(d, cudaEventDisableTiming);
                GLIMMER_CUDA_CHECK(cudaSetDevice(d + 1));
                hx.d_in = ws[d + 1].alloc<float>(floats);
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&hx.cs_in, cudaStreamNonBlocking));
                hx.ev_arrived.create(d + 1, cudaEventDisableTiming);
                hx.ev_used.create(d + 1, cudaEventDisableTiming);
            }
            if (tap_pinned && model.df_cfg.enabled) {
                for (const int tl : model.df_cfg.target_layers) {
                    const int d = model.layers[static_cast<size_t>(tl - 1)].device;
                    if (d == model.draft_device || tapx[d][0].h.get() != nullptr) continue;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    for (auto& x : tapx[d]) x.create(d, model.draft_device, floats);
                    ws[d].dev = d; ws[model.draft_device].dev = model.draft_device;
                    const size_t tap_floats = hop16 ? floats / 2 + kMaxChunk : floats;
                    d_tap_out[d] = ws[d].alloc<float>(tap_floats);
                    if (!d_tap_in) d_tap_in = ws[model.draft_device].alloc<float>(tap_floats);
                }
            }
            ev_tap_done.create(model.draft_device, cudaEventDisableTiming);
            ev_draft_out.create(model.draft_device, cudaEventDisableTiming);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        }

        // 9. Allocate per-device workspaces, 32 MiB double-buffered tile unpack pool, and KV caches.
        struct VoltaTableRollbackGuard {
            DeviceWorkspace* ws_arr = nullptr;
            int n_gpus = 0;
            bool active = true;
            ~VoltaTableRollbackGuard() {
                if (!active || !ws_arr) return;
                for (int d = 0; d < n_gpus; ++d) {
                    if (ws_arr[d].volta_tables_init) {
                        tiles70::release_device_tables(d);
                        ws_arr[d].volta_tables_init = false;
                    }
                    if (ws_arr[d].volta_v70_scratch_init) {
                        v70::release_device_scratch(d);
                        ws_arr[d].volta_v70_scratch_init = false;
                    }
                }
            }
        } volta_table_guard{ws, model.num_gpus, true};
        const int tail_dev = tail_device();
        const int solo_logit_cap = (plan.usable_vram_bytes[tail_dev] >= 10ull * kGiB) ? kMaxSoloVerify : kMaxDraft;
        max_logit_rows = std::max(solo_logit_cap, paged_batch_active ? batch_bucket(parallel_slots) : 0);
        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            w.dev = d;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            cudaDeviceProp prop{};
            GLIMMER_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
            w.sm_major = prop.major;
            w.sm_minor = prop.minor;
            w.sm_count = prop.multiProcessorCount;
            w.is_uma = (prop.integrated != 0);
            if (w.sm_major == 7 && w.sm_minor == 0) {
                if (tiles70::has_sm70_device_code(d)) {
                    const size_t t70_need = tiles70::split_scratch_floats_needed(
                        kMaxDraft, volta_target_blocks, volta_tiles70_warps);
                    tiles70::init_device_tables(d, t70_need);
                    w.volta_tables_init = true;
                }
                if (v70::has_sm70_device_code(d)) {
                    const size_t v70_need = v70::split_scratch_floats_needed(256, volta_target_blocks);
                    v70::init_device_scratch(d, v70_need);
                    w.volta_v70_scratch_init = true;
                }
                int max_optin_smem = 0;
                GLIMMER_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, d));
                auto sm70_attr_ok = [](auto fn) -> bool {
                    cudaFuncAttributes attr{};
                    const cudaError_t e = cudaFuncGetAttributes(&attr, fn);
                    if (e != cudaSuccess) {
                        cudaGetLastError();
                        return false;
                    }
                    return attr.binaryVersion == 70 && attr.ptxVersion == 70;
                };
                if (max_optin_smem >= kernels::prefill70::kSmemBytes &&
                    sm70_attr_ok(kernels::k_prefill_attention70<true>) &&
                    sm70_attr_ok(kernels::k_prefill_attention70<false>)) {
                    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                        kernels::k_prefill_attention70<true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        kernels::prefill70::kSmemBytes));
                    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                        kernels::k_prefill_attention70<false>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        kernels::prefill70::kSmemBytes));
                    w.volta_prefill70_ok = true;
                }
                if (max_optin_smem >= kernels::split70::smem_bytes(8) &&
                    sm70_attr_ok(kernels::k_split_attention70<true, 8, 16, true>) &&
                    sm70_attr_ok(kernels::k_split_attention70<false, 8, 16, true>)) {
                    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                        kernels::k_split_attention70<true, 8, 16, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        kernels::split70::smem_bytes(8)));
                    GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                        kernels::k_split_attention70<false, 8, 16, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        kernels::split70::smem_bytes(8)));
                    w.volta_split70_ok = true;
                }
            }
            if (use_kvq_tc_split && w.sm_major >= 8) {
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                GLIMMER_CUDA_CHECK(cudaFuncSetAttribute(
                    kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
            }

            GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
            w.ev_emb_h2d.create(d, cudaEventDisableTiming);
            w.ev_tok_h2d.create(d, cudaEventDisableTiming);
            if (cublasCreate(&w.cublas) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasCreate failed");
            }
            cublasSetStream(w.cublas, w.stream);
            if (cublasLtCreate(&w.lt) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasLtCreate failed");
            }
            w.lt_ws = w.alloc<uint8_t>(DeviceWorkspace::kLtWsBytes);

            // Dynamic tile dequantization pool (32 MiB baseline; 96-160 MiB single-shot full-matrix on Blackwell;
            // 128 MiB = 2 x 64 MiB panels on Ada sm_89 when VRAM headroom allows so FP8 prefill runs 2 tiles vs 9!).
            w.tile_deq_pool_bytes = std::max<size_t>(
                2ull * DeviceWorkspace::kTileDeqPanelBytes,
                static_cast<size_t>(plan.tile_deq_pool_bytes));
            const size_t user_reserve_b = (opts.vram_reserve_mib > 0)
                                              ? (static_cast<size_t>(opts.vram_reserve_mib) * kMiB)
                                              : 0u;
            if (ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor) && use_fp8_prefill &&
                w.tile_deq_pool_bytes < 128ull * kMiB) {
                size_t free_ada = 0, total_ada = 0;
                if (cudaMemGetInfo(&free_ada, &total_ada) == cudaSuccess &&
                    free_ada >= std::max<size_t>(2048ull * kMiB, user_reserve_b + 512ull * kMiB)) {
                    w.tile_deq_pool_bytes = 128ull * kMiB;
                }
            }
            if (w.sm_major == 8 && w.sm_minor == 6) {
                // Expand tile dequantization pool on sm_86 to eliminate tiny 16 MiB tile launch overhead
                // (fixes dual-GPU PP2 command-queue stall and unlocks full-tile ldg8 GEMMs).
                // On 1x GPU IQ* models, keep 64 MiB so headroom R4 repacking loses zero matrices.
                bool dev_has_iq = false;
                for (const auto& lw : model.layers) {
                    if (lw.device != d) continue;
                    if (r4::repack_mode_for_qtype(lw.wffn_gate.qtype) >= 0 ||
                        r4::repack_mode_for_qtype(lw.wffn_down.qtype) >= 0 ||
                        r4::repack_mode_for_qtype(lw.wq.qtype) >= 0) {
                        dev_has_iq = true;
                        break;
                    }
                }
                const size_t target_pool = (model.num_gpus >= 2 || !dev_has_iq)
                                               ? (256ull * kMiB)
                                               : (64ull * kMiB);
                size_t free_amp = 0, total_amp = 0;
                if (cudaMemGetInfo(&free_amp, &total_amp) == cudaSuccess) {
                    // 3..8 cards: the last one also holds the drafter and easily misses the 3 GiB.  A 64 MiB pool there cuts every product
                    // into four times as many jobs and holds up all the cards, so give it the large one whenever the rest still fits.
                    const uint64_t n_req = static_cast<uint64_t>(std::max(1, options.lanes));
                    int n_layers = 0;
                    for (const auto& lw : model.layers) n_layers += (lw.device == d);
                    const uint64_t work = glimmer_card_work_bytes(plan, n_layers, kMaxChunk, d == model.num_gpus - 1);
                    const uint64_t reserve_eff = std::max<uint64_t>(plan.vram_safety_reserve_bytes, user_reserve_b);
                    const bool fits = model.num_gpus > 2 &&
                                      free_amp >= n_req * (work + target_pool) + reserve_eff;
                    const size_t min_free_amp = std::max<size_t>(3072ull * kMiB, user_reserve_b + target_pool + 512ull * kMiB);
                    if ((free_amp >= min_free_amp || fits) && w.tile_deq_pool_bytes < target_pool) {
                        w.tile_deq_pool_bytes = target_pool;
                    } else if (free_amp >= std::max<size_t>(1024ull * kMiB, user_reserve_b + 256ull * kMiB) &&
                               w.tile_deq_pool_bytes < 64ull * kMiB) {
                        w.tile_deq_pool_bytes = 64ull * kMiB;
                    }
                }
            }
            // Expand tile dequant pool on Turing (sm_75), Volta (sm_70), and Pascal (sm_6x) when VRAM
            // headroom allows, turning 16 tiny 16 MiB cuBLAS tiles per FFN into 1-2 full-matrix GEMMs.
            if (turing75::is_turing_sm75(w.sm_major, w.sm_minor) && w.tile_deq_pool_bytes < 264ull * kMiB) {
                size_t free_sm75 = 0, total_sm75 = 0;
                if (cudaMemGetInfo(&free_sm75, &total_sm75) == cudaSuccess) {
                    // Fit 19968x6656x2B (253.5 MiB) in one pass to eliminate wave quantization on Turing.
                    if (free_sm75 >= std::max<size_t>(1536ull * kMiB, user_reserve_b + 512ull * kMiB)) {
                        w.tile_deq_pool_bytes = 264ull * kMiB;
                    } else if (free_sm75 >= std::max<size_t>(512ull * kMiB, user_reserve_b + 256ull * kMiB) &&
                               w.tile_deq_pool_bytes < 128ull * kMiB) {
                        w.tile_deq_pool_bytes = 128ull * kMiB;
                    } else if (free_sm75 >= std::max<size_t>(384ull * kMiB, user_reserve_b + 128ull * kMiB) &&
                               w.tile_deq_pool_bytes < 64ull * kMiB) {
                        w.tile_deq_pool_bytes = 64ull * kMiB;
                    }
                }
            } else if (volta70::is_volta_sm70(w.sm_major, w.sm_minor)) {
                size_t free_v7 = 0, total_v7 = 0;
                if (cudaMemGetInfo(&free_v7, &total_v7) == cudaSuccess) {
                    if (free_v7 >= std::max<size_t>(3072ull * kMiB, user_reserve_b + 512ull * kMiB) &&
                        w.tile_deq_pool_bytes < 256ull * kMiB) {
                        w.tile_deq_pool_bytes = 256ull * kMiB;
                    } else if (free_v7 >= std::max<size_t>(1536ull * kMiB, user_reserve_b + 256ull * kMiB) &&
                               w.tile_deq_pool_bytes < 128ull * kMiB) {
                        w.tile_deq_pool_bytes = 128ull * kMiB;
                    } else if (free_v7 >= std::max<size_t>(768ull * kMiB, user_reserve_b + 128ull * kMiB) &&
                               w.tile_deq_pool_bytes < 64ull * kMiB) {
                        w.tile_deq_pool_bytes = 64ull * kMiB;
                    }
                }
            } else if (pascal61::is_pascal(w.sm_major, w.sm_minor)) {
                size_t free_p6 = 0, total_p6 = 0;
                if (cudaMemGetInfo(&free_p6, &total_p6) == cudaSuccess) {
                    if (free_p6 >= std::max<size_t>(2048ull * kMiB, user_reserve_b + 256ull * kMiB) &&
                        w.tile_deq_pool_bytes < 128ull * kMiB) {
                        w.tile_deq_pool_bytes = 128ull * kMiB;
                    } else if (free_p6 >= std::max<size_t>(768ull * kMiB, user_reserve_b + 128ull * kMiB) &&
                               w.tile_deq_pool_bytes < 64ull * kMiB) {
                        w.tile_deq_pool_bytes = 64ull * kMiB;
                    }
                }
            }
            // The size decides how a matrix product is cut, and so its rounding: every lane takes the size of the first one, or
            // the same prompt would give different words in different lanes.
            if (primary) w.tile_deq_pool_bytes = primary->ws[d].tile_deq_pool_bytes;
            w.tile_deq_panel_bytes = w.tile_deq_pool_bytes / 2u;
            if (!primary && model.num_gpus > 2) {
                size_t free_d = 0, total_d = 0;
                (void)cudaMemGetInfo(&free_d, &total_d);
                std::fprintf(stderr, "[glimmer] card %d: %zu MiB free before its buffers, unpack pool %zu MiB\n", d, free_d >> 20, w.tile_deq_pool_bytes >> 20);
            }
            w.tile_deq_buf = w.alloc<uint8_t>(w.tile_deq_pool_bytes);
            if ((mxfp8::available(w.sm_major, w.sm_minor) || nvfp4lt::available(w.sm_major, w.sm_minor)) &&
                use_fp8_prefill) {
                const size_t sf_bytes = std::max(
                    mxfp8::act_sf_bytes(kMaxChunk, max_k),
                    nvfp4lt::act_sf_bytes(kMaxChunk, max_k));
                if (sf_bytes > 0) {
                    w.mxfp8_act_sf = w.alloc<uint8_t>(sf_bytes);
                }
            }
            w.d_amax_u32   = w.alloc<uint32_t>(1);
            w.d_act_scale  = w.alloc<float>(1);
            if (d == 0) {
                w.d_tok_ids = w.alloc<int32_t>(static_cast<size_t>(std::max(kMaxChunk, kMaxSoloVerify)));
            }

            w.d_pos  = w.alloc<int>(1);
            w.res    = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            w.x_norm = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            if (cvec_active) {
                const size_t cvec_elems = static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(H);
                w.cvec_dir = w.alloc<float>(cvec_elems);
                GLIMMER_CUDA_CHECK(cudaMemcpy(w.cvec_dir, cvec_dir_host.data(),
                                               cvec_elems * sizeof(float), cudaMemcpyHostToDevice));
            }

            // Lifetime-aliased activation arenas (Arena A: Q/K/V/gate/attn_out & FFN gate/act; Arena B: branch & FFN up)
            const size_t q_dim = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
            const size_t arena_a_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), 3u * q_dim + 2048u);
            const size_t arena_b_floats = static_cast<size_t>(kMaxChunk) *
                                          std::max<size_t>(static_cast<size_t>(I), static_cast<size_t>(H));
            float* arena_a = w.alloc<float>(arena_a_floats);
            float* arena_b = w.alloc<float>(arena_b_floats);
            w.q         = arena_a;
            w.k         = w.q + static_cast<size_t>(kMaxChunk) * q_dim;
            w.v         = w.k + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_gate = w.v + static_cast<size_t>(kMaxChunk) * 1024u;
            w.attn_out  = w.attn_gate + static_cast<size_t>(kMaxChunk) * q_dim;
            w.ffn_g     = arena_a;
            w.ffn_act   = arena_a;
            w.branch    = arena_b;
            w.ffn_u     = arena_b;

            if (model.num_gpus == 2 && !tap_pinned && d != model.draft_device && model.df_cfg.enabled) {
                w.tap_stage = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            }

            // Shared activation quant buffer (Q8_1 / FP16 / BF16 / FP8 / NVFP4 / MXFP8)
            const size_t q8_blocks = static_cast<size_t>(kMaxChunk) * ((static_cast<size_t>(max_k) + 31u) / 32u);
            const int max_k_pad64 = (max_k + 63) & ~63;
            const size_t act_scratch = std::max<size_t>({
                q8_blocks * 36u,
                static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_k) * sizeof(__half),
                fp4tc::act_scratch_bytes(kMaxChunk, max_k_pad64),
                mxfp8::act_fp8_bytes(kMaxChunk, max_k),
                nvfp4lt::act_fp4_bytes(kMaxChunk, max_k)});
            uint8_t* shared_act = w.alloc<uint8_t>(act_scratch);
            w.q8_1  = shared_act;
            w.x_f16 = reinterpret_cast<__half*>(shared_act);
            // The tiled gate+up kernels write up to 64 rows here (including on sm_75).
            const size_t ffn_q8_rows = (w.sm_major >= 8 || uses_inplace_tiles(w)) ? 64u : 3u;
            w.ffn_q8_1 = w.alloc<uint8_t>(ffn_q8_rows * ((static_cast<size_t>(I) + 31u) / 32u) * 36u);

            // Blackwell Wave-2 kernel bridge (sm_120 discrete cards get kDefaultFeatureMask;
            // sm_121 GB10 has its own separate mask defaulted to 0 unless A/B-enabled).
            // Default mask only runs M<=8 decode; avoid allocating up to 92 MiB of unused prefill Q8 scratch
            // unless STRATA_GLIMMER_SM120_MASK / STRATA_GLIMMER_GB10_W2_MASK is explicitly set (#12774).
            if (w.sm_major == 12 && (w.sm_minor == 0 || w.sm_minor == 1)) {
                const int max_n_w2 = std::max({H, I, cfg.vocab_size, cfg.n_head * cfg.head_dim});
                const char* w2_env = (w.sm_minor == 1)
                    ? std::getenv("STRATA_GLIMMER_GB10_W2_MASK")
                    : std::getenv("STRATA_GLIMMER_SM120_MASK");
                const int w2_max_m = (w2_env != nullptr && w2_env[0] != '\0') ? kMaxChunk : 8;
                w.sm120_w2.init(d, w2_max_m, max_k, max_n_w2);
            }

            // Hybrid CPU+GPU FFN per-device double-buffered copy streams & private d_y_cpu[2]
            if (max_cpu_ff_dev[d] > 0) {
                w.has_hybrid_ffn = true;
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_out_stream, cudaStreamNonBlocking));
                GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.copy_in_stream, cudaStreamNonBlocking));
                w.ev_x_ready.create(d, cudaEventDisableTiming);
                w.ev_d2h_done.create(d, cudaEventDisableTiming);
                w.ev_h2d_done.create(d, cudaEventDisableTiming);
                for (int s = 0; s < 2; ++s) {
                    w.ev_h2d_slot_done[s].create(d, cudaEventDisableTiming);
                    w.ev_cpu_y_consumed[s].create(d, cudaEventDisableTiming);
                    w.ev_ffn_stage_ready[s].create(d, cudaEventDisableTiming);
                    w.ev_ffn_stage_done[s].create(d, cudaEventDisableTiming);
                    w.d_y_cpu[s] = w.alloc<float>(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_x[s].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                    w.h_ffn_y[s].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
                }
                // #11340: Allocate lightweight 2x 8 MiB (fallback 2x 4 MiB) ping-pong GPU staging buffers
                // for streaming host FFN weights to GPU Tensor Cores during prefill (T >= 16).
                for (size_t try_bytes : {size_t{8u * 1024u * 1024u}, size_t{4u * 1024u * 1024u}}) {
                    void* p0 = nullptr;
                    void* p1 = nullptr;
                    if (cudaMalloc(&p0, try_bytes) == cudaSuccess &&
                        cudaMalloc(&p1, try_bytes) == cudaSuccess) {
                        w.d_ffn_stage[0] = static_cast<uint8_t*>(p0);
                        w.d_ffn_stage[1] = static_cast<uint8_t*>(p1);
                        w.ffn_stage_bytes = try_bytes;
                        break;
                    }
                    if (p0) cudaFree(p0);
                    if (p1) cudaFree(p1);
                    (void)cudaGetLastError();
                }
                w.cpu_ffn_act_mid.resize(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(max_cpu_ff_dev[d]));
            }

            // Split-KV + TC16 Split-K scratch
            const int n_head_l = local_n_head();
            const int n_kv_l = local_n_kv();
            if (use_kv_split && cfg.head_dim == 128 && n_kv_l > 0 && n_head_l == 16 * n_kv_l) {
                const size_t n_ml = static_cast<size_t>(kMaxDraft) * static_cast<size_t>(n_head_l) *
                                    static_cast<size_t>(DeviceWorkspace::kMaxKvSplits);
                w.kv_part_o_floats = n_ml * static_cast<size_t>(cfg.head_dim);
                w.kv_part_o = w.alloc<float>(w.kv_part_o_floats);
                w.kv_part_m = w.alloc<float>(n_ml);
                w.kv_part_l = w.alloc<float>(n_ml);
            }

            // Logits, argmax, topk16, and DFlash-2 scratch
            const bool is_tail  = (d == tail_device());
            const bool is_draft = (model.df_cfg.enabled && d == model.draft_device);
            const int max_arg_rows = std::max(kMaxSoloVerify, max_logit_rows);
            if (is_tail || is_draft) {
                w.logits = w.alloc<float>(static_cast<size_t>(max_logit_rows) * static_cast<size_t>(cfg.vocab_size));
                const size_t topk_elems = std::max<size_t>(
                    15u * 16u * 16u,
                    static_cast<size_t>(max_arg_rows) * 32u);
                w.topk_part = w.alloc<kernels::DraftCand>(topk_elems);
            }
            if (is_tail) {
                w.argmax_ids = w.alloc<int32_t>(static_cast<size_t>(max_arg_rows));
                if (model.df_cfg.enabled && !is_draft) {
                    w.df_cands  = w.alloc<kernels::DraftCand>(15u * 16u);
                    w.df_cand_q = w.alloc<float>(15u * 16u);
                    w.df_ids    = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                    w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                }
            }
            if (is_draft) {
                w.topk_part_cnt = w.alloc<uint8_t>(15u * 16u);
                w.topk_part_lse_m = w.alloc<float>(15u * 16u);
                w.topk_part_lse_s = w.alloc<float>(15u * 16u);
                const auto& dc = model.df_cfg;
                w.taps     = w.alloc<float>(static_cast<size_t>(kMaxChunk) * 5u * static_cast<size_t>(H));
                w.df_ctx   = w.branch; // aliases Arena B
                w.df_delta = w.alloc<float>(static_cast<size_t>(kMaxDraft) * 1664u);
                w.df_prep  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_x     = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_mask_emb = w.alloc<float>(static_cast<size_t>(H));
                w.df_norm  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * static_cast<size_t>(H));
                w.df_gate  = w.alloc<float>(15u * static_cast<size_t>(dc.selector_rank));
                w.df_cands = w.alloc<kernels::DraftCand>(15u * 16u);
                w.df_cand_cnt = w.alloc<uint8_t>(15u);
                w.df_cand_q = w.alloc<float>(15u * 16u);
                w.df_ids   = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_anchor = w.alloc<int32_t>(1);
                w.df_d_kv_len = w.alloc<int>(1);
                w.df_d_min_pos = w.alloc<int>(1);
                w.df_surv = w.alloc<float>(16u);
                w.df_tree_parent = w.alloc<int32_t>(16u);
                w.df_tree_depth = w.alloc<int32_t>(16u);
                w.df_tree_mask = w.alloc<uint16_t>(16u);
                w.df_tree_prob = w.alloc<float>(16u);
                w.df_row_alpha = w.alloc<float>(15u);
                w.df_prob_lattice = w.alloc<float>(15u * 16u * 16u);
                w.df_tree_compact = w.alloc<TreeCompactIndices>(1u);
                w.df_compact_pos0 = w.alloc<int32_t>(1u);
                kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_min_pos, 0);
                h_df_surv.alloc(16u);
                h_tree_parent.alloc(16u);
                h_tree_depth.alloc(16u);
                h_tree_mask.alloc(16u);
                h_tree_prob.alloc(16u);
                w.df_cache_k.resize(static_cast<size_t>(dc.n_layers), nullptr);
                w.df_cache_v.resize(static_cast<size_t>(dc.n_layers), nullptr);
                for (int l = 0; l < dc.n_layers; ++l) {
                    const size_t elems = static_cast<size_t>(draft_kv_alloc_cap) *
                                         static_cast<size_t>(dc.n_kv) * static_cast<size_t>(dc.head_dim);
                    w.df_cache_k[static_cast<size_t>(l)] = w.alloc<__half>(elems);
                    w.df_cache_v[static_cast<size_t>(l)] = w.alloc<__half>(elems);
                }
            }

            // Allocate KV caches: either Paged Multi-Request pools (parallel_slots > 1) or Solo pools (C1).
            const size_t global_row_bytes = kv_row_bytes_for_mode(global_kv_mode, n_kv_l, cfg.head_dim);
            const size_t swa_row_bytes    = kv_row_bytes_for_mode(swa_kv_mode, n_kv_l, cfg.head_dim);
            int can_map_host_kv = 0;
            (void)cudaDeviceGetAttribute(&can_map_host_kv, cudaDevAttrCanMapHostMemory, d);
            size_t host_kv_pin_rem = static_cast<size_t>(plan.pinned_kv_budget_bytes);

            if (paged_batch_active) {
                w.batch_swa_k.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                w.batch_swa_v.assign(static_cast<size_t>(cfg.n_layers), nullptr);
                const size_t swa_layer_bytes = static_cast<size_t>(parallel_slots) *
                                               static_cast<size_t>(batch_swa_cap) * swa_row_bytes;
                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (cfg.sw_pattern[l] != 0) {
                        w.batch_swa_k[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                        w.batch_swa_v[static_cast<size_t>(l)] = w.alloc<uint8_t>(swa_layer_bytes);
                    }
                }
                w.d_page_tables = w.alloc<int32_t>(static_cast<size_t>(parallel_slots) *
                                                   static_cast<size_t>(max_pages_per_slot));
                GLIMMER_CUDA_CHECK(cudaMemset(
                    w.d_page_tables, 0xFF,
                    static_cast<size_t>(parallel_slots) * static_cast<size_t>(max_pages_per_slot) * sizeof(int32_t)));
                w.d_slot_ids         = w.alloc<int32_t>(64);
                w.d_slot_pos         = w.alloc<int32_t>(64);
                w.d_prefill_slot_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_prefill_slot_pos = w.alloc<int32_t>(static_cast<size_t>(kMaxChunk));
                w.d_batch_argmax     = w.alloc<int32_t>(64);

                // Size global physical page pool cleanly across VRAM (layers 0..kv_resident-1)
                // and zero-copy host-mapped RAM (layers kv_resident..n_global-1).
                size_t free_b = 0, total_b = 0;
                GLIMMER_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
                if (vram_cap_override_bytes > 0) {
                    const uint64_t used_so_far = model.vram_bytes[d] + w.alloc_bytes;
                    const uint64_t sim_free = (vram_cap_override_bytes > used_so_far)
                                                  ? (vram_cap_override_bytes - used_so_far)
                                                  : 0ull;
                    free_b = std::min<size_t>(free_b, static_cast<size_t>(sim_free));
                }
                const uint64_t bytes_per_page_1layer = 2ull * 64ull * static_cast<uint64_t>(global_row_bytes);
                const uint64_t bytes_per_page_all =
                    static_cast<uint64_t>(std::max(1, n_global_layers)) * bytes_per_page_1layer;
                uint64_t reserve_b = std::min<uint64_t>(
                    plan.vram_safety_reserve_bytes,
                    (free_b > 256ull * kMiB) ? (free_b - 256ull * kMiB) : 0ull);
                // Reserve headroom for IQ1/IQ2 -> R4 TC repacking before paged_pages grabs all free VRAM.
                if (!flags.disable_iq_repack && plan.arch != GlimmerArchClass::Gb10 && plan.arch != GlimmerArchClass::Volta) {
                    uint64_t iq_need = 0;
                    auto tally_iq = [&](const GpuMatrix& m) {
                        if (!m.d_ptr || !m.owns_mem || m.packed) return;
                        const int rm = r4::repack_mode_for_qtype(m.qtype);
                        if (rm < 0) return;
                        if (w.sm_major >= 8 && !(w.sm_major == 8 && w.sm_minor == 6) &&
                            (rm == r4::R4_IQ3S_32 || rm == r4::R4_IQ3XXS_32)) return;
                        iq_need += r4::repack_r4_bytes(m.n_in, m.n_out);
                    };
                    for (const auto& lw : model.layers) {
                        tally_iq(lw.wffn_gate); tally_iq(lw.wffn_up); tally_iq(lw.wffn_down);
                        tally_iq(lw.wq); tally_iq(lw.wgate); tally_iq(lw.wo);
                    }
                    if (iq_need > 0) {
                        const uint64_t repack_res = std::max<uint64_t>(768ull << 20, total_b / 25u);
                        const uint64_t iq_hold = iq_need + repack_res + (128ull << 20);
                        const uint64_t floor_pages = static_cast<uint64_t>(std::max(parallel_slots * 64, 4096));
                        if (static_cast<uint64_t>(free_b) > iq_hold + floor_pages * bytes_per_page_all) {
                            reserve_b = std::max(reserve_b, iq_hold);
                        }
                    }
                }
                if (plan.enable_bitplane_head &&
                    model.output_weight.d_ptr != nullptr &&
                    bphead::available(w.sm_major, w.sm_minor) &&
                    bphead::supports_qtype(model.output_weight.qtype) &&
                    bphead::is_beneficial_for_qtype(model.output_weight.qtype)) {
                    const uint64_t bp_hold =
                        static_cast<uint64_t>(bphead::BitplaneHead::estimate_bytes(cfg.n_embd, cfg.vocab_size)) +
                        (1536ull << 20);
                    const uint64_t min_shared_pages = static_cast<uint64_t>(
                        std::max(max_pages_per_slot, parallel_slots * 64));
                    if (static_cast<uint64_t>(free_b) > bp_hold + min_shared_pages * bytes_per_page_all) {
                        reserve_b = std::max(reserve_b, bp_hold);
                    }
                }
                const uint64_t avail_for_pages = (free_b > reserve_b) ? (free_b - reserve_b) : 0ull;
                const int64_t max_needed_pages =
                    static_cast<int64_t>(parallel_slots) * static_cast<int64_t>(max_pages_per_slot);
                const int64_t min_target_pages =
                    std::min<int64_t>(max_needed_pages,
                                      std::max<int64_t>(max_pages_per_slot, static_cast<int64_t>(parallel_slots) * 64));

                int res_global = std::clamp(kv_resident_layers, 0, n_global_layers);
                if (!can_map_host_kv) res_global = n_global_layers;
                // Automatically spill more global layers to host-mapped RAM if VRAM cannot hold min_target_pages,
                // unless VRAM already fits >= 8192 pages (~524K tokens) across all resident global layers.
                if (can_map_host_kv && res_global > 0) {
                    const uint64_t vram_bpp = static_cast<uint64_t>(res_global) * bytes_per_page_1layer;
                    const int64_t vram_pages = static_cast<int64_t>(avail_for_pages / vram_bpp);
                    if (vram_pages < min_target_pages && vram_pages < 8192) {
                        const uint64_t fit_layers =
                            avail_for_pages / std::max<uint64_t>(1ull, static_cast<uint64_t>(min_target_pages) * bytes_per_page_1layer);
                        res_global = std::min<int>(res_global, static_cast<int>(fit_layers));
                    }
                }
                kv_resident_layers = res_global;

                int64_t avail_pages = max_needed_pages;
                if (res_global > 0) {
                    const uint64_t vram_bpp = static_cast<uint64_t>(res_global) * bytes_per_page_1layer;
                    avail_pages = std::min<int64_t>(avail_pages, static_cast<int64_t>(avail_for_pages / vram_bpp));
                }
                if (res_global < n_global_layers) {
                    const uint64_t host_bpp = static_cast<uint64_t>(n_global_layers - res_global) * bytes_per_page_1layer;
                    const uint64_t host_cap =
                        (host_ram.usable_budget_bytes > plan.pinned_soft_reserve_bytes)
                            ? (host_ram.usable_budget_bytes - plan.pinned_soft_reserve_bytes)
                            : 0ull;
                    const int64_t host_pages = static_cast<int64_t>(host_cap / std::max<uint64_t>(1ull, host_bpp));
                    avail_pages = std::min<int64_t>(avail_pages, host_pages);
                }
                total_phys_pages = std::min(max_needed_pages, avail_pages);
                if (total_phys_pages < parallel_slots) {
                    throw std::runtime_error(
                        "Insufficient free VRAM/RAM for paged global KV pool (need at least " +
                        std::to_string(parallel_slots) + " pages, available " +
                        std::to_string(avail_pages) + "; try --kv nvfp4 or --kv q4_1 or --kv-swa q8_0)");
                }
                kv_pool.init(total_phys_pages, parallel_slots, max_pages_per_slot, 64);
                w.paged_global_k.assign(static_cast<size_t>(n_global_layers), nullptr);
                w.paged_global_v.assign(static_cast<size_t>(n_global_layers), nullptr);
                const size_t pool_layer_bytes = static_cast<size_t>(total_phys_pages) * 64u * global_row_bytes;
                for (int g = 0; g < n_global_layers; ++g) {
                    if (g < res_global) {
                        w.paged_global_k[static_cast<size_t>(g)] = w.alloc<uint8_t>(pool_layer_bytes);
                        w.paged_global_v[static_cast<size_t>(g)] = w.alloc<uint8_t>(pool_layer_bytes);
                    } else {
                        uint8_t* hk = w.alloc_host_mapped_kv<uint8_t>(pool_layer_bytes, host_kv_pin_rem);
                        uint8_t* hv = w.alloc_host_mapped_kv<uint8_t>(pool_layer_bytes, host_kv_pin_rem);
                        if (!hk || !hv) {
                            throw std::runtime_error("Host-mapped paged global KV allocation failed on global layer " +
                                                     std::to_string(g));
                        }
                        w.paged_global_k[static_cast<size_t>(g)] = hk;
                        w.paged_global_v[static_cast<size_t>(g)] = hv;
                    }
                }
                const std::string resolved_spill_dir = resolve_default_kv_spill_dir(
                    opts.kv_spill_dir, host_ram.total_physical_bytes, plan.global_kv_ssd_tier2_bytes);
                tiered_kv.configure(
                    static_cast<uint64_t>(total_phys_pages) * static_cast<uint64_t>(res_global) * bytes_per_page_1layer,
                    static_cast<uint64_t>(total_phys_pages) * static_cast<uint64_t>(n_global_layers - res_global) * bytes_per_page_1layer,
                    plan.global_kv_ssd_tier2_bytes,
                    resolved_spill_dir.empty() ? std::string() : (resolved_spill_dir + "/glimmer_kv_manifest.bin"));
            } else {
                if (d == 0) {
                    const std::string resolved_spill_dir = resolve_default_kv_spill_dir(
                        opts.kv_spill_dir, host_ram.total_physical_bytes, plan.global_kv_ssd_tier2_bytes);
                    tiered_kv.configure(
                        plan.global_kv_vram_bytes,
                        plan.global_kv_ram_tier1_bytes,
                        plan.global_kv_ssd_tier2_bytes,
                        resolved_spill_dir.empty() ? std::string() : (resolved_spill_dir + "/glimmer_kv_manifest.bin"));
                }
                w.cache_k.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_k8.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.cache_v8.resize(static_cast<size_t>(cfg.n_layers), nullptr);
                w.vmm_k.resize(static_cast<size_t>(cfg.n_layers));
                w.vmm_v.resize(static_cast<size_t>(cfg.n_layers));

                for (int l = 0; l < cfg.n_layers; ++l) {
                    if (!tp_active && model.layers[l].device != d) continue;
                    const bool is_full = (cfg.sw_pattern[l] == 0);
                    const int g_idx = global_layer_idx[static_cast<size_t>(l)];
                    const bool spill_to_host = is_full && (g_idx >= kv_resident_layers) && (can_map_host_kv != 0);
                    const KvMode lkv = is_full ? global_kv_mode : swa_kv_mode;
                    const size_t rb = is_full ? global_row_bytes : swa_row_bytes;
                    const int cap = is_full ? max_ctx : target_swa_alloc_cap;
                    const size_t total_bytes = static_cast<size_t>(cap) * rb;
                    if (spill_to_host) {
                        void* pk = w.alloc_host_mapped_kv<uint8_t>(total_bytes, host_kv_pin_rem);
                        void* pv = w.alloc_host_mapped_kv<uint8_t>(total_bytes, host_kv_pin_rem);
                        if (!pk || !pv) {
                            throw std::runtime_error("Host-mapped global KV allocation failed on layer " +
                                                     std::to_string(l));
                        }
                        if (lkv == KvMode::Fp16) {
                            w.cache_k[l] = static_cast<__half*>(pk);
                            w.cache_v[l] = static_cast<__half*>(pv);
                        } else {
                            w.cache_k8[l] = static_cast<int8_t*>(pk);
                            w.cache_v8[l] = static_cast<int8_t*>(pv);
                        }
                    } else if (elastic && is_full) {
                        const size_t init_bytes = static_cast<size_t>(std::min(cap, kv_init_tokens)) * rb;
                        if (!w.vmm_k[l].init(d, total_bytes, init_bytes) ||
                            !w.vmm_v[l].init(d, total_bytes, init_bytes)) {
                            throw std::runtime_error("CUDA VMM elastic KV allocation failed on layer " +
                                                     std::to_string(l));
                        }
                        w.alloc_bytes += w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
                        void* pk = reinterpret_cast<void*>(w.vmm_k[l].base);
                        void* pv = reinterpret_cast<void*>(w.vmm_v[l].base);
                        if (lkv == KvMode::Fp16) {
                            w.cache_k[l] = static_cast<__half*>(pk);
                            w.cache_v[l] = static_cast<__half*>(pv);
                        } else {
                            w.cache_k8[l] = static_cast<int8_t*>(pk);
                            w.cache_v8[l] = static_cast<int8_t*>(pv);
                        }
                    } else if (lkv == KvMode::Fp16) {
                        const size_t elems = static_cast<size_t>(cap) * static_cast<size_t>(n_kv_l) *
                                             static_cast<size_t>(cfg.head_dim);
                        w.cache_k[l] = w.alloc<__half>(elems);
                        w.cache_v[l] = w.alloc<__half>(elems);
                    } else {
                        w.cache_k8[l] = w.alloc<int8_t>(total_bytes);
                        w.cache_v8[l] = w.alloc<int8_t>(total_bytes);
                    }
                }
                if (elastic) {
                    bool dev_has_vmm = false;
                    size_t min_mapped = SIZE_MAX;
                    for (int l = 0; l < cfg.n_layers; ++l) {
                        if ((!tp_active && model.layers[l].device != d) || cfg.sw_pattern[l] != 0) continue;
                        if (!w.vmm_k[l].base || !w.vmm_v[l].base) continue;
                        dev_has_vmm = true;
                        min_mapped = std::min(min_mapped, std::min(w.vmm_k[l].mapped_bytes, w.vmm_v[l].mapped_bytes));
                    }
                    if (dev_has_vmm) {
                        // Commit initial VMM page-table and access updates before any stream capture or launch.
                        GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
                        const int dev_cap_tok = (global_row_bytes > 0)
                                                    ? std::min(max_ctx, static_cast<int>(min_mapped / global_row_bytes))
                                                    : max_ctx;
                        kv_mapped_tokens = (kv_mapped_tokens == 0) ? dev_cap_tok : std::min(kv_mapped_tokens, dev_cap_tok);
                    }
                }
            }
        }
        if (elastic && !paged_batch_active && kv_mapped_tokens == 0) {
            kv_mapped_tokens = std::min(max_ctx, kv_init_tokens);
        }

        // 10. Host pinned I/O buffers & zero-copy host-mapped embedding registration.
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        h_emb.alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
        h_tok_ids.alloc(static_cast<size_t>(std::max(kMaxChunk, kMaxSoloVerify)));
        h_out_ids.alloc(static_cast<size_t>(std::max(kMaxSoloVerify, 64)));
        h_out_acc.alloc(static_cast<size_t>(kMaxSoloVerify));
        {
            if (is_lane) {
                d_emb_table = primary->d_emb_table;   // the engine that loaded the model registered it
            } else if (embed_qtype_gpu_supported(model.tok_embd.qtype, cfg.n_embd) && !model.tok_embd.data.empty()) {
                int can_map = 0;
                if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) == cudaSuccess && can_map) {
                    void* host_ptr = const_cast<uint8_t*>(model.tok_embd.data.data());
                    const size_t host_bytes = model.tok_embd.data.size();
                    cudaError_t reg_err = cudaHostRegister(
                        host_ptr, host_bytes, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
                    if (reg_err != cudaSuccess) {
                        (void)cudaGetLastError();
                        reg_err = cudaHostRegister(host_ptr, host_bytes, cudaHostRegisterMapped);
                    }
                    if (reg_err == cudaSuccess) {
                        void* dev_ptr = nullptr;
                        if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) == cudaSuccess && dev_ptr != nullptr) {
                            d_emb_table = dev_ptr;
                            emb_table_registered = true;
                        } else {
                            (void)cudaGetLastError();
                            (void)cudaHostUnregister(host_ptr);
                        }
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
        }
        if (paged_batch_active) {
            h_slot_ids.alloc(64);
            h_slot_pos.alloc(64);
            h_batch_tokens.alloc(64);
            h_prefill_slot_ids.resize(static_cast<size_t>(kMaxChunk));
            h_prefill_slot_pos.resize(static_cast<size_t>(kMaxChunk));
        }
        if (model.df_cfg.enabled) {
            h_df_anchor.alloc(1);
            const int32_t mask_tok = model.df_cfg.mask_id;
            model.dequant_embeddings_to_f32(&mask_tok, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
            GLIMMER_CUDA_CHECK(cudaMemcpy(ws[model.draft_device].df_mask_emb, h_emb.get(),
                                          static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice));
        }
        h_logits.resize(static_cast<size_t>(cfg.vocab_size));
        h_ids.resize(static_cast<size_t>(kMaxSoloVerify));
        if (prof_ops && model.num_gpus == 1) {
            ev_op0.create(0);
            ev_op1.create(0);
        }

        // Enable PDL (Programmatic Dependent Launch) on Hopper / Blackwell (sm_90+).
        {
            bool all_sm90 = true;
            for (int d = 0; d < model.num_gpus; ++d) {
                if (ws[d].sm_major < 9) all_sm90 = false;
            }
            strata::glimmer::pdl::set_enabled(all_sm90);
        }

        // 10a. Load-time zero-overhead NVFP4 (qtype=40) pre-repack to cuBLASLt layout on Blackwell (SM120/SM121).
        if (!is_lane) repack_model_nvfp4_weights_blackwell();

        // 10-tp. Task 20 Dual-Blackwell Fused AllReduce channel + async P2P / pinned-host fallback (#12392).
        if (tp_active) {
            (void)tp_ar.init(0, 1, 128);
            const char* sync_env = std::getenv("STRATA_GLIMMER_TP_SYNC_HOST");
            tp_force_sync_host = (sync_env != nullptr && std::atoi(sync_env) != 0);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            h_tp_ar[0].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            h_tp_ar[1].alloc(static_cast<size_t>(kMaxChunk) * static_cast<size_t>(H));
            for (int r = 0; r < 2; ++r) {
                ev_tp_d2h[r].create(r, cudaEventDisableTiming);
                ev_tp_h2d[r].create(r, cudaEventDisableTiming);
            }
            tp_ar_events_primed = false;
        }

        // 10-hm. Task 18c Opt-in Head-Major FP16 Global KV (`STRATA_GLIMMER_KV_HEADMAJOR=1`) -> `launch_gqa128_fp16`.
        {
            const char* hm_env = std::getenv("STRATA_GLIMMER_KV_HEADMAJOR");
            const bool want_hm = (hm_env != nullptr && std::atoi(hm_env) != 0);
            if (want_hm && !paged_batch_active && !elastic && global_kv_mode == KvMode::Fp16 &&
                ws[0].sm120_w2.has(sm120w2::kGqa128Fp16) &&
                (model.num_gpus == 1 || ws[1].sm120_w2.has(sm120w2::kGqa128Fp16))) {
                kv_headmajor_fp16 = true;
                std::fprintf(stderr, "[glimmer] sm120_gqa128_fp16 head-major global KV enabled (max_ctx=%d, n_kv_local=%d)\n",
                             max_ctx, local_n_kv());
            }
        }

        // 10b. Universal exact 2-stage bit-plane LM head (built after weights + KV + draft so headroom is exact).
        {
            const int lm_dev = tail_device();
            if (plan.enable_bitplane_head &&
                model.output_weight.d_ptr != nullptr &&
                !model.output_weight.packed &&
                bphead::available(ws[lm_dev].sm_major, ws[lm_dev].sm_minor) &&
                bphead::supports_qtype(model.output_weight.qtype) &&
                bphead::is_beneficial_for_qtype(model.output_weight.qtype)) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(lm_dev));
                if (is_lane) {
                    use_bitplane_head = primary->use_bitplane_head && bp_head.share(primary->bp_head);
                    ws[lm_dev].alloc_bytes += bp_head.bytes();
                } else if (bp_head.build(model.output_weight.qtype, model.output_weight.d_ptr,
                                  cfg.n_embd, cfg.vocab_size, model.output_weight.nvfp4_scale,
                                  (1536ull << 20), ws[lm_dev].stream)) {
                    use_bitplane_head = true;
                    ws[lm_dev].alloc_bytes += bp_head.bytes();
                    std::fprintf(stderr, "[glimmer] bitplane_head=1 (%.1f MiB)\n",
                                 static_cast<double>(bp_head.bytes()) / (1024.0 * 1024.0));
                }
            }
        }

        // 10b2. Automatic lossless VRAM-headroom IQ* -> R4 TC-tile repacking FIRST (zero env vars, dynamically evictable).
        // Must run BEFORE in-place tiling so R4 shadow buffers read raw GGUF blocks; any IQ* matrix that did not
        // receive an R4 shadow falls through into zero-VRAM (+0.0 MiB) in-place 16-row MMA tiling immediately after!
        if (!is_lane && opts.lanes <= 1) repack_model_iq_headroom(plan.arch);

        // 10c. Load-time zero-overhead (+0.0 MiB) in-place 16-row MMA-tiled repack across all 10 supported quant formats.
        if (!is_lane) repack_model_tiled_sm86();

        // 11. Populate EngineRuntimeInfo diagnostic summary.
        rt_info.arch_class = glimmer_arch_name(plan.arch);
        rt_info.global_kv_name = kv_mode_name(global_kv_mode);
        rt_info.swa_kv_name = kv_mode_name(swa_kv_mode);
        rt_info.batch_slots = parallel_slots;
        rt_info.max_context = max_ctx;
        rt_info.swa_ring_cap = paged_batch_active ? batch_swa_cap : target_swa_ring_cap;
        rt_info.draft_ring_cap = draft_kv_ring_cap;
        rt_info.cpu_ffn_layers_split = cpu_ffn_layers_split;
        rt_info.total_cpu_ffn_groups = total_cpu_ffn_groups;
        rt_info.dflash_loaded = model.df_cfg.enabled;
        rt_info.host_selector_active = model.df_cfg.enabled && model.selector_on_host;
        rt_info.suffix_enabled = use_suffix;
        rt_info.fp8_prefill_active = use_fp8_prefill;
        rt_info.paged_batch_active = paged_batch_active;
        rt_info.tp_active = tp_active;
        rt_info.kv_headmajor_fp16 = kv_headmajor_fp16;
        rt_info.slot_cache_mib = opts.slot_cache_mib;
        rt_info.vram_reserve_bytes = plan.vram_safety_reserve_bytes;
        rt_info.kv_tier2_ssd_bytes = tiered_kv.budget(KvTier::Tier2Ssd);
        rt_info.kv_spill_dir = tiered_kv.spill_dir();
        rt_info.host_ffn_bytes = host_ffn_bytes;
        for (int d = 0; d < model.num_gpus; ++d) {
            rt_info.vram_bytes[d] = model.vram_bytes[d] + ws[d].alloc_bytes;
        }
        const char* tp_ar_name = !tp_active ? "none"
                               : tp_ar.available() ? tp_ar.transport_name()
                               : tp_force_sync_host ? "host_sync"
                               : p2p_ok ? "p2p_async"
                               : "host_async";
        const bool tree_kv_ok_init =
            (fatc::available(ws[0].sm_major, ws[0].sm_minor) &&
             fatc::supports_kv_fmt(static_cast<int>(global_kv_fmt)) &&
             fatc::supports_kv_fmt(static_cast<int>(swa_kv_fmt))) ||
            (ws[0].volta_split70_ok &&
             (global_kv_mode == KvMode::Fp16 || global_kv_mode == KvMode::Q8_0) &&
             (swa_kv_mode == KvMode::Fp16 || swa_kv_mode == KvMode::Q8_0)) ||
            (global_kv_mode == KvMode::Fp16 && swa_kv_mode == KvMode::Fp16);
        const bool tree_supported_init =
            model.df_cfg.enabled && !has_cpu_ffn && !model.selector_on_host &&
            model.num_gpus == 1 && !tp_active && !paged_batch_active && !kv_headmajor_fp16 && tree_kv_ok_init;
        if (df2_selector == Df2SelectorMode::Tree && !tree_supported_init) {
            df2_selector = model.selector_on_host ? Df2SelectorMode::Greedy : Df2SelectorMode::Bellman;
        }
        std::fprintf(stderr,
                     "[glimmer] ready: arch=%s kv_global=%s(res=%d/%d,host_mib=%.1f,hm=%d,ssd_tier2_mib=%.1f,spill=%d) kv_swa=%s ctx=%d parallel=%d chunk=%d swa_ring=%d "
                     "draft=%d(host_sel=%d,ring=%d) suffix=%d(strict=%d) df2_sel=%d(tau=%.2f,b0=%.2f,bd=%.2f,g=%.2f,lz=%.2f,tr=%.2f,adapt=%d) fp8_pf=%d nvfp4_pf=%d sm86_pf=%d nvfp4_fast=%d inplace_tiles=%d tile_mib=%zu bp_head=%d gpu_emb=%d cpu_ffn=%d/%d paged_pages=%lld tp=%d(ar=%s) slot_cache_mib=%d vram_reserve_mib=%.0f\n",
                     rt_info.arch_class.c_str(), rt_info.global_kv_name.c_str(),
                     kv_resident_layers, n_global_layers,
                     static_cast<double>(ws[0].host_kv_bytes + (model.num_gpus > 1 ? ws[1].host_kv_bytes : 0u)) / (1024.0 * 1024.0),
                     kv_headmajor_fp16 ? 1 : 0,
                     static_cast<double>(rt_info.kv_tier2_ssd_bytes) / (1024.0 * 1024.0),
                     tiered_kv.ssd_spill_active() ? 1 : 0,
                     rt_info.swa_kv_name.c_str(),
                     rt_info.max_context, rt_info.batch_slots, kMaxChunk, rt_info.swa_ring_cap,
                     rt_info.dflash_loaded ? 1 : 0, rt_info.host_selector_active ? 1 : 0,
                     rt_info.draft_ring_cap, rt_info.suffix_enabled ? 1 : 0, suffix_strict ? 1 : 0,
                     static_cast<int>(df2_selector), df2_tau, df2_beta0, df2_beta_deep, df2_gamma,
                     df2_logz, df2_tau_ramp, df2_adaptive ? 1 : 0,
                     rt_info.fp8_prefill_active ? 1 : 0, use_nvfp4_prefill ? 1 : 0,
                     use_sm86_fast_prefill ? 1 : 0,
                     use_nvfp4_fast(ws[0]) ? 1 : 0, uses_inplace_tiles(ws[0]) ? 1 : 0,
                     ws[0].tile_deq_pool_bytes / (1024u * 1024u), use_bitplane_head ? 1 : 0,
                     can_gpu_embed() ? 1 : 0, rt_info.cpu_ffn_layers_split,
                     rt_info.total_cpu_ffn_groups, static_cast<long long>(total_phys_pages),
                     tp_active ? 1 : 0, tp_ar_name, rt_info.slot_cache_mib,
                     static_cast<double>(rt_info.vram_reserve_bytes) / (1024.0 * 1024.0));
        if (paged_batch_active && fatc::available(ws[0].sm_major, ws[0].sm_minor) &&
            (!fatc::supports_kv_fmt(static_cast<int>(global_kv_fmt)) ||
             !fatc::supports_kv_fmt(static_cast<int>(swa_kv_fmt)))) {
            std::fprintf(stderr,
                         "[glimmer] note: paged batching with kv_global=%s kv_swa=%s uses scalar decode attention "
                         "(use fp16/q8_0/q4_1/nvfp4 for split-K TC paged decode)\n",
                         rt_info.global_kv_name.c_str(), rt_info.swa_kv_name.c_str());
        }
        if (pascal61::is_pascal(ws[0].sm_major, ws[0].sm_minor)) {
            std::fprintf(stderr,
                         "[glimmer] ACTIVE_FEATURES arch=sm_%d%d pascal_dp4a=%d pascal_i8_pf=%d sm61_q4k_dp4a=%d tile_mib=%zu\n",
                         ws[0].sm_major, ws[0].sm_minor,
                         pascal61::pascal_dp4a_enabled() ? 1 : 0,
                         (pascal61::is_pascal_sm61(ws[0].sm_major, ws[0].sm_minor) && pascal61::pascal_i8_prefill_enabled()) ? 1 : 0,
                         allow_sm61_dp4a(ws[0]) ? 1 : 0,
                         ws[0].tile_deq_pool_bytes / (1024u * 1024u));
        } else if (volta70::is_volta_sm70(ws[0].sm_major, ws[0].sm_minor)) {
            std::fprintf(stderr,
                         "[glimmer] ACTIVE_FEATURES arch=sm_70 volta_sm70_code=%d volta_i8h=%d volta_hmma4p8c=%d(max_t=%d) "
                         "volta_v70=%d volta_tiles70=%d volta_split70=%d volta_prefill70=%d tile_mib=%zu\n",
                         volta70::has_sm70_device_code(0) ? 1 : 0,
                         (volta70::has_sm70_device_code(0) && volta70::i8h_enabled()) ? 1 : 0,
                         (volta70::hmma4p8c_ready(0) && volta70::hmma4p8c_enabled()) ? 1 : 0,
                         volta70::hmma4p8c_max_t(),
                         ws[0].volta_v70_scratch_init ? 1 : 0,
                         ws[0].volta_tables_init ? 1 : 0,
                         ws[0].volta_split70_ok ? 1 : 0,
                         ws[0].volta_prefill70_ok ? 1 : 0,
                         ws[0].tile_deq_pool_bytes / (1024u * 1024u));
        } else if (turing75::is_turing_sm75(ws[0].sm_major, ws[0].sm_minor)) {
            std::fprintf(stderr,
                         "[glimmer] ACTIVE_FEATURES arch=sm_75 inplace_tiles=%d turing_imma=%d turing_pf16f=%d turing_pfi8=%d tile_mib=%zu\n",
                         uses_inplace_tiles(ws[0]) ? 1 : 0,
                         turing75::imma_verify_enabled() ? 1 : 0,
                         (use_sm75_fast_prefill && turing75::fp16_16f_prefill_enabled()) ? 1 : 0,
                         (use_sm75_fast_prefill && turing75::int8_prefill_enabled()) ? 1 : 0,
                         ws[0].tile_deq_pool_bytes / (1024u * 1024u));
        } else if (gb10::is_gb10(ws[0].sm_major, ws[0].sm_minor)) {
            std::fprintf(stderr,
                         "[glimmer] ACTIVE_FEATURES arch=sm_121 tier=GB10_UMA inplace_tiles=%d nvfp4_fast=%d(max_t=%d) "
                         "mxfp8_pf=%d nvfp4_pf=%d kv_splits_t1=%d tile_mib=%zu\n",
                         uses_inplace_tiles(ws[0]) ? 1 : 0,
                         use_nvfp4_fast(ws[0]) ? 1 : 0,
                         nvfp4_fast_max_t(ws[0]),
                         (use_fp8_prefill && mxfp8::available(ws[0].sm_major, ws[0].sm_minor)) ? 1 : 0,
                         use_nvfp4_prefill ? 1 : 0,
                         kv_splits_t1,
                         ws[0].tile_deq_pool_bytes / (1024u * 1024u));
        }
        if (!paged_batch_active && model.num_gpus == 1 && model.df_cfg.enabled) {
            std::vector<void*> h_kp(static_cast<size_t>(cfg.n_layers), nullptr);
            std::vector<void*> h_vp(static_cast<size_t>(cfg.n_layers), nullptr);
            std::vector<int32_t> h_caps(static_cast<size_t>(cfg.n_layers), 0);
            std::vector<int32_t> h_rb(static_cast<size_t>(cfg.n_layers), 0);
            const size_t g_rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
            const size_t s_rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
            for (int l = 0; l < cfg.n_layers; ++l) {
                const bool use_r = (cfg.sw_pattern[l] != 0);
                const KvMode lkv = use_r ? swa_kv_mode : global_kv_mode;
                h_kp[l] = (lkv == KvMode::Fp16) ? static_cast<void*>(ws[0].cache_k[l]) : static_cast<void*>(ws[0].cache_k8[l]);
                h_vp[l] = (lkv == KvMode::Fp16) ? static_cast<void*>(ws[0].cache_v[l]) : static_cast<void*>(ws[0].cache_v8[l]);
                h_caps[l] = use_r ? target_swa_ring_cap : 0;
                h_rb[l] = static_cast<int32_t>(use_r ? s_rb : g_rb);
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            ws[0].d_kv_k_ptrs = ws[0].alloc<void*>(static_cast<size_t>(cfg.n_layers));
            ws[0].d_kv_v_ptrs = ws[0].alloc<void*>(static_cast<size_t>(cfg.n_layers));
            ws[0].d_kv_caps = ws[0].alloc<int32_t>(static_cast<size_t>(cfg.n_layers));
            ws[0].d_kv_row_bytes = ws[0].alloc<int32_t>(static_cast<size_t>(cfg.n_layers));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].d_kv_k_ptrs, h_kp.data(), static_cast<size_t>(cfg.n_layers) * sizeof(void*), cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].d_kv_v_ptrs, h_vp.data(), static_cast<size_t>(cfg.n_layers) * sizeof(void*), cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].d_kv_caps, h_caps.data(), static_cast<size_t>(cfg.n_layers) * sizeof(int32_t), cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].d_kv_row_bytes, h_rb.data(), static_cast<size_t>(cfg.n_layers) * sizeof(int32_t), cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        }
        // 12. Pre-build CUDA Conditional Graph Speculative Loop once at load() so the first request
        //     gets zero capture/instantiation overhead inside decode_s.
        const bool cond_tree = (df2_selector == Df2SelectorMode::Tree);
        if (condloop::available() && condloop::device_supported(0) && model.df_cfg.enabled && !has_cpu_ffn &&
            (!cond_tree || tree_kv_ok_init) &&
            !model.selector_on_host && can_gpu_embed() && model.num_gpus == 1 &&
            !paged_batch_active && !kv_headmajor_fp16 && !prof_ops && !prof_rounds &&
            std::min(draft_offer_k + 1, model.df_cfg.block_size) == condloop::kBlockSize &&
            condloop::draft_ring_cap_valid(draft_kv_ring_cap, draft_sw_win, max_ctx) &&
            max_ctx >= condloop::kBlockSize + 2) {
            cond_loop_tried = true;
            auto& tw = ws[0];
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            ensure_kv_mapped(condloop::kBlockSize + 2);
            GLIMMER_CUDA_CHECK(cudaMemsetAsync(tw.d_tok_ids, 0, sizeof(int32_t) * condloop::kBlockSize, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemsetAsync(tw.df_ids, 0, sizeof(int32_t) * condloop::kBlockSize, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemsetAsync(tw.df_anchor, 0, sizeof(int32_t), tw.stream));
            if (cond_tree) {
                GLIMMER_CUDA_CHECK(cudaMemsetAsync(tw.df_tree_compact, 0, sizeof(TreeCompactIndices), tw.stream));
                GLIMMER_CUDA_CHECK(cudaMemsetAsync(tw.df_compact_pos0, 0, sizeof(int32_t), tw.stream));
            }
            GLIMMER_CUDA_CHECK(cudaMemsetAsync(
                tw.taps, 0, static_cast<size_t>(condloop::kBlockSize) * 5u * static_cast<size_t>(cfg.n_embd) * sizeof(float),
                tw.stream));
            kernels::k_set_int<<<1, 1, 0, tw.stream>>>(tw.d_pos, 0);
            kernels::k_set_int<<<1, 1, 0, tw.stream>>>(tw.df_d_kv_len, 1);
            // Warm up each body once to populate cuBLASLt/kernel caches before graph capture.
            ingest_draft_taps_body(condloop::kBlockSize);
            draft_propose_body_gpu(tw, /*gpu_anchor_emb=*/true, /*gpu_sel_in_graph=*/true);
            {
                struct TreeFlagGuard {
                    bool& flag;
                    bool prev;
                    TreeFlagGuard(bool& f, bool v) : flag(f), prev(f) { flag = v; }
                    ~TreeFlagGuard() { flag = prev; }
                } g(active_tree_verify, cond_tree);
                target_verify16_body_gpu();
            }
            if (cond_tree) {
                compact_tree_state_dev();
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

            condloop::CondLoopCaptureBindings cb{};
            cb.device = 0;
            cb.d_pos = tw.d_pos;
            cb.d_tap_pos = tw.d_pos;
            cb.d_df_kv_len = tw.df_d_kv_len;
            cb.d_anchor_id = tw.df_anchor;
            cb.d_df_ids = tw.df_ids;
            cb.d_tok_ids = tw.d_tok_ids;
            cb.d_argmax_ids = tw.argmax_ids;
            cb.draft_kv_ring_cap = draft_kv_ring_cap;
            cb.draft_sw_win = draft_sw_win;
            cb.max_ctx = max_ctx;
            cb.d_tree_parent = cond_tree ? tw.df_tree_parent : nullptr;
            cb.d_tree_compact = cond_tree ? tw.df_tree_compact : nullptr;
            cb.d_compact_pos0 = cond_tree ? tw.df_compact_pos0 : nullptr;

            auto emit_draft = [&]() {
                draft_propose_body_gpu(tw, /*gpu_anchor_emb=*/true, /*gpu_sel_in_graph=*/true);
            };
            auto emit_verify = [&]() {
                struct TreeFlagGuard {
                    bool& flag;
                    bool prev;
                    TreeFlagGuard(bool& f, bool v) : flag(f), prev(f) { flag = v; }
                    ~TreeFlagGuard() { flag = prev; }
                } g(active_tree_verify, cond_tree);
                target_verify16_body_gpu();
            };
            auto emit_post_verify = cond_tree
                ? std::function<void()>([&]() { compact_tree_state_dev(); })
                : std::function<void()>{};
            auto emit_tap_ingest = [&]() {
                ingest_draft_taps_body(condloop::kBlockSize);
            };

            const bool prev_pdl = strata::glimmer::pdl::is_enabled();
            bool used_pdl = prev_pdl;
            std::string cerr;
            bool ok = cond_loop.build_from_capture(
                cb, tw.stream, emit_draft, emit_verify, emit_tap_ingest, &cerr,
                condloop::kDefaultOutputCapacity, emit_post_verify);
            if (!ok && prev_pdl) {
                strata::glimmer::pdl::set_enabled(false);
                std::string cerr2;
                ok = cond_loop.build_from_capture(
                    cb, tw.stream, emit_draft, emit_verify, emit_tap_ingest, &cerr2,
                    condloop::kDefaultOutputCapacity, emit_post_verify);
                strata::glimmer::pdl::set_enabled(prev_pdl);
                if (ok) {
                    used_pdl = false;
                } else {
                    cerr += " | retry(pdl=0): " + cerr2;
                }
            }
            tw.q8_1_valid = false;
            tw.x_f16_fmt = ActBufFormat::Invalid;
            if (ok) {
                std::fprintf(stderr, "[glimmer] cond_loop ready (pdl=%d, tree=%d)\n", used_pdl ? 1 : 0, cond_tree ? 1 : 0);
            } else {
                std::fprintf(stderr, "[glimmer] cond_loop build skipped: %s\n", cerr.c_str());
            }
        }

        // 12b. Ada sm_89 init-time solo CUDA Graph pre-capture (zero first-request capture tax!).
        prewarm_solo_graphs_ada();
        volta_table_guard.active = false;
    }

    ~Impl() {
        const auto& dc = dispatch_cnt;
        const uint64_t any_hits = dc.tiled_tc + dc.tiled_ext_tc + dc.tiled_gemv + dc.tiled_ffn +
                                  dc.tiled_qkvg + dc.r4t_tc + dc.nvfp4_tc + dc.nvfp4_qkvg +
                                  dc.nvfp4_ffn + dc.tiled_pf + dc.kv_split_rs + dc.cond_bursts +
                                  dc.tree_rounds + dc.shadow_hits + dc.pascal_dp4a + dc.pascal_i8_pf +
                                  dc.volta_i8h + dc.volta_4p8c + dc.volta_fused +
                                  dc.turing_imma + dc.turing_pf16f + dc.turing_pfi8;
        if (any_hits > 0u) {
            std::fprintf(stderr,
                         "[glimmer] dispatch_summary: tiled_tc=%llu tiled_ext_tc=%llu tiled_gemv=%llu "
                         "tiled_ffn=%llu tiled_qkvg=%llu r4t_tc=%llu nvfp4_tc=%llu nvfp4_qkvg=%llu "
                         "nvfp4_ffn=%llu tiled_pf=%llu kv_split_rs=%llu cond_bursts=%llu tree_rounds=%llu shadow_hits=%llu "
                         "pascal_dp4a=%llu pascal_i8_pf=%llu volta_i8h=%llu volta_4p8c=%llu volta_fused=%llu "
                         "turing_imma=%llu turing_pf16f=%llu turing_pfi8=%llu\n",
                         static_cast<unsigned long long>(dc.tiled_tc),
                         static_cast<unsigned long long>(dc.tiled_ext_tc),
                         static_cast<unsigned long long>(dc.tiled_gemv),
                         static_cast<unsigned long long>(dc.tiled_ffn),
                         static_cast<unsigned long long>(dc.tiled_qkvg),
                         static_cast<unsigned long long>(dc.r4t_tc),
                         static_cast<unsigned long long>(dc.nvfp4_tc),
                         static_cast<unsigned long long>(dc.nvfp4_qkvg),
                         static_cast<unsigned long long>(dc.nvfp4_ffn),
                         static_cast<unsigned long long>(dc.tiled_pf),
                         static_cast<unsigned long long>(dc.kv_split_rs),
                         static_cast<unsigned long long>(dc.cond_bursts),
                         static_cast<unsigned long long>(dc.tree_rounds),
                         static_cast<unsigned long long>(dc.shadow_hits),
                         static_cast<unsigned long long>(dc.pascal_dp4a),
                         static_cast<unsigned long long>(dc.pascal_i8_pf),
                         static_cast<unsigned long long>(dc.volta_i8h),
                         static_cast<unsigned long long>(dc.volta_4p8c),
                         static_cast<unsigned long long>(dc.volta_fused),
                         static_cast<unsigned long long>(dc.turing_imma),
                         static_cast<unsigned long long>(dc.turing_pf16f),
                         static_cast<unsigned long long>(dc.turing_pfi8));
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            cudaSetDevice(d);
            if (ws[d].stream) cudaStreamSynchronize(ws[d].stream);
            if (ws[d].copy_out_stream) cudaStreamSynchronize(ws[d].copy_out_stream);
            if (ws[d].copy_in_stream) cudaStreamSynchronize(ws[d].copy_in_stream);
        }
        cudaSetDevice(0);
        cond_loop.reset();
        rank1_bank.free_all();
        if (graph_verify16_raw) { cudaGraphDestroy(graph_verify16_raw); graph_verify16_raw = nullptr; }
        if (graph_draft_raw) { cudaGraphDestroy(graph_draft_raw); graph_draft_raw = nullptr; }
        if (graph_tap_ingest16_raw) { cudaGraphDestroy(graph_tap_ingest16_raw); graph_tap_ingest16_raw = nullptr; }
        if (graph_tap_ingest16) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_tap_ingest16);
            graph_tap_ingest16 = nullptr;
            cudaSetDevice(0);
        }
        for (int i = 0; i < kGraphWidthCount; ++i) {
            if (graph_greedy_no_taps[i]) { cudaGraphExecDestroy(graph_greedy_no_taps[i]); graph_greedy_no_taps[i] = nullptr; }
            if (graph_greedy_taps[i])    { cudaGraphExecDestroy(graph_greedy_taps[i]);    graph_greedy_taps[i] = nullptr; }
            if (graph_greedy_tree_taps[i]) { cudaGraphExecDestroy(graph_greedy_tree_taps[i]); graph_greedy_tree_taps[i] = nullptr; }
            if (graph_raw_tree_taps[i])    { cudaGraphExecDestroy(graph_raw_tree_taps[i]);    graph_raw_tree_taps[i] = nullptr; }
            if (graph_raw_no_taps[i])    { cudaGraphExecDestroy(graph_raw_no_taps[i]);    graph_raw_no_taps[i] = nullptr; }
            if (graph_raw_taps[i])       { cudaGraphExecDestroy(graph_raw_taps[i]);       graph_raw_taps[i] = nullptr; }
        }
        for (int i = 0; i < kBatchBucketCount; ++i) {
            if (graph_batch_greedy[i]) { cudaGraphExecDestroy(graph_batch_greedy[i]); graph_batch_greedy[i] = nullptr; }
            if (graph_batch_raw[i])    { cudaGraphExecDestroy(graph_batch_raw[i]);    graph_batch_raw[i] = nullptr; }
        }
        if (graph_draft) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_draft);
            graph_draft = nullptr;
        }
        if (graph_draft_linear) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_draft_linear);
            graph_draft_linear = nullptr;
        }
        h_df_anchor.reset();
        h_df_surv.reset();
        h_tree_parent.reset();
        h_tree_depth.reset();
        h_tree_mask.reset();
        h_tree_prob.reset();
        if (d_pen_rows || d_pen_ids || d_pen_cnts || d_pen_rep || d_pen_freq || d_pen_pres) {
            cudaSetDevice(tail_device());
            if (d_pen_rows) { cudaFree(d_pen_rows); d_pen_rows = nullptr; }
            if (d_pen_ids)  { cudaFree(d_pen_ids);  d_pen_ids = nullptr; }
            if (d_pen_cnts) { cudaFree(d_pen_cnts); d_pen_cnts = nullptr; }
            if (d_pen_rep)  { cudaFree(d_pen_rep);  d_pen_rep = nullptr; }
            if (d_pen_freq) { cudaFree(d_pen_freq); d_pen_freq = nullptr; }
            if (d_pen_pres) { cudaFree(d_pen_pres); d_pen_pres = nullptr; }
            pen_cap = 0;
            pen_param_cap = 0;
        }
        host_ffn_pool.reset();
        if (!is_lane) evict_all_repacked();
        for (int d = 0; d < model.num_gpus; ++d) {
            if (ws[d].volta_tables_init) {
                tiles70::release_device_tables(d);
                ws[d].volta_tables_init = false;
            }
            if (ws[d].volta_v70_scratch_init) {
                v70::release_device_scratch(d);
                ws[d].volta_v70_scratch_init = false;
            }
        }
        bp_head.reset();
        ev_op0.reset();
        ev_op1.reset();
        for (int d = 0; d < kMaxGpus; ++d) {
            ev_tap[d].reset();
            for (auto& e : ev_stage[d]) e.reset();
            for (int k = 0; k < 3; ++k) {
                if (queues) { std::lock_guard<std::mutex> g(queues->q[d][k].m); if (queues->q[d][k].last == ev_turn[d][k].get()) queues->q[d][k].last = nullptr; }
                ev_turn[d][k].reset();
            }
            for (cudaStream_t* s : {&hop[d].cs_out, &hop[d].cs_in}) {
                if (*s) {
                    (void)cudaSetDevice(s == &hop[d].cs_out ? d : d + 1);
                    (void)cudaStreamSynchronize(*s);
                    (void)cudaStreamDestroy(*s);
                    *s = nullptr;
                }
            }
            hop[d].ev_filled.reset();
            hop[d].ev_sent.reset();
            hop[d].ev_arrived.reset();
            hop[d].ev_used.reset();
            hop[d].reset();
            for (auto& x : tapx[d]) x.reset();
        }
        ev_tap_done.reset();
        ev_draft_out.reset();
        if (emb_table_registered && !model.tok_embd.data.empty()) {
            cudaHostUnregister(const_cast<uint8_t*>(model.tok_embd.data.data()));
            emb_table_registered = false;
            d_emb_table = nullptr;
        }
        h_tok_ids.reset();
        h_emb.reset();
        h_batch_logits.reset();
        h_batch_logits_cap = 0;
        h_out_ids.reset();
        h_out_acc.reset();
        h_raw_logits.reset();
        ev_tp_d2h[0].reset();
        ev_tp_d2h[1].reset();
        ev_tp_h2d[0].reset();
        ev_tp_h2d[1].reset();
        tp_ar_events_primed = false;
        tp_ar.release();
        h_tp_ar[0].reset();
        h_tp_ar[1].reset();
        h_slot_ids.reset();
        h_slot_pos.reset();
        h_batch_tokens.reset();
        h_df_cands.reset();
        h_df_cand_cnt.reset();
        h_df_gate.reset();
        h_df_ids_sel.reset();
        h_df_cand_q_sel.reset();
        for (int d = 0; d < model.num_gpus; ++d) ws[d].free_all();
    }

    // ---- Load-Time Zero-Overhead Blackwell NVFP4 (qtype=40) Pre-Repack ----

    void repack_model_nvfp4_weights_blackwell() {
        if (!use_fp8_prefill) return;
        const double t0 = now_sec();
        int repacked_count = 0;
        size_t total_new_bytes = 0;
        int64_t total_delta_bytes = 0;
        const void* old_out_ptr = model.output_weight.d_ptr;

        auto repack_one = [&](GpuMatrix& mat) {
            if (mat.qtype != 40 || mat.d_ptr == nullptr || !mat.owns_mem || mat.nvfp4_prepacked) return;
            if (mat.n_in < 64 || (mat.n_in & 63) != 0 || (mat.n_out & 15) != 0) return;
            const int d = mat.device;
            if (d < 0 || d >= model.num_gpus) return;
            auto& w = ws[d];
            if (!nvfp4lt::available(w.sm_major, w.sm_minor) || w.mxfp8_act_sf == nullptr) return;

            const int N = mat.n_out;
            const int K = mat.n_in;
            const int kb16_pad = ((K >> 4) + 3) & ~3;
            const size_t fp4_b = nvfp4lt::detail::align256(static_cast<size_t>(N) * static_cast<size_t>(K >> 1));
            const size_t sf_b = nvfp4lt::detail::align256(
                static_cast<size_t>((N + 127) & ~127) * static_cast<size_t>(kb16_pad));
            const size_t new_bytes = fp4_b + sf_b;

            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            uint8_t* new_buf = nullptr;
            if (cudaMalloc(&new_buf, new_bytes) != cudaSuccess || new_buf == nullptr) {
                (void)cudaGetLastError();
                return;
            }
            uint8_t* new_fp4 = new_buf;
            uint8_t* new_sf = new_buf + fp4_b;
            const bool ok = nvfp4lt::repack_nvfp4_tile_to_lt(
                mat.d_ptr, 0, N, K, new_fp4, new_sf, w.stream);
            if (!ok || cudaStreamSynchronize(w.stream) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(new_buf);
                return;
            }

            void* old_ptr = mat.d_ptr;
            const size_t old_bytes = mat.bytes;
            model.replace_gpu_alloc(d, old_ptr, new_buf, old_bytes, new_bytes);
            mat.d_ptr = new_fp4;
            mat.d_nvfp4_fp4 = new_fp4;
            mat.d_nvfp4_sf = new_sf;
            mat.nvfp4_kb16_pad = kb16_pad;
            mat.nvfp4_prepacked = true;
            mat.bytes = new_bytes;

            ++repacked_count;
            total_new_bytes += new_bytes;
            total_delta_bytes += static_cast<int64_t>(new_bytes) - static_cast<int64_t>(old_bytes);
        };

        for (auto& lw : model.layers) {
            repack_one(lw.wq);
            repack_one(lw.wk);
            repack_one(lw.wv);
            repack_one(lw.wkv);
            repack_one(lw.wgate);
            repack_one(lw.wo);
            repack_one(lw.wffn_gate);
            repack_one(lw.wffn_up);
            repack_one(lw.wffn_down);
        }
        for (auto& lw : model.tp_peer_layers) {
            repack_one(lw.wq);
            repack_one(lw.wk);
            repack_one(lw.wv);
            repack_one(lw.wkv);
            repack_one(lw.wgate);
            repack_one(lw.wo);
            repack_one(lw.wffn_gate);
            repack_one(lw.wffn_up);
            repack_one(lw.wffn_down);
        }
        repack_one(model.output_weight);
        if (model.output_weight_draft.d_ptr == old_out_ptr && !model.output_weight_draft.owns_mem &&
            model.output_weight.nvfp4_prepacked) {
            model.output_weight_draft.d_ptr = model.output_weight.d_ptr;
            model.output_weight_draft.d_nvfp4_fp4 = model.output_weight.d_nvfp4_fp4;
            model.output_weight_draft.d_nvfp4_sf = model.output_weight.d_nvfp4_sf;
            model.output_weight_draft.nvfp4_kb16_pad = model.output_weight.nvfp4_kb16_pad;
            model.output_weight_draft.nvfp4_prepacked = true;
            model.output_weight_draft.bytes = model.output_weight.bytes;
        } else {
            repack_one(model.output_weight_draft);
        }
        if (model.df_cfg.enabled) {
            repack_one(model.df_fc);
            repack_one(model.df_sel_hidden);
            for (auto& dl : model.df_layers) {
                repack_one(dl.wq);
                repack_one(dl.wk);
                repack_one(dl.wv);
                repack_one(dl.wo);
                repack_one(dl.wffn_gate);
                repack_one(dl.wffn_up);
                repack_one(dl.wffn_down);
                repack_one(dl.attn_conv_proj);
                repack_one(dl.ffn_conv_proj);
            }
        }

        if (repacked_count > 0) {
            std::fprintf(stderr,
                         "[glimmer] nvfp4_prepack: %d matrices (%.2f GiB, delta=%+.1f MiB) in %.0f ms\n",
                         repacked_count,
                         static_cast<double>(total_new_bytes) / (1024.0 * 1024.0 * 1024.0),
                         static_cast<double>(total_delta_bytes) / (1024.0 * 1024.0),
                         (now_sec() - t0) * 1000.0);
        }
    }

    // ---- Load-Time Zero-Overhead Ampere sm_86 16-Row MMA-Tiled Q4_K / Q6_K Repack ----

    // In-place 16-row MMA-tiled weights (+0.0 MiB VRAM): default-ON on Blackwell (sm_120 & GB10 sm_121),
    // Ada (sm_89), Ampere (sm_86/sm_80), and Turing (sm_75; GLIMMER_TILES_SM75=0 disables on sm_75).
    bool uses_inplace_tiles(const DeviceWorkspace& w) const noexcept {
        if (flags.disable_sm86_tiled) return false;
        if (w.sm_major == 12 && w.sm_minor == 0) return allow_tc16(w);
        if (gb10::allow_inplace_tiles(w.sm_major, w.sm_minor)) return allow_tc16(w);
        if (w.sm_major == 8 && (w.sm_minor == 9 || w.sm_minor == 6 || w.sm_minor == 0)) return allow_tc16(w);
        return (flags.tiles_sm75_override != 0 && w.sm_major == 7 && w.sm_minor >= 5 && allow_tc16(w));
    }

    void repack_model_tiled_sm86() {
        if (flags.disable_sm86_tiled) return;

        bool any_tiled = false;
        for (int d = 0; d < model.num_gpus; ++d) {
            if (uses_inplace_tiles(ws[d])) any_tiled = true;
        }
        if (!any_tiled) return;

        const double t0 = now_sec();
        int cnt[16] = {};
        size_t total_bytes = 0;
        const void* old_out_ptr = model.output_weight.d_ptr;

        auto repack_one = [&](GpuMatrix& mat) {
            if (mat.d_ptr == nullptr || !mat.owns_mem || mat.packed || mat.nvfp4_prepacked) return;
            if (mat.d_repack != nullptr || mat.sm86_tiled_kind != tiled86::kNone) return;
            const int kind = tiled_ext::any_tiled_kind_for_qtype(mat.qtype);
            if (!tiled_ext::is_any_inplace_tiled(kind)) return;
            if (mat.n_in < 256 || (mat.n_in & 255) != 0 || mat.n_out < 16 || (mat.n_out & 15) != 0) return;
            const int d = mat.device;
            if (d < 0 || d >= model.num_gpus) return;
            auto& w = ws[d];
            if (!uses_inplace_tiles(w)) return;

            const int N = mat.n_out;
            const int K = mat.n_in;
            const size_t chunk_sz = tiled_ext::any_tiled_chunk_bytes(kind);
            const size_t new_bytes = static_cast<size_t>(N >> 4) * static_cast<size_t>(K >> 8) * chunk_sz;
            if (new_bytes != mat.bytes) return; // exact 0-byte overhead invariant

            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            void* new_buf = nullptr;
            if (cudaMalloc(&new_buf, new_bytes) != cudaSuccess || new_buf == nullptr) {
                (void)cudaGetLastError();
                return;
            }
            const bool ok = tiled86::is_inplace_tiled(kind)
                ? tiled86::launch_repack_to_tiled(kind, mat.d_ptr, new_buf, K, N, w.stream)
                : tiled_ext::repack_ext_to_tiled(kind, mat.d_ptr, new_buf, K, N, w.stream);
            if (!ok || cudaStreamSynchronize(w.stream) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(new_buf);
                return;
            }

            void* old_ptr = mat.d_ptr;
            model.replace_gpu_alloc(d, old_ptr, new_buf, mat.bytes, new_bytes);
            mat.d_ptr = new_buf;
            mat.sm86_tiled_kind = kind;
            if (kind >= 0 && kind < 16) ++cnt[kind];
            total_bytes += new_bytes;
        };

        for (auto& lw : model.layers) {
            repack_one(lw.wq);
            repack_one(lw.wk);
            repack_one(lw.wv);
            repack_one(lw.wkv);
            repack_one(lw.wgate);
            repack_one(lw.wo);
            repack_one(lw.wffn_gate);
            repack_one(lw.wffn_up);
            repack_one(lw.wffn_down);
        }
        for (auto& lw : model.tp_peer_layers) {
            repack_one(lw.wq);
            repack_one(lw.wk);
            repack_one(lw.wv);
            repack_one(lw.wkv);
            repack_one(lw.wgate);
            repack_one(lw.wo);
            repack_one(lw.wffn_gate);
            repack_one(lw.wffn_up);
            repack_one(lw.wffn_down);
        }
        // Keep output_weight raw if BitplaneHead Stage 2 reads raw GGUF blocks from it.
        if (!use_bitplane_head) {
            repack_one(model.output_weight);
            if (model.output_weight_draft.d_ptr == old_out_ptr && !model.output_weight_draft.owns_mem &&
                model.output_weight.sm86_tiled_kind != tiled86::kNone) {
                model.output_weight_draft.d_ptr = model.output_weight.d_ptr;
                model.output_weight_draft.sm86_tiled_kind = model.output_weight.sm86_tiled_kind;
                model.output_weight_draft.bytes = model.output_weight.bytes;
            } else {
                repack_one(model.output_weight_draft);
            }
        }
        if (model.df_cfg.enabled) {
            repack_one(model.df_fc);
            repack_one(model.df_sel_hidden);
            for (auto& dl : model.df_layers) {
                repack_one(dl.wq);
                repack_one(dl.wk);
                repack_one(dl.wv);
                repack_one(dl.wo);
                repack_one(dl.wffn_gate);
                repack_one(dl.wffn_up);
                repack_one(dl.wffn_down);
                repack_one(dl.attn_conv_proj);
                repack_one(dl.ffn_conv_proj);
            }
        }

        const int ntot = cnt[tiled86::kQ4K] + cnt[tiled86::kQ6K] + cnt[tiled86::kQ3K] + cnt[tiled86::kQ2K] + cnt[tiled86::kIQ4XS] +
                         cnt[tiled_ext::kQ5K] + cnt[tiled_ext::kIQ3S] + cnt[tiled_ext::kIQ3XXS] +
                         cnt[tiled_ext::kIQ2S] + cnt[tiled_ext::kIQ2XS];
        if (ntot > 0) {
            std::fprintf(stderr,
                         "[glimmer] inplace_tiled: Q4K=%d Q6K=%d Q3K=%d Q2K=%d IQ4XS=%d Q5K=%d IQ3S=%d IQ3XXS=%d IQ2S=%d IQ2XS=%d (%.2f GiB, +0.0 MiB) in %.0f ms\n",
                         cnt[tiled86::kQ4K], cnt[tiled86::kQ6K], cnt[tiled86::kQ3K], cnt[tiled86::kQ2K], cnt[tiled86::kIQ4XS],
                         cnt[tiled_ext::kQ5K], cnt[tiled_ext::kIQ3S], cnt[tiled_ext::kIQ3XXS],
                         cnt[tiled_ext::kIQ2S], cnt[tiled_ext::kIQ2XS],
                         static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                         (now_sec() - t0) * 1000.0);
        }
    }

    // ---- Automatic Lossless VRAM-Headroom IQ* -> R4 TC-Tile Repacking & Dynamic Eviction ----

    void invalidate_target_cuda_graphs() {
        for (int d = 0; d < model.num_gpus; ++d) {
            cudaSetDevice(d);
            if (ws[d].stream) cudaStreamSynchronize(ws[d].stream);
        }
        cudaSetDevice(0);
        cond_loop.reset();
        cond_loop_tried = false;
        if (graph_verify16_raw) { cudaGraphDestroy(graph_verify16_raw); graph_verify16_raw = nullptr; }
        // #11509 (GL-27) + Gate #10: Also release drafter/tap graphs when target KV/repack state invalidates so
        // WDDM does not keep stale graph memory pinned across elastic KV growth or elastic vision restore.
        if (graph_draft_raw) { cudaGraphDestroy(graph_draft_raw); graph_draft_raw = nullptr; }
        if (graph_tap_ingest16_raw) { cudaGraphDestroy(graph_tap_ingest16_raw); graph_tap_ingest16_raw = nullptr; }
        if (graph_draft) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_draft);
            graph_draft = nullptr;
            cudaSetDevice(0);
        }
        if (graph_draft_linear) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_draft_linear);
            graph_draft_linear = nullptr;
            cudaSetDevice(0);
        }
        if (graph_tap_ingest16) {
            cudaSetDevice(model.draft_device);
            cudaGraphExecDestroy(graph_tap_ingest16);
            graph_tap_ingest16 = nullptr;
            cudaSetDevice(0);
        }
        graph_draft_state = 0;
        graph_draft_linear_state = 0;
        graph_tap_ingest16_state = 0;
        graph_tap_ingest16_tried = false;
        for (int i = 0; i < kGraphWidthCount; ++i) {
            if (graph_greedy_no_taps[i]) { cudaGraphExecDestroy(graph_greedy_no_taps[i]); graph_greedy_no_taps[i] = nullptr; }
            if (graph_greedy_taps[i])    { cudaGraphExecDestroy(graph_greedy_taps[i]);    graph_greedy_taps[i] = nullptr; }
            if (graph_greedy_tree_taps[i]) { cudaGraphExecDestroy(graph_greedy_tree_taps[i]); graph_greedy_tree_taps[i] = nullptr; }
            if (graph_raw_tree_taps[i])    { cudaGraphExecDestroy(graph_raw_tree_taps[i]);    graph_raw_tree_taps[i] = nullptr; }
            if (graph_raw_no_taps[i])    { cudaGraphExecDestroy(graph_raw_no_taps[i]);    graph_raw_no_taps[i] = nullptr; }
            if (graph_raw_taps[i])       { cudaGraphExecDestroy(graph_raw_taps[i]);       graph_raw_taps[i] = nullptr; }
            graph_greedy_no_taps_state[i] = 0;
            graph_greedy_taps_state[i] = 0;
            graph_greedy_tree_taps_state[i] = 0;
            graph_raw_tree_taps_state[i] = 0;
            graph_raw_no_taps_state[i] = 0;
            graph_raw_taps_state[i] = 0;
        }
        for (int i = 0; i < kBatchBucketCount; ++i) {
            if (graph_batch_greedy[i]) { cudaGraphExecDestroy(graph_batch_greedy[i]); graph_batch_greedy[i] = nullptr; }
            if (graph_batch_raw[i])    { cudaGraphExecDestroy(graph_batch_raw[i]);    graph_batch_raw[i] = nullptr; }
            graph_batch_greedy_state[i] = 0;
            graph_batch_raw_state[i] = 0;
        }
    }

    void evict_all_repacked() {
        if (repacked_entries.empty()) return;
        for (auto& e : repacked_entries) {
            if (e.mat && e.mat->d_repack) {
                cudaSetDevice(e.dev);
                cudaFree(e.mat->d_repack);
                if (ws[e.dev].alloc_bytes >= e.bytes) ws[e.dev].alloc_bytes -= e.bytes;
                else ws[e.dev].alloc_bytes = 0;
                e.mat->d_repack = nullptr;
                e.mat->repack_bytes = 0;
                e.mat->repack_mode = r4::R4_NONE;
                if (e.mat->sm86_tiled_kind == tiled86::kR4) e.mat->sm86_tiled_kind = tiled86::kNone;
            }
        }
        repacked_entries.clear();
        for (int d = 0; d < model.num_gpus; ++d) {
            rt_info.vram_bytes[d] = model.vram_bytes[d] + ws[d].alloc_bytes;
        }
        cudaSetDevice(0);
    }

    size_t evict_repacked_for_bytes(int dev, size_t need_bytes) {
        if (is_lane || options.lanes > 1) return 0;   // other lanes read these weights
        if (repacked_entries.empty() || need_bytes == 0) return 0;
        size_t freed = 0;
        int evicted = 0;
        // Evict lowest-priority shadow tiles first (repacked_entries is sorted highest->lowest priority).
        for (int i = static_cast<int>(repacked_entries.size()) - 1; i >= 0 && freed < need_bytes; --i) {
            auto& e = repacked_entries[static_cast<size_t>(i)];
            if (e.dev != dev || !e.mat || !e.mat->d_repack) continue;
            if (evicted == 0) {
                invalidate_target_cuda_graphs();
            }
            cudaSetDevice(dev);
            cudaFree(e.mat->d_repack);
            e.mat->d_repack = nullptr;
            e.mat->repack_bytes = 0;
            e.mat->repack_mode = r4::R4_NONE;
            if (e.mat->sm86_tiled_kind == tiled86::kR4) e.mat->sm86_tiled_kind = tiled86::kNone;
            if (ws[dev].alloc_bytes >= e.bytes) ws[dev].alloc_bytes -= e.bytes;
            else ws[dev].alloc_bytes = 0;
            freed += e.bytes;
            ++evicted;
            repacked_entries.erase(repacked_entries.begin() + i);
        }
        if (evicted > 0) {
            rt_info.vram_bytes[dev] = model.vram_bytes[dev] + ws[dev].alloc_bytes;
            std::fprintf(stderr, "[glimmer] iq_repack evicted %d shadow matrices (%.1f MiB freed on dev %d for KV growth)\n",
                         evicted, static_cast<double>(freed) / (1024.0 * 1024.0), dev);
            cudaSetDevice(0);
        }
        return freed;
    }

    static inline const void* r4_tiled_ptr(const GpuMatrix& m) noexcept {
        if (m.sm86_tiled_kind != tiled86::kR4 || m.repack_mode < 0) return nullptr;
        return m.d_repack ? m.d_repack : m.d_ptr;
    }

    static inline bool d_ptr_is_tiled(const GpuMatrix& m) noexcept {
        return tiled_ext::is_any_inplace_tiled(m.sm86_tiled_kind) ||
               (m.sm86_tiled_kind == tiled86::kR4 && m.d_repack == nullptr);
    }

    void repack_model_iq_headroom(GlimmerArchClass arch) {
        if (flags.disable_iq_repack) return;
        // Per-architecture separation:
        // - GB10 (273 GB/s LPDDR5X UMA) is strictly DRAM-bandwidth-bound so compact 2.1-2.5 bpw IQ* beats 4.5 bpw R4 by +38%.
        // - Volta (sm_70) lacks INT8 Tensor Cores so compact IQ* beats 4.5 bpw R4 DP4A/FP16-dequant.
        if (arch == GlimmerArchClass::Gb10 || arch == GlimmerArchClass::Volta) return;
        if (disable_tc16 && ws[0].sm_major >= 8) return;
        const double t0 = now_sec();

        struct Cand {
            GpuMatrix* mat = nullptr;
            int dev = 0;
            int layer = 0;
            int role_order = 0; // 0=ffn_gate, 1=ffn_up, 2=ffn_down, 3=wq, 4=wgate, 5=wo, 6=wk/wv/wkv
            int priority = 0;
            size_t rbytes = 0;
            int mode = r4::R4_NONE;
        };
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(model.layers.size()) * 9u);

        auto add_cand = [&](GpuMatrix& m, int layer, int role_order, int role_bonus) {
            if (!m.d_ptr || !m.owns_mem || m.packed || m.d_repack != nullptr || d_ptr_is_tiled(m)) return;
            const int mode = r4::repack_mode_for_qtype(m.qtype);
            if (mode < 0) return;
            // On SM80+, IQ3_S (3.44 bpw) and IQ3_XXS (3.06 bpw) already saturate native TC kernels (511-692 GB/s);
            // repacking only ultra-low-bit IQ1_M/IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S yields +25%..+81% wins and saves 2.5-4 GiB VRAM.
            if (ws[0].sm_major >= 8 && !(ws[0].sm_major == 8 && ws[0].sm_minor == 6) && (mode == r4::R4_IQ3S_32 || mode == r4::R4_IQ3XXS_32)) return;
            if (m.n_in <= 0 || m.n_out <= 0 || (m.n_in & 255) != 0) return;
            const size_t rb = r4::repack_r4_bytes(m.n_in, m.n_out);
            if (rb == 0) return;
            const int prio = r4::repack_priority_for_qtype(m.qtype) + role_bonus;
            cands.push_back(Cand{&m, m.device, layer, role_order, prio, rb, mode});
        };

        for (int l = 0; l < static_cast<int>(model.layers.size()); ++l) {
            auto& lw = model.layers[static_cast<size_t>(l)];
            add_cand(lw.wffn_gate, l, 0, 40);
            add_cand(lw.wffn_up,   l, 1, 40);
            add_cand(lw.wffn_down, l, 2, 30);
            add_cand(lw.wq,        l, 3, 20);
            add_cand(lw.wgate,     l, 4, 20);
            add_cand(lw.wo,        l, 5, 10);
            add_cand(lw.wkv,       l, 6, 5);
            add_cand(lw.wk,        l, 6, 5);
            add_cand(lw.wv,        l, 6, 5);
        }
        for (int l = 0; l < static_cast<int>(model.tp_peer_layers.size()); ++l) {
            auto& lw = model.tp_peer_layers[static_cast<size_t>(l)];
            add_cand(lw.wffn_gate, l, 0, 40);
            add_cand(lw.wffn_up,   l, 1, 40);
            add_cand(lw.wffn_down, l, 2, 30);
            add_cand(lw.wq,        l, 3, 20);
            add_cand(lw.wgate,     l, 4, 20);
            add_cand(lw.wo,        l, 5, 10);
            add_cand(lw.wkv,       l, 6, 5);
            add_cand(lw.wk,        l, 6, 5);
            add_cand(lw.wv,        l, 6, 5);
        }
        if (cands.empty()) return;

        // Priority order: highest qtype+role priority first, keeping (ffn_gate, ffn_up) of the same layer paired.
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.priority != b.priority) return a.priority > b.priority;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.role_order < b.role_order;
        });

        size_t budget[kMaxGpus] = {};
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
#ifdef _WIN32
            // Keep enough Windows WDDM headroom for DWM, cuBLASLt prefill caches, and cond_loop graph upload
            // so VidMm does not page allocations out on 16 GB discrete GPUs.
            const size_t cond_extra = (model.num_gpus == 1 && model.df_cfg.enabled) ? (384ull << 20) : 0u;
            size_t reserve = std::max<size_t>(2048ull << 20, total_b / 8u) + cond_extra;
#else
            size_t reserve = (arch == GlimmerArchClass::Gb10)
                                 ? std::max<size_t>(4096ull << 20, total_b / 10u)
                                 : std::max<size_t>(768ull << 20, total_b / 25u);
#endif
            if (options.vram_reserve_mib > 0) {
                reserve = std::max<size_t>(reserve, static_cast<size_t>(options.vram_reserve_mib) * kMiB);
            }
            budget[d] = (free_b > reserve) ? (free_b - reserve) : 0u;
        }

        const bool want_r4_tiled = !flags.disable_sm86_tiled;
        void* d_r4_tmp[kMaxGpus] = {};
        size_t tmp_cap[kMaxGpus] = {};
        if (want_r4_tiled) {
            for (const auto& c : cands) {
                const auto& wd = ws[c.dev];
                const bool r4t_arch = (wd.sm_major == 12 && wd.sm_minor == 0) ||
                                      (wd.sm_major == 8 && (wd.sm_minor == 9 || wd.sm_minor == 6 || wd.sm_minor == 0));
                if (r4t_arch && (c.mat->n_out & 15) == 0) {
                    if (c.rbytes > tmp_cap[c.dev]) tmp_cap[c.dev] = c.rbytes;
                }
            }
            for (int d = 0; d < model.num_gpus; ++d) {
                if (tmp_cap[d] > 0) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    if (cudaMalloc(&d_r4_tmp[d], tmp_cap[d]) != cudaSuccess) {
                        (void)cudaGetLastError();
                        d_r4_tmp[d] = nullptr;
                    }
                }
            }
        }

        int repacked_cnt = 0;
        int repacked_r4t_shadow = 0;
        int repacked_r4t_inplace = 0;
        size_t total_rbytes = 0;
        size_t inplace_net_bytes = 0;

        // Pass 1 (sm_86 ONLY): replace IQ3_S / IQ3_XXS in-place with permanent R4TiledChunk.
        // On sm_120/sm_89, IQ3_S/IQ3_XXS use zero-VRAM (+0.0 MiB) in-place IQ3STiledChunk/IQ3XXSTiledChunk instead.
        for (const auto& c : cands) {
            const bool is_sm86 = (ws[c.dev].sm_major == 8 && ws[c.dev].sm_minor == 6);
            const bool use_r4t = (is_sm86 && d_r4_tmp[c.dev] != nullptr && (c.mat->n_out & 15) == 0 && c.rbytes <= tmp_cap[c.dev]);
            if (!use_r4t || !c.mat->owns_mem) continue;
            if (c.mode != r4::R4_IQ3S_32 && c.mode != r4::R4_IQ3XXS_32) continue;
            const size_t alloc_b = static_cast<size_t>(c.mat->n_out >> 4) *
                                   static_cast<size_t>(c.mat->n_in >> 8) * sizeof(tiled86::R4TiledChunk);
            const size_t raw_b = c.mat->bytes;
            const size_t net_b = (alloc_b > raw_b) ? (alloc_b - raw_b) : 0u;
            if (net_b > budget[c.dev]) continue;
            GLIMMER_CUDA_CHECK(cudaSetDevice(c.dev));
            void* d_r4 = nullptr;
            const cudaError_t err = cudaMalloc(&d_r4, alloc_b);
            if (err != cudaSuccess || d_r4 == nullptr) {
                (void)cudaGetLastError();
                continue;
            }
            const bool ok = r4::launch_repack_iq_to_r4(c.mat->qtype, c.mat->d_ptr, d_r4_tmp[c.dev],
                                                       c.mat->n_in, c.mat->n_out, ws[c.dev].stream) &&
                            tiled86::launch_repack_r4_to_r4tiled(d_r4_tmp[c.dev], d_r4,
                                                                 c.mat->n_in, c.mat->n_out, ws[c.dev].stream);
            if (!ok) {
                (void)cudaGetLastError();
                cudaFree(d_r4);
                continue;
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[c.dev].stream));
            cudaFree(c.mat->d_ptr);
            c.mat->d_ptr = d_r4;
            c.mat->d_repack = nullptr;
            c.mat->repack_bytes = 0;
            c.mat->repack_mode = c.mode;
            c.mat->sm86_tiled_kind = tiled86::kR4;
            c.mat->bytes = alloc_b;
            if (alloc_b >= raw_b) model.vram_bytes[c.dev] += (alloc_b - raw_b);
            else if (model.vram_bytes[c.dev] >= (raw_b - alloc_b)) model.vram_bytes[c.dev] -= (raw_b - alloc_b);
            budget[c.dev] -= net_b;
            inplace_net_bytes += net_b;
            ++repacked_r4t_inplace;
            ++repacked_cnt;
        }

        // Pass 2: evictable shadow R4 (R4TiledChunk on sm_86, row-major R4 on other arches) for remaining IQ* (IQ1/IQ2)
        for (const auto& c : cands) {
            if (c.mat->sm86_tiled_kind == tiled86::kR4 || c.mat->d_repack != nullptr) continue;
            const bool use_r4t = (d_r4_tmp[c.dev] != nullptr && (c.mat->n_out & 15) == 0 && c.rbytes <= tmp_cap[c.dev]);
            const size_t alloc_b = use_r4t
                ? (static_cast<size_t>(c.mat->n_out >> 4) * static_cast<size_t>(c.mat->n_in >> 8) * sizeof(tiled86::R4TiledChunk))
                : c.rbytes;
            if (alloc_b > budget[c.dev]) continue;
            GLIMMER_CUDA_CHECK(cudaSetDevice(c.dev));
            void* d_r4 = nullptr;
            const cudaError_t err = cudaMalloc(&d_r4, alloc_b);
            if (err != cudaSuccess || d_r4 == nullptr) {
                (void)cudaGetLastError();
                budget[c.dev] = 0;
                continue;
            }
            bool ok = false;
            if (use_r4t) {
                ok = r4::launch_repack_iq_to_r4(c.mat->qtype, c.mat->d_ptr, d_r4_tmp[c.dev],
                                                c.mat->n_in, c.mat->n_out, ws[c.dev].stream) &&
                     tiled86::launch_repack_r4_to_r4tiled(d_r4_tmp[c.dev], d_r4,
                                                          c.mat->n_in, c.mat->n_out, ws[c.dev].stream);
            } else {
                ok = r4::launch_repack_iq_to_r4(c.mat->qtype, c.mat->d_ptr, d_r4,
                                                c.mat->n_in, c.mat->n_out, ws[c.dev].stream);
            }
            if (!ok) {
                (void)cudaGetLastError();
                cudaFree(d_r4);
                continue;
            }
            c.mat->d_repack = d_r4;
            c.mat->repack_bytes = alloc_b;
            c.mat->repack_mode = c.mode;
            if (use_r4t) {
                c.mat->sm86_tiled_kind = tiled86::kR4;
                ++repacked_r4t_shadow;
            }
            budget[c.dev] -= alloc_b;
            ws[c.dev].alloc_bytes += alloc_b;
            total_rbytes += alloc_b;
            ++repacked_cnt;
            repacked_entries.push_back(RepackedEntry{c.mat, c.dev, c.priority, alloc_b});
        }

        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[d].stream));
            if (d_r4_tmp[d]) cudaFree(d_r4_tmp[d]);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (repacked_r4t_inplace > 0 || repacked_r4t_shadow > 0) {
            std::fprintf(stderr,
                         "[glimmer] sm86_r4_tiled: %d/%zu IQ* (%d in-place +%.2f GiB net, %d shadow %.2f GiB evictable)\n",
                         repacked_r4t_inplace + repacked_r4t_shadow, cands.size(),
                         repacked_r4t_inplace, static_cast<double>(inplace_net_bytes) / (1024.0 * 1024.0 * 1024.0),
                         repacked_r4t_shadow, static_cast<double>(total_rbytes) / (1024.0 * 1024.0 * 1024.0));
        }

        if (repacked_cnt > 0) {
            std::fprintf(stderr,
                         "[glimmer] iq_repack: %d/%zu IQ* matrices -> R4 TC tiles (%.2f GiB headroom shadow, %.1f ms)\n",
                         repacked_cnt, cands.size(),
                         static_cast<double>(total_rbytes) / (1024.0 * 1024.0 * 1024.0),
                         (now_sec() - t0) * 1000.0);
        }
    }

    // ---- Unified Cleanroom Matrix Projection (Float / Q8_1 GEMV / Wide TC16 / 32 MiB Tiled TC Prefill) ----

    void maybe_apply_nvfp4_scale(DeviceWorkspace& w, const GpuMatrix& mat, float* y_f32, int T) {
        if (mat.qtype == 40 && mat.nvfp4_scale != 1.0f) {
            const int64_t total = static_cast<int64_t>(T) * static_cast<int64_t>(mat.n_out);
            const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
            k_scale_f32<<<blocks, 256, 0, w.stream>>>(y_f32, total, mat.nvfp4_scale);
        }
    }

    void project(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                 int T, bool reuse_q8_1 = false, bool is_batched_decode = false) {
        const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 &&
                               prof_op_cat >= 0 && prof_op_cat < 8 && T == prof_op_t_filter;
        if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
        project_inner(w, mat, x_f32, y_f32, T, reuse_q8_1, is_batched_decode);
        if (time_this) {
            cudaEventRecord(ev_op1.get(), w.stream);
            cudaEventSynchronize(ev_op1.get());
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
            op_stats[prof_op_cat].ms += ms;
            op_stats[prof_op_cat].calls += 1;
            op_stats[prof_op_cat].bytes += static_cast<double>(mat.bytes);
            if (mat.qtype >= 0 && mat.qtype < 64 && prof_op_cat != 7) {
                qtype_stats[mat.qtype].ms += ms;
                qtype_stats[mat.qtype].calls += 1;
                qtype_stats[mat.qtype].bytes += static_cast<double>(mat.bytes);
            }
        }
    }

    void project_inner(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                       int T, bool reuse_q8_1 = false, bool is_batched_decode = false) {
        if (!reuse_q8_1) {
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
        }
        const int K = mat.n_in;
        const int N = mat.n_out;
        const int qt = mat.qtype;

        // 0-sm120. Blackwell Wave-2 (sm_120a ONLY) A/B-gated decode (M=1,4,8) & TMA quantized prefill (M>=64).
        // Never override tiled or R4-repacked matrices with raw sm120_w2 kernels.
        if (w.sm120_w2.available() && !mat.packed && !mat.nvfp4_prepacked &&
            mat.nvfp4_scale == 1.0f && !d_ptr_is_tiled(mat) && (r4_tiled_ptr(mat) == nullptr)) {
            const bool use_pdl = pdl::is_enabled();
            if ((T == 1 || T == 4 || T == 8) &&
                w.sm120_w2.supports_decode(qt, T, N, K, mat.d_ptr) &&
                w.sm120_w2.launch_decode(qt, mat.d_ptr, x_f32, y_f32, T, N, K, reuse_q8_1, w.stream, use_pdl)) {
                return;
            }
            if (T >= 64 &&
                w.sm120_w2.supports_prefill(qt, T, N, K, mat.d_ptr) &&
                w.sm120_w2.launch_prefill(qt, mat.d_ptr, x_f32, y_f32, T, N, K, reuse_q8_1, w.stream, use_pdl)) {
                return;
            }
        }

        // 0. Volta (sm_70) 16-row tiled Q4_K / low-bit fast paths (credit: @merbanan, @cobra91).
        if (mat.packed) {
            const void* wp[1] = { mat.d_ptr };
            float* ys[1] = { y_f32 };
            const int ns[1] = { N };
            if (T > kMaxDraft && T <= 256 && mat.packed_q4k()) {
                if (w.x_f16_fmt != ActBufFormat::Fp16Perm) {
                    v70::to_f16_perm(x_f32, w.x_f16, T * K, w.stream);
                    w.x_f16_fmt = ActBufFormat::Fp16Perm;
                    w.q8_1_valid = false;
                }
                v70::q4k_wide(1, wp, ys, ns, w.x_f16, K, T, w.stream, volta_target_blocks, w.dev);
                return;
            }
            if (T == 1 && mat.packed_q4k()) {
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                v70::q4k_vec(1, wp, ys, ns, w.q8_1, K, w.stream);
                return;
            }
            if (T <= kMaxDraft) {
                if (w.x_f16_fmt != ActBufFormat::Fp16Perm) {
                    v70::to_f16_perm(x_f32, w.x_f16, T * K, w.stream);
                    w.x_f16_fmt = ActBufFormat::Fp16Perm;
                    w.q8_1_valid = false;
                }
                if (mat.packed_q4k()) {
                    v70::q4k_block(1, wp, ys, ns, w.x_f16, K, T, w.stream, volta_target_blocks, w.dev);
                } else {
                    tiles70::block(static_cast<tiles70::Kind>(mat.tiles_kind), 1, wp, ys, ns,
                                   w.x_f16, K, T, w.stream, volta_target_blocks, volta_tiles70_warps, w.dev);
                }
                return;
            }
            // 16-row-aligned N-tiled double-buffered dequantization into w.tile_deq_buf (no full I*H allocation).
            if (w.x_f16_fmt != ActBufFormat::Fp16) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                w.x_f16_fmt = ActBufFormat::Fp16;
                w.q8_1_valid = false;
            }
            int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__half)) /
                                                 static_cast<size_t>(K));
            max_tile_rows &= ~15;
            if (max_tile_rows < 16) {
                throw std::runtime_error("Volta packed weights: tile dequant pool too small for K=" +
                                         std::to_string(K));
            }
            const bool q4k = mat.packed_q4k();
            const float alpha = q4k ? 1.0f : (1.0f / tiles70::kDequantScale);
            const float beta = 0.0f;
            for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                const int tile_n = std::min(max_tile_rows, N - row0);
                auto* panel = reinterpret_cast<__half*>(
                    w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
                if (q4k) {
                    v70::q4k_dequant_f16(mat.d_ptr, panel, K, N, w.stream, row0, tile_n);
                } else {
                    tiles70::dequant_f16(static_cast<tiles70::Kind>(mat.tiles_kind), mat.d_ptr, panel,
                                         K, N, w.stream, row0, tile_n, w.dev);
                }
                const auto st = cublasGemmEx(
                    w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tile_n, T, K, &alpha,
                    panel, CUDA_R_16F, K,
                    w.x_f16, CUDA_R_16F, K,
                    &beta, y_f32 + row0, CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    throw CudaError("Volta packed cublasGemmEx failed status=" + std::to_string(int(st)));
                }
            }
            return;
        }

        // 1. Float matrices: F32 (0), F16 (1), BF16 (30) — with safe pre-SM80 tiled widening for BF16!
        if (is_float_qtype(qt)) {
            const float alpha = 1.0f;
            const float beta = 0.0f;

            // Turing sm_75 BF16 weights: pure-kernel FP16 TC GEMM for T<=32 (avoids cuBLAS nodes blocking cond_loop).
            if (qt == 30 && w.sm_major == 7 && w.sm_minor >= 5 && T >= 1 && T <= 32 && K >= 1024 &&
                tc16::launch_bf16_tc_wide(mat.d_ptr, x_f32, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                          K, N, T, w.sm_major, w.sm_count, w.stream)) {
                return;
            }
            // Pre-SM80 BF16 weights: widen in 16 MiB tiles to FP32 (T==1) or FP16 (T>1) instead of CUDA_R_16BF!
            if (qt == 30 && w.sm_major < 8) {
                const auto* src_bf16 = static_cast<const uint16_t*>(mat.d_ptr);
                if (T == 1) {
                    int max_rows = static_cast<int>((DeviceWorkspace::kTileDeqPanelBytes / sizeof(float)) /
                                                    static_cast<size_t>(K));
                    if (max_rows >= 16) max_rows &= ~15;
                    if (max_rows < 1) throw std::runtime_error("BF16 F32 tile buffer too small for K=" + std::to_string(K));
                    for (int row0 = 0, ti = 0; row0 < N; row0 += max_rows, ++ti) {
                        const int tile_n = std::min(max_rows, N - row0);
                        auto* panel = reinterpret_cast<float*>(
                            w.tile_deq_buf + static_cast<size_t>(ti & 1) * DeviceWorkspace::kTileDeqPanelBytes);
                        glimmer_widen_bf16_tile_f32(
                            src_bf16 + static_cast<size_t>(row0) * static_cast<size_t>(K),
                            panel, static_cast<int64_t>(tile_n) * static_cast<int64_t>(K), w.stream);
                        const auto st = cublasGemmEx(
                            w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            tile_n, 1, K, &alpha,
                            panel, CUDA_R_32F, K,
                            x_f32, CUDA_R_32F, K,
                            &beta, y_f32 + row0, CUDA_R_32F, N,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                        if (st != CUBLAS_STATUS_SUCCESS) {
                            throw CudaError("cublasGemmEx BF16->F32 pre-SM80 failed status=" + std::to_string(int(st)));
                        }
                    }
                    return;
                }
                if (w.x_f16_fmt != ActBufFormat::Fp16) {
                    kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                int max_rows = static_cast<int>((DeviceWorkspace::kTileDeqPanelBytes / sizeof(__half)) /
                                                static_cast<size_t>(K));
                if (max_rows >= 16) max_rows &= ~15;
                if (max_rows < 1) throw std::runtime_error("BF16 F16 tile buffer too small for K=" + std::to_string(K));
                for (int row0 = 0, ti = 0; row0 < N; row0 += max_rows, ++ti) {
                    const int tile_n = std::min(max_rows, N - row0);
                    auto* panel = reinterpret_cast<__half*>(
                        w.tile_deq_buf + static_cast<size_t>(ti & 1) * DeviceWorkspace::kTileDeqPanelBytes);
                    glimmer_widen_bf16_tile_f16(
                        src_bf16 + static_cast<size_t>(row0) * static_cast<size_t>(K),
                        panel, static_cast<int64_t>(tile_n) * static_cast<int64_t>(K), w.stream);
                    const auto st = cublasGemmEx(
                        w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        tile_n, T, K, &alpha,
                        panel, CUDA_R_16F, K,
                        w.x_f16, CUDA_R_16F, K,
                        &beta, y_f32 + row0, CUDA_R_32F, N,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        throw CudaError("cublasGemmEx BF16->F16 pre-SM80 failed status=" + std::to_string(int(st)));
                    }
                }
                return;
            }

            const void* b_ptr = x_f32;
            const cudaDataType_t dt_a = qtype_to_cuda_dtype(qt);
            cudaDataType_t dt_b = CUDA_R_32F;
            if (qt == 1) {
                if (w.x_f16_fmt != ActBufFormat::Fp16) {
                    kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                    w.x_f16_fmt = ActBufFormat::Fp16;
                    w.q8_1_valid = false;
                }
                b_ptr = w.x_f16;
                dt_b = CUDA_R_16F;
            } else if (qt == 30) {
                if (w.sm_major >= 8 && T >= 1 && T <= 32 && K >= 1024 &&
                    tc16::launch_bf16_tc_wide(mat.d_ptr, x_f32, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                              K, N, T, w.sm_major, w.sm_count, w.stream)) {
                    return;
                }
                if (w.x_f16_fmt != ActBufFormat::Bf16) {
                    kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(
                        x_f32, reinterpret_cast<__nv_bfloat16*>(w.x_f16), T * K);
                    w.x_f16_fmt = ActBufFormat::Bf16;
                    w.q8_1_valid = false;
                }
                b_ptr = w.x_f16;
                dt_b = CUDA_R_16BF;
            }
            const auto st = cublasGemmEx(
                w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, T, K, &alpha,
                mat.d_ptr, dt_a, K,
                b_ptr, dt_b, K,
                &beta, y_f32, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw CudaError("cublasGemmEx failed status=" + std::to_string(int(st)) +
                                " qtype=" + std::to_string(qt) +
                                " N=" + std::to_string(N) + " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }

        // 2a-lt. Blackwell Native NVFP4 (zero-repack prepacked path for qtype=40; tiled path for other <=4.5 bpw).
        if (mat.nvfp4_prepacked) {
            const int nvfp4_max_t = nvfp4_fast_max_t(w);
            const bool fast_small_t = (T >= 4 && T <= nvfp4_max_t && use_nvfp4_fast(w));
            if (T <= 3 || (!fast_small_t && T <= 7)) {
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!nvfp4lt::launch_gemv_prepacked_q8_1(
                        mat.d_nvfp4_fp4, mat.d_nvfp4_sf, mat.nvfp4_kb16_pad,
                        w.q8_1, y_f32, K, N, T, mat.nvfp4_scale, w.stream)) {
                    throw std::runtime_error("nvfp4lt::launch_gemv_prepacked_q8_1 failed K=" +
                                             std::to_string(K) + " N=" + std::to_string(N) +
                                             " T=" + std::to_string(T));
                }
                return;
            }
            if (fast_small_t) {
                auto* act48 = reinterpret_cast<uint8_t*>(w.x_f16);
                bool q_ok = true;
                if (w.x_f16_fmt != ActBufFormat::NvFp4Act48) {
                    q_ok = nvfp4fast::quant_f32_to_act48(x_f32, T, K, act48, w.stream);
                    if (q_ok) {
                        w.x_f16_fmt = ActBufFormat::NvFp4Act48;
                        w.q8_1_valid = false;
                    }
                }
                if (q_ok && nvfp4fast::launch_nvfp4_tc_small_t(
                                mat.d_nvfp4_fp4, mat.d_nvfp4_sf, mat.nvfp4_kb16_pad, mat.nvfp4_scale,
                                act48, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                K, N, T, w.sm_count, w.stream)) {
                    ++dispatch_cnt.nvfp4_tc;
                    return;
                }
            }
            auto* a_nvfp4 = reinterpret_cast<uint8_t*>(w.x_f16);
            bool q_ok = true;
            if (w.x_f16_fmt != ActBufFormat::NvFp4Lt) {
                const bool use_dyn = (x_f32 != w.x_norm);
                q_ok = nvfp4lt::quant_f32_to_nvfp4_lt(
                    x_f32, T, K, a_nvfp4, w.mxfp8_act_sf, w.stream,
                    use_dyn ? w.d_amax_u32 : nullptr,
                    use_dyn ? w.d_act_scale : nullptr);
                if (q_ok) {
                    w.x_f16_fmt = ActBufFormat::NvFp4Lt;
                    w.nvfp4_act_has_dyn_scale = use_dyn;
                    w.q8_1_valid = false;
                }
            }
            if (!q_ok || !nvfp4lt::run_prepacked_gemm(
                             w.nvfp4_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                             mat.d_nvfp4_fp4, mat.d_nvfp4_sf, mat.nvfp4_kb16_pad, mat.nvfp4_scale,
                             a_nvfp4, w.mxfp8_act_sf, y_f32, T, N, K,
                             w.tile_deq_buf, w.tile_deq_pool_bytes, w.stream,
                             w.nvfp4_act_has_dyn_scale ? w.d_act_scale : nullptr)) {
                throw std::runtime_error("nvfp4lt::run_prepacked_gemm failed K=" +
                                         std::to_string(K) + " N=" + std::to_string(N) +
                                         " T=" + std::to_string(T));
            }
            return;
        }
        if (will_use_nvfp4_lt(w, mat, T, is_batched_decode)) {
            auto* a_nvfp4 = reinterpret_cast<uint8_t*>(w.x_f16);
            bool q_ok = true;
            if (w.x_f16_fmt != ActBufFormat::NvFp4Lt) {
                const bool use_dyn = (x_f32 != w.x_norm);
                q_ok = nvfp4lt::quant_f32_to_nvfp4_lt(
                    x_f32, T, K, a_nvfp4, w.mxfp8_act_sf, w.stream,
                    use_dyn ? w.d_amax_u32 : nullptr,
                    use_dyn ? w.d_act_scale : nullptr);
                if (q_ok) {
                    w.x_f16_fmt = ActBufFormat::NvFp4Lt;
                    w.nvfp4_act_has_dyn_scale = use_dyn;
                    w.q8_1_valid = false;
                }
            }
            if (q_ok && tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)) {
                if (tiled_pf::run_tiled_nvfp4_gemm(
                        w.nvfp4_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                        mat.sm86_tiled_kind, mat.d_ptr, a_nvfp4, w.mxfp8_act_sf,
                        y_f32, T, N, K, w.tile_deq_buf, w.tile_deq_panel_bytes,
                        w.stream, w.nvfp4_act_has_dyn_scale ? w.d_act_scale : nullptr,
                        w.tile_deq_pool_bytes)) {
                    ++dispatch_cnt.tiled_pf;
                    return;
                }
            }
            const float nvfp4_s = (qt == 40) ? mat.nvfp4_scale : 1.0f;
            if (q_ok && !d_ptr_is_tiled(mat) && nvfp4lt::run_tiled_gemm(
                            w.nvfp4_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                            qt, mat.d_ptr, nvfp4_s, a_nvfp4, w.mxfp8_act_sf,
                            y_f32, T, N, K, w.tile_deq_buf, w.tile_deq_panel_bytes,
                            w.stream, w.nvfp4_act_has_dyn_scale ? w.d_act_scale : nullptr,
                            w.tile_deq_pool_bytes)) {
                return;
            }
        }

        // 2a-mx. Blackwell cuBLASLt MXFP8 (743 TFLOPS prefill, 1,505 GB/s C32, 1,473 GB/s C64, single-shot full-matrix!).
        if (will_use_mxfp8_lt(w, mat, T, is_batched_decode)) {
            auto* a_mxfp8 = reinterpret_cast<uint8_t*>(w.x_f16);
            if (w.x_f16_fmt != ActBufFormat::MxFp8) {
                mxfp8::quant_f32_to_mxfp8(x_f32, T, K, a_mxfp8, w.mxfp8_act_sf, w.stream);
                w.x_f16_fmt = ActBufFormat::MxFp8;
                w.q8_1_valid = false;
            }
            if (tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)) {
                if (tiled_pf::run_tiled_mxfp8_gemm(
                        w.mxfp8_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                        mat.sm86_tiled_kind, mat.d_ptr, a_mxfp8, w.mxfp8_act_sf,
                        y_f32, T, N, K, w.tile_deq_buf, w.tile_deq_panel_bytes,
                        w.stream, w.tile_deq_pool_bytes)) {
                    ++dispatch_cnt.tiled_pf;
                    return;
                }
            }
            const float nvfp4_s = (qt == 40) ? mat.nvfp4_scale : 1.0f;
            if (!d_ptr_is_tiled(mat) && mxfp8::run_tiled_gemm(
                    w.mxfp8_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                    qt, mat.d_ptr, nvfp4_s, a_mxfp8, w.mxfp8_act_sf,
                    y_f32, T, N, K, w.tile_deq_buf, w.tile_deq_panel_bytes,
                    w.stream, w.tile_deq_pool_bytes)) {
                return;
            }
        }

        // 2a. Legacy custom Blackwell mxf4nvf4 fallback for NVFP4 (qt == 40) if cuBLASLt NVFP4 unavailable.
        if (will_use_fp4_tc(w, mat, T)) {
            auto* fp4_act = reinterpret_cast<uint8_t*>(w.x_f16);
            bool q_ok = true;
            if (w.x_f16_fmt != ActBufFormat::NvFp4) {
                q_ok = fp4tc::quant_f32_to_nvfp4(x_f32, fp4_act, T, K, w.stream);
                if (q_ok) {
                    w.x_f16_fmt = ActBufFormat::NvFp4;
                    w.q8_1_valid = false;
                }
            }
            if (q_ok && fp4tc::gemm_nvfp4(reinterpret_cast<const uint8_t*>(mat.d_ptr), fp4_act,
                                          y_f32, T, N, K, mat.nvfp4_scale, w.stream)) {
                return;
            }
        }

        // 2a-p61. Clean-room Pascal (sm_61/sm_60) 16-row/CTA double-buffered int4-SMEM DP4A GEMV/verify/short-prefill:
        //         - Q8_0, Q6_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS across T=1..95 (avoids full-weight DRAM dequant on short PP!).
        //         - Q4_K at T=1 via QFN zero-SMEM register-tiled DP4A (Q4_K T>=2 delegates cleanly to 2a-sm61 below!).
        if (pascal61::is_pascal(w.sm_major, w.sm_minor) && pascal61::pascal_dp4a_enabled() &&
            !d_ptr_is_tiled(mat) && !mat.packed && mat.nvfp4_scale == 1.0f &&
            ((qt == 12 && T == 1) || (pascal61::supports_wide_dp4a_qtype(qt) && T >= 1 && T <= 95))) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (pascal61::launch_pascal_dp4a_proj(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                ++dispatch_cnt.pascal_dp4a;
                return;
            }
        }

        // 2a-sm61. Opt-in cleanroom sm_61+ DP4A Q4_K x Q8_1 kernels (row-major only, skip tiled matrices).
        if (allow_sm61_dp4a(w) && !d_ptr_is_tiled(mat) && qt == 12 && (K & 255) == 0 &&
            (reinterpret_cast<std::uintptr_t>(mat.d_ptr) & 15u) == 0u && T >= 2) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (T <= 16) {
                if (dp4a_sm61::launch_dp4a_t16_q4k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    return;
                }
            } else {
                if (dp4a_sm61::launch_dp4a_prefill_q4k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
        }

        // 2b. Quantized decode T = 1..3 (all 22 quantized formats via direct Q8_1 DP4A GEMV,
        //     or single-table e2m1x16_bf16x2_scaled NVFP4 decode on Ada sm_89!).
        if (T <= 3) {
            if (qt == 40 && ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor) && (K & 63) == 0) {
                auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
                if (w.x_f16_fmt != ActBufFormat::Bf16) {
                    kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, x_bf16, T * K);
                    w.x_f16_fmt = ActBufFormat::Bf16;
                    w.q8_1_valid = false;
                }
                if (ada_sm89::launch_ada_nvfp4_gemv(
                        mat.d_ptr, x_bf16, y_f32, K, N, T, mat.nvfp4_scale, w.stream)) {
                    return;
                }
            }
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (w.sm_major < 7 || (w.sm_major == 7 && w.sm_minor < 5)) {
                if (mat.d_repack != nullptr && mat.repack_mode >= 0 &&
                    r4::launch_r4_dp4a(mat.repack_mode, mat.d_repack, w.q8_1, y_f32, K, N, T, w.stream)) {
                    return;
                }
            }
            if (tiled86::is_inplace_tiled(mat.sm86_tiled_kind)) {
                if (!tiled86::launch_tiled_gemv(mat.sm86_tiled_kind, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    throw std::runtime_error("tiled86::launch_tiled_gemv failed kind=" + std::to_string(mat.sm86_tiled_kind));
                }
                ++dispatch_cnt.tiled_gemv;
                return;
            }
            if (tiled_ext::is_ext_inplace_tiled(mat.sm86_tiled_kind)) {
                if (!tiled_ext::launch_ext_tiled_gemv(mat.sm86_tiled_kind, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    throw std::runtime_error("tiled_ext::launch_ext_tiled_gemv failed kind=" + std::to_string(mat.sm86_tiled_kind));
                }
                ++dispatch_cnt.tiled_gemv;
                return;
            }
            if (const void* rp = r4_tiled_ptr(mat); rp != nullptr &&
                (mat.d_repack == nullptr || mat.repack_mode == r4::R4_IQ3S_32 || mat.repack_mode == r4::R4_IQ3XXS_32) &&
                tiled86::launch_r4_tiled_gemv(mat.repack_mode, rp, w.q8_1, y_f32, K, N, T, w.stream)) {
                ++dispatch_cnt.tiled_gemv;
                return;
            }
            if (!glimmer_gemv_q8_1(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                throw std::runtime_error("glimmer_gemv_q8_1 failed for qtype=" + std::to_string(qt) +
                                         " K=" + std::to_string(K) + " N=" + std::to_string(N) + " T=" + std::to_string(T));
            }
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        // 3. Quantized verify (T = 4..16), Wide-32/64 suffix, and batched decode (T = 4..64):
        //    unified INT8 Tensor Core dispatch (keeps T <= 64 on tc16_wide unless NVFP4 already hit fp4tc).
        //    On Volta SM70 (no INT8 TC), route T >= 16 repacked R4 matrices straight to Section 4c FP16 Tensor Cores!
        const bool volta_r4_fp16_tc = (w.sm_major == 7 && w.sm_minor == 0 && T >= 16 &&
                                       mat.d_repack != nullptr && mat.repack_mode >= 0);
        if (!volta_r4_fp16_tc && (T <= 16 || (T <= 64 && (is_batched_decode || allow_tc16(w))))) {
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            // Volta (sm_70) exact int8/quant -> FP16 m8n8k4 Tensor Core verify (Q6_K, Q5_K, Q8_0, NVFP4, Q4_K).
            if (volta70::is_volta_sm70(w.sm_major, w.sm_minor) && T >= 4 && T <= 16 &&
                !d_ptr_is_tiled(mat) && volta70::supports_qtype(qt) &&
                volta70::launch_volta_i8h_m884(w.dev, qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, mat.nvfp4_scale, w.stream)) {
                ++dispatch_cnt.volta_i8h;
                return;
            }
            // Turing (sm_75) direct m8n8k16 INT8 Tensor Core verify for Q8_0 (8) and NVFP4 (40) (opt-in).
            if (allow_tc16(w) && turing75::is_turing_sm75(w.sm_major, w.sm_minor) &&
                turing75::imma_verify_enabled() &&
                T >= 4 && T <= 32 && (qt == 8 || qt == 40) && !d_ptr_is_tiled(mat) &&
                turing75::launch_turing_imma_verify(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, mat.nvfp4_scale, w.stream)) {
                ++dispatch_cnt.turing_imma;
                return;
            }
            if (allow_tc16(w)) {
                if (tiled86::is_inplace_tiled(mat.sm86_tiled_kind) &&
                    tiled86::launch_tiled_tc(mat.sm86_tiled_kind, mat.d_ptr, w.q8_1, y_f32,
                                             w.kv_part_o, w.kv_part_o_floats,
                                             K, N, T, w.stream)) {
                    ++dispatch_cnt.tiled_tc;
                    return;
                }
                if (tiled_ext::is_ext_inplace_tiled(mat.sm86_tiled_kind) &&
                    tiled_ext::launch_ext_tiled_tc(mat.sm86_tiled_kind, mat.d_ptr, w.q8_1, y_f32,
                                                   w.kv_part_o, w.kv_part_o_floats,
                                                   K, N, T, w.sm_count, w.stream)) {
                    ++dispatch_cnt.tiled_ext_tc;
                    return;
                }
                if (const void* rp = r4_tiled_ptr(mat); rp != nullptr &&
                    tiled86::launch_r4_tiled_tc(mat.repack_mode, rp, w.q8_1, y_f32,
                                                w.kv_part_o, w.kv_part_o_floats,
                                                K, N, T, w.stream)) {
                    ++dispatch_cnt.r4t_tc;
                    return;
                }
                if (mat.d_repack != nullptr && mat.repack_mode >= 0 &&
                    r4::launch_r4_tc(mat.repack_mode, mat.d_repack, w.q8_1, y_f32,
                                     w.kv_part_o, w.kv_part_o_floats, K, N, T,
                                     w.sm_major, w.sm_minor, w.sm_count, w.stream)) {
                    return;
                }
                if (!(use_q4k_group_repack && qt == 12) &&
                    w.sm_major == 8 && (w.sm_minor == 0 || w.sm_minor == 6) &&
                    amp86::launch_amp86_tc(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream, tc16_bm_mode)) {
                    return;
                }
                if (!(use_q4k_group_repack && qt == 12) &&
                    ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor)) {
                    if (qt == 8 && N <= 1024 && w.kv_part_o != nullptr &&
                        ada_sm89::launch_ada_tc_q8_0_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                                            K, N, T, w.stream)) {
                        return;
                    }
                    if (qt == 12 && N <= 8192 && w.kv_part_o != nullptr && tc16_bm_mode == 0 &&
                        ada_sm89::launch_ada_tc_q4k_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                                           K, N, T, w.stream)) {
                        return;
                    }
                    if (qt == 40 &&
                        ada_sm89::launch_ada_nvfp4_w4_tc_gemm(mat.d_ptr, w.q8_1, y_f32, K, N, T, mat.nvfp4_scale, w.stream)) {
                        return;
                    }
                    if (ada_sm89::launch_ada_tc_dispatch(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, tc16_bm_mode, w.stream)) {
                        maybe_apply_nvfp4_scale(w, mat, y_f32, T);
                        return;
                    }
                }
                if (qt == 12 && w.kv_part_o != nullptr && tc16_bm_mode == 0 &&
                    tc16::launch_tc16_q4k_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                                 K, N, T, w.stream, 0, 0, use_q4k_group_repack)) {
                    return;
                }
                if (qt == 8 && N <= 1024 && w.kv_part_o != nullptr &&
                    w.kv_part_o_floats >= static_cast<size_t>(13) * static_cast<size_t>(T) * static_cast<size_t>(N) &&
                    tc16::launch_tc16_q8_0_splitk(mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, K, N, T, w.stream)) {
                    return;
                }
                if (T <= 16 && w.kv_part_o != nullptr && tc16_bm_mode == 0 && w.sm_count >= 36 &&
                    tc16::launch_tc16_wide_splitk(qt, mat.d_ptr, w.q8_1, y_f32, w.kv_part_o, w.kv_part_o_floats,
                                                  K, N, T, w.sm_count, w.stream)) {
                    return;
                }
                const int eff_bm = (tc16_bm_mode != 0)
                                       ? tc16_bm_mode
                                       : ((w.sm_major == 8 && (w.sm_minor == 0 || w.sm_minor == 6) &&
                                           T <= 16 && N >= 4096 && N < 16384)
                                              ? 32
                                              : 0);
                if (use_q4k_group_repack && qt == 12 && w.sm_major >= 8 &&
                    tc16::launch_tc16_wide(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream, eff_bm, true)) {
                    return;
                }
                if (glimmer_tc16_dispatch(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, eff_bm, w.stream)) {
                    maybe_apply_nvfp4_scale(w, mat, y_f32, T);
                    return;
                }
            }
            if (mat.d_repack != nullptr && mat.repack_mode >= 0 &&
                r4::launch_r4_dp4a(mat.repack_mode, mat.d_repack, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (tiled86::is_inplace_tiled(mat.sm86_tiled_kind) &&
                tiled86::launch_tiled_gemv(mat.sm86_tiled_kind, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                ++dispatch_cnt.tiled_gemv;
                return;
            }
            if (tiled_ext::is_ext_inplace_tiled(mat.sm86_tiled_kind) &&
                tiled_ext::launch_ext_tiled_gemv(mat.sm86_tiled_kind, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                ++dispatch_cnt.tiled_gemv;
                return;
            }
            if (const void* rp = r4_tiled_ptr(mat); rp != nullptr &&
                tiled86::launch_r4_tiled_gemv(mat.repack_mode, rp, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (!glimmer_gemv_q8_1(qt, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                throw std::runtime_error("glimmer_gemv_q8_1 fallback failed for qtype=" + std::to_string(qt) +
                                         " K=" + std::to_string(K) + " N=" + std::to_string(N) + " T=" + std::to_string(T));
            }
            maybe_apply_nvfp4_scale(w, mat, y_f32, T);
            return;
        }

        // 4. Prefill T > 16: 32 MiB (2 x 16 MiB) Double-Buffered Tiled Tensor Core Unpack + GEMM!
        const float nvfp4_s = (qt == 40) ? mat.nvfp4_scale : 1.0f;

        // 4a. SM89 / SM90 / SM120 / SM121 FP8 Tensor Core tiled prefill.
        if (use_fp8_prefill && allow_fp8_tc(w) && (K & 15) == 0 && (N & 15) == 0) {
            // Blackwell SM120/SM121 cuBLASLt MXFP8 (VEC32_UE8M0) direct-dequant tiled prefill.
            if (mxfp8::available(w.sm_major, w.sm_minor) && w.mxfp8_act_sf != nullptr &&
                !mat.nvfp4_prepacked && (T > 64 || (!allow_tc16(w) && T >= 32)) &&
                (K & 31) == 0 && (N & 15) == 0) {
                auto* a_mxfp8 = reinterpret_cast<uint8_t*>(w.x_f16);
                if (w.x_f16_fmt != ActBufFormat::MxFp8) {
                    mxfp8::quant_f32_to_mxfp8(x_f32, T, K, a_mxfp8, w.mxfp8_act_sf, w.stream);
                    w.x_f16_fmt = ActBufFormat::MxFp8;
                    w.q8_1_valid = false;
                }
                if (tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)) {
                    if (tiled_pf::run_tiled_mxfp8_gemm(
                            w.mxfp8_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                            mat.sm86_tiled_kind, mat.d_ptr, a_mxfp8, w.mxfp8_act_sf,
                            y_f32, T, N, K, w.tile_deq_buf, w.tile_deq_panel_bytes,
                            w.stream, w.tile_deq_pool_bytes)) {
                        ++dispatch_cnt.tiled_pf;
                        return;
                    }
                } else if (mxfp8::run_tiled_gemm(w.mxfp8_cache, w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                                                 qt, mat.d_ptr, nvfp4_s, a_mxfp8, w.mxfp8_act_sf,
                                                 y_f32, T, N, K, w.tile_deq_buf,
                                                 w.tile_deq_panel_bytes, w.stream, w.tile_deq_pool_bytes)) {
                    return;
                }
            }
            // #12072: NVFP4 (qtype=40) stores unscaled block values up to ~2688 before multiplying by
            // mat.nvfp4_scale (~1e-4); scaling by kWeightFp8Scale=32 into E4M3 (max 448) saturates every
            // weight. Skip E4M3 FP8 for NVFP4/externally-scaled tensors and fall through to FP32-accum BF16.
            if (qt != 40 && nvfp4_s == 1.0f) {
            auto* a_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w.x_f16);
            if (w.x_f16_fmt != ActBufFormat::Fp8) {
                const int64_t total_x = static_cast<int64_t>(T) * static_cast<int64_t>(K);
                const unsigned red_blks = static_cast<unsigned>(std::min<int64_t>(256, (total_x + 255) / 256));
                k_zero_u32<<<1, 1, 0, w.stream>>>(w.d_amax_u32);
                k_fp8_amax_reduce<<<red_blks, 256, 0, w.stream>>>(x_f32, total_x, w.d_amax_u32);
                k_f32_to_fp8_scaled<<<static_cast<unsigned>((total_x + 255) / 256), 256, 0, w.stream>>>(
                    x_f32, a_fp8, total_x, w.d_amax_u32, w.d_act_scale);
                w.x_f16_fmt = ActBufFormat::Fp8;
                w.q8_1_valid = false;
            }
            const bool is_ada = ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor);
            const size_t fp8_panel_bytes = is_ada ? w.tile_deq_panel_bytes : DeviceWorkspace::kTileDeqPanelBytes;
            int max_tile_rows = static_cast<int>(fp8_panel_bytes / static_cast<size_t>(K));
            if (max_tile_rows >= 64) max_tile_rows &= ~63;
            else max_tile_rows &= ~15;

            if (max_tile_rows >= 16) {
                bool fp8_ok = true;
                bool scale_fused = false;
                constexpr float kWeightFp8Scale = 32.0f;
                const float w_fp8_scale = kWeightFp8Scale * nvfp4_s;
                const float alpha = 1.0f / kWeightFp8Scale;
                if (is_ada) {
                    scale_fused = true;
                    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                        const int tile_n = std::min(max_tile_rows, N - row0);
                        uint8_t* panel = w.tile_deq_buf + static_cast<size_t>(ti & 1) * fp8_panel_bytes;
                        const bool deq_fp8_ok = tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)
                            ? tiled_pf::launch_dequant_any_tiled_fp8_e4m3(
                                mat.sm86_tiled_kind, mat.d_ptr, reinterpret_cast<__nv_fp8_e4m3*>(panel),
                                row0, tile_n, K, w_fp8_scale, w.stream)
                            : glimmer_dequant_tile_fp8_e4m3(qt, mat.d_ptr, panel, nullptr,
                                                            row0, tile_n, K, w_fp8_scale, w.stream);
                        if (!deq_fp8_ok ||
                            !w.fp8_ada_cache.run(w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                                                 reinterpret_cast<const __nv_fp8_e4m3*>(panel),
                                                 a_fp8, w.d_act_scale, y_f32 + row0, T, tile_n, K, N, alpha, w.stream)) {
                            fp8_ok = false;
                            scale_fused = false;
                            break;
                        }
                    }
                    if (fp8_ok && tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)) ++dispatch_cnt.tiled_pf;
                }
                if (!is_ada || !fp8_ok) {
                    fp8_ok = true;
                    scale_fused = false;
                    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                        const int tile_n = std::min(max_tile_rows, N - row0);
                        uint8_t* panel = w.tile_deq_buf + static_cast<size_t>(ti & 1) * fp8_panel_bytes;
                        const bool deq_fp8_ok = tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)
                            ? tiled_pf::launch_dequant_any_tiled_fp8_e4m3(
                                mat.sm86_tiled_kind, mat.d_ptr, reinterpret_cast<__nv_fp8_e4m3*>(panel),
                                row0, tile_n, K, w_fp8_scale, w.stream)
                            : glimmer_dequant_tile_fp8_e4m3(qt, mat.d_ptr, panel, nullptr,
                                                            row0, tile_n, K, w_fp8_scale, w.stream);
                        if (!deq_fp8_ok ||
                            !w.fp8_cache.run(w.lt, w.lt_ws, DeviceWorkspace::kLtWsBytes,
                                             reinterpret_cast<const __nv_fp8_e4m3*>(panel),
                                             a_fp8, y_f32 + row0, T, tile_n, K, N, alpha, w.stream)) {
                            fp8_ok = false;
                            break;
                        }
                    }
                    if (fp8_ok && tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)) ++dispatch_cnt.tiled_pf;
                }
                if (fp8_ok) {
                    if (!scale_fused) {
                        const int64_t total_y = static_cast<int64_t>(T) * static_cast<int64_t>(N);
                        k_scale_f32_dev<<<static_cast<unsigned>((total_y + 255) / 256), 256, 0, w.stream>>>(
                            y_f32, total_y, w.d_act_scale);
                    }
                    return;
                }
            }
            }
        }

        // 4b-sm86. Ampere sm_86 High-Throughput Prefill (disabled by --prefill-fp8 0 / GLIMMER_BF16_PREFILL=1):
        //   Default: Per-Token Scaled FP16-16F (142 TFLOPS, Pos0KL < 0.0015, 0 HC-flips).
        //   Opt-in GLIMMER_SM86_INT8_PREFILL=1: Hybrid Direct Q4_K->INT8 IMMA (284 TOPS, K<=8192) + Scaled FP16-16F (ffn_down).
        //   #12072: NVFP4 (qtype=40) defers tensor_scale (~1e-4) until after GEMM, so raw unscaled weights up to
        //   ~2688 * x_f16 (<=16) overflow CUBLAS_COMPUTE_16F (65504) into Inf/NaN. Keep NVFP4 on FP32-accum BF16 (4b)
        //   unless INT8 IMMA (per-row normalized, INT32 accum) is explicitly selected.
        if (use_sm86_fast_prefill && w.sm_major == 8 && w.sm_minor == 6 &&
            T >= 16 && T <= 16384 && (K & 7) == 0 && (N & 3) == 0 && w.lt_ws != nullptr) {
            const bool want_i8 = flags.sm86_int8_prefill && (K <= 8192);
            const bool want_f16 = !want_i8 && (qt != 40) && (nvfp4_s == 1.0f);
            if (want_i8) {
                auto* x_i8 = reinterpret_cast<int8_t*>(w.x_f16);
                auto* s_x  = reinterpret_cast<float*>(w.lt_ws);
                auto* s_w  = s_x + 16384;
                if (w.x_f16_fmt != ActBufFormat::Int8Row) {
                    k_f32_to_i8_rowscale<<<T, 256, 0, w.stream>>>(x_f32, x_i8, s_x, T, K);
                    w.x_f16_fmt = ActBufFormat::Int8Row;
                    w.q8_1_valid = false;
                }
                const bool direct_q6k = ((K & 255) == 0 && mat.d_repack == nullptr && mat.sm86_tiled_kind == tiled86::kQ6K);
                const bool direct_q4k = direct_q6k || (qt == 12 && (K & 255) == 0 && mat.d_repack == nullptr);   // straight to INT8
                const size_t panel_cap = direct_q4k ? w.tile_deq_pool_bytes : w.tile_deq_panel_bytes;
                int max_tile_rows = static_cast<int>(
                    (panel_cap / (direct_q4k ? sizeof(int8_t) : sizeof(__nv_bfloat16))) / static_cast<size_t>(K));
                if (max_tile_rows >= 64) max_tile_rows &= ~63;
                else if (max_tile_rows >= 16) max_tile_rows &= ~15;
                max_tile_rows = std::min(max_tile_rows, 32768);
                if (max_tile_rows >= 16) {
                    auto* panel_bf16 = reinterpret_cast<__nv_bfloat16*>(w.tile_deq_buf);
                    auto* panel_i8   = direct_q4k
                        ? reinterpret_cast<int8_t*>(w.tile_deq_buf)
                        : reinterpret_cast<int8_t*>(w.tile_deq_buf + w.tile_deq_panel_bytes);
                    const int32_t alpha_i32 = 1;
                    const int32_t beta_i32 = 0;
                    for (int row0 = 0; row0 < N; row0 += max_tile_rows) {
                        const int tile_n = std::min(max_tile_rows, N - row0);
                        if (direct_q6k) {
                            if (!tiled86::launch_dequant_q6k_tiled_i8_rowscale(
                                    mat.d_ptr, panel_i8, s_w, row0, tile_n, K, w.stream)) {
                                throw std::runtime_error("tiled86::launch_dequant_q6k_tiled_i8_rowscale failed");
                            }
                        } else if (direct_q4k) {
                            if (mat.sm86_tiled_kind == tiled86::kQ4K) {
                                if (!tiled86::launch_dequant_q4k_tiled_i8_rowscale(
                                        mat.d_ptr, panel_i8, s_w, row0, tile_n, K, w.stream)) {
                                    throw std::runtime_error("tiled86::launch_dequant_q4k_tiled_i8_rowscale failed");
                                }
                            } else {
                                k_dequant_q4k_tile_i8_rowscale<<<tile_n, 256, 0, w.stream>>>(
                                    static_cast<const uint8_t*>(mat.d_ptr), panel_i8, s_w, row0, tile_n, K);
                            }
                        } else {
                            const bool deq_ok = tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)
                                ? tiled_pf::launch_dequant_any_tiled_bf16(mat.sm86_tiled_kind, mat.d_ptr, panel_bf16, row0, tile_n, K, w.stream)
                                : (r4_tiled_ptr(mat) != nullptr
                                    ? tiled86::launch_dequant_r4_tiled_bf16(mat.repack_mode, r4_tiled_ptr(mat), panel_bf16, row0, tile_n, K, w.stream)
                                    : ((mat.d_repack != nullptr && mat.repack_mode >= 0)
                                        ? r4::launch_dequant_r4_tile_bf16(mat.repack_mode, mat.d_repack, panel_bf16, row0, tile_n, K, w.stream)
                                        : glimmer_dequant_tile_bf16(qt, mat.d_ptr, panel_bf16, row0, tile_n, K, w.stream)));
                            if (!deq_ok) {
                                throw std::runtime_error("glimmer_dequant_tile_bf16 (sm86 i8) failed for qtype=" + std::to_string(qt));
                            }
                            k_bf16_to_i8_rowscale<<<tile_n, 256, 0, w.stream>>>(panel_bf16, panel_i8, s_w, tile_n, K);
                        }
                        const auto st = cublasGemmEx(
                            w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            tile_n, T, K, &alpha_i32,
                            panel_i8, CUDA_R_8I, K,
                            x_i8, CUDA_R_8I, K,
                            &beta_i32, reinterpret_cast<int32_t*>(y_f32 + row0), CUDA_R_32I, N,
                            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (st != CUBLAS_STATUS_SUCCESS) {
                            throw CudaError("cublasGemmEx sm86 INT8 IMMA failed status=" + std::to_string(int(st)));
                        }
                        const int total4 = T * (tile_n >> 2);
                        k_i32_to_f32_scale_inplace<<<(total4 + 255) / 256, 256, 0, w.stream>>>(
                            y_f32, s_w, s_x, nvfp4_s, tile_n, T, N, row0);
                    }
                    return;
                }
            } else if (want_f16) {
                auto* s_x = reinterpret_cast<float*>(w.lt_ws);
                if (w.x_f16_fmt != ActBufFormat::Fp16Scaled) {
                    k_f32_to_f16_rowscale<<<T, 256, 0, w.stream>>>(x_f32, w.x_f16, s_x, T, K);
                    w.x_f16_fmt = ActBufFormat::Fp16Scaled;
                    w.q8_1_valid = false;
                }
                const bool big_pool = (w.tile_deq_pool_bytes >= 64ull * kMiB);
                const size_t y_buf_bytes = big_pool ? (w.tile_deq_pool_bytes / 4u)
                                                    : (DeviceWorkspace::kLtWsBytes - 256u * 1024u);
                const size_t panel_bytes = big_pool ? (w.tile_deq_pool_bytes - y_buf_bytes)
                                                    : w.tile_deq_panel_bytes;
                auto* y_f16 = big_pool
                    ? reinterpret_cast<__half*>(w.tile_deq_buf + panel_bytes)
                    : reinterpret_cast<__half*>(static_cast<uint8_t*>(w.lt_ws) + 256u * 1024u);
                const size_t y_f16_cap = y_buf_bytes / sizeof(__half);
                int max_tile_rows = static_cast<int>(std::min<size_t>(
                    (panel_bytes / sizeof(__half)) / static_cast<size_t>(K),
                    y_f16_cap / static_cast<size_t>(T)));
                if (max_tile_rows >= 64) max_tile_rows &= ~63;
                else if (max_tile_rows >= 16) max_tile_rows &= ~15;
                if (max_tile_rows >= 16) {
                    const __half alpha_h = __float2half(1.0f);
                    const __half beta_h  = __float2half(0.0f);
                    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                        const int tile_n = std::min(max_tile_rows, N - row0);
                        auto* panel = big_pool
                            ? reinterpret_cast<__half*>(w.tile_deq_buf)
                            : reinterpret_cast<__half*>(w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
                        const bool deq_ok = tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)
                            ? tiled_pf::launch_dequant_any_tiled_fp16(mat.sm86_tiled_kind, mat.d_ptr, panel, row0, tile_n, K, w.stream)
                            : (r4_tiled_ptr(mat) != nullptr
                                ? tiled86::launch_dequant_r4_tiled_fp16(mat.repack_mode, r4_tiled_ptr(mat), panel, row0, tile_n, K, w.stream)
                                : ((mat.d_repack != nullptr && mat.repack_mode >= 0)
                                    ? r4::launch_dequant_r4_tile_fp16(mat.repack_mode, mat.d_repack, panel, row0, tile_n, K, w.stream)
                                    : glimmer_dequant_tile_fp16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)));
                        if (!deq_ok) {
                            throw std::runtime_error("glimmer_dequant_tile_fp16 (sm86 16F) failed for qtype=" + std::to_string(qt));
                        }
                        const auto st = cublasGemmEx(
                            w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            tile_n, T, K, &alpha_h,
                            panel, CUDA_R_16F, K,
                            w.x_f16, CUDA_R_16F, K,
                            &beta_h, y_f16, CUDA_R_16F, tile_n,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (st != CUBLAS_STATUS_SUCCESS) {
                            throw CudaError("cublasGemmEx sm86 FP16-16F failed status=" + std::to_string(int(st)));
                        }
                        const int total = T * tile_n;
                        k_f16_to_f32_rowscale<<<(total + 255) / 256, 256, 0, w.stream>>>(
                            y_f16, y_f32, s_x, nvfp4_s, tile_n, T, N, row0);
                    }
                    return;
                }
            }
        }

        // 4b. SM80+ BF16 Tensor Core tiled prefill (double-buffered across w.tile_deq_panel_bytes).
        if (w.sm_major >= 8) {
            auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
            if (w.x_f16_fmt != ActBufFormat::Bf16) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, x_bf16, T * K);
                w.x_f16_fmt = ActBufFormat::Bf16;
                w.q8_1_valid = false;
            }
            int max_tile_rows = static_cast<int>((w.tile_deq_panel_bytes / sizeof(__nv_bfloat16)) /
                                                 static_cast<size_t>(K));
            if (max_tile_rows >= 64) max_tile_rows &= ~63;
            else if (max_tile_rows >= 16) max_tile_rows &= ~15;
            if (max_tile_rows < 1) {
                throw std::runtime_error("BF16 tile unpack pool too small for K=" + std::to_string(K));
            }
            const float alpha = nvfp4_s;
            const float beta = 0.0f;
            for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                const int tile_n = std::min(max_tile_rows, N - row0);
                auto* panel = reinterpret_cast<__nv_bfloat16*>(
                    w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
                const bool deq_ok = tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)
                    ? tiled_pf::launch_dequant_any_tiled_bf16(mat.sm86_tiled_kind, mat.d_ptr, panel, row0, tile_n, K, w.stream)
                    : (r4_tiled_ptr(mat) != nullptr
                        ? tiled86::launch_dequant_r4_tiled_bf16(mat.repack_mode, r4_tiled_ptr(mat), panel, row0, tile_n, K, w.stream)
                        : ((mat.d_repack != nullptr && mat.repack_mode >= 0)
                            ? r4::launch_dequant_r4_tile_bf16(mat.repack_mode, mat.d_repack, panel, row0, tile_n, K, w.stream)
                            : glimmer_dequant_tile_bf16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)));
                if (!deq_ok) {
                    throw std::runtime_error("glimmer_dequant_tile_bf16 failed for qtype=" + std::to_string(qt));
                }
                const auto st = cublasGemmEx(
                    w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    tile_n, T, K, &alpha,
                    panel, CUDA_R_16BF, K,
                    x_bf16, CUDA_R_16BF, K,
                    &beta, y_f32 + row0, CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    throw CudaError("cublasGemmEx tiled BF16 prefill failed status=" + std::to_string(int(st)) +
                                    " qtype=" + std::to_string(qt));
                }
            }
            return;
        }

        // 4c-v70. Volta (sm_70) 4P+8C 72 KiB SMEM double-buffered FP16 WMMA fused prefill (opt-in; rejected as default-ON on V100 A/B).
        if (volta70::is_volta_sm70(w.sm_major, w.sm_minor) && volta70::hmma4p8c_enabled() && !d_ptr_is_tiled(mat) &&
            T >= 17 && T <= volta70::hmma4p8c_max_t() && volta70::supports_qtype(qt) &&
            volta70::launch_volta_hmma_4p8c(w.dev, qt, mat.d_ptr, x_f32, y_f32, K, N, T, nvfp4_s, w.stream)) {
            ++dispatch_cnt.volta_4p8c;
            return;
        }

        // 4c-sm75. Turing (sm_75) High-Throughput Prefill:
        //   Default: Per-Token Scaled FP16-16F (107.6 TFLOPS = 2x FP16-32F, full-panel pool).
        //   Opt-in GLIMMER_SM75_INT8_PREFILL=1: Per-Row/Per-Token INT8 IMMA (215 TOPS).
        if (use_sm75_fast_prefill && turing75::is_turing_sm75(w.sm_major, w.sm_minor) &&
            T >= 16 && T <= 16384 && (K & 15) == 0 && (N & 3) == 0 && w.lt_ws != nullptr) {
            auto deq_f16_t75 = [&](int row0, int tile_n, __half* panel) -> bool {
                return tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)
                    ? tiled_pf::launch_dequant_any_tiled_fp16(mat.sm86_tiled_kind, mat.d_ptr, panel, row0, tile_n, K, w.stream)
                    : (r4_tiled_ptr(mat) != nullptr
                        ? tiled86::launch_dequant_r4_tiled_fp16(mat.repack_mode, r4_tiled_ptr(mat), panel, row0, tile_n, K, w.stream)
                        : ((mat.d_repack != nullptr && mat.repack_mode >= 0)
                            ? r4::launch_dequant_r4_tile_fp16(mat.repack_mode, mat.d_repack, panel, row0, tile_n, K, w.stream)
                            : glimmer_dequant_tile_fp16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)));
            };
            if (turing75::int8_prefill_enabled()) {
                auto* x_i8 = reinterpret_cast<int8_t*>(w.x_f16);
                auto* s_x  = reinterpret_cast<float*>(w.lt_ws);
                auto* s_w  = s_x + 16384;
                bool x_ready = (w.x_f16_fmt == ActBufFormat::Int8Row);
                if (turing75::run_turing_i8_prefill(
                        w.cublas, deq_f16_t75, x_f32, x_i8, x_ready, s_x, s_w,
                        w.tile_deq_buf, w.tile_deq_pool_bytes, y_f32, T, N, K, nvfp4_s, w.stream)) {
                    w.x_f16_fmt = ActBufFormat::Int8Row;
                    w.q8_1_valid = false;
                    ++dispatch_cnt.turing_pfi8;
                    return;
                }
            } else if (turing75::fp16_16f_prefill_enabled() && (qt != 40) && (nvfp4_s == 1.0f)) {
                auto* s_x = reinterpret_cast<float*>(w.lt_ws);
                if (w.x_f16_fmt != ActBufFormat::Fp16Scaled) {
                    k_f32_to_f16_rowscale<<<T, 256, 0, w.stream>>>(x_f32, w.x_f16, s_x, T, K);
                    w.x_f16_fmt = ActBufFormat::Fp16Scaled;
                    w.q8_1_valid = false;
                }
                const bool big_pool = (w.tile_deq_pool_bytes >= 64ull * kMiB);
                const size_t y_buf_bytes = big_pool ? (w.tile_deq_pool_bytes / 4u)
                                                    : (DeviceWorkspace::kLtWsBytes - 256u * 1024u);
                const size_t panel_bytes = big_pool ? (w.tile_deq_pool_bytes - y_buf_bytes)
                                                    : w.tile_deq_panel_bytes;
                auto* y_f16 = big_pool
                    ? reinterpret_cast<__half*>(w.tile_deq_buf + panel_bytes)
                    : reinterpret_cast<__half*>(static_cast<uint8_t*>(w.lt_ws) + 256u * 1024u);
                const size_t y_f16_cap = y_buf_bytes / sizeof(__half);
                int max_tile_rows = static_cast<int>(std::min<size_t>(
                    (panel_bytes / sizeof(__half)) / static_cast<size_t>(K),
                    y_f16_cap / static_cast<size_t>(T)));
                if (max_tile_rows >= 64) max_tile_rows &= ~63;
                else if (max_tile_rows >= 16) max_tile_rows &= ~15;
                if (max_tile_rows >= 16) {
                    const __half alpha_h = __float2half(1.0f);
                    const __half beta_h  = __float2half(0.0f);
                    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
                        const int tile_n = std::min(max_tile_rows, N - row0);
                        auto* panel = big_pool
                            ? reinterpret_cast<__half*>(w.tile_deq_buf)
                            : reinterpret_cast<__half*>(w.tile_deq_buf + static_cast<size_t>(ti & 1) * w.tile_deq_panel_bytes);
                        if (!deq_f16_t75(row0, tile_n, panel)) {
                            throw std::runtime_error("glimmer_dequant_tile_fp16 (sm75 16F) failed for qtype=" + std::to_string(qt));
                        }
                        const auto st = cublasGemmEx(
                            w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            tile_n, T, K, &alpha_h,
                            panel, CUDA_R_16F, K,
                            w.x_f16, CUDA_R_16F, K,
                            &beta_h, y_f16, CUDA_R_16F, tile_n,
                            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (st != CUBLAS_STATUS_SUCCESS) {
                            throw CudaError("cublasGemmEx sm75 FP16-16F failed status=" + std::to_string(int(st)));
                        }
                        const int total = T * tile_n;
                        k_f16_to_f32_rowscale<<<(total + 255) / 256, 256, 0, w.stream>>>(
                            y_f16, y_f32, s_x, nvfp4_s, tile_n, T, N, row0);
                    }
                    ++dispatch_cnt.turing_pf16f;
                    return;
                }
            }
        }

        // 4c-p61. Pascal sm_61 (GTX 1080 Ti / TITAN Xp / P40) 47-TOPS INT8 DP4A prefill (NOT sm_60 P100!).
        //         Kicks in at T >= 96 where INT8 cublasGemmEx beats FP16 dequant+GEMM by ~1.93x (short PP T<=95 uses 2a-p61).
        if (pascal61::is_pascal_sm61(w.sm_major, w.sm_minor) && pascal61::pascal_i8_prefill_enabled() &&
            !d_ptr_is_tiled(mat) && T >= 96 && T <= 16384 && (K & 3) == 0 && (N & 3) == 0 && w.lt_ws != nullptr) {
            auto* x_i8 = reinterpret_cast<int8_t*>(w.x_f16);
            bool x_ready = (w.x_f16_fmt == ActBufFormat::Int8Row);
            if (pascal61::run_pascal_sm61_i8_prefill(
                    w.cublas, qt, mat.d_ptr, nvfp4_s, x_f32, x_i8, x_ready, y_f32, T, N, K,
                    w.tile_deq_buf, w.tile_deq_pool_bytes, w.lt_ws, DeviceWorkspace::kLtWsBytes, w.stream)) {
                w.x_f16_fmt = ActBufFormat::Int8Row;
                w.q8_1_valid = false;
                ++dispatch_cnt.pascal_i8_pf;
                return;
            }
        }

        // 4c. Pre-SM80 (SM75 / SM70 / SM60) FP16 Tensor Core / HFMA2 tiled prefill (single-stream full-pool panel, FP32 accum).
        if (w.x_f16_fmt != ActBufFormat::Fp16) {
            kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
            w.x_f16_fmt = ActBufFormat::Fp16;
            w.q8_1_valid = false;
        }
        const size_t pool_bytes = (w.tile_deq_pool_bytes > 0) ? w.tile_deq_pool_bytes : DeviceWorkspace::kTileDeqPanelBytes;
        int max_tile_rows = static_cast<int>((pool_bytes / sizeof(__half)) / static_cast<size_t>(K));
        if (max_tile_rows >= 64) max_tile_rows &= ~63;
        else if (max_tile_rows >= 16) max_tile_rows &= ~15;
        if (max_tile_rows < 1) {
            throw std::runtime_error("FP16 tile unpack pool too small for K=" + std::to_string(K));
        }
        const float alpha = nvfp4_s;
        const float beta = 0.0f;
        const cublasGemmAlgo_t f16_algo = (w.sm_major >= 7) ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
        auto* panel = reinterpret_cast<__half*>(w.tile_deq_buf);
        for (int row0 = 0; row0 < N; row0 += max_tile_rows) {
            const int tile_n = std::min(max_tile_rows, N - row0);
            const bool deq_ok = tiled_ext::is_any_inplace_tiled(mat.sm86_tiled_kind)
                ? tiled_pf::launch_dequant_any_tiled_fp16(mat.sm86_tiled_kind, mat.d_ptr, panel, row0, tile_n, K, w.stream)
                : (r4_tiled_ptr(mat) != nullptr
                    ? tiled86::launch_dequant_r4_tiled_fp16(mat.repack_mode, r4_tiled_ptr(mat), panel, row0, tile_n, K, w.stream)
                    : ((mat.d_repack != nullptr && mat.repack_mode >= 0)
                        ? r4::launch_dequant_r4_tile_fp16(mat.repack_mode, mat.d_repack, panel, row0, tile_n, K, w.stream)
                        : glimmer_dequant_tile_fp16(qt, mat.d_ptr, panel, row0, tile_n, K, w.stream)));
            if (!deq_ok) {
                throw std::runtime_error("glimmer_dequant_tile_fp16 failed for qtype=" + std::to_string(qt));
            }
            const auto st = cublasGemmEx(
                w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                tile_n, T, K, &alpha,
                panel, CUDA_R_16F, K,
                w.x_f16, CUDA_R_16F, K,
                &beta, y_f32 + row0, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, f16_algo);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw CudaError("cublasGemmEx tiled FP16 prefill failed status=" + std::to_string(int(st)) +
                                " qtype=" + std::to_string(qt));
            }
        }
    }

    // ---- Shared FFN Layer Helper (Hybrid CPU+GPU Overlap, Fused T=1..3 SwiGLU, TC16, and Prefill) ----

    void run_gpu_ffn_slice(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                           int T, int ff_dim, bool is_batched_decode) {
        const int H = model.cfg.n_embd;
        // Native Blackwell NVFP4 fused FFN Gate+Up -> SwiGLU -> ActBlk48 -> Down (T=4..7 on sm_120, T=4..16 on GB10).
        if (T >= 4 && T <= nvfp4_fast_max_t(w) && use_nvfp4_fast(w) &&
            lw.wffn_gate.nvfp4_prepacked && lw.wffn_up.nvfp4_prepacked && lw.wffn_down.nvfp4_prepacked &&
            lw.wffn_gate.n_out == ff_dim && lw.wffn_up.n_out == ff_dim &&
            lw.wffn_gate.nvfp4_kb16_pad == lw.wffn_up.nvfp4_kb16_pad &&
            (ff_dim & 63) == 0 && (H & 63) == 0 && w.ffn_q8_1 != nullptr) {
            auto* act_in = reinterpret_cast<uint8_t*>(w.x_f16);
            auto* act_mid = reinterpret_cast<uint8_t*>(w.ffn_q8_1);
            bool q_ok = true;
            if (w.x_f16_fmt != ActBufFormat::NvFp4Act48) {
                q_ok = nvfp4fast::quant_f32_to_act48(w.x_norm, T, H, act_in, w.stream);
                if (q_ok) {
                    w.x_f16_fmt = ActBufFormat::NvFp4Act48;
                    w.q8_1_valid = false;
                }
            }
            if (q_ok) {
                prof_op_cat = 3;
                const bool gu_ok = nvfp4fast::launch_nvfp4_tc_ffn_gu_act48(
                    lw.wffn_gate.d_nvfp4_fp4, lw.wffn_gate.d_nvfp4_sf, lw.wffn_gate.nvfp4_scale,
                    lw.wffn_up.d_nvfp4_fp4, lw.wffn_up.d_nvfp4_sf, lw.wffn_up.nvfp4_scale,
                    lw.wffn_gate.nvfp4_kb16_pad, act_in, act_mid, H, ff_dim, T, w.stream);
                if (gu_ok) {
                    ++dispatch_cnt.nvfp4_ffn;
                    prof_op_cat = 4;
                    if (!nvfp4fast::launch_nvfp4_tc_small_t(
                            lw.wffn_down.d_nvfp4_fp4, lw.wffn_down.d_nvfp4_sf,
                            lw.wffn_down.nvfp4_kb16_pad, lw.wffn_down.nvfp4_scale,
                            act_mid, w.branch, w.kv_part_o, w.kv_part_o_floats,
                            ff_dim, H, T, w.sm_count, w.stream)) {
                        throw std::runtime_error("nvfp4fast::launch_nvfp4_tc_small_t down failed on layer " +
                                                 std::to_string(l));
                    }
                    ++dispatch_cnt.nvfp4_tc;
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    prof_op_cat = -1;
                    return;
                }
            }
        }
        const bool prepacked_gu = (T >= 1 && T <= 3 &&
                                   lw.wffn_gate.nvfp4_prepacked && lw.wffn_up.nvfp4_prepacked);
        if (prepacked_gu && w.ffn_q8_1 != nullptr &&
            !is_float_qtype(lw.wffn_down.qtype) && ((ff_dim & 31) == 0)) {
            prof_op_cat = 3;
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (!nvfp4lt::launch_gemv_prepacked_swiglu_to_q8_1(
                    lw.wffn_gate.d_nvfp4_fp4, lw.wffn_gate.d_nvfp4_sf, lw.wffn_gate.nvfp4_kb16_pad,
                    lw.wffn_gate.nvfp4_scale,
                    lw.wffn_up.d_nvfp4_fp4, lw.wffn_up.d_nvfp4_sf, lw.wffn_up.nvfp4_kb16_pad,
                    lw.wffn_up.nvfp4_scale,
                    w.q8_1, nullptr, w.ffn_q8_1, H, ff_dim, T, w.stream)) {
                throw std::runtime_error("nvfp4lt::launch_gemv_prepacked_swiglu_to_q8_1 failed on layer " +
                                         std::to_string(l));
            }
            prof_op_cat = 4;
            if (lw.wffn_down.nvfp4_prepacked) {
                if (!nvfp4lt::launch_gemv_prepacked_q8_1(
                        lw.wffn_down.d_nvfp4_fp4, lw.wffn_down.d_nvfp4_sf, lw.wffn_down.nvfp4_kb16_pad,
                        w.ffn_q8_1, w.branch, ff_dim, H, T, lw.wffn_down.nvfp4_scale, w.stream)) {
                    throw std::runtime_error("nvfp4lt::launch_gemv_prepacked_q8_1 down failed on layer " +
                                             std::to_string(l));
                }
            } else {
                if (!glimmer_gemv_q8_1(lw.wffn_down.qtype, lw.wffn_down.d_ptr,
                                       w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_q8_1 down failed on layer " + std::to_string(l));
                }
                maybe_apply_nvfp4_scale(w, lw.wffn_down, w.branch, T);
            }
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            prof_op_cat = -1;
            return;
        }
        if (T >= 1 && T <= 3 &&
            (lw.wffn_gate.sm86_tiled_kind == tiled86::kQ4K || lw.wffn_gate.sm86_tiled_kind == tiled86::kQ6K) &&
            lw.wffn_up.sm86_tiled_kind == lw.wffn_gate.sm86_tiled_kind &&
            lw.wffn_gate.n_out == ff_dim && lw.wffn_up.n_out == ff_dim &&
            (ff_dim & 31) == 0) {
            const bool is_q6k_gu = (lw.wffn_gate.sm86_tiled_kind == tiled86::kQ6K);
            const bool can_quant_dn = !is_float_qtype(lw.wffn_down.qtype) && ((ff_dim & 31) == 0);
            const bool direct_q8_dn = can_quant_dn && w.ffn_q8_1 != nullptr &&
                                      lw.wffn_down.nvfp4_scale == 1.0f;
            prof_op_cat = 3;
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const bool gu_ok = is_q6k_gu
                ? tiled_ext::launch_q6k_tiled_ffn_gu_gemv(
                    lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.q8_1,
                    w.ffn_act, w.ffn_q8_1, H, ff_dim, T, direct_q8_dn, w.stream)
                : tiled86::launch_q4k_tiled_ffn_gu_gemv(
                    lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.q8_1,
                    w.ffn_act, w.ffn_q8_1, H, ff_dim, T, direct_q8_dn, w.stream);
            if (!gu_ok) {
                throw std::runtime_error("tiled ffn_gu T<=3 failed on layer " + std::to_string(l));
            }
            ++dispatch_cnt.tiled_ffn;
            if (time_gu) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                op_stats[3].ms += ms; op_stats[3].calls += 2; op_stats[3].bytes += btot;
                const int gqt = is_q6k_gu ? 14 : 12;
                qtype_stats[gqt].ms += ms; qtype_stats[gqt].calls += 2; qtype_stats[gqt].bytes += btot;
            }
            prof_op_cat = 4;
            if (direct_q8_dn) {
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                bool dn_ok = false;
                if (tiled86::is_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled86::launch_tiled_gemv(lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                    if (dn_ok) ++dispatch_cnt.tiled_gemv;
                } else if (tiled_ext::is_ext_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled_ext::launch_ext_tiled_gemv(lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                    if (dn_ok) ++dispatch_cnt.tiled_gemv;
                } else if (const void* rp = r4_tiled_ptr(lw.wffn_down); rp != nullptr &&
                           (lw.wffn_down.d_repack == nullptr || lw.wffn_down.repack_mode == r4::R4_IQ3S_32 || lw.wffn_down.repack_mode == r4::R4_IQ3XXS_32)) {
                    dn_ok = tiled86::launch_r4_tiled_gemv(lw.wffn_down.repack_mode, rp, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                    if (dn_ok) ++dispatch_cnt.tiled_gemv;
                } else {
                    dn_ok = glimmer_gemv_q8_1(lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                }
                if (!dn_ok) {
                    throw std::runtime_error("tiled86 ffn_down T<=3 failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms; op_stats[4].calls += 1; op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                if (can_quant_dn) {
                    glimmer_quantize_q8_1(w.ffn_act, w.q8_1, ff_dim, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                project(w, lw.wffn_down, w.ffn_act, w.branch, T, can_quant_dn, is_batched_decode);
            }
            prof_op_cat = -1;
            return;
        }
        const bool can_fused_swiglu_gemv =
            (T >= 1 && T <= 3 &&
             !sm120_w2_handles_decode(w, lw.wffn_gate, T) &&
             !d_ptr_is_tiled(lw.wffn_gate) &&
             !d_ptr_is_tiled(lw.wffn_up) &&
             !lw.wffn_gate.packed && !lw.wffn_up.packed && !lw.wffn_down.packed &&
             !lw.wffn_gate.nvfp4_prepacked && !lw.wffn_up.nvfp4_prepacked &&
             !lw.wffn_down.nvfp4_prepacked &&
             !is_float_qtype(lw.wffn_gate.qtype) && !is_float_qtype(lw.wffn_up.qtype) &&
             lw.wffn_gate.nvfp4_scale == 1.0f && lw.wffn_up.nvfp4_scale == 1.0f);

        prof_op_cat = 3;
        if (can_fused_swiglu_gemv) {
            const bool can_quant_dn = !is_float_qtype(lw.wffn_down.qtype) && ((ff_dim & 31) == 0);
            const bool direct_q8_dn = can_quant_dn && w.ffn_q8_1 != nullptr &&
                                      lw.wffn_down.nvfp4_scale == 1.0f;
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!w.q8_1_valid) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (direct_q8_dn) {
                if (!glimmer_gemv_ffn_swiglu_to_q8_1(
                        lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                        lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                        w.q8_1, w.ffn_act, w.ffn_q8_1, H, ff_dim, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_ffn_swiglu_to_q8_1 failed on layer " + std::to_string(l));
                }
            } else {
                if (!glimmer_gemv_ffn_swiglu_q8_1(
                        lw.wffn_gate.qtype, lw.wffn_gate.d_ptr,
                        lw.wffn_up.qtype, lw.wffn_up.d_ptr,
                        w.q8_1, w.ffn_act, H, ff_dim, T, w.stream)) {
                    throw std::runtime_error("glimmer_gemv_ffn_swiglu_q8_1 failed on layer " + std::to_string(l));
                }
            }
            if (time_gu) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                op_stats[3].ms += ms;
                op_stats[3].calls += 2;
                op_stats[3].bytes += btot;
                if (lw.wffn_gate.qtype == lw.wffn_up.qtype &&
                    lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                    qtype_stats[lw.wffn_gate.qtype].ms += ms;
                    qtype_stats[lw.wffn_gate.qtype].calls += 2;
                    qtype_stats[lw.wffn_gate.qtype].bytes += btot;
                }
            }
            prof_op_cat = 4;
            if (direct_q8_dn) {
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                bool dn_ok = false;
                if (tiled86::is_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled86::launch_tiled_gemv(lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                    if (dn_ok) ++dispatch_cnt.tiled_gemv;
                } else if (tiled_ext::is_ext_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled_ext::launch_ext_tiled_gemv(lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                    if (dn_ok) ++dispatch_cnt.tiled_gemv;
                } else if (const void* rp = r4_tiled_ptr(lw.wffn_down); rp != nullptr &&
                           (lw.wffn_down.d_repack == nullptr || lw.wffn_down.repack_mode == r4::R4_IQ3S_32 || lw.wffn_down.repack_mode == r4::R4_IQ3XXS_32)) {
                    dn_ok = tiled86::launch_r4_tiled_gemv(lw.wffn_down.repack_mode, rp, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                    if (dn_ok) ++dispatch_cnt.tiled_gemv;
                } else {
                    dn_ok = glimmer_gemv_q8_1(lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, ff_dim, H, T, w.stream);
                }
                if (!dn_ok) {
                    throw std::runtime_error("glimmer_gemv_q8_1 down failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms;
                    op_stats[4].calls += 1;
                    op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                if (can_quant_dn) {
                    glimmer_quantize_q8_1(w.ffn_act, w.q8_1, ff_dim, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                project(w, lw.wffn_down, w.ffn_act, w.branch, T, can_quant_dn, is_batched_decode);
            }
            prof_op_cat = -1;
            return;
        }

        const bool reuse_ffn_q8 = w.q8_1_valid;
        const bool sm120_handles_dn =
            sm120_w2_handles_decode(w, lw.wffn_down, T) || sm120_w2_handles_prefill(w, lw.wffn_down, T);
        const bool fuse_q8_epi_ffn = flags.fuse_q8_epi && !sm120_handles_dn;
        const bool can_fuse_dn_nvfp4 = fuse_q8_epi_ffn &&
                                       ((ff_dim & 31) == 0) &&
                                       will_use_nvfp4_lt(w, lw.wffn_down, T, is_batched_decode);
        const bool can_fuse_dn = !can_fuse_dn_nvfp4 && fuse_q8_epi_ffn &&
                                 ((ff_dim & 31) == 0) &&
                                 will_use_q8_1_proj(w, lw.wffn_down, T, is_batched_decode);
        bool ffn_fused_done = false;
        // Zero-copy fused R4Tiled OR ANY In-Place Tiled (all 10 formats: Q4K/Q6K/Q3K/Q2K/IQ4XS/Q5K/IQ3S/IQ3XXS/IQ2S/IQ2XS)
        // Gate+Up -> SwiGLU -> Q8_1 -> Down (T = 4..64).
        const bool can_r4_tiled_gu = (r4_tiled_ptr(lw.wffn_gate) != nullptr &&
                                      r4_tiled_ptr(lw.wffn_up) != nullptr);
        const bool can_inp_tiled_gu = (lw.wffn_gate.sm86_tiled_kind == lw.wffn_up.sm86_tiled_kind &&
                                       tiled_ext::is_any_inplace_tiled(lw.wffn_gate.sm86_tiled_kind));
        if (can_fuse_dn && allow_tc16(w) && T >= 4 && T <= 64 &&
            w.ffn_q8_1 != nullptr && (can_r4_tiled_gu || can_inp_tiled_gu) &&
            lw.wffn_gate.n_out == ff_dim && lw.wffn_up.n_out == ff_dim &&
            !is_float_qtype(lw.wffn_down.qtype) && lw.wffn_down.nvfp4_scale == 1.0f && (ff_dim & 255) == 0) {
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!reuse_ffn_q8) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wffn_gate.n_in, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            const bool gu_ok = can_r4_tiled_gu
                ? tiled86::launch_r4_tiled_ffn_gu_hetero_tc(
                    lw.wffn_gate.repack_mode, r4_tiled_ptr(lw.wffn_gate),
                    lw.wffn_up.repack_mode, r4_tiled_ptr(lw.wffn_up),
                    w.q8_1, w.ffn_q8_1, lw.wffn_gate.n_in, ff_dim, T, w.stream)
                : tiled_ext::launch_any_tiled_ffn_gu_tc(
                    lw.wffn_gate.sm86_tiled_kind, lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr,
                    w.q8_1, w.ffn_q8_1, lw.wffn_gate.n_in, ff_dim, T, w.stream);
            if (gu_ok) {
                if (can_r4_tiled_gu) ++dispatch_cnt.r4t_tc;
                else ++dispatch_cnt.tiled_ffn;
                if (time_gu) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                    op_stats[3].ms += ms; op_stats[3].calls += 2; op_stats[3].bytes += btot;
                    if (lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                        qtype_stats[lw.wffn_gate.qtype].ms += ms;
                        qtype_stats[lw.wffn_gate.qtype].calls += 2;
                        qtype_stats[lw.wffn_gate.qtype].bytes += btot;
                    }
                }
                prof_op_cat = 4;
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                bool dn_ok = false;
                if (tiled86::is_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled86::launch_tiled_tc(
                        lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T, w.stream);
                    if (dn_ok) ++dispatch_cnt.tiled_tc;
                } else if (tiled_ext::is_ext_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled_ext::launch_ext_tiled_tc(
                        lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T, w.sm_count, w.stream);
                    if (dn_ok) ++dispatch_cnt.tiled_ext_tc;
                } else if (const void* rp = r4_tiled_ptr(lw.wffn_down); rp != nullptr) {
                    dn_ok = tiled86::launch_r4_tiled_tc(
                        lw.wffn_down.repack_mode, rp, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T, w.stream);
                    if (dn_ok) ++dispatch_cnt.r4t_tc;
                } else if (lw.wffn_down.d_repack != nullptr && lw.wffn_down.repack_mode >= 0) {
                    dn_ok = r4::launch_r4_tc(
                        lw.wffn_down.repack_mode, lw.wffn_down.d_repack, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T,
                        w.sm_major, w.sm_minor, w.sm_count, w.stream);
                } else {
                    dn_ok = amp86::launch_amp86_tc(
                                lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, w.stream, tc16_bm_mode) ||
                            glimmer_tc16_dispatch(
                                lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, tc16_bm_mode, w.stream) ||
                            glimmer_gemv_q8_1(
                                lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, w.stream);
                }
                if (!dn_ok) {
                    throw std::runtime_error("tiled86 unified zero-copy ffn_down failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms; op_stats[4].calls += 1; op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                prof_op_cat = -1;
                return;
            }
        }
        // Zero-copy fused R4 Gate+Up -> SwiGLU -> Q8_1 -> Down (SM80+, T=4..32, eliminates FP32 HBM round-trip!).
        if (can_fuse_dn && allow_tc16(w) && w.sm_major >= 8 && T >= 4 && T <= 32 &&
            !sm120_w2_handles_decode(w, lw.wffn_gate, T) &&
            w.ffn_q8_1 != nullptr &&
            lw.wffn_gate.sm86_tiled_kind != tiled86::kR4 && lw.wffn_up.sm86_tiled_kind != tiled86::kR4 &&
            lw.wffn_gate.d_repack != nullptr && lw.wffn_up.d_repack != nullptr &&
            lw.wffn_gate.repack_mode >= 0 && lw.wffn_gate.repack_mode == lw.wffn_up.repack_mode &&
            lw.wffn_gate.n_out == ff_dim && lw.wffn_up.n_out == ff_dim &&
            !is_float_qtype(lw.wffn_down.qtype) && lw.wffn_down.nvfp4_scale == 1.0f && (ff_dim & 255) == 0) {
            const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
            if (!reuse_ffn_q8) {
                glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wffn_gate.n_in, T, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
            if (r4::launch_r4_ffn_gu_swiglu_q8_1(
                    lw.wffn_gate.repack_mode, lw.wffn_gate.d_repack, lw.wffn_up.d_repack,
                    w.q8_1, w.ffn_q8_1, lw.wffn_gate.n_in, ff_dim, T, w.sm_major, w.stream)) {
                if (time_gu) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                    op_stats[3].ms += ms; op_stats[3].calls += 2; op_stats[3].bytes += btot;
                    if (lw.wffn_gate.qtype >= 0 && lw.wffn_gate.qtype < 64) {
                        qtype_stats[lw.wffn_gate.qtype].ms += ms;
                        qtype_stats[lw.wffn_gate.qtype].calls += 2;
                        qtype_stats[lw.wffn_gate.qtype].bytes += btot;
                    }
                }
                prof_op_cat = 4;
                const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                bool dn_ok = false;
                if (tiled86::is_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled86::launch_tiled_tc(
                        lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T, w.stream);
                    if (dn_ok) ++dispatch_cnt.tiled_tc;
                } else if (tiled_ext::is_ext_inplace_tiled(lw.wffn_down.sm86_tiled_kind)) {
                    dn_ok = tiled_ext::launch_ext_tiled_tc(
                        lw.wffn_down.sm86_tiled_kind, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T, w.sm_count, w.stream);
                    if (dn_ok) ++dispatch_cnt.tiled_ext_tc;
                } else if (const void* rp = r4_tiled_ptr(lw.wffn_down); rp != nullptr) {
                    dn_ok = tiled86::launch_r4_tiled_tc(
                        lw.wffn_down.repack_mode, rp, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T, w.stream);
                    if (dn_ok) ++dispatch_cnt.r4t_tc;
                }
                if (!dn_ok && lw.wffn_down.d_repack != nullptr && lw.wffn_down.repack_mode >= 0) {
                    dn_ok = r4::launch_r4_tc(
                        lw.wffn_down.repack_mode, lw.wffn_down.d_repack, w.ffn_q8_1, w.branch,
                        w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T,
                        w.sm_major, w.sm_minor, w.sm_count, w.stream);
                }
                if (!dn_ok && w.sm_major == 8 && (w.sm_minor == 0 || w.sm_minor == 6)) {
                    dn_ok = amp86::launch_amp86_tc(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, lw.wffn_down.n_out, T, w.stream, tc16_bm_mode);
                }
                if (!dn_ok && ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor)) {
                    dn_ok = ada_sm89::launch_ada_tc_dispatch(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, lw.wffn_down.n_out, T, tc16_bm_mode, w.stream);
                    if (dn_ok) maybe_apply_nvfp4_scale(w, lw.wffn_down, w.branch, T);
                }
                if (!dn_ok) {
                    dn_ok = glimmer_tc16_dispatch(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, lw.wffn_down.n_out, T, tc16_bm_mode, w.stream);
                }
                if (!dn_ok) {
                    dn_ok = glimmer_gemv_q8_1(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, lw.wffn_down.n_out, T, w.stream);
                }
                if (!dn_ok) {
                    throw std::runtime_error("r4 fused ffn_down failed on layer " + std::to_string(l));
                }
                if (time_dn) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[4].ms += ms; op_stats[4].calls += 1; op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                    if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                        qtype_stats[lw.wffn_down.qtype].ms += ms;
                        qtype_stats[lw.wffn_down.qtype].calls += 1;
                        qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                    }
                }
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                prof_op_cat = -1;
                return;
            }
        }
        if (can_fuse_dn && allow_tc16(w) && T >= 4 && T <= 32 &&
            !sm120_w2_handles_decode(w, lw.wffn_gate, T) &&
            lw.wffn_gate.sm86_tiled_kind == tiled86::kNone && lw.wffn_up.sm86_tiled_kind == tiled86::kNone &&
            lw.wffn_gate.qtype == 12 && lw.wffn_up.qtype == 12 &&
            lw.wffn_gate.n_out == ff_dim && lw.wffn_up.n_out == ff_dim &&
            !lw.wffn_gate.nvfp4_prepacked && !lw.wffn_up.nvfp4_prepacked) {
            if (ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor) && T >= 4 && T <= 32 &&
                w.ffn_q8_1 != nullptr && !is_float_qtype(lw.wffn_down.qtype) &&
                lw.wffn_down.nvfp4_scale == 1.0f && (ff_dim & 255) == 0) {
                const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
                if (!reuse_ffn_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wffn_gate.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (ada_sm89::launch_ada_tc_q4k_ffn_gu_swiglu_q8_1(
                        lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.q8_1, w.ffn_q8_1,
                        lw.wffn_gate.n_in, ff_dim, T, w.stream)) {
                    if (time_gu) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                        op_stats[3].ms += ms; op_stats[3].calls += 2; op_stats[3].bytes += btot;
                        qtype_stats[12].ms += ms; qtype_stats[12].calls += 2; qtype_stats[12].bytes += btot;
                    }
                    prof_op_cat = 4;
                    const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                    if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                    bool dn_ok = ada_sm89::launch_ada_tc_dispatch(
                        lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                        ff_dim, lw.wffn_down.n_out, T, tc16_bm_mode, w.stream);
                    if (!dn_ok) {
                        dn_ok = glimmer_tc16_dispatch(
                            lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                            ff_dim, lw.wffn_down.n_out, T, tc16_bm_mode, w.stream);
                    }
                    if (!dn_ok) {
                        throw std::runtime_error("ada fused ffn_down failed on layer " + std::to_string(l));
                    }
                    if (time_dn) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        op_stats[4].ms += ms; op_stats[4].calls += 1; op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                        if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                            qtype_stats[lw.wffn_down.qtype].ms += ms;
                            qtype_stats[lw.wffn_down.qtype].calls += 1;
                            qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                        }
                    }
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    prof_op_cat = -1;
                    return;
                }
            } else if (T >= 4 && T <= 16) {
                const bool zero_copy_q4k = (w.sm_major >= 8 && w.ffn_q8_1 != nullptr &&
                                            !is_float_qtype(lw.wffn_down.qtype) &&
                                            lw.wffn_down.nvfp4_scale == 1.0f && (ff_dim & 255) == 0);
                const bool time_gu = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_gu) cudaEventRecord(ev_op0.get(), w.stream);
                if (!reuse_ffn_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wffn_gate.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                void* q8_dst = zero_copy_q4k ? w.ffn_q8_1 : static_cast<void*>(w.ffn_act);
                if (tc16::launch_tc16_q4k_ffn_gu_swiglu_q8_1(
                        lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.q8_1, q8_dst,
                        lw.wffn_gate.n_in, ff_dim, T, w.stream)) {
                    if (time_gu) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        const double btot = static_cast<double>(lw.wffn_gate.bytes + lw.wffn_up.bytes);
                        op_stats[3].ms += ms; op_stats[3].calls += 2; op_stats[3].bytes += btot;
                        qtype_stats[12].ms += ms; qtype_stats[12].calls += 2; qtype_stats[12].bytes += btot;
                    }
                    if (zero_copy_q4k) {
                        prof_op_cat = 4;
                        const bool time_dn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                        if (time_dn) cudaEventRecord(ev_op0.get(), w.stream);
                        bool dn_ok = false;
                        if (lw.wffn_down.qtype == 12 && w.kv_part_o != nullptr && tc16_bm_mode == 0) {
                            dn_ok = tc16::launch_tc16_q4k_splitk(
                                lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                                ff_dim, lw.wffn_down.n_out, T, w.stream, 0, 0, use_q4k_group_repack);
                        }
                        if (!dn_ok && use_q4k_group_repack && lw.wffn_down.qtype == 12) {
                            const int eff_bm = (tc16_bm_mode != 0) ? tc16_bm_mode : 32;
                            dn_ok = tc16::launch_tc16_wide(
                                12, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, w.stream, eff_bm, true);
                        }
                        if (!dn_ok && lw.wffn_down.d_repack != nullptr && lw.wffn_down.repack_mode >= 0) {
                            dn_ok = r4::launch_r4_tc(
                                lw.wffn_down.repack_mode, lw.wffn_down.d_repack, w.ffn_q8_1, w.branch,
                                w.kv_part_o, w.kv_part_o_floats, ff_dim, lw.wffn_down.n_out, T,
                                w.sm_major, w.sm_minor, w.sm_count, w.stream);
                        }
                        if (!dn_ok) {
                            const int eff_bm = (tc16_bm_mode != 0) ? tc16_bm_mode : 32;
                            dn_ok = glimmer_tc16_dispatch(
                                lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, eff_bm, w.stream);
                        }
                        if (!dn_ok) {
                            dn_ok = glimmer_gemv_q8_1(
                                lw.wffn_down.qtype, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch,
                                ff_dim, lw.wffn_down.n_out, T, w.stream);
                        }
                        if (!dn_ok) {
                            throw std::runtime_error("tc16 zero-copy ffn_down failed on layer " + std::to_string(l));
                        }
                        if (time_dn) {
                            cudaEventRecord(ev_op1.get(), w.stream);
                            cudaEventSynchronize(ev_op1.get());
                            float ms = 0.0f;
                            cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                            op_stats[4].ms += ms; op_stats[4].calls += 1; op_stats[4].bytes += static_cast<double>(lw.wffn_down.bytes);
                            if (lw.wffn_down.qtype >= 0 && lw.wffn_down.qtype < 64) {
                                qtype_stats[lw.wffn_down.qtype].ms += ms;
                                qtype_stats[lw.wffn_down.qtype].calls += 1;
                                qtype_stats[lw.wffn_down.qtype].bytes += static_cast<double>(lw.wffn_down.bytes);
                            }
                        }
                        w.q8_1_valid = false;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                        prof_op_cat = -1;
                        return;
                    }
                    const size_t ffn_q8_bytes = static_cast<size_t>(T) * (static_cast<size_t>(ff_dim) >> 5) * 36u;
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.q8_1, w.ffn_act, ffn_q8_bytes, cudaMemcpyDeviceToDevice, w.stream));
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    ffn_fused_done = true;
                }
            }
        }
        bool reuse_dn = false;
        if (ffn_fused_done) {
            reuse_dn = true;
        } else {
            // Fused 2-matrix Volta (sm_70) v70 / tiles70 FFN Gate+Up (1 kernel launch, 1 activation read!).
            bool volta_gu_done = false;
            if (lw.wffn_gate.packed && lw.wffn_up.packed &&
                lw.wffn_gate.packed_q4k() == lw.wffn_up.packed_q4k() &&
                lw.wffn_gate.tiles_kind == lw.wffn_up.tiles_kind &&
                lw.wffn_gate.n_out == ff_dim && lw.wffn_up.n_out == ff_dim &&
                (T <= kMaxDraft || (T <= 256 && lw.wffn_gate.packed_q4k()))) {
                const void* wp[2] = { lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr };
                float* ys[2] = { w.ffn_g, w.ffn_u };
                const int ns[2] = { ff_dim, ff_dim };
                if (T == 1 && lw.wffn_gate.packed_q4k()) {
                    if (!reuse_ffn_q8) {
                        glimmer_quantize_q8_1(w.x_norm, w.q8_1, H, T, w.stream);
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                    }
                    v70::q4k_vec(2, wp, ys, ns, w.q8_1, H, w.stream);
                } else {
                    if (w.x_f16_fmt != ActBufFormat::Fp16Perm) {
                        v70::to_f16_perm(w.x_norm, w.x_f16, T * H, w.stream);
                        w.x_f16_fmt = ActBufFormat::Fp16Perm;
                        w.q8_1_valid = false;
                    }
                    if (T > kMaxDraft) {
                        v70::q4k_wide(2, wp, ys, ns, w.x_f16, H, T, w.stream, volta_target_blocks, w.dev);
                    } else if (lw.wffn_gate.packed_q4k()) {
                        v70::q4k_block(2, wp, ys, ns, w.x_f16, H, T, w.stream, volta_target_blocks, w.dev);
                    } else {
                        tiles70::block(static_cast<tiles70::Kind>(lw.wffn_gate.tiles_kind), 2, wp, ys, ns,
                                       w.x_f16, H, T, w.stream, volta_target_blocks, volta_tiles70_warps, w.dev);
                    }
                }
                ++dispatch_cnt.volta_fused;
                volta_gu_done = true;
            }
            if (!volta_gu_done) {
                project(w, lw.wffn_gate, w.x_norm, w.ffn_g, T, reuse_ffn_q8, is_batched_decode);
                project(w, lw.wffn_up, w.x_norm, w.ffn_u, T, true, is_batched_decode);
            }
            if (can_fuse_dn_nvfp4 &&
                nvfp4lt::launch_swiglu_quant_nvfp4_lt(
                    w.ffn_g, w.ffn_u, T, ff_dim,
                    reinterpret_cast<uint8_t*>(w.x_f16), w.mxfp8_act_sf, w.stream)) {
                w.x_f16_fmt = ActBufFormat::NvFp4Lt;
                w.nvfp4_act_has_dyn_scale = false;
                w.q8_1_valid = false;
                reuse_dn = true;
            } else if (can_fuse_dn) {
                kernels::launch_swiglu_quant_q8_1(
                    w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * ff_dim, false, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                reuse_dn = true;
            } else {
                kernels::k_swiglu_inplace<<<(((T * ff_dim + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                    w.ffn_g, w.ffn_u, T * ff_dim);
            }
        }
        prof_op_cat = 4;
        project(w, lw.wffn_down, w.ffn_act, w.branch, T, reuse_dn, is_batched_decode);
        prof_op_cat = -1;
    }

    // #11340: GPU-streamed host FFN execution for prefill (T >= 16).
    // Streams raw quantized host FFN row-chunks through 2x 8 MiB ping-pong GPU staging buffers
    // on copy_in_stream overlapped with Tensor Core project() on w.stream (~25-70x faster than CPU prefill!).
    bool run_gpu_streamed_host_ffn(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                                   int T, int slot, bool is_batched_decode) {
        const auto& hf = lw.host_ffn;
        const int H = model.cfg.n_embd;
        if (!w.d_ffn_stage[0] || !w.d_ffn_stage[1] || w.ffn_stage_bytes == 0) return false;
        const size_t gu_stride = std::max(hf.gate_row_stride, hf.up_row_stride);
        if (gu_stride == 0 || hf.down_row_stride == 0) return false;

        int gu_chunk = std::min(static_cast<int>(w.ffn_stage_bytes / gu_stride) & ~63,
                                (model.cfg.n_ff / 2) & ~63);
        int dn_chunk = std::min(static_cast<int>(w.ffn_stage_bytes / hf.down_row_stride) & ~63,
                                model.cfg.n_ff & ~63);
        if (gu_chunk < 64 || dn_chunk < 64) return false;

        // Arena A (w.ffn_act) and Arena B (w.ffn_u / w.branch) are distinct buffers of size [max_t, I].
        // Run the host FFN slice FIRST so Arena B is 100% free for non-aliasing tmp_g/tmp_u/tmp_dn,
        // then run run_gpu_ffn_slice SECOND (which writes w.branch without touching w.d_y_cpu[slot]).

        // 1. Stream gate + up row-chunks -> w.ffn_act (Arena A) using Arena B for tmp_g and tmp_u.
        bool stage_busy[2] = {false, false};
        bool x_q8_ready = false;
        for (int r0 = 0; r0 < hf.cpu_ff; r0 += gu_chunk) {
            const int cur_r = std::min(gu_chunk, hf.cpu_ff - r0);
            const size_t g_bytes = static_cast<size_t>(cur_r) * hf.gate_row_stride;
            const size_t u_bytes = static_cast<size_t>(cur_r) * hf.up_row_stride;
            float* tmp_g = w.ffn_u;
            float* tmp_u = w.ffn_u + static_cast<size_t>(T) * static_cast<size_t>(cur_r);

            if (stage_busy[0]) {
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_ffn_stage_done[0].get(), 0));
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_ffn_stage[0], hf.gate.data() + static_cast<size_t>(r0) * hf.gate_row_stride,
                g_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_ready[0].get(), w.copy_in_stream));

            if (stage_busy[1]) {
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_ffn_stage_done[1].get(), 0));
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_ffn_stage[1], hf.up.data() + static_cast<size_t>(r0) * hf.up_row_stride,
                u_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_ready[1].get(), w.copy_in_stream));

            GpuMatrix mg{};
            mg.d_ptr = w.d_ffn_stage[0];
            mg.qtype = hf.gate_qtype;
            mg.n_in = H;
            mg.n_out = cur_r;
            mg.bytes = g_bytes;
            mg.nvfp4_scale = hf.gate_nvfp4_scale;
            mg.device = w.dev;
            mg.owns_mem = false;

            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_ffn_stage_ready[0].get(), 0));
            project(w, mg, w.x_norm, tmp_g, T, x_q8_ready, is_batched_decode);
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_done[0].get(), w.stream));
            stage_busy[0] = true;
            x_q8_ready = true;

            GpuMatrix mu{};
            mu.d_ptr = w.d_ffn_stage[1];
            mu.qtype = hf.up_qtype;
            mu.n_in = H;
            mu.n_out = cur_r;
            mu.bytes = u_bytes;
            mu.nvfp4_scale = hf.up_nvfp4_scale;
            mu.device = w.dev;
            mu.owns_mem = false;

            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_ffn_stage_ready[1].get(), 0));
            project(w, mu, w.x_norm, tmp_u, T, true, is_batched_decode);
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_done[1].get(), w.stream));
            stage_busy[1] = true;

            const int total_elems = T * cur_r;
            k_swiglu_scatter_cols<<<(total_elems + 255) / 256, 256, 0, w.stream>>>(
                tmp_g, tmp_u, w.ffn_act, T, cur_r, hf.cpu_ff, r0);
        }

        // 2. Stream down row-chunks: w.ffn_act (Arena A) -> tmp_dn (Arena B) -> w.d_y_cpu[slot] [T, H].
        bool act_q8_ready = false;
        int chunk_idx = 0;
        for (int r0 = 0; r0 < H; r0 += dn_chunk, ++chunk_idx) {
            const int cur_r = std::min(dn_chunk, H - r0);
            const size_t d_bytes = static_cast<size_t>(cur_r) * hf.down_row_stride;
            const int s = chunk_idx & 1;

            if (stage_busy[s]) {
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_ffn_stage_done[s].get(), 0));
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_ffn_stage[s], hf.down.data() + static_cast<size_t>(r0) * hf.down_row_stride,
                d_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_ready[s].get(), w.copy_in_stream));

            GpuMatrix md{};
            md.d_ptr = w.d_ffn_stage[s];
            md.qtype = hf.down_qtype;
            md.n_in = hf.cpu_ff;
            md.n_out = cur_r;
            md.bytes = d_bytes;
            md.nvfp4_scale = hf.down_nvfp4_scale;
            md.device = w.dev;
            md.owns_mem = false;

            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_ffn_stage_ready[s].get(), 0));
            project(w, md, w.ffn_act, w.ffn_u, T, act_q8_ready, is_batched_decode);
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_ffn_stage_done[s].get(), w.stream));
            stage_busy[s] = true;
            act_q8_ready = true;

            const int total_elems = T * cur_r;
            k_scatter_cols<<<(total_elems + 255) / 256, 256, 0, w.stream>>>(
                w.ffn_u, w.d_y_cpu[slot], T, cur_r, H, r0);
        }

        // Ensure copy_in_stream will not race with next layer's use of staging buffers.
        for (int s = 0; s < 2; ++s) {
            if (stage_busy[s]) {
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_ffn_stage_done[s].get(), 0));
            }
        }

        // 3. Compute GPU-resident FFN slice SECOND (w.x_norm is untouched; writes w.branch without touching w.d_y_cpu[slot]).
        if (hf.gpu_ff > 0) {
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
            run_gpu_ffn_slice(w, l, lw, T, hf.gpu_ff, is_batched_decode);
        }
        return true;
    }

    void run_ffn_and_post_norm(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                               int T, const float* next_w, bool is_batched_decode,
                               bool emit_next_q8 = false) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const bool cvec_layer = cvec_active &&
                                l < static_cast<int>(cvec_s_host.size()) &&
                                cvec_s_host[static_cast<size_t>(l)] != 0.0f;
        const float cvec_s = cvec_layer ? cvec_s_host[static_cast<size_t>(l)] : 0.0f;
        const float* cvec_dir = cvec_layer ? (w.cvec_dir + static_cast<size_t>(l) * static_cast<size_t>(H))
                                           : nullptr;
        auto post_ffn_norm = [&](const float* branch, bool emit_q8) {
            if (cvec_layer) {
                kernels::launch_residual_cvec_rmsnorm(
                    w.res, branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    emit_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                    T, H, cfg.post_norm_eps, cfg.rms_eps,
                    cvec_dir, cvec_s, cvec_mode == 0 ? 1 : 0, w.stream);
            } else if (emit_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
            }
            w.q8_1_valid = emit_q8;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
        };

        if (!lw.host_ffn.active()) {
            run_gpu_ffn_slice(w, l, lw, T, cfg.n_ff, is_batched_decode);
            const bool next_is_w2 = (l + 1 < cfg.n_layers) &&
                sm120_w2_handles_decode(w, model.layers[l + 1].wq, T);
            if (!cvec_layer && w.sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) && next_is_w2 &&
                w.sm120_w2.residual_norm_q8(w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                                            T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                return;
            }
            post_ffn_norm(w.branch, emit_next_q8);
            return;
        }

        // Hybrid CPU+GPU overlapped FFN execution (2 private non-aliased slots!).
        const auto& hf = lw.host_ffn;
        const int slot = l & 1;

        // #11340: For prefill / multi-token batches (T >= 16), streaming raw quantized host FFN chunks
        // over PCIe to GPU Tensor Cores is 25-70x faster than CPU FFN!
        static const bool force_cpu_prefill =
            (std::getenv("STRATA_GLIMMER_CPU_FFN_PREFILL") != nullptr &&
             std::atoi(std::getenv("STRATA_GLIMMER_CPU_FFN_PREFILL")) != 0);
        if (!force_cpu_prefill && T >= 16 && run_gpu_streamed_host_ffn(w, l, lw, T, slot, is_batched_decode)) {
            const float* branch_ptr = w.branch;
            if (hf.gpu_ff > 0) {
                kernels::k_add<<<(T * H + 255) / 256, 256, 0, w.stream>>>(w.branch, w.d_y_cpu[slot], T * H);
            } else {
                branch_ptr = w.d_y_cpu[slot];
            }
            if (emit_next_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, branch_ptr, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            }
            return;
        }

        const size_t x_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);

        // 1. Kick off async D2H of normalized X on copy_out_stream.
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_x_ready.get(), w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_out_stream, w.ev_x_ready.get(), 0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.h_ffn_x[slot].get(), w.x_norm, x_bytes, cudaMemcpyDeviceToHost, w.copy_out_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_d2h_done.get(), w.copy_out_stream));

        // 2. Submit GPU FFN slice concurrently on w.stream while D2H + CPU FFN execute!
        if (hf.gpu_ff > 0) {
            run_gpu_ffn_slice(w, l, lw, T, hf.gpu_ff, is_batched_decode);
        }

        // 3. Wait for D2H X (and ensure previous H2D from h_ffn_y[slot] finished), then compute CPU FFN slice.
        GLIMMER_CUDA_CHECK(cudaEventSynchronize(w.ev_d2h_done.get()));
        if (w.slot_h2d_pending[slot]) {
            GLIMMER_CUDA_CHECK(cudaEventSynchronize(w.ev_h2d_slot_done[slot].get()));
            w.slot_h2d_pending[slot] = false;
        }

        const size_t need_mid = static_cast<size_t>(T) * static_cast<size_t>(hf.cpu_ff);
        if (w.cpu_ffn_act_mid.size() < need_mid) w.cpu_ffn_act_mid.resize(need_mid);

        CpuFfnSliceParams p{};
        p.x_f32 = w.h_ffn_x[slot].get();
        p.T = T;
        p.n_embd = H;
        p.c_groups = hf.n_cpu_groups;
        p.group_dim = HostFfnLayer::kGroupSize;
        p.gate = {hf.gate.data(), hf.gate_qtype, H, hf.cpu_ff, hf.gate_row_stride, hf.gate_nvfp4_scale};
        p.up   = {hf.up.data(),   hf.up_qtype,   H, hf.cpu_ff, hf.up_row_stride,   hf.up_nvfp4_scale};
        p.down = {hf.down.data(), hf.down_qtype, hf.cpu_ff, H, hf.down_row_stride, hf.down_nvfp4_scale};
        p.act_mid = w.cpu_ffn_act_mid.data();
        p.y_cpu   = w.h_ffn_y[slot].get();
        p.accumulate_y = false;
        cpu_ffn_prepare_x(p, w.cpu_ffn_x_act);
        p.x_act = &w.cpu_ffn_x_act;
        // Pre-size shared act_mid quant buffer so Phase 1 workers quantize their own 256-elem groups in L1 before barrier!
        w.cpu_ffn_a_act.T = T;
        w.cpu_ffn_a_act.K = hf.cpu_ff;
        w.cpu_ffn_a_act.f32 = nullptr;
        const bool need_q80_down = (hf.down_qtype == kQTypeQ4_0 || hf.down_qtype == kQTypeQ4_1 ||
                                    hf.down_qtype == kQTypeQ5_0 || hf.down_qtype == kQTypeQ5_1 ||
                                    hf.down_qtype == kQTypeQ8_0 || hf.down_qtype == kQTypeIQ4_NL ||
                                    hf.down_qtype == kQTypeMXFP4 || hf.down_qtype == kQTypeNVFP4 ||
                                    hf.down_qtype == kQTypeQ2_0);
        const bool need_q8k_down = (hf.down_qtype == kQTypeQ2_K || hf.down_qtype == kQTypeQ3_K ||
                                    hf.down_qtype == kQTypeQ4_K || hf.down_qtype == kQTypeQ5_K ||
                                    hf.down_qtype == kQTypeQ6_K || hf.down_qtype == kQTypeIQ2_XXS ||
                                    hf.down_qtype == kQTypeIQ2_XS || hf.down_qtype == kQTypeIQ3_XXS ||
                                    hf.down_qtype == kQTypeIQ1_S || hf.down_qtype == kQTypeIQ3_S ||
                                    hf.down_qtype == kQTypeIQ2_S || hf.down_qtype == kQTypeIQ4_XS ||
                                    hf.down_qtype == kQTypeIQ1_M);
        w.cpu_ffn_a_act.has_q80 = need_q80_down;
        w.cpu_ffn_a_act.has_q8k = need_q8k_down;
        if (need_q80_down) {
            const size_t need_q80 = static_cast<size_t>(T) * static_cast<size_t>(hf.cpu_ff / 32);
            if (w.cpu_ffn_a_act.q80.size() < need_q80) w.cpu_ffn_a_act.q80.resize(need_q80);
        }
        if (need_q8k_down) {
            const size_t need_q8k = static_cast<size_t>(T) * static_cast<size_t>(hf.cpu_ff / 256);
            if (w.cpu_ffn_a_act.q8k.size() < need_q8k) w.cpu_ffn_a_act.q8k.resize(need_q8k);
        }
        p.a_act = &w.cpu_ffn_a_act;
        p.barrier_fn = &HostFfnPool::barrier_trampoline;
        p.barrier_ctx = host_ffn_pool.get();

        HostJobTag tag{};
        tag.request_id = host_job_req_id;
        tag.layer = l;
        tag.slot = slot;
        tag.epoch = host_ffn_pool->current_epoch();
        host_ffn_pool->dispatch(tag, [&](int wid, int nw) {
            cpu_ffn_slice_worker(p, wid, nw);
        });

        // 4. Async H2D of Y_cpu into private d_y_cpu[slot] on copy_in_stream (after previous GPU read finished).
        if (w.slot_y_consumed_pending[slot]) {
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.copy_in_stream, w.ev_cpu_y_consumed[slot].get(), 0));
            w.slot_y_consumed_pending[slot] = false;
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_y_cpu[slot], w.h_ffn_y[slot].get(), x_bytes, cudaMemcpyHostToDevice, w.copy_in_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_h2d_done.get(), w.copy_in_stream));
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_h2d_slot_done[slot].get(), w.copy_in_stream));
        w.slot_h2d_pending[slot] = true;

        // 5. Sum Y_gpu + Y_cpu BEFORE post_ffw_norm (post_norm_eps = 1e-8f).
        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, w.ev_h2d_done.get(), 0));
        const float* branch_ptr = w.branch;
        if (hf.gpu_ff > 0) {
            kernels::k_add<<<(T * H + 255) / 256, 256, 0, w.stream>>>(w.branch, w.d_y_cpu[slot], T * H);
        } else {
            branch_ptr = w.d_y_cpu[slot];
        }
        post_ffn_norm(branch_ptr, emit_next_q8);
        GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_cpu_y_consumed[slot].get(), w.stream));
        w.slot_y_consumed_pending[slot] = true;
    }

    // ---- Solo Attention Helper (All 6 KV Formats + Stacked wkv + Split-KV + TC Flash Prefill) ----

    void write_solo_kv_only(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                            int T, bool use_rope, int kv_cap, KvMode lkv, kernels::KvCacheFmt lfmt,
                            bool kv_stacked) {
        const auto& cfg = model.cfg;
        const int n_head_l = local_n_head();
        const int n_kv_l = local_n_kv();
        const int hm_cap = (kv_headmajor_fp16 && !use_rope && lkv == KvMode::Fp16) ? max_ctx : 0;
        void* ck_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[l]) : static_cast<void*>(w.cache_k8[l]);
        void* cv_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[l]) : static_cast<void*>(w.cache_v8[l]);
        if (kv_stacked) {
            kernels::launch_qk_norm_rope_kv_stacked(
                lfmt, nullptr, w.k, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck_ptr, cv_ptr, w.d_pos, T, n_head_l, n_kv_l, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, w.stream, true, hm_cap);
            return;
        }
        const dim3 g(static_cast<unsigned>(n_kv_l), static_cast<unsigned>(T));
        const unsigned blk = static_cast<unsigned>(cfg.head_dim / 2);
        switch (lkv) {
            case KvMode::Q8_0:
                kernels::k_qk_norm_rope_kv8<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k8[l], w.cache_v8[l], w.d_pos,
                    n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q5_0:
                kernels::k_qk_norm_rope_kvq<true><<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q4_0:
                kernels::k_qk_norm_rope_kvq<false><<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Q4_1:
                kernels::k_qk_norm_rope_kv_q4_1<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::NvFp4:
                kernels::k_qk_norm_rope_kv_nvfp4<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                    w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap);
                break;
            case KvMode::Fp16:
            default:
                kernels::k_qk_norm_rope_kv<<<g, blk, 0, w.stream>>>(
                    nullptr, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                    n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true, hm_cap);
                break;
        }
    }

    void run_solo_attention(DeviceWorkspace& w, int l, const GlimmerLayerWeights& lw,
                            int T, bool use_rope, int sw_win, int kv_cap,
                            KvMode lkv, kernels::KvCacheFmt lfmt, bool kv_stacked, float attn_scale) {
        const auto& cfg = model.cfg;
        const int n_head_l = local_n_head();
        const int n_kv_l = local_n_kv();
        const int hm_cap = (kv_headmajor_fp16 && !use_rope && lkv == KvMode::Fp16) ? max_ctx : 0;
        void* ck_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_k[l]) : static_cast<void*>(w.cache_k8[l]);
        void* cv_ptr = (lkv == KvMode::Fp16) ? static_cast<void*>(w.cache_v[l]) : static_cast<void*>(w.cache_v8[l]);

        // 1. QK-norm + RoPE + KV write.
        const int32_t* td_ptr = active_tree_verify ? w.df_tree_depth : nullptr;
        const uint16_t* tm_ptr = active_tree_verify ? w.df_tree_mask : nullptr;
        if (kv_stacked) {
            kernels::launch_qk_norm_rope_kv_stacked(
                lfmt, w.q, w.k, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck_ptr, cv_ptr, w.d_pos, T, n_head_l, n_kv_l, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, w.stream, true, hm_cap, td_ptr);
        } else {
            const dim3 g(static_cast<unsigned>(n_head_l + n_kv_l), static_cast<unsigned>(T));
            const unsigned blk = static_cast<unsigned>(cfg.head_dim / 2);
            switch (lkv) {
                case KvMode::Q8_0:
                    kernels::k_qk_norm_rope_kv8<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k8[l], w.cache_v8[l], w.d_pos,
                        n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true, td_ptr);
                    break;
                case KvMode::Q5_0:
                    kernels::k_qk_norm_rope_kvq<true><<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true, td_ptr);
                    break;
                case KvMode::Q4_0:
                    kernels::k_qk_norm_rope_kvq<false><<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true, td_ptr);
                    break;
                case KvMode::Q4_1:
                    kernels::k_qk_norm_rope_kv_q4_1<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true, td_ptr);
                    break;
                case KvMode::NvFp4:
                    kernels::k_qk_norm_rope_kv_nvfp4<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        reinterpret_cast<uint8_t*>(w.cache_k8[l]), reinterpret_cast<uint8_t*>(w.cache_v8[l]),
                        w.d_pos, n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true, td_ptr);
                    break;
                case KvMode::Fp16:
                default:
                    kernels::k_qk_norm_rope_kv<<<g, blk, 0, w.stream>>>(
                        w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                        w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                        n_head_l, n_kv_l, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, kv_cap, true, hm_cap, td_ptr);
                    break;
            }
        }

        // 2. Attention compute (Task 18c sm_120a GQA128 / 419-TFLOPS FA2 TC prefill / 16:1 GQA TC Split-K / fallbacks).
        // 2-hm. Task 18c: Blackwell native sm_120a GQA-128 FP16 head-major global NoPE decode/verify (`kv_fp16_q8_sm120.cuh`).
        if (!active_tree_verify && hm_cap > 0 && T >= 1 && T <= 32) {
            const int hm_len = std::min(hm_cap, std::max(cur_pos0 + T, cur_hm_len));
            if (w.sm120_w2.launch_gqa128_fp16(
                    w.cache_k[l], w.cache_v[l], hm_cap, hm_len, 0, w.d_pos,
                    T, n_head_l, n_kv_l, /*token_major=*/true,
                    w.q, attn_scale, w.attn_out, w.stream, pdl::is_enabled())) {
                return;
            }
        }
        const bool gqa16_std = (cfg.head_dim == 128 && n_kv_l > 0 && n_head_l == 16 * n_kv_l);
        const bool do_split = use_kv_split && w.kv_part_o != nullptr && T >= 1 && T <= kMaxDraft && gqa16_std && hm_cap == 0;
        const int bw_big_t1_splits = (w.sm_major >= 12 && w.sm_count >= 128 &&
                                      fatc::available(w.sm_major, w.sm_minor) &&
                                      fatc::supports_kv_fmt(static_cast<int>(lfmt)))
                                         ? 85
                                         : kv_splits_t1;
        const int splits = (T == 1)
                               ? ((sw_win > 0 && sw_win <= 2048) ? std::min(kv_splits_t1, 8) : bw_big_t1_splits)
                               : ((sw_win > 0 && sw_win <= 2048) ? std::min(kv_splits_t16, 8) : kv_splits_t16);
        const dim3 g1(static_cast<unsigned>(n_kv_l), static_cast<unsigned>((T + 1) / 2), static_cast<unsigned>(splits));

        // 2a-ada. Cleanroom Non-TMA Ada sm_89 L2-Grouped FlashAttention-2 Prefill (128 SMs, 72 MB L2).
        if (T > 16 && gqa16_std && hm_cap == 0 &&
            ada_attn::available(w.sm_major, w.sm_minor) &&
            ada_attn::supports_kv_fmt(static_cast<int>(lfmt))) {
            if (ada_attn::launch_ada_attn_prompt_sm89(
                    static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr, w.attn_out,
                    w.d_pos, T, n_head_l, n_kv_l, cfg.head_dim,
                    sw_win, kv_cap, attn_scale, w.sm_major, w.sm_minor, w.stream)) {
                return;
            }
        }
        // 2a. SM80+ Tensor-Core FlashAttention-2 Prefill (Fp16 / Q8_0 / Q4_1 / NvFp4; BN=32 SWA, BN=64 Global).
        if (!active_tree_verify && (T > 16 || hm_cap > 0) && gqa16_std &&
            fatc::available(w.sm_major, w.sm_minor) &&
            fatc::supports_kv_fmt(static_cast<int>(lfmt))) {
            const int end_tokens = std::min(max_ctx, std::max(cur_pos0 + T, T));
            const size_t stage_half_bytes =
                static_cast<size_t>(end_tokens) * static_cast<size_t>(n_kv_l) * static_cast<size_t>(cfg.head_dim) * sizeof(__half);
            if (hm_cap == 0 && T > 64 && end_tokens > 1024 && sw_win == 0 && lfmt != kernels::KvCacheFmt::Fp16 &&
                w.tile_deq_buf != nullptr && w.tile_deq_pool_bytes >= 2u * stage_half_bytes &&
                (w.branch == nullptr || !fatc::prefill_bm128_ready())) {
                auto* stage_k = reinterpret_cast<__half*>(w.tile_deq_buf);
                auto* stage_v = reinterpret_cast<__half*>(w.tile_deq_buf + stage_half_bytes);
                if (fatc::launch_stage_kv_to_fp16(
                        static_cast<int>(lfmt), ck_ptr, cv_ptr, stage_k, stage_v,
                        w.d_pos, end_tokens, T, n_kv_l, w.stream) &&
                    fatc::launch_flash_prefill_gqa16_tc(
                        fatc::kKvFp16, w.q, stage_k, stage_v, w.attn_out,
                        w.d_pos, T, n_head_l, n_kv_l, cfg.head_dim,
                        0, end_tokens, attn_scale, w.sm_major, w.stream, 0, w.sm_minor)) {
                    return;
                }
            }
            const size_t tok_bytes = 2u * static_cast<size_t>(n_kv_l) * static_cast<size_t>(cfg.head_dim) * sizeof(__half);
            const int seg_tokens = static_cast<int>(std::min<size_t>(w.tile_deq_pool_bytes / tok_bytes, 1u << 30)) & ~63;
            if (hm_cap == 0 && T > 64 && end_tokens > 1024 && sw_win == 0 && lfmt != kernels::KvCacheFmt::Fp16 &&
                w.tile_deq_buf != nullptr && w.branch != nullptr && seg_tokens >= 1024 &&
                fatc::prefill_bm128_ready()) {
                auto* stage_k = reinterpret_cast<__half*>(w.tile_deq_buf);
                auto* stage_v = stage_k + static_cast<size_t>(seg_tokens) * n_kv_l * cfg.head_dim;
                float* st_m = w.branch;
                float* st_l = w.branch + static_cast<size_t>(T) * n_head_l;
                bool seg_ok = true;
                for (int s0 = 0; s0 < end_tokens; s0 += seg_tokens) {
                    const int s1 = std::min(end_tokens, s0 + seg_tokens);
                    if (!fatc::launch_stage_kv_to_fp16(
                            static_cast<int>(lfmt), ck_ptr, cv_ptr, stage_k, stage_v,
                            w.d_pos, s1 - s0, T, n_kv_l, w.stream, s0) ||
                        !fatc::launch_flash_prefill_gqa16_seg(
                            w.q, stage_k, stage_v, w.attn_out, st_m, st_l, w.d_pos, T,
                            n_head_l, n_kv_l, cfg.head_dim, s0, s1, s1 == end_tokens,
                            attn_scale, w.stream)) {
                        // GL-01 (#11640/#11902): Never fail a long prompt on segmented staging error;
                        // clear sticky error, log once per device, and fall through to direct packed-KV attention.
                        (void)cudaGetLastError();
                        static std::atomic<uint32_t> seg_warn_mask{0u};
                        const uint32_t bit = (w.dev >= 0 && w.dev < 32) ? (1u << w.dev) : 1u;
                        if ((seg_warn_mask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
                            std::fprintf(stderr,
                                         "[glimmer] segmented KV prefill attention failed on dev %d (kv_fmt=%d, T=%d, end=%d, seg=%d..%d); "
                                         "falling back to direct packed-KV attention\n",
                                         w.dev, static_cast<int>(lfmt), T, end_tokens, s0, s1);
                        }
                        seg_ok = false;
                        break;
                    }
                }
                if (seg_ok) return;
            }
            if (fatc::launch_flash_prefill_gqa16_tc(
                    static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr, w.attn_out,
                    w.d_pos, T, n_head_l, n_kv_l, cfg.head_dim,
                    sw_win, kv_cap, attn_scale, w.sm_major, w.stream, hm_cap, w.sm_minor)) {
                return;
            }
        }
        // 2b. SM80+ 16:1 GQA Tensor-Core Split-K Decode & Verify (M=16 fills 100% of m16n8k16 even at T=1!).
        if (do_split &&
            fatc::available(w.sm_major, w.sm_minor) &&
            fatc::supports_kv_fmt(static_cast<int>(lfmt))) {
            if (fatc::launch_gqa16_splitk_tc(
                    static_cast<int>(lfmt), w.q, ck_ptr, cv_ptr,
                    w.kv_part_o, w.kv_part_m, w.kv_part_l, w.d_pos,
                    T, n_head_l, n_kv_l, cfg.head_dim,
                    sw_win, kv_cap, true, attn_scale, splits, w.sm_major, w.stream,
                    0, w.sm_minor, tm_ptr, td_ptr)) {
                if (splits > 64) {
                    fatc::launch_gqa_split_reduce_wide(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, n_head_l, splits, w.stream);
                } else {
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, n_head_l, cfg.head_dim, splits, splits, w.stream);
                }
                return;
            }
        }
        if (!tree_verify_kv_fallback_allowed(active_tree_verify, lkv) &&
            !(w.volta_split70_ok && lkv == KvMode::Q8_0 && do_split && T >= 1 && T <= kMaxDraft)) {
            throw std::runtime_error(
                "DFlash-2 tree verify requires TC split-K attention for quantized KV mode " +
                std::string(kv_mode_name(lkv)));
        }

        switch (lkv) {
            case KvMode::Q8_0: {
                if (w.sm_major >= 8 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_tc_prefill_q8<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(cfg.n_kv)), 128, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (w.volta_prefill70_ok && T > 16 && gqa16_std) {
                    kernels::k_prefill_attention70<true><<<dim3(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(cfg.n_kv)),
                                                           kernels::prefill70::kWarps * 32,
                                                           kernels::prefill70::kSmemBytes, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, kv_cap, attn_scale);
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                } else if (enable_kv_flash_fp32 && w.sm_major < 8 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_q8<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    if (w.volta_split70_ok && T >= 1 && T <= kMaxDraft) {
                        const dim3 g1_v70(static_cast<unsigned>((T + 7) / 8),
                                          static_cast<unsigned>(cfg.n_kv),
                                          static_cast<unsigned>(splits));
                        kernels::k_split_attention70<true, 8, 16, true><<<g1_v70, 256,
                                                                          kernels::split70::smem_bytes(8), w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, kv_cap, attn_scale, splits,
                            td_ptr, tm_ptr);
                        GLIMMER_CUDA_CHECK(cudaGetLastError());
                    } else if (use_kv_split_rs && !active_tree_verify) {
                        ++dispatch_cnt.kv_split_rs;
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_q8_split_s1_rs<true><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        } else {
                            kernels::k_gqa_attention_q8_split_s1_rs<false><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        }
                    } else if (use_fast_exp2) {
                        kernels::k_gqa_attention_q8_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q8_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k8[l], w.cache_v8[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_q8_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q5_0: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (w.sm_major >= 8 && T > 16 && gqa16_std) {
                    if (use_kvq_tc_split && T > 64) {
                        kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<true><<<dim3(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(cfg.n_kv)), 256, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    } else {
                        kernels::k_gqa_flash_tc_prefill_kvq<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(cfg.n_kv)), 128, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    }
                } else if (enable_kv_flash_fp32 && w.sm_major < 8 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_kvq<true><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    const bool use_tc = use_kvq_tc_split && w.sm_major >= 8 && T >= 4;
                    const int s2_splits = use_tc
                        ? ((sw_win > 0 && sw_win <= 2048)
                               ? std::min((w.sm_count > 0 ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                                                 w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                                                          : kv_splits_t16),
                                          16)
                               : (w.sm_count > 0 ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                                        w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                                                 : kv_splits_t16))
                        : splits;
                    if (use_tc) {
                        const dim3 g1_tc(static_cast<unsigned>(cfg.n_kv), static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(s2_splits));
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, true><<<g1_tc, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, s2_splits);
                        } else {
                            kernels::k_gqa_attention_kvq_tc_split_s1<true, 8, false><<<g1_tc, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, s2_splits);
                        }
                    } else if (use_fast_exp2) {
                        kernels::k_gqa_attention_kvq_split_s1<true, 2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_kvq_split_s1<true, 2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, s2_splits, s2_splits, w.stream);
                } else {
                    kernels::k_gqa_attention_kvq_w<true><<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q4_0: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (w.sm_major >= 8 && T > 16 && gqa16_std) {
                    if (use_kvq_tc_split) {
                        kernels::k_gqa_flash_tc_prefill_kvq_q8t_async<false><<<dim3(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(cfg.n_kv)), 256, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    } else {
                        kernels::k_gqa_flash_tc_prefill_kvq<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(cfg.n_kv)), 128, 0, w.stream>>>(
                            w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    }
                } else if (enable_kv_flash_fp32 && w.sm_major < 8 && T > 16 && gqa16_std) {
                    kernels::k_gqa_flash_prefill_kvq<false><<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                } else if (do_split) {
                    const bool use_tc = use_kvq_tc_split && w.sm_major >= 8 && T >= 4;
                    const int s2_splits = use_tc
                        ? ((sw_win > 0 && sw_win <= 2048)
                               ? std::min((w.sm_count > 0 ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                                                 w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                                                          : kv_splits_t16),
                                          16)
                               : (w.sm_count > 0 ? std::max(1, std::min(DeviceWorkspace::kMaxKvSplits,
                                                                        w.sm_count / std::max(1, cfg.n_kv * ((T + 7) / 8))))
                                                 : kv_splits_t16))
                        : splits;
                    if (use_tc) {
                        const dim3 g1_tc(static_cast<unsigned>(cfg.n_kv), static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(s2_splits));
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, true><<<g1_tc, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, s2_splits);
                        } else {
                            kernels::k_gqa_attention_kvq_tc_split_s1<false, 8, false><<<g1_tc, 256, 0, w.stream>>>(
                                w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, s2_splits);
                        }
                    } else if (use_fast_exp2) {
                        kernels::k_gqa_attention_kvq_split_s1<false, 2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_kvq_split_s1<false, 2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, s2_splits, s2_splits, w.stream);
                } else {
                    kernels::k_gqa_attention_kvq_w<false><<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Q4_1: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (T > 16) {
                    kernels::launch_gqa_flash_prefill_q4_1(
                        w.q, ck, cv, w.attn_out, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, w.sm_major, w.stream);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_q4_1_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_q4_1_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_q4_1_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::NvFp4: {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                if (T > 16) {
                    kernels::launch_gqa_flash_prefill_nvfp4(
                        w.q, ck, cv, w.attn_out, w.d_pos, T,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale, w.sm_major, w.stream);
                } else if (do_split) {
                    if (use_fast_exp2) {
                        kernels::k_gqa_attention_nvfp4_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    } else {
                        kernels::k_gqa_attention_nvfp4_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_nvfp4_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale);
                }
                break;
            }
            case KvMode::Fp16:
            default: {
                if (T > 16 && gqa16_std) {
                    if (w.sm_major >= 8) {
                        if (flags.pf_q8tile) {
                            static bool smem_cfg_done[64] = {};
                            if (w.dev >= 0 && w.dev < 64 && !smem_cfg_done[w.dev]) {
                                cudaFuncSetAttribute(
                                    kernels::k_gqa_flash_tc_prefill_q8t_async,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
                                smem_cfg_done[w.dev] = true;
                            }
                            kernels::k_gqa_flash_tc_prefill_q8t_async<<<dim3(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(cfg.n_kv)), 256, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                        } else {
                            kernels::k_gqa_flash_tc_prefill<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(cfg.n_kv)), 128, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                        }
                    } else if (w.volta_prefill70_ok) {
                        kernels::k_prefill_attention70<false><<<dim3(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(cfg.n_kv)),
                                                                kernels::prefill70::kWarps * 32,
                                                                kernels::prefill70::kSmemBytes, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, kv_cap, attn_scale);
                        GLIMMER_CUDA_CHECK(cudaGetLastError());
                    } else {
                        kernels::k_gqa_flash_prefill<<<dim3(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(2 * cfg.n_kv)), 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, attn_scale);
                    }
                } else if (do_split) {
                    if (w.volta_split70_ok && T >= 1 && T <= kMaxDraft) {
                        const dim3 g1_v70(static_cast<unsigned>((T + 7) / 8),
                                          static_cast<unsigned>(cfg.n_kv),
                                          static_cast<unsigned>(splits));
                        kernels::k_split_attention70<false, 8, 16, true><<<g1_v70, 256,
                                                                           kernels::split70::smem_bytes(8), w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, kv_cap, attn_scale, splits,
                            td_ptr, tm_ptr);
                        GLIMMER_CUDA_CHECK(cudaGetLastError());
                    } else if (use_kv_split_rs && !active_tree_verify) {
                        ++dispatch_cnt.kv_split_rs;
                        if (use_fast_exp2) {
                            kernels::k_gqa_attention_fp16_split_s1_rs<true><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        } else {
                            kernels::k_gqa_attention_fp16_split_s1_rs<false><<<g1, 256, 0, w.stream>>>(
                                w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                                w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits);
                        }
                    } else if (use_fast_exp2) {
                        kernels::k_gqa_attention_fp16_split_s1<2, true><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits, 0, tm_ptr, td_ptr);
                    } else {
                        kernels::k_gqa_attention_fp16_split_s1<2, false><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, splits, 0, tm_ptr, td_ptr);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        T, cfg.n_head, cfg.head_dim, splits, splits, w.stream);
                } else {
                    kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(cfg.n_head), static_cast<unsigned>(T)), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, kv_cap, true, attn_scale, nullptr, tm_ptr, td_ptr);
                }
                break;
            }
        }
    }

    // ---- Emit Logits (Fused Softcap+Argmax vs Raw Softcapped) ----

    void emit_target_logits(DeviceWorkspace& w, int T, LogitMode logit_mode, bool is_batched_decode = false) {
        if (logit_mode == LogitMode::None) return;
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const bool all_rows = (logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax);
        const int logit_rows = all_rows ? T : 1;
        const float* logit_x = w.x_norm + (all_rows ? 0 : static_cast<size_t>(T - 1) * static_cast<size_t>(H));

        // Universal exact 2-stage bit-plane greedy argmax (100.000% identical to softcapped argmax since
        // tanh(x * scale / cap) * cap is strictly increasing for scale > 0).
        if (use_bitplane_head && cfg.logit_scale > 0.0f &&
            (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax)) {
            int32_t* out_ids = is_batched_decode ? w.d_batch_argmax : w.argmax_ids;
            const void* q8_ptr = ((all_rows || T == 1) && w.q8_1_valid) ? w.q8_1 : nullptr;
            const bool time_lm = prof_ops_active && ev_op0 && w.dev == 0 && logit_rows == prof_op_t_filter;
            if (time_lm) cudaEventRecord(ev_op0.get(), w.stream);
            if (bp_head.exact_argmax(model.output_weight.d_ptr, model.output_weight.qtype,
                                     model.output_weight.nvfp4_scale, logit_x, q8_ptr,
                                     logit_rows, out_ids, w.stream)) {
                if (time_lm) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    op_stats[5].ms += ms;
                    op_stats[5].calls += 1;
                    op_stats[5].bytes += static_cast<double>(bp_head.bytes());
                }
                return;
            }
        }

        const bool reuse_lm_q8 = (all_rows || T == 1) && w.q8_1_valid;
        prof_op_cat = 5;
        project(w, model.output_weight, logit_x, w.logits, logit_rows, reuse_lm_q8, is_batched_decode);
        prof_op_cat = -1;

        if (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax) {
            int32_t* out_ids = is_batched_decode ? w.d_batch_argmax : w.argmax_ids;
            kernels::launch_logits_epilogue_argmax(
                w.logits, w.topk_part, out_ids, logit_rows, cfg.vocab_size,
                cfg.logit_scale, cfg.logit_softcap, w.stream);
        } else {
            const int total = logit_rows * cfg.vocab_size;
            kernels::k_softcap_scale<<<(total + 255) / 256, 256, 0, w.stream>>>(
                w.logits, total, cfg.logit_scale, cfg.logit_softcap);
        }
    }

    bool next_lm_wants_q8_1(const DeviceWorkspace& w, int T, LogitMode logit_mode,
                            bool is_batched_decode) const noexcept {
        if (logit_mode == LogitMode::None) return false;
        const bool all_rows = (logit_mode == LogitMode::AllRaw || logit_mode == LogitMode::AllGreedyArgmax);
        if (!all_rows && T > 1) return false;
        const int logit_rows = all_rows ? T : 1;
        if (use_bitplane_head && model.cfg.logit_scale > 0.0f &&
            (logit_mode == LogitMode::LastGreedyArgmax || logit_mode == LogitMode::AllGreedyArgmax)) {
            return (logit_rows <= bphead::kMaxT) && ((model.cfg.n_embd & 31) == 0);
        }
        return will_use_q8_1_proj(w, model.output_weight, logit_rows, is_batched_decode);
    }

    // ---- Task 20: Dual-Blackwell TP=2 AllReduce & Forward Path ----

    void tp_allreduce_pair(float* x0, float* x1, int T, int H) {
        if (tp_ar.available() &&
            tp_ar.allreduce_f32_pair(x0, x1, T, H, ws[0].stream, ws[1].stream, pdl::is_enabled())) {
            return;
        }
        const size_t n = static_cast<size_t>(T) * static_cast<size_t>(H);
        const size_t bytes = n * sizeof(float);
        auto launch_add = [](int dev, float* dst, const float* src, size_t elems, cudaStream_t st) {
            const size_t n4 = elems >> 2;
            const unsigned blocks = static_cast<unsigned>(
                std::min<size_t>(1024u, std::max<size_t>(1u, (n4 + 255u) / 256u)));
            GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
            k_tp_add_inplace_f32<<<blocks, 256, 0, st>>>(dst, src, elems);
        };
        // #12392: Zero-host-sync GPU-async AllReduce on Ampere/Ada/Hopper/non-sm120 2-GPU TP=2.
        // Reuses dead ws[r].x_norm (kMaxChunk * H floats) as peer receive buffer; IEEE-754 exact (a+b == b+a).
        if (!tp_force_sync_host && ws[0].x_norm != nullptr && ws[1].x_norm != nullptr &&
            ev_tp_d2h[0].get() != nullptr && ev_tp_h2d[0].get() != nullptr) {
            if (p2p_ok) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tp_d2h[0].get(), ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tp_d2h[1].get(), ws[1].stream));

                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[0].stream, ev_tp_d2h[1].get(), 0));
                GLIMMER_CUDA_CHECK(cudaMemcpyPeerAsync(ws[0].x_norm, 0, x1, 1, bytes, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tp_h2d[0].get(), ws[0].stream));

                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[1].stream, ev_tp_d2h[0].get(), 0));
                GLIMMER_CUDA_CHECK(cudaMemcpyPeerAsync(ws[1].x_norm, 1, x0, 0, bytes, ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tp_h2d[1].get(), ws[1].stream));

                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[0].stream, ev_tp_h2d[1].get(), 0));
                launch_add(0, x0, ws[0].x_norm, n, ws[0].stream);

                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[1].stream, ev_tp_h2d[0].get(), 0));
                launch_add(1, x1, ws[1].x_norm, n, ws[1].stream);
                return;
            }
            // Non-P2P cross-DMA via pinned host staging + GPU vectorized add (zero host stream sync / CPU loop!).
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            if (tp_ar_events_primed) {
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[0].stream, ev_tp_h2d[1].get(), 0));
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tp_ar[0].get(), x0, bytes, cudaMemcpyDeviceToHost, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tp_d2h[0].get(), ws[0].stream));

            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            if (tp_ar_events_primed) {
                GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[1].stream, ev_tp_h2d[0].get(), 0));
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tp_ar[1].get(), x1, bytes, cudaMemcpyDeviceToHost, ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tp_d2h[1].get(), ws[1].stream));

            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[0].stream, ev_tp_d2h[1].get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].x_norm, h_tp_ar[1].get(), bytes, cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tp_h2d[0].get(), ws[0].stream));
            launch_add(0, x0, ws[0].x_norm, n, ws[0].stream);

            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(ws[1].stream, ev_tp_d2h[0].get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].x_norm, h_tp_ar[0].get(), bytes, cudaMemcpyHostToDevice, ws[1].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tp_h2d[1].get(), ws[1].stream));
            launch_add(1, x1, ws[1].x_norm, n, ws[1].stream);

            tp_ar_events_primed = true;
            return;
        }
        // Portable synchronous pinned-host fallback (A/B opt-in via STRATA_GLIMMER_TP_SYNC_HOST=1).
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tp_ar[0].get(), x0, bytes, cudaMemcpyDeviceToHost, ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tp_ar[1].get(), x1, bytes, cudaMemcpyDeviceToHost, ws[1].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[1].stream));
        float* p0 = h_tp_ar[0].get();
        const float* p1 = h_tp_ar[1].get();
        for (size_t i = 0; i < n; ++i) p0[i] += p1[i];
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(x0, p0, bytes, cudaMemcpyHostToDevice, ws[0].stream));
        GLIMMER_CUDA_CHECK(cudaSetDevice(1));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(x1, p0, bytes, cudaMemcpyHostToDevice, ws[1].stream));
    }

    void forward_target_body_tp2(int T, LogitMode logit_mode, bool capture_taps) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int n_head_l = local_n_head();
        const int n_kv_l = local_n_kv();
        const int q_dim_l = n_head_l * cfg.head_dim;
        const int kv_dim_l = n_kv_l * cfg.head_dim;
        const int ff_l = local_n_ff();
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        for (int r = 0; r < 2; ++r) {
            const auto& lw0 = (r == 0) ? model.layers[0] : model.tp_peer_layers[0];
            auto& w = ws[r];
            GLIMMER_CUDA_CHECK(cudaSetDevice(r));
            if (w.sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) &&
                sm120_w2_handles_decode(w, lw0.wq, T) &&
                w.sm120_w2.rmsnorm_q8(w.res, lw0.attn_norm.d_ptr, w.x_norm,
                                      T, H, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (will_use_q8_1_proj(w, lw0.wq, T, false)) {
                kernels::launch_rmsnorm_q8_1(
                    w.res, lw0.attn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T, H, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            } else {
                kernels::launch_rmsnorm(w.res, lw0.attn_norm.d_ptr, w.x_norm, T, H, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            }
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? target_sw_win : 0;
            const int kv_cap = use_rope ? target_swa_ring_cap : 0;
            const KvMode lkv = use_rope ? swa_kv_mode : global_kv_mode;
            const kernels::KvCacheFmt lfmt = use_rope ? swa_kv_fmt : global_kv_fmt;
            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];

            if (last_layer && !compute_logits && !is_tap_layer) {
                for (int r = 0; r < 2; ++r) {
                    const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                    auto& w = ws[r];
                    GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                    const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim_l && lw.wkv.n_out <= 1024);
                    const bool reuse_in_q8 = w.q8_1_valid;
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, T, reuse_in_q8);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, T, reuse_in_q8);
                        project(w, lw.wv, w.x_norm, w.v, T, true);
                    }
                    write_solo_kv_only(w, l, lw, T, use_rope, kv_cap, lkv, lfmt, kv_stacked);
                }
                break;
            }

            // Phase 1: Parallel Attention + Local Wo partial sum on Rank 0 and Rank 1.
            for (int r = 0; r < 2; ++r) {
                const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                auto& w = ws[r];
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim_l && lw.wkv.n_out <= 1024);
                const bool reuse_in_q8 = w.q8_1_valid;
                if (kv_stacked) {
                    project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                    project(w, lw.wkv, w.x_norm, w.k, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else {
                    project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                    project(w, lw.wk, w.x_norm, w.k, T, true);
                    project(w, lw.wv, w.x_norm, w.v, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                }
                run_solo_attention(w, l, lw, T, use_rope, sw_win, kv_cap, lkv, lfmt, kv_stacked, attn_scale);
                const bool sm120_handles_wo =
                    sm120_w2_handles_decode(w, lw.wo, T) || sm120_w2_handles_prefill(w, lw.wo, T);
                const bool fuse_q8_epi = flags.fuse_q8_epi && !sm120_handles_wo;
                const bool can_fuse_wo_nvfp4 = fuse_q8_epi && ((q_dim_l & 31) == 0) &&
                                               will_use_nvfp4_lt(w, lw.wo, T, false);
                const bool can_fuse_wo = !can_fuse_wo_nvfp4 && fuse_q8_epi && ((q_dim_l & 31) == 0) &&
                                         will_use_q8_1_proj(w, lw.wo, T, false);
                bool reuse_wo = false;
                if (can_fuse_wo_nvfp4 &&
                    nvfp4lt::launch_attn_gate_quant_nvfp4_lt(
                        w.attn_out, w.attn_gate, T, q_dim_l,
                        reinterpret_cast<uint8_t*>(w.x_f16), w.mxfp8_act_sf, w.stream)) {
                    w.x_f16_fmt = ActBufFormat::NvFp4Lt;
                    w.nvfp4_act_has_dyn_scale = false;
                    w.q8_1_valid = false;
                    reuse_wo = true;
                } else if (can_fuse_wo) {
                    kernels::launch_attn_gate_quant_q8_1(
                        w.attn_out, w.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * q_dim_l, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    reuse_wo = true;
                } else {
                    kernels::k_attn_gate<<<(T * q_dim_l + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, T * q_dim_l);
                }
                project(w, lw.wo, w.attn_out, w.branch, T, reuse_wo);
            }

            // AllReduce #1: sum attention Wo partial sums across GPU 0 & GPU 1 BEFORE post_attn_norm (1e-8f).
            tp_allreduce_pair(ws[0].branch, ws[1].branch, T, H);

            // Phase 2: Post-attn residual norm + Parallel FFN local partial sum on Rank 0 and Rank 1.
            for (int r = 0; r < 2; ++r) {
                const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                auto& w = ws[r];
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                const bool ffn_in_q8 = will_use_q8_1_proj(w, lw.wffn_gate, T, false);
                const bool ffn_is_w2 = sm120_w2_handles_decode(w, lw.wffn_gate, T);
                if (ffn_is_w2 && w.sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) &&
                    w.sm120_w2.residual_norm_q8(w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                                                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else if (ffn_in_q8) {
                    kernels::launch_residual_rmsnorm_q8_1(
                        w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                        T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    w.sm120_w2.invalidate_q8();
                } else {
                    kernels::launch_residual_rmsnorm(
                        w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                        T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    w.sm120_w2.invalidate_q8();
                }
                run_gpu_ffn_slice(w, l, lw, T, ff_l, /*is_batched_decode=*/false);
            }

            // AllReduce #2: sum FFN down partial sums across GPU 0 & GPU 1 BEFORE post_ffw_norm (1e-8f).
            tp_allreduce_pair(ws[0].branch, ws[1].branch, T, H);

            // Phase 3: Post-FFN residual norm + next layer attn_norm (or output_norm on GPU 0 at last_layer).
            for (int r = 0; r < 2; ++r) {
                if (last_layer && r == 1) continue; // GPU 0 owns output_norm, output_weight, and DFlash-2!
                const auto& lw = (r == 0) ? model.layers[l] : model.tp_peer_layers[l];
                auto& w = ws[r];
                GLIMMER_CUDA_CHECK(cudaSetDevice(r));
                const float* next_w = last_layer
                    ? model.output_norm.d_ptr
                    : ((r == 0) ? model.layers[l + 1].attn_norm.d_ptr : model.tp_peer_layers[l + 1].attn_norm.d_ptr);
                const bool emit_next_q8 = last_layer
                    ? next_lm_wants_q8_1(w, T, logit_mode, false)
                    : will_use_q8_1_proj(w, (r == 0) ? model.layers[l + 1].wq : model.tp_peer_layers[l + 1].wq, T, false);
                const auto& next_wq = (r == 0) ? model.layers[l + 1].wq : model.tp_peer_layers[l + 1].wq;
                const bool next_is_w2 = !last_layer &&
                    sm120_w2_handles_decode(w, next_wq, T);
                if (w.sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) && next_is_w2 &&
                    w.sm120_w2.residual_norm_q8(w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                                                T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else if (emit_next_q8) {
                    kernels::launch_residual_rmsnorm_q8_1(
                        w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                        reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                        T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    w.sm120_w2.invalidate_q8();
                } else {
                    kernels::launch_residual_rmsnorm(
                        w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm,
                        T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                    w.sm120_w2.invalidate_q8();
                }
            }

            if (is_tap_layer) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                    ws[0].taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                    5ULL * static_cast<size_t>(H) * sizeof(float),
                    ws[0].res, static_cast<size_t>(H) * sizeof(float),
                    static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                    cudaMemcpyDeviceToDevice, ws[0].stream));
                ++tap_idx;
            }
        }

        if (compute_logits) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            emit_target_logits(ws[0], T, logit_mode, /*is_batched_decode=*/false);
        }
    }

    // ---- Solo Forward Pass ----

    // The output of card d - 1 for the chunk it was given last goes to card d.
    void hop_to_card(int d, int T) {
        const int H = model.cfg.n_embd;
        auto& w = ws[d];
        const size_t bytes = hop_bytes(T, H);
        const int sd = d - 1;
        auto& sw = ws[sd];
        auto& hx = hop[sd];
        if (T >= kAsyncHopTokens && hx.cs_out != nullptr) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(sd));
            if (hx.sent) GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(sw.stream, hx.ev_sent.get(), 0));
            hop_pack(sw.res, hx.d_out, T, H, sw.stream);
            GLIMMER_CUDA_CHECK(cudaEventRecord(hx.ev_filled.get(), sw.stream));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(hx.cs_out, hx.ev_filled.get(), 0));
            if (hx.pending) GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(hx.cs_out, hx.ev_in.get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(hx.h.get(), hx.d_out, bytes, cudaMemcpyDeviceToHost, hx.cs_out));
            GLIMMER_CUDA_CHECK(cudaEventRecord(hx.ev_out.get(), hx.cs_out));
            GLIMMER_CUDA_CHECK(cudaEventRecord(hx.ev_sent.get(), hx.cs_out));
            hx.sent = true;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(hx.cs_in, hx.ev_out.get(), 0));
            if (hx.used) GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(hx.cs_in, hx.ev_used.get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(hx.d_in, hx.h.get(), bytes, cudaMemcpyHostToDevice, hx.cs_in));
            GLIMMER_CUDA_CHECK(cudaEventRecord(hx.ev_in.get(), hx.cs_in));
            GLIMMER_CUDA_CHECK(cudaEventRecord(hx.ev_arrived.get(), hx.cs_in));
            hx.pending = true;
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, hx.ev_arrived.get(), 0));
            hop_unpack(hx.d_in, w.res, T, H, H, w.stream);
            GLIMMER_CUDA_CHECK(cudaEventRecord(hx.ev_used.get(), w.stream));
            hx.used = true;
        } else {
            GLIMMER_CUDA_CHECK(cudaSetDevice(sd));
            if (hx.pending) GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(sw.stream, hx.ev_in.get(), 0));
            hx.pending = false;
            if (hx.sent) GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(sw.stream, hx.ev_sent.get(), 0));
            hx.sent = false;
            hop_pack(sw.res, hx.d_out, T, H, sw.stream);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(hx.h.get(), hx.d_out, bytes, cudaMemcpyDeviceToHost, sw.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(hx.ev_out.get(), sw.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, hx.ev_out.get(), 0));
            try {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(hx.d_in, hx.h.get(), bytes, cudaMemcpyHostToDevice, w.stream));
                hop_unpack(hx.d_in, w.res, T, H, H, w.stream);
                GLIMMER_CUDA_CHECK(cudaEventRecord(hx.ev_used.get(), w.stream));
                hx.used = true;
                GLIMMER_CUDA_CHECK(cudaEventRecord(hx.ev_in.get(), w.stream));
                hx.pending = true;
            } catch (...) {
                (void)cudaSetDevice(d);
                (void)cudaStreamSynchronize(w.stream);
                throw;
            }
        }
    }

    // The norm in front of layer l, the first one of card d.
    void first_norm(int d, int l, int T) {
        const auto& lw = model.layers[static_cast<size_t>(l)];
        auto& w = ws[d];
        const int H = model.cfg.n_embd;
        GLIMMER_CUDA_CHECK(cudaSetDevice(d));
        w.q8_1_valid = will_use_q8_1_proj(w, lw.wq, T, false);
        if (w.q8_1_valid) {
            kernels::launch_rmsnorm_q8_1(w.res, lw.attn_norm.d_ptr, w.x_norm, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T, H,
                                         model.cfg.rms_eps, w.stream);
        } else {
            kernels::launch_rmsnorm(w.res, lw.attn_norm.d_ptr, w.x_norm, T, H, model.cfg.rms_eps, w.stream);
        }
        w.x_f16_fmt = ActBufFormat::Invalid;
        w.sm120_w2.invalidate_q8();
    }

    void forward_target_body(int T, LogitMode logit_mode, bool capture_taps, int only_layer = -1) {
        if (tp_active) {
            forward_target_body_tp2(T, logit_mode, capture_taps);
            return;
        }
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        const int kind = (T > 64) ? 1 : 0;
        Turn turn;
        if (only_layer < 0) {
            turn.take(this, 0, kind, ws[0].stream);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            if (ws[0].sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) &&
                sm120_w2_handles_decode(ws[0], model.layers[0].wq, T) &&
                ws[0].sm120_w2.rmsnorm_q8(ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm,
                                          T, H, cfg.rms_eps, ws[0].stream, pdl::is_enabled())) {
                ws[0].q8_1_valid = false;
                ws[0].x_f16_fmt = ActBufFormat::Invalid;
            } else {
                first_norm(0, 0, T);
            }
        }

        int tap_idx = 0;
        if (only_layer >= 0)   // handed out layer by layer: the tapped layers before this one were counted in earlier calls
            for (const int t : model.df_cfg.target_layers) tap_idx += t < only_layer + 1;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            if (only_layer >= 0 && l != only_layer) continue;
            auto& w = ws[d];

            if (only_layer < 0 && l > 0 && model.layers[static_cast<size_t>(l - 1)].device != d) {
                turn.give();   // the card before is free for the next request; its copy to the host goes on beside that
                hop_to_card(d, T);
                turn.take(this, d, kind, w.stream);
                first_norm(d, l, T);
            } else {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            }

            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? target_sw_win : 0;
            const int kv_cap = use_rope ? target_swa_ring_cap : 0;
            const KvMode lkv = use_rope ? swa_kv_mode : global_kv_mode;
            const kernels::KvCacheFmt lfmt = use_rope ? swa_kv_fmt : global_kv_fmt;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            // Skip unread final-layer attention output & FFN on non-final prefill chunks.
            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];
            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_in_q8 = w.q8_1_valid;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, T, reuse_in_q8);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, T, reuse_in_q8);
                    project(w, lw.wv, w.x_norm, w.v, T, true);
                }
                write_solo_kv_only(w, l, lw, T, use_rope, kv_cap, lkv, lfmt, kv_stacked);
                break;
            }

            // Q, K+V (stacked Q8_0 or split), Gate projections.
            prof_op_cat = 0;
            const bool reuse_in_q8 = w.q8_1_valid;
            const bool nvfp4_all_qkvg =
                lw.wq.nvfp4_prepacked && lw.wgate.nvfp4_prepacked &&
                ((kv_stacked && lw.wkv.nvfp4_prepacked) ||
                 (!kv_stacked && lw.wk.nvfp4_prepacked && lw.wv.nvfp4_prepacked));
            const int q_tkind = lw.wq.sm86_tiled_kind;
            const bool tiled_all_multi =
                (q_tkind == tiled86::kQ4K || q_tkind == tiled86::kQ6K || tiled_ext::is_ext_inplace_tiled(q_tkind)) &&
                lw.wgate.sm86_tiled_kind == q_tkind &&
                ((kv_stacked && lw.wkv.sm86_tiled_kind == q_tkind) ||
                 (!kv_stacked && lw.wk.sm86_tiled_kind == q_tkind && lw.wv.sm86_tiled_kind == q_tkind));
            if (nvfp4_all_qkvg && T >= 4 && T <= nvfp4_fast_max_t(w) && use_nvfp4_fast(w)) {
                auto* act48 = reinterpret_cast<uint8_t*>(w.x_f16);
                bool q_ok = true;
                if (w.x_f16_fmt != ActBufFormat::NvFp4Act48) {
                    q_ok = nvfp4fast::quant_f32_to_act48(w.x_norm, T, lw.wq.n_in, act48, w.stream);
                    if (q_ok) {
                        w.x_f16_fmt = ActBufFormat::NvFp4Act48;
                        w.q8_1_valid = false;
                    }
                }
                const bool multi_ok = q_ok && (kv_stacked
                    ? nvfp4fast::launch_nvfp4_tc_multi_qkvg(
                        lw.wq.d_nvfp4_fp4, lw.wq.d_nvfp4_sf, lw.wq.nvfp4_scale, w.q, lw.wq.n_out,
                        lw.wkv.d_nvfp4_fp4, lw.wkv.d_nvfp4_sf, lw.wkv.nvfp4_scale, w.k, lw.wkv.n_out,
                        lw.wgate.d_nvfp4_fp4, lw.wgate.d_nvfp4_sf, lw.wgate.nvfp4_scale, w.attn_gate, lw.wgate.n_out,
                        nullptr, nullptr, 1.0f, nullptr, 0,
                        lw.wq.nvfp4_kb16_pad, act48, lw.wq.n_in, T, w.stream)
                    : nvfp4fast::launch_nvfp4_tc_multi_qkvg(
                        lw.wq.d_nvfp4_fp4, lw.wq.d_nvfp4_sf, lw.wq.nvfp4_scale, w.q, lw.wq.n_out,
                        lw.wk.d_nvfp4_fp4, lw.wk.d_nvfp4_sf, lw.wk.nvfp4_scale, w.k, lw.wk.n_out,
                        lw.wv.d_nvfp4_fp4, lw.wv.d_nvfp4_sf, lw.wv.nvfp4_scale, w.v, lw.wv.n_out,
                        lw.wgate.d_nvfp4_fp4, lw.wgate.d_nvfp4_sf, lw.wgate.nvfp4_scale, w.attn_gate, lw.wgate.n_out,
                        lw.wq.nvfp4_kb16_pad, act48, lw.wq.n_in, T, w.stream));
                if (multi_ok) {
                    ++dispatch_cnt.nvfp4_qkvg;
                } else {
                    project(w, lw.wq, w.x_norm, w.q, T, q_ok);
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, T, true);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, T, true);
                        project(w, lw.wv, w.x_norm, w.v, T, true);
                    }
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                }
            } else if (nvfp4_all_qkvg && T >= 1 && T <= 3 && use_nvfp4_fast(w)) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool multi_ok = kv_stacked
                    ? nvfp4fast::launch_nvfp4_gemv_multi_q8_1(
                        lw.wq.d_nvfp4_fp4, lw.wq.d_nvfp4_sf, lw.wq.nvfp4_scale, w.q, lw.wq.n_out,
                        lw.wkv.d_nvfp4_fp4, lw.wkv.d_nvfp4_sf, lw.wkv.nvfp4_scale, w.k, lw.wkv.n_out,
                        lw.wgate.d_nvfp4_fp4, lw.wgate.d_nvfp4_sf, lw.wgate.nvfp4_scale, w.attn_gate, lw.wgate.n_out,
                        nullptr, nullptr, 1.0f, nullptr, 0,
                        lw.wq.nvfp4_kb16_pad, w.q8_1, lw.wq.n_in, T, w.stream)
                    : nvfp4fast::launch_nvfp4_gemv_multi_q8_1(
                        lw.wq.d_nvfp4_fp4, lw.wq.d_nvfp4_sf, lw.wq.nvfp4_scale, w.q, lw.wq.n_out,
                        lw.wk.d_nvfp4_fp4, lw.wk.d_nvfp4_sf, lw.wk.nvfp4_scale, w.k, lw.wk.n_out,
                        lw.wv.d_nvfp4_fp4, lw.wv.d_nvfp4_sf, lw.wv.nvfp4_scale, w.v, lw.wv.n_out,
                        lw.wgate.d_nvfp4_fp4, lw.wgate.d_nvfp4_sf, lw.wgate.nvfp4_scale, w.attn_gate, lw.wgate.n_out,
                        lw.wq.nvfp4_kb16_pad, w.q8_1, lw.wq.n_in, T, w.stream);
                if (multi_ok) {
                    ++dispatch_cnt.nvfp4_qkvg;
                } else {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, T, true);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, T, true);
                        project(w, lw.wv, w.x_norm, w.v, T, true);
                    }
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                }
            } else if (allow_tc16(w) && T >= 4 && T <= 64 && tiled_all_multi) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool multi_ok = kv_stacked
                    ? tiled_ext::launch_any_tiled_multi_tc(
                        q_tkind,
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, lw.wq.n_in, T, w.stream)
                    : tiled_ext::launch_any_tiled_multi_tc(
                        q_tkind,
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wk.d_ptr, w.k, lw.wk.n_out,
                        lw.wv.d_ptr, w.v, lw.wv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream);
                if (!multi_ok) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, T, true);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, T, true);
                        project(w, lw.wv, w.x_norm, w.v, T, true);
                    }
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else {
                    ++dispatch_cnt.tiled_qkvg;
                    if (time_this) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        const double btot = static_cast<double>(
                            lw.wq.bytes + (kv_stacked ? lw.wkv.bytes : (lw.wk.bytes + lw.wv.bytes)) + lw.wgate.bytes);
                        const int ncalls = kv_stacked ? 3 : 4;
                        op_stats[0].ms += ms; op_stats[0].calls += ncalls; op_stats[0].bytes += btot;
                        if (lw.wq.qtype >= 0 && lw.wq.qtype < 64) {
                            qtype_stats[lw.wq.qtype].ms += ms; qtype_stats[lw.wq.qtype].calls += ncalls; qtype_stats[lw.wq.qtype].bytes += btot;
                        }
                    }
                }
            } else if (T >= 1 && T <= 3 &&
                lw.wq.sm86_tiled_kind == tiled86::kQ4K && lw.wgate.sm86_tiled_kind == tiled86::kQ4K &&
                ((kv_stacked && lw.wkv.sm86_tiled_kind == tiled86::kQ4K) ||
                 (!kv_stacked && lw.wk.sm86_tiled_kind == tiled86::kQ4K && lw.wv.sm86_tiled_kind == tiled86::kQ4K))) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool multi_ok = kv_stacked
                    ? tiled86::launch_q4k_tiled_multi_gemv(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, lw.wq.n_in, T, w.stream)
                    : tiled86::launch_q4k_tiled_multi_gemv(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wk.d_ptr, w.k, lw.wk.n_out,
                        lw.wv.d_ptr, w.v, lw.wv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream);
                if (!multi_ok) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, T, true);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, T, true);
                        project(w, lw.wv, w.x_norm, w.v, T, true);
                    }
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else if (time_this) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(
                        lw.wq.bytes + (kv_stacked ? lw.wkv.bytes : (lw.wk.bytes + lw.wv.bytes)) + lw.wgate.bytes);
                    const int ncalls = kv_stacked ? 3 : 4;
                    op_stats[0].ms += ms; op_stats[0].calls += ncalls; op_stats[0].bytes += btot;
                    qtype_stats[12].ms += ms; qtype_stats[12].calls += ncalls; qtype_stats[12].bytes += btot;
                }
            } else if (allow_tc16(w) && T >= 4 && T <= 32 &&
                !sm120_w2_handles_decode(w, lw.wq, T) &&
                lw.wq.sm86_tiled_kind == tiled86::kNone && lw.wk.sm86_tiled_kind == tiled86::kNone &&
                lw.wv.sm86_tiled_kind == tiled86::kNone && lw.wgate.sm86_tiled_kind == tiled86::kNone &&
                lw.wq.qtype == 12 && lw.wk.qtype == 12 &&
                lw.wv.qtype == 12 && lw.wgate.qtype == 12) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool multi_ok = (w.sm_major == 8 && w.sm_minor == 6 &&
                    tc16::launch_tc16_q4k_multi_3stage(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wk.d_ptr, w.k, lw.wk.n_out,
                        lw.wv.d_ptr, w.v, lw.wv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream)) ||
                    tc16::launch_tc16_q4k_multi(
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wk.d_ptr, w.k, lw.wk.n_out,
                        lw.wv.d_ptr, w.v, lw.wv.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream);
                if (!multi_ok) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    project(w, lw.wk, w.x_norm, w.k, T, true);
                    project(w, lw.wv, w.x_norm, w.v, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else if (time_this) {
                    cudaEventRecord(ev_op1.get(), w.stream);
                    cudaEventSynchronize(ev_op1.get());
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                    const double btot = static_cast<double>(lw.wq.bytes + lw.wk.bytes + lw.wv.bytes + lw.wgate.bytes);
                    op_stats[0].ms += ms; op_stats[0].calls += 4; op_stats[0].bytes += btot;
                    qtype_stats[12].ms += ms; qtype_stats[12].calls += 4; qtype_stats[12].bytes += btot;
                }
            } else if (kv_stacked && T >= 1 && T <= 3 && !prof_ops_active &&
                       !sm120_w2_handles_decode(w, lw.wq, T) &&
                       !d_ptr_is_tiled(lw.wq) && !d_ptr_is_tiled(lw.wkv) && !d_ptr_is_tiled(lw.wgate) &&
                       !lw.wq.packed && !lw.wkv.packed && !lw.wgate.packed &&
                       !lw.wq.nvfp4_prepacked && !lw.wkv.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                       !is_float_qtype(lw.wq.qtype) && !is_float_qtype(lw.wkv.qtype) && !is_float_qtype(lw.wgate.qtype) &&
                       lw.wq.nvfp4_scale == 1.0f && lw.wkv.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!glimmer_gemv_qkvg_q8_1(
                        lw.wq.qtype, lw.wq.d_ptr, lw.wq.n_out, w.q,
                        lw.wkv.qtype, lw.wkv.d_ptr, lw.wkv.n_out, w.k,
                        lw.wgate.qtype, lw.wgate.d_ptr, lw.wgate.n_out, w.attn_gate,
                        w.q8_1, lw.wq.n_in, T, w.stream)) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    project(w, lw.wkv, w.x_norm, w.k, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                }
            } else if (allow_tc16(w) && T >= 4 && T <= 64 &&
                       ((r4_tiled_ptr(lw.wq) != nullptr && r4_tiled_ptr(lw.wgate) != nullptr) ||
                        (lw.wq.sm86_tiled_kind == lw.wgate.sm86_tiled_kind &&
                         tiled_ext::is_any_inplace_tiled(lw.wq.sm86_tiled_kind)))) {
                const bool time_this = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
                if (time_this) cudaEventRecord(ev_op0.get(), w.stream);
                if (!w.q8_1_valid) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool pair_ok = (lw.wq.sm86_tiled_kind == tiled86::kR4)
                    ? tiled86::launch_r4_tiled_hetero_pair_tc(
                        lw.wq.repack_mode, r4_tiled_ptr(lw.wq), w.q, lw.wq.n_out,
                        lw.wgate.repack_mode, r4_tiled_ptr(lw.wgate), w.attn_gate, lw.wgate.n_out,
                        w.q8_1, lw.wq.n_in, T, w.stream)
                    : tiled_ext::launch_any_tiled_multi_tc(
                        lw.wq.sm86_tiled_kind,
                        lw.wq.d_ptr, w.q, lw.wq.n_out,
                        lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                        nullptr, nullptr, 0, nullptr, nullptr, 0,
                        w.q8_1, lw.wq.n_in, T, w.stream);
                if (!pair_ok) {
                    project(w, lw.wq, w.x_norm, w.q, T, true);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
                } else {
                    if (lw.wq.sm86_tiled_kind == tiled86::kR4) ++dispatch_cnt.r4t_tc;
                    else ++dispatch_cnt.tiled_qkvg;
                    if (time_this) {
                        cudaEventRecord(ev_op1.get(), w.stream);
                        cudaEventSynchronize(ev_op1.get());
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                        const double btot = static_cast<double>(lw.wq.bytes + lw.wgate.bytes);
                        op_stats[0].ms += ms; op_stats[0].calls += 2; op_stats[0].bytes += btot;
                        if (lw.wq.qtype >= 0 && lw.wq.qtype < 64) {
                            qtype_stats[lw.wq.qtype].ms += ms; qtype_stats[lw.wq.qtype].calls += 2; qtype_stats[lw.wq.qtype].bytes += btot;
                        }
                    }
                }
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, T, true);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, T, true);
                    project(w, lw.wv, w.x_norm, w.v, T, true);
                }
            } else if (lw.wq.packed && lw.wgate.packed &&
                       lw.wq.packed_q4k() == lw.wgate.packed_q4k() &&
                       lw.wq.tiles_kind == lw.wgate.tiles_kind &&
                       (T <= kMaxDraft || (T <= 256 && lw.wq.packed_q4k()))) {
                // Fused multi-matrix Volta (sm_70) v70 / tiles70 Q+K+V+Gate (nseg=2..4, 1 activation read!).
                const bool kv_match = kv_stacked
                    ? (lw.wkv.packed && lw.wkv.packed_q4k() == lw.wq.packed_q4k() && lw.wkv.tiles_kind == lw.wq.tiles_kind)
                    : (lw.wk.packed && lw.wv.packed &&
                       lw.wk.packed_q4k() == lw.wq.packed_q4k() && lw.wv.packed_q4k() == lw.wq.packed_q4k() &&
                       lw.wk.tiles_kind == lw.wq.tiles_kind && lw.wv.tiles_kind == lw.wq.tiles_kind);
                const void* wp[4] = {};
                float* ys[4] = {};
                int ns[4] = {};
                int nseg = 0;
                wp[nseg] = lw.wq.d_ptr; ys[nseg] = w.q; ns[nseg] = lw.wq.n_out; ++nseg;
                if (kv_match) {
                    if (kv_stacked) {
                        wp[nseg] = lw.wkv.d_ptr; ys[nseg] = w.k; ns[nseg] = lw.wkv.n_out; ++nseg;
                    } else {
                        wp[nseg] = lw.wk.d_ptr; ys[nseg] = w.k; ns[nseg] = lw.wk.n_out; ++nseg;
                        wp[nseg] = lw.wv.d_ptr; ys[nseg] = w.v; ns[nseg] = lw.wv.n_out; ++nseg;
                    }
                }
                wp[nseg] = lw.wgate.d_ptr; ys[nseg] = w.attn_gate; ns[nseg] = lw.wgate.n_out; ++nseg;
                const int Kq = lw.wq.n_in;
                if (T == 1 && lw.wq.packed_q4k()) {
                    if (!reuse_in_q8) {
                        glimmer_quantize_q8_1(w.x_norm, w.q8_1, Kq, T, w.stream);
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                    }
                    v70::q4k_vec(nseg, wp, ys, ns, w.q8_1, Kq, w.stream);
                } else {
                    if (w.x_f16_fmt != ActBufFormat::Fp16Perm) {
                        v70::to_f16_perm(w.x_norm, w.x_f16, T * Kq, w.stream);
                        w.x_f16_fmt = ActBufFormat::Fp16Perm;
                        w.q8_1_valid = false;
                    }
                    if (T > kMaxDraft) {
                        v70::q4k_wide(nseg, wp, ys, ns, w.x_f16, Kq, T, w.stream, volta_target_blocks, w.dev);
                    } else if (lw.wq.packed_q4k()) {
                        v70::q4k_block(nseg, wp, ys, ns, w.x_f16, Kq, T, w.stream, volta_target_blocks, w.dev);
                    } else {
                        tiles70::block(static_cast<tiles70::Kind>(lw.wq.tiles_kind), nseg, wp, ys, ns,
                                       w.x_f16, Kq, T, w.stream, volta_target_blocks, volta_tiles70_warps, w.dev);
                    }
                }
                ++dispatch_cnt.volta_fused;
                if (!kv_match) {
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, T, true);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, T, true);
                        project(w, lw.wv, w.x_norm, w.v, T, true);
                    }
                }
            } else if (kv_stacked) {
                project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                project(w, lw.wkv, w.x_norm, w.k, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            } else {
                project(w, lw.wq, w.x_norm, w.q, T, reuse_in_q8);
                project(w, lw.wk, w.x_norm, w.k, T, true);
                project(w, lw.wv, w.x_norm, w.v, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            }

            if (rank1_bank.has_wgate(l)) {
                rank1::launch_rank1_add(w.x_norm, nullptr, w.attn_gate, rank1_bank.wgate(l), T, w.stream);
            }

            const bool time_attn = prof_ops_active && ev_op0 && w.dev == 0 && T == prof_op_t_filter;
            if (time_attn) cudaEventRecord(ev_op0.get(), w.stream);
            run_solo_attention(w, l, lw, T, use_rope, sw_win, kv_cap, lkv, lfmt, kv_stacked, attn_scale);

            const bool sm120_handles_wo =
                sm120_w2_handles_decode(w, lw.wo, T) || sm120_w2_handles_prefill(w, lw.wo, T);
            const bool fuse_q8_epi = flags.fuse_q8_epi && !sm120_handles_wo;
            const bool can_fuse_wo_nvfp4 = fuse_q8_epi && ((q_dim & 31) == 0) &&
                                           will_use_nvfp4_lt(w, lw.wo, T, false);
            const bool can_fuse_wo = !can_fuse_wo_nvfp4 && fuse_q8_epi && ((q_dim & 31) == 0) &&
                                     will_use_q8_1_proj(w, lw.wo, T, false);
            bool reuse_wo = false;
            if (can_fuse_wo_nvfp4 &&
                nvfp4lt::launch_attn_gate_quant_nvfp4_lt(
                    w.attn_out, w.attn_gate, T, q_dim,
                    reinterpret_cast<uint8_t*>(w.x_f16), w.mxfp8_act_sf, w.stream)) {
                w.x_f16_fmt = ActBufFormat::NvFp4Lt;
                w.nvfp4_act_has_dyn_scale = false;
                w.q8_1_valid = false;
                reuse_wo = true;
            } else if (can_fuse_wo) {
                kernels::launch_attn_gate_quant_q8_1(
                    w.attn_out, w.attn_gate, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), T * q_dim, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                reuse_wo = true;
            } else {
                kernels::k_attn_gate<<<(T * q_dim + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, T * q_dim);
            }
            if (time_attn) {
                cudaEventRecord(ev_op1.get(), w.stream);
                cudaEventSynchronize(ev_op1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev_op0.get(), ev_op1.get());
                op_stats[1].ms += ms;
                op_stats[1].calls += 1;
            }

            prof_op_cat = 2;
            project(w, lw.wo, w.attn_out, w.branch, T, reuse_wo);
            if (rank1_bank.has_wo(l)) {
                rank1::launch_rank1_add(w.attn_out, reuse_wo ? w.attn_gate : nullptr,
                                        w.branch, rank1_bank.wo(l), T, w.stream);
            }

            // Post-attention norm (post_norm_eps = 1e-8f) + FFN pre-norm (rms_eps = 1e-5f) + fused Q8_1!
            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(w, lw.wffn_gate, T, false);
            const bool ffn_is_w2 = !lw.host_ffn.active() && sm120_w2_handles_decode(w, lw.wffn_gate, T);
            if (ffn_is_w2 && w.sm120_w2.has(sm120w2::kPdlGlue) && (T == 4 || T == 8) &&
                w.sm120_w2.residual_norm_q8(w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                                            T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (ffn_in_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    T, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            }

            // FFN (hybrid CPU+GPU overlap or fused SwiGLU GEMV or TC16/prefill) + post-FFN norm (1e-8f) + fused Q8_1!
            const bool cross = (!last_layer && model.layers[static_cast<size_t>(l + 1)].device != d);
            const float* next_w = last_layer ? model.output_norm.d_ptr
                                             : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            const bool emit_next_q8 =
                last_layer ? next_lm_wants_q8_1(w, T, logit_mode, false)
                           : (!cross && will_use_q8_1_proj(w, model.layers[l + 1].wq, T, false));
            run_ffn_and_post_norm(w, l, lw, T, next_w, /*is_batched_decode=*/false, emit_next_q8);

            if (is_tap_layer) {
                auto& tw = ws[model.draft_device];
                if (d == model.draft_device) {
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        w.res, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyDeviceToDevice, w.stream));
                } else if (hold_chunk >= 0) {
                    auto& ring = tap_hold[static_cast<size_t>(tap_idx)];
                    auto& x = ring[static_cast<size_t>(hold_chunk) % ring.size()];
                    if (x.used) GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, x.ev_in.get(), 0));
                    x.used = false;
                    hop_pack(w.res, d_tap_out[d], T, H, w.stream);
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(x.h.get(), d_tap_out[d], hop_bytes(T, H), cudaMemcpyDeviceToHost, w.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(x.ev_out.get(), w.stream));
                } else if (tap_pinned) {
                    // Host bounce between the streams of the two cards, no host wait.
                    const size_t t_bytes = hop_bytes(T, H);
                    auto& tx = tapx[d][tapx_next[d]];
                    tapx_next[d] = (tapx_next[d] + 1) % kTapRing;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    if (tx.pending) GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, tx.ev_in.get(), 0));
                    tx.pending = false;
                    hop_pack(w.res, d_tap_out[d], T, H, w.stream);
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tx.h.get(), d_tap_out[d], t_bytes, cudaMemcpyDeviceToHost, w.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(tx.ev_out.get(), w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, tx.ev_out.get(), 0));
                    try {
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_tap_in, tx.h.get(), t_bytes, cudaMemcpyHostToDevice, tw.stream));
                        hop_unpack(d_tap_in, tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H), T, H, 5 * H, tw.stream);
                        GLIMMER_CUDA_CHECK(cudaEventRecord(tx.ev_in.get(), tw.stream));
                        tx.pending = true;
                    } catch (...) {
                        (void)cudaSetDevice(model.draft_device);
                        (void)cudaStreamSynchronize(tw.stream);
                        throw;
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                } else {
                    if (w.tap_stage_busy) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, ev_tap_done.get(), 0));
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.tap_stage, w.res, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                        cudaMemcpyDeviceToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap[d].get(), w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap[d].get(), 0));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                        5ULL * static_cast<size_t>(H) * sizeof(float),
                        w.tap_stage, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(T),
                        cudaMemcpyDefault, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap_done.get(), tw.stream));
                    w.tap_stage_busy = true;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                }
                ++tap_idx;
            }
        }

        if (compute_logits) {
            const int td = tail_device();
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            emit_target_logits(ws[td], T, logit_mode, /*is_batched_decode=*/false);
        }
    }

    void forward_target_embeddings(const float* emb_f32, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
            }
            std::string err;
            if (!forward_paged_embeddings_slot(solo_slot, emb_f32, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("Paged embedding ingest failed: " + err);
            }
            note_target_kv_write(pos0, T);
            return;
        }
        cur_pos0 = pos0;
        cur_hm_len = std::min(max_ctx, pos0 + T);
        const int H = model.cfg.n_embd;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        const size_t emb_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, emb_f32, emb_bytes, cudaMemcpyHostToDevice, ws[0].stream));
        if (tp_active) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(1));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, emb_f32, emb_bytes, cudaMemcpyHostToDevice, ws[1].stream));
        }
        note_target_kv_write(pos0, T);
        forward_target_body(T, logit_mode, capture_taps);
    }

    void forward_target(const int32_t* token_ids, int T, int pos0,
                        LogitMode logit_mode, bool capture_taps) {
        if (paged_batch_active) {
            if (batch_active_count_impl() > 0) {
                throw std::runtime_error("Cannot run solo forward_target while batch slots are active");
            }
            std::string err;
            if (!forward_paged_tokens_slot(solo_slot, token_ids, T, pos0, logit_mode, capture_taps, err)) {
                throw std::runtime_error("Paged solo forward failed: " + err);
            }
            note_target_kv_write(pos0, T);
            return;
        }
        cur_pos0 = pos0;
        cur_hm_len = std::min(max_ctx, pos0 + T);
        const int H = model.cfg.n_embd;
        const bool gpu_emb = can_gpu_embed() && !tp_active && T <= std::max(kMaxChunk, kMaxSoloVerify);
        if (gpu_emb) {
            wait_h_tok();
            std::memcpy(h_tok_ids.get(), token_ids, static_cast<size_t>(T) * sizeof(int32_t));
            for (int d = model.num_gpus - 1; d >= 0; --d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].d_tok_ids, h_tok_ids.get(),
                                               static_cast<size_t>(T) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_tok_h2d.get(), ws[0].stream));
            h_tok_busy = true;
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
            for (int d = 0; d < model.num_gpus; ++d) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
            }
            const size_t emb_bytes = static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, h_emb.get(), emb_bytes,
                                               cudaMemcpyHostToDevice, ws[0].stream));
            if (tp_active) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, h_emb.get(), emb_bytes,
                                                   cudaMemcpyHostToDevice, ws[1].stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(ws[1].ev_emb_h2d.get(), ws[1].stream));
                h_emb_busy = true;
                h_emb_busy_dev = 1;
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            } else {
                GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_emb_h2d.get(), ws[0].stream));
                h_emb_busy = true;
                h_emb_busy_dev = 0;
            }
        }
        note_target_kv_write(pos0, T);

        auto run_target = [&]() {
            if (gpu_emb) {
                gather_embed_gpu(ws[0], ws[0].d_tok_ids, ws[0].res, T, /*rms_norm=*/true);
            }
            forward_target_body(T, logit_mode, capture_taps);
        };

        // Per-width CUDA Graphs for W in {1, 2, 4, 8, 16, 32, 64} (single GPU, no CPU FFN split, not profiling).
        const int gidx = width_to_graph_idx(T);
        if (!prof_ops_active && !has_cpu_ffn && model.num_gpus == 1 && gidx >= 0) {
            if (kv_headmajor_fp16) {
                const int want_len = std::min(max_ctx, std::max(1024, (pos0 + T + 1023) & ~1023));
                if (pos0 + T > graph_hm_kv_len ||
                    (graph_hm_kv_len > 1024 && pos0 + T + 2048 < graph_hm_kv_len)) {
                    invalidate_target_cuda_graphs();
                    graph_hm_kv_len = want_len;
                }
                cur_hm_len = graph_hm_kv_len;
            }
            const bool is_greedy_mode =
                (T == 1 && logit_mode == LogitMode::LastGreedyArgmax) ||
                (T > 1  && logit_mode == LogitMode::AllGreedyArgmax);
            const bool is_raw_mode =
                (T == 1 && logit_mode == LogitMode::LastRaw) ||
                (T > 1  && logit_mode == LogitMode::AllRaw);
            const bool warm_lt = (T >= 16) || elastic || kv_headmajor_fp16;
            if (is_greedy_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_greedy_taps[gidx] : graph_greedy_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_greedy_taps_state[gidx] : graph_greedy_no_taps_state[gidx];
                cudaGraph_t* raw_out = (capture_taps && T == kMaxDraft) ? &graph_verify16_raw : nullptr;
                if (run_or_capture_graph(0, ws[0].stream, g_exec, g_state, run_target, raw_out, warm_lt)) {
                    return;
                }
            } else if (is_raw_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_raw_taps[gidx] : graph_raw_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_raw_taps_state[gidx] : graph_raw_no_taps_state[gidx];
                if (run_or_capture_graph(0, ws[0].stream, g_exec, g_state, run_target, nullptr, warm_lt)) {
                    return;
                }
            }
        }
        run_target();
    }

    void forward_target_tree(const int32_t* token_ids, int W, int pos0,
                             LogitMode mode = LogitMode::AllGreedyArgmax) {
        if (paged_batch_active || model.num_gpus != 1 || W <= 0 || W > kMaxDraft) {
            throw std::runtime_error("forward_target_tree requires solo single-GPU mode with 1 <= W <= 16");
        }
        cur_pos0 = pos0;
        const int H = model.cfg.n_embd;
        const bool gpu_emb = can_gpu_embed();
        if (gpu_emb) {
            wait_h_tok();
            std::memcpy(h_tok_ids.get(), token_ids, static_cast<size_t>(W) * sizeof(int32_t));
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            kernels::k_set_int<<<1, 1, 0, ws[0].stream>>>(ws[0].d_pos, pos0);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].d_tok_ids, h_tok_ids.get(),
                                               static_cast<size_t>(W) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_tok_h2d.get(), ws[0].stream));
            h_tok_busy = true;
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(token_ids, W, h_emb.get());
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            kernels::k_set_int<<<1, 1, 0, ws[0].stream>>>(ws[0].d_pos, pos0);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, h_emb.get(),
                                               static_cast<size_t>(W) * static_cast<size_t>(H) * sizeof(float),
                                               cudaMemcpyHostToDevice, ws[0].stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(ws[0].ev_emb_h2d.get(), ws[0].stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }
        note_target_kv_write(pos0, W);

        struct TreeFlagGuard {
            bool& flag;
            explicit TreeFlagGuard(bool& f) : flag(f) { flag = true; }
            ~TreeFlagGuard() { flag = false; }
        } guard(active_tree_verify);

        auto run_target = [&]() {
            if (gpu_emb) {
                gather_embed_gpu(ws[0], ws[0].d_tok_ids, ws[0].res, W, /*rms_norm=*/true);
            }
            forward_target_body(W, mode, /*capture_taps=*/true);
        };

        const int gidx = width_to_graph_idx(W);
        if (!prof_ops_active && !has_cpu_ffn && gidx >= 0) {
            const bool warm_lt = (W >= 16) || elastic;
            if (mode == LogitMode::AllGreedyArgmax &&
                run_or_capture_graph(0, ws[0].stream,
                                     graph_greedy_tree_taps[gidx],
                                     graph_greedy_tree_taps_state[gidx],
                                     run_target, nullptr, warm_lt)) {
                return;
            }
            if (mode == LogitMode::AllRaw &&
                run_or_capture_graph(0, ws[0].stream,
                                     graph_raw_tree_taps[gidx],
                                     graph_raw_tree_taps_state[gidx],
                                     run_target, nullptr, warm_lt)) {
                return;
            }
        }
        run_target();
    }

    void compact_tree_state(int pos0, const TreeCompactIndices& idx) {
        if (idx.commit_n <= 1 || idx.is_identity()) return;
        auto& w = ws[0];
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (w.d_kv_k_ptrs != nullptr && w.d_kv_v_ptrs != nullptr) {
            kernels::k_compact_tree_kv_bytes<<<static_cast<unsigned>(model.cfg.n_layers), 256, 0, w.stream>>>(
                w.d_kv_k_ptrs, w.d_kv_v_ptrs, w.d_kv_caps, w.d_kv_row_bytes, pos0, idx);
        }
        const int stride_floats = 5 * model.cfg.n_embd;
        kernels::k_compact_tree_taps<<<static_cast<unsigned>((stride_floats + 255) / 256), 256, 0, w.stream>>>(
            w.taps, stride_floats, idx);
    }

    void compact_tree_state_dev() {
        auto& w = ws[0];
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (w.d_kv_k_ptrs != nullptr && w.d_kv_v_ptrs != nullptr) {
            kernels::k_compact_tree_kv_bytes_dev<<<static_cast<unsigned>(model.cfg.n_layers), 256, 0, w.stream>>>(
                w.d_kv_k_ptrs, w.d_kv_v_ptrs, w.d_kv_caps, w.d_kv_row_bytes,
                w.df_compact_pos0, w.df_tree_compact);
        }
        const int stride_floats = 5 * model.cfg.n_embd;
        kernels::k_compact_tree_taps_dev<<<static_cast<unsigned>((stride_floats + 255) / 256), 256, 0, w.stream>>>(
            w.taps, stride_floats, w.df_tree_compact);
    }

    // One step of a long read: card d gets chunk s - d.  The layers are handed out in turn, one per card: a card takes about a thousand
    // waiting jobs and then blocks the caller, which must not leave the other cards without work.
    struct StaggeredRead {
        const int32_t* tokens;
        int T, pos0, n_chunks;   // every chunk has T tokens but the last one
        int T_last;
        LogitMode last_mode;     // what the last layer gives for the last chunk
        int tap_from;            // the first chunk that feeds the drafter
    };
    void forward_step(const StaggeredRead& r, int s) {
        const int T = r.T, n_cards = model.num_gpus, hi = std::min(n_cards - 1, s), lo = std::max(0, s - r.n_chunks + 1);
        const auto pos_of = [&](int d) { return r.pos0 + (s - d) * T; };
        const auto len_of = [&](int d) { return s - d == r.n_chunks - 1 ? r.T_last : T; };
        for (int d = hi; d >= std::max(lo, 1); --d) hop_to_card(d, len_of(d));
        Turn turn[kMaxGpus];
        int next[kMaxGpus], end[kMaxGpus];
        for (int d = lo; d <= hi; ++d) {
            auto& w = ws[d];
            turn[d].take(this, d, 1, w.stream);
            for (next[d] = 0; model.layers[static_cast<size_t>(next[d])].device != d;) ++next[d];
            for (end[d] = next[d]; end[d] < model.cfg.n_layers && model.layers[static_cast<size_t>(end[d])].device == d;) ++end[d];
            if (d == 0) {
                wait_h_tok();
                std::memcpy(h_tok_ids.get(), r.tokens + s * T, static_cast<size_t>(len_of(0)) * sizeof(int32_t));
            }
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, pos_of(d));
            if (d == 0) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_tok_ids, h_tok_ids.get(), static_cast<size_t>(len_of(0)) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
                GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
                h_tok_busy = true;
                note_target_kv_write(pos_of(0), len_of(0));
                gather_embed_gpu(w, w.d_tok_ids, w.res, len_of(0), /*rms_norm=*/true);
            }
            first_norm(d, next[d], len_of(d));
        }
        for (bool more = true; more;) {
            more = false;
            for (int d = hi; d >= lo; --d) {
                if (next[d] == end[d]) continue;
                const int c = s - d, l = next[d]++;
                cur_pos0 = pos_of(d);
                cur_hm_len = std::min(max_ctx, cur_pos0 + len_of(d));
                hold_chunk = c >= r.tap_from ? c : -1;
                forward_target_body(len_of(d), c == r.n_chunks - 1 && l == model.cfg.n_layers - 1 ? r.last_mode : LogitMode::None,
                                    /*capture_taps=*/c >= r.tap_from, l);
                hold_chunk = -1;
                more = more || next[d] < end[d];
            }
        }
        if (const int c = s - hi; hi == n_cards - 1 && c >= r.tap_from) {
            load_tap_hold(c, len_of(hi));
            ingest_draft_taps(len_of(hi), pos_of(hi));
        }
        for (int d = lo; d <= hi; ++d) turn[d].give();
    }

    void ensure_kv_mapped(int needed_tokens) {
        if (!elastic || paged_batch_active || needed_tokens <= kv_mapped_tokens) return;
        const auto& cfg = model.cfg;
        const size_t rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
        const int target_tokens = std::min(max_ctx, needed_tokens);
        const size_t need_bytes = static_cast<size_t>(target_tokens) * rb;

        size_t grow_dev[kMaxGpus] = {};
        size_t min_mapped = SIZE_MAX;
        bool has_vmm = false;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            if (!w.vmm_k[l].base || !w.vmm_v[l].base) continue;
            has_vmm = true;
            const size_t cur_k = w.vmm_k[l].mapped_bytes;
            const size_t cur_v = w.vmm_v[l].mapped_bytes;
            min_mapped = std::min(min_mapped, std::min(cur_k, cur_v));
            grow_dev[d] += w.vmm_k[l].growth_bytes(need_bytes) + w.vmm_v[l].growth_bytes(need_bytes);
        }
        if (!has_vmm) {
            kv_mapped_tokens = max_ctx;
            return;
        }
        if (std::all_of(grow_dev, grow_dev + kMaxGpus, [](size_t g) { return g == 0; })) {
            kv_mapped_tokens = (rb > 0) ? std::min(max_ctx, static_cast<int>(min_mapped / rb)) : max_ctx;
            return;
        }

        // Quiesce all streams and destroy cached CUDA graphs before mutating VMM page tables:
        // Windows WDDM binds VidMm residency lists into uploaded cudaGraphExec_t objects, so
        // growing cuMemMap ranges underneath live graphs or in-flight kernels can deadlock.
        invalidate_target_cuda_graphs();

        // Dynamically evict lowest-priority repacked IQ* shadow tiles if elastic KV growth needs VRAM headroom.
        if (!repacked_entries.empty()) {
            for (int d = 0; d < model.num_gpus; ++d) {
                if (grow_dev[d] == 0) continue;
                cudaSetDevice(d);
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    const size_t safety = 512ull << 20;
                    const size_t want = grow_dev[d] + safety;
                    if (free_b < want) {
                        evict_repacked_for_bytes(d, want - free_b);
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
            cudaSetDevice(0);
        }

        bool grew_dev[kMaxGpus] = {};
        size_t new_min_mapped = SIZE_MAX;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            if (!w.vmm_k[l].base || !w.vmm_v[l].base) continue; // host-mapped global layer
            const size_t prev = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            bool ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            if (!ok && !repacked_entries.empty()) {
                // Retry once after evicting additional repacked shadow headroom on device d.
                evict_repacked_for_bytes(d, std::max<size_t>(256ull << 20, need_bytes * 4u));
                ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            }
            // #11063: Reclaim GPU vision cache (if resident/cached on this device) before failing elastic KV growth.
            if (!ok && vision && vision->use_gpu() && d == vision->gpu_device()) {
                vision->release_gpu_cache();
                ok = w.vmm_k[l].ensure_mapped(need_bytes) && w.vmm_v[l].ensure_mapped(need_bytes);
            }
            const size_t now = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            if (now > prev) {
                w.alloc_bytes += (now - prev);
                rt_info.vram_bytes[d] = model.vram_bytes[d] + w.alloc_bytes;
                grew_dev[d] = true;
            }
            if (!ok) {
                cudaSetDevice(0);
                throw std::runtime_error("CUDA VMM elastic KV grow failed on layer " + std::to_string(l));
            }
            new_min_mapped = std::min(new_min_mapped, std::min(w.vmm_k[l].mapped_bytes, w.vmm_v[l].mapped_bytes));
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            if (!grew_dev[d]) continue;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        kv_mapped_tokens = (rb > 0 && new_min_mapped != SIZE_MAX)
                               ? std::min(max_ctx, static_cast<int>(new_min_mapped / rb))
                               : target_tokens;
    }

    // ---- Penalties & Verification Helpers ----

    void ensure_pen_buf(int td, size_t need) {
        constexpr size_t kMaxEntries = static_cast<size_t>(INT_MAX) - 255u;
        if (need > kMaxEntries) throw std::overflow_error("penalty entry count exceeds launch range");
        if (need <= pen_cap) return;
        const size_t doubled = (pen_cap == 0)
                                   ? 1024u
                                   : ((pen_cap <= kMaxEntries / 2u) ? (pen_cap * 2u) : kMaxEntries);
        const size_t new_cap = std::max(need, doubled);
        if (new_cap > kMaxEntries) throw std::overflow_error("penalty buffer capacity exceeds launch range");
        const size_t bytes = new_cap * sizeof(int32_t);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[td].stream));
        struct CudaIntGuard {
            int32_t* p = nullptr;
            ~CudaIntGuard() { if (p) cudaFree(p); }
            int32_t* release() { int32_t* out = p; p = nullptr; return out; }
        };
        CudaIntGuard nr, ni, nc;
        GLIMMER_CUDA_CHECK(cudaMalloc(&nr.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&ni.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&nc.p, bytes));
        if (d_pen_rows) cudaFree(d_pen_rows);
        if (d_pen_ids)  cudaFree(d_pen_ids);
        if (d_pen_cnts) cudaFree(d_pen_cnts);
        d_pen_rows = nr.release();
        d_pen_ids  = ni.release();
        d_pen_cnts = nc.release();
        pen_cap = new_cap;
    }

    static void validate_penalties(const SampleOptions& opts) {
        if (!std::isfinite(opts.penalty_repeat) || opts.penalty_repeat <= 0.0f ||
            !std::isfinite(opts.penalty_freq) || !std::isfinite(opts.penalty_present)) {
            throw std::invalid_argument("Invalid penalty parameter");
        }
    }

    void apply_penalties_gpu(int base_row, int n_rows, const std::vector<int32_t>& hist,
                             const int32_t* extra_draft, const SampleOptions& opts) {
        if (!opts.penalties_active() || n_rows <= 0) return;
        validate_penalties(opts);
        const int vocab = model.cfg.vocab_size;
        const int last_n = opts.penalty_last_n;
        auto elem_at = [&](size_t idx) -> int32_t {
            return (idx < hist.size()) ? hist[idx] : extra_draft[1 + (idx - hist.size())];
        };
        size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size())
                               ? 0
                               : (hist.size() - static_cast<size_t>(last_n));
        size_t win_end = hist.size();
        std::unordered_map<int32_t, int32_t> counts;
        counts.reserve(std::min<size_t>((win_end - win_start) + static_cast<size_t>(n_rows), 4096u));
        for (size_t i = win_start; i < win_end; ++i) {
            const int32_t id = elem_at(i);
            if (id >= 0 && id < vocab) ++counts[id];
        }
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        const size_t est = std::min<size_t>(counts.size() * static_cast<size_t>(n_rows) + static_cast<size_t>(n_rows), 65536u);
        h_pen_rows.reserve(est);
        h_pen_ids.reserve(est);
        h_pen_cnts.reserve(est);
        for (int r = 0; r < n_rows; ++r) {
            if (r > 0 && extra_draft != nullptr) {
                const int32_t push_id = elem_at(win_end++);
                if (push_id >= 0 && push_id < vocab) ++counts[push_id];
                if (last_n >= 0 && (win_end - win_start) > static_cast<size_t>(last_n)) {
                    const int32_t pop_id = elem_at(win_start++);
                    if (pop_id >= 0 && pop_id < vocab) {
                        auto it = counts.find(pop_id);
                        if (it != counts.end()) {
                            if (--it->second <= 0) counts.erase(it);
                        }
                    }
                }
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(base_row + r);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        const size_t n_entries = h_pen_ids.size();
        if (n_entries == 0) return;
        const int td = tail_device();
        auto& w = ws[td];
        ensure_pen_buf(td, n_entries);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = n_entries * sizeof(int32_t);
        const int n_entries_i = static_cast<int>(n_entries);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rows, h_pen_rows.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids, h_pen_ids.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), bytes, cudaMemcpyHostToDevice, w.stream));
        kernels::k_apply_penalties_sparse<<<(n_entries_i + 255) / 256, 256, 0, w.stream>>>(
            w.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts, n_entries_i,
            opts.penalty_repeat, opts.penalty_freq, opts.penalty_present);
    }

    void ensure_pen_row_params(int td, int n_rows) {
        if (n_rows <= pen_param_cap && d_pen_rep && d_pen_freq && d_pen_pres) return;
        const int new_cap = std::max({16, n_rows, pen_param_cap * 2});
        const size_t bytes = static_cast<size_t>(new_cap) * sizeof(float);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[td].stream));
        struct CudaFloatGuard {
            float* p = nullptr;
            ~CudaFloatGuard() { if (p) cudaFree(p); }
            float* release() { float* out = p; p = nullptr; return out; }
        };
        CudaFloatGuard nr, nf, np;
        GLIMMER_CUDA_CHECK(cudaMalloc(&nr.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&nf.p, bytes));
        GLIMMER_CUDA_CHECK(cudaMalloc(&np.p, bytes));
        if (d_pen_rep)  cudaFree(d_pen_rep);
        if (d_pen_freq) cudaFree(d_pen_freq);
        if (d_pen_pres) cudaFree(d_pen_pres);
        d_pen_rep = nr.release();
        d_pen_freq = nf.release();
        d_pen_pres = np.release();
        pen_param_cap = new_cap;
    }

    void apply_penalties_batch_step_gpu(const std::vector<int>& step_slots, int B_run) {
        const int vocab = model.cfg.vocab_size;
        h_pen_rep.assign(static_cast<size_t>(B_run), 1.0f);
        h_pen_freq.assign(static_cast<size_t>(B_run), 0.0f);
        h_pen_pres.assign(static_cast<size_t>(B_run), 0.0f);
        h_pen_rows.clear();
        h_pen_ids.clear();
        h_pen_cnts.clear();
        std::unordered_map<int32_t, int32_t> counts;
        for (int i = 0; i < B_run; ++i) {
            const int s = step_slots[static_cast<size_t>(i)];
            const auto& st = batch_slots_state[static_cast<size_t>(s)];
            if (!st.opts.penalties_active()) continue;
            validate_penalties(st.opts);
            h_pen_rep[static_cast<size_t>(i)] = st.opts.penalty_repeat;
            h_pen_freq[static_cast<size_t>(i)] = st.opts.penalty_freq;
            h_pen_pres[static_cast<size_t>(i)] = st.opts.penalty_present;
            const auto& hist = st.pen_hist;
            const int last_n = st.opts.penalty_last_n;
            const size_t win_start = (last_n < 0 || static_cast<size_t>(last_n) >= hist.size())
                                         ? 0
                                         : (hist.size() - static_cast<size_t>(last_n));
            counts.clear();
            counts.reserve(std::min<size_t>((hist.size() - win_start) + 16u, 4096u));
            for (size_t j = win_start; j < hist.size(); ++j) {
                const int32_t id = hist[j];
                if (id >= 0 && id < vocab) ++counts[id];
            }
            for (const auto& kv : counts) {
                h_pen_rows.push_back(i);
                h_pen_ids.push_back(kv.first);
                h_pen_cnts.push_back(kv.second);
            }
        }
        const size_t n_entries = h_pen_ids.size();
        if (n_entries == 0) return;
        const int td = tail_device();
        auto& tw = ws[td];
        ensure_pen_buf(td, n_entries);
        ensure_pen_row_params(td, B_run);
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const size_t bytes = n_entries * sizeof(int32_t);
        const size_t pbytes = static_cast<size_t>(B_run) * sizeof(float);
        const int n_entries_i = static_cast<int>(n_entries);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rows, h_pen_rows.data(), bytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_ids, h_pen_ids.data(), bytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_cnts, h_pen_cnts.data(), bytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_rep, h_pen_rep.data(), pbytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_freq, h_pen_freq.data(), pbytes, cudaMemcpyHostToDevice, tw.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_pen_pres, h_pen_pres.data(), pbytes, cudaMemcpyHostToDevice, tw.stream));
        kernels::k_apply_penalties_sparse_per_row<<<(n_entries_i + 255) / 256, 256, 0, tw.stream>>>(
            tw.logits, vocab, d_pen_rows, d_pen_ids, d_pen_cnts, n_entries_i,
            d_pen_rep, d_pen_freq, d_pen_pres);
    }

    std::vector<int32_t> read_argmax_ids(int count) {
        const int td = tail_device();
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        check_tp_ar_ok();
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    int32_t read_argmax_one() {
        const int td = tail_device();
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        check_tp_ar_ok();
        return h_out_ids.get()[0];
    }

    int32_t next_token(int row_idx, const SampleOptions& opts, std::mt19937_64& rng) {
        const int td = tail_device();
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if (opts.temperature <= 0.0f) {
            if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
                constexpr int kSplits = 32;
                kernels::k_argmax_s1<<<dim3(kSplits, 1), 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                    w.topk_part, model.cfg.vocab_size, kSplits);
                kernels::k_argmax_s2<<<1, 32, 0, w.stream>>>(
                    w.topk_part, w.argmax_ids, kSplits, model.cfg.vocab_size);
            } else {
                kernels::k_argmax<<<1, 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
                    w.argmax_ids, model.cfg.vocab_size);
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids, sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            check_tp_ar_ok();
            return h_out_ids.get()[0];
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            h_logits.data(),
            w.logits + static_cast<size_t>(row_idx) * static_cast<size_t>(model.cfg.vocab_size),
            static_cast<size_t>(model.cfg.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        check_tp_ar_ok();
        return sample_from_logits(h_logits.data(), model.cfg.vocab_size, opts, rng);
    }

    std::vector<int32_t> verify_tokens_greedy(int count) {
        const int td = tail_device();
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if ((model.cfg.vocab_size & 3) == 0 && w.topk_part != nullptr) {
            const int splits = (count <= 4) ? 32 : 20;
            kernels::k_argmax_s1<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(count)), 256, 0, w.stream>>>(
                w.logits, w.topk_part, model.cfg.vocab_size, splits);
            kernels::k_argmax_s2<<<static_cast<unsigned>(count), 32, 0, w.stream>>>(
                w.topk_part, w.argmax_ids, splits, model.cfg.vocab_size);
        } else {
            kernels::k_argmax<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
                w.logits, w.argmax_ids, model.cfg.vocab_size);
        }
        return read_argmax_ids(count);
    }

    std::vector<int32_t> verify_tokens_leviathan(int count, const SampleOptions& opts,
                                                 std::mt19937_64& rng, uint32_t step_idx,
                                                 int& out_accepted) {
        const int td = tail_device();
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const uint64_t step_seed = rng();
        kernels::k_verify_leviathan<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
            w.logits, w.df_ids, w.df_cands, w.df_cand_q,
            w.argmax_ids, w.df_accept, vocab, inv_temp,
            opts.top_k, opts.top_p, opts.min_p, step_seed, step_idx);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        check_tp_ar_ok();
        out_accepted = 0;
        while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    std::vector<int32_t> verify_tokens_ze(int count, const int32_t* h_draft_ids,
                                          const SampleOptions& opts, uint64_t ze_seed,
                                          uint64_t abs_pos0, int& out_accepted) {
        const int td = tail_device();
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const int32_t* d_draft = nullptr;
        if (h_draft_ids != nullptr) {
            if (!w.df_ids) {
                w.df_ids = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                w.df_accept = w.alloc<int32_t>(static_cast<size_t>(kMaxSoloVerify));
                rt_info.vram_bytes[td] = model.vram_bytes[td] + w.alloc_bytes;
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_ids, h_draft_ids,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
            d_draft = w.df_ids;
        }
        kernels::k_verify_exp_race<<<static_cast<unsigned>(count), 256, 0, w.stream>>>(
            w.logits, d_draft, w.argmax_ids, h_draft_ids ? w.df_accept : nullptr,
            vocab, inv_temp, opts.top_k, opts.top_p, opts.min_p, ze_seed, abs_pos0);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.argmax_ids,
                                           static_cast<size_t>(count) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        if (h_draft_ids) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_acc.get(), w.df_accept,
                                               static_cast<size_t>(count) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        out_accepted = 0;
        if (h_draft_ids) {
            while (out_accepted < count - 1 && h_out_acc.get()[out_accepted]) ++out_accepted;
        }
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + count);
    }

    // ---- DFlash-2 Tap Ingest & Proposal (with Fused Conv+Norm+Q8_1, Epilogue TopK16, & Host Selector) ----

    void ingest_draft_taps_body(int T) {
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        const int dcap = draft_kv_ring_cap;

        project(w, model.df_fc, w.taps, w.df_ctx, T, false);
        kernels::launch_rmsnorm(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, T, dc.n_embd, dc.rms_eps, w.stream);

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            if (allow_tc16(w) && T >= 4 && T <= 64 &&
                dl.wk.sm86_tiled_kind == dl.wv.sm86_tiled_kind &&
                tiled_ext::is_any_inplace_tiled(dl.wk.sm86_tiled_kind) &&
                dl.wk.n_in == dc.n_embd && dl.wv.n_in == dc.n_embd &&
                ((dc.n_embd & 31) == 0) &&
                ((dl.wk.n_out & 15) == 0) && ((dl.wv.n_out & 15) == 0)) {
                if (l == 0 || !w.q8_1_valid) {
                    glimmer_quantize_q8_1(w.df_ctx, w.q8_1, dc.n_embd, T, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!tiled_ext::launch_any_tiled_multi_tc(
                        dl.wk.sm86_tiled_kind,
                        dl.wk.d_ptr, w.k, dl.wk.n_out,
                        dl.wv.d_ptr, w.v, dl.wv.n_out,
                        nullptr, nullptr, 0, nullptr, nullptr, 0,
                        w.q8_1, dl.wk.n_in, T, w.stream)) {
                    project(w, dl.wk, w.df_ctx, w.k, T, true);
                    project(w, dl.wv, w.df_ctx, w.v, T, true);
                } else {
                    ++dispatch_cnt.tiled_qkvg;
                }
            } else {
                project(w, dl.wk, w.df_ctx, w.k, T, l > 0);
                project(w, dl.wv, w.df_ctx, w.v, T, true);
            }
            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>(T)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);
        }
    }

    void ingest_draft_taps(int T, int df_pos0) {
        if (!model.df_cfg.enabled || T <= 0) return;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos0);
        note_draft_kv_write(df_pos0, T);
        ingest_draft_taps_body(T);
    }

    void ingest_draft_taps_16_graph(int df_pos0) {
        if (!model.df_cfg.enabled) return;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos0);
        note_draft_kv_write(df_pos0, kMaxDraft);
        auto body = [&]() { ingest_draft_taps_body(kMaxDraft); };
        if (prof_ops_active || has_cpu_ffn ||
            !run_or_capture_graph(model.draft_device, w.stream, graph_tap_ingest16, graph_tap_ingest16_state,
                                  body, nullptr, /*warmup_first=*/true)) {
            body();
        }
    }

    void prewarm_solo_graphs_ada() {
        if (!ada_sm89::is_ada_sm89(ws[0].sm_major, ws[0].sm_minor)) return;
        if (model.num_gpus != 1 || has_cpu_ffn || prof_ops || paged_batch_active || max_ctx < 256) return;
        auto& w = ws[0];
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        // #11509: Check actual free VRAM before pre-capturing multi-graph executables.
        // On tight Windows WDDM cards (e.g. 12 GB RTX 4070 Ti with DFlash-2 loaded), uploading 6 full-model
        // CUDA graphs overflows dedicated VRAM into 4+ GiB Shared GPU Memory and triggers VidMm packet stalls.
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
#ifdef _WIN32
        constexpr size_t kMinPrewarmBytes = 2048ull << 20;
        constexpr size_t kMinSuffixPrewarmBytes = 3072ull << 20;
#else
        constexpr size_t kMinPrewarmBytes = 768ull << 20;
        constexpr size_t kMinSuffixPrewarmBytes = 1536ull << 20;
#endif
        if (free_b < kMinPrewarmBytes) return;
        ensure_kv_mapped(std::min(max_ctx, 64));
        std::vector<int32_t> dummy_ids(64u, 0);
        if (model.df_cfg.enabled) {
            // Capture graph_draft (state 0->1->2)
            (void)draft_propose(0, 0);
            (void)draft_propose(0, 0);
            // Capture graph_greedy_taps[W=16] (state 0->1->2)
            const int df_w = std::min(draft_offer_k + 1, model.df_cfg.block_size);
            if (df_w <= max_ctx) {
                forward_target(dummy_ids.data(), df_w, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                forward_target(dummy_ids.data(), df_w, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
            }
            // Capture graph_tap_ingest16 (state 0->1->2)
            if (condloop::draft_ring_cap_valid(draft_kv_ring_cap, draft_sw_win, max_ctx)) {
                ingest_draft_taps_16_graph(0);
                ingest_draft_taps_16_graph(0);
            }
            // Pre-capture suffix verify graphs (W=8, 32, 64) only when ample VRAM headroom remains
            if (use_suffix && max_ctx >= 64 && free_b >= kMinSuffixPrewarmBytes) {
                forward_target(dummy_ids.data(), 8, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                forward_target(dummy_ids.data(), 8, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                const int max_w = (use_bitplane_head && model.cfg.logit_scale > 0.0f)
                                      ? kMaxSoloVerify
                                      : std::min(kMaxSoloVerify, max_logit_rows);
                if (max_w >= 32) {
                    forward_target(dummy_ids.data(), 32, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                    forward_target(dummy_ids.data(), 32, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                }
                if (max_w >= 64) {
                    forward_target(dummy_ids.data(), 64, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                    forward_target(dummy_ids.data(), 64, 0, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
                }
            }
        } else {
            forward_target(dummy_ids.data(), 1, 0, LogitMode::LastGreedyArgmax, /*capture_taps=*/false);
            forward_target(dummy_ids.data(), 1, 0, LogitMode::LastGreedyArgmax, /*capture_taps=*/false);
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        cached_prompt.clear();
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_corrupted = false;
    }

    void target_verify16_body_gpu() {
        auto& w = ws[0];
        if (can_gpu_embed() && model.num_gpus == 1) {
            gather_embed_gpu(w, w.d_tok_ids, w.res, kMaxDraft, /*rms_norm=*/true);
        }
        forward_target_body(kMaxDraft, LogitMode::AllGreedyArgmax, /*capture_taps=*/true);
    }

    void draft_propose_body_gpu(DeviceWorkspace& w, bool gpu_anchor_emb, bool gpu_sel_in_graph,
                                bool force_linear_chain = false) {
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const int dsw = draft_sw_win;
        const int dcap = draft_kv_ring_cap;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));

        if (gpu_anchor_emb) {
            gather_embed_gpu(w, w.df_anchor, w.df_x, 1, /*rms_norm=*/false);
        }
        kernels::k_fill_mask_rows<<<((H >> 2) + 255) / 256, 256, 0, w.stream>>>(
            w.df_x, w.df_mask_emb, M, H);
        // Layer 0 initial RMSNorm
        kernels::launch_rmsnorm(w.df_x, model.df_layers[0].attn_norm.d_ptr, w.df_norm, M, H, dc.rms_eps, w.stream);

        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            // Pre-attention conv_proj + fused conv(side=0) + Q8_1 quantization
            project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, M, false);
            const bool qkv_quant = !is_float_qtype(dl.wq.qtype) && !is_float_qtype(dl.wk.qtype) &&
                                   !is_float_qtype(dl.wv.qtype) && ((H & 31) == 0) &&
                                   !dl.wq.packed && !dl.wk.packed && !dl.wv.packed &&
                                   !dl.wq.nvfp4_prepacked && !dl.wk.nvfp4_prepacked && !dl.wv.nvfp4_prepacked &&
                                   !will_use_fp4_tc(w, dl.wq, M) && !will_use_fp4_tc(w, dl.wk, M) &&
                                   !will_use_fp4_tc(w, dl.wv, M);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr,
                qkv_quant ? nullptr : w.df_prep,
                qkv_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 0, w.stream);
            if (qkv_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            if (M >= 4 && M <= nvfp4_fast_max_t(w) && use_nvfp4_fast(w) &&
                dl.wq.nvfp4_prepacked && dl.wk.nvfp4_prepacked && dl.wv.nvfp4_prepacked) {
                auto* act48 = reinterpret_cast<uint8_t*>(w.x_f16);
                if (nvfp4fast::quant_f32_to_act48(w.df_prep, M, dl.wq.n_in, act48, w.stream) &&
                    nvfp4fast::launch_nvfp4_tc_multi_qkvg(
                        dl.wq.d_nvfp4_fp4, dl.wq.d_nvfp4_sf, dl.wq.nvfp4_scale, w.q, dl.wq.n_out,
                        dl.wk.d_nvfp4_fp4, dl.wk.d_nvfp4_sf, dl.wk.nvfp4_scale, w.k, dl.wk.n_out,
                        dl.wv.d_nvfp4_fp4, dl.wv.d_nvfp4_sf, dl.wv.nvfp4_scale, w.v, dl.wv.n_out,
                        nullptr, nullptr, 1.0f, nullptr, 0,
                        dl.wq.nvfp4_kb16_pad, act48, dl.wq.n_in, M, w.stream)) {
                    w.x_f16_fmt = ActBufFormat::NvFp4Act48;
                    w.q8_1_valid = false;
                    ++dispatch_cnt.nvfp4_qkvg;
                } else {
                    project(w, dl.wq, w.df_prep, w.q, M, qkv_quant);
                    project(w, dl.wk, w.df_prep, w.k, M, true);
                    project(w, dl.wv, w.df_prep, w.v, M, true);
                }
            } else if (allow_tc16(w) && M >= 4 && M <= 64 &&
                dl.wq.sm86_tiled_kind == dl.wk.sm86_tiled_kind &&
                dl.wq.sm86_tiled_kind == dl.wv.sm86_tiled_kind &&
                (dl.wq.sm86_tiled_kind == tiled86::kQ4K || dl.wq.sm86_tiled_kind == tiled86::kQ6K ||
                 tiled_ext::is_ext_inplace_tiled(dl.wq.sm86_tiled_kind))) {
                if (!tiled_ext::launch_any_tiled_multi_tc(
                        dl.wq.sm86_tiled_kind,
                        dl.wq.d_ptr, w.q, dl.wq.n_out,
                        dl.wk.d_ptr, w.k, dl.wk.n_out,
                        dl.wv.d_ptr, w.v, dl.wv.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, dl.wq.n_in, M, w.stream)) {
                    project(w, dl.wq, w.df_prep, w.q, M, qkv_quant);
                    project(w, dl.wk, w.df_prep, w.k, M, true);
                    project(w, dl.wv, w.df_prep, w.v, M, true);
                } else {
                    ++dispatch_cnt.tiled_qkvg;
                }
            } else if (allow_tc16(w) &&
                dl.wq.sm86_tiled_kind == tiled86::kNone && dl.wk.sm86_tiled_kind == tiled86::kNone && dl.wv.sm86_tiled_kind == tiled86::kNone &&
                dl.wq.qtype == 12 && dl.wk.qtype == 12 && dl.wv.qtype == 12 && M >= 4 && M <= 16) {
                const bool dmulti_ok =
                    (ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor) &&
                     ada_sm89::launch_ada_tc_q4k_multi(
                         dl.wq.d_ptr, w.q, dl.wq.n_out,
                         dl.wk.d_ptr, w.k, dl.wk.n_out,
                         dl.wv.d_ptr, w.v, dl.wv.n_out,
                         nullptr, nullptr, 0,
                         w.q8_1, dl.wq.n_in, M, w.stream)) ||
                    (w.sm_major == 8 && w.sm_minor == 6 &&
                     tc16::launch_tc16_q4k_multi_3stage(
                        dl.wq.d_ptr, w.q, dl.wq.n_out,
                        dl.wk.d_ptr, w.k, dl.wk.n_out,
                        dl.wv.d_ptr, w.v, dl.wv.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, dl.wq.n_in, M, w.stream)) ||
                    tc16::launch_tc16_q4k_multi(
                        dl.wq.d_ptr, w.q, dl.wq.n_out,
                        dl.wk.d_ptr, w.k, dl.wk.n_out,
                        dl.wv.d_ptr, w.v, dl.wv.n_out,
                        nullptr, nullptr, 0,
                        w.q8_1, dl.wq.n_in, M, w.stream);
                if (!dmulti_ok) {
                    project(w, dl.wq, w.df_prep, w.q, M, qkv_quant);
                    project(w, dl.wk, w.df_prep, w.k, M, true);
                    project(w, dl.wv, w.df_prep, w.v, M, true);
                }
            } else {
                project(w, dl.wq, w.df_prep, w.q, M, qkv_quant);
                project(w, dl.wk, w.df_prep, w.k, M, true);
                project(w, dl.wv, w.df_prep, w.v, M, true);
            }

            kernels::k_qk_norm_rope_kv<<<dim3(static_cast<unsigned>(dc.n_head + dc.n_kv), static_cast<unsigned>(M)),
                                         static_cast<unsigned>(dc.head_dim / 2), 0, w.stream>>>(
                w.q, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dcap, false);

            if (use_kv_split && w.kv_part_o != nullptr &&
                dc.n_head == 32 && dc.n_kv == 8 && dc.head_dim == 128 && M <= kMaxDraft) {
                const int df_tc_splits = (w.sm_count >= 120) ? 16 : 8;
                if (fatc::available(w.sm_major, w.sm_minor) &&
                    fatc::launch_dflash_gqa4_splitk_tc(
                        w.q, w.df_cache_k[l], w.df_cache_v[l],
                        w.kv_part_o, w.kv_part_m, w.kv_part_l,
                        w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim,
                        dsw, dcap, attn_scale, df_tc_splits, w.sm_major, w.stream, 0, w.df_d_min_pos, w.sm_minor)) {
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        M, dc.n_head, dc.head_dim, df_tc_splits, df_tc_splits, w.stream);
                } else {
                    constexpr int kDfSplits = 8;
                    const dim3 df_g1(static_cast<unsigned>(dc.n_kv), static_cast<unsigned>((M + 1) / 2), kDfSplits);
                    if (use_fast_exp2) {
                        kernels::k_gqa4_attention_fp16_split_s1<true><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits, 0, w.df_d_min_pos);
                    } else {
                        kernels::k_gqa4_attention_fp16_split_s1<false><<<df_g1, 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, attn_scale, kDfSplits, 0, w.df_d_min_pos);
                    }
                    kernels::launch_gqa_split_reduce(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        M, dc.n_head, dc.head_dim, kDfSplits, kDfSplits, w.stream);
                }
            } else {
                kernels::k_gqa_attention_fp16_w<<<dim3(static_cast<unsigned>(dc.n_head), static_cast<unsigned>(M)), 256, 0, w.stream>>>(
                    w.q, w.df_cache_k[l], w.df_cache_v[l], w.attn_out,
                    w.df_d_kv_len, dc.n_head, dc.n_kv, dc.head_dim, dsw, dcap, false, attn_scale, w.df_d_min_pos);
            }

            project(w, dl.wo, w.attn_out, w.branch, M, false);
            // Fused post-attn conv(side=1) + residual add + FFN RMSNorm!
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.attn_conv_base.d_ptr,
                dl.ffn_norm.d_ptr, w.df_norm, nullptr, M, H, 1, dc.rms_eps, w.stream, 0);

            // FFN pre-conv + fused conv(side=0) + Q8_1 quantization
            project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, M, false);
            const bool gu_quant = !is_float_qtype(dl.wffn_gate.qtype) && !is_float_qtype(dl.wffn_up.qtype) &&
                                  ((H & 31) == 0) &&
                                  !dl.wffn_gate.packed && !dl.wffn_up.packed &&
                                  !dl.wffn_gate.nvfp4_prepacked && !dl.wffn_up.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_gate, M) && !will_use_fp4_tc(w, dl.wffn_up, M);
            kernels::launch_dflash_conv_q8_1(
                w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr,
                gu_quant ? nullptr : w.df_prep,
                gu_quant ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 0, w.stream);
            if (gu_quant) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }

            const bool dn_quant = !is_float_qtype(dl.wffn_down.qtype) && ((I & 31) == 0) &&
                                  will_use_q8_1_proj(w, dl.wffn_down, M, false) &&
                                  !dl.wffn_down.nvfp4_prepacked &&
                                  !will_use_fp4_tc(w, dl.wffn_down, M);
            if (M >= 4 && M <= nvfp4_fast_max_t(w) && use_nvfp4_fast(w) &&
                dl.wffn_gate.nvfp4_prepacked && dl.wffn_up.nvfp4_prepacked && dl.wffn_down.nvfp4_prepacked &&
                (I & 63) == 0 && (H & 63) == 0 && w.ffn_q8_1 != nullptr) {
                auto* act_in = reinterpret_cast<uint8_t*>(w.x_f16);
                auto* act_mid = reinterpret_cast<uint8_t*>(w.ffn_q8_1);
                if (nvfp4fast::quant_f32_to_act48(w.df_prep, M, H, act_in, w.stream) &&
                    nvfp4fast::launch_nvfp4_tc_ffn_gu_act48(
                        dl.wffn_gate.d_nvfp4_fp4, dl.wffn_gate.d_nvfp4_sf, dl.wffn_gate.nvfp4_scale,
                        dl.wffn_up.d_nvfp4_fp4, dl.wffn_up.d_nvfp4_sf, dl.wffn_up.nvfp4_scale,
                        dl.wffn_gate.nvfp4_kb16_pad, act_in, act_mid, H, I, M, w.stream) &&
                    nvfp4fast::launch_nvfp4_tc_small_t(
                        dl.wffn_down.d_nvfp4_fp4, dl.wffn_down.d_nvfp4_sf,
                        dl.wffn_down.nvfp4_kb16_pad, dl.wffn_down.nvfp4_scale,
                        act_mid, w.branch, w.kv_part_o, w.kv_part_o_floats,
                        I, H, M, w.sm_count, w.stream)) {
                    ++dispatch_cnt.nvfp4_ffn;
                    ++dispatch_cnt.nvfp4_tc;
                    w.q8_1_valid = false;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                } else {
                    project(w, dl.wffn_gate, w.df_prep, w.ffn_g, M, gu_quant);
                    project(w, dl.wffn_up, w.df_prep, w.ffn_u, M, true);
                    kernels::k_swiglu_inplace<<<(((M * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                        w.ffn_g, w.ffn_u, M * I);
                    project(w, dl.wffn_down, w.ffn_act, w.branch, M, false);
                }
            } else if (allow_tc16(w) && gu_quant && dn_quant && w.ffn_q8_1 != nullptr &&
                dl.wffn_gate.sm86_tiled_kind == dl.wffn_up.sm86_tiled_kind &&
                tiled_ext::is_any_inplace_tiled(dl.wffn_gate.sm86_tiled_kind) &&
                dl.wffn_gate.n_out == I && dl.wffn_up.n_out == I &&
                (I & 255) == 0 && M >= 4 && M <= 64 &&
                tiled_ext::launch_any_tiled_ffn_gu_tc(
                    dl.wffn_gate.sm86_tiled_kind, dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr, w.q8_1, w.ffn_q8_1,
                    dl.wffn_gate.n_in, I, M, w.stream)) {
                ++dispatch_cnt.tiled_ffn;
                bool d_ok = false;
                if (dl.wffn_down.sm86_tiled_kind == tiled86::kQ4K) {
                    d_ok = tiled86::launch_q4k_tiled_tc(
                        dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                        I, H, M, w.stream);
                    if (d_ok) ++dispatch_cnt.tiled_tc;
                } else if (tiled86::is_inplace_tiled(dl.wffn_down.sm86_tiled_kind)) {
                    d_ok = tiled86::launch_tiled_tc(
                        dl.wffn_down.sm86_tiled_kind, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                        I, H, M, w.stream);
                    if (d_ok) ++dispatch_cnt.tiled_tc;
                } else if (tiled_ext::is_ext_inplace_tiled(dl.wffn_down.sm86_tiled_kind)) {
                    d_ok = tiled_ext::launch_ext_tiled_tc(
                        dl.wffn_down.sm86_tiled_kind, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                        I, H, M, w.sm_count, w.stream);
                    if (d_ok) ++dispatch_cnt.tiled_ext_tc;
                } else {
                    d_ok = amp86::launch_amp86_tc(dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, w.stream, tc16_bm_mode) ||
                           glimmer_tc16_dispatch(dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, tc16_bm_mode, w.stream) ||
                           glimmer_gemv_q8_1(dl.wffn_down.qtype, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, w.stream);
                }
                if (!d_ok) throw std::runtime_error("draft tiled zero-copy ffn_down failed");
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (ada_sm89::is_ada_sm89(w.sm_major, w.sm_minor) && allow_tc16(w) &&
                gu_quant && dn_quant && w.ffn_q8_1 != nullptr &&
                dl.wffn_gate.qtype == 12 && dl.wffn_up.qtype == 12 && dl.wffn_down.qtype == 12 &&
                (I & 255) == 0 && M >= 4 && M <= 16 &&
                ada_sm89::launch_ada_tc_q4k_ffn_gu_swiglu_q8_1(
                    dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr, w.q8_1, w.ffn_q8_1,
                    dl.wffn_gate.n_in, I, M, w.stream) &&
                ((H <= 8192 && w.kv_part_o != nullptr && tc16_bm_mode == 0 &&
                  ada_sm89::launch_ada_tc_q4k_splitk(
                      dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                      I, H, M, w.stream)) ||
                 ada_sm89::launch_ada_tc_dispatch(
                     12, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, tc16_bm_mode, w.stream))) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else {
                const bool df_zc = (w.sm_major >= 8 && w.ffn_q8_1 != nullptr &&
                                    dl.wffn_down.qtype == 12 && (I & 255) == 0);
                if (gu_quant && dn_quant && allow_tc16(w) &&
                    dl.wffn_gate.sm86_tiled_kind == tiled86::kNone && dl.wffn_up.sm86_tiled_kind == tiled86::kNone &&
                    dl.wffn_gate.qtype == 12 && dl.wffn_up.qtype == 12 &&
                    dl.wffn_gate.n_out == I && dl.wffn_up.n_out == I &&
                    tc16::launch_tc16_q4k_ffn_gu_swiglu_q8_1(
                        dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr, w.q8_1,
                        df_zc ? w.ffn_q8_1 : static_cast<void*>(w.ffn_act),
                        dl.wffn_gate.n_in, I, M, w.stream)) {
                    if (df_zc) {
                        bool d_ok = false;
                        if (w.kv_part_o != nullptr && tc16_bm_mode == 0) {
                            d_ok = tc16::launch_tc16_q4k_splitk(
                                dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, w.kv_part_o, w.kv_part_o_floats,
                                I, H, M, w.stream, 0, 0, use_q4k_group_repack);
                        }
                        if (!d_ok && use_q4k_group_repack) {
                            d_ok = tc16::launch_tc16_wide(12, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, w.stream, tc16_bm_mode, true);
                        }
                        if (!d_ok) {
                            d_ok = glimmer_tc16_dispatch(12, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, tc16_bm_mode, w.stream);
                        }
                        if (!d_ok) {
                            d_ok = glimmer_gemv_q8_1(12, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, w.stream);
                        }
                        if (!d_ok) throw std::runtime_error("draft zero-copy ffn_down failed");
                        w.q8_1_valid = false;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                    } else {
                        const size_t ffn_q8_bytes = static_cast<size_t>(M) * (static_cast<size_t>(I) >> 5) * 36u;
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            w.q8_1, w.ffn_act, ffn_q8_bytes, cudaMemcpyDeviceToDevice, w.stream));
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                        project(w, dl.wffn_down, w.ffn_act, w.branch, M, dn_quant);
                    }
                } else {
                    project(w, dl.wffn_gate, w.df_prep, w.ffn_g, M, gu_quant);
                    project(w, dl.wffn_up, w.df_prep, w.ffn_u, M, true);

                    if (dn_quant) {
                        kernels::launch_swiglu_quant_q8_1(
                            w.ffn_g, w.ffn_u, reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), M * I, false, w.stream);
                        w.q8_1_valid = true;
                        w.x_f16_fmt = ActBufFormat::Invalid;
                    } else {
                        kernels::k_swiglu_inplace<<<(((M * I + 3) >> 2) + 255) / 256, 256, 0, w.stream>>>(
                            w.ffn_g, w.ffn_u, M * I);
                    }
                    project(w, dl.wffn_down, w.ffn_act, w.branch, M, dn_quant);
                }
            }

            // Fused post-FFN conv(side=1) + residual add + next layer attn_norm (or output_norm rows 1..15)!
            const bool last_df = (l == dc.n_layers - 1);
            const float* next_nw = last_df ? model.df_output_norm.d_ptr
                                           : model.df_layers[l + 1].attn_norm.d_ptr;
            const int norm_start = last_df ? 1 : 0;
            const bool lm_q8 = last_df && !is_float_qtype(model.output_weight_draft.qtype) &&
                               !model.output_weight_draft.nvfp4_prepacked && ((H & 31) == 0);
            kernels::launch_dflash_conv_add_rmsnorm_q8_1(
                w.df_x, w.branch, w.df_delta, dl.ffn_conv_base.d_ptr,
                next_nw, w.df_norm,
                lm_q8 ? reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1) : nullptr,
                M, H, 1, dc.rms_eps, w.stream, norm_start);
            if (lm_q8) {
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
            }
        }

        // Score 15 rows against target LM head: fast 4-bit INT8 TC bit-plane Top-16 when available,
        // else full LM head projection + fused logit epilogue topk16.
        const bool reuse_lm_q8 = !is_float_qtype(model.output_weight_draft.qtype) &&
                                 !model.output_weight_draft.nvfp4_prepacked && ((H & 31) == 0);
        bool have_row_alpha = false;
        if (!(use_bitplane_head && model.draft_device == tail_device() &&
              bp_head.draft_topk16_fast(w.df_norm, reuse_lm_q8 ? w.q8_1 : nullptr, 15,
                                        dc.logit_scale, dc.logit_softcap,
                                        w.df_cands, w.df_cand_cnt, w.stream))) {
            project(w, model.output_weight_draft, w.df_norm, w.logits, 15, reuse_lm_q8);
            const bool want_logz = (df2_logz > 0.0f);
            kernels::launch_logits_epilogue_topk16(
                w.logits, w.topk_part, w.topk_part_cnt, w.df_cands, w.df_cand_cnt,
                15, cfg.vocab_size, dc.logit_scale, dc.logit_softcap, w.stream,
                want_logz ? w.topk_part_lse_m : nullptr,
                want_logz ? w.topk_part_lse_s : nullptr,
                want_logz ? w.df_row_alpha : nullptr);
            have_row_alpha = want_logz;
        }
        project(w, model.df_sel_hidden, w.df_norm, w.df_gate, 15, false);
        if (gpu_sel_in_graph) {
            const Df2SelectorMode eff_sel =
                (force_linear_chain && df2_selector == Df2SelectorMode::Tree)
                    ? Df2SelectorMode::Bellman
                    : df2_selector;
            if (eff_sel == Df2SelectorMode::Bellman) {
                kernels::launch_dflash_selector_bellman15(
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                    w.df_cands, w.df_gate, w.df_ids, w.df_cand_q, w.df_surv, w.df_anchor,
                    dc.selector_rank, cfg.vocab_size, df2_tau, /*viterbi_log=*/false,
                    w.df_cand_cnt, w.stream, df2_beta0, df2_beta_deep);
            } else if (eff_sel == Df2SelectorMode::Viterbi) {
                kernels::launch_dflash_selector_bellman15(
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                    w.df_cands, w.df_gate, w.df_ids, w.df_cand_q, w.df_surv, w.df_anchor,
                    dc.selector_rank, cfg.vocab_size, df2_tau, /*viterbi_log=*/true,
                    w.df_cand_cnt, w.stream, df2_beta0, df2_beta_deep);
            } else if (eff_sel == Df2SelectorMode::Tree) {
                kernels::launch_dflash_tree_select16(
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                    w.df_cands, w.df_gate, w.df_ids,
                    w.df_tree_parent, w.df_tree_depth, w.df_tree_mask, w.df_tree_prob,
                    w.df_anchor, dc.selector_rank, cfg.vocab_size, df2_tau,
                    w.df_cand_cnt, w.stream, df2_beta0, df2_beta_deep, df2_gamma,
                    w.df_prob_lattice,
                    have_row_alpha ? w.df_row_alpha : nullptr,
                    df2_tau_ramp, df2_logz);
            } else {
                kernels::launch_dflash_selector_chain15(
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
                    w.df_cands, w.df_gate, w.df_ids, w.df_cand_q, w.df_anchor,
                    dc.selector_rank, cfg.vocab_size, w.df_cand_cnt, w.stream);
            }
        }
    }

    std::vector<int32_t> draft_propose(int32_t anchor_id, int df_pos, bool force_linear_chain = false) {
        const auto& dc = model.df_cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        const bool gpu_anchor_emb = can_gpu_embed() && model.num_gpus == 1;
        const bool gpu_sel_in_graph = !model.selector_on_host;
        if (gpu_anchor_emb) {
            h_df_anchor.get()[0] = anchor_id;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                               cudaMemcpyHostToDevice, w.stream));
        } else {
            wait_h_emb();
            model.dequant_embeddings_to_f32(&anchor_id, 1, h_emb.get(), false);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_x, h_emb.get(),
                                               static_cast<size_t>(H) * sizeof(float),
                                               cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = model.draft_device;
            if (gpu_sel_in_graph) {
                h_df_anchor.get()[0] = anchor_id;
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, h_df_anchor.get(), sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, w.stream));
            }
        }

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos);
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_kv_len, df_pos + M);
        note_draft_kv_write(df_pos, M);

        const bool eff_linear = force_linear_chain && (df2_selector == Df2SelectorMode::Tree);
        auto draft_propose_body = [&]() {
            draft_propose_body_gpu(w, gpu_anchor_emb, gpu_sel_in_graph, eff_linear);
        };
        Turn turn;
        turn.take(this, model.draft_device, 2, w.stream);
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        cudaGraphExec_t& use_graph = eff_linear ? graph_draft_linear : graph_draft;
        uint8_t& use_state = eff_linear ? graph_draft_linear_state : graph_draft_state;
        cudaGraph_t* raw_draft_out = (!eff_linear && gpu_anchor_emb && gpu_sel_in_graph) ? &graph_draft_raw : nullptr;
        if (!run_or_capture_graph(model.draft_device, w.stream, use_graph, use_state,
                                  draft_propose_body, raw_draft_out, /*warmup_first=*/true)) {
            draft_propose_body();
        }
        turn.give();
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        if (model.selector_on_host && host_selector.ready()) {
            // Host-RAM rank-256 chain selector (~17 KiB D2H, ~1 KiB H2D, saves ~197.3 MiB VRAM!).
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cands.get(), w.df_cands, 15u * 16u * sizeof(kernels::DraftCand),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_cand_cnt.get(), w.df_cand_cnt, 15u * sizeof(uint8_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_df_gate.get(), w.df_gate, 15u * static_cast<size_t>(dc.selector_rank) * sizeof(float),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));

            host_selector.select_chain15(
                h_df_cands.get(), h_df_gate.get(),
                h_df_ids_sel.get(), h_df_cand_q_sel.get(),
                anchor_id, h_df_cand_cnt.get());

            const int td = tail_device();
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                tw.df_ids, h_df_ids_sel.get(), static_cast<size_t>(M) * sizeof(int32_t),
                cudaMemcpyHostToDevice, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                tw.df_cand_q, h_df_cand_q_sel.get(), 15u * 16u * sizeof(float),
                cudaMemcpyHostToDevice, tw.stream));
            if (model.num_gpus == 2 && model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    tw.df_cands, h_df_cands.get(), 15u * 16u * sizeof(kernels::DraftCand),
                    cudaMemcpyHostToDevice, tw.stream));
            }
            return std::vector<int32_t>(h_df_ids_sel.get(), h_df_ids_sel.get() + M);
        }

        // GPU-resident selector already executed inside draft_propose_body / graph_draft!

        if (model.num_gpus == 2 && model.draft_device != tail_device()) {
            const int td = tail_device();
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaEventRecord(ev_draft_out.get(), w.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_draft_out.get(), 0));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_ids, w.df_ids, static_cast<size_t>(M) * sizeof(int32_t),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cands, w.df_cands, 15u * 16u * sizeof(kernels::DraftCand),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(tw.df_cand_q, w.df_cand_q, 15u * 16u * sizeof(float),
                                               cudaMemcpyDefault, tw.stream));
            GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_out_ids.get(), w.df_ids,
                                           static_cast<size_t>(M) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        if (!eff_linear && df2_selector == Df2SelectorMode::Tree && w.df_tree_parent) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tree_parent.get(), w.df_tree_parent,
                                               16u * sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tree_depth.get(), w.df_tree_depth,
                                               16u * sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tree_mask.get(), w.df_tree_mask,
                                               16u * sizeof(uint16_t), cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_tree_prob.get(), w.df_tree_prob,
                                               16u * sizeof(float), cudaMemcpyDeviceToHost, w.stream));
        } else if (df2_adaptive && w.df_surv &&
                   (eff_linear || df2_selector == Df2SelectorMode::Bellman || df2_selector == Df2SelectorMode::Viterbi)) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_df_surv.get(), w.df_surv,
                                               16u * sizeof(float), cudaMemcpyDeviceToHost, w.stream));
        }
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return std::vector<int32_t>(h_out_ids.get(), h_out_ids.get() + M);
    }

    // ---- Paged Multi-Request Continuous Batching (C1..C64) Helpers ----

    void exec_cow_copies(const std::vector<KvCowCopy>& copies) {
        if (copies.empty()) return;
        auto& w = ws[0];
        const size_t page_bytes = 64u * kv_row_bytes_for_mode(global_kv_mode, model.cfg.n_kv, model.cfg.head_dim);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        for (const auto& c : copies) {
            const size_t src_off = static_cast<size_t>(c.src) * page_bytes;
            const size_t dst_off = static_cast<size_t>(c.dst) * page_bytes;
            for (int g = 0; g < n_global_layers; ++g) {
                auto* pk = static_cast<uint8_t*>(w.paged_global_k[static_cast<size_t>(g)]);
                auto* pv = static_cast<uint8_t*>(w.paged_global_v[static_cast<size_t>(g)]);
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pk + dst_off, pk + src_off, page_bytes,
                                                   cudaMemcpyDefault, w.stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(pv + dst_off, pv + src_off, page_bytes,
                                                   cudaMemcpyDefault, w.stream));
            }
        }
    }

    void upload_slot_page_table_range(int slot, int64_t lo, int64_t hi) {
        if (lo > hi || hi < 0) return;
        auto& w = ws[0];
        const int32_t* src = kv_pool.slot_pt(slot) + lo;
        int32_t* dst = w.d_page_tables + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot) + lo;
        const size_t n_elems = static_cast<size_t>(hi - lo + 1);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(dst, src, n_elems * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, w.stream));
    }

    static void reset_slot_meta(BatchSlotRuntime& st) noexcept {
        st.all_tokens.clear(); st.pos = 0; st.swa_oldest = 0; st.last_used = 0; st.parked = false;
    }

    void release_slot_pages_sync(int slot, int64_t from_page = 0) {
        kv_pool.release_from(slot, from_page, batch_fence);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        kv_pool.complete_release(batch_fence);
    }

    void truncate_slot_pages(int slot, int pos) {
        const int64_t kp = (static_cast<int64_t>(pos) + 63) / 64;
        if (paged_batch_active && pos > 0 && kv_pool.active_pages[static_cast<size_t>(slot)] > kp) release_slot_pages_sync(slot, kp);
    }

    int slot_kv_len(int s) const noexcept {
        if (s < 0 || s >= parallel_slots) return 0;
        if (s == solo_slot && !kv_corrupted && !cached_prompt.empty()) {
            return std::min(kv_valid_end, static_cast<int>(cached_prompt.size()));
        }
        const auto& st = batch_slots_state[static_cast<size_t>(s)];
        return std::min(st.pos, static_cast<int>(st.all_tokens.size()));
    }

    int match_paged_slot_prefix(int s, const std::vector<int32_t>& prompt_ids, int max_share_lim,
                                int64_t& out_swa_oldest) const noexcept {
        out_swa_oldest = 0;
        if (s < 0 || s >= parallel_slots || max_share_lim <= 0) return 0;
        const auto& st = batch_slots_state[static_cast<size_t>(s)];
        const bool use_solo = (s == solo_slot && !kv_corrupted && !cached_prompt.empty());
        const auto& tok_hist = use_solo ? cached_prompt : st.all_tokens;
        const int kv_len = slot_kv_len(s);
        const int64_t swa_old = use_solo ? target_swa_oldest : st.swa_oldest;
        if (kv_len <= 0 || tok_hist.empty()) return 0;
        const int cand_lim = std::min(max_share_lim, kv_len);
        int m = 0;
        while (m < cand_lim && tok_hist[static_cast<size_t>(m)] == prompt_ids[static_cast<size_t>(m)]) ++m;
        if (m <= 0) return 0;
        if (batch_swa_cap > 0 && swa_old > 0) {
            const int64_t earliest = (target_sw_win > 0) ? std::max<int64_t>(0, static_cast<int64_t>(m) + 1 - target_sw_win) : 0;
            if (earliest < swa_old) return 0;
        }
        if (kv_pool.active_pages[static_cast<size_t>(s)] < (static_cast<int64_t>(m) + 63) / 64) return 0;
        out_swa_oldest = swa_old;
        return m;
    }

    void note_solo_slot_cached() {
        if (!paged_batch_active || solo_slot < 0 || static_cast<size_t>(solo_slot) >= batch_slots_state.size()) return;
        auto& st = batch_slots_state[static_cast<size_t>(solo_slot)];
        reset_slot_meta(st);
        st.last_used = ++batch_use_seq;
    }

    int pick_solo_victim_slot() const noexcept {
        int best = solo_slot;
        bool best_cached = true;
        uint64_t best_used = UINT64_MAX;
        for (int s = 0; s < parallel_slots; ++s) {
            const auto& st = batch_slots_state[static_cast<size_t>(s)];
            if (st.active) continue;
            if (slot_kv_len(s) <= 0) { if (best_cached || s < best) { best = s; best_cached = false; } }
            else if (best_cached && st.last_used < best_used) { best = s; best_used = st.last_used; }
        }
        return best;
    }

    void switch_solo_slot(int target) {
        if (!paged_batch_active) return;
        if (target != solo_slot && !kv_corrupted && !cached_prompt.empty() && kv_valid_end > 0) {
            auto& st = batch_slots_state[static_cast<size_t>(solo_slot)];
            st.all_tokens = std::move(cached_prompt);
            st.pos = std::min(kv_valid_end, static_cast<int>(st.all_tokens.size()));
            st.swa_oldest = target_swa_oldest;
            st.active = false;
            if (st.last_used == 0) st.last_used = ++batch_use_seq;
        }
        invalidate_cache();
        solo_slot = target;
    }

    int adopt_solo_paged_prefix(const std::vector<int32_t>& prompt_ids, int max_share_lim) {
        const int cur_solo = solo_slot;
        const bool live_solo = (!kv_corrupted && !cached_prompt.empty());
        int best_src = -1, best_m = 0, best_kv_len = 0;
        int64_t best_swa_old = 0;
        for (int s = 0; s < parallel_slots; ++s) {
            int64_t swa_old = 0;
            const int m = match_paged_slot_prefix(s, prompt_ids, max_share_lim, swa_old);
            if (m <= 0) continue;
            const int kv_len = slot_kv_len(s);
            if (m > best_m || (m == best_m && (kv_len < best_kv_len || (kv_len == best_kv_len && s == cur_solo)))) {
                best_m = m; best_src = s; best_kv_len = kv_len; best_swa_old = swa_old;
            }
        }
        const int target = (best_m == 0 || best_kv_len - best_m >= best_m) ? pick_solo_victim_slot() : best_src;
        if (best_m > 0 && target == cur_solo && best_src == cur_solo && live_solo) return best_m;
        switch_solo_slot(target);
        if (best_m <= 0) return 0;
        reset_slot_meta(batch_slots_state[static_cast<size_t>(target)]);
        if (best_src != target) {
            int64_t shared_pages = 0; std::string share_err;
            if (!kv_pool.share_prefix(best_src, target, best_m, shared_pages, share_err, batch_fence)) return 0;
            upload_slot_page_table_range(target, 0, shared_pages - 1);
            copy_slot_swa_prefix(best_src, target, best_m);
        }
        target_swa_oldest = best_swa_old; kv_valid_end = best_m; kv_corrupted = false;
        draft_kv_oldest = best_m; draft_kv_valid_from = best_m;
        return best_m;
    }

    bool unpin_sole_radix_pages(int slot, int64_t pos0, int64_t n_tokens) {
        if (n_tokens <= 0 || slot < 0 || slot >= parallel_slots || pos0 < 0) return false;
        const int64_t p0 = pos0 / kv_pool.page_size, p1 = (pos0 + n_tokens - 1) / kv_pool.page_size;
        if (p1 >= kv_pool.max_pages_per_slot) return false;
        int32_t* pt = kv_pool.slot_pt(slot);
        bool unpinned = false;
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t phys = pt[p];
            if (phys < 0 || static_cast<size_t>(phys) >= kv_pool.refcount.size() ||
                !kv_pool.phys_cached[static_cast<size_t>(phys)] || kv_pool.refcount[static_cast<size_t>(phys)] != 2u) continue;
            kv_pool.phys_cached[static_cast<size_t>(phys)] = 0u;
            kv_pool.radix_map.erase(kv_pool.phys_key[static_cast<size_t>(phys)]);
            kv_pool.drop_phys_ref(phys, 0);
            unpinned = true;
        }
        return unpinned;
    }

    bool prepare_slot_pages(int slot, int64_t pos0, int64_t n_tokens, std::string& err) {
        KvPrepareResult prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
        if (!prep.ok) {
            // Reclaim deferred releases after GPU sync, then evict idle Radix cache pages.
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
            const int64_t need = kv_pool.estimate_write_pages(slot, pos0, n_tokens);
            if (need > 0) kv_pool.evict_idle_cached(need, 0);
            prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            if (!prep.ok && unpin_sole_radix_pages(slot, pos0, n_tokens)) {
                prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            }
            if (!prep.ok) {
                std::vector<KvSlotCandidate> idle_cands;
                for (int s = 0; s < parallel_slots; ++s) {
                    if (s == slot || s == admitting_slot) continue;
                    const auto& cand = batch_slots_state[static_cast<size_t>(s)];
                    if (cand.active || cand.parked || kv_pool.active_pages[static_cast<size_t>(s)] <= 0) continue;
                    idle_cands.push_back({s, false, slot_kv_len(s) > 0, false, cand.last_used,
                                          kv_pool.active_pages[static_cast<size_t>(s)], 0, 0});
                }
                for (int victim : SharedKvPageCore::pick_idle_evict_order(idle_cands)) {
                    if (victim == solo_slot) { release_solo_paged_slot0(); invalidate_cache(); }
                    else { release_slot_pages_sync(victim); reset_slot_meta(batch_slots_state[static_cast<size_t>(victim)]); }
                    if (need > 0) kv_pool.evict_idle_cached(need, 0);
                    unpin_sole_radix_pages(slot, pos0, n_tokens);
                    prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
                    if (prep.ok) break;
                }
            }
            if (!prep.ok && drop_parked(slot)) {
                prep = kv_pool.prepare_write(slot, pos0, n_tokens, batch_fence);
            }
            if (!prep.ok) {
                err = prep.err;
                return false;
            }
        }
        exec_cow_copies(prep.cow_copies);
        upload_slot_page_table_range(slot, prep.dirty_lo, prep.dirty_hi);
        return true;
    }

    void copy_slot_swa_prefix(int from_slot, int to_slot, int n_tokens) {
        if (from_slot == to_slot || n_tokens <= 0) return;
        auto& w = ws[0];
        const auto& cfg = model.cfg;
        const size_t swa_rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
        const size_t slot_stride_bytes = static_cast<size_t>(batch_swa_cap) * swa_rb;
        const size_t copy_tokens = static_cast<size_t>(std::min(n_tokens, batch_swa_cap));
        const size_t copy_bytes = copy_tokens * swa_rb;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] == 0) continue;
            auto* pk = static_cast<uint8_t*>(w.batch_swa_k[static_cast<size_t>(l)]);
            auto* pv = static_cast<uint8_t*>(w.batch_swa_v[static_cast<size_t>(l)]);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                pk + static_cast<size_t>(to_slot) * slot_stride_bytes,
                pk + static_cast<size_t>(from_slot) * slot_stride_bytes,
                copy_bytes, cudaMemcpyDeviceToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                pv + static_cast<size_t>(to_slot) * slot_stride_bytes,
                pv + static_cast<size_t>(from_slot) * slot_stride_bytes,
                copy_bytes, cudaMemcpyDeviceToDevice, w.stream));
        }
    }

    // Core single-GPU paged forward body used for BOTH paged prefill (T tokens of 1 slot) and batched decode (B slots).
    void forward_paged_body(int B, const int32_t* d_sids, const int32_t* d_spos,
                            LogitMode logit_mode, bool capture_taps, bool is_batched_decode,
                            int single_slot = -1, int single_pos0 = -1) {
        auto& w = ws[0];
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);
        // FlashAttention-2 prompt path is strictly for non-captured prefill chunks (B > 64).
        const bool can_fa2_prefill = (B > 64 && single_slot >= 0 && single_pos0 >= 0 &&
                                      ada_attn::available(w.sm_major, w.sm_minor) &&
                                      cfg.head_dim == 128 && cfg.n_kv > 0 && cfg.n_head == 16 * cfg.n_kv);
        bool global_contig = false;
        int32_t global_page0 = -1;
        if (can_fa2_prefill) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, single_pos0);
            const int end_pages = (single_pos0 + B + 63) / 64;
            const int32_t* pt = kv_pool.slot_pt(single_slot);
            if (pt && end_pages > 0 && pt[0] >= 0) {
                global_contig = true;
                global_page0 = pt[0];
                for (int p = 1; p < end_pages; ++p) {
                    if (pt[p] != global_page0 + p) { global_contig = false; break; }
                }
            }
        }

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (w.sm120_w2.has(sm120w2::kPdlGlue) && (B == 4 || B == 8) &&
            sm120_w2_handles_decode(w, model.layers[0].wq, B) &&
            w.sm120_w2.rmsnorm_q8(w.res, model.layers[0].attn_norm.d_ptr, w.x_norm,
                                  B, H, cfg.rms_eps, w.stream, pdl::is_enabled())) {
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
        } else if (will_use_q8_1_proj(w, model.layers[0].wq, B, is_batched_decode)) {
            kernels::launch_rmsnorm_q8_1(
                w.res, model.layers[0].attn_norm.d_ptr, w.x_norm,
                reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1), B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = true;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
        } else {
            kernels::launch_rmsnorm(
                w.res, model.layers[0].attn_norm.d_ptr, w.x_norm, B, H, cfg.rms_eps, w.stream);
            w.q8_1_valid = false;
            w.x_f16_fmt = ActBufFormat::Invalid;
            w.sm120_w2.invalidate_q8();
        }

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const bool is_local = (cfg.sw_pattern[l] != 0);
            const int g_idx = global_layer_idx[static_cast<size_t>(l)];
            const kernels::KvCacheFmt lfmt = is_local ? swa_kv_fmt : global_kv_fmt;
            void* ck = is_local ? w.batch_swa_k[static_cast<size_t>(l)] : w.paged_global_k[static_cast<size_t>(g_idx)];
            void* cv = is_local ? w.batch_swa_v[static_cast<size_t>(l)] : w.paged_global_v[static_cast<size_t>(g_idx)];
            const int sw_win = is_local ? target_sw_win : 0;
            const int swa_cap = is_local ? batch_swa_cap : 0;
            const bool kv_stacked = (lw.wkv.d_ptr != nullptr && lw.wkv.n_out == 2 * kv_dim && lw.wkv.n_out <= 1024);

            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && model.df_cfg.enabled &&
                                      tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                                      (l + 1) == model.df_cfg.target_layers[tap_idx];

            if (last_layer && !compute_logits && !is_tap_layer) {
                const bool reuse_in_q8 = w.q8_1_valid;
                const float* kv_buf = w.k;
                if (kv_stacked) {
                    project(w, lw.wkv, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode);
                } else {
                    project(w, lw.wk, w.x_norm, w.k, B, reuse_in_q8, is_batched_decode);
                    project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
                kernels::launch_qk_norm_rope_kv_stacked_paged(
                    lfmt, nullptr, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);
                break;
            }

            // Q, K+V, Gate projections.
            const bool reuse_in_q8 = w.q8_1_valid;
            const float* kv_buf = w.k;
            const bool p_nvfp4_all =
                lw.wq.nvfp4_prepacked && lw.wgate.nvfp4_prepacked &&
                ((kv_stacked && lw.wkv.nvfp4_prepacked) ||
                 (!kv_stacked && lw.wk.nvfp4_prepacked && lw.wv.nvfp4_prepacked));
            const int pq_tkind = lw.wq.sm86_tiled_kind;
            const bool p_tiled_all =
                (pq_tkind == tiled86::kQ4K || pq_tkind == tiled86::kQ6K || tiled_ext::is_ext_inplace_tiled(pq_tkind)) &&
                lw.wgate.sm86_tiled_kind == pq_tkind &&
                ((kv_stacked && lw.wkv.sm86_tiled_kind == pq_tkind) ||
                 (!kv_stacked && lw.wk.sm86_tiled_kind == pq_tkind && lw.wv.sm86_tiled_kind == pq_tkind));
            if (p_nvfp4_all && B >= 4 && B <= nvfp4_fast_max_t(w) && use_nvfp4_fast(w)) {
                auto* act48 = reinterpret_cast<uint8_t*>(w.x_f16);
                bool q_ok = true;
                if (w.x_f16_fmt != ActBufFormat::NvFp4Act48) {
                    q_ok = nvfp4fast::quant_f32_to_act48(w.x_norm, B, lw.wq.n_in, act48, w.stream);
                    if (q_ok) {
                        w.x_f16_fmt = ActBufFormat::NvFp4Act48;
                        w.q8_1_valid = false;
                    }
                }
                const bool ok = q_ok && (kv_stacked
                    ? nvfp4fast::launch_nvfp4_tc_multi_qkvg(
                        lw.wq.d_nvfp4_fp4, lw.wq.d_nvfp4_sf, lw.wq.nvfp4_scale, w.q, lw.wq.n_out,
                        lw.wkv.d_nvfp4_fp4, lw.wkv.d_nvfp4_sf, lw.wkv.nvfp4_scale, w.k, lw.wkv.n_out,
                        lw.wgate.d_nvfp4_fp4, lw.wgate.d_nvfp4_sf, lw.wgate.nvfp4_scale, w.attn_gate, lw.wgate.n_out,
                        nullptr, nullptr, 1.0f, nullptr, 0,
                        lw.wq.nvfp4_kb16_pad, act48, lw.wq.n_in, B, w.stream)
                    : nvfp4fast::launch_nvfp4_tc_multi_qkvg(
                        lw.wq.d_nvfp4_fp4, lw.wq.d_nvfp4_sf, lw.wq.nvfp4_scale, w.q, lw.wq.n_out,
                        lw.wk.d_nvfp4_fp4, lw.wk.d_nvfp4_sf, lw.wk.nvfp4_scale, w.k, lw.wk.n_out,
                        lw.wv.d_nvfp4_fp4, lw.wv.d_nvfp4_sf, lw.wv.nvfp4_scale, w.v, lw.wv.n_out,
                        lw.wgate.d_nvfp4_fp4, lw.wgate.d_nvfp4_sf, lw.wgate.nvfp4_scale, w.attn_gate, lw.wgate.n_out,
                        lw.wq.nvfp4_kb16_pad, act48, lw.wq.n_in, B, w.stream));
                if (ok) {
                    ++dispatch_cnt.nvfp4_qkvg;
                } else {
                    project(w, lw.wq, w.x_norm, w.q, B, q_ok, is_batched_decode);
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                    }
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                }
                if (!kv_stacked) {
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
            } else if (p_nvfp4_all && B >= 1 && B <= 3 && use_nvfp4_fast(w)) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                const bool ok = kv_stacked
                    ? nvfp4fast::launch_nvfp4_gemv_multi_q8_1(
                        lw.wq.d_nvfp4_fp4, lw.wq.d_nvfp4_sf, lw.wq.nvfp4_scale, w.q, lw.wq.n_out,
                        lw.wkv.d_nvfp4_fp4, lw.wkv.d_nvfp4_sf, lw.wkv.nvfp4_scale, w.k, lw.wkv.n_out,
                        lw.wgate.d_nvfp4_fp4, lw.wgate.d_nvfp4_sf, lw.wgate.nvfp4_scale, w.attn_gate, lw.wgate.n_out,
                        nullptr, nullptr, 1.0f, nullptr, 0,
                        lw.wq.nvfp4_kb16_pad, w.q8_1, lw.wq.n_in, B, w.stream)
                    : nvfp4fast::launch_nvfp4_gemv_multi_q8_1(
                        lw.wq.d_nvfp4_fp4, lw.wq.d_nvfp4_sf, lw.wq.nvfp4_scale, w.q, lw.wq.n_out,
                        lw.wk.d_nvfp4_fp4, lw.wk.d_nvfp4_sf, lw.wk.nvfp4_scale, w.k, lw.wk.n_out,
                        lw.wv.d_nvfp4_fp4, lw.wv.d_nvfp4_sf, lw.wv.nvfp4_scale, w.v, lw.wv.n_out,
                        lw.wgate.d_nvfp4_fp4, lw.wgate.d_nvfp4_sf, lw.wgate.nvfp4_scale, w.attn_gate, lw.wgate.n_out,
                        lw.wq.nvfp4_kb16_pad, w.q8_1, lw.wq.n_in, B, w.stream);
                if (ok) {
                    ++dispatch_cnt.nvfp4_qkvg;
                } else {
                    project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                    if (kv_stacked) {
                        project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                    } else {
                        project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                    }
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                }
                if (!kv_stacked) {
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
            } else if (allow_tc16(w) && B >= 4 && B <= 64 && p_tiled_all) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (kv_stacked) {
                    if (!tiled_ext::launch_any_tiled_multi_tc(
                            pq_tkind,
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            nullptr, nullptr, 0,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    } else {
                        ++dispatch_cnt.tiled_qkvg;
                    }
                } else {
                    if (!tiled_ext::launch_any_tiled_multi_tc(
                            pq_tkind,
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wk.d_ptr, w.k, lw.wk.n_out,
                            lw.wv.d_ptr, w.v, lw.wv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    } else {
                        ++dispatch_cnt.tiled_qkvg;
                    }
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
            } else if (B >= 1 && B <= 3 &&
                lw.wq.sm86_tiled_kind == tiled86::kQ4K && lw.wgate.sm86_tiled_kind == tiled86::kQ4K &&
                ((kv_stacked && lw.wkv.sm86_tiled_kind == tiled86::kQ4K) ||
                 (!kv_stacked && lw.wk.sm86_tiled_kind == tiled86::kQ4K && lw.wv.sm86_tiled_kind == tiled86::kQ4K))) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (kv_stacked) {
                    if (!tiled86::launch_q4k_tiled_multi_gemv(
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            nullptr, nullptr, 0,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    }
                } else {
                    if (!tiled86::launch_q4k_tiled_multi_gemv(
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wk.d_ptr, w.k, lw.wk.n_out,
                            lw.wv.d_ptr, w.v, lw.wv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    }
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
            } else if (allow_tc16(w) && B >= 4 && B <= 32 &&
                lw.wq.sm86_tiled_kind == tiled86::kNone && lw.wgate.sm86_tiled_kind == tiled86::kNone &&
                ((kv_stacked && lw.wkv.sm86_tiled_kind == tiled86::kNone && lw.wkv.qtype == 12) ||
                 (!kv_stacked && lw.wk.sm86_tiled_kind == tiled86::kNone && lw.wv.sm86_tiled_kind == tiled86::kNone && lw.wk.qtype == 12 && lw.wv.qtype == 12)) &&
                lw.wq.qtype == 12 && lw.wgate.qtype == 12) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (kv_stacked) {
                    if (!tc16::launch_tc16_q4k_multi(
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wkv.d_ptr, w.k, lw.wkv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            nullptr, nullptr, 0,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    }
                } else {
                    if (!tc16::launch_tc16_q4k_multi(
                            lw.wq.d_ptr, w.q, lw.wq.n_out,
                            lw.wk.d_ptr, w.k, lw.wk.n_out,
                            lw.wv.d_ptr, w.v, lw.wv.n_out,
                            lw.wgate.d_ptr, w.attn_gate, lw.wgate.n_out,
                            w.q8_1, lw.wq.n_in, B, w.stream)) {
                        project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                        project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                        project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                        project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                    }
                    k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                           256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                    kv_buf = w.attn_out;
                }
            } else if (kv_stacked && B >= 1 && B <= 3 &&
                !d_ptr_is_tiled(lw.wq) && !d_ptr_is_tiled(lw.wkv) && !d_ptr_is_tiled(lw.wgate) &&
                !lw.wq.packed && !lw.wkv.packed && !lw.wgate.packed &&
                !lw.wq.nvfp4_prepacked && !lw.wkv.nvfp4_prepacked && !lw.wgate.nvfp4_prepacked &&
                !is_float_qtype(lw.wq.qtype) && !is_float_qtype(lw.wkv.qtype) && !is_float_qtype(lw.wgate.qtype) &&
                lw.wq.nvfp4_scale == 1.0f && lw.wkv.nvfp4_scale == 1.0f && lw.wgate.nvfp4_scale == 1.0f) {
                if (!reuse_in_q8) {
                    glimmer_quantize_q8_1(w.x_norm, w.q8_1, lw.wq.n_in, B, w.stream);
                    w.q8_1_valid = true;
                    w.x_f16_fmt = ActBufFormat::Invalid;
                }
                if (!glimmer_gemv_qkvg_q8_1(
                        lw.wq.qtype, lw.wq.d_ptr, lw.wq.n_out, w.q,
                        lw.wkv.qtype, lw.wkv.d_ptr, lw.wkv.n_out, w.k,
                        lw.wgate.qtype, lw.wgate.d_ptr, lw.wgate.n_out, w.attn_gate,
                        w.q8_1, lw.wq.n_in, B, w.stream)) {
                    project(w, lw.wq, w.x_norm, w.q, B, true, is_batched_decode);
                    project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                    project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                }
            } else if (kv_stacked) {
                project(w, lw.wq, w.x_norm, w.q, B, reuse_in_q8, is_batched_decode);
                project(w, lw.wkv, w.x_norm, w.k, B, true, is_batched_decode);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
            } else {
                project(w, lw.wq, w.x_norm, w.q, B, reuse_in_q8, is_batched_decode);
                project(w, lw.wk, w.x_norm, w.k, B, true, is_batched_decode);
                project(w, lw.wv, w.x_norm, w.v, B, true, is_batched_decode);
                project(w, lw.wgate, w.x_norm, w.attn_gate, B, true, is_batched_decode);
                k_interleave_kv_rows<<<dim3(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(B)),
                                       256, 0, w.stream>>>(w.k, w.v, w.attn_out, B, kv_dim);
                kv_buf = w.attn_out;
            }

            if (rank1_bank.has_wgate(l)) {
                rank1::launch_rank1_add(w.x_norm, nullptr, w.attn_gate, rank1_bank.wgate(l), B, w.stream);
            }

            // QK-norm + RoPE + paged/per-slot-ring KV write.
            kernels::launch_qk_norm_rope_kv_stacked_paged(
                lfmt, w.q, kv_buf, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                ck, cv, d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                cfg.rms_eps, cfg.rope_base, is_local, swa_cap, w.stream);

            // Paged/SWA batched GQA attention:
            // - Single-slot prefill (B > 64): Ada FlashAttention-2 on contiguous SWA & global KV pages.
            // - Decode / verify (B = 1..64): Split-K TC paged attention for full SM utilization on sm_89.
            bool paged_tc_ok = false;
            if (can_fa2_prefill && ada_attn::supports_kv_fmt(static_cast<int>(lfmt))) {
                if (is_local) {
                    const size_t swa_rb = kv_row_bytes_for_mode(swa_kv_mode, cfg.n_kv, cfg.head_dim);
                    const size_t slot_off = static_cast<size_t>(single_slot) * static_cast<size_t>(swa_cap) * swa_rb;
                    if (ada_attn::launch_ada_attn_prompt_sm89(
                            static_cast<int>(lfmt), w.q,
                            static_cast<const uint8_t*>(ck) + slot_off,
                            static_cast<const uint8_t*>(cv) + slot_off,
                            w.attn_out, w.d_pos, B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                            sw_win, swa_cap, attn_scale, w.sm_major, w.sm_minor, w.stream)) {
                        kernels::k_attn_gate<<<(B * cfg.n_head * cfg.head_dim + 255) / 256, 256, 0, w.stream>>>(
                            w.attn_out, w.attn_gate, B * cfg.n_head * cfg.head_dim);
                        paged_tc_ok = true;
                    }
                } else if (global_contig && global_page0 >= 0) {
                    const size_t global_rb = kv_row_bytes_for_mode(global_kv_mode, cfg.n_kv, cfg.head_dim);
                    const size_t page_off = static_cast<size_t>(global_page0) * 64u * global_rb;
                    if (ada_attn::launch_ada_attn_prompt_sm89(
                            static_cast<int>(lfmt), w.q,
                            static_cast<const uint8_t*>(ck) + page_off,
                            static_cast<const uint8_t*>(cv) + page_off,
                            w.attn_out, w.d_pos, B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                            0, 0, attn_scale, w.sm_major, w.sm_minor, w.stream)) {
                        kernels::k_attn_gate<<<(B * cfg.n_head * cfg.head_dim + 255) / 256, 256, 0, w.stream>>>(
                            w.attn_out, w.attn_gate, B * cfg.n_head * cfg.head_dim);
                        paged_tc_ok = true;
                    }
                }
            }
            if (!paged_tc_ok && B >= 1 && B <= 64 &&
                cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128 &&
                w.kv_part_o != nullptr && fatc::available(w.sm_major, w.sm_minor) &&
                fatc::supports_kv_fmt(static_cast<int>(lfmt))) {
                const size_t part_ml_cap = static_cast<size_t>(kMaxDraft) * static_cast<size_t>(cfg.n_head) *
                                           static_cast<size_t>(DeviceWorkspace::kMaxKvSplits);
                paged_tc_ok = fatc::launch_gqa16_paged_splitk_tc(
                    static_cast<int>(lfmt), w.q, ck, cv, w.attn_gate, w.attn_out,
                    w.kv_part_o, w.kv_part_m, w.kv_part_l, w.kv_part_o_floats, part_ml_cap,
                    d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, swa_cap, attn_scale,
                    w.sm_major, w.sm_count, w.stream, w.sm_minor);
            }
            if (!paged_tc_ok && ada_attn::available(w.sm_major, w.sm_minor)) {
                paged_tc_ok = ada_attn::launch_ada_attn_batched_decode_sm89(
                    static_cast<int>(lfmt), w.q, ck, cv, w.attn_gate, w.attn_out,
                    d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    sw_win, swa_cap, attn_scale, w.sm_major, w.sm_minor, w.stream);
            }
            if (!paged_tc_ok) {
                kernels::launch_gqa_paged_batched_decode(
                    lfmt, w.q, ck, cv, w.attn_gate, w.attn_out,
                    d_sids, d_spos, w.d_page_tables, max_pages_per_slot, 64,
                    B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    sw_win, swa_cap, attn_scale, use_fast_exp2, w.stream);
            }

            // Output projection + post-attn residual norm (1e-8f) + FFN pre-norm (1e-5f) + fused Q8_1!
            project(w, lw.wo, w.attn_out, w.branch, B, false, is_batched_decode);
            if (rank1_bank.has_wo(l)) {
                rank1::launch_rank1_add(w.attn_out, nullptr, w.branch, rank1_bank.wo(l), B, w.stream);
            }
            const bool ffn_in_q8 = !lw.host_ffn.active() && will_use_q8_1_proj(w, lw.wffn_gate, B, is_batched_decode);
            const bool ffn_is_w2 = !lw.host_ffn.active() && sm120_w2_handles_decode(w, lw.wffn_gate, B);
            if (ffn_is_w2 && w.sm120_w2.has(sm120w2::kPdlGlue) && (B == 4 || B == 8) &&
                w.sm120_w2.residual_norm_q8(w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                                            B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream, pdl::is_enabled())) {
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
            } else if (ffn_in_q8) {
                kernels::launch_residual_rmsnorm_q8_1(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    reinterpret_cast<kernels::Q81BlockRaw*>(w.q8_1),
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = true;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            } else {
                kernels::launch_residual_rmsnorm(
                    w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm,
                    B, H, cfg.post_norm_eps, cfg.rms_eps, w.stream);
                w.q8_1_valid = false;
                w.x_f16_fmt = ActBufFormat::Invalid;
                w.sm120_w2.invalidate_q8();
            }

            // FFN + post-FFN residual norm (1e-8f) + fused Q8_1!
            const float* next_w = last_layer ? model.output_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr;
            const bool emit_next_q8 =
                last_layer ? next_lm_wants_q8_1(w, B, logit_mode, is_batched_decode)
                           : will_use_q8_1_proj(w, model.layers[l + 1].wq, B, is_batched_decode);
            run_ffn_and_post_norm(w, l, lw, B, next_w, is_batched_decode, emit_next_q8);

            if (is_tap_layer) {
                GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                    w.taps + static_cast<size_t>(tap_idx) * static_cast<size_t>(H),
                    5ULL * static_cast<size_t>(H) * sizeof(float),
                    w.res, static_cast<size_t>(H) * sizeof(float),
                    static_cast<size_t>(H) * sizeof(float), static_cast<size_t>(B),
                    cudaMemcpyDeviceToDevice, w.stream));
                ++tap_idx;
            }
        }

        if (compute_logits) {
            emit_target_logits(w, B, logit_mode, is_batched_decode);
        }
    }

    bool forward_paged_tokens_slot(int slot, const int32_t* token_ids, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        auto& w = ws[0];
        const int H = model.cfg.n_embd;
        const bool gpu_emb = can_gpu_embed() && T <= std::max(kMaxChunk, kMaxSoloVerify);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (gpu_emb) {
            wait_h_tok();
        }
        if (T <= 64 && h_slot_ids && h_slot_pos) {
            if (!gpu_emb) wait_h_emb();
            for (int i = 0; i < T; ++i) {
                h_slot_ids.get()[i] = slot;
                h_slot_pos.get()[i] = pos0 + i;
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_prefill_slot_ids, h_slot_ids.get(),
                static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_prefill_slot_pos, h_slot_pos.get(),
                static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        } else {
            for (int i = 0; i < T; ++i) {
                h_prefill_slot_ids[static_cast<size_t>(i)] = slot;
                h_prefill_slot_pos[static_cast<size_t>(i)] = pos0 + i;
            }
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_prefill_slot_ids, h_prefill_slot_ids.data(),
                static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_prefill_slot_pos, h_prefill_slot_pos.data(),
                static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        }
        if (gpu_emb) {
            std::memcpy(h_tok_ids.get(), token_ids, static_cast<size_t>(T) * sizeof(int32_t));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_tok_ids, h_tok_ids.get(),
                static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
            h_tok_busy = true;
        } else {
            if (T > 64) wait_h_emb();
            model.dequant_embeddings_to_f32(token_ids, T, h_emb.get());
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.res, h_emb.get(), static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }

        auto run_paged = [&]() {
            if (gpu_emb) {
                gather_embed_gpu(w, w.d_tok_ids, w.res, T, /*rms_norm=*/true);
            }
            forward_paged_body(T, w.d_prefill_slot_ids, w.d_prefill_slot_pos,
                               logit_mode, capture_taps, /*is_batched_decode=*/false,
                               (T > 64 ? slot : -1), (T > 64 ? pos0 : -1));
        };

        // Per-width CUDA Graphs for solo paged verify/decode (W in {1, 2, 4, 8, 16, 32, 64}).
        const int gidx = width_to_graph_idx(T);
        if (!prof_ops_active && !has_cpu_ffn && model.num_gpus == 1 && gidx >= 0) {
            const bool is_greedy_mode =
                (T == 1 && logit_mode == LogitMode::LastGreedyArgmax) ||
                (T > 1  && logit_mode == LogitMode::AllGreedyArgmax);
            const bool is_raw_mode =
                (T == 1 && logit_mode == LogitMode::LastRaw) ||
                (T > 1  && logit_mode == LogitMode::AllRaw);
            const bool warm_lt = (T >= 16);
            if (is_greedy_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_greedy_taps[gidx] : graph_greedy_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_greedy_taps_state[gidx] : graph_greedy_no_taps_state[gidx];
                if (run_or_capture_graph(0, w.stream, g_exec, g_state, run_paged, nullptr, warm_lt)) {
                    return true;
                }
            } else if (is_raw_mode) {
                cudaGraphExec_t& g_exec = capture_taps ? graph_raw_taps[gidx] : graph_raw_no_taps[gidx];
                uint8_t& g_state = capture_taps ? graph_raw_taps_state[gidx] : graph_raw_no_taps_state[gidx];
                if (run_or_capture_graph(0, w.stream, g_exec, g_state, run_paged, nullptr, warm_lt)) {
                    return true;
                }
            }
        }
        run_paged();
        return true;
    }

    bool forward_paged_embeddings_slot(int slot, const float* emb_f32, int T, int pos0,
                                       LogitMode logit_mode, bool capture_taps, std::string& err) {
        if (!prepare_slot_pages(slot, pos0, T, err)) return false;
        auto& w = ws[0];
        const int H = model.cfg.n_embd;
        for (int i = 0; i < T; ++i) {
            h_prefill_slot_ids[static_cast<size_t>(i)] = slot;
            h_prefill_slot_pos[static_cast<size_t>(i)] = pos0 + i;
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_prefill_slot_ids, h_prefill_slot_ids.data(),
            static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_prefill_slot_pos, h_prefill_slot_pos.data(),
            static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.res, emb_f32, static_cast<size_t>(T) * static_cast<size_t>(H) * sizeof(float),
            cudaMemcpyHostToDevice, w.stream));
        forward_paged_body(T, w.d_prefill_slot_ids, w.d_prefill_slot_pos,
                           logit_mode, capture_taps, /*is_batched_decode=*/false);
        return true;
    }

    void release_solo_paged_slot0() {
        if (!paged_batch_active) return;
        kv_pool.release_from(solo_slot, 0, batch_fence);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
        kv_pool.complete_release(batch_fence);
        if (!batch_slots_state.empty()) {
            auto& st = batch_slots_state[static_cast<size_t>(solo_slot)];
            reset_slot_meta(st);
            st.active = false;
        }
        kv_valid_end = 0;
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
    }

    /// Leaves the first `n` tokens of a prompt in `slot` for an admission there to go on from (#11028).
    void park_slot_state(int slot, const std::vector<int32_t>& prompt_ids, int n) {
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        st.all_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + n);
        st.pos = n;
        st.swa_oldest = std::max<int64_t>(0, static_cast<int64_t>(n) - batch_swa_cap);
        st.generated = 0;
        st.active = false;
        st.parked = true;
    }

    /// A solo read (using solo_slot) parked in `slot`: its global pages are shared, its whole window ring is copied.
    bool park_solo(int slot, const std::vector<int32_t>& prompt_ids, int n) {
        if (!paged_batch_active || slot < 0 || slot >= parallel_slots || n <= 0) return false;
        if (slot != solo_slot) {
            int64_t pages = 0;
            std::string err;
            if (!kv_pool.share_prefix(solo_slot, slot, n, pages, err, batch_fence)) return false;
            upload_slot_page_table_range(slot, 0, pages - 1);
            copy_slot_swa_prefix(solo_slot, slot, n);
            release_solo_paged_slot0();
        }
        invalidate_cache();
        park_slot_state(slot, prompt_ids, n);
        return true;
    }

    /// Gives back the pages of parked reads other than `keep` (and admitting_slot); their admission then reads from the start.
    bool drop_parked(int keep) {
        bool any = false;
        for (int s = 0; s < parallel_slots; ++s) {
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            if (s == keep || s == admitting_slot || !st.parked) continue;
            kv_pool.release_from(s, 0, batch_fence);
            reset_slot_meta(st);
            any = true;
        }
        if (any) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }
        return any;
    }

    int solo_prefill_chunk_cap() const noexcept {
        return paged_batch_active ? batch_prefill_chunk : kMaxChunk;
    }

    // ---- Batching Public API Implementations ----

    int batch_active_count_impl() const noexcept {
        int n = 0;
        for (const auto& s : batch_slots_state) {
            if (s.active) ++n;
        }
        return n;
    }

    void batch_cancel_impl(int slot) {
        if (slot < 0 || slot >= parallel_slots || slot == admitting_slot) return;
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        st.active = false;
        st.parked = false;
        st.pen_hist.clear();
        st.last_used = 0;
        if (paged_batch_active) {
            if (slot == solo_slot) invalidate_cache();
            // Defer physical page release until post-sync fence so in-flight GPU ops never race.
            kv_pool.release_from(slot, 0, batch_fence);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
            st.all_tokens.clear();
            st.swa_oldest = 0;
            st.pos = 0;
            st.generated = 0;
        } else {
            invalidate_cache();
            st.all_tokens.clear();
            st.pos = 0;
            st.generated = 0;
        }
    }

    bool batch_admit_impl(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                          const SampleOptions& opts, int32_t& out_first_token,
                          bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                          std::string& out_err,
                          const std::function<void(int done, int total)>& on_prefill_chunk = nullptr,
                          bool reuse_prefix = true,
                          ReadHook* hook = nullptr) {
        out_first_token = 0;
        out_done = false;
        out_prompt_ms = 0.0;
        out_reused_tokens = 0;
        out_err.clear();

        if (slot < 0 || slot >= parallel_slots) {
            out_err = "slot out of range";
            return false;
        }
        if (prompt_ids.empty() || max_tokens < 1) {
            out_err = "empty prompt or invalid max_tokens";
            return false;
        }
        const auto& cfg = model.cfg;
        const int n_prompt = static_cast<int>(prompt_ids.size());
        if (n_prompt > max_ctx) {
            out_err = "prompt exceeds max_context";
            return false;
        }
        for (int32_t id : prompt_ids) {
            if (id < 0 || id >= cfg.vocab_size) {
                out_err = "prompt token id out of vocab range";
                return false;
            }
        }
        if (opts.penalties_active()) {
            validate_penalties(opts);
        }

        const double t0 = now_sec();
        auto& st = batch_slots_state[static_cast<size_t>(slot)];
        if (st.active) batch_cancel_impl(slot);
        // #11028: This prompt's own part-read parked here: resume where it stopped.
        int resume = 0;
        int64_t resume_swa_oldest = 0;
        if (st.parked && paged_batch_active && st.pos > 0 && st.pos < n_prompt &&
            st.pos == static_cast<int>(st.all_tokens.size()) &&
            std::equal(st.all_tokens.begin(), st.all_tokens.end(), prompt_ids.begin())) {
            resume = st.pos;
            resume_swa_oldest = st.swa_oldest;
        }
        st.parked = false;
        // The boundary after `read` tokens: 0 to go on, else the read ends here.
        auto boundary = [&](int read) -> char {
            if (hook == nullptr || !on_prefill_chunk) return 0;
            GLIMMER_CUDA_CHECK(cudaSetDevice(tail_device()));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[tail_device()].stream));
            hook->want = 0;
            on_prefill_chunk(read, n_prompt);
            const char what = hook->want;
            if (what == 0 || (what == 'y' && !paged_batch_active)) return 0;
            hook->ended = what;
            hook->read = (what == 'y') ? read : 0;
            return what;
        };

        // Solo C1 fallback when paged_batch_active == false (parallel_slots == 1).
        if (!paged_batch_active) {
            invalidate_cache();
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
            // GL-30 (#11629): Grow elastic KV as decoding advances rather than pre-mapping full max_tokens.
            ensure_kv_mapped(std::min(max_ctx, n_prompt + 64));

            const bool want_lp = (opts.logprobs_k >= 0);
            const bool pen_on = opts.penalties_active();
            const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on && !want_lp);
            last_lp_line.clear();
            for (int off = 0; off < n_prompt; off += kMaxChunk) {
                const int chunk = std::min(kMaxChunk, n_prompt - off);
                const bool is_last = (off + chunk == n_prompt);
                const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                             : LogitMode::None;
                forward_target(prompt_ids.data() + off, chunk, off, lm, false);
                if (!is_last && boundary(off + chunk)) {
                    invalidate_cache();
                    return false;
                }
            }
            st.opts = opts;
            st.rng.seed(opts.seed ? opts.seed : 42ULL);
            st.ze_seed = opts.seed ? opts.seed : 42ULL;
            st.pen_hist.clear();
            if (pen_on) st.pen_hist.push_back(prompt_ids.back());

            int32_t tok = 0;
            if (greedy_fast) {
                tok = read_argmax_one();
            } else {
                if (want_lp) fetch_raw_logits_host(0);
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
                tok = next_token(0, opts, st.rng);
                if (want_lp) format_lp_line_from_host_logits(tok, opts);
            }
            if (pen_on) st.pen_hist.push_back(tok);

            out_first_token = tok;
            out_prompt_ms = (now_sec() - t0) * 1000.0;
            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
            if (!out_done) {
                st.active = true;
                st.pos = n_prompt;
                st.generated = 1;
                st.max_tokens = max_tokens;
                st.last_token = tok;
                st.decode_start_s = now_sec();
                st.all_tokens = prompt_ids;
                st.all_tokens.push_back(tok);
            } else {
                st.active = false;
            }
            return true;
        }

        // Paged multi-request C2..C64 admission with CoW prefix sharing + intact-SWA verification!
        if (kv_pool.pending_release_pages > 0) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }

        int reused = resume;
        int best_src_slot = -1;
        int64_t src_swa_oldest = resume_swa_oldest;
        // Search active/retained slots (including self and solo_slot) for longest valid prefix (#12181).
        const int max_share_lim = n_prompt - 1; // Always run at least the final prompt token to emit exact logits.
        if (resume == 0 && reuse_prefix) {
            for (int s = 0; s < parallel_slots; ++s) {
                int64_t cand_swa_old = 0;
                const int m = match_paged_slot_prefix(s, prompt_ids, max_share_lim, cand_swa_old);
                if (m > reused || (m > 0 && m == reused && s == slot)) {
                    reused = m;
                    best_src_slot = s;
                    src_swa_oldest = cand_swa_old;
                }
            }
        }
        if (slot == solo_slot) invalidate_cache();
        reset_slot_meta(st);
        struct AdmitGuard { int& cur; int prev; ~AdmitGuard() { cur = prev; } } admit_guard{admitting_slot, admitting_slot};
        admitting_slot = slot;

        out_reused_tokens = resume;
        if (reused > 0 && best_src_slot >= 0) {
            if (best_src_slot == slot) {
                truncate_slot_pages(slot, reused);
                out_reused_tokens = reused;
            } else {
                int64_t shared_pages = 0;
                std::string share_err;
                if (kv_pool.share_prefix(best_src_slot, slot, reused, shared_pages, share_err, batch_fence)) {
                    upload_slot_page_table_range(slot, 0, shared_pages - 1);
                    copy_slot_swa_prefix(best_src_slot, slot, reused);
                    out_reused_tokens = reused;
                } else {
                    reused = 0;
                    src_swa_oldest = 0;
                }
            }
        }
        if (reused == 0) {
            kv_pool.release_from(slot, 0, batch_fence);
            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
            kv_pool.complete_release(batch_fence);
        }

        const bool want_lp = (opts.logprobs_k >= 0);
        const bool pen_on = opts.penalties_active();
        const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on && !want_lp);
        last_lp_line.clear();
        // Split [reused .. n_prompt-2] (prefill chunks) and [n_prompt-1] (T=1) so Slot 0 and
        // prefix-reusing Slots 1..N evaluate the final prompt token through the exact same T=1 path.
        // E7: When live slots are actively decoding, invoke on_prefill_chunk between chunks so active streams continue (#11809).
        const int prefix_end = (reused < n_prompt - 1) ? (n_prompt - 1) : reused;
        for (int off = reused; off < prefix_end; ) {
            const bool interleave_now = (on_prefill_chunk && batch_active_count_impl() > 0);
            const int chunk = std::min(batch_prefill_chunk, prefix_end - off);
            if (!forward_paged_tokens_slot(slot, prompt_ids.data() + off, chunk, off, LogitMode::None, false, out_err)) {
                kv_pool.release_from(slot, 0, batch_fence);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                kv_pool.complete_release(batch_fence);
                st.all_tokens.clear();
                st.pos = 0;
                st.swa_oldest = 0;
                st.active = false;
                return false;
            }
            off += chunk;
            if (off < prefix_end) {
                if (hook != nullptr) {
                    const char what = boundary(off);
                    if (what == 'y') {
                        park_slot_state(slot, prompt_ids, off);
                        return false;
                    }
                    if (what != 0) {
                        admitting_slot = admit_guard.prev;
                        batch_cancel_impl(slot);
                        return false;
                    }
                } else if (interleave_now) {
                    on_prefill_chunk(off, n_prompt);
                }
            }
        }
        {
            const LogitMode lm = greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw;
            if (!forward_paged_tokens_slot(slot, prompt_ids.data() + (n_prompt - 1), 1, n_prompt - 1, lm, false, out_err)) {
                kv_pool.release_from(slot, 0, batch_fence);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                kv_pool.complete_release(batch_fence);
                st.all_tokens.clear();
                st.pos = 0;
                st.swa_oldest = 0;
                st.active = false;
                return false;
            }
        }

        st.opts = opts;
        st.rng.seed(opts.seed ? opts.seed : 42ULL);
        st.ze_seed = opts.seed ? opts.seed : 42ULL;
        st.pen_hist.clear();
        if (pen_on) st.pen_hist.push_back(prompt_ids.back());

        int32_t tok = 0;
        if (greedy_fast) {
            tok = read_argmax_one();
        } else {
            if (want_lp) fetch_raw_logits_host(0);
            if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, opts);
            tok = next_token(0, opts, st.rng);
            if (want_lp) format_lp_line_from_host_logits(tok, opts);
        }
        if (pen_on) st.pen_hist.push_back(tok);

        // Publish immutable full prompt pages into Radix prefix cache.
        if (n_prompt >= 64) {
            kv_pool.publish_radix_prefix(slot, prompt_ids.data(), n_prompt);
        }

        st.all_tokens = prompt_ids;
        st.swa_oldest = std::max(src_swa_oldest,
                                 std::max<int64_t>(0, static_cast<int64_t>(n_prompt) - batch_swa_cap));
        st.pos = n_prompt;
        st.generated = 1;
        st.last_used = ++batch_use_seq;
        out_first_token = tok;
        out_prompt_ms = (now_sec() - t0) * 1000.0;

        const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
        out_done = hit_eos || (max_tokens <= 1) || (n_prompt >= max_ctx);
        if (!out_done) {
            st.active = true;
            st.max_tokens = max_tokens;
            st.last_token = tok;
            st.decode_start_s = now_sec();
            st.all_tokens.push_back(tok);
        } else {
            st.active = false;
            st.pen_hist.clear();
        }
        return true;
    }

    bool batch_step_impl(std::vector<BatchSlotStep>& out_steps) {
        out_steps.clear();
        std::vector<int> active;
        active.reserve(static_cast<size_t>(parallel_slots));
        for (int s = 0; s < parallel_slots; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) active.push_back(s);
        }
        if (active.empty()) return false;

        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;

        // Solo C1 fallback when !paged_batch_active.
        if (!paged_batch_active) {
            const int s = active[0];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const bool pen_on = st.opts.penalties_active();
            const bool greedy_fast = (st.opts.temperature <= 0.0f && !pen_on);
            ensure_kv_mapped(std::min(max_ctx, st.pos + 1));
            forward_target(&st.last_token, 1, st.pos,
                           greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw, false);
            int32_t tok = 0;
            if (greedy_fast) {
                tok = read_argmax_one();
            } else {
                if (pen_on) apply_penalties_gpu(0, 1, st.pen_hist, nullptr, st.opts);
                tok = next_token(0, st.opts, st.rng);
            }
            st.pos += 1;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (pen_on) st.pen_hist.push_back(tok);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);
            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                st.active = false;
            }
            out_steps.push_back(std::move(step));
            return true;
        }

        // Single-GPU multi-request batched decode (B in 1..64) with Bucketed CUDA Graphs {1, 2, 4, 8, 16, 32, 64}!
        auto& w = ws[0];
        const int B_actual = static_cast<int>(active.size());
        const int B_pad = batch_bucket(B_actual);
        const int bidx = batch_bucket_idx(B_pad);

        // 1. Prepare 1 new token page per active slot + stage token IDs (GPU gather) or embeddings & slot metadata.
        const bool gpu_emb = can_gpu_embed();
        if (gpu_emb) wait_h_tok();
        else wait_h_emb();
        bool all_greedy_no_pen = true;
        std::vector<int> step_slots;
        step_slots.reserve(static_cast<size_t>(B_actual));
        for (int i = 0; i < B_actual; ++i) {
            const int s = active[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            std::string perr;
            if (!prepare_slot_pages(s, st.pos, 1, perr)) {
                // Out of pages: gracefully terminate this slot so others continue safely.
                BatchSlotStep step;
                step.slot = s;
                step.token_id = cfg.eos_id;
                step.finished = true;
                step.finish_reason = "length";
                step.generated = st.generated;
                step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
                out_steps.push_back(std::move(step));
                batch_cancel_impl(s);
                continue;
            }
            const int lane = static_cast<int>(step_slots.size());
            step_slots.push_back(s);
            h_slot_ids.get()[lane] = s;
            h_slot_pos.get()[lane] = st.pos;
            if (gpu_emb) {
                h_tok_ids.get()[lane] = st.last_token;
            } else {
                model.dequant_embeddings_to_f32(&st.last_token, 1,
                                                h_emb.get() + static_cast<size_t>(lane) * static_cast<size_t>(H));
            }
            if (st.opts.temperature > 0.0f || st.opts.penalties_active()) {
                all_greedy_no_pen = false;
            }
        }
        const int B_run = static_cast<int>(step_slots.size());
        if (B_run == 0) return !out_steps.empty();

        const int B_exec = batch_bucket(B_run);
        const int exec_bidx = batch_bucket_idx(B_exec);
        for (int i = B_run; i < B_exec; ++i) {
            h_slot_ids.get()[i] = -1;
            h_slot_pos.get()[i] = -1;
            if (gpu_emb) {
                h_tok_ids.get()[i] = -1;
            } else {
                std::memset(h_emb.get() + static_cast<size_t>(i) * static_cast<size_t>(H),
                            0, static_cast<size_t>(H) * sizeof(float));
            }
        }
        (void)bidx;

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_slot_ids, h_slot_ids.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            w.d_slot_pos, h_slot_pos.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
            cudaMemcpyHostToDevice, w.stream));
        if (gpu_emb) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.d_tok_ids, h_tok_ids.get(), static_cast<size_t>(B_exec) * sizeof(int32_t),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_tok_h2d.get(), w.stream));
            h_tok_busy = true;
        } else {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                w.res, h_emb.get(), static_cast<size_t>(B_exec) * static_cast<size_t>(H) * sizeof(float),
                cudaMemcpyHostToDevice, w.stream));
            GLIMMER_CUDA_CHECK(cudaEventRecord(w.ev_emb_h2d.get(), w.stream));
            h_emb_busy = true;
            h_emb_busy_dev = 0;
        }

        // 2. Execute bucketed CUDA graph (or eager if CPU FFN split / profiling active).
        const LogitMode lm = all_greedy_no_pen ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw;
        auto run_body = [&]() {
            if (gpu_emb) {
                gather_embed_gpu(w, w.d_tok_ids, w.res, B_exec, /*rms_norm=*/true);
            }
            forward_paged_body(B_exec, w.d_slot_ids, w.d_slot_pos, lm, false, /*is_batched_decode=*/true);
        };
        if (!prof_ops_active && !has_cpu_ffn && exec_bidx >= 0) {
            cudaGraphExec_t& g_exec = all_greedy_no_pen ? graph_batch_greedy[exec_bidx] : graph_batch_raw[exec_bidx];
            uint8_t& g_state = all_greedy_no_pen ? graph_batch_greedy_state[exec_bidx] : graph_batch_raw_state[exec_bidx];
            if (!run_or_capture_graph(0, w.stream, g_exec, g_state, run_body, nullptr, /*warmup_first=*/(B_exec >= 16))) {
                run_body();
            }
        } else {
            run_body();
        }

        // 3. Harvest emitted tokens per active slot.
        if (all_greedy_no_pen) {
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                h_batch_tokens.get(), w.d_batch_argmax,
                static_cast<size_t>(B_run) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        } else if (use_batch_sync_consolidate) {
            const int td = model.num_gpus - 1;
            auto& tw = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            bool any_sampled = false;
            bool any_greedy = false;
            bool any_pen = false;
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                const auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (st.opts.temperature > 0.0f) any_sampled = true;
                else any_greedy = true;
                if (st.opts.penalties_active()) any_pen = true;
            }
            if (any_pen) {
                apply_penalties_batch_step_gpu(step_slots, B_run);
            }
            if (any_greedy) {
                if ((cfg.vocab_size & 3) == 0 && tw.topk_part != nullptr) {
                    const int splits = (B_run <= 4) ? 32 : 20;
                    kernels::k_argmax_s1<<<dim3(static_cast<unsigned>(splits), static_cast<unsigned>(B_run)), 256, 0, tw.stream>>>(
                        tw.logits, tw.topk_part, cfg.vocab_size, splits);
                    kernels::k_argmax_s2<<<static_cast<unsigned>(B_run), 32, 0, tw.stream>>>(
                        tw.topk_part, tw.argmax_ids, splits, cfg.vocab_size);
                } else {
                    kernels::k_argmax<<<static_cast<unsigned>(B_run), 256, 0, tw.stream>>>(
                        tw.logits, tw.argmax_ids, cfg.vocab_size);
                }
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                    h_batch_tokens.get(), tw.argmax_ids,
                    static_cast<size_t>(B_run) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, tw.stream));
            }
            if (any_sampled) {
                const size_t need_floats = static_cast<size_t>(B_run) * static_cast<size_t>(cfg.vocab_size);
                if (h_batch_logits_cap < need_floats) {
                    const size_t alloc_floats = static_cast<size_t>(std::max(B_run, parallel_slots)) *
                                                static_cast<size_t>(cfg.vocab_size);
                    h_batch_logits.alloc(alloc_floats);
                    h_batch_logits_cap = alloc_floats;
                }
                for (int i = 0; i < B_run; ++i) {
                    const int s = step_slots[static_cast<size_t>(i)];
                    const auto& st = batch_slots_state[static_cast<size_t>(s)];
                    if (st.opts.temperature > 0.0f) {
                        const size_t off = static_cast<size_t>(i) * static_cast<size_t>(cfg.vocab_size);
                        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                            h_batch_logits.get() + off,
                            tw.logits + off,
                            static_cast<size_t>(cfg.vocab_size) * sizeof(float),
                            cudaMemcpyDeviceToHost, tw.stream));
                    }
                }
            }
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (st.opts.temperature > 0.0f) {
                    const size_t off = static_cast<size_t>(i) * static_cast<size_t>(cfg.vocab_size);
                    h_batch_tokens.get()[i] = sample_from_logits(
                        h_batch_logits.get() + off, cfg.vocab_size, st.opts, st.rng);
                }
            }
        } else {
            for (int i = 0; i < B_run; ++i) {
                const int s = step_slots[static_cast<size_t>(i)];
                auto& st = batch_slots_state[static_cast<size_t>(s)];
                if (st.opts.penalties_active()) {
                    apply_penalties_gpu(i, 1, st.pen_hist, nullptr, st.opts);
                }
                h_batch_tokens.get()[i] = next_token(i, st.opts, st.rng);
            }
        }

        // 4. Advance slot state, emit BatchSlotStep, and retain finished slots (#12181).
        const uint64_t prev_fence = batch_fence++;
        kv_pool.complete_release(prev_fence);

        for (int i = 0; i < B_run; ++i) {
            const int s = step_slots[static_cast<size_t>(i)];
            auto& st = batch_slots_state[static_cast<size_t>(s)];
            const int32_t tok = h_batch_tokens.get()[i];
            st.pos += 1;
            const int64_t evicted = static_cast<int64_t>(st.pos) - batch_swa_cap;
            if (evicted > st.swa_oldest) st.swa_oldest = evicted;
            st.generated += 1;
            st.last_token = tok;
            st.all_tokens.push_back(tok);
            if (st.opts.penalties_active()) st.pen_hist.push_back(tok);

            const bool hit_eos = (tok == cfg.eos_id || tok == cfg.eot_id);
            const bool hit_len = (st.generated >= st.max_tokens) || (st.pos >= max_ctx);

            BatchSlotStep step;
            step.slot = s;
            step.token_id = tok;
            step.generated = st.generated;
            step.decode_ms = (now_sec() - st.decode_start_s) * 1000.0;
            if (hit_eos || hit_len) {
                step.finished = true;
                step.finish_reason = hit_eos ? "stop" : "length";
                st.active = false;
                st.last_used = ++batch_use_seq;
                st.pen_hist.clear();
            }
            out_steps.push_back(std::move(step));
        }
        return true;
    }

    bool run_batch_benchmark_impl(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                  const SampleOptions& opts,
                                  std::vector<std::vector<int32_t>>& out_generations,
                                  double& out_prefill_s, double& out_decode_s,
                                  double& out_agg_tok_s, double& out_p95_step_ms) {
        out_generations.clear();
        out_prefill_s = 0.0;
        out_decode_s = 0.0;
        out_agg_tok_s = 0.0;
        out_p95_step_ms = 0.0;

        const int C = static_cast<int>(prompts.size());
        if (C < 1 || C > parallel_slots || max_tokens < 1) return false;

        // Clear any leftover active/retained slots.
        for (int s = 0; s < parallel_slots; ++s) {
            const auto& st = batch_slots_state[static_cast<size_t>(s)];
            if (st.active || !st.all_tokens.empty() ||
                (paged_batch_active && kv_pool.active_pages[static_cast<size_t>(s)] > 0)) batch_cancel_impl(s);
        }

        out_generations.resize(static_cast<size_t>(C));
        const double t_pp0 = now_sec();
        for (int s = 0; s < C; ++s) {
            int32_t first_tok = 0;
            bool done = false;
            double pms = 0.0;
            int reused = 0;
            std::string err;
            if (!batch_admit_impl(s, prompts[static_cast<size_t>(s)], max_tokens, opts,
                                  first_tok, done, pms, reused, err)) {
                std::fprintf(stderr, "[glimmer] run_batch_benchmark admit slot %d failed: %s\n", s, err.c_str());
                for (int k = 0; k < s; ++k) batch_cancel_impl(k);
                return false;
            }
            out_generations[static_cast<size_t>(s)].push_back(first_tok);
        }
        out_prefill_s = now_sec() - t_pp0;

        std::vector<double> step_times_ms;
        step_times_ms.reserve(static_cast<size_t>(max_tokens));
        int64_t decode_toks = 0;
        const double t_dec0 = now_sec();
        std::vector<BatchSlotStep> steps;
        while (batch_active_count_impl() > 0) {
            const double ts0 = now_sec();
            if (!batch_step_impl(steps)) break;
            const double ts1 = now_sec();
            step_times_ms.push_back((ts1 - ts0) * 1000.0);
            for (const auto& st : steps) {
                if (st.slot >= 0 && st.slot < C) {
                    out_generations[static_cast<size_t>(st.slot)].push_back(st.token_id);
                    ++decode_toks;
                }
            }
        }
        out_decode_s = now_sec() - t_dec0;
        out_agg_tok_s = (decode_toks > 0 && out_decode_s > 0.0)
                            ? (static_cast<double>(decode_toks) / out_decode_s)
                            : 0.0;
        if (!step_times_ms.empty()) {
            std::sort(step_times_ms.begin(), step_times_ms.end());
            const size_t idx = std::min(step_times_ms.size() - 1,
                                        static_cast<size_t>(std::ceil(0.95 * static_cast<double>(step_times_ms.size()))) - 1);
            out_p95_step_ms = step_times_ms[idx];
        }
        for (int s = 0; s < C; ++s) {
            if (batch_slots_state[static_cast<size_t>(s)].active) batch_cancel_impl(s);
        }
        return true;
    }
};

// ============================================================================
// Public GlimmerEngine API Definitions
// ============================================================================

GlimmerEngine::GlimmerEngine(const GlimmerEngineOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

GlimmerEngine::GlimmerEngine(const GlimmerEngineOptions& options, const GlimmerEngine& primary)
    : impl_(std::make_unique<Impl>(options, primary.impl_.get())) {}

GlimmerEngine::GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                             int gpus, int max_context, KvMode kv_mode,
                             bool elastic, int kv_init_tokens,
                             const std::string& mmproj_path, bool mmproj_keep_ram,
                             int image_cache_mib, const std::string& image_cache_dir,
                             int image_cache_disk_mib, int image_cache_disk_days, int split_layer) {
    GlimmerEngineOptions opts;
    opts.target_gguf = target_gguf;
    opts.draft_gguf = draft_gguf;
    opts.gpus = gpus;
    opts.max_context = max_context;
    opts.kv_mode = kv_mode;
    opts.swa_kv_mode = KvMode::Auto;
    opts.elastic = elastic;
    opts.kv_init_tokens = kv_init_tokens;
    opts.mmproj_path = mmproj_path;
    opts.mmproj_keep_ram = mmproj_keep_ram;
    opts.image_cache_mib = image_cache_mib;
    opts.image_cache_dir = image_cache_dir;
    opts.image_cache_disk_mib = image_cache_disk_mib;
    opts.image_cache_disk_days = image_cache_disk_days;
    opts.split_layer = split_layer;
    impl_ = std::make_unique<Impl>(opts);
}

GlimmerEngine::~GlimmerEngine() = default;

const GlimmerConfig& GlimmerEngine::config() const { return impl_->model.cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->model.df_cfg; }
const EngineRuntimeInfo& GlimmerEngine::runtime_info() const { return impl_->rt_info; }
size_t GlimmerEngine::device_bytes(int dev) const {
    return impl_->model.vram_bytes[dev] + impl_->ws[dev].alloc_bytes;
}
int GlimmerEngine::batch_slots() const { return impl_->parallel_slots; }
bool GlimmerEngine::has_mmproj() const { return !impl_->mmproj_path.empty(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->mmproj_path; }

void GlimmerEngine::invalidate_cache() {
    impl_->invalidate_cache();
    if (!impl_->paged_batch_active) return;
    for (auto& st : impl_->batch_slots_state) {
        if (st.active) continue;
        Impl::reset_slot_meta(st);
        st.generated = 0;
    }
}

const std::string& GlimmerEngine::last_lp_line() const {
    return impl_->last_lp_line;
}

int GlimmerEngine::match_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                                       const std::function<int(int)>& clamp_fn) const {
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return 0;
    int matched = match_target_prefix_ids(
        impl_->cached_prompt, expanded_ids,
        !impl_->kv_corrupted && reuse_prefix, clamp_fn,
        impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
    if (matched == 0 && !impl_->kv_corrupted && reuse_prefix && !impl_->paged_batch_active) {
        const int raw = match_target_prefix_raw(impl_->cached_prompt, expanded_ids, true, clamp_fn);
        if (raw > 0) {
            const int ck_matched = impl_->best_swa_checkpoint_match(raw);
            if (ck_matched > 0) {
                matched = clamp_fn ? std::clamp(clamp_fn(ck_matched), 0, ck_matched) : ck_matched;
                if (matched > 0 && !impl_->can_restore_swa_checkpoint(matched)) matched = 0;
            }
        }
    }
    if (matched > 0 && impl_->paged_batch_active) {
        const int64_t need_pages = (static_cast<int64_t>(matched) + 63) / 64;
        if (impl_->kv_pool.active_pages[static_cast<size_t>(impl_->solo_slot)] < need_pages) return 0;
    }
    return matched;
}

int GlimmerEngine::prepare_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                                         const std::function<int(int)>& clamp_fn) {
    if (!reuse_prefix) return 0;
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return 0;
    int matched = match_target_prefix_ids(
        impl_->cached_prompt, expanded_ids,
        !impl_->kv_corrupted, clamp_fn,
        impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
    if (matched == 0 && !impl_->kv_corrupted && !impl_->paged_batch_active) {
        const int raw = match_target_prefix_raw(impl_->cached_prompt, expanded_ids, true, clamp_fn);
        if (raw > 0) {
            const int ck_cand = impl_->best_swa_checkpoint_match(raw);
            const int ck_clamped = (ck_cand > 0 && clamp_fn) ? std::clamp(clamp_fn(ck_cand), 0, ck_cand) : ck_cand;
            if (ck_clamped > 0) {
                const int restored = impl_->restore_swa_checkpoint_for(ck_clamped);
                if (restored > 0) matched = restored;
            }
        }
    }
    // #12314 / GL-06: Multimodal prompts must also check & restore from HostSlotCache and park the live
    // conversation on cold miss OR deep branching (>4K or >matched discarded) before prefill overwrites GPU KV!
    if (impl_->slot_cache.enabled() && !impl_->paged_batch_active) {
        int parked_matched = 0;
        const auto* parked = impl_->slot_cache.find_best_match(
            expanded_ids, impl_->make_slot_cache_key(), impl_->target_sw_win, &parked_matched, clamp_fn);
        const int live_len = (!impl_->kv_corrupted && !impl_->cached_prompt.empty())
                                 ? std::min(impl_->kv_valid_end, static_cast<int>(impl_->cached_prompt.size()))
                                 : 0;
        const int discarded = std::max(0, live_len - matched);
        const bool should_park_branch = (live_len > 0) &&
            (matched == 0 || discarded > 4096 || discarded > matched);
        if (parked != nullptr && parked_matched > matched) {
            if (live_len > 0) {
                impl_->park_live_solo_slot(parked);
            }
            if (impl_->restore_parked_solo_slot(*parked, parked_matched)) {
                matched = parked_matched;
            }
        } else if (should_park_branch) {
            impl_->park_live_solo_slot();
        }
    }
    if (matched > 0 && impl_->paged_batch_active) {
        const int64_t need_pages = (static_cast<int64_t>(matched) + 63) / 64;
        if (impl_->kv_pool.active_pages[static_cast<size_t>(impl_->solo_slot)] < need_pages) return 0;
    }
    if (matched == 0 && !impl_->kv_corrupted && !impl_->cached_prompt.empty()) {
        const int raw = match_target_prefix_raw(impl_->cached_prompt, expanded_ids, true, clamp_fn);
        std::fprintf(stderr,
                     "[glimmer] prefix_cache miss (multimodal): raw_matched=%d/%zu kv_len=%d swa_oldest=%lld sw_win=%d slot_cache_entries=%zu\n",
                     raw, impl_->cached_prompt.size(), impl_->kv_valid_end,
                     static_cast<long long>(impl_->target_swa_oldest), impl_->target_sw_win,
                     impl_->slot_cache.entry_count());
    }
    return matched;
}

bool GlimmerEngine::prepare_image(const std::string& image_path, uint64_t& out_hash, int& out_tokens,
                                  std::vector<uint16_t>* out_bf16, std::string& err,
                                  const std::function<bool()>& should_cancel) {
    out_hash = 0;
    out_tokens = 0;
    if (out_bf16) out_bf16->clear();
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    std::vector<uint8_t> file_bytes;
    if (!read_file_bytes(image_path, file_bytes, err)) return false;
    const uint64_t raw_hash = hash_image_bytes(file_bytes.data(), file_bytes.size());
    const uint64_t cfg_hash = mix_vision_config_hash(
        raw_hash, impl_->vision->image_size(), impl_->vision->patch_size(),
        impl_->vision->merge_size(), impl_->vision->proj_dim());
    const int dim = impl_->vision->proj_dim();
    const int dh0 = impl_->image_cache.disk_hits;
    if (const auto* hit = impl_->image_cache.get(raw_hash)) {
        if (dim == impl_->model.cfg.n_embd && hit->tokens > 0 &&
            hit->bf16.size() == static_cast<size_t>(hit->tokens) * static_cast<size_t>(dim)) {
            const bool from_disk = (impl_->image_cache.disk_hits > dh0);
            std::fprintf(stderr, "[glimmer] image cache hit (%s): hash=%016llx tokens=%d\n",
                         from_disk ? "disk" : "ram",
                         static_cast<unsigned long long>(raw_hash), hit->tokens);
            out_hash = cfg_hash;
            out_tokens = hit->tokens;
            if (out_bf16) *out_bf16 = hit->bf16;
            return true;
        }
    }
    VisionImageResult res;
    bool ok_enc = false;
    if (impl_->vision->use_gpu()) {
        // Universal ALL-GPU Dynamic Elastic Vision:
        // 1. Pick the CUDA device with maximum available VRAM (handles multi-GPU & non-sequential splits).
        int vdev = 0;
        size_t best_free = 0;
        for (int d = 0; d < impl_->model.num_gpus; ++d) {
            cudaSetDevice(d);
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                if (impl_->vram_cap_bytes > 0) {
                    const size_t used = impl_->model.vram_bytes[d] + impl_->ws[d].alloc_bytes;
                    const size_t cap_free = (impl_->vram_cap_bytes > used)
                                                ? static_cast<size_t>(impl_->vram_cap_bytes - used)
                                                : 0u;
                    fb = std::min(fb, cap_free);
                }
                if (d == 0 || fb > best_free) {
                    best_free = fb;
                    vdev = d;
                }
            } else {
                (void)cudaGetLastError();
            }
        }
        cudaSetDevice(vdev);
        impl_->vision->set_gpu_device(vdev);
        const size_t vit_res_bytes = impl_->vision->estimated_resident_bytes();
        // Auto Warm-Keep ONLY when 100% of model/experts fit with >= ViT + 1 GiB spare VRAM.
        const bool allow_warm = !impl_->has_cpu_ffn &&
                                (best_free >= vit_res_bytes + (1024ull << 20));
        impl_->vision->set_gpu_auto_resident(allow_warm);

        // 2. On tight GPUs (< 320 MiB free, e.g. 6-8 GB cards or --vram-gib 8), elastically shed
        //    reclaimable workspace buffers (tile_deq_buf / kv_part_o / lt_ws / evictable R4 shadow),
        //    encode on GPU, and immediately restore them afterward (0 MiB idle VRAM, 0% decode drop!).
        constexpr size_t kMinVisionHeadroom = 320ull << 20;
        auto& vw = impl_->ws[vdev];
        bool shed_tile_deq = false;
        size_t shed_tile_bytes = 0;
        bool shed_kv_part = false;
        size_t shed_kv_part_bytes = 0;
        bool shed_lt_ws = false;
        size_t shed_lt_ws_bytes = 0;
        size_t shed_r4_bytes = 0;
        size_t shed_total = 0;
        if (best_free < kMinVisionHeadroom) {
            cudaStreamSynchronize(vw.stream);
            impl_->vision->release_gpu_cache();
            if (vw.tile_deq_buf && vw.tile_deq_pool_bytes > 0) {
                shed_tile_bytes = vw.tile_deq_pool_bytes;
                vw.free_ptr(vw.tile_deq_buf, shed_tile_bytes);
                vw.tile_deq_buf = nullptr;
                shed_tile_deq = true;
                shed_total += shed_tile_bytes;
            }
            if (best_free + shed_total < kMinVisionHeadroom &&
                vw.kv_part_o && vw.kv_part_o_floats > 0) {
                shed_kv_part_bytes = vw.kv_part_o_floats * sizeof(float);
                vw.free_ptr(vw.kv_part_o, shed_kv_part_bytes);
                vw.kv_part_o = nullptr;
                shed_kv_part = true;
                shed_total += shed_kv_part_bytes;
            }
            if (best_free + shed_total < kMinVisionHeadroom && vw.lt_ws) {
                shed_lt_ws_bytes = DeviceWorkspace::kLtWsBytes;
                vw.free_ptr(vw.lt_ws, shed_lt_ws_bytes);
                vw.lt_ws = nullptr;
                shed_lt_ws = true;
                shed_total += shed_lt_ws_bytes;
            }
            if (best_free + shed_total < kMinVisionHeadroom && !impl_->repacked_entries.empty()) {
                shed_r4_bytes = impl_->evict_repacked_for_bytes(vdev, kMinVisionHeadroom - (best_free + shed_total));
                shed_total += shed_r4_bytes;
            }
            if (shed_total > 0) {
                impl_->rt_info.vram_bytes[vdev] = impl_->model.vram_bytes[vdev] + vw.alloc_bytes;
            }
        }

        // Restore shed buffers unconditionally on exit so 0% post-vision decode regression occurs.
        struct ElasticVisionRestore {
            Impl* im = nullptr;
            int dev = 0;
            bool tile_deq = false;
            size_t tile_bytes = 0;
            bool kv_part = false;
            size_t kv_bytes = 0;
            bool lt_ws = false;
            size_t lt_bytes = 0;
            size_t r4_bytes = 0;
            bool warm = false;
            ~ElasticVisionRestore() {
                if (!im) return;
                if (!warm && im->vision) {
                    // Enforce 0 MiB idle VRAM when Warm-Keep is not warranted.
                    im->vision->release_gpu_cache();
                }
                auto& w = im->ws[dev];
                size_t restored = 0;
                bool ptr_changed = false;
                cudaSetDevice(dev);
                if (tile_deq && tile_bytes > 0) {
                    w.tile_deq_buf = w.alloc<uint8_t>(tile_bytes);
                    restored += tile_bytes;
                    ptr_changed = true;
                }
                if (kv_part && kv_bytes > 0) {
                    w.kv_part_o = w.alloc<float>(kv_bytes / sizeof(float));
                    restored += kv_bytes;
                    ptr_changed = true;
                }
                if (lt_ws && lt_bytes > 0) {
                    w.lt_ws = w.alloc<uint8_t>(lt_bytes);
                    restored += lt_bytes;
                    ptr_changed = true;
                }
                if (r4_bytes > 0) {
                    size_t r4_before = 0;
                    for (const auto& e : im->repacked_entries) {
                        if (e.dev == dev) r4_before += e.bytes;
                    }
                    im->repack_model_iq_headroom(im->arch_class);
                    size_t r4_after = 0;
                    for (const auto& e : im->repacked_entries) {
                        if (e.dev == dev) r4_after += e.bytes;
                    }
                    if (r4_after > r4_before) {
                        restored += (r4_after - r4_before);
                        ptr_changed = true;
                    }
                }
                if (ptr_changed) {
                    im->rt_info.vram_bytes[dev] = im->model.vram_bytes[dev] + w.alloc_bytes;
                    im->invalidate_target_cuda_graphs();
                }
                if (restored > 0 || r4_bytes > 0) {
                    std::fprintf(stderr,
                                 "[glimmer] elastic_vision: dev=%d warm=%d shed=%.1fMiB(r4=%.1fMiB) restored=%.1fMiB idle_vram=0.0MiB\n",
                                 dev, warm ? 1 : 0,
                                 static_cast<double>(tile_bytes + kv_bytes + lt_bytes + r4_bytes) / (1024.0 * 1024.0),
                                 static_cast<double>(r4_bytes) / (1024.0 * 1024.0),
                                 static_cast<double>(restored) / (1024.0 * 1024.0));
                }
                cudaSetDevice(0);
            }
        } restore_guard{impl_.get(), vdev, shed_tile_deq, shed_tile_bytes,
                        shed_kv_part, shed_kv_part_bytes, shed_lt_ws, shed_lt_ws_bytes,
                        shed_r4_bytes, allow_warm};

        ok_enc = impl_->vision->encode_image_bytes(file_bytes.data(), file_bytes.size(), res, err, should_cancel);
    } else {
        ok_enc = impl_->vision->encode_image_bytes(file_bytes.data(), file_bytes.size(), res, err, should_cancel);
    }
    if (!ok_enc) return false;
    if (res.proj_dim != impl_->model.cfg.n_embd) {
        err = "mmproj proj_dim mismatch: got " + std::to_string(res.proj_dim) +
              " expected " + std::to_string(impl_->model.cfg.n_embd);
        return false;
    }
    if (res.n_tokens <= 0 || res.emb.size() != static_cast<size_t>(res.n_tokens) * static_cast<size_t>(res.proj_dim)) {
        err = "vision encoder produced empty embeddings";
        return false;
    }
    std::vector<uint16_t> bf16 = pack_f32_to_bf16_rne(res.emb);
    impl_->image_cache.put(raw_hash, bf16, res.n_tokens, true);
    out_hash = cfg_hash;
    out_tokens = res.n_tokens;
    if (out_bf16) *out_bf16 = std::move(bf16);
    return true;
}

bool GlimmerEngine::encode_and_ingest_image(const std::string& image_path, int pos0,
                                            int& out_tokens, std::string& err,
                                            const std::function<bool(int done, int total)>& on_chunk,
                                            const std::function<bool()>& should_cancel) {
    if (const char* ce = validate_explicit_continuation(
            pos0, pos0, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    uint64_t hash = 0;
    std::vector<uint16_t> bf16;
    if (!prepare_image(image_path, hash, out_tokens, &bf16, err, should_cancel)) return false;
    std::vector<float> emb = unpack_bf16_to_f32(bf16);
    ingest_embeddings(emb.data(), out_tokens, pos0, on_chunk);
    return true;
}

void GlimmerEngine::prefill_tokens(const int32_t* token_ids, int T, int pos0,
                                   const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !token_ids) return;
    if (pos0 < 0) throw std::invalid_argument("prefill_tokens pos0 must be >= 0");
    const int64_t end64 = static_cast<int64_t>(pos0) + static_cast<int64_t>(T);
    if (const char* ce = validate_explicit_continuation(
            pos0, end64, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo prefill_tokens while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    if (pos0 == 0) impl_->switch_solo_slot(impl_->pick_solo_victim_slot()); else impl_->truncate_slot_pages(impl_->solo_slot, pos0);
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->clear_swa_checkpoints();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else {
        impl_->trim_swa_checkpoints(pos0);
        if (impl_->model.df_cfg.enabled) {
            const int64_t df_resume = compute_draft_resume_floor(pos0, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
            impl_->draft_kv_oldest = df_resume;
            impl_->draft_kv_valid_from = df_resume;
        }
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target(token_ids + off, chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
        if (on_chunk) {
            const int td = impl_->tail_device();
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            impl_->check_tp_ar_ok();
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off + chunk, T)) return;
        }
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    impl_->kv_valid_end = pos0 + T;
    inv_guard.disarm();
}

void GlimmerEngine::ingest_embeddings(const float* emb_f32, int T, int pos0,
                                      const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !emb_f32) return;
    if (pos0 < 0) throw std::invalid_argument("ingest_embeddings pos0 must be >= 0");
    const int64_t end64 = static_cast<int64_t>(pos0) + static_cast<int64_t>(T);
    if (const char* ce = validate_explicit_continuation(
            pos0, end64, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
    }
    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    if (pos0 == 0) impl_->switch_solo_slot(impl_->pick_solo_victim_slot()); else impl_->truncate_slot_pages(impl_->solo_slot, pos0);
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->release_solo_paged_slot0();
        impl_->clear_swa_checkpoints();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else {
        impl_->trim_swa_checkpoints(pos0);
        if (impl_->model.df_cfg.enabled) {
            const int64_t df_resume = compute_draft_resume_floor(pos0, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
            impl_->draft_kv_oldest = df_resume;
            impl_->draft_kv_valid_from = df_resume;
        }
    }
    impl_->ensure_kv_mapped(pos0 + T);
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target_embeddings(
            emb_f32 + static_cast<size_t>(off) * static_cast<size_t>(impl_->model.cfg.n_embd),
            chunk, pos0 + off, LogitMode::None, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
        if (on_chunk) {
            const int td = impl_->tail_device();
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
            impl_->check_tp_ar_ok();
            if (impl_->model.df_cfg.enabled && impl_->model.draft_device != td) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
            }
            if (!on_chunk(off + chunk, T)) return;
        }
    }
    if (pos0 == 0) impl_->kv_corrupted = false;
    impl_->kv_valid_end = pos0 + T;
    inv_guard.disarm();
}

// ---- Golden-36 Exact Teacher-Forcing Evaluator ----

bool GlimmerEngine::eval_teacher_forced(
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& cont_ids,
    int tf_count, int top_k,
    std::vector<int32_t>& out_top_ids,
    std::vector<float>& out_top_logits,
    std::vector<float>& out_lse) {
    out_top_ids.clear();
    out_top_logits.clear();
    out_lse.clear();

    const auto& cfg = impl_->model.cfg;
    const int vocab = cfg.vocab_size;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt <= 0 || tf_count <= 0 || top_k <= 0) return false;
    if (static_cast<int>(cont_ids.size()) < tf_count) return false;
    if (n_prompt + tf_count - 1 > impl_->max_ctx) return false;
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) return false;
    const int K = std::min(top_k, vocab);

    for (int32_t id : prompt_ids) {
        if (id < 0 || id >= vocab) return false;
    }
    for (int i = 0; i < tf_count; ++i) {
        if (cont_ids[static_cast<size_t>(i)] < 0 || cont_ids[static_cast<size_t>(i)] >= vocab) return false;
    }

    out_top_ids.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0);
    out_top_logits.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0.0f);
    out_lse.assign(static_cast<size_t>(tf_count), 0.0f);

    impl_->invalidate_cache();
    impl_->release_solo_paged_slot0();
    impl_->target_swa_oldest = 0;
    impl_->draft_kv_oldest = 0;
    impl_->draft_kv_valid_from = 0;
    impl_->ensure_kv_mapped(n_prompt + tf_count);

    const int td = impl_->tail_device();
    auto& tw = impl_->ws[td];

    // Min-heap comparator: worst candidate (smaller logit, or equal logit & larger id) at top.
    struct TopCand {
        float val;
        int32_t id;
    };
    auto worse_cmp = [](const TopCand& a, const TopCand& b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    std::vector<TopCand> heap;
    heap.reserve(static_cast<size_t>(K) + 1u);

    auto record_pos = [&](int p_idx) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_logits.data(), tw.logits,
            static_cast<size_t>(vocab) * sizeof(float),
            cudaMemcpyDeviceToHost, tw.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

        const float* lg = impl_->h_logits.data();
        bool any_nonfinite = false;
        double max_v = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            if (!std::isfinite(x)) {
                any_nonfinite = true;
                break;
            }
            if (static_cast<double>(x) > max_v) max_v = static_cast<double>(x);
        }

        if (any_nonfinite) {
            out_lse[static_cast<size_t>(p_idx)] = std::numeric_limits<float>::quiet_NaN();
            for (int k = 0; k < K; ++k) {
                out_top_ids[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] = k;
                out_top_logits[static_cast<size_t>(p_idx) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    std::numeric_limits<float>::quiet_NaN();
            }
            return;
        }

        double sum_exp = 0.0;
        heap.clear();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            sum_exp += std::exp(static_cast<double>(x) - max_v);
            if (static_cast<int>(heap.size()) < K) {
                heap.push_back({x, v});
                if (static_cast<int>(heap.size()) == K) {
                    std::make_heap(heap.begin(), heap.end(), worse_cmp);
                }
            } else if (x > heap.front().val || (x == heap.front().val && v < heap.front().id)) {
                std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                heap.back() = {x, v};
                std::push_heap(heap.begin(), heap.end(), worse_cmp);
            }
        }
        out_lse[static_cast<size_t>(p_idx)] = static_cast<float>(max_v + std::log(sum_exp));
        std::sort(heap.begin(), heap.end(), [](const TopCand& a, const TopCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            out_top_ids[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].id;
            out_top_logits[base + static_cast<size_t>(k)] = heap[static_cast<size_t>(k)].val;
        }
    };

    // Position 0: prefill prompt_ids, compute raw softcapped logits on the final prompt token (row L-1).
    const int chunk_cap = impl_->solo_prefill_chunk_cap();
    for (int off = 0; off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        impl_->forward_target(prompt_ids.data() + off, chunk, off,
                              is_last ? LogitMode::LastRaw : LogitMode::None, false);
    }
    record_pos(0);

    // Positions 1..tf_count-1: teacher-forced 1-token decode steps with cont_ids[0..tf_count-2].
    int pos = n_prompt;
    for (int p = 1; p < tf_count; ++p) {
        const int32_t tok = cont_ids[static_cast<size_t>(p - 1)];
        impl_->forward_target(&tok, 1, pos, LogitMode::LastRaw, false);
        ++pos;
        record_pos(p);
    }

    impl_->release_solo_paged_slot0();
    impl_->invalidate_cache();
    return true;
}

// ---- Solo Generation (DFlash-2 + Decoupled Standalone Adaptive Suffix Lookahead + Hybrid CPU/GPU FFN) ----

std::vector<int32_t> GlimmerEngine::generate(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override) {
    return generate_with_prefix_cache(
        prompt_ids, max_tokens, opts, reuse_prefix, stats, on_delta,
        pos0_override, on_prefill, penalty_prompt_override, nullptr);
}

std::vector<int32_t> GlimmerEngine::generate_with_prefix_cache(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override,
    const std::vector<int32_t>* cache_prefix_override) {

    const double t_start = now_sec();
    const auto& cfg = impl_->model.cfg;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int start_pos = (pos0_override >= 0) ? pos0_override : 0;
    if (n_prompt <= 0 ||
        static_cast<int64_t>(start_pos) + static_cast<int64_t>(n_prompt) + static_cast<int64_t>(max_tokens) > impl_->max_ctx) {
        throw std::runtime_error("Prompt + max_tokens exceeds max_context");
    }
    if (opts.penalties_active()) {
        Impl::validate_penalties(opts);
    }
    if (pos0_override > 0) {
        if (const char* ce = validate_explicit_continuation(
                pos0_override, static_cast<int64_t>(pos0_override) + n_prompt, impl_->max_ctx,
                impl_->kv_corrupted, impl_->kv_valid_end,
                impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest)) {
            throw std::runtime_error(ce);
        }
    }
    if (impl_->paged_batch_active && impl_->batch_active_count_impl() > 0) {
        throw std::runtime_error("Cannot run solo generate while batch slots are active");
    }

    const bool want_lp = (opts.logprobs_k >= 0);
    const bool has_dflash = impl_->model.df_cfg.enabled;
    const bool use_dflash = has_dflash && !want_lp;
    const bool pen_on = opts.penalties_active();
    const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on && !want_lp);
    impl_->last_lp_line.clear();
    // GL-30 (#11629): Reserve prompt + first decode block; step loops map their own span as decoding grows.
    impl_->ensure_kv_mapped(std::min(impl_->max_ctx,
                                     start_pos + n_prompt + (has_dflash ? impl_->model.df_cfg.block_size : 1) + 64));

    Impl::CacheInvalidateGuard inv_guard(impl_.get());
    int cached = 0;
    if (pos0_override < 0 && reuse_prefix) {
        cached = impl_->paged_batch_active ? impl_->adopt_solo_paged_prefix(prompt_ids, n_prompt - 1) : match_target_prefix_ids(
            impl_->cached_prompt, prompt_ids, !impl_->kv_corrupted, nullptr,
            impl_->target_sw_win, impl_->active_target_swa_ring_cap(), impl_->target_swa_oldest);
        if (cached == 0 && !impl_->kv_corrupted && !impl_->paged_batch_active) {
            const int raw = match_target_prefix_raw(impl_->cached_prompt, prompt_ids, true, nullptr);
            if (raw > 0) {
                const int restored = impl_->restore_swa_checkpoint_for(raw);
                if (restored > 0) {
                    cached = restored;
                }
            }
        }
        // #11341/#11286/GL-06: Host-RAM conversation slot cache (`--slot-cache-mib`).
        // Park the live chat whenever a parked chat beats it OR a branching/side request discards
        // substantial live KV (> 4096 tokens or > cached prefix) so long chats sharing a system prompt survive!
        if (impl_->slot_cache.enabled() && !impl_->paged_batch_active) {
            int parked_matched = 0;
            const auto* parked = impl_->slot_cache.find_best_match(
                prompt_ids, impl_->make_slot_cache_key(), impl_->target_sw_win, &parked_matched);
            const int live_len = (!impl_->kv_corrupted && !impl_->cached_prompt.empty())
                                     ? std::min(impl_->kv_valid_end, static_cast<int>(impl_->cached_prompt.size()))
                                     : 0;
            const int discarded = std::max(0, live_len - cached);
            const bool should_park_branch = (live_len > 0) &&
                (cached == 0 || discarded > 4096 || discarded > cached);
            if (parked != nullptr && parked_matched > cached) {
                if (live_len > 0) {
                    impl_->park_live_solo_slot(parked);
                }
                if (impl_->restore_parked_solo_slot(*parked, parked_matched)) {
                    cached = parked_matched;
                }
            } else if (should_park_branch) {
                impl_->park_live_solo_slot();
            }
        }
        if (cached == 0 && !impl_->kv_corrupted && !impl_->cached_prompt.empty()) {
            const int raw = match_target_prefix_raw(impl_->cached_prompt, prompt_ids, true, nullptr);
            std::fprintf(stderr,
                         "[glimmer] prefix_cache miss: raw_matched=%d/%zu kv_len=%d swa_oldest=%lld sw_win=%d slot_cache_entries=%zu\n",
                         raw, impl_->cached_prompt.size(), impl_->kv_valid_end,
                         static_cast<long long>(impl_->target_swa_oldest), impl_->target_sw_win,
                         impl_->slot_cache.entry_count());
        }
    } else if (pos0_override <= 0 && impl_->paged_batch_active) {
        impl_->switch_solo_slot(impl_->pick_solo_victim_slot());
    }
    if (cached == 0 && start_pos == 0) {
        impl_->release_solo_paged_slot0();
        impl_->clear_swa_checkpoints();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else {
        const int resume_pos = (pos0_override >= 0) ? pos0_override : cached;
        impl_->trim_swa_checkpoints(resume_pos);
        impl_->promote_swa_checkpoint_if_needed(resume_pos);
        if (impl_->paged_batch_active && resume_pos > 0) {
            const int64_t keep_pages = (static_cast<int64_t>(resume_pos) + 63) / 64;
            if (impl_->kv_pool.active_pages[static_cast<size_t>(impl_->solo_slot)] > keep_pages) {
                impl_->release_slot_pages_sync(impl_->solo_slot, keep_pages);
            }
        }
        if (has_dflash && resume_pos > 0) {
            // Never wipe target prefix cache due to draft KV ring eviction; clamp draft attention instead (#11186).
            const int64_t df_resume = compute_draft_resume_floor(
                resume_pos, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
            impl_->draft_kv_oldest = df_resume;
            impl_->draft_kv_valid_from = df_resume;
        }
    }

    stats = RunStats{};
    stats.prompt_tokens = n_prompt;
    stats.cached_tokens = cached;
    const double t_setup_done = now_sec();
    stats.setup_s = t_setup_done - t_start;

    // Prefill remaining prompt tokens in chunks of kMaxChunk (always computing logits only on final token!).
    const bool prof = impl_->prof_rounds;
    double prof_pp_target_s = 0.0, prof_pp_taps_s = 0.0;
    int pos = (pos0_override >= 0) ? pos0_override : cached;
    const int tap_start_pos = (use_dflash && impl_->draft_sw_win > 0)
        ? std::max(0, start_pos + n_prompt - impl_->draft_sw_win)
        : 0;

    int chunk_cap = impl_->solo_prefill_chunk_cap();
    if (impl_->model.num_gpus >= 2 && !impl_->paged_batch_active &&
        impl_->ws[0].sm_major == 8 && impl_->ws[0].sm_minor == 6) {
        // Pipeline-parallel 2x GPU overlap: micro-chunk at 1024 when >= 2048 prompt tokens remain.
        constexpr int kPp2MicroChunk = 1024;
        const int rem_prompt = n_prompt - (pos0_override >= 0 ? 0 : cached);
        if (rem_prompt >= 2 * kPp2MicroChunk) {
            chunk_cap = std::min(chunk_cap, kPp2MicroChunk);
        }
    }
    bool prefill_argmax_ready = false;
    int32_t prefill_argmax_tok = 0;
    // #11431: With --gpus 2 in serve mode (on_prefill set), avoid draining GPU 1 after every micro-chunk.
    // Instead pipeline with a ring of one event per card on the tail GPU: with two cards, wait on the PREVIOUS chunk's event
    // while GPU 0 is already running the CURRENT chunk (~850 vs 546 tok/s); with more cards that many more chunks are on
    // their way.  Live per-chunk progress / cancellation stay.
    const bool pp2_async_progress = (on_prefill && impl_->model.num_gpus > 1 && !impl_->tp_active && !prof);
    const int n_cards = impl_->model.num_gpus;
    CudaEventGuard pp_ev[Impl::kMaxGpus];
    int pp_done_at[Impl::kMaxGpus] = {};
    if (pp2_async_progress) {
        const int td = impl_->tail_device();
        for (int i = 0; i < n_cards; ++i) pp_ev[i].create(td, cudaEventDisableTiming);
    }
    int pp_chunks = 0;   // recorded since the tail card was last waited for
    int pp_off = (pos0_override >= 0 ? 0 : cached);
    if (n_cards >= 2 && !impl_->tp_active && !impl_->paged_batch_active && !prof && impl_->model.draft_device == n_cards - 1 &&
        !impl_->has_cpu_ffn && !impl_->prof_ops_active && impl_->can_gpu_embed()) {
        // Staggered: in step s card d gets chunk s - d, and no step is handed out before every card has finished the
        // one kWaveDeep steps earlier.  If the drafter's data can wait in host memory, the chunks that feed it and the last chunk go the
        // same way; otherwise they stay with the loop below.
        const int n_full = (n_prompt - pp_off - 1) / chunk_cap;   // full chunks in front of the last one
        int n_plain = 0;                                          // those that do not feed the drafter
        while (n_plain < n_full && (!use_dflash || pos + (n_plain + 1) * chunk_cap <= tap_start_pos)) ++n_plain;
        const bool whole = n_full >= 1 && n_cards > 2 && on_prefill && (!use_dflash || impl_->init_tap_hold(chunk_cap));
        const int n_wave = whole ? n_full + 1 : n_plain;
        if (n_wave >= 2) {
            const int off0 = pp_off, base = pos, steps = n_wave + n_cards - 1;
            const int last_len = whole ? n_prompt - pp_off - n_full * chunk_cap : chunk_cap;
            const Impl::StaggeredRead read{prompt_ids.data() + off0, chunk_cap, base, n_wave, last_len,
                                           !whole ? LogitMode::None : greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw,
                                           whole && use_dflash ? n_plain : INT32_MAX};
            for (int s = 0; s < steps; ++s) {
                const int e = s % Impl::kWaveDeep;
                for (int d = 0; s >= Impl::kWaveDeep && d < n_cards; ++d) {
                    const int c = s - Impl::kWaveDeep - d;
                    if (c >= 0 && c < n_wave) GLIMMER_CUDA_CHECK(cudaEventSynchronize(impl_->ev_stage[d][e].get()));
                }
                impl_->forward_step(read, s);
                for (int d = std::max(0, s - n_wave + 1); d <= std::min(n_cards - 1, s); ++d) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(impl_->ev_stage[d][e].get(), impl_->ws[d].stream));
                }
                const int done = s - Impl::kWaveDeep - (n_cards - 1) + 1;
                if (on_prefill && done > 0 && !on_prefill(off0 + done * chunk_cap, n_prompt, (now_sec() - t_setup_done) * 1000.0)) {
                    for (int d = 0; d < n_cards; ++d) {
                        (void)cudaSetDevice(d);
                        (void)cudaStreamSynchronize(impl_->ws[d].stream);
                    }
                    stats.pp_s = now_sec() - t_setup_done;
                    stats.wall_s = now_sec() - t_start;
                    return {};
                }
            }
            if (use_dflash) impl_->draft_kv_valid_from = std::max(impl_->draft_kv_valid_from, static_cast<int64_t>(base) + static_cast<int64_t>(n_plain) * chunk_cap);
            pp_off += (n_wave - 1) * chunk_cap + last_len;
            pos += (n_wave - 1) * chunk_cap + last_len;
            if (whole) {
                const int td = impl_->tail_device();
                GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                if (greedy_fast) GLIMMER_CUDA_CHECK(cudaMemcpyAsync(impl_->h_out_ids.get(), impl_->ws[td].argmax_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->ws[td].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
                if (greedy_fast) { prefill_argmax_tok = impl_->h_out_ids.get()[0]; prefill_argmax_ready = true; }
                if (!on_prefill(n_prompt, n_prompt, (now_sec() - t_setup_done) * 1000.0)) {
                    stats.pp_s = now_sec() - t_setup_done;
                    stats.wall_s = now_sec() - t_start;
                    return {};
                }
            }
        }
    }
    for (int off = pp_off; off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        const bool need_taps = use_dflash && (pos + chunk > tap_start_pos);
        if (has_dflash && !need_taps) {
            impl_->draft_kv_valid_from = std::max(
                impl_->draft_kv_valid_from, static_cast<int64_t>(pos) + chunk);
        }
        const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                     : LogitMode::None;
        const double tp0 = prof ? now_sec() : 0.0;
        impl_->forward_target(prompt_ids.data() + off, chunk, pos, lm, need_taps);
        if (prof) {
            const int td = impl_->tail_device();
            cudaSetDevice(td);
            cudaStreamSynchronize(impl_->ws[td].stream);
        }
        const double tp1 = prof ? now_sec() : 0.0;
        if (need_taps) impl_->ingest_draft_taps(chunk, pos);
        if (prof && need_taps) {
            cudaSetDevice(impl_->model.draft_device);
            cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
        }
        const double tp2 = prof ? now_sec() : 0.0;
        prof_pp_target_s += (tp1 - tp0);
        prof_pp_taps_s += (tp2 - tp1);
        pos += chunk;
        if (on_prefill) {
            const int td = impl_->tail_device();
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            if (pp2_async_progress && !is_last && !(need_taps && impl_->model.draft_device != td)) {
                GLIMMER_CUDA_CHECK(cudaEventRecord(pp_ev[pp_chunks % n_cards].get(), impl_->ws[td].stream));
                pp_done_at[pp_chunks % n_cards] = off + chunk;
                ++pp_chunks;
                if (pp_chunks >= n_cards) {   // the oldest one in the ring
                    const int old_slot = pp_chunks % n_cards;
                    GLIMMER_CUDA_CHECK(cudaEventSynchronize(pp_ev[old_slot].get()));
                    const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
                    if (!on_prefill(pp_done_at[old_slot], n_prompt, elapsed_ms)) {
                        // GL-12: Drain every GPU queue before returning on cancel so GPU 0 never leaves work in flight.
                        for (int d = 0; d < impl_->model.num_gpus; ++d) {
                            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[d].stream));
                        }
                        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                        stats.pp_s = now_sec() - t_setup_done;
                        stats.wall_s = now_sec() - t_start;
                        return {};
                    }
                }
            } else {
                if (is_last && greedy_fast) {
                    // Piggyback the 4-byte argmax D2H onto the final chunk sync so we avoid a second WDDM round-trip.
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        impl_->h_out_ids.get(), impl_->ws[td].argmax_ids,
                        sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->ws[td].stream));
                }
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[td].stream));
                pp_chunks = 0;
                if (is_last && greedy_fast) {
                    prefill_argmax_tok = impl_->h_out_ids.get()[0];
                    prefill_argmax_ready = true;
                }
                if (need_taps && impl_->model.draft_device != td && !is_last) {
                    GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream));
                }
                const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
                if (!on_prefill(off + chunk, n_prompt, elapsed_ms)) {
                    for (int d = 0; d < impl_->model.num_gpus; ++d) {
                        GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[d].stream));
                    }
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    if (read_hook.park_slot >= 0 && pos0_override < 0 && off + chunk < n_prompt &&
                        impl_->park_solo(read_hook.park_slot, prompt_ids, off + chunk)) {
                        read_hook.ended = 'y';
                        read_hook.read = off + chunk;
                    }
                    stats.pp_s = now_sec() - t_setup_done;
                    stats.wall_s = now_sec() - t_start;
                    return {};
                }
            }
        }
    }
    if (cached == 0 && start_pos == 0) impl_->kv_corrupted = false;
    if (use_dflash) {
        const int dd = impl_->model.draft_device;
        const int df_min = static_cast<int>(std::max<int64_t>(
            0, std::max(impl_->draft_kv_oldest, impl_->draft_kv_valid_from)));
        GLIMMER_CUDA_CHECK(cudaSetDevice(dd));
        kernels::k_set_int<<<1, 1, 0, impl_->ws[dd].stream>>>(impl_->ws[dd].df_d_min_pos, df_min);
    }

    std::vector<int32_t> pen_hist;
    if (pen_on) {
        if (penalty_prompt_override != nullptr && !penalty_prompt_override->empty()) {
            pen_hist = *penalty_prompt_override;
        } else if (!prompt_ids.empty()) {
            pen_hist.push_back(prompt_ids.back());
        }
    }

    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    const uint64_t ze_seed = opts.seed ? opts.seed : 42ULL;
    int32_t tok = 0;
    if (greedy_fast) {
        tok = prefill_argmax_ready ? prefill_argmax_tok : impl_->read_argmax_one();
    } else {
        if (want_lp) impl_->fetch_raw_logits_host(0);
        if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
        if (impl_->use_ze_spec && opts.temperature > 0.0f) {
            const int td = impl_->tail_device();
            auto& w = impl_->ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
            kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                w.logits, nullptr, w.argmax_ids, nullptr,
                cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                ze_seed, static_cast<uint64_t>(pos - 1));
            tok = impl_->read_argmax_one();
        } else {
            tok = impl_->next_token(0, opts, rng);
        }
        if (want_lp) impl_->format_lp_line_from_host_logits(tok, opts);
    }
    if (pen_on) pen_hist.push_back(tok);

    const double t_pp_done = now_sec();
    stats.pp_s = t_pp_done - t_setup_done;
    if (prof) {
        std::fprintf(stderr, "[PROFILE] pp_target=%.2fms pp_taps=%.2fms pp_total=%.2fms\n",
                     prof_pp_target_s * 1000.0, prof_pp_taps_s * 1000.0, stats.pp_s * 1000.0);
    }

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_tokens));
    generated.push_back(tok);
    stats.rounds = 1;

    const bool keep_going = !on_delta || on_delta({tok});
    // #11759: Capture host-RAM SWA tail checkpoint after first token emit (0 ms TTFT cost)
    // and before decode can advance pos and wrap the SWA ring.
    if ((cache_prefix_override != nullptr || pos0_override < 0) &&
        impl_->swa_ckpt_allowed && !impl_->paged_batch_active && !impl_->tp_active) {
        const auto save_slot = pick_swa_checkpoint_save_slot(
            impl_->swa_ckpt[0].range, pos, impl_->target_sw_win);
        if (save_slot == SwaCheckpointSaveSlot::Slot0) {
            impl_->save_swa_checkpoint(0, pos);
            impl_->swa_ckpt[1].clear();
        } else if (save_slot == SwaCheckpointSaveSlot::Slot1) {
            impl_->save_swa_checkpoint(1, pos);
        }
    }
    if (!keep_going) {
        if (cache_prefix_override != nullptr) {
            impl_->cached_prompt = *cache_prefix_override;
            impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
            impl_->note_solo_slot_cached();
        } else if (pos0_override < 0) {
            impl_->cached_prompt = prompt_ids;
            impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
            impl_->note_solo_slot_cached();
        } else {
            impl_->release_solo_paged_slot0();
            impl_->clear_swa_checkpoints();
            impl_->cached_prompt.clear();
            impl_->target_swa_oldest = 0;
            impl_->draft_kv_oldest = 0;
            impl_->draft_kv_valid_from = 0;
            impl_->kv_valid_end = 0;
        }
        stats.generated_tokens = static_cast<int>(generated.size());
        stats.wall_s = now_sec() - t_start;
        inv_guard.disarm();
        return generated;
    }

    const double t_dec_start = now_sec();
    if (impl_->prof_ops && impl_->model.num_gpus == 1) {
        for (auto& s : impl_->op_stats) s = {};
        for (auto& s : impl_->qtype_stats) s = {};
        impl_->prof_op_t_filter = use_dflash ? std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size) : 1;
        impl_->prof_ops_active = true;
    }
    double prof_draft_s = 0.0, prof_target_s = 0.0, prof_taps_s = 0.0;

    // Decoupled Suffix Lookahead: runs cleanly standalone (NO DFlash-2 required) AND chained ahead of DFlash-2!
    const bool suffix_active = impl_->use_suffix && !want_lp && (opts.temperature <= 0.0f || impl_->use_ze_spec);
    if (suffix_active) {
        const auto& suf_seed = (penalty_prompt_override != nullptr && !penalty_prompt_override->empty())
                                   ? *penalty_prompt_override
                                   : prompt_ids;
        impl_->suffix.reset(suf_seed, tok);
    }

    auto emit_one_width1 = [&](bool capture_taps) -> bool {
        impl_->ensure_kv_mapped(pos + 1);
        impl_->forward_target(&tok, 1, pos,
                              greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw,
                              capture_taps);
        if (capture_taps) impl_->ingest_draft_taps(1, pos);
        else if (has_dflash) {
            impl_->draft_kv_valid_from = std::max(impl_->draft_kv_valid_from, static_cast<int64_t>(pos) + 1);
        }
        int32_t next_tok = 0;
        if (greedy_fast) {
            next_tok = impl_->read_argmax_one();
        } else {
            if (want_lp) impl_->fetch_raw_logits_host(0);
            if (pen_on) impl_->apply_penalties_gpu(0, 1, pen_hist, nullptr, opts);
            if (impl_->use_ze_spec && opts.temperature > 0.0f) {
                const int td = impl_->tail_device();
                auto& w = impl_->ws[td];
                GLIMMER_CUDA_CHECK(cudaSetDevice(td));
                const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
                kernels::k_verify_exp_race<<<1, 256, 0, w.stream>>>(
                    w.logits, nullptr, w.argmax_ids, nullptr,
                    cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                    ze_seed, static_cast<uint64_t>(pos));
                next_tok = impl_->read_argmax_one();
            } else {
                next_tok = impl_->next_token(0, opts, rng);
            }
            if (want_lp) impl_->format_lp_line_from_host_logits(next_tok, opts);
        }
        ++pos;
        tok = next_tok;
        generated.push_back(tok);
        if (pen_on) pen_hist.push_back(tok);
        if (suffix_active) impl_->suffix.commit(1, &tok, -1);
        ++stats.rounds;
        if (on_delta && !on_delta({tok})) return false;
        return true;
    };

    const int max_wide_w = (greedy_fast && impl_->use_bitplane_head && cfg.logit_scale > 0.0f)
                               ? Impl::kMaxSoloVerify
                               : std::min(Impl::kMaxSoloVerify, impl_->max_logit_rows);

    if (use_dflash) {
        const int df_verify_w = std::min(impl_->draft_offer_k + 1, impl_->model.df_cfg.block_size);
        const bool tree_kv_ok =
            (fatc::available(impl_->ws[0].sm_major, impl_->ws[0].sm_minor) &&
             fatc::supports_kv_fmt(static_cast<int>(impl_->global_kv_fmt)) &&
             fatc::supports_kv_fmt(static_cast<int>(impl_->swa_kv_fmt))) ||
            (impl_->ws[0].volta_split70_ok &&
             (impl_->global_kv_mode == KvMode::Fp16 || impl_->global_kv_mode == KvMode::Q8_0) &&
             (impl_->swa_kv_mode == KvMode::Fp16 || impl_->swa_kv_mode == KvMode::Q8_0));
        const bool use_tree_mode =
            (impl_->df2_selector == Df2SelectorMode::Tree) &&
            (greedy_fast || impl_->use_ze_spec) &&
            !impl_->has_cpu_ffn && !impl_->model.selector_on_host &&
            impl_->model.num_gpus == 1 && !impl_->paged_batch_active &&
            (tree_kv_ok || (impl_->global_kv_mode == KvMode::Fp16 && impl_->swa_kv_mode == KvMode::Fp16));
        const bool hybrid_linear_fallback =
            (impl_->df2_selector == Df2SelectorMode::Tree) && !use_tree_mode;
        const bool adapt_linear =
            impl_->df2_adaptive && !use_tree_mode &&
            (hybrid_linear_fallback ||
             impl_->df2_selector == Df2SelectorMode::Bellman ||
             impl_->df2_selector == Df2SelectorMode::Viterbi);
        const bool tree_kv_ok_any =
            tree_kv_ok || (impl_->global_kv_mode == KvMode::Fp16 && impl_->swa_kv_mode == KvMode::Fp16);
        const bool adapt_any = adapt_linear || (use_tree_mode && impl_->df2_adaptive);
        const bool can_cond_loop =
            condloop::available() && condloop::device_supported(0) && greedy_fast && !impl_->has_cpu_ffn &&
            (impl_->df2_selector != Df2SelectorMode::Tree || tree_kv_ok_any) &&
            !impl_->model.selector_on_host && impl_->can_gpu_embed() && impl_->model.num_gpus == 1 &&
            !impl_->paged_batch_active && !impl_->kv_headmajor_fp16 && df_verify_w == condloop::kBlockSize &&
            !prof && !impl_->prof_ops_active &&
            condloop::draft_ring_cap_valid(impl_->draft_kv_ring_cap, impl_->draft_sw_win, impl_->max_ctx);
        int suffix_miss_streak = 0;
        // Online adaptive power-of-2 width state (strictly W in {4, 8, 16} for CUDA graphs).
        float ema_ms_lin[3] = {23.8f, 24.8f, 26.8f}; // W=4, 8, 16
        float ema_ms_tree[2] = {24.8f, 26.8f};       // W=8, 16
        float calib_gamma = 1.0f;
        int w16_streak = 0;
        int prof_tree_rounds = 0;
        double prof_tree_w_sum = 0.0;
        double prof_tree_depth_sum = 0.0;
        double prof_tree_compact_s = 0.0;

        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            // Clean width-1 tail when fewer than df_verify_w slots remain before max_ctx (or 1 token left).
            if (rem_ctx < df_verify_w || rem_gen <= 1) {
                if (!emit_one_width1(/*capture_taps=*/true)) break;
                continue;
            }

            const double t0 = prof ? now_sec() : 0.0;
            std::vector<int32_t> draft_ids;
            bool from_suffix = false;
            SuffixPeekResult sp{};
            const int max_allowed_width = std::min(rem_ctx, max_wide_w);
            if (suffix_active && max_allowed_width >= 2) {
                sp = impl_->suffix.peek_with_shadow(tok, std::min(64, max_allowed_width));
                if (sp.source >= SuffixDrafter::kSourceJsonShadow && sp.draft_len > 0) {
                    ++impl_->dispatch_cnt.shadow_hits;
                }
            }
            const bool shadow_high_conf =
                (sp.source >= SuffixDrafter::kSourceJsonShadow && sp.matched_ctx_len >= 6 && sp.draft_len >= 16);
            const bool allow_w64 = impl_->suffix_strict
                                       ? (sp.can_wide64() && (sp.from_cursor || sp.matched_ctx_len >= 10 || shadow_high_conf))
                                       : sp.can_wide64();
            const bool allow_w32 = impl_->suffix_strict
                                       ? (sp.can_wide32() && (sp.from_cursor || sp.matched_ctx_len >= 8 || shadow_high_conf))
                                       : sp.can_wide32();
            const bool allow_w24 = impl_->suffix_strict
                                       ? (sp.can_wide24() && (sp.from_cursor || sp.matched_ctx_len >= 8 || shadow_high_conf))
                                       : sp.can_wide24();
            if (allow_w64 && rem_gen >= 24 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {
                // Wide-64 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).
                draft_ids.resize(64u);
                draft_ids[0] = tok;
                const int copy_n = std::min(63, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 63; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (allow_w32 && rem_gen >= 12 && pos + 32 <= impl_->max_ctx && max_allowed_width >= 32) {
                // Wide-32 linear suffix fast path (skips DFlash-2 draft; syncs DFlash-2 taps after verify).
                draft_ids.resize(32u);
                draft_ids[0] = tok;
                const int copy_n = std::min(31, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 31; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (allow_w24 && rem_gen >= 10 && pos + 24 <= impl_->max_ctx && max_allowed_width >= 24) {
                // E9: Wide-24 lossless suffix verify burst alongside DFlash-2 for 14..23 token copy matches.
                draft_ids.resize(24u);
                draft_ids[0] = tok;
                const int copy_n = std::min(23, sp.draft_len);
                for (int i = 0; i < copy_n; ++i) {
                    draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                }
                const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
                for (int i = copy_n; i < 23; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.has_draft()) {
                const int w_suf = SuffixDrafter::adaptive_width(
                    1 + sp.draft_len, std::min(rem_ctx, impl_->model.df_cfg.block_size));
                const bool high_conf = impl_->suffix_strict
                                           ? ((sp.from_cursor && sp.draft_len >= 12) || shadow_high_conf)
                                           : (sp.from_cursor || sp.matched_ctx_len >= 4 || (sp.from_gen && sp.draft_len >= 7));
                if (w_suf >= 4 && high_conf) {
                    draft_ids.resize(static_cast<size_t>(w_suf));
                    draft_ids[0] = tok;
                    for (int i = 1; i < w_suf; ++i) {
                        draft_ids[static_cast<size_t>(i)] = sp.draft_tokens[static_cast<size_t>(i - 1)];
                    }
                    from_suffix = true;
                    ++stats.suffix_rounds;
                }
            }

            // CUDA 12.4+/13.0 Conditional Graph Speculative Loop: when SuffixDrafter has no high-confidence hit,
            // launch the device-side While loop directly (zero per-round host launch overhead!) in adaptive bursts
            // so SuffixDrafter still catches emergent generated repetition every 4..12 rounds.
            if (!from_suffix && can_cond_loop && (!adapt_any || w16_streak >= 2) && rem_gen >= 16 &&
                (impl_->cond_loop.ready() ||
                 (impl_->graph_draft_state >= 1 &&
                  (use_tree_mode
                       ? (impl_->graph_greedy_tree_taps_state[width_to_graph_idx(condloop::kBlockSize)] >= 1)
                       : (impl_->graph_greedy_taps_state[width_to_graph_idx(condloop::kBlockSize)] >= 1))))) {
                if (!impl_->cond_loop_tried) {
                    impl_->cond_loop_tried = true;
                    const bool cond_tree = use_tree_mode;
                    auto& tw = impl_->ws[0];
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    kernels::k_set_int<<<1, 1, 0, tw.stream>>>(tw.d_pos, pos);
                    if (cond_tree) {
                        GLIMMER_CUDA_CHECK(cudaMemsetAsync(tw.df_tree_compact, 0, sizeof(TreeCompactIndices), tw.stream));
                        GLIMMER_CUDA_CHECK(cudaMemsetAsync(tw.df_compact_pos0, 0, sizeof(int32_t), tw.stream));
                    }
                    impl_->ingest_draft_taps_body(condloop::kBlockSize);
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(tw.stream));

                    condloop::CondLoopCaptureBindings cb{};
                    cb.device = 0;
                    cb.d_pos = tw.d_pos;
                    cb.d_tap_pos = tw.d_pos;
                    cb.d_df_kv_len = tw.df_d_kv_len;
                    cb.d_anchor_id = tw.df_anchor;
                    cb.d_df_ids = tw.df_ids;
                    cb.d_tok_ids = tw.d_tok_ids;
                    cb.d_argmax_ids = tw.argmax_ids;
                    cb.draft_kv_ring_cap = impl_->draft_kv_ring_cap;
                    cb.draft_sw_win = impl_->draft_sw_win;
                    cb.max_ctx = impl_->max_ctx;
                    cb.d_tree_parent = cond_tree ? tw.df_tree_parent : nullptr;
                    cb.d_tree_compact = cond_tree ? tw.df_tree_compact : nullptr;
                    cb.d_compact_pos0 = cond_tree ? tw.df_compact_pos0 : nullptr;

                    auto emit_draft = [&]() {
                        impl_->draft_propose_body_gpu(tw, /*gpu_anchor_emb=*/true, /*gpu_sel_in_graph=*/true);
                    };
                    auto emit_verify = [&]() {
                        struct TreeFlagGuard {
                            bool& flag;
                            bool prev;
                            TreeFlagGuard(bool& f, bool v) : flag(f), prev(f) { flag = v; }
                            ~TreeFlagGuard() { flag = prev; }
                        } g(impl_->active_tree_verify, cond_tree);
                        impl_->target_verify16_body_gpu();
                    };
                    auto emit_post_verify = cond_tree
                        ? std::function<void()>([&]() { impl_->compact_tree_state_dev(); })
                        : std::function<void()>{};
                    auto emit_tap_ingest = [&]() {
                        impl_->ingest_draft_taps_body(condloop::kBlockSize);
                    };

                    const bool prev_pdl = strata::glimmer::pdl::is_enabled();
                    bool used_pdl = prev_pdl;
                    std::string cerr;
                    bool ok = impl_->cond_loop.build_from_capture(
                        cb, tw.stream, emit_draft, emit_verify, emit_tap_ingest, &cerr,
                        condloop::kDefaultOutputCapacity, emit_post_verify);
                    if (!ok && prev_pdl) {
                        strata::glimmer::pdl::set_enabled(false);
                        std::string cerr2;
                        ok = impl_->cond_loop.build_from_capture(
                            cb, tw.stream, emit_draft, emit_verify, emit_tap_ingest, &cerr2,
                            condloop::kDefaultOutputCapacity, emit_post_verify);
                        strata::glimmer::pdl::set_enabled(prev_pdl);
                        if (ok) {
                            used_pdl = false;
                        } else {
                            cerr += " | retry(pdl=0): " + cerr2;
                        }
                    }
                    if (ok) {
                        std::fprintf(stderr, "[glimmer] cond_loop ready (pdl=%d, tree=%d)\n", used_pdl ? 1 : 0, cond_tree ? 1 : 0);
                    } else {
                        std::fprintf(stderr, "[glimmer] cond_loop build skipped: %s\n", cerr.c_str());
                    }
                }
                if (impl_->cond_loop.ready()) {
                    impl_->ensure_kv_mapped(std::min(impl_->max_ctx, pos + rem_gen + condloop::kBlockSize));
                    condloop::CondLoopState cs{};
                    cs.pos = pos;
                    cs.df_pos = pos;
                    cs.anchor_id = tok;
                    cs.remaining = rem_gen;
                    cs.eos_id = cfg.eos_id;
                    cs.eot_id = cfg.eot_id;
                    cs.max_ctx = impl_->max_ctx;
                    cs.kv_mapped_limit = impl_->elastic ? impl_->kv_mapped_tokens : impl_->max_ctx;
                    cs.sw_win = impl_->draft_sw_win;
                    cs.min_remaining_round = 2;
                    cs.max_rounds = adapt_any ? 4 : (suffix_active ? ((suffix_miss_streak >= 2) ? 12 : 4) : 0);
                    bool user_cancelled = false;
                    std::vector<int32_t> burst_toks;
                    if (suffix_active) burst_toks.reserve(192u);
                    std::string rerr;
                    const bool ran = impl_->cond_loop.run(
                        cs, impl_->ws[0].stream,
                        [&](int32_t t) -> bool {
                            generated.push_back(t);
                            if (suffix_active) burst_toks.push_back(t);
                            tok = t;
                            if (on_delta && !on_delta({t})) {
                                user_cancelled = true;
                                return false;
                            }
                            return true;
                        },
                        [&]() -> bool { return user_cancelled; },
                        &rerr);
                    if (ran && cs.produced > 0) {
                        ++impl_->dispatch_cnt.cond_bursts;
                        if (impl_->df2_selector == Df2SelectorMode::Tree) {
                            impl_->dispatch_cnt.tree_rounds += static_cast<uint64_t>(cs.rounds);
                        }
                        impl_->note_target_kv_write(pos, cs.pos - pos + condloop::kBlockSize);
                        impl_->note_draft_kv_write(pos, cs.df_pos - pos + condloop::kBlockSize);
                        pos = cs.pos;
                        stats.rounds += cs.rounds;
                        stats.drafts_accepted += cs.accepted_total;
                        stats.drafts_offered += cs.offered_total;
                        if (suffix_active && !burst_toks.empty()) {
                            impl_->suffix.commit(static_cast<int>(burst_toks.size()), burst_toks.data(), -1);
                            impl_->suffix.tick_dflash_round();
                            ++suffix_miss_streak;
                        }
                        if (adapt_any && cs.rounds > 0) {
                            const float avg_acc = static_cast<float>(cs.accepted_total) / static_cast<float>(cs.rounds);
                            if (avg_acc < 2.2f) w16_streak = 0;
                        }
                        if (user_cancelled || cs.stopped) break;
                        continue;
                    }
                }
            }
            const double t_rnd_wall = (!from_suffix && (adapt_linear || (use_tree_mode && impl_->df2_adaptive))) ? now_sec() : 0.0;
            bool run_tree_this_round = false;
            int adapt_wi = -1;
            float adapt_pred_acc = 0.0f;
            if (!from_suffix) {
                draft_ids = impl_->draft_propose(tok, pos, hybrid_linear_fallback);
                if (use_tree_mode) {
                    run_tree_this_round = true;
                    int tree_w = std::min(df_verify_w, Impl::kMaxDraft);
                    if (impl_->df2_adaptive) {
                        const float* tp = impl_->h_tree_prob.get();
                        float ea8 = 0.0f, ea16 = 0.0f;
                        for (int i = 1; i < 8; ++i) ea8 += std::pow(std::max(0.0f, tp[i]), calib_gamma);
                        ea16 = ea8;
                        for (int i = 8; i < 16; ++i) ea16 += std::pow(std::max(0.0f, tp[i]), calib_gamma);
                        const float sc8 = (1.0f + ea8) / ema_ms_tree[0];
                        const float sc16 = (1.0f + ea16) / ema_ms_tree[1];
                        if (sc8 >= sc16) {
                            tree_w = 8; adapt_wi = 0; adapt_pred_acc = ea8; w16_streak = 0;
                        } else {
                            tree_w = 16; adapt_wi = 1; adapt_pred_acc = ea16; ++w16_streak;
                        }
                    } else if (tree_w > 8) {
                        tree_w = 16;
                    } else if (tree_w > 4) {
                        tree_w = 8;
                    }
                    if (static_cast<int>(draft_ids.size()) > tree_w) {
                        draft_ids.resize(static_cast<size_t>(tree_w));
                    }
                } else if (adapt_linear) {
                    const float* spv = impl_->h_df_surv.get();
                    constexpr int kCandW[3] = {4, 8, 16};
                    float best_score = -1.0f;
                    int best_i = 2;
                    float best_ea = 0.0f;
                    for (int wi = 0; wi < 3; ++wi) {
                        float ea = 0.0f;
                        for (int k = 1; k < kCandW[wi]; ++k) {
                            ea += std::pow(std::max(0.0f, spv[k]), calib_gamma);
                        }
                        const float sc = (1.0f + ea) / ema_ms_lin[wi];
                        if (sc > best_score) {
                            best_score = sc;
                            best_i = wi;
                            best_ea = ea;
                        }
                    }
                    adapt_wi = best_i;
                    adapt_pred_acc = best_ea;
                    const int w_pick = kCandW[best_i];
                    if (w_pick == 16) ++w16_streak;
                    else w16_streak = 0;
                    if (static_cast<int>(draft_ids.size()) > w_pick) {
                        draft_ids.resize(static_cast<size_t>(w_pick));
                    }
                } else if (static_cast<int>(draft_ids.size()) > df_verify_w) {
                    draft_ids.resize(static_cast<size_t>(df_verify_w));
                }
            }
            const int W = static_cast<int>(draft_ids.size());
            const double t1 = prof ? now_sec() : 0.0;

            impl_->ensure_kv_mapped(pos + W);
            int accepted = 0;
            std::vector<int32_t> verified;
            TreeCompactIndices tree_idx{};
            if (run_tree_this_round) {
                ++impl_->dispatch_cnt.tree_rounds;
                if (greedy_fast) {
                    impl_->forward_target_tree(draft_ids.data(), W, pos, LogitMode::AllGreedyArgmax);
                    const std::vector<int32_t> t_arg = impl_->read_argmax_ids(W);
                    verified.resize(static_cast<size_t>(W));
                    accepted = verify_tree_greedy(
                        draft_ids.data(), impl_->h_tree_parent.get(), t_arg.data(), W,
                        verified.data(), tree_idx);
                } else if (opts.temperature > 0.0f && !pen_on) {
                    impl_->forward_target_tree(draft_ids.data(), W, pos, LogitMode::AllRaw);
                    auto& tw = impl_->ws[0];
                    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                    const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
                    const uint64_t r_seed = impl_->use_ze_spec ? ze_seed : rng();
                    kernels::k_verify_exp_race<<<static_cast<unsigned>(W), 256, 0, tw.stream>>>(
                        tw.logits, nullptr, tw.argmax_ids, nullptr,
                        cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                        r_seed, static_cast<uint64_t>(pos), tw.df_tree_depth);
                    const std::vector<int32_t> t_arg = impl_->read_argmax_ids(W);
                    verified.resize(static_cast<size_t>(W));
                    accepted = verify_tree_greedy(
                        draft_ids.data(), impl_->h_tree_parent.get(), t_arg.data(), W,
                        verified.data(), tree_idx);
                } else {
                    impl_->forward_target_tree(draft_ids.data(), W, pos, LogitMode::AllRaw);
                    auto& tw = impl_->ws[0];
                    std::vector<int32_t> path_pen_hist;
                    if (pen_on) path_pen_hist = pen_hist;
                    int cur = 0;
                    accepted = 0;
                    tree_idx.src[0] = 0;
                    verified.clear();
                    verified.reserve(static_cast<size_t>(W));
                    while (true) {
                        if (pen_on) {
                            impl_->apply_penalties_gpu(cur, 1, path_pen_hist, nullptr, opts);
                        }
                        int32_t y = 0;
                        if (opts.temperature > 0.0f) {
                            GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                            const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
                            const uint64_t r_seed = impl_->use_ze_spec ? ze_seed : rng();
                            const uint64_t abs_p = static_cast<uint64_t>(pos + impl_->h_tree_depth.get()[cur]);
                            kernels::k_verify_exp_race<<<1, 256, 0, tw.stream>>>(
                                tw.logits + static_cast<size_t>(cur) * static_cast<size_t>(cfg.vocab_size),
                                nullptr, tw.argmax_ids, nullptr,
                                cfg.vocab_size, inv_temp, opts.top_k, opts.top_p, opts.min_p,
                                r_seed, abs_p);
                            y = impl_->read_argmax_one();
                        } else {
                            y = impl_->next_token(cur, opts, rng);
                        }
                        verified.push_back(y);
                        int match = -1;
                        for (int v = cur + 1; v < W; ++v) {
                            if (impl_->h_tree_parent.get()[v] == cur && draft_ids[static_cast<size_t>(v)] == y) {
                                match = v;
                                break;
                            }
                        }
                        if (match < 0) break;
                        ++accepted;
                        tree_idx.src[accepted] = static_cast<int8_t>(match);
                        if (pen_on) path_pen_hist.push_back(y);
                        cur = match;
                    }
                    tree_idx.commit_n = accepted + 1;
                }
                if (prof) {
                    ++prof_tree_rounds;
                    prof_tree_w_sum += static_cast<double>(W);
                    int mx_d = 0;
                    for (int i = 0; i < W; ++i) {
                        if (impl_->h_tree_parent.get()[i] != -2 && impl_->h_tree_depth.get()[i] > mx_d) {
                            mx_d = impl_->h_tree_depth.get()[i];
                        }
                    }
                    prof_tree_depth_sum += static_cast<double>(mx_d);
                }
            } else {
                impl_->forward_target(draft_ids.data(), W, pos,
                                      greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                      /*capture_taps=*/true);
                if (greedy_fast) {
                    verified = impl_->read_argmax_ids(W);
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                        ++accepted;
                    }
                } else {
                    if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                    if (opts.temperature <= 0.0f) {
                        verified = impl_->verify_tokens_greedy(W);
                        while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                            ++accepted;
                        }
                    } else if (impl_->use_ze_spec) {
                        verified = impl_->verify_tokens_ze(W, draft_ids.data(), opts, ze_seed, static_cast<uint64_t>(pos), accepted);
                    } else {
                        verified = impl_->verify_tokens_leviathan(W, opts, rng, static_cast<uint32_t>(stats.rounds), accepted);
                    }
                }
            }
            if (from_suffix) stats.suffix_accepted += accepted;

            // Optional Phase 1 lattice oracle diagnostic hook (zero overhead when unset).
            if (!from_suffix && W == Impl::kMaxDraft && greedy_fast) {
                static const char* const s_dump_path = std::getenv("GLIMMER_DF2_DUMP_LATTICE");
                static const char* const s_dump_cat = std::getenv("GLIMMER_DF2_DUMP_CAT");
                static int s_dump_count = 0;
                if (s_dump_path && s_dump_path[0] != '\0' && s_dump_count < 160 &&
                    static_cast<int>(verified.size()) >= 15) {
                    auto& dw = impl_->ws[impl_->model.draft_device];
                    const auto& dc = impl_->model.df_cfg;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(impl_->model.draft_device));
                    float* d_dump_sc = nullptr;
                    GLIMMER_CUDA_CHECK(cudaMalloc(&d_dump_sc, 15u * 256u * sizeof(float)));
                    kernels::k_dflash_pairs<<<dim3(32, 15), 256, 0, dw.stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(impl_->model.df_sel_pred.d_ptr),
                        reinterpret_cast<const __nv_bfloat16*>(impl_->model.df_sel_succ.d_ptr),
                        dw.df_cands, dw.df_gate, d_dump_sc, tok, dc.selector_rank);
                    std::vector<kernels::DraftCand> h_c(15u * 16u);
                    std::vector<float> h_sc(15u * 256u);
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_c.data(), dw.df_cands, 15u * 16u * sizeof(kernels::DraftCand),
                                                       cudaMemcpyDeviceToHost, dw.stream));
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_sc.data(), d_dump_sc, 15u * 256u * sizeof(float),
                                                       cudaMemcpyDeviceToHost, dw.stream));
                    GLIMMER_CUDA_CHECK(cudaStreamSynchronize(dw.stream));
                    GLIMMER_CUDA_CHECK(cudaFree(d_dump_sc));
                    if (FILE* df = std::fopen(s_dump_path, "ab")) {
                        std::fprintf(df, "{\"cat\":\"%s\",\"anchor\":%d,\"verified\":[",
                                     (s_dump_cat && s_dump_cat[0]) ? s_dump_cat : "all", tok);
                        for (int i = 0; i < 16; ++i) {
                            std::fprintf(df, "%s%d", i ? "," : "", verified[static_cast<size_t>(i)]);
                        }
                        std::fprintf(df, "],\"cands\":[");
                        for (int r = 0; r < 15; ++r) {
                            std::fprintf(df, "%s[", r ? "," : "");
                            for (int c = 0; c < 16; ++c) {
                                const auto& cd = h_c[static_cast<size_t>(r * 16 + c)];
                                const float sv = std::isfinite(cd.score) ? cd.score : -1e9f;
                                std::fprintf(df, "%s[%d,%.6f]", c ? "," : "", cd.id, sv);
                            }
                            std::fprintf(df, "]");
                        }
                        std::fprintf(df, "],\"scores0\":[");
                        for (int c = 0; c < 16; ++c) {
                            const float sv = std::isfinite(h_sc[static_cast<size_t>(c)]) ? h_sc[static_cast<size_t>(c)] : -1e9f;
                            std::fprintf(df, "%s%.6f", c ? "," : "", sv);
                        }
                        std::fprintf(df, "],\"scores_pair\":[");
                        for (int r = 1; r < 15; ++r) {
                            std::fprintf(df, "%s[", (r > 1) ? "," : "");
                            for (int p = 0; p < 16; ++p) {
                                std::fprintf(df, "%s[", p ? "," : "");
                                for (int c = 0; c < 16; ++c) {
                                    const float sv = h_sc[static_cast<size_t>(r * 256 + p * 16 + c)];
                                    const float fv = std::isfinite(sv) ? sv : -1e9f;
                                    std::fprintf(df, "%s%.6f", c ? "," : "", fv);
                                }
                                std::fprintf(df, "]");
                            }
                            std::fprintf(df, "]");
                        }
                        std::fprintf(df, "]}\n");
                        std::fclose(df);
                        ++s_dump_count;
                    }
                }
            }

            const double t2 = prof ? now_sec() : 0.0;
            const int commit_n = accepted + 1;
            if (run_tree_this_round) {
                impl_->compact_tree_state(pos, tree_idx);
                if (prof) {
                    cudaSetDevice(0);
                    cudaStreamSynchronize(impl_->ws[0].stream);
                    prof_tree_compact_s += (now_sec() - t2);
                }
                impl_->ingest_draft_taps(commit_n, pos);
            } else if (W == Impl::kMaxDraft && commit_n <= Impl::kMaxDraft &&
                impl_->model.num_gpus == 1 && !impl_->prof_ops_active && !impl_->has_cpu_ffn &&
                ada_sm89::is_ada_sm89(impl_->ws[0].sm_major, impl_->ws[0].sm_minor) &&
                condloop::draft_ring_cap_valid(impl_->draft_kv_ring_cap, impl_->draft_sw_win, impl_->max_ctx)) {
                impl_->ingest_draft_taps_16_graph(pos);
            } else {
                impl_->ingest_draft_taps(commit_n, pos);
            }
            if (t_rnd_wall > 0.0 && adapt_wi >= 0) {
                const float r_ms = std::clamp(static_cast<float>((now_sec() - t_rnd_wall) * 1000.0), 5.0f, 500.0f);
                if (run_tree_this_round) {
                    ema_ms_tree[adapt_wi] = 0.85f * ema_ms_tree[adapt_wi] + 0.15f * r_ms;
                } else {
                    ema_ms_lin[adapt_wi] = 0.85f * ema_ms_lin[adapt_wi] + 0.15f * r_ms;
                }
                calib_gamma = std::clamp(calib_gamma + 0.02f * (adapt_pred_acc - static_cast<float>(accepted)), 0.5f, 2.0f);
            }
            if (prof) {
                cudaSetDevice(impl_->model.draft_device);
                cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
                const double t3 = now_sec();
                prof_draft_s += (t1 - t0);
                prof_target_s += (t2 - t1);
                prof_taps_s += (t3 - t2);
            }
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = run_tree_this_round
                                      ? verified[static_cast<size_t>(i)]
                                      : ((i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                        : verified[static_cast<size_t>(accepted)]);
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            if (suffix_active && !step_tokens.empty()) {
                const int next_cur = (from_suffix && accepted >= 1 && sp.tentative_cursor >= 0)
                                         ? (sp.tentative_cursor + commit_n)
                                         : -1;
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur,
                                     from_suffix ? sp.source : SuffixDrafter::kSourceRawSam);
                if (from_suffix) {
                    impl_->suffix.note_suffix_outcome(accepted);
                    if (accepted >= 1) suffix_miss_streak = 0;
                    else ++suffix_miss_streak;
                } else {
                    impl_->suffix.tick_dflash_round();
                    ++suffix_miss_streak;
                }
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
        if (prof && prof_tree_rounds > 0) {
            std::fprintf(stderr, "[PROFILE] tree_rounds=%d tree_avg_w=%.2f tree_avg_depth=%.2f avg_compact=%.2fms\n",
                         prof_tree_rounds,
                         prof_tree_w_sum / static_cast<double>(prof_tree_rounds),
                         prof_tree_depth_sum / static_cast<double>(prof_tree_rounds),
                         1000.0 * prof_tree_compact_s / static_cast<double>(prof_tree_rounds));
        }
    } else if (suffix_active) {
        // Standalone Adaptive Suffix Lookahead (W in {1, 2, 4, 8, 16, 32, 64}, ZERO DFlash-2 required!).
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            const int max_allowed_width = std::min(rem_ctx, max_wide_w);
            SuffixPeekResult sp{};
            if (max_allowed_width >= 2 && rem_gen >= 2) {
                sp = impl_->suffix.peek_with_shadow(tok, std::min(64, max_allowed_width));
            }
            int W = 0;
            if (sp.can_wide64() && rem_gen >= 24 && pos + 64 <= impl_->max_ctx && max_allowed_width >= 64) {
                W = 64;
            } else if (sp.can_wide32() && rem_gen >= 12 && pos + 32 <= impl_->max_ctx && max_allowed_width >= 32) {
                W = 32;
            } else if (sp.can_wide24() && rem_gen >= 10 && pos + 24 <= impl_->max_ctx && max_allowed_width >= 24) {
                W = 24;
            } else if (sp.has_draft()) {
                W = SuffixDrafter::adaptive_width(1 + sp.draft_len, std::min(max_allowed_width, 16));
            }
            if (W < 2) {
                impl_->suffix.tick_dflash_round();
                if (!emit_one_width1(/*capture_taps=*/false)) break;
                continue;
            }

            std::vector<int32_t> draft_ids(static_cast<size_t>(W));
            draft_ids[0] = tok;
            const int copy_n = std::min(W - 1, sp.draft_len);
            for (int i = 0; i < copy_n; ++i) {
                draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
            }
            const int32_t pad_tok = sp.draft_tokens[static_cast<size_t>(copy_n - 1)];
            for (int i = copy_n; i < W - 1; ++i) draft_ids[static_cast<size_t>(1 + i)] = pad_tok;

            ++stats.suffix_rounds;
            impl_->ensure_kv_mapped(pos + W);
            impl_->forward_target(draft_ids.data(), W, pos,
                                  greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                  /*capture_taps=*/false);

            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy_fast) {
                verified = impl_->read_argmax_ids(W);
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                if (pen_on) impl_->apply_penalties_gpu(0, W, pen_hist, draft_ids.data(), opts);
                if (opts.temperature <= 0.0f) {
                    verified = impl_->verify_tokens_greedy(W);
                    while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                        ++accepted;
                    }
                } else {
                    verified = impl_->verify_tokens_ze(W, draft_ids.data(), opts, ze_seed, static_cast<uint64_t>(pos), accepted);
                }
            }

            stats.suffix_accepted += accepted;
            const int commit_n = accepted + 1;
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_accepted = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_accepted;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_accepted;
            const int next_cur = (accepted >= 1 && sp.tentative_cursor >= 0)
                                     ? (sp.tentative_cursor + commit_n)
                                     : -1;
            if (!step_tokens.empty()) {
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur, sp.source);
                impl_->suffix.note_suffix_outcome(accepted);
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else {
        // Plain autoregressive T=1 decode (with fused logits epilogue + CUDA Graph).
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            if (!emit_one_width1(/*capture_taps=*/false)) break;
        }
    }

    const double t_end = now_sec();
    const bool did_prof_ops = impl_->prof_ops_active;
    impl_->prof_ops_active = false;
    stats.decode_s = t_end - t_dec_start;
    stats.wall_s = t_end - t_start;
    stats.generated_tokens = static_cast<int>(generated.size());
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? static_cast<double>(stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;

    if (did_prof_ops && stats.rounds > 1) {
        const double r = static_cast<double>(stats.rounds - 1);
        static const char* kCatNames[8] = {"qkvg", "attn", "wo", "ffn_gu", "ffn_dn", "lm_head", "misc", "draft"};
        double sum_ms = 0.0;
        std::fprintf(stderr, "[PROF_OPS] T=%d rounds=%.0f lm_head_qt=%d\n",
                     impl_->prof_op_t_filter, r, impl_->model.output_weight.qtype);
        for (int i = 0; i < 6; ++i) {
            const auto& s = impl_->op_stats[i];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            sum_ms += ms_r;
            std::fprintf(stderr, "[PROF_OPS]   cat=%-8s calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         kCatNames[i], s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
        std::fprintf(stderr, "[PROF_OPS]   total_accounted=%.3f ms/r\n", sum_ms);
        for (int qt = 0; qt < 64; ++qt) {
            const auto& s = impl_->qtype_stats[qt];
            if (s.calls == 0) continue;
            const double ms_r = s.ms / r;
            const double gb_r = s.bytes / (r * 1e9);
            const double gbps = (ms_r > 0.0) ? (gb_r / (ms_r * 1e-3)) : 0.0;
            std::fprintf(stderr, "[PROF_OPS]   qt=%-2d calls=%.0f ms/r=%.3f MB/r=%.1f GB/s=%.1f\n",
                         qt, s.calls / r, ms_r, gb_r * 1000.0, gbps);
        }
    }

    if (prof && stats.rounds > 1) {
        const int r = stats.rounds - 1;
        std::fprintf(stderr, "[PROFILE] rounds=%d avg_draft=%.2fms avg_target=%.2fms avg_taps=%.2fms\n",
                     r, prof_draft_s * 1000.0 / r, prof_target_s * 1000.0 / r, prof_taps_s * 1000.0 / r);
        if (suffix_active) {
            std::fprintf(stderr, "[PROFILE] suffix_rounds=%d/%d suffix_accepted=%d avg_suffix_acc=%.2f\n",
                         stats.suffix_rounds, r, stats.suffix_accepted,
                         stats.suffix_rounds > 0 ? static_cast<double>(stats.suffix_accepted) / stats.suffix_rounds : 0.0);
        }
    }

    if (cache_prefix_override != nullptr) {
        impl_->cached_prompt = *cache_prefix_override;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
        impl_->note_solo_slot_cached();
    } else if (pos0_override < 0) {
        impl_->cached_prompt = prompt_ids;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
        impl_->note_solo_slot_cached();
    } else {
        impl_->release_solo_paged_slot0();
        impl_->clear_swa_checkpoints();
        impl_->cached_prompt.clear();
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    }
    inv_guard.disarm();
    return generated;
}

bool GlimmerEngine::batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                                const SampleOptions& opts, int32_t& out_first_token,
                                bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                                std::string& out_err,
                                const std::function<void(int done, int total)>& on_prefill_chunk) {
    return impl_->batch_admit_impl(slot, prompt_ids, max_tokens, opts,
                                   out_first_token, out_done, out_prompt_ms, out_reused_tokens,
                                   out_err, on_prefill_chunk, true, &read_hook);
}

bool GlimmerEngine::batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                                const SampleOptions& opts, int32_t& out_first_token, bool& out_done, double& out_prompt_ms,
                                int& out_reused_tokens, std::string& out_err,
                                const std::function<void(int done, int total)>& on_prefill_chunk, bool reuse_prefix) {
    return impl_->batch_admit_impl(slot, prompt_ids, max_tokens, opts, out_first_token, out_done, out_prompt_ms,
                                   out_reused_tokens, out_err, on_prefill_chunk, reuse_prefix, &read_hook);
}

bool GlimmerEngine::batch_step(std::vector<BatchSlotStep>& out_steps) {
    return impl_->batch_step_impl(out_steps);
}

void GlimmerEngine::batch_cancel(int slot) {
    impl_->batch_cancel_impl(slot);
}

int GlimmerEngine::batch_active_count() const {
    return impl_->batch_active_count_impl();
}

bool GlimmerEngine::run_batch_benchmark(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                        const SampleOptions& opts,
                                        std::vector<std::vector<int32_t>>& out_generations,
                                        double& out_prefill_s, double& out_decode_s,
                                        double& out_agg_tok_s, double& out_p95_step_ms) {
    return impl_->run_batch_benchmark_impl(prompts, max_tokens, opts, out_generations,
                                           out_prefill_s, out_decode_s, out_agg_tok_s, out_p95_step_ms);
}

} // namespace strata::glimmer
