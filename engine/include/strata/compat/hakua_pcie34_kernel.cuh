// hakua_pcie34_kernel.cuh
//
// Hardened, memory-safe CUDA 13.5 PCIe 3.0 <-> Pseudo-PCIe 4.0 GPU Wire-Conversion Kernel.
//
// Security & memory-safety guarantees:
//   - Alignment-checked dispatch: 128-bit float4 / 64-bit uint2 vectorized path runs ONLY when
//     ((uintptr_t)src & 15) == 0 and ((uintptr_t)dst & 7) == 0; unaligned pointers automatically
//     route to the scalar-safe kernel (zero cudaErrorMisalignedAddress).
//   - Grid-stride loops capped at 65535 blocks: immune to 32-bit gridDim.x overflow for any tensor size.
//   - Zero strict-aliasing UB: uses CUDA __bfloat16_as_ushort / __ushort_as_bfloat16 / __half_as_ushort.
//   - Adversarial NaN/Inf sanitization in Q8_0 wire packer prevents undefined int8 quantization.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hakua::compat {

inline constexpr unsigned kHakuaPcieMaxGrid = 65535u;
inline constexpr unsigned kHakuaPcieThreads = 256u;

// -----------------------------------------------------------------------------
// Mode 1: FP32 <-> BF16 2.0x Wire Conversion Kernels (Aligned Vectorized + Unaligned Safe)
// -----------------------------------------------------------------------------

__global__ void hakua_pcie34_pack_fp32_to_bf16_vec4_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t count) {
    const size_t vec_count = count / 4u;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; tid < vec_count; tid += stride) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(src) + tid);
        const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(v.x));
        const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
        const uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16_rn(v.z));
        const uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
        uint2 out{};
        out.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        out.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
        __stcs(reinterpret_cast<uint2*>(dst) + tid, out);
    }
    const size_t tail_base = vec_count * 4u;
    const size_t idx = tail_base + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = __bfloat16_as_ushort(__float2bfloat16_rn(src[idx]));
    }
}

__global__ void hakua_pcie34_pack_fp32_to_bf16_safe_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t count) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count; idx += stride) {
        dst[idx] = __bfloat16_as_ushort(__float2bfloat16_rn(src[idx]));
    }
}

__global__ void hakua_pcie34_unpack_bf16_to_fp32_vec4_kernel(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    size_t count) {
    const size_t vec_count = count / 4u;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; tid < vec_count; tid += stride) {
        const uint2 in = __ldcg(reinterpret_cast<const uint2*>(src) + tid);
        const float f0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(in.x & 0xFFFFu)));
        const float f1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(in.x >> 16)));
        const float f2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(in.y & 0xFFFFu)));
        const float f3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(in.y >> 16)));
        __stcs(reinterpret_cast<float4*>(dst) + tid, make_float4(f0, f1, f2, f3));
    }
    const size_t tail_base = vec_count * 4u;
    const size_t idx = tail_base + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = __bfloat162float(__ushort_as_bfloat16(src[idx]));
    }
}

__global__ void hakua_pcie34_unpack_bf16_to_fp32_safe_kernel(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    size_t count) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count; idx += stride) {
        dst[idx] = __bfloat162float(__ushort_as_bfloat16(src[idx]));
    }
}

// -----------------------------------------------------------------------------
// Mode 2: FP32 <-> Q8_0 3.76x Block-Scaled Wire Conversion Kernels (NaN/Inf safe)
// -----------------------------------------------------------------------------

struct alignas(2) HakuaQ8WireBlock {
    uint16_t d_fp16;
    int8_t qs[32];
};
static_assert(sizeof(HakuaQ8WireBlock) == 34, "Q8_0 wire block must be exactly 34 bytes");

__global__ void hakua_pcie34_pack_fp32_to_q8_kernel(
    const float* __restrict__ src,
    HakuaQ8WireBlock* __restrict__ dst,
    size_t count) {
    const size_t num_warps = (count + 31u) / 32u;
    const size_t total_warps_grid = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    const size_t warp0 = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;

    for (size_t warp_id = warp0; warp_id < num_warps; warp_id += total_warps_grid) {
        const size_t base = warp_id * 32u;
        const size_t idx = base + static_cast<size_t>(lane);
        const float raw = (idx < count) ? src[idx] : 0.0f;
        // Sanitize adversarial NaN/Inf inputs so scale and int8 outputs remain finite.
        const float v = isfinite(raw) ? raw : 0.0f;
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        // Clamp scale strictly below FP16 max (65504) to prevent FP16 Inf overflow.
        const float scale = (amax > 0.0f) ? fminf(amax / 127.0f, 65504.0f) : 0.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        int q = __float2int_rn(v * inv_scale);
        q = max(-127, min(127, q));

        if (lane == 0) {
            dst[warp_id].d_fp16 = __half_as_ushort(__float2half_rn(scale));
        }
        dst[warp_id].qs[lane] = static_cast<int8_t>(q);
    }
}

__global__ void hakua_pcie34_unpack_q8_to_fp32_kernel(
    const HakuaQ8WireBlock* __restrict__ src,
    float* __restrict__ dst,
    size_t count) {
    const size_t num_warps = (count + 31u) / 32u;
    const size_t total_warps_grid = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    const size_t warp0 = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;

    for (size_t warp_id = warp0; warp_id < num_warps; warp_id += total_warps_grid) {
        const size_t base = warp_id * 32u;
        float d = 0.0f;
        if (lane == 0) {
            const float raw_d = __half2float(__ushort_as_half(src[warp_id].d_fp16));
            d = isfinite(raw_d) ? raw_d : 0.0f;
        }
        d = __shfl_sync(0xffffffffu, d, 0);
        const size_t idx = base + static_cast<size_t>(lane);
        if (idx < count) {
            dst[idx] = d * static_cast<float>(src[warp_id].qs[lane]);
        }
    }
}

// -----------------------------------------------------------------------------
// Host Launch Wrappers (bounds-, overflow-, and alignment-checked)
// -----------------------------------------------------------------------------

inline unsigned _hakua_clamped_grid(size_t items) noexcept {
    if (items == 0) return 0u;
    const size_t b = (items + kHakuaPcieThreads - 1u) / kHakuaPcieThreads;
    return b > kHakuaPcieMaxGrid ? kHakuaPcieMaxGrid : static_cast<unsigned>(b);
}

inline cudaError_t launch_pcie34_pack_bf16(
    const float* d_src, uint16_t* d_dst, size_t count, cudaStream_t stream) noexcept {
    if (count == 0) return cudaSuccess;
    if (d_src == nullptr || d_dst == nullptr || count > (std::numeric_limits<size_t>::max() / sizeof(float))) {
        return cudaErrorInvalidValue;
    }
    const bool aligned = ((reinterpret_cast<uintptr_t>(d_src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_dst) & 7u) == 0u);
    if (aligned) {
        const size_t work = (count / 4u) + (count % 4u);
        hakua_pcie34_pack_fp32_to_bf16_vec4_kernel<<<_hakua_clamped_grid(work), kHakuaPcieThreads, 0, stream>>>(
            d_src, d_dst, count);
    } else {
        hakua_pcie34_pack_fp32_to_bf16_safe_kernel<<<_hakua_clamped_grid(count), kHakuaPcieThreads, 0, stream>>>(
            d_src, d_dst, count);
    }
    return cudaGetLastError();
}

inline cudaError_t launch_pcie34_unpack_bf16(
    const uint16_t* d_src, float* d_dst, size_t count, cudaStream_t stream) noexcept {
    if (count == 0) return cudaSuccess;
    if (d_src == nullptr || d_dst == nullptr || count > (std::numeric_limits<size_t>::max() / sizeof(float))) {
        return cudaErrorInvalidValue;
    }
    const bool aligned = ((reinterpret_cast<uintptr_t>(d_src) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_dst) & 15u) == 0u);
    if (aligned) {
        const size_t work = (count / 4u) + (count % 4u);
        hakua_pcie34_unpack_bf16_to_fp32_vec4_kernel<<<_hakua_clamped_grid(work), kHakuaPcieThreads, 0, stream>>>(
            d_src, d_dst, count);
    } else {
        hakua_pcie34_unpack_bf16_to_fp32_safe_kernel<<<_hakua_clamped_grid(count), kHakuaPcieThreads, 0, stream>>>(
            d_src, d_dst, count);
    }
    return cudaGetLastError();
}

inline cudaError_t launch_pcie34_pack_q8(
    const float* d_src, HakuaQ8WireBlock* d_dst, size_t count, cudaStream_t stream) noexcept {
    if (count == 0) return cudaSuccess;
    if (d_src == nullptr || d_dst == nullptr || count > (std::numeric_limits<size_t>::max() / sizeof(float))) {
        return cudaErrorInvalidValue;
    }
    const size_t warps = (count + 31u) / 32u;
    const size_t blocks = (warps + 7u) / 8u;
    const unsigned grid = blocks > kHakuaPcieMaxGrid ? kHakuaPcieMaxGrid : static_cast<unsigned>(blocks);
    hakua_pcie34_pack_fp32_to_q8_kernel<<<grid, kHakuaPcieThreads, 0, stream>>>(d_src, d_dst, count);
    return cudaGetLastError();
}

inline cudaError_t launch_pcie34_unpack_q8(
    const HakuaQ8WireBlock* d_src, float* d_dst, size_t count, cudaStream_t stream) noexcept {
    if (count == 0) return cudaSuccess;
    if (d_src == nullptr || d_dst == nullptr || count > (std::numeric_limits<size_t>::max() / sizeof(float))) {
        return cudaErrorInvalidValue;
    }
    const size_t warps = (count + 31u) / 32u;
    const size_t blocks = (warps + 7u) / 8u;
    const unsigned grid = blocks > kHakuaPcieMaxGrid ? kHakuaPcieMaxGrid : static_cast<unsigned>(blocks);
    hakua_pcie34_unpack_q8_to_fp32_kernel<<<grid, kHakuaPcieThreads, 0, stream>>>(d_src, d_dst, count);
    return cudaGetLastError();
}

// -----------------------------------------------------------------------------
// N-GPU (2, 3, 4, 8+ GPUs) Ring & All-Pairs Pseudo-PCIe 4.0 Transfer Fabric
// -----------------------------------------------------------------------------

enum class WireMode : uint8_t {
    RawFP32 = 0,
    BF16_2x = 1,
    Q8_3_76x = 2,
};

struct MultiGpuLinkInfo {
    int src_dev = 0;
    int dst_dev = 0;
    bool native_p2p = false;
};

/// Bounds-checked, RAII-safe N-GPU (2..N GPUs) hop transfer using BF16 (2.0x) or Q8_0 (3.76x)
/// wire conversion. Uses native cudaMemcpyPeerAsync when NVLink/PCIe P2P is available,
/// falling back cleanly to portable pinned-host staging on Windows WDDM / mixed-arch topologies.
inline cudaError_t transfer_ngpu_wire_sync(
    int src_dev,
    int dst_dev,
    const float* d_src_fp32,
    float* d_dst_fp32,
    size_t count,
    WireMode mode,
    bool* used_native_p2p = nullptr) noexcept {
    if (count == 0) return cudaSuccess;
    if (d_src_fp32 == nullptr || d_dst_fp32 == nullptr ||
        count > (std::numeric_limits<size_t>::max() / sizeof(float))) {
        return cudaErrorInvalidValue;
    }
    int ndev = 0;
    cudaError_t err = cudaGetDeviceCount(&ndev);
    if (err != cudaSuccess || src_dev < 0 || dst_dev < 0 || src_dev >= ndev || dst_dev >= ndev) {
        return cudaErrorInvalidDevice;
    }
    if (src_dev == dst_dev) {
        if (used_native_p2p) *used_native_p2p = true;
        err = cudaSetDevice(src_dev);
        if (err != cudaSuccess) return err;
        return cudaMemcpy(d_dst_fp32, d_src_fp32, count * sizeof(float), cudaMemcpyDeviceToDevice);
    }

    int can_p2p = 0;
    (void) cudaDeviceCanAccessPeer(&can_p2p, dst_dev, src_dev);
    const bool native_p2p = (can_p2p != 0);
    if (used_native_p2p) *used_native_p2p = native_p2p;

    const size_t raw_bytes = count * sizeof(float);
    const size_t wire_bytes = (mode == WireMode::BF16_2x)
        ? (count * sizeof(uint16_t))
        : (mode == WireMode::Q8_3_76x
               ? (((count + 31u) / 32u) * sizeof(HakuaQ8WireBlock))
               : raw_bytes);

    void* d_src_wire = nullptr;
    void* d_dst_wire = nullptr;
    void* h_stage = nullptr;
    cudaStream_t s_src = nullptr;
    cudaStream_t s_dst = nullptr;

    auto cleanup = [&]() noexcept {
        if (h_stage) (void) cudaFreeHost(h_stage);
        if (d_src_wire) { (void) cudaSetDevice(src_dev); (void) cudaFree(d_src_wire); }
        if (d_dst_wire) { (void) cudaSetDevice(dst_dev); (void) cudaFree(d_dst_wire); }
        if (s_src) { (void) cudaSetDevice(src_dev); (void) cudaStreamDestroy(s_src); }
        if (s_dst) { (void) cudaSetDevice(dst_dev); (void) cudaStreamDestroy(s_dst); }
    };

    if ((err = cudaSetDevice(src_dev)) != cudaSuccess ||
        (err = cudaStreamCreateWithFlags(&s_src, cudaStreamNonBlocking)) != cudaSuccess) {
        cleanup();
        return err;
    }
    if ((err = cudaSetDevice(dst_dev)) != cudaSuccess ||
        (err = cudaStreamCreateWithFlags(&s_dst, cudaStreamNonBlocking)) != cudaSuccess) {
        cleanup();
        return err;
    }

    if (mode != WireMode::RawFP32) {
        if ((err = cudaSetDevice(src_dev)) != cudaSuccess ||
            (err = cudaMalloc(&d_src_wire, wire_bytes)) != cudaSuccess ||
            (err = cudaSetDevice(dst_dev)) != cudaSuccess ||
            (err = cudaMalloc(&d_dst_wire, wire_bytes)) != cudaSuccess) {
            cleanup();
            return err;
        }
        (void) cudaSetDevice(src_dev);
        if (mode == WireMode::BF16_2x) {
            err = launch_pcie34_pack_bf16(d_src_fp32, static_cast<uint16_t*>(d_src_wire), count, s_src);
        } else {
            err = launch_pcie34_pack_q8(d_src_fp32, static_cast<HakuaQ8WireBlock*>(d_src_wire), count, s_src);
        }
        if (err != cudaSuccess) { cleanup(); return err; }
    }

    const void* tx_ptr = (mode == WireMode::RawFP32) ? static_cast<const void*>(d_src_fp32) : d_src_wire;
    void* rx_ptr = (mode == WireMode::RawFP32) ? static_cast<void*>(d_dst_fp32) : d_dst_wire;

    if (native_p2p) {
        if ((err = cudaSetDevice(src_dev)) != cudaSuccess || (err = cudaStreamSynchronize(s_src)) != cudaSuccess) {
            cleanup();
            return err;
        }
        if ((err = cudaSetDevice(dst_dev)) != cudaSuccess ||
            (err = cudaMemcpyPeerAsync(rx_ptr, dst_dev, tx_ptr, src_dev, wire_bytes, s_dst)) != cudaSuccess) {
            cleanup();
            return err;
        }
    } else {
        if ((err = cudaHostAlloc(&h_stage, wire_bytes, cudaHostAllocPortable)) != cudaSuccess) {
            cleanup();
            return err;
        }
        if ((err = cudaSetDevice(src_dev)) != cudaSuccess ||
            (err = cudaMemcpyAsync(h_stage, tx_ptr, wire_bytes, cudaMemcpyDeviceToHost, s_src)) != cudaSuccess ||
            (err = cudaStreamSynchronize(s_src)) != cudaSuccess) {
            cleanup();
            return err;
        }
        if ((err = cudaSetDevice(dst_dev)) != cudaSuccess ||
            (err = cudaMemcpyAsync(rx_ptr, h_stage, wire_bytes, cudaMemcpyHostToDevice, s_dst)) != cudaSuccess) {
            cleanup();
            return err;
        }
    }

    if (mode != WireMode::RawFP32) {
        (void) cudaSetDevice(dst_dev);
        if (mode == WireMode::BF16_2x) {
            err = launch_pcie34_unpack_bf16(static_cast<const uint16_t*>(d_dst_wire), d_dst_fp32, count, s_dst);
        } else {
            err = launch_pcie34_unpack_q8(static_cast<const HakuaQ8WireBlock*>(d_dst_wire), d_dst_fp32, count, s_dst);
        }
        if (err != cudaSuccess) { cleanup(); return err; }
    }

    if ((err = cudaSetDevice(dst_dev)) != cudaSuccess || (err = cudaStreamSynchronize(s_dst)) != cudaSuccess) {
        cleanup();
        return err;
    }
    cleanup();
    return cudaSuccess;
}

}  // namespace hakua::compat
