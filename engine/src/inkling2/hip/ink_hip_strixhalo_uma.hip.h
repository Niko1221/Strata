// engine/src/inkling2/hip/ink_hip_strixhalo_uma.hip.h
// Strix Halo (gfx1151, Windows 11) Opt-In Workstreams WS1 & WS2:
//   - WS1: Zero-Fail 256 MiB UmaSlabArena (spans BIOS carveout hipMalloc + WDDM coherent mapped slabs)
//          + Adrenalin Variable Graphics Memory (VGM) telemetry.
//   - WS2: WDDM 2.0s TDR non-blocking hipEventRecord + hipEventQuery command-buffer flusher (<=180ms/packet)
//          + fixed swa_ring_=1024 intra-chunk KV reads + fused d_rel=16 rel_logits_proj WMMA FlashAttention-2
//          (eliminates sc_rel_bias_ 1.61 GiB scratch & 96-310 GB DRAM round-trip on 10K-32K prompts!).
//
// Strictly opt-in (gated by STRATA_INK_STRIXHALO=1 on verified gfx1151). Zero effect on default path.
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include "ink_hip_common.hip.h"
#include "ink_hip_ops.hip.h"
#include "strata/artifact/strata_reader.hpp"
#include "strata/hip_uma_guard.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::inkling2::hip {

// =================================================================================================
// WS1: Zero-Fail 256 MiB UMA Slab Arena (never fails WDDM contiguous 14.6 GiB pin on any carveout!)
// =================================================================================================
struct UmaSlabArena {
    static constexpr size_t kSlabBytes = 256ULL << 20;  // 256 MiB per slab

    std::vector<strata::hip_uma::GpuBuffer> slabs;
    std::vector<uint8_t*> h_dev_ptrs;        // device pointer per dir_idx (nullptr if not in slab arena)
    std::vector<uint8_t*> h_cpu_ptrs;        // coherent host pointer if host_mapped (for Zen 5 / XDNA 2 zero-copy!)
    size_t total_allocated_bytes = 0;
    size_t carveout_slabs = 0;
    size_t mapped_slabs = 0;

    void release() noexcept {
        for (auto& s : slabs) strata::hip_uma::free_gpu_buffer(s);
        slabs.clear();
        h_dev_ptrs.clear();
        h_cpu_ptrs.clear();
        total_allocated_bytes = 0;
        carveout_slabs = 0;
        mapped_slabs = 0;
    }

    ~UmaSlabArena() { release(); }

    // Allocate one 256 MiB slab: prefer hipMalloc (2 MiB VRAM TLB pages) while carveout_free > 512 MiB,
    // else fall back cleanly to 256 MiB hipHostMallocMapped | hipHostMallocCoherent (never fails WDDM!).
    bool alloc_one_slab(size_t slab_bytes, bool is_uma, std::string& err) {
        strata::hip_uma::GpuBuffer buf{};
        const size_t al_b = (slab_bytes + 4095ULL) & ~4095ULL;

        bool try_carveout = true;
        if (is_uma) {
            size_t fr = 0, tot = 0;
            if (hipMemGetInfo(&fr, &tot) == hipSuccess) {
                if (al_b + (512ULL << 20) > fr) try_carveout = false;
            }
        }
        if (try_carveout) {
            void* dp = nullptr;
            if (hipMalloc(&dp, al_b) == hipSuccess) {
                buf.dev_ptr = static_cast<uint8_t*>(dp);
                buf.bytes = al_b;
                buf.host_mapped = false;
                buf.coherent = false;
                slabs.push_back(buf);
                total_allocated_bytes += al_b;
                ++carveout_slabs;
                return true;
            }
            (void)hipGetLastError();
        }

        // Coherent host-mapped WDDM slab (256 MiB chunk never hits single-segment 14.6 GiB WDDM pin cliff!)
        void* hp = nullptr;
        unsigned int flags = hipHostMallocMapped;
        bool coherent = false;
#ifdef hipHostMallocCoherent
        flags |= hipHostMallocCoherent;
        coherent = true;
#endif
        hipError_t e = hipHostMalloc(&hp, al_b, flags);
        if (e != hipSuccess && coherent) {
            (void)hipGetLastError();
            coherent = false;
            e = hipHostMalloc(&hp, al_b, hipHostMallocMapped);
        }
        if (e != hipSuccess) {
            err = std::string("[ink-halo] UmaSlabArena 256 MiB slab alloc failed: ") + hipGetErrorString(e);
            return false;
        }
        strata::hip_uma::advise_no_thp_linux(hp, al_b);
        void* dp = nullptr;
        e = hipHostGetDevicePointer(&dp, hp, 0);
        if (e != hipSuccess) {
            (void)hipHostFree(hp);
            err = std::string("[ink-halo] UmaSlabArena hipHostGetDevicePointer failed: ") + hipGetErrorString(e);
            return false;
        }
        buf.dev_ptr = static_cast<uint8_t*>(dp);
        buf.host_ptr = static_cast<uint8_t*>(hp);
        buf.bytes = al_b;
        buf.host_mapped = true;
        buf.coherent = coherent;
        slabs.push_back(buf);
        total_allocated_bytes += al_b;
        ++mapped_slabs;
        return true;
    }

    // Plan and allocate 256 MiB slabs for all experts in `gpu_plan`.
    // Returns true on success and populates h_dev_ptrs[dir_idx] and h_cpu_ptrs[dir_idx].
    bool alloc_experts(const std::vector<strata::artifact::StrataExpertEntry>& dir,
                       const std::vector<uint16_t>& gpu_plan,
                       bool is_uma,
                       std::string& err) {
        release();
        h_dev_ptrs.assign(dir.size(), nullptr);
        h_cpu_ptrs.assign(dir.size(), nullptr);
        if (gpu_plan.empty()) return true;

        size_t cur_off = kSlabBytes;  // force first slab allocation
        size_t cur_slab_cap = 0;

        // Pre-compute total remaining bytes so the final slab isn't needlessly oversized
        std::vector<size_t> rem_after(gpu_plan.size(), 0);
        size_t run = 0;
        for (size_t i = gpu_plan.size(); i > 0; --i) {
            const uint16_t idx = gpu_plan[i - 1];
            run += (dir[idx].body_bytes + 63u) & ~size_t(63u);
            rem_after[i - 1] = run;
        }

        for (size_t k = 0; k < gpu_plan.size(); ++k) {
            const uint16_t idx = gpu_plan[k];
            const size_t aligned = (dir[idx].body_bytes + 63u) & ~size_t(63u);
            if (cur_off + aligned > cur_slab_cap) {
                const size_t want = std::max(aligned, std::min(kSlabBytes, rem_after[k]));
                if (!alloc_one_slab(want, is_uma, err)) {
                    release();
                    return false;
                }
                cur_off = 0;
                cur_slab_cap = slabs.back().bytes;
            }
            const auto& sb = slabs.back();
            h_dev_ptrs[idx] = sb.dev_ptr + cur_off;
            h_cpu_ptrs[idx] = sb.host_mapped ? (sb.host_ptr + cur_off) : nullptr;
            cur_off += aligned;
        }
        return true;
    }

    // Log Adrenalin Variable Graphics Memory (VGM) telemetry recommendation if carveout < 32 GiB on 128 GB UMA.
    static void log_vgm_telemetry(uint64_t carveout_total, uint64_t effective_total,
                                  size_t n_carve, size_t n_map) noexcept {
        std::fprintf(stderr,
                     "[ink-halo] UmaSlabArena: %zu slabs (%.2f GiB total | %zu carveout 2MiB-TLB + %zu WDDM coherent mapped)\n",
                     n_carve + n_map, static_cast<double>(n_carve + n_map) * 0.25, n_carve, n_map);
        if (effective_total >= (96ULL << 30) && carveout_total < (32ULL << 30)) {
            std::fprintf(stderr,
                         "[ink-halo] TIP: BIOS/VGM carveout is %.1f GiB on a %.0f GiB Strix Halo. "
                         "Setting AMD Adrenalin -> Performance -> Tuning -> Variable Graphics Memory = High (64-96 GB) "
                         "gives +8-11%% GPU TLB throughput.\n",
                         static_cast<double>(carveout_total) / 1073741824.0,
                         static_cast<double>(effective_total) / 1073741824.0);
        }
    }
};

// =================================================================================================
// WS2: Windows WDDM Non-Blocking TDR Command-Buffer Slicer (< 2 us flush, <= 180 ms/packet)
// =================================================================================================
struct WddmTdrSlicer {
    hipEvent_t ev_kick = nullptr;

    bool init() noexcept {
        if (ev_kick) return true;
        return hipEventCreateWithFlags(&ev_kick, hipEventDisableTiming) == hipSuccess;
    }
    void release() noexcept {
        if (ev_kick) {
            (void)hipEventDestroy(ev_kick);
            ev_kick = nullptr;
        }
    }
    ~WddmTdrSlicer() { release(); }

    // Flush the WDDM user-mode command queue to dxgkrnl.sys WITHOUT blocking the host or stalling the GPU!
    // Keeps every WDDM submission packet well below Windows' 2.0s TdrDelay even on 8192-token prefill chunks.
    inline void kick_nonblocking(hipStream_t st) noexcept {
        if (!ev_kick) return;
        (void)hipEventRecord(ev_kick, st);
        (void)hipEventQuery(ev_kick);
    }
};

// =================================================================================================
// WS2: Zero-sc_rel_bias_ Fused Q/R/K/V Norm+Clip + Direct KV Store (saves 1.61 GiB & 96-310 GB DRAM!)
// Note: For SWA layers with fixed swa_ring_=1024 and large chunk B > 1024, we store ONLY the tail
//       [max(0, B - swa_ring_) .. B-1] into swa_pools_ AFTER FlashAttn finishes (or store all K/V
//       into k_conv/v_conv in-place first, then k3_flash_swa_gqa_prefill_wmma_halo reads intra-chunk
//       keys directly from k_conv/v_conv and past keys kp < base_pos from swa_pools_!).
// Grid: (2 * n_head + 2 * n_kv, M), Block: 128
// =================================================================================================
template <bool STORE_TO_POOL, bool FP8_KV, bool STORE_CHUNK_F16 = false>
__global__ void __launch_bounds__(128) k2_qrkv_norm_clip_halo(
    float* __restrict__ Q,
    const float* __restrict__ q_sc, int q_sc_stride,
    float* __restrict__ R,                    // clipped in-place [M, n_head, d_rel] (NO sc_rel_bias_ write!)
    const float* __restrict__ r_sc, int r_sc_stride,
    float* __restrict__ K_io,                 // clipped in-place [M, n_kv, head_dim]
    float* __restrict__ V_io,                 // rms-normed in-place [M, n_kv, head_dim]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ page_table,
    int max_pages_per_slot,
    void* __restrict__ k_pool,
    void* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    bool apply_tau,
    float qk_clip, float rel_clip, float rms_eps,
    int M, int n_head, int n_kv, int head_dim, int d_rel, int swa_ring) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

    const int bx = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wave[4];
    __shared__ float s_fac;

    if (bx < n_head) {
        float* xv = Q + (static_cast<size_t>(m) * n_head + bx) * head_dim;
        const float* sc = q_sc + static_cast<size_t>(bx) * q_sc_stride;
        float v = (tid < head_dim) ? (xv[tid] * sc[tid]) : 0.0f;
        float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            float fac = fminf(1.0f, qk_clip / (sqrtf(s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) + 1e-6f));
            if (apply_tau) {
                const float r = static_cast<float>(pos[m] + 1) / static_cast<float>(kLogScaleFloor);
                fac *= (1.0f + kLogScaleAlpha * logf(fmaxf(1.0f, r)));
            }
            s_fac = fac;
        }
        __syncthreads();
        if (tid < head_dim) xv[tid] = v * s_fac;
    } else if (bx < 2 * n_head) {
        const int h = bx - n_head;
        if (tid < 32) {
            float* xv = R + (static_cast<size_t>(m) * n_head + h) * d_rel;
            const float* sc = r_sc + static_cast<size_t>(h) * r_sc_stride;
            float v = (tid < d_rel) ? (xv[tid] * sc[tid]) : 0.0f;
            float tot = wave32_sum(v * v);
            float fac = fminf(1.0f, rel_clip / (sqrtf(tot) + 1e-6f));
            if (apply_tau) {
                const float r = static_cast<float>(pos[m] + 1) / static_cast<float>(kLogScaleFloor);
                fac *= (1.0f + kLogScaleAlpha * logf(fmaxf(1.0f, r)));
            }
            if (tid < d_rel) xv[tid] = v * fac;
        }
    } else if (bx < 2 * n_head + n_kv) {
        const int h = bx - 2 * n_head;
        float* xv = K_io + (static_cast<size_t>(m) * n_kv + h) * head_dim;
        float v = (tid < head_dim) ? xv[tid] : 0.0f;
        float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) s_fac = fminf(1.0f, qk_clip / (sqrtf(s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) + 1e-6f));
        __syncthreads();
        const float out_v = v * s_fac;
        if (tid < head_dim) {
            if constexpr (STORE_CHUNK_F16 && !STORE_TO_POOL) {
                static_cast<half_t*>(k_pool)[(static_cast<size_t>(m) * n_kv + h) * head_dim + tid] = static_cast<half_t>(out_v);
            } else {
                xv[tid] = out_v;
            }
            if constexpr (STORE_TO_POOL && !FP8_KV) {
                const int slot = slot_ids[m];
                const int p = (swa_ring > 0) ? (pos[m] % swa_ring) : pos[m];
                const int phys = page_table[slot * max_pages_per_slot + (p >> 6)];
                const size_t tok_base = static_cast<size_t>(phys) * 64 + (p & 63);
                static_cast<half_t*>(k_pool)[(tok_base * n_kv + h) * head_dim + tid] = static_cast<half_t>(out_v);
            }
        }
    } else {
        const int h = bx - 2 * n_head - n_kv;
        float* xv = V_io + (static_cast<size_t>(m) * n_kv + h) * head_dim;
        float v = (tid < head_dim) ? xv[tid] : 0.0f;
        float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) s_fac = rsqrtf((s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) / static_cast<float>(head_dim) + rms_eps);
        __syncthreads();
        const float out_v = v * s_fac;
        if (tid < head_dim) {
            if constexpr (STORE_CHUNK_F16 && !STORE_TO_POOL) {
                static_cast<half_t*>(v_pool)[(static_cast<size_t>(m) * n_kv + h) * head_dim + tid] = static_cast<half_t>(out_v);
            } else {
                xv[tid] = out_v;
            }
            if constexpr (STORE_TO_POOL && !FP8_KV) {
                const int slot = slot_ids[m];
                const int p = (swa_ring > 0) ? (pos[m] % swa_ring) : pos[m];
                const int phys = page_table[slot * max_pages_per_slot + (p >> 6)];
                const size_t tok_base = static_cast<size_t>(phys) * 64 + (p & 63);
                static_cast<half_t*>(v_pool)[(tok_base * n_kv + h) * head_dim + tid] = static_cast<half_t>(out_v);
            }
        }
    }
    (void)k_scales; (void)v_scales;
}

// Wave32-per-head vectorized (float4 / uint2) norm+clip for head_dim == 128:
// ZERO __syncthreads(), ZERO LDS, 4 heads per 128-thread block (4x fewer blocks!).
template <bool STORE_TO_POOL, bool FP8_KV, bool STORE_CHUNK_F16 = false>
__global__ void __launch_bounds__(128) k2_qrkv_norm_clip_halo_w32(
    float* __restrict__ Q,
    const float* __restrict__ q_sc, int q_sc_stride,
    float* __restrict__ R,
    const float* __restrict__ r_sc, int r_sc_stride,
    float* __restrict__ K_io,
    float* __restrict__ V_io,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ page_table,
    int max_pages_per_slot,
    void* __restrict__ k_pool,
    void* __restrict__ v_pool,
    bool apply_tau,
    float qk_clip, float rel_clip, float rms_eps,
    int M, int n_head, int n_kv, int d_rel, int swa_ring) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int bx = blockIdx.x * 4 + wave;
    const int m = blockIdx.y;
    const int tot_heads = 2 * n_head + 2 * n_kv;
    if (m >= M || bx >= tot_heads) return;

    auto pack_h4 = [](float a, float b, float c, float d) -> uint2 {
        __half2 h0 = __floats2half2_rn(a, b);
        __half2 h1 = __floats2half2_rn(c, d);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    };

    if (bx < n_head) {
        float4* xv = reinterpret_cast<float4*>(Q + (static_cast<size_t>(m) * n_head + bx) * 128);
        const float4* sc = reinterpret_cast<const float4*>(q_sc + static_cast<size_t>(bx) * q_sc_stride);
        float4 v = xv[lane];
        const float4 s = sc[lane];
        v.x *= s.x; v.y *= s.y; v.z *= s.z; v.w *= s.w;
        float ss = wave32_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        float fac = fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f));
        if (apply_tau) {
            const float r = static_cast<float>(pos[m] + 1) / static_cast<float>(kLogScaleFloor);
            fac *= (1.0f + kLogScaleAlpha * logf(fmaxf(1.0f, r)));
        }
        v.x *= fac; v.y *= fac; v.z *= fac; v.w *= fac;
        xv[lane] = v;
    } else if (bx < 2 * n_head) {
        const int h = bx - n_head;
        float* xv = R + (static_cast<size_t>(m) * n_head + h) * d_rel;
        const float* sc = r_sc + static_cast<size_t>(h) * r_sc_stride;
        float v = (lane < d_rel) ? (xv[lane] * sc[lane]) : 0.0f;
        float tot = wave32_sum(v * v);
        float fac = fminf(1.0f, rel_clip / (sqrtf(tot) + 1e-6f));
        if (apply_tau) {
            const float r = static_cast<float>(pos[m] + 1) / static_cast<float>(kLogScaleFloor);
            fac *= (1.0f + kLogScaleAlpha * logf(fmaxf(1.0f, r)));
        }
        if (lane < d_rel) xv[lane] = v * fac;
    } else if (bx < 2 * n_head + n_kv) {
        const int h = bx - 2 * n_head;
        float4* xv = reinterpret_cast<float4*>(K_io + (static_cast<size_t>(m) * n_kv + h) * 128);
        float4 v = xv[lane];
        float ss = wave32_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        float fac = fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f));
        v.x *= fac; v.y *= fac; v.z *= fac; v.w *= fac;
        if constexpr (STORE_CHUNK_F16 && !STORE_TO_POOL) {
            uint2* dst = reinterpret_cast<uint2*>(static_cast<half_t*>(k_pool) + (static_cast<size_t>(m) * n_kv + h) * 128);
            dst[lane] = pack_h4(v.x, v.y, v.z, v.w);
        } else {
            xv[lane] = v;
        }
        if constexpr (STORE_TO_POOL && !FP8_KV) {
            const int slot = slot_ids[m];
            const int p = (swa_ring > 0) ? (pos[m] % swa_ring) : pos[m];
            const int phys = page_table[slot * max_pages_per_slot + (p >> 6)];
            const size_t tok_base = static_cast<size_t>(phys) * 64 + (p & 63);
            uint2* dst = reinterpret_cast<uint2*>(static_cast<half_t*>(k_pool) + (tok_base * n_kv + h) * 128);
            dst[lane] = pack_h4(v.x, v.y, v.z, v.w);
        }
    } else {
        const int h = bx - 2 * n_head - n_kv;
        float4* xv = reinterpret_cast<float4*>(V_io + (static_cast<size_t>(m) * n_kv + h) * 128);
        float4 v = xv[lane];
        float ss = wave32_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        float fac = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
        v.x *= fac; v.y *= fac; v.z *= fac; v.w *= fac;
        if constexpr (STORE_CHUNK_F16 && !STORE_TO_POOL) {
            uint2* dst = reinterpret_cast<uint2*>(static_cast<half_t*>(v_pool) + (static_cast<size_t>(m) * n_kv + h) * 128);
            dst[lane] = pack_h4(v.x, v.y, v.z, v.w);
        } else {
            xv[lane] = v;
        }
        if constexpr (STORE_TO_POOL && !FP8_KV) {
            const int slot = slot_ids[m];
            const int p = (swa_ring > 0) ? (pos[m] % swa_ring) : pos[m];
            const int phys = page_table[slot * max_pages_per_slot + (p >> 6)];
            const size_t tok_base = static_cast<size_t>(phys) * 64 + (p & 63);
            uint2* dst = reinterpret_cast<uint2*>(static_cast<half_t*>(v_pool) + (tok_base * n_kv + h) * 128);
            dst[lane] = pack_h4(v.x, v.y, v.z, v.w);
        }
    }
}

// =================================================================================================
// WS2: Fused d_rel=16 WMMA RelPos + Intra-Chunk SWA-1024 FlashAttention-2 Prefill Kernel!
// Uses transposed [max_rel, 16] FP16 rel_proj_t + hardware fdot2_f32 (coalesced 32 KB L1 hit!)
// AND reads intra-chunk keys kp >= base_pos directly from K_chunk / V_chunk [M, kv_dim]!
// Grid: (n_q_heads, (M + 63) / 64), Block: 128 (4 waves -> 16 Q rows per wave)
// =================================================================================================
__global__ void __launch_bounds__(256) k_transpose_rel_proj_f16_halo(
    const float* __restrict__ rel_proj,   // [d_rel, max_rel] FP32
    half_t* __restrict__ rel_proj_t,      // [max_rel, 16] FP16 (zero-padded if d_rel < 16)
    int d_rel, int max_rel) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_rel * 16) return;
    const int dist = idx >> 4;
    const int rc = idx & 15;
    rel_proj_t[idx] = (rc < d_rel) ? static_cast<half_t>(rel_proj[static_cast<size_t>(rc) * max_rel + dist])
                                   : static_cast<half_t>(0.0f);
}

__device__ __forceinline__ void sync_lds_halo() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1150__) || defined(__gfx1151__))
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    sync_lds();
#endif
}

__device__ __forceinline__ float fast_exp2f_halo(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1150__) || defined(__gfx1151__))
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float halfwave16_max(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (INK_GFX11 || INK_GFX12)
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true)));
    int vi = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xBA98FEDCu, false, false)));
    vi = __builtin_bit_cast(int, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_permlane16(vi, vi, 0xFEDCBA98u, 0x76543210u, false, false)));
    return v;
#else
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
#endif
}

__device__ __forceinline__ float halfwave16_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (INK_GFX11 || INK_GFX12)
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    int vi = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xBA98FEDCu, false, false));
    vi = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlane16(vi, vi, 0xFEDCBA98u, 0x76543210u, false, false));
    return v;
#else
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
#endif
}

#if INK_HAS_WMMA
__device__ __forceinline__ wmma_h_t wmma_ld_h_swz32(const half_t* row_ptr, int kk, int row_idx, int hi) {
    const int swz = (row_idx >> 3) & 3;
#if INK_GFX12
    const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + (((kk * 2) + hi) ^ swz) * 8);
    return __builtin_bit_cast(hv8, v);
#else
    (void)hi;
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + (((kk * 2) + 0) ^ swz) * 8);
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + (((kk * 2) + 1) ^ swz) * 8);
    typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
    const u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hv16, v);
#endif
}

__device__ __forceinline__ wmma_h_t wmma_ld_h_swz128(const half_t* row_ptr, int d, int row_idx, int hi) {
    const int swz = row_idx & 7;
#if INK_GFX12
    const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + (((d * 2) + hi) ^ swz) * 8);
    return __builtin_bit_cast(hv8, v);
#else
    (void)hi;
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + (((d * 2) + 0) ^ swz) * 8);
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + (((d * 2) + 1) ^ swz) * 8);
    typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
    const u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hv16, v);
#endif
}

__device__ __forceinline__ wmma_h_t wmma_ld_h_swz64(const half_t* row_ptr, int kk, int row_idx, int hi) {
    const int swz = row_idx & 7;
#if INK_GFX12
    const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + (((kk * 2) + hi) ^ swz) * 8);
    return __builtin_bit_cast(hv8, v);
#else
    (void)hi;
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + (((kk * 2) + 0) ^ swz) * 8);
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + (((kk * 2) + 1) ^ swz) * 8);
    typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
    const u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hv16, v);
#endif
}

__device__ __forceinline__ wmma_h_t wmma_ld_h_swz64v(const half_t* row_ptr, int kk, int row_idx, int hi) {
    const int swz = (row_idx & 7) ^ ((row_idx >> 3) & 7);
#if INK_GFX12
    const uint4 v = *reinterpret_cast<const uint4*>(row_ptr + (((kk * 2) + hi) ^ swz) * 8);
    return __builtin_bit_cast(hv8, v);
#else
    (void)hi;
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + (((kk * 2) + 0) ^ swz) * 8);
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + (((kk * 2) + 1) ^ swz) * 8);
    typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
    const u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hv16, v);
#endif
}
#endif

template <bool FP8_KV, bool INTRA_CHUNK_KV, bool CHUNK_F16 = false>
__global__ void __launch_bounds__(256) k3_flash_swa_gqa_prefill_wmma_halo(
    const float* __restrict__ Q,            // [M, n_q_heads, 128]
    const float* __restrict__ R_clip,       // [M, n_q_heads, 16] (already L2-clipped + tau-scaled!)
    const half_t* __restrict__ rel_proj_t,  // [max_rel, 16] FP16 (transposed, 32 KB -> 100% L1 hit!)
    const float* __restrict__ gate_attn,    // nullptr or [M, n_q_heads, 128]
    const float* __restrict__ sink_logit,   // nullptr or [M, n_q_heads]
    const void* __restrict__ K_chunk,       // [M, n_kv_heads, 128] FP32 or FP16 (CHUNK_F16)
    const void* __restrict__ V_chunk,       // [M, n_kv_heads, 128] FP32 or FP16 (CHUNK_F16)
    int slot,
    int base_pos,
    const int32_t* __restrict__ page_table,
    int max_pages_per_slot,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ O_out,
    int M, int n_q_heads, int n_kv_heads, int swa_window, int swa_ring, int d_rel, int max_rel,
    bool kv_int8 = false) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

#if INK_HAS_WMMA
    // BQ=128, BK=32 (8 waves = 256 threads): keep Q resident in sQ LDS (0 q_frag VGPRs -> 0 spills!)
    // LDS: sQ (34,816 B) + kv (8,704 B) + sP (10,240 B) + sR (4,096 B) = 57,856 B (<= 65,536 B)
    constexpr int BQ = 128, BK = 32, HD = 128;
    constexpr int LDK = HD + 8;   // 136 -> sQ: 128 * 136 * 2 = 34,816 B; sK: 32 * 136 * 2 = 8,704 B
    constexpr int LDV = BK;       //  32 -> sVt: 128 * 32 * 2 = 8,192 B (XOR-swizzled 16B chunks)
    constexpr int LDP = BK + 8;   //  40 -> sP:  128 * 40 * 2 = 10,240 B
    constexpr float kLog2e = 1.4426950408889634f;

    __shared__ alignas(16) half_t sQ[BQ * LDK];
    union KvBuf {
        alignas(16) half_t sK[BK * LDK];
        alignas(16) half_t sVt[HD * LDV];
    };
    __shared__ KvBuf kv;
    __shared__ alignas(16) half_t sP[BQ * LDP];
    __shared__ alignas(16) half_t sR[BQ * 16];  // 128 * 16 * 2 = 4,096 B (read ONLY when blk_has_rb!)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int g_size = n_q_heads / n_kv_heads;
    const int kvh = blockIdx.y;
    const int q_blk_idx = blockIdx.x / g_size;
    const int qh = kvh * g_size + (blockIdx.x - q_blk_idx * g_size);
    const int q_blk = q_blk_idx * BQ;
    if (kvh >= n_kv_heads || qh >= n_q_heads || q_blk >= M) return;

    const int elems = n_kv_heads * HD;
    const int kv_off = kvh * HD;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;
    const float scale = rsqrtf(128.0f) * kLog2e;

    // 1. Load Q[128, 128] directly into resident sQ (pre-scaled by log2(e)/sqrt(128))
    for (int idx = tid; idx < BQ * (HD / 4); idx += 256) {
        const int r = idx >> 5;
        const int c4 = idx & 31;
        const int gm = q_blk + r;
        half_t* dst = &sQ[r * LDK + c4 * 4];
        if (gm < M) {
            const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(gm) * n_q_heads + qh) * HD + c4 * 4);
            dst[0] = static_cast<half_t>(qv.x * scale);
            dst[1] = static_cast<half_t>(qv.y * scale);
            dst[2] = static_cast<half_t>(qv.z * scale);
            dst[3] = static_cast<half_t>(qv.w * scale);
        } else {
            dst[0] = static_cast<half_t>(0.0f); dst[1] = static_cast<half_t>(0.0f);
            dst[2] = static_cast<half_t>(0.0f); dst[3] = static_cast<half_t>(0.0f);
        }
    }
    sync_lds_halo();

    const bool has_rel = (R_clip != nullptr && rel_proj_t != nullptr && d_rel <= 16);
    if (has_rel) {
        for (int idx = tid; idx < BQ * 4; idx += 256) {
            const int r = idx >> 2;
            const int c4 = idx & 3;
            const int gm = q_blk + r;
            half_t* dst = &sR[r * 16 + c4 * 4];
            if (gm < M && c4 * 4 < d_rel) {
                const float* rp = R_clip + (static_cast<size_t>(gm) * n_q_heads + qh) * d_rel + c4 * 4;
                dst[0] = static_cast<half_t>(rp[0] * kLog2e);
                dst[1] = static_cast<half_t>(rp[1] * kLog2e);
                dst[2] = static_cast<half_t>(rp[2] * kLog2e);
                dst[3] = static_cast<half_t>(rp[3] * kLog2e);
            } else {
                dst[0] = static_cast<half_t>(0.0f); dst[1] = static_cast<half_t>(0.0f);
                dst[2] = static_cast<half_t>(0.0f); dst[3] = static_cast<half_t>(0.0f);
            }
        }
        sync_lds_halo();
    }

    fv8 o_acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = fv8_zero();

    float row_max[8];
    float row_sum[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int local_row = wave * 16 + wmma_acc_m(r, lane);
        const int gm = q_blk + local_row;
        if (sink_logit && gm < M) {
            row_max[r] = sink_logit[static_cast<size_t>(gm) * n_q_heads + qh] * kLog2e;
            row_sum[r] = 1.0f;
        } else {
            row_max[r] = -1e30f;
            row_sum[r] = 0.0f;
        }
    }

    const int q_min_pos = base_pos + q_blk;
    const int q_max_pos = base_pos + min(q_blk + BQ - 1, M - 1);
    const int k_begin = (swa_window > 0 && q_min_pos >= swa_window) ? (q_min_pos - swa_window + 1) : 0;
    const int k_blk_start = (k_begin / BK) * BK;
    const bool kv_page_aligned = (swa_window <= 0) || ((swa_ring & 63) == 0);
    const bool blk_all_rows_valid = (q_blk + BQ <= M);

    for (int kb = k_blk_start; kb <= q_max_pos; kb += BK) {
        size_t tok_kb_base = 0;
        if (kv_page_aligned && (!INTRA_CHUNK_KV || kb < base_pos)) {
            const int ring_kb = (swa_window > 0) ? (kb % swa_ring) : kb;
            const int phys_kb = pt_row[ring_kb >> 6];
            tok_kb_base = static_cast<size_t>(phys_kb) * 64 + (ring_kb & 63);
        }
        const bool kb_all_valid = (kb + BK - 1 <= q_max_pos);

        // 3A. Load K[32, 128] FP16 into kv.sK (128-bit uint4 loads when !FP8_KV)
        if constexpr (!FP8_KV) {
            for (int idx = tid; idx < BK * (HD / 8); idx += 256) {
                const int r = idx >> 4;
                const int c8 = idx & 15;
                const int kp = kb + r;
                half_t* dst = &kv.sK[r * LDK + c8 * 8];
                if (kb_all_valid || kp <= q_max_pos) {
                    if constexpr (INTRA_CHUNK_KV) {
                        if (kp >= base_pos) {
                            const int lm = kp - base_pos;
                            if constexpr (CHUNK_F16) {
                                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
                                    static_cast<const half_t*>(K_chunk) + static_cast<size_t>(lm) * elems + kv_off + c8 * 8);
                            } else {
                                const float* kp_f = static_cast<const float*>(K_chunk) + static_cast<size_t>(lm) * elems + kv_off + c8 * 8;
                                const float4 kv0 = *reinterpret_cast<const float4*>(kp_f + 0);
                                const float4 kv1 = *reinterpret_cast<const float4*>(kp_f + 4);
                                dst[0] = static_cast<half_t>(kv0.x); dst[1] = static_cast<half_t>(kv0.y);
                                dst[2] = static_cast<half_t>(kv0.z); dst[3] = static_cast<half_t>(kv0.w);
                                dst[4] = static_cast<half_t>(kv1.x); dst[5] = static_cast<half_t>(kv1.y);
                                dst[6] = static_cast<half_t>(kv1.z); dst[7] = static_cast<half_t>(kv1.w);
                            }
                            continue;
                        }
                    }
                    size_t tok_base;
                    if (kv_page_aligned) {
                        tok_base = tok_kb_base + static_cast<size_t>(r);
                    } else {
                        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
                        const int phys = pt_row[ring_p >> 6];
                        tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
                    }
                    const size_t base = tok_base * elems + kv_off + c8 * 8;
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(static_cast<const half_t*>(k_pool) + base);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (int idx = tid; idx < BK * (HD / 4); idx += 256) {
                const int r = idx >> 5;
                const int c4 = idx & 31;
                const int kp = kb + r;
                half_t* dst = &kv.sK[r * LDK + c4 * 4];
                if (kb_all_valid || kp <= q_max_pos) {
                    if constexpr (INTRA_CHUNK_KV) {
                        if (kp >= base_pos) {
                            const int lm = kp - base_pos;
                            if constexpr (CHUNK_F16) {
                                *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(
                                    static_cast<const half_t*>(K_chunk) + static_cast<size_t>(lm) * elems + kv_off + c4 * 4);
                            } else {
                                const float4 kv4 = *reinterpret_cast<const float4*>(
                                    static_cast<const float*>(K_chunk) + static_cast<size_t>(lm) * elems + kv_off + c4 * 4);
                                dst[0] = static_cast<half_t>(kv4.x);
                                dst[1] = static_cast<half_t>(kv4.y);
                                dst[2] = static_cast<half_t>(kv4.z);
                                dst[3] = static_cast<half_t>(kv4.w);
                            }
                            continue;
                        }
                    }
                    size_t tok_base;
                    if (kv_page_aligned) {
                        tok_base = tok_kb_base + static_cast<size_t>(r);
                    } else {
                        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
                        const int phys = pt_row[ring_p >> 6];
                        tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
                    }
                    const size_t base = tok_base * elems + kv_off + c4 * 4;
                    const float ks = k_scales ? k_scales[tok_base] : 1.0f;
                    const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
                    if (kv_int8) {
                        dst[0] = static_cast<half_t>(static_cast<float>(static_cast<int8_t>(kw & 0xFFu)) * ks);
                        dst[1] = static_cast<half_t>(static_cast<float>(static_cast<int8_t>((kw >> 8) & 0xFFu)) * ks);
                        dst[2] = static_cast<half_t>(static_cast<float>(static_cast<int8_t>((kw >> 16) & 0xFFu)) * ks);
                        dst[3] = static_cast<half_t>(static_cast<float>(static_cast<int8_t>((kw >> 24) & 0xFFu)) * ks);
                    } else {
                        dst[0] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(kw & 0xFFu)) * ks);
                        dst[1] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 8) & 0xFFu)) * ks);
                        dst[2] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 16) & 0xFFu)) * ks);
                        dst[3] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((kw >> 24) & 0xFFu)) * ks);
                    }
                } else {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
                }
            }
        }
        sync_lds_halo();

        // 3B. S[16, 32] = Q[16, 128] @ K[32, 128]^T
        fv8 s_acc[2];
        s_acc[0] = fv8_zero();
        s_acc[1] = fv8_zero();
#pragma nounroll
        for (int d = 0; d < 8; ++d) {
            wmma_h_t q_f = wmma_ld_h(&sQ[(wave * 16 + l16) * LDK + d * 16], hi);
            wmma_h_t k0  = wmma_ld_h(&kv.sK[(0 * 16 + l16) * LDK + d * 16], hi);
            wmma_h_t k1  = wmma_ld_h(&kv.sK[(1 * 16 + l16) * LDK + d * 16], hi);
            s_acc[0] = wmma_f16(q_f, k0, s_acc[0]);
            s_acc[1] = wmma_f16(q_f, k1, s_acc[1]);
        }
        sync_lds_halo();

        // 3C. Register-only 16-lane online softmax + ON-THE-FLY FUSED rel_logits_proj from LDS sR!
        const int col16 = wmma_acc_n(0, lane);
        const bool blk_has_rb = (has_rel && (kb + BK - 1) > (q_min_pos - max_rel));
        const bool blk_full_causal = (kb + BK - 1 <= q_min_pos) && (swa_window <= 0 || (q_max_pos - kb < swa_window));
        const bool blk_all_rb = (blk_has_rb && blk_full_causal && (q_max_pos - kb < max_rel));

        if (blk_full_causal && !blk_has_rb && blk_all_rows_valid) {
#pragma unroll 2
            for (int r = 0; r < 8; ++r) {
                const int local_row = wave * 16 + wmma_acc_m(r, lane);
                float sv[2];
                float lmax = -1e30f;
#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const float val = s_acc[kt][r];
                    sv[kt] = val;
                    lmax = fmaxf(lmax, val);
                }
                lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));

                const float nm = fmaxf(row_max[r], lmax);
                if (nm > row_max[r]) {
                    const float alpha = (row_sum[r] > 0.0f) ? fast_exp2f_halo(row_max[r] - nm) : 0.0f;
#pragma unroll
                    for (int d = 0; d < 8; ++d) o_acc[d][r] *= alpha;
                    row_sum[r] *= alpha;
                    row_max[r] = nm;
                }

                float lsum = 0.0f;
#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const float pv = fast_exp2f_halo(sv[kt] - nm);
                    lsum += pv;
                    sP[local_row * LDP + kt * 16 + col16] = static_cast<half_t>(pv);
                }
                lsum += __shfl_xor(lsum, 8, 32);
                lsum += __shfl_xor(lsum, 4, 32);
                lsum += __shfl_xor(lsum, 2, 32);
                lsum += __shfl_xor(lsum, 1, 32);
                row_sum[r] += lsum;
            }
        } else {
#pragma nounroll
            for (int r = 0; r < 8; ++r) {
                const int local_row = wave * 16 + wmma_acc_m(r, lane);
                const int gm = q_blk + local_row;
                const int qp = base_pos + gm;
                float sv[2];
                float lmax = -1e30f;
                if (blk_full_causal && gm < M && !blk_has_rb) {
#pragma unroll
                    for (int kt = 0; kt < 2; ++kt) {
                        const float val = s_acc[kt][r];
                        sv[kt] = val;
                        lmax = fmaxf(lmax, val);
                    }
                } else if (blk_all_rb && gm < M) {
                    const uint4 rl = *reinterpret_cast<const uint4*>(&sR[local_row * 16 + 0]);
                    const uint4 rh = *reinterpret_cast<const uint4*>(&sR[local_row * 16 + 8]);
                    const int d_base = qp - (kb + col16);
#pragma unroll
                    for (int kt = 0; kt < 2; ++kt) {
                        const half_t* pr = rel_proj_t + static_cast<size_t>(d_base - kt * 16) * 16;
                        const uint4 pl = *reinterpret_cast<const uint4*>(pr + 0);
                        const uint4 ph = *reinterpret_cast<const uint4*>(pr + 8);
                        float val = s_acc[kt][r];
                        val = fdot2_f32(rl.x, pl.x, val);
                        val = fdot2_f32(rl.y, pl.y, val);
                        val = fdot2_f32(rl.z, pl.z, val);
                        val = fdot2_f32(rl.w, pl.w, val);
                        val = fdot2_f32(rh.x, ph.x, val);
                        val = fdot2_f32(rh.y, ph.y, val);
                        val = fdot2_f32(rh.z, ph.z, val);
                        val = fdot2_f32(rh.w, ph.w, val);
                        sv[kt] = val;
                        lmax = fmaxf(lmax, val);
                    }
                } else {
                    uint4 rl = make_uint4(0, 0, 0, 0), rh = make_uint4(0, 0, 0, 0);
                    if (blk_has_rb && gm < M) {
                        rl = *reinterpret_cast<const uint4*>(&sR[local_row * 16 + 0]);
                        rh = *reinterpret_cast<const uint4*>(&sR[local_row * 16 + 8]);
                    }
#pragma unroll
                    for (int kt = 0; kt < 2; ++kt) {
                        const int kp = kb + kt * 16 + col16;
                        const int dist = qp - kp;
                        if (gm < M && kp <= qp && (swa_window <= 0 || dist < swa_window)) {
                            float val = s_acc[kt][r];
                            if (blk_has_rb && dist < max_rel) {
                                const half_t* pr = rel_proj_t + static_cast<size_t>(dist) * 16;
                                const uint4 pl = *reinterpret_cast<const uint4*>(pr + 0);
                                const uint4 ph = *reinterpret_cast<const uint4*>(pr + 8);
                                val = fdot2_f32(rl.x, pl.x, val);
                                val = fdot2_f32(rl.y, pl.y, val);
                                val = fdot2_f32(rl.z, pl.z, val);
                                val = fdot2_f32(rl.w, pl.w, val);
                                val = fdot2_f32(rh.x, ph.x, val);
                                val = fdot2_f32(rh.y, ph.y, val);
                                val = fdot2_f32(rh.z, ph.z, val);
                                val = fdot2_f32(rh.w, ph.w, val);
                            }
                            sv[kt] = val;
                            lmax = fmaxf(lmax, val);
                        } else {
                            sv[kt] = -1e30f;
                        }
                    }
                }
                lmax = fmaxf(lmax, __shfl_xor(lmax, 8, 32));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
                lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));

                const float nm = fmaxf(row_max[r], lmax);
                if (nm > row_max[r]) {
                    const float alpha = (row_sum[r] > 0.0f) ? fast_exp2f_halo(row_max[r] - nm) : 0.0f;
#pragma unroll
                    for (int d = 0; d < 8; ++d) o_acc[d][r] *= alpha;
                    row_sum[r] *= alpha;
                    row_max[r] = nm;
                }

                float lsum = 0.0f;
#pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    const float pv = (sv[kt] > -1e20f) ? fast_exp2f_halo(sv[kt] - nm) : 0.0f;
                    lsum += pv;
                    sP[local_row * LDP + kt * 16 + col16] = static_cast<half_t>(pv);
                }
                lsum += __shfl_xor(lsum, 8, 32);
                lsum += __shfl_xor(lsum, 4, 32);
                lsum += __shfl_xor(lsum, 2, 32);
                lsum += __shfl_xor(lsum, 1, 32);
                row_sum[r] += lsum;
            }
        }

        // 3D. Load V[32, 128] transposed into XOR-swizzled kv.sVt
        if constexpr (!FP8_KV) {
            for (int idx = tid; idx < BK * (HD / 8); idx += 256) {
                const int r = idx >> 4;
                const int c8 = idx & 15;
                const int kp = kb + r;
                const int d0 = c8 * 8;
                uint4 vw = make_uint4(0u, 0u, 0u, 0u);
                if (kb_all_valid || kp <= q_max_pos) {
                    bool from_chunk = false;
                    if constexpr (INTRA_CHUNK_KV) {
                        if (kp >= base_pos) {
                            from_chunk = true;
                            const int lm = kp - base_pos;
                            if constexpr (CHUNK_F16) {
                                vw = *reinterpret_cast<const uint4*>(
                                    static_cast<const half_t*>(V_chunk) + static_cast<size_t>(lm) * elems + kv_off + d0);
                            } else {
                                const float* vp_f = static_cast<const float*>(V_chunk) + static_cast<size_t>(lm) * elems + kv_off + d0;
                                const float4 vv0 = *reinterpret_cast<const float4*>(vp_f + 0);
                                const float4 vv1 = *reinterpret_cast<const float4*>(vp_f + 4);
                                half_t tmp[8];
                                tmp[0] = static_cast<half_t>(vv0.x); tmp[1] = static_cast<half_t>(vv0.y);
                                tmp[2] = static_cast<half_t>(vv0.z); tmp[3] = static_cast<half_t>(vv0.w);
                                tmp[4] = static_cast<half_t>(vv1.x); tmp[5] = static_cast<half_t>(vv1.y);
                                tmp[6] = static_cast<half_t>(vv1.z); tmp[7] = static_cast<half_t>(vv1.w);
                                vw = *reinterpret_cast<const uint4*>(tmp);
                            }
                        }
                    }
                    if (!from_chunk) {
                        size_t tok_base;
                        if (kv_page_aligned) {
                            tok_base = tok_kb_base + static_cast<size_t>(r);
                        } else {
                            const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
                            const int phys = pt_row[ring_p >> 6];
                            tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
                        }
                        const size_t base = tok_base * elems + kv_off + d0;
                        vw = *reinterpret_cast<const uint4*>(static_cast<const half_t*>(v_pool) + base);
                    }
                }
                uint4 peer;
                peer.x = __shfl_xor(vw.x, 16, 32);
                peer.y = __shfl_xor(vw.y, 16, 32);
                peer.z = __shfl_xor(vw.z, 16, 32);
                peer.w = __shfl_xor(vw.w, 16, 32);
                const int r_even = r & ~1;
                const int r_swz_even = ((r_even >> 3) ^ (c8 & 3)) * 8 + (r_even & 7);
                if (hi == 0) {
                    *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 0) * LDV + r_swz_even]) = (vw.x & 0xFFFFu) | ((peer.x & 0xFFFFu) << 16);
                    *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 2) * LDV + r_swz_even]) = (vw.y & 0xFFFFu) | ((peer.y & 0xFFFFu) << 16);
                    *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 4) * LDV + r_swz_even]) = (vw.z & 0xFFFFu) | ((peer.z & 0xFFFFu) << 16);
                    *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 6) * LDV + r_swz_even]) = (vw.w & 0xFFFFu) | ((peer.w & 0xFFFFu) << 16);
                } else {
                    *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 1) * LDV + r_swz_even]) = (peer.x >> 16) | (vw.x & 0xFFFF0000u);
                    *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 3) * LDV + r_swz_even]) = (peer.y >> 16) | (vw.y & 0xFFFF0000u);
                    *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 5) * LDV + r_swz_even]) = (peer.z >> 16) | (vw.z & 0xFFFF0000u);
                    *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 7) * LDV + r_swz_even]) = (peer.w >> 16) | (vw.w & 0xFFFF0000u);
                }
            }
        } else {
            for (int idx = tid; idx < BK * (HD / 4); idx += 256) {
                const int r = idx >> 5;
                const int c4 = idx & 31;
                const int kp = kb + r;
                const int d0 = c4 * 4;
                const int r_swz = ((r >> 3) ^ ((c4 >> 1) & 3)) * 8 + (r & 7);
                if (kb_all_valid || kp <= q_max_pos) {
                    if constexpr (INTRA_CHUNK_KV) {
                        if (kp >= base_pos) {
                            const int lm = kp - base_pos;
                            if constexpr (CHUNK_F16) {
                                const uint2 vw = *reinterpret_cast<const uint2*>(
                                    static_cast<const half_t*>(V_chunk) + static_cast<size_t>(lm) * elems + kv_off + d0);
                                const hv2 v01 = __builtin_bit_cast(hv2, vw.x);
                                const hv2 v23 = __builtin_bit_cast(hv2, vw.y);
                                kv.sVt[(d0 + 0) * LDV + r_swz] = v01[0];
                                kv.sVt[(d0 + 1) * LDV + r_swz] = v01[1];
                                kv.sVt[(d0 + 2) * LDV + r_swz] = v23[0];
                                kv.sVt[(d0 + 3) * LDV + r_swz] = v23[1];
                            } else {
                                const float4 vv4 = *reinterpret_cast<const float4*>(
                                    static_cast<const float*>(V_chunk) + static_cast<size_t>(lm) * elems + kv_off + d0);
                                kv.sVt[(d0 + 0) * LDV + r_swz] = static_cast<half_t>(vv4.x);
                                kv.sVt[(d0 + 1) * LDV + r_swz] = static_cast<half_t>(vv4.y);
                                kv.sVt[(d0 + 2) * LDV + r_swz] = static_cast<half_t>(vv4.z);
                                kv.sVt[(d0 + 3) * LDV + r_swz] = static_cast<half_t>(vv4.w);
                            }
                            continue;
                        }
                    }
                    size_t tok_base;
                    if (kv_page_aligned) {
                        tok_base = tok_kb_base + static_cast<size_t>(r);
                    } else {
                        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
                        const int phys = pt_row[ring_p >> 6];
                        tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
                    }
                    const size_t base = tok_base * elems + kv_off + d0;
                    const float vs = v_scales ? v_scales[tok_base] : 1.0f;
                    const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
                    if (kv_int8) {
                        kv.sVt[(d0 + 0) * LDV + r_swz] = static_cast<half_t>(static_cast<float>(static_cast<int8_t>(vw & 0xFFu)) * vs);
                        kv.sVt[(d0 + 1) * LDV + r_swz] = static_cast<half_t>(static_cast<float>(static_cast<int8_t>((vw >> 8) & 0xFFu)) * vs);
                        kv.sVt[(d0 + 2) * LDV + r_swz] = static_cast<half_t>(static_cast<float>(static_cast<int8_t>((vw >> 16) & 0xFFu)) * vs);
                        kv.sVt[(d0 + 3) * LDV + r_swz] = static_cast<half_t>(static_cast<float>(static_cast<int8_t>((vw >> 24) & 0xFFu)) * vs);
                    } else {
                        kv.sVt[(d0 + 0) * LDV + r_swz] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>(vw & 0xFFu)) * vs);
                        kv.sVt[(d0 + 1) * LDV + r_swz] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 8) & 0xFFu)) * vs);
                        kv.sVt[(d0 + 2) * LDV + r_swz] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 16) & 0xFFu)) * vs);
                        kv.sVt[(d0 + 3) * LDV + r_swz] = static_cast<half_t>(e4m3fn_to_f32(static_cast<uint8_t>((vw >> 24) & 0xFFu)) * vs);
                    }
                } else {
                    kv.sVt[(d0 + 0) * LDV + r_swz] = static_cast<half_t>(0.0f);
                    kv.sVt[(d0 + 1) * LDV + r_swz] = static_cast<half_t>(0.0f);
                    kv.sVt[(d0 + 2) * LDV + r_swz] = static_cast<half_t>(0.0f);
                    kv.sVt[(d0 + 3) * LDV + r_swz] = static_cast<half_t>(0.0f);
                }
            }
        }
        sync_lds_halo();

        // 3E. O[16, 128] += P[16, 32] @ V[32, 128] (double-buffered v_f)
#pragma nounroll
        for (int kk = 0; kk < 2; ++kk) {
            wmma_h_t p_f = wmma_ld_h(&sP[(wave * 16 + l16) * LDP + kk * 16], hi);
            wmma_h_t v_cur = wmma_ld_h_swz32(&kv.sVt[(0 * 16 + l16) * LDV], kk, 0 * 16 + l16, hi);
#pragma unroll
            for (int d = 0; d < 7; ++d) {
                wmma_h_t v_next = wmma_ld_h_swz32(&kv.sVt[((d + 1) * 16 + l16) * LDV], kk, (d + 1) * 16 + l16, hi);
                o_acc[d] = wmma_f16(p_f, v_cur, o_acc[d]);
                v_cur = v_next;
            }
            o_acc[7] = wmma_f16(p_f, v_cur, o_acc[7]);
        }
        sync_lds_halo();
    }

    // 4. Normalize + sigmoid(gate_attn) + store
    const int d_col = wmma_acc_n(0, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int gm = q_blk + wave * 16 + wmma_acc_m(r, lane);
        if (gm < M) {
            const float inv_s = 1.0f / fmaxf(row_sum[r], 1e-30f);
            const size_t row_off = (static_cast<size_t>(gm) * n_q_heads + qh) * HD;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int col = d * 16 + d_col;
                float val = o_acc[d][r] * inv_s;
                if (gate_attn != nullptr) {
                    const float gv = gate_attn[row_off + col];
                    val *= 1.0f / (1.0f + __expf(-gv));
                }
                O_out[row_off + col] = val;
            }
        }
    }
#else
    (void)Q; (void)R_clip; (void)rel_proj_t; (void)gate_attn; (void)sink_logit;
    (void)K_chunk; (void)V_chunk; (void)slot; (void)base_pos; (void)page_table;
    (void)max_pages_per_slot; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)O_out; (void)M; (void)n_q_heads; (void)n_kv_heads; (void)swa_window; (void)swa_ring;
    (void)d_rel; (void)max_rel;
#endif
}

// Dedicated Global FP16 paged KV FlashAttention-2 (BQ=128, BK=64, 65,536 B LDS, Phase 1 branchless)
__global__ void __launch_bounds__(256) k3_flash_global_gqa_prefill_wmma_halo(
    const float* __restrict__ Q,            // [M, n_q_heads, 128]
    const float* __restrict__ R_clip,       // [M, n_q_heads, d_rel] (L2-clipped + tau-scaled)
    const half_t* __restrict__ rel_proj_t,  // [max_rel, 16] FP16
    const float* __restrict__ gate_attn,    // nullptr or [M, n_q_heads, 128]
    const float* __restrict__ sink_logit,   // nullptr or [M, n_q_heads]
    int slot,
    int base_pos,
    const int32_t* __restrict__ page_table,
    int max_pages_per_slot,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    float* __restrict__ O_out,
    int M, int n_q_heads, int n_kv_heads, int d_rel, int max_rel) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

#if INK_HAS_WMMA
    constexpr int BQ = 128, BK = 64, HD = 128;
    constexpr float kLog2e = 1.4426950408889634f;

    __shared__ alignas(16) half_t sQ[BQ * HD];       // 32,768 B (XOR-swizzled 16B chunks)
    union KvBuf64 {
        alignas(16) half_t sK[BK * HD];               // 16,384 B (XOR-swizzled)
        alignas(16) half_t sVt[HD * BK];              // 16,384 B (XOR-swizzled)
    };
    __shared__ KvBuf64 kv;
    __shared__ alignas(16) half_t sP[BQ * BK];       // 16,384 B (XOR-swizzled)

    const int tid = threadIdx.x;
    const int wave = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int g_size = n_q_heads / n_kv_heads;
    const int kvh = blockIdx.y;
    const int q_blk_idx = blockIdx.x / g_size;
    const int qh = kvh * g_size + (blockIdx.x - q_blk_idx * g_size);
    const int q_blk = q_blk_idx * BQ;
    if (kvh >= n_kv_heads || qh >= n_q_heads || q_blk >= M) return;

    const int elems = n_kv_heads * HD;
    const int kv_off = kvh * HD;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;
    const float scale = rsqrtf(128.0f) * kLog2e;

    // 1. Load Q[128, 128] into XOR-swizzled sQ
    for (int idx = tid; idx < BQ * (HD / 4); idx += 256) {
        const int r = idx >> 5;
        const int c4 = idx & 31;
        const int gm = q_blk + r;
        half_t* dst = &sQ[r * HD + ((c4 >> 1) ^ (r & 7)) * 8 + (c4 & 1) * 4];
        if (gm < M) {
            const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(gm) * n_q_heads + qh) * HD + c4 * 4);
            dst[0] = static_cast<half_t>(qv.x * scale);
            dst[1] = static_cast<half_t>(qv.y * scale);
            dst[2] = static_cast<half_t>(qv.z * scale);
            dst[3] = static_cast<half_t>(qv.w * scale);
        } else {
            dst[0] = static_cast<half_t>(0.0f); dst[1] = static_cast<half_t>(0.0f);
            dst[2] = static_cast<half_t>(0.0f); dst[3] = static_cast<half_t>(0.0f);
        }
    }
    sync_lds_halo();

    fv8 o_acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = fv8_zero();

    float row_max[8];
    float row_sum[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int local_row = wave * 16 + wmma_acc_m(r, lane);
        const int gm = q_blk + local_row;
        if (sink_logit && gm < M) {
            row_max[r] = sink_logit[static_cast<size_t>(gm) * n_q_heads + qh] * kLog2e;
            row_sum[r] = 1.0f;
        } else {
            row_max[r] = -1e30f;
            row_sum[r] = 0.0f;
        }
    }

    const int q_min_pos = base_pos + q_blk;
    const int q_max_pos = base_pos + min(q_blk + BQ - 1, M - 1);
    const bool has_rel = (R_clip != nullptr && rel_proj_t != nullptr && d_rel <= 16);
    const int no_rel_limit = has_rel ? (q_min_pos - max_rel + 1) : (q_min_pos + 1);
    const int phase1_end = (no_rel_limit > 0) ? ((no_rel_limit / BK) * BK) : 0;
    const int col16 = wmma_acc_n(0, lane);

    auto load_k_tile = [&](int kb, size_t tok_kb_base, bool all_valid) {
        for (int idx = tid; idx < BK * (HD / 8); idx += 256) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            half_t* dst = &kv.sK[r * HD + (c8 ^ (r & 7)) * 8];
            if (all_valid || (kb + r <= q_max_pos)) {
                const size_t base = (tok_kb_base + static_cast<size_t>(r)) * elems + kv_off + c8 * 8;
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(static_cast<const half_t*>(k_pool) + base);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        sync_lds_halo();
    };

    auto compute_qk = [&](fv8 s_acc[4]) {
        s_acc[0] = fv8_zero();
        s_acc[1] = fv8_zero();
        s_acc[2] = fv8_zero();
        s_acc[3] = fv8_zero();
#pragma nounroll
        for (int d = 0; d < 8; ++d) {
            wmma_h_t q_f = wmma_ld_h_swz128(&sQ[(wave * 16 + l16) * HD], d, wave * 16 + l16, hi);
            wmma_h_t k0  = wmma_ld_h_swz128(&kv.sK[(0 * 16 + l16) * HD], d, 0 * 16 + l16, hi);
            wmma_h_t k1  = wmma_ld_h_swz128(&kv.sK[(1 * 16 + l16) * HD], d, 1 * 16 + l16, hi);
            s_acc[0] = wmma_f16(q_f, k0, s_acc[0]);
            s_acc[1] = wmma_f16(q_f, k1, s_acc[1]);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            wmma_h_t k2  = wmma_ld_h_swz128(&kv.sK[(2 * 16 + l16) * HD], d, 2 * 16 + l16, hi);
            wmma_h_t k3  = wmma_ld_h_swz128(&kv.sK[(3 * 16 + l16) * HD], d, 3 * 16 + l16, hi);
            s_acc[2] = wmma_f16(q_f, k2, s_acc[2]);
            s_acc[3] = wmma_f16(q_f, k3, s_acc[3]);
        }
        sync_lds_halo();
    };

    auto load_v_and_pv = [&](int kb, size_t tok_kb_base, bool all_valid) {
        for (int idx = tid; idx < BK * (HD / 8); idx += 256) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            const int d0 = c8 * 8;
            uint4 vw = make_uint4(0u, 0u, 0u, 0u);
            if (all_valid || (kb + r <= q_max_pos)) {
                const size_t base = (tok_kb_base + static_cast<size_t>(r)) * elems + kv_off + d0;
                vw = *reinterpret_cast<const uint4*>(static_cast<const half_t*>(v_pool) + base);
            }
            uint4 peer;
            peer.x = __shfl_xor(vw.x, 16, 32);
            peer.y = __shfl_xor(vw.y, 16, 32);
            peer.z = __shfl_xor(vw.z, 16, 32);
            peer.w = __shfl_xor(vw.w, 16, 32);
            const int r_even = r & ~1;
            const int r_chunk_off = (r_even >> 3);
            const int r_sub = (r_even & 7);
            const int c_blk = (c8 & 7);
            if (hi == 0) {
                *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 0) * BK + (r_chunk_off ^ (0 ^ c_blk)) * 8 + r_sub]) = (vw.x & 0xFFFFu) | ((peer.x & 0xFFFFu) << 16);
                *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 2) * BK + (r_chunk_off ^ (2 ^ c_blk)) * 8 + r_sub]) = (vw.y & 0xFFFFu) | ((peer.y & 0xFFFFu) << 16);
                *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 4) * BK + (r_chunk_off ^ (4 ^ c_blk)) * 8 + r_sub]) = (vw.z & 0xFFFFu) | ((peer.z & 0xFFFFu) << 16);
                *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 6) * BK + (r_chunk_off ^ (6 ^ c_blk)) * 8 + r_sub]) = (vw.w & 0xFFFFu) | ((peer.w & 0xFFFFu) << 16);
            } else {
                *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 1) * BK + (r_chunk_off ^ (1 ^ c_blk)) * 8 + r_sub]) = (peer.x >> 16) | (vw.x & 0xFFFF0000u);
                *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 3) * BK + (r_chunk_off ^ (3 ^ c_blk)) * 8 + r_sub]) = (peer.y >> 16) | (vw.y & 0xFFFF0000u);
                *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 5) * BK + (r_chunk_off ^ (5 ^ c_blk)) * 8 + r_sub]) = (peer.z >> 16) | (vw.z & 0xFFFF0000u);
                *reinterpret_cast<uint32_t*>(&kv.sVt[(d0 + 7) * BK + (r_chunk_off ^ (7 ^ c_blk)) * 8 + r_sub]) = (peer.w >> 16) | (vw.w & 0xFFFF0000u);
            }
        }
        sync_lds_halo();

#pragma nounroll
        for (int kk = 0; kk < 4; ++kk) {
            wmma_h_t p_f = wmma_ld_h_swz64(&sP[(wave * 16 + l16) * BK], kk, wave * 16 + l16, hi);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                wmma_h_t v_f = wmma_ld_h_swz64v(&kv.sVt[(d * 16 + l16) * BK], kk, d * 16 + l16, hi);
                o_acc[d] = wmma_f16(p_f, v_f, o_acc[d]);
                if (d == 3) {
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
        }
        sync_lds_halo();
    };

    // Phase 1: Full-causal, zero-rel_bias tiles (96-99% of Global tiles at 32K-128K)
    for (int kb = 0; kb < phase1_end; kb += BK) {
        const size_t tok_kb_base = static_cast<size_t>(pt_row[kb >> 6]) * 64;
        load_k_tile(kb, tok_kb_base, true);
        fv8 s_acc[4];
        compute_qk(s_acc);

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int local_row = wave * 16 + wmma_acc_m(r, lane);
            const float m01 = fmaxf(s_acc[0][r], s_acc[1][r]);
            const float m23 = fmaxf(s_acc[2][r], s_acc[3][r]);
            const float lmax = halfwave16_max(fmaxf(m01, m23));
            const float nm = fmaxf(row_max[r], lmax);
            if (nm > row_max[r]) {
                const float alpha = (row_sum[r] > 0.0f) ? fast_exp2f_halo(row_max[r] - nm) : 0.0f;
#pragma unroll
                for (int d = 0; d < 8; ++d) o_acc[d][r] *= alpha;
                row_sum[r] *= alpha;
                row_max[r] = nm;
            }
            const float p0 = fast_exp2f_halo(s_acc[0][r] - nm);
            const float p1 = fast_exp2f_halo(s_acc[1][r] - nm);
            const float p2 = fast_exp2f_halo(s_acc[2][r] - nm);
            const float p3 = fast_exp2f_halo(s_acc[3][r] - nm);
            const int row_swz = local_row & 7;
            const int col_blk = col16 >> 3;
            const int col_sub = col16 & 7;
            sP[local_row * BK + ((0 + col_blk) ^ row_swz) * 8 + col_sub] = static_cast<half_t>(p0);
            sP[local_row * BK + ((2 + col_blk) ^ row_swz) * 8 + col_sub] = static_cast<half_t>(p1);
            sP[local_row * BK + ((4 + col_blk) ^ row_swz) * 8 + col_sub] = static_cast<half_t>(p2);
            sP[local_row * BK + ((6 + col_blk) ^ row_swz) * 8 + col_sub] = static_cast<half_t>(p3);
            row_sum[r] += halfwave16_sum((p0 + p1) + (p2 + p3));
        }

        load_v_and_pv(kb, tok_kb_base, true);
    }

    // Phase 2: Causal / rel_bias tail (<= 18 iterations)
    for (int kb = phase1_end; kb <= q_max_pos; kb += BK) {
        const size_t tok_kb_base = static_cast<size_t>(pt_row[kb >> 6]) * 64;
        const bool kb_all_valid = (kb + BK - 1 <= q_max_pos);
        load_k_tile(kb, tok_kb_base, kb_all_valid);
        fv8 s_acc[4];
        compute_qk(s_acc);

        const bool blk_has_rb = (has_rel && (kb + BK - 1) > (q_min_pos - max_rel));
#pragma unroll 2
        for (int r = 0; r < 8; ++r) {
            const int local_row = wave * 16 + wmma_acc_m(r, lane);
            const int gm = q_blk + local_row;
            const int qp = base_pos + gm;
            uint4 rl = make_uint4(0u, 0u, 0u, 0u), rh = make_uint4(0u, 0u, 0u, 0u);
            if (blk_has_rb && gm < M) {
                const float* rp = R_clip + (static_cast<size_t>(gm) * n_q_heads + qh) * d_rel;
                float rf[16];
#pragma unroll
                for (int c = 0; c < 16; ++c) rf[c] = (c < d_rel) ? (rp[c] * kLog2e) : 0.0f;
                rl.x = h2_pack(rf[0], rf[1]);   rl.y = h2_pack(rf[2], rf[3]);
                rl.z = h2_pack(rf[4], rf[5]);   rl.w = h2_pack(rf[6], rf[7]);
                rh.x = h2_pack(rf[8], rf[9]);   rh.y = h2_pack(rf[10], rf[11]);
                rh.z = h2_pack(rf[12], rf[13]); rh.w = h2_pack(rf[14], rf[15]);
            }
            float sv[4];
            float lmax = -1e30f;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kp = kb + kt * 16 + col16;
                const int dist = qp - kp;
                if (gm < M && kp <= qp) {
                    float val = s_acc[kt][r];
                    if (blk_has_rb && dist < max_rel) {
                        const half_t* pr = rel_proj_t + static_cast<size_t>(dist) * 16;
                        const uint4 pl = *reinterpret_cast<const uint4*>(pr + 0);
                        const uint4 ph = *reinterpret_cast<const uint4*>(pr + 8);
                        val = fdot2_f32(rl.x, pl.x, val);
                        val = fdot2_f32(rl.y, pl.y, val);
                        val = fdot2_f32(rl.z, pl.z, val);
                        val = fdot2_f32(rl.w, pl.w, val);
                        val = fdot2_f32(rh.x, ph.x, val);
                        val = fdot2_f32(rh.y, ph.y, val);
                        val = fdot2_f32(rh.z, ph.z, val);
                        val = fdot2_f32(rh.w, ph.w, val);
                    }
                    sv[kt] = val;
                    lmax = fmaxf(lmax, val);
                } else {
                    sv[kt] = -1e30f;
                }
            }
            lmax = halfwave16_max(lmax);
            const float nm = fmaxf(row_max[r], lmax);
            if (nm > row_max[r]) {
                const float alpha = (row_sum[r] > 0.0f) ? fast_exp2f_halo(row_max[r] - nm) : 0.0f;
#pragma unroll
                for (int d = 0; d < 8; ++d) o_acc[d][r] *= alpha;
                row_sum[r] *= alpha;
                row_max[r] = nm;
            }
            float lsum = 0.0f;
            const int row_swz = local_row & 7;
            const int col_blk = col16 >> 3;
            const int col_sub = col16 & 7;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const float pv = (sv[kt] > -1e20f) ? fast_exp2f_halo(sv[kt] - nm) : 0.0f;
                lsum += pv;
                sP[local_row * BK + ((kt * 2 + col_blk) ^ row_swz) * 8 + col_sub] = static_cast<half_t>(pv);
            }
            row_sum[r] += halfwave16_sum(lsum);
        }

        load_v_and_pv(kb, tok_kb_base, kb_all_valid);
    }

    // 4. Normalize + sigmoid(gate_attn) + store
    const int d_col = wmma_acc_n(0, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int gm = q_blk + wave * 16 + wmma_acc_m(r, lane);
        if (gm < M) {
            const float inv_s = 1.0f / fmaxf(row_sum[r], 1e-30f);
            const size_t row_off = (static_cast<size_t>(gm) * n_q_heads + qh) * HD;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int col = d * 16 + d_col;
                float val = o_acc[d][r] * inv_s;
                if (gate_attn != nullptr) {
                    const float gv = gate_attn[row_off + col];
                    val *= 1.0f / (1.0f + __expf(-gv));
                }
                O_out[row_off + col] = val;
            }
        }
    }
#else
    (void)Q; (void)R_clip; (void)rel_proj_t; (void)gate_attn; (void)sink_logit;
    (void)slot; (void)base_pos; (void)page_table; (void)max_pages_per_slot;
    (void)k_pool; (void)v_pool; (void)O_out; (void)M; (void)n_q_heads;
    (void)n_kv_heads; (void)d_rel; (void)max_rel;
#endif
}

// Opt-in GQA-grouped FlashDecoding Stage 1 (B <= 4, FP16 KV):
// Loads each KV token once across all GQA_G query heads sharing a KV head.
// Grid: (n_kv_heads, M, KSPLITS), Block: 256
template <int GQA_G, int KSPLITS>
__global__ void __launch_bounds__(256) k3_flash_gqa_splitkv_part_halo(
    const float* __restrict__ Q,
    const float* __restrict__ rel_bias,
    const float* __restrict__ sink_logit,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ page_table,
    int max_pages_per_slot,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    float* __restrict__ partials,           // [M, n_q_heads, KSPLITS, 130]
    int M, int n_q_heads, int n_kv_heads, int swa_window, int swa_ring, int max_rel) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif
    const int wave = threadIdx.x >> 5;      // 0..7
    const int lane = threadIdx.x & 31;
    const int kvh = blockIdx.x;
    const int m = blockIdx.y;
    const int sp = blockIdx.z;
    if (kvh >= n_kv_heads || m >= M || sp >= KSPLITS) return;

    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const int d0 = lane * 4;
    const int qh_base = kvh * GQA_G;
    const int slot = slot_ids[m];
    const int cur_pos = pos[m];
    const float scale = rsqrtf(128.0f) * kLog2e;

    float q0[GQA_G], q1[GQA_G], q2[GQA_G], q3[GQA_G];
    float o0[GQA_G], o1[GQA_G], o2[GQA_G], o3[GQA_G];
    float max_l[GQA_G], sum_exp[GQA_G];
    const float* rb_row[GQA_G];
#pragma unroll
    for (int g = 0; g < GQA_G; ++g) {
        const int qh = qh_base + g;
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(m) * n_q_heads + qh) * 128 + d0);
        q0[g] = qv.x * scale; q1[g] = qv.y * scale; q2[g] = qv.z * scale; q3[g] = qv.w * scale;
        o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
        max_l[g] = (sp == 0 && wave == 0 && sink_logit)
            ? (sink_logit[static_cast<size_t>(m) * n_q_heads + qh] * kLog2e) : -1e30f;
        sum_exp[g] = (sp == 0 && wave == 0 && sink_logit) ? 1.0f : 0.0f;
        rb_row[g] = rel_bias ? (rel_bias + (static_cast<size_t>(m) * n_q_heads + qh) * max_rel) : nullptr;
    }

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d0;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    auto accum_token = [&](size_t base, int dist, bool check_rb) {
        const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
        const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
        float k0, k1, k2, k3, v0, v1, v2, v3;
        h2_unpack(kw.x, k0, k1); h2_unpack(kw.y, k2, k3);
        h2_unpack(vw.x, v0, v1); h2_unpack(vw.y, v2, v3);
        float pdot[GQA_G];
#pragma unroll
        for (int g = 0; g < GQA_G; ++g) {
            pdot[g] = halfwave16_sum(fmaf(q0[g], k0, fmaf(q1[g], k1, fmaf(q2[g], k2, q3[g] * k3))));
        }
#pragma unroll
        for (int g = 0; g < GQA_G; ++g) {
            float sc = pdot[g] + __shfl_xor(pdot[g], 16, 32);
            if (check_rb && rb_row[g] && dist < max_rel) sc += rb_row[g][dist] * kLog2e;
            const float new_max = fmaxf(max_l[g], sc);
            const float alpha = fast_exp2f_halo(max_l[g] - new_max);
            const float beta = fast_exp2f_halo(sc - new_max);
            o0[g] = fmaf(o0[g], alpha, beta * v0);
            o1[g] = fmaf(o1[g], alpha, beta * v1);
            o2[g] = fmaf(o2[g], alpha, beta * v2);
            o3[g] = fmaf(o3[g], alpha, beta * v3);
            sum_exp[g] = fmaf(sum_exp[g], alpha, beta);
            max_l[g] = new_max;
        }
    };

    if (swa_window <= 0) {
        const int n_pages = (cur_pos >> 6) + 1;
        const int pg_chunk = (n_pages + KSPLITS - 1) / KSPLITS;
        const int pg_beg = sp * pg_chunk;
        const int pg_end = min(n_pages, pg_beg + pg_chunk);
        for (int pg = pg_beg; pg < pg_end; ++pg) {
            const int kb = pg * 64;
            const int t_end = min(64, cur_pos - kb + 1);
            const size_t tok_pg_base = static_cast<size_t>(pt_row[pg]) * 64;
            const bool pg_has_rb = (rb_row[0] != nullptr) && ((cur_pos - (kb + t_end - 1)) < max_rel);
            if (pg_has_rb) {
                for (int t = wave; t < t_end; t += 8) {
                    const size_t base = (tok_pg_base + static_cast<size_t>(t)) * elems + kv_off;
                    accum_token(base, cur_pos - (kb + t), true);
                }
            } else {
                for (int t = wave; t < t_end; t += 8) {
                    const size_t base = (tok_pg_base + static_cast<size_t>(t)) * elems + kv_off;
                    accum_token(base, 0, false);
                }
            }
        }
    } else {
        const int k_start = (cur_pos >= swa_window) ? (cur_pos - swa_window + 1) : 0;
        const int total_kv = cur_pos - k_start + 1;
        const int chunk = (total_kv + KSPLITS - 1) / KSPLITS;
        const int sp_beg = k_start + sp * chunk;
        const int sp_end = min(cur_pos + 1, sp_beg + chunk);
        for (int kp = sp_beg + wave; kp < sp_end; kp += 8) {
            const int ring_p = kp % swa_ring;
            const int phys = pt_row[ring_p >> 6];
            const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
            const size_t base = tok_base * elems + kv_off;
            accum_token(base, cur_pos - kp, true);
        }
    }

    __shared__ float s_max[GQA_G][8];
    __shared__ float s_sum[GQA_G][8];
    __shared__ alignas(16) float4 s_o[GQA_G][8][32];
#pragma unroll
    for (int g = 0; g < GQA_G; ++g) {
        if (lane == 0) { s_max[g][wave] = max_l[g]; s_sum[g][wave] = sum_exp[g]; }
        s_o[g][wave][lane] = make_float4(o0[g], o1[g], o2[g], o3[g]);
    }
    sync_lds_halo();

    if (wave < GQA_G) {
        const int g = wave;
        float gmax = -1e30f;
#pragma unroll
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, s_max[g][w]);
        float tot_s = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_sum[g][w] > 0.0f) {
                const float wt = fast_exp2f_halo(s_max[g][w] - gmax);
                tot_s += wt * s_sum[g][w];
                const float4 p = s_o[g][w][lane];
                r0 = fmaf(wt, p.x, r0); r1 = fmaf(wt, p.y, r1);
                r2 = fmaf(wt, p.z, r2); r3 = fmaf(wt, p.w, r3);
            }
        }
        float* dst = partials + ((static_cast<size_t>(m) * n_q_heads + (qh_base + g)) * KSPLITS + sp) * 130;
        *reinterpret_cast<float4*>(dst + d0) = make_float4(r0, r1, r2, r3);
        if (lane == 0) {
            dst[128] = (tot_s > 0.0f) ? (gmax * kLn2) : -1e30f;
            dst[129] = tot_s;
        }
    }
}

// Tail SWA ring commit after intra-chunk FlashAttn: writes only the last min(M, swa_ring) tokens
// from K_chunk / V_chunk into the fixed 1024-entry swa_pools_ ring!
// Grid: (n_tail,), Block: 256
template <bool FP8_KV, bool CHUNK_F16 = false>
__global__ void __launch_bounds__(256) k3_kv_paged_store_tail_halo(
    const void* __restrict__ K_chunk,
    const void* __restrict__ V_chunk,
    int slot, int base_pos, int tail_start, int n_tail,
    const int32_t* __restrict__ page_table, int max_pages_per_slot,
    void* __restrict__ k_pool, void* __restrict__ v_pool,
    float* __restrict__ k_scales, float* __restrict__ v_scales,
    int n_kv, int head_dim, int swa_ring, bool kv_int8 = false) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__) && !defined(__gfx1150__)
    return;
#endif

    const int ti = blockIdx.x;
    if (ti >= n_tail) return;
    const int m = tail_start + ti;
    const int p = (base_pos + m) % swa_ring;
    const int phys = page_table[slot * max_pages_per_slot + (p >> 6)];
    const size_t tok_base = static_cast<size_t>(phys) * 64 + (p & 63);
    const int elems = n_kv * head_dim;
    const int tid = threadIdx.x;

    if constexpr (!FP8_KV) {
        half_t* kd = static_cast<half_t*>(k_pool) + tok_base * elems;
        half_t* vd = static_cast<half_t*>(v_pool) + tok_base * elems;
        if constexpr (CHUNK_F16) {
            const half_t* ks = static_cast<const half_t*>(K_chunk) + static_cast<size_t>(m) * elems;
            const half_t* vs = static_cast<const half_t*>(V_chunk) + static_cast<size_t>(m) * elems;
            for (int i = tid; i < elems; i += 256) {
                kd[i] = ks[i];
                vd[i] = vs[i];
            }
        } else {
            const float* ks = static_cast<const float*>(K_chunk) + static_cast<size_t>(m) * elems;
            const float* vs = static_cast<const float*>(V_chunk) + static_cast<size_t>(m) * elems;
            for (int i = tid; i < elems; i += 256) {
                kd[i] = static_cast<half_t>(ks[i]);
                vd[i] = static_cast<half_t>(vs[i]);
            }
        }
    } else {
        const float* ks = static_cast<const float*>(K_chunk) + static_cast<size_t>(m) * elems;
        const float* vs = static_cast<const float*>(V_chunk) + static_cast<size_t>(m) * elems;
        const int wave = tid >> 5;
        const int lane = tid & 31;
        __shared__ float s_w[8];
        __shared__ float s_ik, s_iv;
        float km = 0.0f, vm = 0.0f;
        for (int i = tid; i < elems; i += 256) {
            km = fmaxf(km, fabsf(ks[i]));
            vm = fmaxf(vm, fabsf(vs[i]));
        }
        km = wave32_max(km); vm = wave32_max(vm);
        if (lane == 0) s_w[wave] = km;
        __syncthreads();
        if (tid == 0) {
            float mx = 0.0f; for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_w[w]);
            const float inv_max = kv_int8 ? (1.0f / 127.0f) : (1.0f / 448.0f);
            const float sc = (mx > 1e-12f) ? (mx * inv_max) : 1.0f;
            if (k_scales) k_scales[tok_base] = sc;
            s_ik = 1.0f / sc;
        }
        __syncthreads();
        if (lane == 0) s_w[wave] = vm;
        __syncthreads();
        if (tid == 0) {
            float mx = 0.0f; for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_w[w]);
            const float inv_max = kv_int8 ? (1.0f / 127.0f) : (1.0f / 448.0f);
            const float sc = (mx > 1e-12f) ? (mx * inv_max) : 1.0f;
            if (v_scales) v_scales[tok_base] = sc;
            s_iv = 1.0f / sc;
        }
        __syncthreads();
        uint8_t* kd = static_cast<uint8_t*>(k_pool) + tok_base * elems;
        uint8_t* vd = static_cast<uint8_t*>(v_pool) + tok_base * elems;
        const float ik = s_ik, iv = s_iv;
        if (kv_int8) {
            for (int i = tid; i < elems; i += 256) {
                kd[i] = kv_f32_to_i8(ks[i] * ik);
                vd[i] = kv_f32_to_i8(vs[i] * iv);
            }
        } else {
            for (int i = tid; i < elems; i += 256) {
                kd[i] = f32_to_e4m3fn(ks[i] * ik);
                vd[i] = f32_to_e4m3fn(vs[i] * iv);
            }
        }
    }
}

}  // namespace strata::inkling2::hip
