// ncx_tp2.cuh - Cleanroom 2-GPU Tensor Parallelism AllReduce & sync transport for NemoChonk (ncx).
//
// Design:
//   - Fast decode / verify path (T <= 32, cols <= 4096): zero-host-sync double-buffered device-side mailbox
//     AllReduce, 100% CUDA Graph capturable with per-row device sequence counters (infinite replay, zero host updates).
//     * Transport::kPeer   (Linux NVLink / verified PCIe P2P): pushes payload + release flag directly into peer VRAM
//       so polling spins strictly on LOCAL VRAM (zero PCIe read polling traffic). Verified at startup with a real
//       cross-GPU AllReduce loopback test; automatically falls back to kPinned if P2P fails.
//     * Transport::kPinned (Windows WDDM / non-P2P Linux / NCX_TP_STAGED=1): zero-host-sync double-buffered
//       mapped pinned host mailbox using coalesced float4 stores/loads + sys-scope acquire/release fences.
//   - ShortcutMoE fusion: allreduce_f32_dual_to_bf16 combines mixer [T, 3072] + disjoint EP-2 routed experts [T, 768]
//     into ONE single cross-GPU handshake (3840 floats -> saves 28 PCIe/NVLink barriers per token).
//   - Bulk prefill path (T > 32): cross-thread P2P or pinned host DMA exchange + vectorized FP32 sum -> BF16.
//   - Strictly commutative IEEE-754 __fadd_rn(a, b) guarantees bit-identical results on both GPUs.
//   - 10-second clock64() watchdog prevents permanent GPU hangs and records sticky status.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#if !defined(STRATA_USE_HIP)

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "ncx_kernels.hpp"

namespace ncx {

enum class Tp2Transport {
    kNone = 0,
    kPeer = 1,
    kPinned = 2,
};

namespace tp2_detail {

// 128-byte cache-line separated per-row signal slot to avoid false sharing across CTAs.
static constexpr int kFlagStrideU32 = 32;
static constexpr int kFastMaxT = 32;
static constexpr int kFastMaxCols = 4096;  // covers 3072 + 768 = 3840 fused ShortcutMoE dual AllReduce

__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    __threadfence_system();
#else
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}

__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __threadfence_system();
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ bool wait_flag_watchdog(const uint32_t* flag_ptr, uint32_t want,
                                                   uint64_t timeout_cycles, uint32_t* status) {
    const uint64_t t0 = clock64();
    uint32_t iters = 0;
    while (ld_acq_sys(flag_ptr) < want) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
        if ((++iters & 1023u) == 0u) {
            if ((uint64_t)(clock64() - t0) > timeout_cycles) {
                atomicOr(status, 1u);
                return false;
            }
        }
    }
    __threadfence_system();
    return true;
}

// Single-tensor device-side AllReduce (T <= 32, cols % 4 == 0, cols <= 4096):
//   dst_peer_box: where THIS rank writes its partial (either peer's VRAM in kPeer, or own pinned host slot in kPinned)
//   src_peer_box: where THIS rank reads peer's partial (either own VRAM in kPeer, or peer's pinned host slot in kPinned)
//   tx_flag:      where THIS rank publishes its seq (either peer's VRAM flag in kPeer, or own pinned host flag in kPinned)
//   rx_flag:      where THIS rank polls peer's seq (either own VRAM flag in kPeer, or peer's pinned host flag in kPinned)
__global__ void __launch_bounds__(256) k_tp2_ar_f32_to_bf16(
    const float* __restrict__ in_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ dst_peer_box,
    const float* __restrict__ src_peer_box,
    uint32_t* __restrict__ tx_flag,
    const uint32_t* __restrict__ rx_flag,
    uint32_t* __restrict__ d_seq,
    uint32_t* __restrict__ h_status,
    int cols,
    uint64_t timeout_cycles) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    __shared__ int s_ok;
    if (tid == 0) {
        const uint32_t next_seq = d_seq[row] + 1u;
        d_seq[row] = next_seq;
        s_seq = next_seq;
        s_ok = 1;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const size_t slot_off = (size_t)(seq & 1u) * (size_t)kFastMaxT * (size_t)kFastMaxCols
                          + (size_t)row * (size_t)kFastMaxCols;
    const float4* in4 = reinterpret_cast<const float4*>(in_f32 + (size_t)row * cols);
    float4* dst4 = reinterpret_cast<float4*>(dst_peer_box + slot_off);
    const int n4 = cols >> 2;

    for (int i = tid; i < n4; i += blockDim.x) {
        __stwt(&dst4[i], in4[i]);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        st_rel_sys(tx_flag + (size_t)row * kFlagStrideU32, seq);
        if (!wait_flag_watchdog(rx_flag + (size_t)row * kFlagStrideU32, seq, timeout_cycles, h_status)) {
            s_ok = 0;
        }
    }
    __syncthreads();
    if (!s_ok) return;

    const float4* peer4 = reinterpret_cast<const float4*>(src_peer_box + slot_off);
    uint2* out2 = reinterpret_cast<uint2*>(out_bf16 + (size_t)row * cols);
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 a = in4[i];
        const float4 b = __ldcv(&peer4[i]);
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(__fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&p0);
        packed.y = *reinterpret_cast<const uint32_t*>(&p1);
        out2[i] = packed;
    }
}

// Fused dual-tensor device-side AllReduce (ShortcutMoE: mixer [T, 3072] + routed experts [T, 768] in ONE handshake!)
__global__ void __launch_bounds__(256) k_tp2_ar_dual_f32_to_bf16(
    const float* __restrict__ in_a,
    __nv_bfloat16* __restrict__ out_a,
    int cols_a,
    const float* __restrict__ in_b,
    __nv_bfloat16* __restrict__ out_b,
    int cols_b,
    float* __restrict__ dst_peer_box,
    const float* __restrict__ src_peer_box,
    uint32_t* __restrict__ tx_flag,
    const uint32_t* __restrict__ rx_flag,
    uint32_t* __restrict__ d_seq,
    uint32_t* __restrict__ h_status,
    uint64_t timeout_cycles) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    __shared__ int s_ok;
    if (tid == 0) {
        const uint32_t next_seq = d_seq[row] + 1u;
        d_seq[row] = next_seq;
        s_seq = next_seq;
        s_ok = 1;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const size_t slot_off = (size_t)(seq & 1u) * (size_t)kFastMaxT * (size_t)kFastMaxCols
                          + (size_t)row * (size_t)kFastMaxCols;
    const float4* in_a4 = reinterpret_cast<const float4*>(in_a + (size_t)row * cols_a);
    const float4* in_b4 = reinterpret_cast<const float4*>(in_b + (size_t)row * cols_b);
    float4* dst4 = reinterpret_cast<float4*>(dst_peer_box + slot_off);
    const int na4 = cols_a >> 2;
    const int nb4 = cols_b >> 2;
    const int tot4 = na4 + nb4;

    for (int i = tid; i < tot4; i += blockDim.x) {
        __stwt(&dst4[i], (i < na4) ? in_a4[i] : in_b4[i - na4]);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        st_rel_sys(tx_flag + (size_t)row * kFlagStrideU32, seq);
        if (!wait_flag_watchdog(rx_flag + (size_t)row * kFlagStrideU32, seq, timeout_cycles, h_status)) {
            s_ok = 0;
        }
    }
    __syncthreads();
    if (!s_ok) return;

    const float4* peer4 = reinterpret_cast<const float4*>(src_peer_box + slot_off);
    uint2* out_a2 = reinterpret_cast<uint2*>(out_a + (size_t)row * cols_a);
    uint2* out_b2 = reinterpret_cast<uint2*>(out_b + (size_t)row * cols_b);
    for (int i = tid; i < tot4; i += blockDim.x) {
        const float4 a = (i < na4) ? in_a4[i] : in_b4[i - na4];
        const float4 b = __ldcv(&peer4[i]);
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(__fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&p0);
        packed.y = *reinterpret_cast<const uint32_t*>(&p1);
        if (i < na4) out_a2[i] = packed;
        else out_b2[i - na4] = packed;
    }
}

__global__ void __launch_bounds__(256) k_tp2_add_f32_to_bf16(
    const float* __restrict__ a, const float* __restrict__ b, __nv_bfloat16* __restrict__ out, size_t n4) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 va = reinterpret_cast<const float4*>(a)[i];
    const float4 vb = reinterpret_cast<const float4*>(b)[i];
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(__fadd_rn(va.x, vb.x), __fadd_rn(va.y, vb.y));
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(__fadd_rn(va.z, vb.z), __fadd_rn(va.w, vb.w));
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&p0);
    packed.y = *reinterpret_cast<const uint32_t*>(&p1);
    reinterpret_cast<uint2*>(out)[i] = packed;
}

// Compute this rank's partial weighted sum over owned routed experts: part[t, 768] (FP32)
__global__ void __launch_bounds__(256) k_tp2_expert_partial_sum(
    const ExpDesc* __restrict__ tab, const int32_t* __restrict__ ids,
    const float* __restrict__ wts, const float* __restrict__ y,
    float* __restrict__ part, int K10) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (tab[ids[p]].base != nullptr) acc = fmaf(y[p * 768 + j], wts[p], acc);
        }
        part[(size_t)t * 768 + j] = acc;
    }
}

__global__ void __launch_bounds__(256) k_tp2_expert_partial_sum_own(
    const uint8_t* __restrict__ own, uint8_t my_rank, const int32_t* __restrict__ ids,
    const float* __restrict__ wts, const float* __restrict__ y,
    float* __restrict__ part, int K10) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (own[ids[p]] == my_rank) acc = fmaf(y[p * 768 + j], wts[p], acc);
        }
        part[(size_t)t * 768 + j] = acc;
    }
}

}  // namespace tp2_detail

class Tp2Comm {
public:
    static constexpr int kFastMaxT = tp2_detail::kFastMaxT;
    static constexpr int kFastMaxCols = tp2_detail::kFastMaxCols;

    ~Tp2Comm() { destroy(); }

    void destroy() {
        if (!inited_) return;
        for (int r = 0; r < 2; ++r) {
            if (cudaSetDevice(dev_[r]) == cudaSuccess) {
                cudaFree(d_peer_box_[r]); d_peer_box_[r] = nullptr;
                cudaFree(d_peer_flag_[r]); d_peer_flag_[r] = nullptr;
                cudaFree(d_seq_[r]); d_seq_[r] = nullptr;
                cudaFree(d_bulk_peer_[r]); d_bulk_peer_[r] = nullptr;
                cudaFree(d_bulk_peer2_[r]); d_bulk_peer2_[r] = nullptr;
            }
            if (h_box_[r]) { cudaFreeHost(h_box_[r]); h_box_[r] = nullptr; }
            if (h_flag_[r]) { cudaFreeHost(h_flag_[r]); h_flag_[r] = nullptr; }
            if (h_bulk_[r]) { cudaFreeHost(h_bulk_[r]); h_bulk_[r] = nullptr; }
            if (h_bulk2_[r]) { cudaFreeHost(h_bulk2_[r]); h_bulk2_[r] = nullptr; }
        }
        if (h_status_) { cudaFreeHost(h_status_); h_status_ = nullptr; }
        inited_ = false;
        transport_ = Tp2Transport::kNone;
    }

    bool init(int dev0, int dev1, int max_bulk_T, bool force_staged, std::string& err) {
        destroy();
        dev_[0] = dev0;
        dev_[1] = dev1;
        max_bulk_T_ = std::max(max_bulk_T, kFastMaxT);
        bulk_cap_floats_ = (size_t)max_bulk_T_ * 3072u;

        int saved_dev = 0;
        (void)cudaGetDevice(&saved_dev);

        auto fail = [&](const std::string& msg) {
            err = msg;
            destroy();
            (void)cudaSetDevice(saved_dev);
            return false;
        };

        const size_t box_bytes = 2u * (size_t)kFastMaxT * (size_t)kFastMaxCols * sizeof(float);
        const size_t flag_bytes = (size_t)kFastMaxT * (size_t)tp2_detail::kFlagStrideU32 * sizeof(uint32_t);
        const size_t seq_bytes = (size_t)kFastMaxT * sizeof(uint32_t);
        const size_t bulk_bytes = bulk_cap_floats_ * sizeof(float);

        // Allocate mapped pinned host buffers & status (used by kPinned and as fallback / status channel)
        if (cudaHostAlloc((void**)&h_status_, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
            return fail("tp2: cudaHostAlloc h_status failed");
        *h_status_ = 0u;
        for (int r = 0; r < 2; ++r) {
            if (cudaHostAlloc((void**)&h_box_[r], box_bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
                cudaHostAlloc((void**)&h_flag_[r], flag_bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess ||
                cudaHostAlloc((void**)&h_bulk_[r], bulk_bytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc((void**)&h_bulk2_[r], bulk_bytes, cudaHostAllocPortable) != cudaSuccess) {
                return fail("tp2: cudaHostAlloc mailbox/bulk failed");
            }
            std::memset(h_box_[r], 0, box_bytes);
            std::memset(h_flag_[r], 0, flag_bytes);
        }

        // Per-device sequence counters, bulk landing buffers, and clock-rate watchdog thresholds
        for (int r = 0; r < 2; ++r) {
            if (cudaSetDevice(dev_[r]) != cudaSuccess) return fail("tp2: cudaSetDevice failed");
            int clock_khz = 1500000;
            (void)cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev_[r]);
            if (clock_khz < 100000) clock_khz = 1500000;
            timeout_cycles_[r] = (uint64_t)clock_khz * 10000ull;  // ~10 seconds watchdog
            if (cudaMalloc(&d_seq_[r], seq_bytes) != cudaSuccess ||
                cudaMemset(d_seq_[r], 0, seq_bytes) != cudaSuccess ||
                cudaMalloc(&d_bulk_peer_[r], bulk_bytes) != cudaSuccess ||
                cudaMalloc(&d_bulk_peer2_[r], bulk_bytes) != cudaSuccess) {
                return fail("tp2: cudaMalloc d_seq/d_bulk_peer failed");
            }
        }

        // Probe bidirectional P2P unless staged is forced
        bool try_p2p = !force_staged;
        if (const char* env_st = std::getenv("NCX_TP_STAGED")) {
            if (std::atoi(env_st) != 0) try_p2p = false;
        }
        bool p2p_enabled = false;
        if (try_p2p) {
            int c01 = 0, c10 = 0;
            (void)cudaDeviceCanAccessPeer(&c01, dev0, dev1);
            (void)cudaDeviceCanAccessPeer(&c10, dev1, dev0);
            if (c01 && c10) {
                bool ok0 = false, ok1 = false;
                if (cudaSetDevice(dev0) == cudaSuccess) {
                    cudaError_t e = cudaDeviceEnablePeerAccess(dev1, 0);
                    ok0 = (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled);
                    (void)cudaGetLastError();
                }
                if (cudaSetDevice(dev1) == cudaSuccess) {
                    cudaError_t e = cudaDeviceEnablePeerAccess(dev0, 0);
                    ok1 = (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled);
                    (void)cudaGetLastError();
                }
                if (ok0 && ok1) {
                    bool alloc_ok = true;
                    for (int r = 0; r < 2; ++r) {
                        if (cudaSetDevice(dev_[r]) != cudaSuccess ||
                            cudaMalloc(&d_peer_box_[r], box_bytes) != cudaSuccess ||
                            cudaMalloc(&d_peer_flag_[r], flag_bytes) != cudaSuccess ||
                            cudaMemset(d_peer_box_[r], 0, box_bytes) != cudaSuccess ||
                            cudaMemset(d_peer_flag_[r], 0, flag_bytes) != cudaSuccess) {
                            alloc_ok = false;
                        }
                    }
                    p2p_enabled = alloc_ok;
                }
            }
        }

        inited_ = true;
        double lb_ms = 0.0;
        if (p2p_enabled) {
            transport_ = Tp2Transport::kPeer;
            if (!verify_loopback(lb_ms)) {
                std::fprintf(stderr, "[ncx-tp2] WARN: P2P loopback verification failed; falling back to mapped pinned host-bridge\n");
                for (int r = 0; r < 2; ++r) {
                    if (cudaSetDevice(dev_[r]) == cudaSuccess) {
                        cudaFree(d_peer_box_[r]); d_peer_box_[r] = nullptr;
                        cudaFree(d_peer_flag_[r]); d_peer_flag_[r] = nullptr;
                        (void)cudaMemset(d_seq_[r], 0, seq_bytes);
                    }
                }
                *h_status_ = 0u;
                transport_ = Tp2Transport::kPinned;
                if (!verify_loopback(lb_ms)) {
                    return fail("tp2: mapped pinned host-bridge loopback verification failed");
                }
            }
        } else {
            transport_ = Tp2Transport::kPinned;
            if (!verify_loopback(lb_ms)) {
                return fail("tp2: mapped pinned host-bridge loopback verification failed");
            }
        }

        // Reset sequence counters and flags cleanly after loopback test
        reset_counters();
        (void)cudaSetDevice(saved_dev);
        std::fprintf(stderr, "[ncx-tp2] ACTIVE transport=%s (dev%d <-> dev%d, loopback=%.3f ms, verified=OK)\n",
                     transport_name(), dev0, dev1, lb_ms);
        return true;
    }

    Tp2Transport transport() const { return transport_; }
    const char* transport_name() const {
        return transport_ == Tp2Transport::kPeer ? "P2P-direct" :
               (transport_ == Tp2Transport::kPinned ? "pinned-host-bridge" : "none");
    }
    bool is_p2p() const { return transport_ == Tp2Transport::kPeer; }
    bool healthy() const { return !h_status_ || *h_status_ == 0u; }
    int dev(int r) const { return dev_[r]; }

    void allreduce_f32_to_bf16(int rank, const float* d_in, __nv_bfloat16* d_out, int T, int cols, cudaStream_t st) {
        if (T <= kFastMaxT && cols <= kFastMaxCols && (cols & 3) == 0) {
            float* dst_box = nullptr;
            const float* src_box = nullptr;
            uint32_t* tx_flag = nullptr;
            const uint32_t* rx_flag = nullptr;
            uint32_t* d_stat = nullptr;
            resolve_ptrs(rank, dst_box, src_box, tx_flag, rx_flag, d_stat);
            tp2_detail::k_tp2_ar_f32_to_bf16<<<T, 256, 0, st>>>(
                d_in, d_out, dst_box, src_box, tx_flag, rx_flag, d_seq_[rank], d_stat, cols, timeout_cycles_[rank]);
            if (rank == 0) ar_fast_calls_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        allreduce_f32_bulk_to_bf16(rank, d_in, d_out, T, cols, st);
    }

    void allreduce_f32_dual_to_bf16(int rank,
                                    const float* d_a, __nv_bfloat16* d_out_a, int cols_a,
                                    const float* d_b, __nv_bfloat16* d_out_b, int cols_b,
                                    int T, cudaStream_t st) {
        if (T <= kFastMaxT && (cols_a + cols_b) <= kFastMaxCols && ((cols_a | cols_b) & 3) == 0) {
            float* dst_box = nullptr;
            const float* src_box = nullptr;
            uint32_t* tx_flag = nullptr;
            const uint32_t* rx_flag = nullptr;
            uint32_t* d_stat = nullptr;
            resolve_ptrs(rank, dst_box, src_box, tx_flag, rx_flag, d_stat);
            tp2_detail::k_tp2_ar_dual_f32_to_bf16<<<T, 256, 0, st>>>(
                d_a, d_out_a, cols_a, d_b, d_out_b, cols_b,
                dst_box, src_box, tx_flag, rx_flag, d_seq_[rank], d_stat, timeout_cycles_[rank]);
            if (rank == 0) ar_dual_calls_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        allreduce_f32_dual_bulk_to_bf16(rank, d_a, d_out_a, cols_a, d_b, d_out_b, cols_b, T, st);
    }

    // Bulk prefill dual AllReduce (T > 32): exchange mixer + routed partials in ONE pair of barriers
    // (instead of two sequential bulk allreduces), halving stream syncs/barriers for the fused ShortcutMoE pair.
    void allreduce_f32_dual_bulk_to_bf16(int rank,
                                         const float* d_a, __nv_bfloat16* d_out_a, int cols_a,
                                         const float* d_b, __nv_bfloat16* d_out_b, int cols_b,
                                         int T, cudaStream_t st) {
        const int maxc = std::max(cols_a, cols_b);
        const size_t rows_per = std::max<size_t>(1, bulk_cap_floats_ / (size_t)std::max(1, maxc));
        const size_t step = std::min<size_t>((size_t)T, rows_per);
        for (size_t r0 = 0; r0 < (size_t)T; r0 += step) {
            const int rows = (int)std::min<size_t>(step, (size_t)T - r0);
            const size_t na = (size_t)rows * (size_t)cols_a;
            const size_t nb = (size_t)rows * (size_t)cols_b;
            const size_t ba = na * sizeof(float), bb = nb * sizeof(float);
            const float* a_in = d_a + r0 * (size_t)cols_a;
            const float* b_in = d_b + r0 * (size_t)cols_b;
            __nv_bfloat16* a_out = d_out_a + r0 * (size_t)cols_a;
            __nv_bfloat16* b_out = d_out_b + r0 * (size_t)cols_b;
            if (transport_ == Tp2Transport::kPeer) {
                bulk_in_ptr_[rank] = a_in;
                bulk_in_ptr2_[rank] = b_in;
                cudaStreamSynchronize(st);
                bulk_barrier();
                cudaMemcpyPeerAsync(d_bulk_peer_[rank], dev_[rank], bulk_in_ptr_[1 - rank], dev_[1 - rank], ba, st);
                cudaMemcpyPeerAsync(d_bulk_peer2_[rank], dev_[rank], bulk_in_ptr2_[1 - rank], dev_[1 - rank], bb, st);
                const size_t n4a = na >> 2, n4b = nb >> 2;
                tp2_detail::k_tp2_add_f32_to_bf16<<<(unsigned)((n4a + 255) / 256), 256, 0, st>>>(
                    a_in, d_bulk_peer_[rank], a_out, n4a);
                tp2_detail::k_tp2_add_f32_to_bf16<<<(unsigned)((n4b + 255) / 256), 256, 0, st>>>(
                    b_in, d_bulk_peer2_[rank], b_out, n4b);
                cudaStreamSynchronize(st);
                bulk_barrier();
            } else {
                cudaMemcpyAsync(h_bulk_[rank], a_in, ba, cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(h_bulk2_[rank], b_in, bb, cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                bulk_barrier();
                cudaMemcpyAsync(d_bulk_peer_[rank], h_bulk_[1 - rank], ba, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(d_bulk_peer2_[rank], h_bulk2_[1 - rank], bb, cudaMemcpyHostToDevice, st);
                const size_t n4a = na >> 2, n4b = nb >> 2;
                tp2_detail::k_tp2_add_f32_to_bf16<<<(unsigned)((n4a + 255) / 256), 256, 0, st>>>(
                    a_in, d_bulk_peer_[rank], a_out, n4a);
                tp2_detail::k_tp2_add_f32_to_bf16<<<(unsigned)((n4b + 255) / 256), 256, 0, st>>>(
                    b_in, d_bulk_peer2_[rank], b_out, n4b);
                cudaStreamSynchronize(st);
                bulk_barrier();
            }
        }
        if (rank == 0) ar_bulk_calls_.fetch_add(1, std::memory_order_relaxed);
    }

    // Bulk prefill AllReduce (T > 32): synchronized between Rank 0 and Rank 1 threads via two-phase host barrier
    void allreduce_f32_bulk_to_bf16(int rank, const float* d_in, __nv_bfloat16* d_out, int T, int cols, cudaStream_t st) {
        const size_t total = (size_t)T * (size_t)cols;
        const size_t chunk_elems = std::min(bulk_cap_floats_, total);
        for (size_t off = 0; off < total; off += chunk_elems) {
            const size_t n = std::min(chunk_elems, total - off);
            const size_t nb = n * sizeof(float);
            if (transport_ == Tp2Transport::kPeer) {
                // Phase 1: publish input pointer & wait for both ranks to reach barrier with their d_in ready
                bulk_in_ptr_[rank] = d_in + off;
                cudaStreamSynchronize(st);
                bulk_barrier();
                // Phase 2: pull peer's slice directly via P2P DMA into local d_bulk_peer_[rank]
                cudaMemcpyPeerAsync(d_bulk_peer_[rank], dev_[rank], bulk_in_ptr_[1 - rank], dev_[1 - rank], nb, st);
                const size_t n4 = n >> 2;
                tp2_detail::k_tp2_add_f32_to_bf16<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(
                    d_in + off, d_bulk_peer_[rank], d_out + off, n4);
                cudaStreamSynchronize(st);
                bulk_barrier();  // ensure peer finished reading our d_in before caller mutates it
            } else {
                // Pinned host-bridge bulk exchange
                cudaMemcpyAsync(h_bulk_[rank], d_in + off, nb, cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                bulk_barrier();
                cudaMemcpyAsync(d_bulk_peer_[rank], h_bulk_[1 - rank], nb, cudaMemcpyHostToDevice, st);
                const size_t n4 = n >> 2;
                tp2_detail::k_tp2_add_f32_to_bf16<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(
                    d_in + off, d_bulk_peer_[rank], d_out + off, n4);
                cudaStreamSynchronize(st);
                bulk_barrier();
            }
        }
        if (rank == 0) ar_bulk_calls_.fetch_add(1, std::memory_order_relaxed);
    }

    static void launch_expert_partial_sum(const ExpDesc* tab, const int32_t* ids, const float* wts,
                                          const float* y, float* part, int T, int K10, cudaStream_t st) {
        tp2_detail::k_tp2_expert_partial_sum<<<T, 256, 0, st>>>(tab, ids, wts, y, part, K10);
    }
    static void launch_expert_partial_sum_own(const uint8_t* own, uint8_t my_rank, const int32_t* ids, const float* wts,
                                              const float* y, float* part, int T, int K10, cudaStream_t st) {
        tp2_detail::k_tp2_expert_partial_sum_own<<<T, 256, 0, st>>>(own, my_rank, ids, wts, y, part, K10);
    }

    void note_head_split_call() { head_calls_.fetch_add(1, std::memory_order_relaxed); }

    void print_summary() const {
        if (!inited_) return;
        std::fprintf(stderr,
                     "[ncx-tp2] DISPATCH_SUMMARY transport=%s fast_ar=%llu dual_ar=%llu bulk_ar=%llu head_split=%llu healthy=%s\n",
                     transport_name(),
                     (unsigned long long)ar_fast_calls_.load(std::memory_order_relaxed),
                     (unsigned long long)ar_dual_calls_.load(std::memory_order_relaxed),
                     (unsigned long long)ar_bulk_calls_.load(std::memory_order_relaxed),
                     (unsigned long long)head_calls_.load(std::memory_order_relaxed),
                     healthy() ? "OK" : "ERROR");
    }

private:
    void resolve_ptrs(int rank, float*& dst_box, const float*& src_box,
                      uint32_t*& tx_flag, const uint32_t*& rx_flag, uint32_t*& d_stat) {
        (void)cudaHostGetDevicePointer((void**)&d_stat, h_status_, 0);
        if (transport_ == Tp2Transport::kPeer) {
            dst_box = d_peer_box_[1 - rank];
            src_box = d_peer_box_[rank];
            tx_flag = d_peer_flag_[1 - rank];
            rx_flag = d_peer_flag_[rank];
        } else {
            float *hb0 = nullptr, *hb1 = nullptr;
            uint32_t *hf0 = nullptr, *hf1 = nullptr;
            (void)cudaHostGetDevicePointer((void**)&hb0, h_box_[rank], 0);
            (void)cudaHostGetDevicePointer((void**)&hb1, h_box_[1 - rank], 0);
            (void)cudaHostGetDevicePointer((void**)&hf0, h_flag_[rank], 0);
            (void)cudaHostGetDevicePointer((void**)&hf1, h_flag_[1 - rank], 0);
            dst_box = hb0;
            src_box = hb1;
            tx_flag = hf0;
            rx_flag = hf1;
        }
    }

    void reset_counters() {
        const size_t flag_bytes = (size_t)kFastMaxT * (size_t)tp2_detail::kFlagStrideU32 * sizeof(uint32_t);
        const size_t seq_bytes = (size_t)kFastMaxT * sizeof(uint32_t);
        *h_status_ = 0u;
        for (int r = 0; r < 2; ++r) {
            std::memset(h_flag_[r], 0, flag_bytes);
            if (cudaSetDevice(dev_[r]) == cudaSuccess) {
                (void)cudaMemset(d_seq_[r], 0, seq_bytes);
                if (d_peer_flag_[r]) (void)cudaMemset(d_peer_flag_[r], 0, flag_bytes);
            }
        }
        ar_fast_calls_.store(0, std::memory_order_relaxed);
        ar_dual_calls_.store(0, std::memory_order_relaxed);
        ar_bulk_calls_.store(0, std::memory_order_relaxed);
        head_calls_.store(0, std::memory_order_relaxed);
    }

    void bulk_barrier() {
        std::unique_lock<std::mutex> lk(bar_mu_);
        const uint64_t g = bar_gen_;
        if (++bar_arrived_ == 2) {
            bar_arrived_ = 0;
            ++bar_gen_;
            bar_cv_.notify_all();
        } else {
            bar_cv_.wait(lk, [&] { return bar_gen_ != g; });
        }
    }

    bool verify_loopback(double& out_ms) {
        const int cols = 256;
        float* d_in[2] = {};
        __nv_bfloat16* d_out[2] = {};
        cudaStream_t s[2] = {};
        std::vector<float> h_in0(cols), h_in1(cols);
        for (int i = 0; i < cols; ++i) {
            h_in0[(size_t)i] = (float)(i + 1) * 0.25f;
            h_in1[(size_t)i] = (float)(cols - i) * 0.125f;
        }
        for (int r = 0; r < 2; ++r) {
            if (cudaSetDevice(dev_[r]) != cudaSuccess ||
                cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking) != cudaSuccess ||
                cudaMalloc(&d_in[r], cols * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_out[r], cols * sizeof(__nv_bfloat16)) != cudaSuccess ||
                cudaMemcpy(d_in[r], r == 0 ? h_in0.data() : h_in1.data(), cols * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                for (int k = 0; k <= r; ++k) {
                    (void)cudaSetDevice(dev_[k]);
                    if (d_in[k]) cudaFree(d_in[k]);
                    if (d_out[k]) cudaFree(d_out[k]);
                    if (s[k]) cudaStreamDestroy(s[k]);
                }
                return false;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 2; ++r) {
            (void)cudaSetDevice(dev_[r]);
            allreduce_f32_to_bf16(r, d_in[r], d_out[r], 1, cols, s[r]);
            (void)cudaStreamQuery(s[r]);  // WDDM flush
        }
        bool sync_ok = true;
        for (int r = 0; r < 2; ++r) {
            (void)cudaSetDevice(dev_[r]);
            if (cudaStreamSynchronize(s[r]) != cudaSuccess) sync_ok = false;
        }
        out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        bool match = sync_ok && healthy();
        std::vector<uint16_t> h_out0(cols), h_out1(cols);
        if (match) {
            (void)cudaSetDevice(dev_[0]);
            if (cudaMemcpy(h_out0.data(), d_out[0], cols * 2, cudaMemcpyDeviceToHost) != cudaSuccess) match = false;
            (void)cudaSetDevice(dev_[1]);
            if (cudaMemcpy(h_out1.data(), d_out[1], cols * 2, cudaMemcpyDeviceToHost) != cudaSuccess) match = false;
            if (match) {
                for (int i = 0; i < cols; ++i) {
                    const __nv_bfloat16 exp_bf = __float2bfloat16_rn(h_in0[(size_t)i] + h_in1[(size_t)i]);
                    const uint16_t exp_u = *reinterpret_cast<const uint16_t*>(&exp_bf);
                    if (h_out0[(size_t)i] != exp_u || h_out1[(size_t)i] != exp_u) {
                        match = false;
                        break;
                    }
                }
            }
        }
        for (int r = 0; r < 2; ++r) {
            (void)cudaSetDevice(dev_[r]);
            cudaFree(d_in[r]);
            cudaFree(d_out[r]);
            cudaStreamDestroy(s[r]);
        }
        (void)cudaGetLastError();
        return match;
    }

    bool inited_ = false;
    Tp2Transport transport_ = Tp2Transport::kNone;
    int dev_[2] = {0, 1};
    int max_bulk_T_ = 512;
    size_t bulk_cap_floats_ = 0;
    uint64_t timeout_cycles_[2] = {0, 0};
    float* d_peer_box_[2] = {};
    uint32_t* d_peer_flag_[2] = {};
    uint32_t* d_seq_[2] = {};
    float* d_bulk_peer_[2] = {};
    float* d_bulk_peer2_[2] = {};
    float* h_box_[2] = {};
    uint32_t* h_flag_[2] = {};
    float* h_bulk_[2] = {};
    float* h_bulk2_[2] = {};
    uint32_t* h_status_ = nullptr;
    const float* bulk_in_ptr_[2] = {};
    const float* bulk_in_ptr2_[2] = {};
    std::mutex bar_mu_;
    std::condition_variable bar_cv_;
    int bar_arrived_ = 0;
    uint64_t bar_gen_ = 0;
    std::atomic<uint64_t> ar_fast_calls_{0};
    std::atomic<uint64_t> ar_dual_calls_{0};
    std::atomic<uint64_t> ar_bulk_calls_{0};
    std::atomic<uint64_t> head_calls_{0};
};

}  // namespace ncx

#endif  // !STRATA_USE_HIP
