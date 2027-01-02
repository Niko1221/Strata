// include/strata/core/flag_order.hpp - flag B is raised behind the copies queued before it (PR #5096, @AlanJager).
//
// Flag B tells the graph that a layer's PCIe experts have landed in staging.  It is one counter that only rises, and the
// graph waits for "flag B >= layer + 1".  A non-empty plan raises it from a host function on the copy stream, so it
// rises after that plan's copies.  An empty plan used to raise it on the spot, even when the copy stream still held an
// earlier layer's (or the other token group's) uploads: the counter jumped past a layer whose bytes had not landed, and
// the graph read a half-written staging slot.  raise_flag_b_ordered() keeps the counter behind every copy queued on the
// stream, and raises it directly only when nothing was queued in this window.  The plain raise is shared with Verifier.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#if defined(_WIN32)
#include <intrin.h>
#endif

namespace strata::core {

inline uint32_t flag_load(uint32_t* flag) {
#if defined(_WIN32)
    return (uint32_t) _InterlockedCompareExchange((volatile long*) flag, 0, 0);
#else
    return __atomic_load_n(flag, __ATOMIC_SEQ_CST);
#endif
}

/// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
inline void flag_raise_max(uint32_t* flag, uint32_t value) {
#if defined(_WIN32)
    volatile long* f = (volatile long*) flag;
    long cur = *f;
    while ((uint32_t) cur < value) {
        const long prev = _InterlockedCompareExchange(f, (long) value, cur);
        if (prev == cur) break;
        cur = prev;
    }
#else
    uint32_t cur = __atomic_load_n(flag, __ATOMIC_SEQ_CST);
    while (cur < value && !__atomic_compare_exchange_n(flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
#endif
}

/// The argument of the host function (it must outlive the call: it lives in the Verifier's table).
struct FlagRaise {
    uint32_t* flag;
    uint32_t value;
};

inline bool flag_b_memop_enabled() {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_FLAGB_MEMOP");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
#else
    return false;
#endif
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
inline std::atomic<int>& flag_b_memop_state_slot(int dev) {
    static std::atomic<int> states[64]{};
    return states[dev];
}

/// Per-device status of cuStreamWriteValue32 for flag B: 0 = untested, 1 = active, -1 = unavailable/failed.
inline int flag_b_memop_device_state(int dev) {
    if (dev < 0 || dev >= 64) return -1;
    return flag_b_memop_state_slot(dev).load(std::memory_order_relaxed);
}

/// Attempt to raise `dev_flag` to `value` on `copy` via cuStreamWriteValue32 (CU_STREAM_WRITE_VALUE_DEFAULT = 0,
/// which inserts a system memory barrier before the 32-bit write so earlier H2D copies on `copy` are globally visible).
/// Callers must enqueue non-decreasing `value` on `copy`; an already-higher `*host_flag` is left untouched.
/// Returns true if the stream write was enqueued (or `*host_flag >= value` already), false to fall back to cudaLaunchHostFunc.
inline bool flag_b_memop_try_write(cudaStream_t copy, uint32_t* host_flag, uint32_t* dev_flag, uint32_t value) {
    if (copy == nullptr || dev_flag == nullptr) return false;
    if ((((uintptr_t) dev_flag) & 3u) != 0) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    std::atomic<int>& st = flag_b_memop_state_slot(dev);
    if (st.load(std::memory_order_relaxed) < 0) return false;
    if (host_flag != nullptr && flag_load(host_flag) >= value) return true;
#if defined(_WIN32) && !defined(_WIN64)
    using WriteVal32Fn = int(__stdcall*)(void*, unsigned long long, uint32_t, unsigned int);
#else
    using WriteVal32Fn = int (*)(void*, unsigned long long, uint32_t, unsigned int);
#endif
    static const WriteVal32Fn fn = []() -> WriteVal32Fn {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
        const cudaError_t e = cudaGetDriverEntryPointByVersion("cuStreamWriteValue32", &p, 12000, cudaEnableDefault, &q);
#else
        const cudaError_t e = cudaGetDriverEntryPoint("cuStreamWriteValue32", &p, cudaEnableDefault, &q);
#endif
        if (e == cudaSuccess && q == cudaDriverEntryPointSuccess && p != nullptr) {
            return reinterpret_cast<WriteVal32Fn>(p);
        }
        (void) cudaGetLastError();
        return nullptr;
    }();
    if (fn == nullptr) {
        if (st.exchange(-1, std::memory_order_relaxed) >= 0) {
            std::fprintf(stderr, "strata DMA: cuStreamWriteValue32 unavailable (dev=%d), falling back to cudaLaunchHostFunc\n", dev);
        }
        return false;
    }
    // CU_STREAM_WRITE_VALUE_DEFAULT = 0 orders the 32-bit write behind every earlier H2D copy on `copy` with a system fence.
    const int rc = fn((void*) copy, (unsigned long long) (uintptr_t) dev_flag, value, 0u);
    if (rc == 0) {
        if (st.load(std::memory_order_relaxed) == 0) st.store(1, std::memory_order_relaxed);
        return true;
    }
    if (st.exchange(-1, std::memory_order_relaxed) >= 0) {
        std::fprintf(stderr, "strata DMA: cuStreamWriteValue32 failed (dev=%d, rc=%d), falling back to cudaLaunchHostFunc\n", dev, rc);
    }
    return false;
}
#endif

/// Raise `flag` to `value` once every copy queued so far on `copy` has landed.  `copies_queued` is false when nothing was
/// queued on the stream since it was last drained: then there is nothing to wait for and the flag rises at once.
/// When `STRATA_FLAGB_MEMOP=1` on CUDA and `dev_flag` is supplied (4-byte aligned mapped device pointer for `flag`),
/// raises via `cuStreamWriteValue32` on `copy` instead of `cudaLaunchHostFunc` (callers must enqueue non-decreasing
/// `value` on `copy`, failing closed per device to `cudaLaunchHostFunc`).
/// Returns the launch status (cudaSuccess when the flag was raised directly).  On a failure the flag has NOT been raised:
/// the caller must not release the consumers (Verifier::fetch_dma stops the engine).
inline cudaError_t raise_flag_b_ordered(bool copies_queued, cudaStream_t copy, FlagRaise* slot, uint32_t* flag,
                                        uint32_t value, uint32_t* dev_flag = nullptr) {
    if (!copies_queued || copy == nullptr) {
        flag_raise_max(flag, value);
        return cudaSuccess;
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (flag_b_memop_enabled() && flag_b_memop_try_write(copy, flag, dev_flag, value)) return cudaSuccess;
#else
    (void) dev_flag;
#endif
    slot->flag = flag;
    slot->value = value;
    return cudaLaunchHostFunc(copy, [](void* p) {
        FlagRaise* s = (FlagRaise*) p;
        flag_raise_max(s->flag, s->value);
    }, slot);
}

}  // namespace strata::core
