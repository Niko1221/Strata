#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <atomic>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::core::ep2_detail {
constexpr uint64_t kAlign = 256;

struct Bump {
    uint8_t* p = nullptr;
    uint64_t off = 0;
    template <class T>
    T* take(uint64_t count) {
        off = (off + kAlign - 1) & ~(kAlign - 1);
        T* out = p ? reinterpret_cast<T*>(p + off) : nullptr;
        off += count * sizeof(T);
        return out;
    }
};

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

inline void store_fence() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#endif
}

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("ep2: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace strata::core::ep2_detail
