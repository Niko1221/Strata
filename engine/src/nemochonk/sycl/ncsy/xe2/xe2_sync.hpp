// SPDX-License-Identifier: MIT
// xe2_sync.hpp - what work-groups of one launch need to work together: counters in device memory, stores and loads that go past L1, fences.
// L1 is private to a core and not kept coherent.  Data for another core is stored past L1, then sync::fence_out(), then a counter tells the other side.  Whoever reads
// such data through L1 must not have read the same addresses before it was complete, and starts with sync::drop_l1(), because L1 may still hold what an earlier launch left there.
#pragma once
#include "xe2_core.hpp"

#if defined(STRATA_XE2_HOST_MODEL)
#include <atomic>
#include <thread>
#endif

namespace strata::xe2::sync {
#if defined(STRATA_XE2_HOST_MODEL)
constexpr uint32_t kPatience = 1u << 30;                                 // polls before a thread gives up waiting
XE2_FN uint32_t add1(uint32_t* p) { es::check_access(p, 4, 4, 4); return std::atomic_ref<uint32_t>(*p).fetch_add(1); }
XE2_FN uint32_t look(const uint32_t* p) { es::check_access(p, 4, 4, 4); return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(p)).load(); }
template <class T, int N> XE2_FN es::simd<T, N> ld(const uint8_t* p) { return ld_stream<T, N, 4>(p); }
template <class T, int N> XE2_FN void put(uint8_t* p, es::simd<T, N> v) { st<T, N>(p, v); }
XE2_FN void fence_out() { std::atomic_thread_fence(std::memory_order_seq_cst); }
XE2_FN void drop_l1() {}
XE2_FN void breathe() { std::this_thread::yield(); }
/// 256 bytes to L2.  They must begin inside a buffer
XE2_FN void fetch_l2(const uint8_t* p) { es::check_access(p, 1, 1, 1); }
#else
constexpr uint32_t kPatience = 1u << 21;                                 // each poll waits for L2: together well below a second, so a mistake cannot hang the GPU
/// the value before the increment
XE2_FN uint32_t add1(uint32_t* p) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::write_back>};
    return es::atomic_update<es::atomic_op::inc, uint32_t, 1>(p, es::simd<uint32_t, 1>(0u), h)[0];
}
template <class T, int N> XE2_FN es::simd<T, N> ld(const uint8_t* p) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>, es::alignment<4>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}
XE2_FN uint32_t look(const uint32_t* p) {
    // Atomic load with L2::write_back prevents LLVM LICM from hoisting spin-wait polls out of moe3_wait() (verified on B70).
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::write_back>};
    return es::atomic_update<es::atomic_op::load, uint32_t, 1>(const_cast<uint32_t*>(p), es::simd<uint32_t, 1>(0u), h)[0];
}
template <class T, int N> XE2_FN void put(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::write_back>, es::alignment<4>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}
/// this thread's stores are visible to the whole GPU
XE2_FN void fence_out() { es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::gpu>(); }
/// forgets what this core has in L1.  With a scope below the GPU the hardware ignores the flush
XE2_FN void drop_l1() { es::fence<es::memory_kind::global, es::fence_flush_op::invalidate, es::fence_scope::gpu>(); }
XE2_FN void breathe() {}
XE2_FN void fetch_l2(const uint8_t* p) { pf<Prefetch::L2, 64>(p); }
#endif
}  // namespace strata::xe2::sync
