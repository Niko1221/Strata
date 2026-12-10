// ze_peer.hpp - may card A's device memory be read and written by card B (Level Zero peer access)?  Asked of the driver at run time, through the
// dynamic loader of strata/ze_abi.hpp: no Level Zero SDK header or library is involved.
//
// FNX_PF_RING_P3 sends the prompt ring's halves from one card's device memory into the other's with sycl::queue::memcpy on one context.  With peer access
// the driver copies directly over the link; without it the copy still arrives, staged through host memory (slower, and no longer the "no host hop" the
// switch is for).  The engine asks once at start and says which one it got; it never refuses because of the answer.
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include "strata/ze_abi.hpp"

namespace fnx::sycl_port {

// 1: a can access b's memory (zeDeviceCanAccessPeer), 0: it cannot, -1: not asked (not a Level Zero device, no loader, or the entry point is missing)
inline int ze_peer_access(const sycl::device& a, const sycl::device& b) {
    if (a.get_backend() != sycl::backend::ext_oneapi_level_zero || b.get_backend() != sycl::backend::ext_oneapi_level_zero) return -1;
    if (!strata::ze::api().loaded) return -1;   // loads ze_loader (ze_loader.dll / libze_loader.so.1) through the same dynamic path
    using Fn = ze_result_t(STRATA_ZE_CALL*)(ze_device_handle_t, ze_device_handle_t, uint8_t*);
    static Fn fn = [] {
#if defined(_WIN32)
        HMODULE h = GetModuleHandleA("ze_loader.dll");
        return h ? reinterpret_cast<Fn>(GetProcAddress(h, "zeDeviceCanAccessPeer")) : nullptr;
#else
        void* h = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_NOLOAD);
        return h ? reinterpret_cast<Fn>(dlsym(h, "zeDeviceCanAccessPeer")) : nullptr;
#endif
    }();
    if (!fn) return -1;
    const auto da = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(a);
    const auto db = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(b);
    uint8_t ok = 0;
    if (fn(da, db, &ok) != ZE_RESULT_SUCCESS) return -1;
    return ok ? 1 : 0;
}

}  // namespace fnx::sycl_port
