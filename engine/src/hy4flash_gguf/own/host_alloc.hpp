// Flags for the engine's pinned / mapped host memory (header only).
//
// Pinned host memory allocated without cudaHostAllocPortable is pinned for the CURRENT device's context only (and cudaHostGetDevicePointer on it
// gives a pointer for that device). Once a second device may touch the same buffers, every allocation has to be Portable. That is switched on only
// when a peer device is configured; off (the default) the flags are exactly the ones the engine always used.
#pragma once

#include <cuda_runtime.h>

#include <atomic>

namespace strata::hy4_flash::own {

namespace detail {
inline std::atomic<bool>& peer_portable_slot() {
    static std::atomic<bool> v{false};
    return v;
}
}  // namespace detail

inline void set_peer_portable(bool on) { detail::peer_portable_slot().store(on); }
inline bool peer_portable() { return detail::peer_portable_slot().load(); }

/// `base` for cudaHostAlloc (Default or Mapped), plus Portable when a peer is configured.
inline unsigned host_alloc_flags(unsigned base) { return peer_portable() ? (base | cudaHostAllocPortable) : base; }
/// `base` for cudaHostRegister (Default, Mapped, ReadOnly), plus Portable when a peer is configured.
inline unsigned host_register_flags(unsigned base) { return peer_portable() ? (base | cudaHostRegisterPortable) : base; }

}  // namespace strata::hy4_flash::own
