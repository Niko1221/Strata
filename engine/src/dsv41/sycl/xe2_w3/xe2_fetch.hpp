// SPDX-License-Identifier: MIT
// xe2_fetch.hpp - a prefetch that the CPU model checks: all of it must lie inside a buffer
#pragma once
#include "xe2_core.hpp"

namespace strata::xe2 {
#if defined(STRATA_XE2_HOST_MODEL)
template <int DW> XE2_FN void fetch_l1(const void* p) { es::check_access(p, DW * 4, 4, 4); }
#else
/// DW dwords to L1 and L2
template <int DW> XE2_FN void fetch_l1(const void* p) { pf<Prefetch::L1, DW>(static_cast<const uint8_t*>(p)); }
#endif
}  // namespace strata::xe2