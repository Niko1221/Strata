// Device-only Q4S layout shared by the CPU stager and the SYCL kernels.
// Files, host expert blobs and MTP keep the native layout.
#pragma once
#include "strata/core/q4s_header.hpp"

namespace strata::kernels::q4s_bmg {

inline constexpr uint16_t panel_flag = 0x8000u;

constexpr uint32_t block_bytes(int code) { return code == 7 ? 70u : 32u * code + 6u; }
template<class Header> constexpr uint32_t panel_end(const Header& h) { return h.dn_off + 4096 * block_bytes(h.dn_code); }

template<class Header> constexpr bool supports_panels(const Header& h) {
    auto supported = [](int c) { return c == 3 || c == 4 || c == 7; };
    return supported(h.gu_code) && (supported(h.dn_code) || h.dn_code == 5) &&
           h.flags == core::kQ4sFlagHasSxd && h.sxd_off == 0 && h.gu_off == 1024 &&
           h.dn_off == h.gu_off + 8192 * block_bytes(h.gu_code) &&
           h.body_bytes >= panel_end(h);
}

// Only after cpu_avx2_ok(). A false return leaves the destination untouched.
bool pack_avx2(const core::Q4sBlobHeader& header, const uint8_t* body, uint8_t* dst);

}  // namespace strata::kernels::q4s_bmg
