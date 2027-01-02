#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::prefill {

/// Whether the padded xn16 token stride (D + XN_PAD) and the BF16-only WMMA HC down/inject
/// kernels (strata_pf_hcdown_bf16 / bf16_hcd_exact) may run for this chunk.
///
/// Under STRATA_HIP_PROMPT_F16=1 (f16_io == true), act16() writes FP16 into xn16, whereas
/// kernel_hcdown and kernel_hcd_exact unconditionally consume xn16 as BF16 (#11196).
inline bool hc_pad_active(bool hc_pad_enabled, int64_t T, int64_t switch_min_t,
                          bool gr_unfused, bool xn16_lo_split, bool f16_io) noexcept {
    return hc_pad_enabled && !f16_io && T >= std::max<int64_t>(switch_min_t, 64) &&
           !gr_unfused && !xn16_lo_split;
}

}  // namespace strata::prefill
