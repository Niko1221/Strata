#pragma once
// engine/src/nemochonk/ncx/ncx_prefill_clamp.hpp
// Shared prefill chunk clamping helpers for ncx (#11238) so Engine::pp_begin,
// prefill_prompt, run_serve_ncx, and nc_unit_test enforce the exact same bound:
// no forward() call may exceed (pp_on ? Tcap : Tmax) after Engine::load() clamps Tmax.

#include <algorithm>

namespace ncx {

inline int clamp_prefill_tmax(int requested_tmax, int engine_tmax) {
    const int cap = std::max(1, engine_tmax);
    if (requested_tmax <= 0) return cap;
    return std::min(requested_tmax, cap);
}

inline int next_serve_prefill_chunk(int o, int n, int pre_tail, int ppc, int base_tmax,
                                    bool pp_on, int pp_cap, int engine_tmax) {
    const int rem = n - o;
    if (rem <= 0) return 0;
    const int hard_cap = std::max(1, pp_on ? pp_cap : engine_tmax);
    const int eff_ppc = std::min(std::max(1, ppc), hard_cap);
    int T = std::min(eff_ppc, rem);
    if (pre_tail > o && o + T > pre_tail) T = pre_tail - o;
    // Only snap to checkpoint boundaries when more tokens remain beyond this chunk;
    // splitting a single <= eff_ppc prompt at 4096 forces two full cold-expert PCIe uploads.
    if (o + T < n && o + T != pre_tail) {
        const int ckpt_stride = std::max(4096, eff_ppc);
        const int to_ckpt = ckpt_stride - (o % ckpt_stride);
        if (to_ckpt < T) T = to_ckpt;
    }
    if (pp_on && eff_ppc > base_tmax && T <= 8 && o + T < n && o + T != pre_tail && hard_cap >= 9) {
        T = std::min(rem, 9);
    }
    return std::min(T, hard_cap);
}

}  // namespace ncx
