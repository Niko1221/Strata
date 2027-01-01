#pragma once
// engine/src/nemochonk/ncx/ncx_prefill_clamp.hpp
// Shared prefill chunk clamping helpers for ncx (#11238) so Engine::pp_begin,
// prefill_prompt, run_serve_ncx, and nc_unit_test enforce the exact same bound:
// no forward() call may exceed (pp_on ? Tcap : Tmax) after Engine::load() clamps Tmax.

#include <algorithm>

namespace ncx {

// Batch reads can borrow a larger workspace for one window, then give it back before decode.
constexpr int BATCH_PREFILL_ROWS = 512;
constexpr int SERVE_CHECKPOINT_ROWS = 4096;

inline int clamp_prefill_tmax(int requested_tmax, int engine_tmax) {
    const int cap = (std::max)(1, engine_tmax);
    if (requested_tmax <= 0) return cap;
    return (std::min)(requested_tmax, cap);
}

// GEN checkpoints just before a trailing [THINK] / [/THINK] block.
// Use the same forward boundaries in BGEN so the prefill math agrees.
inline int prefill_thinking_boundary(const int* ids, int n, int reused) {
    if (n < 18) return -1;
    int end = n;
    if (ids[end - 1] == 35) --end;
    if (ids[end - 1] == 34) --end;
    return end < n && end > reused && end >= 16 ? end : -1;
}

inline int next_serve_prefill_chunk(int o, int n, int pre_tail, int ppc, int base_tmax,
                                    bool pp_on, int pp_cap, int engine_tmax,
                                    bool cap_at_checkpoint = false) {
    const int rem = n - o;
    if (rem <= 0) return 0;
    const int hard_cap = (std::max)(1, pp_on ? pp_cap : engine_tmax);
    const int eff_ppc = (std::min)((std::max)(1, ppc), hard_cap);
    int T = (std::min)(eff_ppc, rem);
    if (pre_tail > o && o + T > pre_tail) T = pre_tail - o;
    if (cap_at_checkpoint) {
        const int to_ckpt = SERVE_CHECKPOINT_ROWS - (o % SERVE_CHECKPOINT_ROWS);
        if (to_ckpt < T) T = to_ckpt;
    } else if (o + T < n && o + T != pre_tail) {
        // Only snap to checkpoint boundaries when more tokens remain beyond this chunk;
        // splitting a single <= eff_ppc prompt at 4096 forces two full cold-expert PCIe uploads.
        const int ckpt_stride = (std::max)(SERVE_CHECKPOINT_ROWS, eff_ppc);
        const int to_ckpt = ckpt_stride - (o % ckpt_stride);
        if (to_ckpt < T) T = to_ckpt;
    }
    if (pp_on && eff_ppc > base_tmax && T <= 8 && o + T < n && o + T != pre_tail && hard_cap >= 9) {
        T = (std::min)(rem, 9);
    }
    return (std::min)(T, hard_cap);
}

}  // namespace ncx
