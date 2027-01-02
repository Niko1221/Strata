// metal/src/engine/loop_vhead.h - the looped adapter's GDN LoRAs into the GGUF's value-head order (loop.inc; checked by
// metal/tests/loop_parity.cpp).  The checkpoint (Hugging Face) groups a GDN layer's value heads by key head: head v reads
// key head v / R (R = hv / hk).  llama.cpp's converter (_reorder_v_heads) tiles them, and gdn.metal pairs value head t
// with key head t % hk: GGUF slot t = (v % R) * hk + v / R holds HF head v.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::metal_engine {

inline int64_t loop_vhead_slot(int64_t v, int64_t hk, int64_t hv) { const int64_t R = hv / hk; return (v % R) * hk + v / R; }

// m: row-major [rows, cols].  by_rows: the hv * dv rows from row0 move by head (dv rows a head); else the first hv * dv
// columns of every row move by head (dv columns a head).  false when the shape does not hold hv heads of dv.
inline bool loop_vhead_tile(std::vector<float>& m, int64_t rows, int64_t cols, bool by_rows, int64_t row0, int64_t hk,
                            int64_t hv, int64_t dv) {
    if (hk <= 0 || hv % hk != 0 || dv <= 0 || (int64_t) m.size() != rows * cols) return false;
    if (by_rows ? rows - row0 != hv * dv : cols != hv * dv) return false;
    const std::vector<float> src = m;
    for (int64_t v = 0; v < hv; ++v) {
        const int64_t t = loop_vhead_slot(v, hk, hv);
        if (by_rows)
            for (int64_t d = 0; d < dv; ++d)
                std::copy_n(src.begin() + (row0 + v * dv + d) * cols, cols, m.begin() + (row0 + t * dv + d) * cols);
        else
            for (int64_t r = 0; r < rows; ++r) std::copy_n(src.begin() + r * cols + v * dv, dv, m.begin() + r * cols + t * dv);
    }
    return true;
}

}  // namespace strata::metal_engine
