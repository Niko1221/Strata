#pragma once
#include <cstdint>
#include <vector>

// Ported from cobra91/Strata-DualGPU #55 (@aiordanescu): the tier selection for the 16 GiB VRAM fit.
// Slot reuse follows the ordinal in cold_layers, never the physical layer index.  The default keeps
// the historical contiguous rule (layers at or past `hot` stream from pinned host memory);
// MUSE_INTERLEAVE=1 spreads the same count of cold layers across the model so each transfer runs
// under a full interval of resident work.
struct MuseTier {
    std::vector<int64_t> cold_layers;
    std::vector<int64_t> ordinal;

    MuseTier(int64_t layers = 0, int64_t hot = -1, bool spread = false) : ordinal(layers > 0 ? layers : 0, -1) {
        if (hot < 0 || hot >= layers) return;
        const int64_t cold = layers - hot;
        for (int64_t i = 0; i < cold; ++i) {
            // Put the first transfer under a full interval of resident work.
            const int64_t l = spread ? (i + 1) * layers / cold - 1 : hot + i;
            ordinal[l] = i;
            cold_layers.push_back(l);
        }
    }

    bool cold(int64_t layer) const {
        return layer >= 0 && layer < (int64_t) ordinal.size() && ordinal[layer] >= 0;
    }
};
