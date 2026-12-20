#pragma once
#include <cstdint>
#include <vector>

// Slot reuse follows the ordinal in cold_layers, never the physical layer index.
struct MuseTier {
    std::vector<int64_t> cold_layers;
    std::vector<int64_t> ordinal;

    MuseTier(int64_t layers = 0, int64_t hot = -1, bool spread = false) : ordinal(layers, -1) {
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
