// engine/src/nemochonk/nc_dead_compact.hpp
// Exact lossless dead-neuron scanner & ragged compaction helper for MoE MXFP4 (FP4 E2M1) experts.
//
// In FP4 E2M1, BOTH nibble 0x0 (+0.0) and nibble 0x8 (-0.0) are exact zeros.
// A neuron j (column j of w2, row j of w1) is dead iff every weight in column j of w2 is 0x0 or 0x8.
// Because j is strictly internal to each expert (y = w2 @ act(w1 @ x)), removing dead neuron j from
// BOTH row j of w1 and column j of w2 is permutation-invariant and mathematically lossless (0.000 KL).
// No runtime gather/scatter index map is required — only per-expert live_inter[e] (rounded up to a
// multiple of 32 for MXFP4 block alignment).
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::nemochonk {

struct NcDeadCompactStats {
    int64_t total_experts = 0;
    int64_t total_neurons = 0;
    int64_t dead_neurons  = 0;
    int64_t live_aligned  = 0;
    int64_t bytes_before  = 0;
    int64_t bytes_after   = 0;
};

// Scans a planar MXFP4 w2 matrix of shape [latent_dim, inter_dim] (packed bytes: latent_dim * inter_dim / 2).
// Marks live_mask[j] = 1 iff column j has at least one nonzero nibble (neither 0x0 nor 0x8).
// Returns the exact count of live neurons (not yet rounded to 32).
inline int nc_mxfp4_scan_live_cols_planar(const uint8_t* w2_packed, int latent_dim, int inter_dim,
                                          std::vector<uint8_t>& live_mask) {
    live_mask.assign((size_t)inter_dim, 0u);
    const int row_bytes = inter_dim >> 1;
    int live_cnt = 0;
    for (int r = 0; r < latent_dim; ++r) {
        const uint8_t* row = w2_packed + (size_t)r * (size_t)row_bytes;
        for (int b = 0; b < row_bytes; ++b) {
            const uint8_t v = row[b];
            const uint8_t lo = v & 0x0Fu;
            const uint8_t hi = (v >> 4) & 0x0Fu;
            const int j0 = b << 1;
            if (!live_mask[(size_t)j0] && lo != 0x0u && lo != 0x8u) {
                live_mask[(size_t)j0] = 1u;
                ++live_cnt;
            }
            if (!live_mask[(size_t)(j0 + 1)] && hi != 0x0u && hi != 0x8u) {
                live_mask[(size_t)(j0 + 1)] = 1u;
                ++live_cnt;
            }
        }
        if (live_cnt == inter_dim) break; // early out: all neurons live
    }
    return live_cnt;
}

// Builds the compact list of live neuron indices (padded with dead indices up to a multiple of 32
// so every MXFP4 block remains 32-element aligned and zero-padded).
// Returns live_inter (always a multiple of 32, <= inter_dim).
inline int nc_mxfp4_build_live_order(const std::vector<uint8_t>& live_mask, int inter_dim,
                                     std::vector<int>& out_order) {
    out_order.clear();
    out_order.reserve((size_t)inter_dim);
    for (int j = 0; j < inter_dim; ++j) {
        if (live_mask[(size_t)j]) out_order.push_back(j);
    }
    const int exact_live = (int)out_order.size();
    const int aligned = (exact_live + 31) & ~31;
    if (aligned >= inter_dim) {
        out_order.clear();
        return inter_dim;
    }
    // Pad tail to multiple of 32 with dead indices (their w2 weights are already exact +/-0.0).
    for (int j = 0; j < inter_dim && (int)out_order.size() < aligned; ++j) {
        if (!live_mask[(size_t)j]) out_order.push_back(j);
    }
    return aligned;
}

}  // namespace strata::nemochonk
