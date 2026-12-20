// engine/src/nemochonk/nc_dead_compact.hpp
// Exact lossless dead-neuron scanner & ragged compaction helper for MoE MXFP4 (FP4 E2M1) experts.
//
// In FP4 E2M1, BOTH nibble 0x0 (+0.0) and nibble 0x8 (-0.0) are exact zeros.
// A neuron j (column j of w2, row j of w1) is dead iff every weight in column j of w2 is 0x0 or 0x8.
// Because j is strictly internal to each expert (y = w2 @ act(w1 @ x)), removing dead neuron j from
// BOTH row j of w1 and column j of w2 is permutation-invariant and mathematically lossless (0.000 KL).
// No runtime gather/scatter index map is required - only per-expert live_inter[e] (rounded up to a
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

// Compacts a planar MXFP4 expert's w1 ([inter_dim, latent_dim]) rows and w2 ([latent_dim, inter_dim])
// columns according to `order` (length == live_inter, a multiple of 32).
// Destination buffers must be sized for `live_inter`:
//   dst_w1_p: live_inter * (latent_dim / 2)
//   dst_s1:   live_inter * (latent_dim / 32)
//   dst_w2_p: latent_dim * (live_inter / 2)
//   dst_s2:   latent_dim * (live_inter / 32)
inline void nc_mxfp4_compact_expert_planar(
    const uint8_t* src_w1_p, const uint8_t* src_s1,
    const uint8_t* src_w2_p, const uint8_t* src_s2,
    int latent_dim, int inter_dim,
    const std::vector<int>& order, int live_inter,
    uint8_t* dst_w1_p, uint8_t* dst_s1,
    uint8_t* dst_w2_p, uint8_t* dst_s2) {
    const int lat_pb = latent_dim >> 1;
    const int lat_sb = latent_dim >> 5;
    for (int i = 0; i < live_inter; ++i) {
        const int src_row = order[(size_t)i];
        std::memcpy(dst_w1_p + (size_t)i * lat_pb, src_w1_p + (size_t)src_row * lat_pb, (size_t)lat_pb);
        std::memcpy(dst_s1   + (size_t)i * lat_sb, src_s1   + (size_t)src_row * lat_sb, (size_t)lat_sb);
    }
    const int src_w2_pb = inter_dim >> 1;
    const int dst_w2_pb = live_inter >> 1;
    const int dst_w2_sb = live_inter >> 5;
    for (int r = 0; r < latent_dim; ++r) {
        const uint8_t* sr = src_w2_p + (size_t)r * src_w2_pb;
        uint8_t* dr = dst_w2_p + (size_t)r * dst_w2_pb;
        uint8_t* ds = dst_s2   + (size_t)r * dst_w2_sb;
        const uint8_t* ss = src_s2 + (size_t)r * (inter_dim >> 5);
        for (int b = 0; b < dst_w2_pb; ++b) {
            const int j0 = order[(size_t)(b << 1)];
            const int j1 = order[(size_t)((b << 1) + 1)];
            const uint8_t n0 = (j0 & 1) ? ((sr[j0 >> 1] >> 4) & 0x0Fu) : (sr[j0 >> 1] & 0x0Fu);
            const uint8_t n1 = (j1 & 1) ? ((sr[j1 >> 1] >> 4) & 0x0Fu) : (sr[j1 >> 1] & 0x0Fu);
            dr[b] = (uint8_t)(n0 | (n1 << 4));
        }
        // Re-pack E8M0 scale: take max scale among the 32 gathered elements so no value is zeroed out.
        for (int sb = 0; sb < dst_w2_sb; ++sb) {
            uint8_t max_e8 = 0u;
            for (int k = 0; k < 32; ++k) {
                const int j = order[(size_t)(sb * 32 + k)];
                const uint8_t e8 = ss[j >> 5];
                if (e8 != 255u && e8 > max_e8) max_e8 = e8;
            }
            ds[sb] = max_e8;
        }
    }
}

}  // namespace strata::nemochonk
