// SPDX-License-Identifier: MIT
// xe2_kv_q4_0_api.hpp - what an engine calls for attention over a Q4_0 KV cache.  Layout of the cache: xe2_kv_q4_0.hpp.  Requires bmg-g21 or bmg-g31 (16-wide DPAS).
//
// Cache:       KvQ4_0::bytes(HKV, D, cells) for K and the same for V, 64-byte aligned, set to zero once when allocated.  Cells that were written once may stay as they
//              are when a sequence is cut back; tokens simply do not see them.
// Setting up:  AttnArgs a{...};  a.vmax is not used and may be null.   a.order: heads_first for a few tokens, tokens_first for a prompt (kv_q4_0_order).
//              L = kv_q4_0_lane_tiles(a, D);  a.splits = kv_q4_0_splits(a, L, D, cells, cores);
//              a.part: attn_part_bytes(a, L, D) bytes if splits > 1;  a.done: HKV * lane_groups(a, L) zeros.
#pragma once
#include "xe2_attn_int.hpp"

#include <sycl/sycl.hpp>
#include <vector>

namespace strata::xe2 {

#ifndef STRATA_XE2_DEPS
#define STRATA_XE2_DEPS
using Deps = std::vector<sycl::event>;
#endif

/// Tokens x heads that share a KV head fill lane tiles of 16.  Below 16 tokens the heads of a token lie side by side, otherwise 16 tokens of one head do.
inline Order kv_q4_0_order(int M) { return M < 16 ? Order::heads_first : Order::tokens_first; }
/// lane tiles per work-group: 1, 2, 4 or 8.  D = 256 has at most 4 and D = 512 at most 2; more lanes become several work-groups that read the same cells side by side.
inline int kv_q4_0_lane_tiles(const AttnArgs& a, int D) {
    int L = 1;
    while (L < lane_tiles(a) && L < max_lane_tiles(D)) L *= 2;
    return L;
}
/// Into how many ranges a context is cut, so that all Xe cores have work to the end.  cells: the largest range a token sees; cores: 32 on B70, 20 on B580.
/// Any number is allowed, not only powers of two: 20 cores need 10 ranges per KV head when there are 2.
inline int kv_q4_0_splits(const AttnArgs& a, int L, int D, int cells, int cores) {
    const int groups = a.HKV * lane_groups(a, L), most = cells / 512 < 1 ? 1 : cells / 512 < 64 ? cells / 512 : 64;
    const double fixed = 200.0;                                 // cells a core could do while a work-group starts, packs its queries and merges
    int best = 1; double time = 1e300;
    for (int s = 1; s <= most; ++s) {
        if (s > 1 && (size_t) a.HKV * lane_groups(a, L) * L * s * part_stride(D) > ((size_t) 64 << 20)) break;            // at most 64 MiB for the parts
        const double t = (double) ((groups * s + cores - 1) / cores) * ((double) cells / s + fixed);
        if (t < time * 0.98) { time = t; best = s; }
    }
    return best;
}

/// Attention, decode and prefill: one launch, including the merge of a split context.  D = 128, 256 or 512.  Every token sees its own range of cells: causal, sliding
/// window or both.  Mode::exact: 15-bit queries and 16-bit probabilities; the other modes: 8 bits each, about twice the arithmetic speed, an error well below the
/// one the 4-bit cache itself has.
sycl::event kv_q4_0_attention(sycl::queue& q, int D, Mode mode, const AttnArgs& a, const Deps& deps = {});
/// Quantizes new keys and values to Q4_0 on the GPU and writes them into the cache.  a.vmax is not used.
sycl::event kv_q4_0_append(sycl::queue& q, const KvAppendArgs& a, const Deps& deps = {});

}  // namespace strata::xe2
