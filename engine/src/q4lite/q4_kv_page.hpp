// src/q4lite/q4_kv_page.hpp - the page rounding of the elastic KV mapping (C1-04 of issue #8713).
//
// The elastic KV maps physical 2 MiB chunks only as far as the context has got.  A grow asks with the cell count of the
// prompt, and a later trim (a new, shorter conversation) asks again with the same count: without a page, the two ends of
// that pair can land on different chunk counts - the grow maps a chunk the trim then measures differently - and the
// K/V trim hands back a different set of chunks than the grow took.  Rounding the cell count up to a 4-cell page makes
// the mapping a function of the page, so grow and trim are exact inverses, and a grow of 1..3 cells costs nothing extra.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::q4lite {

inline constexpr int64_t kKvCellPage = 4;   // cells per page: the granularity of the elastic KV mapping

// cells rounded up to a whole page (0 stays 0; a negative count reads as 0)
inline int64_t kv_page_cells(int64_t cells) {
    if (cells <= 0) return 0;
    return (cells + kKvCellPage - 1) / kKvCellPage * kKvCellPage;
}

// the chunks a pool has to map for `cells` positions: per_cell bytes per position, `extra` bytes once, rounded up to
// the driver's `gran` and capped at `total_chunks` (the pool's whole range).
inline int64_t kv_chunks_for(int64_t cells, uint64_t per_cell, uint64_t extra, uint64_t gran, int64_t total_chunks) {
    const uint64_t b = static_cast<uint64_t>(kv_page_cells(cells)) * per_cell + extra;
    const int64_t need = static_cast<int64_t>((b + gran - 1) / gran);
    return std::min<int64_t>(total_chunks, need);
}

}   // namespace strata::q4lite
