// DSpark for the OpenBMB MiniCPM-o 5.5 VL checkpoint.
#pragma once
#include "model.hpp"
#include <memory>

namespace strata::minicpmo {
class Draft {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    static constexpr int MaxStep = 8;
    static constexpr int History = 8192;
    static void check_rows(int rows) {
        if (rows < MaxStep) throw std::invalid_argument("DSpark needs --chunk and --ctx of at least 8 rows");
    }
    static void check(const std::string& path);
    void prompt(int n);
    Draft(sycl::queue& q, const Model& model, const std::string& path, int ctx, int chunk);
    ~Draft();
    void tap(int layer, const float* x, int rows, int offset);
    void commit(int offset, int rows);
    int propose(int32_t token, int32_t* block, int at, int limit);
};

// Draft-only memory. When the prompt no longer fits, keep its beginning,
// evenly spaced full blocks in the middle, and its recent tail. Only the
// stored row numbers change. RoPE and the target keep absolute positions.
struct DraftHistory {
    static constexpr int Span = 4096, Lead = 1024, Middle = 1024, Tile = 64;
    int removed = 0;

    static DraftHistory prompt(int n) { return {n > Draft::History ? n - Span : 0}; }
    int limit() const { return removed ? Span : Draft::History; }
    int absolute(int row) const {
        if (!removed || row < Lead) return row;
        if (row >= Lead + Middle) return row + removed;
        const int i = row - Lead;
        const int source_tiles = (Middle + removed) / Tile;
        const int index = (i / Tile) * source_tiles / (Middle / Tile);
        return Lead + index * Tile + i % Tile;
    }
    // Count selected positions strictly before p. A chunk can start or
    // end in a discarded gap, or even have no selected rows.
    int before(int p) const {
        if (!removed || p <= Lead) return p;
        if (p >= Lead + Middle + removed) return p - removed;
        int lo = Lead, hi = Lead + Middle;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (absolute(mid) < p)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }
    int cell(int row, int proposals) const {
        if (!removed) return row % (Draft::History + proposals);
        return row < Lead ? row : Lead + (row - Lead) % (Span + proposals - Lead);
    }
};
} // namespace strata::minicpmo
