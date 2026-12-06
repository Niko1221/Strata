// include/strata/core/kv_slot_budget.hpp - who may hold how many K/V cells, when the slots share one VRAM budget (kv-slots).
//
// The elastic K/V (layer.hpp, qsa_kv_owner_*) lets every batch slot map only the cells it uses.  This is the policy above it, with
// no GPU in it: a per-device budget in chunks, the cells each owner holds now, and a plan for a request that needs more.  A request
// that fits just grows.  One that does not may take the cells of idle owners (least recently used first; a busy owner is never
// touched, and neither is the one asking) and the plan names them, so the caller parks their conversations and shrinks them.  When
// even that is not enough the plan says so and how many cells are missing: the caller queues or refuses the request.
//
// A chunk is `chunk_bytes` (2 MiB) of one device.  An owner's cells cost `bytes_per_cell[d]` on device d (the sum over its pools
// there: a layer split puts different layers, and so a different cost, on each card).  Cells round up to `step_cells`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::core {

struct KvSlotBudget {
    uint64_t chunk_bytes = 2u << 20;
    int64_t step_cells = 16384;                  ///< a grow maps whole steps of cells
    int64_t keep_cells = 16384;                  ///< what an owner always holds (its first cells, mapped at init)
    std::vector<int64_t> total_chunks;           ///< the budget per device
    std::vector<double> bytes_per_cell;          ///< per device: one cell of one owner
    struct Owner {
        int64_t cells = 0;                       ///< mapped now
        int64_t stamp = 0;                       ///< last use (larger = later)
        bool busy = false;                       ///< a request is running in it: never evicted
    };
    std::vector<Owner> owners;

    KvSlotBudget(std::vector<int64_t> total, std::vector<double> bpc, int n_owners)
        : total_chunks(std::move(total)), bytes_per_cell(std::move(bpc)), owners((size_t) n_owners) {
        for (auto& o : owners) o.cells = keep_cells;
    }

    int devices() const { return (int) total_chunks.size(); }

    /// Whole steps of cells for a request that needs `cells`.
    int64_t round_cells(int64_t cells) const {
        const int64_t c = std::max(cells, keep_cells);
        return (c + step_cells - 1) / step_cells * step_cells;
    }
    /// Chunks `cells` cells take on device d.
    int64_t chunks_for(int d, int64_t cells) const {
        return (int64_t) std::ceil((double) cells * bytes_per_cell[(size_t) d] / (double) chunk_bytes);
    }
    int64_t used_chunks(int d) const {
        int64_t n = 0;
        for (const auto& o : owners) n += chunks_for(d, o.cells);
        return n;
    }
    int64_t free_chunks(int d) const { return total_chunks[(size_t) d] - used_chunks(d); }
    /// The most cells an owner could add right now, over every device.
    int64_t free_cells() const {
        int64_t best = INT64_MAX;
        for (int d = 0; d < devices(); ++d) {
            if (bytes_per_cell[(size_t) d] <= 0) continue;
            best = std::min<int64_t>(best, (int64_t) ((double) free_chunks(d) * (double) chunk_bytes / bytes_per_cell[(size_t) d]));
        }
        return best == INT64_MAX ? 0 : best;
    }

    struct Plan {
        bool ok = false;                         ///< the owner can reach `cells` (after the evictions)
        int64_t cells = 0;                       ///< what it will hold (rounded)
        std::vector<int> evict;                  ///< idle owners to shrink to keep_cells first, in the order to do it
        int64_t short_cells = 0;                 ///< !ok: how many cells are still missing on the tightest device
    };

    /// Can owner `o` hold `want` cells?  Never touches a busy owner or `o`.
    Plan plan(int o, int64_t want) const {
        Plan p;
        p.cells = round_cells(want);
        if (p.cells <= owners[(size_t) o].cells) { p.ok = true; return p; }   // it holds that already
        std::vector<int> order;
        for (int i = 0; i < (int) owners.size(); ++i)
            if (i != o && !owners[(size_t) i].busy && owners[(size_t) i].cells > keep_cells) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return owners[(size_t) a].stamp < owners[(size_t) b].stamp; });
        std::vector<int64_t> freed((size_t) devices(), 0);
        auto short_chunks = [&](int d) {
            const int64_t need = chunks_for(d, p.cells) - chunks_for(d, owners[(size_t) o].cells);
            return need - (free_chunks(d) + freed[(size_t) d]);
        };
        auto fits = [&] {
            for (int d = 0; d < devices(); ++d)
                if (short_chunks(d) > 0) return false;
            return true;
        };
        size_t next = 0;
        while (!fits() && next < order.size()) {
            const int v = order[next++];
            p.evict.push_back(v);
            for (int d = 0; d < devices(); ++d)
                freed[(size_t) d] += chunks_for(d, owners[(size_t) v].cells) - chunks_for(d, keep_cells);
        }
        p.ok = fits();
        if (!p.ok) {
            int64_t worst = 0;
            for (int d = 0; d < devices(); ++d) {
                const int64_t sc = short_chunks(d);
                if (sc > 0 && bytes_per_cell[(size_t) d] > 0)
                    worst = std::max<int64_t>(worst, (int64_t) ((double) sc * (double) chunk_bytes / bytes_per_cell[(size_t) d]));
            }
            p.short_cells = worst;
            p.evict.clear();   // nothing is taken for a request that still would not fit
        }
        return p;
    }

    void set_cells(int o, int64_t cells) { owners[(size_t) o].cells = std::max(cells, keep_cells); }
    void touch(int o, int64_t stamp) { owners[(size_t) o].stamp = stamp; }
    void set_busy(int o, bool b) { owners[(size_t) o].busy = b; }
};

}  // namespace strata::core
