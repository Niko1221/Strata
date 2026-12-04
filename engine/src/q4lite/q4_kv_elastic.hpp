// src/q4lite/q4_kv_elastic.hpp - the elastic KV pools of the attention layers (lane Q4-ELASTIC).
//
// Every K and V pool of the 10 QSA layers is its own virtual range (core/vmm.hpp) reserved for max_ctx cells; physical 2 MiB chunks are mapped only as far as
// the context has got (all pools together, the same number of chunks each).  The addresses never move, so the captured decode graphs stay valid.  Growing takes
// chunks from a ChunkPool (the expert tier: its coldest on-card experts move to pinned RAM, q4_elastic.hpp), or from the driver when there is no tier; shrinking
// (a new context) hands them back.
#pragma once

#include "q4_elastic.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::q4lite {

class KvElastic {
public:
    KvElastic();
    ~KvElastic();
    KvElastic(const KvElastic&) = delete;
    KvElastic& operator=(const KvElastic&) = delete;

    // one pool per entry of `pools`: bytes per position and bytes for max_ctx positions (the arrays of the KV format differ: K / V 1024 B per position in fp16,
    // their scales 16 B); init_cells are mapped now.  The source of the chunks may be null (the driver) and may be set later (set_source).
    struct Pool { uint64_t per_cell = 0, full = 0; };
    bool init(const std::vector<Pool>& pools, int64_t init_cells, std::string& err);
    void release();
    void set_source(ChunkPool* src) { src_ = src; }
    // --parallel: the pools of the batch slots take chunks from the card's FREE memory first (while more than floor_bytes stay free) and only then from the expert tier: a big card keeps all its experts
    // while the slots' contexts grow.  0 = off (the tier only, as before).
    void set_driver_first(uint64_t floor_bytes) { drv_floor_ = floor_bytes; }

    uint8_t* pool(int i) const;
    int64_t cells_mapped() const;                 // cells every pool can hold now (the smallest)
    // every pool holds at least `cells` cells (maps chunks); false: no chunk left anywhere
    bool ensure(int64_t cells, std::string& err);
    // back to the initial cells: the chunks above them go back to the source
    void shrink_to_initial();
    uint64_t mapped_bytes() const;                // physical bytes under the pools
    uint64_t full_bytes_total() const;
    std::string report() const;

private:
    struct Impl;
    Impl* p_ = nullptr;
    ChunkPool* src_ = nullptr;
    uint64_t drv_floor_ = 0;
};

}  // namespace strata::q4lite
