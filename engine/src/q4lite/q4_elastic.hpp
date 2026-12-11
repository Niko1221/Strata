// src/q4lite/q4_elastic.hpp - memory elasticity of the Qwen4 .strata host (lane Q4-ELASTIC).
//
// The default build keeps every expert slab on the card (GpuModel::load, "Mode A").  With --elastic the routed experts (Section 4) live in ONE virtual range
// (core/vmm.hpp: 2 MiB chunks, the base address never moves, so every captured CUDA graph stays valid) with the slabs packed in HOT ORDER (the file's STRP
// profile, expert_hot_order in q4_tier.hpp; the same offsets in the card range and in the pinned copy).  So the experts on the card are a PREFIX of the pool,
// mapped chunk by chunk; the rest is read in place from one pinned host copy (the KEXP kernels read a slab from any address and the slab table is device memory: a tier change is a table write, not a kernel change).
//
//   VRAM    chunks [0, mapped)          slab address range_base + pool offset
//   RAM     everything behind them      slab address pinned_arena + pool offset  (zero copy over PCIe)
//
// The KV pools of the attention layers (q4_kv_elastic.hpp) are VMM ranges too.  When the context grows they take 2 MiB chunks from the TAIL of the card's
// expert prefix (the coldest experts on the card): the experts of those chunks are copied to the pinned arena first (device to host), their table entries
// point at the arena, and the chunks are unmapped and mapped under the KV pools.  When the context ends the KV hands the chunks back and the hottest
// experts of the host copy return to the card.  Everything here runs between forward() calls on a quiet stream.
#pragma once

#include "q4_model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

class Q4File;

// physical 2 MiB chunks the KV pools borrow from the expert tier (and give back); a chunk is the driver's allocation handle
struct ChunkPool {
    virtual ~ChunkPool() = default;
    virtual uint64_t granularity() const = 0;
    // n chunks (the handles are appended to out); false: not available (the tier could not free that many)
    virtual bool take(int64_t n, std::vector<unsigned long long>& out) = 0;
    // chunks the KV no longer needs: back to the experts (or freed)
    virtual void give(const std::vector<unsigned long long>& chunks) = 0;
};

struct ElasticOptions {
    uint64_t floor_bytes = 640ull << 20;      // free card memory kept after the experts are placed (driver, desktop, WDDM headroom: the guard floor)
    uint64_t vram_cap_bytes = 0;              // 0: the whole card; else the experts use at most this much (tests: an emulated smaller card)
    std::vector<uint32_t> order;              // (layer * n_exp + expert), hottest first (expert_hot_order, q4_tier.hpp); empty: id order
    // the SSD tier: pinned RAM the tier may hold for experts (0: no limit, every expert not on the card is in RAM).  The coldest experts beyond it stay in the model file and are
    // read into a pinned ring when a layer selects them (ExpertStager).  kv_reserve_bytes: what the KV pools can still take from the card prefix (their home in RAM).
    uint64_t ram_budget_bytes = 0;
    int ring_slots = 0;                       // slots of the pinned ring of the SSD tier (0: 1024; each slot is one expert slab, up to 1.7 MB)
    uint64_t kv_reserve_bytes = 0;
    std::string path;                         // the model file (for the SSD reads)
    // runtime usage tracking and swaps (ExpertTracker): swaps_per_round 0 = off; usage_path: the per-user profile (read at start so the placement starts warm, written at the end), empty = none
    int swaps_per_round = 64;
    uint64_t test_pin_limit_bytes = 0;        // test hook (--test-pin-limit-mib): a pinned request above this size fails as if the driver could not pin it (0 = off)
    std::string usage_path;
    bool quiet = false;
    // E4a expert helper card (the tier's fourth home, --expert-helper-device): when helper_device >= 0 the overflow experts of the RAM tier
    // (the hot-order pool region [prefix, arena_hi), hottest first) get ADDITIONAL staged copies in the helper card's own VRAM, capped by
    // helper_budget_bytes, published through a second device table (GpuModel::d_helper_slab_ptrs) allocated ON the helper card.  The runtime
    // homes do not move: h_tab / d_tab keep pointing at today's homes (card prefix / pinned arena / ring), and no helper-card address is ever
    // written into a table a primary-card kernel reads (no cross-device peer access, ever).  Only kernels launched on the helper card
    // dereference the helper table; the dispatch there is wired separately.
    int helper_device = -1;                   // -1: off (default: single-device behavior byte-identical)
    uint64_t helper_budget_bytes = 0;         // staging cap in the helper card (0 with helper_device >= 0: nothing is staged)
};

// counts the routed experts of one MoE layer: one atomic add per (token, pick) into cnt[il * n_exp + expert]
void elastic_count_route(const int* ridx, int n_pairs, int il, int n_exp, float* d_cnt, cudaStream_t s);

class ElasticExperts : public ChunkPool, public ExpertStager, public ExpertTracker {
public:
    ElasticExperts();
    ~ElasticExperts() override;
    ElasticExperts(const ElasticExperts&) = delete;
    ElasticExperts& operator=(const ElasticExperts&) = delete;

    // Builds the expert tables of `model` (which must have been loaded with load_experts = false), reserves the range, maps as many chunks as the free
    // card memory allows (minus floor_bytes), reads Section 4 once (the card prefix to the card, the rest into the pinned arena).
    bool init(const Q4File& f, GpuModel& model, const ElasticOptions& opt, std::string& err);
    void release();

    uint64_t granularity() const override { return gran_; }
    bool take(int64_t n, std::vector<unsigned long long>& out) override;
    void give(const std::vector<unsigned long long>& chunks) override;
    // ExpertStager: the experts of layer il selected by d_ridx that live on the drive are read into the pinned ring and the slab table points at them (synchronises s)
    bool stage(int il, int n_pairs, const int* d_ridx, cudaStream_t s, std::string& err) override;
    bool has_ssd() const;
    bool tick(int n_tokens, cudaStream_t s, std::string& err) override;   // ExpertTracker
    uint64_t pinned_bytes() const;            // pinned RAM the tier holds: the host copy of the experts plus the ring of the SSD tier

    // chunks that are free on the card right now (not mapped under experts or KV) cannot exist here: the tier maps everything it can; this says how many
    // chunks the KV can still take: mapped expert chunks (all of them can leave)
    int64_t mapped_chunks() const { return mapped_; }
    int64_t total_chunks() const { return total_chunks_; }
    double resident_fraction() const;          // experts on the card / all experts (by count)
    uint64_t evicted_chunks() const { return evicted_; }
    uint64_t promoted_chunks() const { return promoted_; }
    std::string report() const;

private:
    struct Impl;
    Impl* p_ = nullptr;
    uint64_t gran_ = 0;
    int64_t mapped_ = 0, total_chunks_ = 0;
    uint64_t evicted_ = 0, promoted_ = 0;
};

}  // namespace strata::q4lite
