// include/strata/plan/knapsack_profile.hpp - the shared MoE expert-placement knapsack and its first-load cache.
//
// Every MoE family (DSV41, NemoChonk, ...) asks the same question at first load: given
//   * each expert's resident size in bytes, its layer, and how hot the routing profile says it is,
//   * each memory tier's capacity and bandwidth (per-GPU VRAM, system RAM, NVMe directories),
// which expert should live on which tier so that the expected saved latency is maximised?
//
// This module is the ONE answer.  strata::plan::plan() is a pure function of its inputs: no GPU, no
// globals, no I/O, no model headers - any family can call it.  strata::plan::load_or_plan() adds the
// first-load cache: the plan is computed once and saved atomically as <model_dir>/knapsack_profile.bin,
// and every later load of the same model identity with the same budgets reads it back read-only
// (STRATA_KNAPSACK_REFRESH=1 forces a recompute).
//
// The value of an expert e on tier t is the expected latency it saves: hotness(e) * bytes(e) *
// (1/base_bandwidth - 1/bandwidth(t)) - the owner's hotness x bytes / bandwidth model, with the
// placement-independent constant dropped.  The faster the tier, the more it saves; the slowest
// tier in the plan saves nothing.  The planner maximises the sum over all experts (see
// knapsack_profile.cpp for the recurrence).
//
// The cache file is versioned, little-endian and checksummed.  A file from another version, another
// model identity, other budgets, or a damaged one is never trusted: it is ignored and the plan is
// recomputed and rewritten.  A cache hit never writes (it is opened for reading only).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::plan {

// ---- inputs -----------------------------------------------------------------

// One expert to place.  id is the model's stable expert id (the cache maps placements by it);
// bytes is its resident size; layer is kept for the caller and for tie-breaking; hotness is the
// expected number of picks per unit time from the routing profile (0: never picked, still placed).
struct ExpertEntry {
    uint32_t id = 0;
    uint64_t bytes = 0;
    int32_t layer = -1;
    double hotness = 0.0;
};

enum class TierKind : uint8_t { Gpu = 0, Ram = 1, Nvme = 2 };
const char* tier_kind_name(TierKind kind);

// One memory tier.  A Gpu tier is one card (device = its runtime ordinal); an Nvme tier is one
// directory (path); Ram holds neither.  capacity_bytes is the tier's total budget, bandwidth_gbps its
// streaming bandwidth (the value model divides by it; a missing or non-positive figure is replaced by
// the slowest real tier's and reported in Placement::notes).  min_bytes is a floor applied BEFORE the
// knapsack: the coldest experts are fixed into the tier until it is met (or nothing else fits), the
// knapsack plans the rest, and Placement::minimums_met says whether every floor was reached.
struct TierSpec {
    TierKind kind = TierKind::Gpu;
    uint64_t capacity_bytes = 0;
    double bandwidth_gbps = 0.0;
    int device = -1;
    std::string path;
    uint64_t min_bytes = 0;
};

struct PlanOptions {
    // Taken off EVERY tier's capacity before planning (a card's K/V cache, workspace, ...).
    uint64_t reserve_bytes = 0;
    // The exact branch-and-bound runs at or below this many experts; above it the greedy plan is
    // returned with optimal = false (the fractional bound in upper_bound still certifies it).
    uint64_t exact_max_entries = 256;
    // Branch-and-bound nodes before the best placement found so far is returned.
    uint64_t node_budget = 65536;
    // Bandwidth of the implicit overflow tier (0: the slowest real tier's).
    double overflow_bandwidth_gbps = 0.0;
};

// ---- outputs ----------------------------------------------------------------

struct ExpertPlacement {
    uint32_t id = 0;
    int32_t layer = -1;
    // Index into the tiers given to plan(); tiers.size() is the implicit overflow tier (experts
    // that fit nowhere; it has no capacity limit).
    int32_t tier = 0;
    int32_t device = -1;   // the GPU ordinal for Gpu tiers, -1 otherwise
    uint64_t bytes = 0;
    double hotness = 0.0;
    double value = 0.0;    // the expected latency saved on its tier (see plan())
};

struct Placement {
    // One per input entry, in the entries' input order.
    std::vector<ExpertPlacement> experts;
    // One per tier, then the overflow tier: how many bytes and how many experts each holds.
    std::vector<uint64_t> tier_bytes;
    std::vector<uint64_t> tier_count;
    double value = 0.0;         // the sum of the experts' values
    double upper_bound = 0.0;   // the fractional (Dantzig) relaxation's optimum
    bool optimal = false;      // the exact search closed (or the greedy already met the bound)
    bool minimums_met = true;  // every TierSpec::min_bytes was reached
    std::vector<std::string> notes;
};

// The pure planner: no I/O, no environment, deterministic (equal inputs give an equal Placement).
Placement plan(const std::vector<ExpertEntry>& entries, const std::vector<TierSpec>& tiers,
               const PlanOptions& options = PlanOptions{});

// ---- the first-load cache ----------------------------------------------------

struct CacheLoad {
    Placement placement;
    bool from_cache = false;   // the profile on disk was valid and used (read-only)
    bool saved = false;        // a fresh plan was written to <model_dir>/knapsack_profile.bin
    bool refreshed = false;    // STRATA_KNAPSACK_REFRESH=1 was set: replanned despite a valid file
    std::string note;          // what happened, for the load log
};

// Reads <model_dir>/knapsack_profile.bin when it matches model_identity, the tiers/options and the
// entries exactly, and otherwise plans and saves it atomically (a temporary file, then a rename).
// An empty model_dir plans without a cache.  A file that cannot be read or written is a note, never
// a failure: the caller always gets a placement.
CacheLoad load_or_plan(const std::string& model_dir, const std::string& model_identity,
                       const std::vector<TierSpec>& tiers, const std::vector<ExpertEntry>& entries,
                       const PlanOptions& options = PlanOptions{});

inline constexpr char kKnapsackProfileFile[] = "knapsack_profile.bin";
inline constexpr char kKnapsackRefreshEnv[] = "STRATA_KNAPSACK_REFRESH";

}  // namespace strata::plan
