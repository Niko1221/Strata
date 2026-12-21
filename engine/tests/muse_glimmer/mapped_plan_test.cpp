// Standalone, C++20. No CUDA runtime, GGUF or model required.
#include "placement.hpp"
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace mg = strata::muse_glimmer;
namespace {
constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t table = 8192 * 144;
constexpr int mapped = int(mg::Tier::kMappedEmbedding);
constexpr int pinned = int(mg::Tier::kRamPinned);
constexpr int gpu = int(mg::Tier::kVram);

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Result {
    mg::PlacementPlan plan;
    int64_t slot{};
    bool selected{};
};

Result choose(const std::vector<mg::MatFootprint>& rows, mg::TierBudget b, uint64_t bytes = table) {
    Result r;
    r.plan = mg::plan_staged_matrices(rows, b, r.slot);
    r.selected = mg::plan_mapped_embedding(rows, b, bytes, r.plan, r.slot);
    require(r.plan.mats.size() == rows.size(), "lost matrix");
    require(r.plan.tier_count[mapped] == unsigned(r.selected), "wrong mapped count");
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& m = r.plan.mats[i];
        require(m.name == rows[i].name && m.bytes == rows[i].bytes && m.layer == rows[i].layer,
                "matrix order or size changed");
        if (m.tier == mg::Tier::kMappedEmbedding)
            require(m.name == "token_embd.weight" && m.layer == -1, "wrong tensor mapped");
    }
    if (r.selected) {
        require(r.plan.fits, "mapped plan did not fit");
        require(r.plan.tier_bytes[mapped] == bytes, "wrong mapped bytes");
        require(r.plan.tier_bytes[pinned] + bytes <= uint64_t(b.pinned_bytes), "pinned budget exceeded");
        require(r.plan.tier_bytes[gpu] + 2 * uint64_t(r.slot) <= uint64_t(b.vram_bytes), "stage overflow");
    }
    return r;
}
}  // namespace

int main() {
    try {
        const std::vector<mg::MatFootprint> rows = {
            {"output.weight", -1, table}, {"token_embd.weight", -1, table},
            {"layers", 0, 8 * 599040}, {"output_norm.weight", -1, 1024},
        };
        mg::TierBudget b{6 * int64_t(MiB), 4 * int64_t(MiB), 12 * int64_t(MiB), 0};
        const auto hit = choose(rows, b);
        require(hit.selected && !hit.slot, "fixture must select the mapped input without staging");
        require(hit.plan.tier_bytes[gpu] == 5972992, "unexpected retained bytes");
        require(mg::placement_table(hit.plan).find("RAM mapped") != std::string::npos, "missing table row");
        require(mg::directly_addressable(hit.plan.mats[1].tier), "mapped embedding would be staged");
        require(!mg::directly_addressable(mg::Tier::kRamPinned), "ordinary pin bypasses staging");

        b.vram_bytes = 7152640;
        auto full = choose(rows, b);
        require(!full.selected && !full.slot && full.plan.fits, "must prefer exact VRAM fit");
        require(mg::placement_table(full.plan).find("RAM mapped") == std::string::npos, "extra legacy row");
        --b.vram_bytes;
        require(choose(rows, b).selected, "one byte short must permit replan");
        b.pinned_bytes = table - 1;
        require(!choose(rows, b).selected, "one byte short in pinned budget");
        b.pinned_bytes = table;
        require(choose(rows, b).selected, "exact pin budget");
        require(!choose(rows, b, table + 1).selected, "wrong table length");
        auto reserved = rows;
        reserved[1].resident_only = true;
        require(!choose(reserved, b).selected, "cannot demote a reserved weight");
        auto foreign = rows;
        foreign[1].name = "blk.0.not_an_embedding";
        require(!choose(foreign, b).selected, "cannot map an unrelated tensor");
        auto duplicate = rows;
        duplicate.push_back(rows[1]);
        require(!choose(duplicate, b).selected, "ambiguous embedding");
        require(!choose(rows, mg::TierBudget{}).selected, "unbounded planner should be unchanged");

        // Keep both slots for remaining streamed tensors, not for the 1.125 MiB table.
        const std::vector<mg::MatFootprint> partial = {
            {"token_embd.weight", -1, table}, {"a", 0, MiB}, {"b", 1, MiB},
            {"c", 2, MiB}, {"d", 3, MiB}, {"e", 4, MiB/2},
        };
        b = {4 * int64_t(MiB), 2 * int64_t(MiB), 8 * int64_t(MiB), 0};
        const auto mixed = choose(partial, b);
        require(mixed.selected && mixed.slot == int64_t(MiB), "remaining staged matrix size");
        require(mixed.plan.tier_bytes[pinned] == MiB / 2, "remaining pinned quota");
        std::puts("PASS mapped embedding planner");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
