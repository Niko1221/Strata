#pragma once
#include <algorithm>
#include "strata/memory/kv_format.hpp"
#include <cstdint>
#include "strata/execution/plan.hpp"

namespace strata::memory {
constexpr uint64_t MiB = 1ull << 20;
// Includes Alloc's 256-byte lookahead and padding. No suballocation crosses segments.
constexpr uint64_t charge(uint64_t payload) { return (payload + 511) & ~uint64_t(255); }
struct Layout {
    uint64_t bytes = 0;
    int ring = 0;
};
constexpr Layout plan(const execution::ExecutionBudget& budget, uint64_t rows, uint64_t n, uint64_t d,
                      int stages, uint64_t blob) {
    if (rows == 0 || rows > (1u<<20) || !n || n > d || d > (1u<<20) ||
        stages < 0 || stages > 65536 || !blob || blob > (1ull<<32)) return {};
    const uint64_t base = 2*charge(rows*n*4) + charge(rows*d*4) + 2*charge(rows*n*2);
    if (budget.reserved_bytes>budget.available_bytes)return {};
    const uint64_t left=budget.available_bytes-budget.reserved_bytes;
    if (left<base+2*MiB)return {};
    const uint64_t room = left-base-2*MiB;
    const int fit = int(std::min<uint64_t>(stages,room/charge(blob)));
    return {base + fit*charge(blob),fit};
}
} // namespace strata::memory

namespace strata::memory {
struct Placement {
    bool multiple=false, peer=false, native=false, nibble=false, alias=false;
    int64_t slots=0;
    int batch=1;
    int64_t total_slots=0;
    KvFormat kv=KvFormat::Fp16;
    bool eligible() const noexcept {
        return !multiple && !peer && native && !nibble && total_slots>0 && slots==total_slots;
    }
    bool can_lend() const noexcept {return eligible() && !alias && batch>=0 && batch<=1;}
};
struct PlacementPolicy {
    KvFormat kv=KvFormat::Fp16;
    bool queue_start=false;
    bool verify_uploads=false;
    bool partial_loan=false;
    int64_t total_slots=0;
    int reference_slots=0;
    bool valid(const Placement& facts) const noexcept {
        if (reference_slots < 0 || (reference_slots && (reference_slots >= facts.total_slots ||
            facts.multiple || facts.peer || facts.nibble || !facts.native || facts.batch < 2))) return false;
        return valid_format(kv) && kv==facts.kv && (!partial_loan || facts.can_lend()) &&
               (!(queue_start || verify_uploads) || facts.eligible());
    }
    constexpr bool queued_upload(bool arena, bool native, bool nib, bool multiple,
                                 int64_t desired, int64_t resident) const {
        return queue_start && arena && native && !nib && !multiple &&
               total_slots>0 && desired==total_slots && resident==desired;
    }
};
}
