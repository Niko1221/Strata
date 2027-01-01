#pragma once

#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/execution/numerical_contract.hpp"
#include "strata/memory/kv_format.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace strata::execution {

enum class DrafterKind : std::uint8_t { none, mtp, dfly2, dspark, dmtp, suffix, external };
enum class VisionMode : std::uint8_t { disabled, exclusive, concurrent };

// Distinguishes mandatory reservation vs opportunistic runtime eligibility for
// speculative verification rows so an opportunistic capability never silently
// becomes a mandatory reservation that rejects valid occupancy:
// - mandatory_per_writer: every active writer reserves (1 + draft_tokens)
//   verification rows up front (solo Qwen3.6, Ling32 MTP, Hy4.1 MTP/DFly, Inkling2 forced DSpark).
// - opportunistic_spare_rows: each active writer reserves 1 anchor row;
//   proposals opportunistically fill spare rows (verify_rows - active_writers)
//   and pause gracefully to 0 proposals at full occupancy (Qwen3.6/Ornith batch MTP).
// - solo_only_in_batch: drafter reserves (1 + draft_tokens) rows for solo turns
//   and stays disabled (0 proposals) during multi-request batched decode (Glimmer).
enum class SpeculationReservation : std::uint8_t {
    mandatory_per_writer = 0,
    opportunistic_spare_rows = 1,
    solo_only_in_batch = 2,
};

// One selected route (artifact, provider, placement and mode). Report only
// combinations the engine can actually run together. A sampled target need
// not support sampled verification, even with the same draft weights.
struct DraftCapabilities {
    DrafterKind kind = DrafterKind::none;
    int max_tokens = 0;
    bool batched = false;
    bool sampled = false;
};

struct ExecutionFeatures {
    int prefill_sequences = 1;  // prompts sharing work, independent of chunk size
    bool yield_prefill = false;
    bool mixed_step = false;
    bool private_state = false;
    bool cancel = false;
    bool resume = false;
    bool rollback = false;
    bool shared_prefix = false;
    bool grow_kv = false;
    bool sampling = false;
    VisionMode vision = VisionMode::disabled;
};

// State 1 (Capability): what the selected (model, artifact, provider, placement)
// can execute without silent fallback.
struct ExecutionCapabilities {
    Backend backend = Backend::cpu;
    int max_sequences = 0;
    int max_decode_rows = 0;
    bool split_windows = false;
    ExecutionFeatures features{};
    // Empty for an engine with an opaque cache. Never satisfies a typed request.
    std::optional<memory::KvFormat> kv;
    DraftCapabilities draft{};
    Quality quality = Quality::unchecked;
    // Verification row budget independent of simultaneous decode writers.
    // 0 defers to the caller-supplied available_rows bound for legacy callers.
    int max_verify_rows = 0;
    int min_expert_pool_slots = 0;
    int min_decode_rows = 1;
    SpeculationReservation draft_reservation = SpeculationReservation::mandatory_per_writer;
};

// State 2 (Request): what the caller explicitly asks the engine to guarantee.
struct ExecutionRequest {
    Backend backend = Backend::cpu;
    int sequences = 1;
    int min_decode_rows = 1;
    ExecutionFeatures required{};
    std::optional<memory::KvFormat> kv;
    DrafterKind drafter = DrafterKind::none;
    int draft_tokens = 0;
    Quality quality = Quality::unchecked;
};

// State 3 (Reservation): mandatory capacity reserved at startup plus explicit
// runtime eligibility bounds for opportunistic speculation.
struct ExecutionSchedule {
    int sequences = 0;
    int decode_rows = 0;
    const char* error = nullptr;
    int verify_rows = 0;
    int draft_tokens = 0;
    SpeculationReservation draft_reservation = SpeculationReservation::mandatory_per_writer;
    bool split_windows = false;
    std::optional<memory::KvFormat> kv{};
    DrafterKind drafter = DrafterKind::none;
    VisionMode vision = VisionMode::disabled;
    bool grow_kv = false;
    int min_expert_pool_slots = 0;

    constexpr bool split() const noexcept { return sequences > decode_rows; }
    constexpr bool requires_mandatory_draft_rows() const noexcept {
        return draft_tokens > 0 && draft_reservation == SpeculationReservation::mandatory_per_writer;
    }
    // Mandatory verification row floor required at allocation time.
    constexpr int required_verify_rows() const noexcept {
        if (decode_rows <= 0) return 0;
        if (draft_tokens <= 0) return decode_rows;
        switch (draft_reservation) {
        case SpeculationReservation::mandatory_per_writer: {
            const std::int64_t need = std::int64_t(decode_rows) * (1 + std::int64_t(draft_tokens));
            return need > 1000000000 ? 1000000000 : static_cast<int>(need);
        }
        case SpeculationReservation::opportunistic_spare_rows:
            return decode_rows;
        case SpeculationReservation::solo_only_in_batch: {
            const std::int64_t solo = 1 + std::int64_t(draft_tokens);
            const std::int64_t need = (std::max)(std::int64_t(decode_rows), solo);
            return need > 1000000000 ? 1000000000 : static_cast<int>(need);
        }
        }
        return decode_rows;
    }
    // State 5 (Runtime eligibility): maximum speculative proposal rows permitted
    // in a step with `active_writers` active decode writers.
    constexpr int max_step_proposals(int active_writers) const noexcept {
        if (draft_tokens <= 0 || active_writers <= 0 || active_writers > decode_rows) return 0;
        const int spare = verify_rows - active_writers;
        if (spare <= 0) return 0;
        switch (draft_reservation) {
        case SpeculationReservation::mandatory_per_writer:
        case SpeculationReservation::opportunistic_spare_rows: {
            const std::int64_t cap = std::int64_t(active_writers) * std::int64_t(draft_tokens);
            return static_cast<int>((std::min)(std::int64_t(spare), cap));
        }
        case SpeculationReservation::solo_only_in_batch:
            return active_writers == 1 ? (std::min)(spare, draft_tokens) : 0;
        }
        return 0;
    }
    constexpr explicit operator bool() const noexcept {
        return !error && decode_rows > 0 && verify_rows >= required_verify_rows();
    }
};

// Intersect effective runtime capacity with the current verification row budget.
// Separate simultaneous decode writers (decode_rows) from verification rows
// (verify_rows) and honor mandatory vs opportunistic reservation semantics.
// A successful split is visible to the scheduler.
// Never reduce residency or relax a required feature to make a request fit.
constexpr ExecutionSchedule resolve_execution(const ExecutionCapabilities& caps,
                                              const ExecutionRequest& req,
                                              int available_rows) noexcept {
    auto fail = [&](const char* msg) constexpr noexcept -> ExecutionSchedule {
        ExecutionSchedule out{};
        out.error = msg;
        out.draft_reservation = caps.draft_reservation;
        return out;
    };

    if (caps.backend != req.backend) return fail("execution backend mismatch");
    if (caps.max_verify_rows < 0) return fail("invalid verification row capacity");
    if (caps.min_decode_rows < 1) return fail("invalid minimum decode rows");
    if (req.sequences < 1 || req.sequences > caps.max_sequences)
        return fail("sequence capacity exceeded");
    if (req.min_decode_rows < 1) return fail("insufficient decode rows");

    const int verify_budget = caps.max_verify_rows > 0
        ? (std::min)(caps.max_verify_rows, available_rows)
        : available_rows;
    if (caps.max_decode_rows < 1 || verify_budget < 1)
        return fail("insufficient decode rows");

    const auto& have = caps.features;
    const auto& need = req.required;
    if ((req.sequences > 1 || need.private_state) && !have.private_state)
        return fail("independent sequence state required");
    if (need.prefill_sequences < 1 || need.prefill_sequences > req.sequences ||
        need.prefill_sequences > have.prefill_sequences)
        return fail("prefill width unavailable");
    if (need.yield_prefill && !have.yield_prefill) return fail("prefill cannot yield");
    if (need.mixed_step && (!have.mixed_step || need.prefill_sequences >= req.sequences))
        return fail("mixed prefill and decode unavailable");
    if (need.cancel && !have.cancel) return fail("targeted cancellation unavailable");
    if (need.resume && !have.resume) return fail("resume unavailable");
    if (need.rollback && !have.rollback) return fail("rollback unavailable");
    if (need.shared_prefix && !have.shared_prefix) return fail("prefix sharing unavailable");
    if (need.grow_kv && !have.grow_kv) return fail("KV growth unavailable");
    if (req.kv && (!memory::valid_format(*req.kv) || req.kv != caps.kv))
        return fail("KV format unavailable");
    if (need.sampling && !have.sampling) return fail("sampling unavailable");
    if (need.vision > have.vision) return fail("requested image scheduling unavailable");
    if (!quality_satisfies(caps.quality, req.quality))
        return fail("numerical guarantee unavailable");

    std::int64_t rows_per_writer = 1;
    if (req.drafter == DrafterKind::none) {
        if (req.draft_tokens != 0) return fail("draft tokens without a drafter");
    } else {
        if (req.drafter != caps.draft.kind || req.draft_tokens < 1 ||
            req.draft_tokens > caps.draft.max_tokens)
            return fail("draft kind or length unavailable");
        if (req.sequences > 1 && !caps.draft.batched &&
            caps.draft_reservation != SpeculationReservation::solo_only_in_batch)
            return fail("batched drafting unavailable");
        if (need.sampling && !caps.draft.sampled)
            return fail("sampled drafting unavailable");
        switch (caps.draft_reservation) {
        case SpeculationReservation::mandatory_per_writer:
            rows_per_writer = 1 + std::int64_t(req.draft_tokens);
            break;
        case SpeculationReservation::opportunistic_spare_rows:
            rows_per_writer = 1;
            break;
        case SpeculationReservation::solo_only_in_batch:
            if (std::int64_t(verify_budget) < 1 + std::int64_t(req.draft_tokens))
                return fail("insufficient verification rows for speculation");
            rows_per_writer = 1;
            break;
        }
    }

    const int verify_writers = static_cast<int>(std::int64_t(verify_budget) / rows_per_writer);
    if (verify_writers < 1) return fail("insufficient verification rows for speculation");
    const int rows = (std::min)({req.sequences, caps.max_decode_rows, verify_writers});
    const int effective_min_rows = (std::max)(req.min_decode_rows, caps.min_decode_rows);
    if (rows < effective_min_rows)
        return fail(rows_per_writer > 1 ? "insufficient verification rows for speculation"
                                        : "insufficient decode rows");
    if (rows < req.sequences && !caps.split_windows)
        return fail("runtime cannot split decode windows");

    ExecutionSchedule out{};
    out.sequences = req.sequences;
    out.decode_rows = rows;
    out.verify_rows = verify_budget;
    out.draft_tokens = req.draft_tokens;
    out.draft_reservation = caps.draft_reservation;
    out.split_windows = caps.split_windows;
    out.kv = caps.kv;
    out.drafter = req.drafter;
    out.vision = need.vision;
    out.grow_kv = need.grow_kv;
    out.min_expert_pool_slots = caps.min_expert_pool_slots;
    return out;
}

} // namespace strata::execution

#pragma pop_macro("max")
#pragma pop_macro("min")
