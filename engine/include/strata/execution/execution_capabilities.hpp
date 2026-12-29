#pragma once

#include "strata/execution/numerical_contract.hpp"
#include "strata/memory/kv_format.hpp"

#include <algorithm>
#include <optional>

namespace strata::execution {

enum class DrafterKind : std::uint8_t { none, mtp, dfly2, dspark, dmtp, suffix, external };
enum class VisionMode : std::uint8_t { disabled, exclusive, concurrent };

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
};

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

struct ExecutionSchedule {
    int sequences = 0;
    int decode_rows = 0;
    const char* error = nullptr;

    constexpr bool split() const noexcept { return sequences > decode_rows; }
    constexpr explicit operator bool() const noexcept { return !error && decode_rows > 0; }
};

// Intersect effective runtime capacity with the current row budget. A
// successful split is visible to the scheduler. Never reduce residency or
// relax a required feature to make a request fit.
constexpr ExecutionSchedule resolve_execution(const ExecutionCapabilities& caps,
                                              const ExecutionRequest& req,
                                              int available_rows) noexcept {
    if (caps.backend != req.backend) return {0, 0, "execution backend mismatch"};
    if (req.sequences < 1 || req.sequences > caps.max_sequences)
        return {0, 0, "sequence capacity exceeded"};
    const int rows = (std::min)({req.sequences, caps.max_decode_rows, available_rows});
    if (req.min_decode_rows < 1 || rows < req.min_decode_rows)
        return {0, 0, "insufficient decode rows"};
    if (rows < req.sequences && !caps.split_windows)
        return {0, 0, "runtime cannot split decode windows"};

    const auto& have = caps.features;
    const auto& need = req.required;
    if ((req.sequences > 1 || need.private_state) && !have.private_state)
        return {0, 0, "independent sequence state required"};
    if (need.prefill_sequences < 1 || need.prefill_sequences > req.sequences ||
        need.prefill_sequences > have.prefill_sequences)
        return {0, 0, "prefill width unavailable"};
    if (need.yield_prefill && !have.yield_prefill) return {0, 0, "prefill cannot yield"};
    if (need.mixed_step && (!have.mixed_step || need.prefill_sequences >= req.sequences))
        return {0, 0, "mixed prefill and decode unavailable"};
    if (need.cancel && !have.cancel) return {0, 0, "targeted cancellation unavailable"};
    if (need.resume && !have.resume) return {0, 0, "resume unavailable"};
    if (need.rollback && !have.rollback) return {0, 0, "rollback unavailable"};
    if (need.shared_prefix && !have.shared_prefix) return {0, 0, "prefix sharing unavailable"};
    if (need.grow_kv && !have.grow_kv) return {0, 0, "KV growth unavailable"};
    if (req.kv && (!memory::valid_format(*req.kv) || req.kv != caps.kv))
        return {0, 0, "KV format unavailable"};
    if (need.sampling && !have.sampling) return {0, 0, "sampling unavailable"};
    if (need.vision > have.vision) return {0, 0, "requested image scheduling unavailable"};
    if (req.quality != Quality::unchecked && req.quality != caps.quality)
        return {0, 0, "numerical guarantee unavailable"};

    if (req.drafter == DrafterKind::none) {
        if (req.draft_tokens != 0) return {0, 0, "draft tokens without a drafter"};
    } else {
        if (req.drafter != caps.draft.kind || req.draft_tokens < 1 ||
            req.draft_tokens > caps.draft.max_tokens)
            return {0, 0, "draft kind or length unavailable"};
        if (req.sequences > 1 && !caps.draft.batched)
            return {0, 0, "batched drafting unavailable"};
        if (need.sampling && !caps.draft.sampled)
            return {0, 0, "sampled drafting unavailable"};
    }
    return {req.sequences, rows, nullptr};
}

} // namespace strata::execution
