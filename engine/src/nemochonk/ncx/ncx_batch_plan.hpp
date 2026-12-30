#pragma once

#include "strata/execution/engine_builder.hpp"
#include "strata/models/nemochonk/descriptor.hpp"

namespace ncx {

inline constexpr int max_request_slots = 4;
inline constexpr int min_expert_pool_slots = 8;

// All active text slots share one forward. Prefill can yield between
// chunks, but it never shares a forward with another prompt or a decode.
inline strata::execution::ExecutionCapabilities batch_capabilities(bool growing_kv) {
    using namespace strata::execution;
    ExecutionCapabilities caps{};
    caps.backend = Backend::cuda;
    caps.max_sequences = caps.max_decode_rows = max_request_slots;
    caps.kv = strata::memory::KvFormat::Bf16;
    caps.features.private_state = true;
    caps.features.grow_kv = growing_kv;
    caps.features.yield_prefill = true;
    caps.features.cancel = true;
    caps.features.resume = true;
    caps.features.sampling = true;
    return caps;
}

inline strata::execution::BuildResult build_bf16_batch_plan(
    int requests, strata::execution::ExecutionBudget budget,
    std::int64_t resident_experts, std::int64_t total_experts, bool growing_kv) {
    using namespace strata::execution;
    if (requests < 2 || requests > max_request_slots)
        return {BuildError::invalid_contract, "expected two to four request slots", {}};
    if (resident_experts < 0 || total_experts <= 0 || resident_experts > total_experts)
        return {BuildError::invalid_runtime_policy, "invalid NCX expert placement", {}};

    // A pooled load must fit at least one minimum allocation. The allocator
    // checks the realized pool again after mapping the other buffers.
    if (resident_experts < total_experts && resident_experts < min_expert_pool_slots)
        return {BuildError::budget_exhausted, "NCX expert pool needs at least eight slots", {}};

    ExecutionContract contract{};
    contract.numerical.profile.backend = Backend::cuda;
    contract.acceptance.indexed_slots = true;
    contract.acceptance.max_slots = requests;
    contract.acceptance.max_verify_rows = requests;

    auto& required = contract.features.emplace();
    required.grow_kv = true;
    required.yield_prefill = true;
    required.cancel = true;
    required.resume = true;
    required.sampling = true;

    const auto caps = batch_capabilities(growing_kv);
    SchedulerConfig cfg{};
    cfg.backend_caps = {caps.backend, caps.max_decode_rows, caps.max_sequences, true, true, alignof(float)};
    cfg.budget = budget;
    cfg.placement_facts.batch = requests;
    cfg.placement_facts.native = true;
    cfg.placement_facts.slots = resident_experts;
    cfg.placement_facts.total_slots = cfg.memory_policy.total_slots = total_experts;
    cfg.placement_facts.kv = cfg.memory_policy.kv = cfg.prepared.kv = strata::memory::KvFormat::Bf16;

    return EngineBuilder{}.with_model(strata::models::nemochonk::kDescriptor)
                          .with_capabilities(caps)
                          .with_contract(contract)
                          .with_scheduler(cfg)
                          .build();
}

} // namespace ncx
