#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/execution/compiled_backend.hpp"
#include "strata/execution/engine_builder.hpp"
#include <algorithm>

namespace strata::glimmer {

inline constexpr execution::Backend serve_backend() noexcept {
    const auto b = execution::compiled_backend();
    return b == execution::Backend::cpu ? execution::Backend::cuda : b;
}

inline constexpr int kMaxBatchSlots = 64;
inline constexpr int kMaxDflashTokens = 15;
inline constexpr int kMaxSoloVerifyRows = 64;
inline constexpr int kMaxGpus = 2;

inline constexpr bool kv_format_supported(execution::Backend backend, memory::KvFormat fmt) noexcept {
    if (backend == execution::Backend::cpu) return false;
    switch (fmt) {
    case memory::KvFormat::Fp16:
    case memory::KvFormat::Q8_0:
    case memory::KvFormat::Q5_0:
    case memory::KvFormat::Q4_0:
    case memory::KvFormat::Q4_1:
        return true;
    case memory::KvFormat::NvFp4:
        // Native 1x16 NVFP4 global KV is Blackwell CUDA-only (HIP/SYCL/Metal have no native NVFP4 KV).
        return backend == execution::Backend::cuda;
    default:
        return false;
    }
}

// The line protocol admits each prompt on its own. Its next decode
// advances all live slots. A solo allocation cannot back other slots.
// DFlash-2 drafting (--draft) runs on solo GEN turns and pauses during
// multi-request BGEN steps (solo_only_in_batch): requesting --draft with
// --parallel > 1 succeeds when DFlash-2 is loaded and fails closed if
// the drafter failed to load or draft_k exceeds the real DFlash-2 cap (15).
inline execution::ExecutionSchedule serve_schedule(
    execution::Backend backend, int requested, int slots, int gpus, bool paged,
    bool vision_loaded, bool require_vision,
    bool dflash_loaded = false, bool require_dflash = false, int draft_k = 0,
    std::optional<memory::KvFormat> actual_kv = std::nullopt,
    std::optional<memory::KvFormat> requested_kv = std::nullopt) {
    using namespace execution;
    auto fail = [](const char* msg) -> ExecutionSchedule {
        ExecutionSchedule out{};
        out.error = msg;
        return out;
    };
    if (backend == Backend::cpu) return fail("Glimmer requires a GPU backend");
    if (gpus < 1 || gpus > kMaxGpus) return fail("Glimmer supports 1 or 2 GPUs");
    if (actual_kv && !kv_format_supported(backend, *actual_kv))
        return fail("unsupported Glimmer KV format for backend");
    if (requested_kv && !kv_format_supported(backend, *requested_kv))
        return fail("unsupported Glimmer KV format for backend");
    const int cap_slots = (std::max)(0, (std::min)(kMaxBatchSlots, slots));
    ExecutionCapabilities caps{};
    caps.backend = backend;
    caps.max_sequences = caps.max_decode_rows = cap_slots;
    caps.kv = actual_kv;
    caps.features.private_state = paged && gpus == 1;
    caps.features.cancel = true;
    caps.features.vision = vision_loaded ? VisionMode::exclusive : VisionMode::disabled;
    if (dflash_loaded) {
        caps.draft = {DrafterKind::dfly2, kMaxDflashTokens, false, true};
        caps.draft_reservation = (requested > 1)
            ? SpeculationReservation::solo_only_in_batch
            : SpeculationReservation::mandatory_per_writer;
    }
    const int verify_budget = (std::min)(
        kMaxSoloVerifyRows,
        (std::max)(cap_slots, dflash_loaded ? (1 + kMaxDflashTokens) : cap_slots));
    caps.max_verify_rows = verify_budget;

    ExecutionRequest req{};
    req.backend = backend;
    req.sequences = requested;
    req.kv = requested_kv;
    req.required.cancel = requested > 1;
    if (require_vision) req.required.vision = VisionMode::exclusive;
    if (require_dflash) {
        req.drafter = DrafterKind::dfly2;
        req.draft_tokens = (draft_k == 0) ? 1 : draft_k;
    }
    return EngineBuilder{}.with_capabilities(caps).build_schedule(req, verify_budget);
}

} // namespace strata::glimmer

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
