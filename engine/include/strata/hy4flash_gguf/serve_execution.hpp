#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/execution/compiled_backend.hpp"
#include "strata/execution/engine_builder.hpp"
#include "strata/hy4flash_gguf/serve.hpp"

#include <optional>

namespace strata::hy4_flash {

inline constexpr int kMaxMtpDraftTokens = 7;
inline constexpr int kMaxDflyDraftTokens = 7;     // DflyDrafter::kMaxK
inline constexpr int kMaxSuffixDraftTokens = 32;  // SuffixSamDrafter::kMaxDraftTokens / KvCache::kSwaVerifyMargin

inline constexpr execution::Backend serve_backend() noexcept {
    return execution::compiled_for(execution::Backend::hip)
        ? execution::Backend::hip
        : execution::Backend::cuda;
}

inline constexpr std::optional<memory::KvFormat> serve_kv_format(int format) noexcept {
    switch (format) {
    case kKvF32:   return memory::KvFormat::Fp32;
    case kKvF16:   return memory::KvFormat::Fp16;
    case kKvQ8:    return memory::KvFormat::Q8_0;
    case kKvQ5:    return memory::KvFormat::Q5_0;
    case kKvQ4:    return memory::KvFormat::Q4_0;
    case kKvNvfp4: return memory::KvFormat::NvFp4;
    case kKvFp8:   return memory::KvFormat::Fp8;
    default:       return std::nullopt;
    }
}

// This loop serves a single GEN at a time. Conversation cache entries
// are snapshots, not additional active sessions.
// Verification rows equal 1 (current token) + active drafter capacity when
// MTP or DFly/suffix is loaded, or 1 for plain serial decode. Passing a
// non-zero available_verify_rows enforces MX-1 against that exact row budget.
inline execution::ExecutionSchedule serve_execution(const ServeState& state,
                                                    const execution::ExecutionRequest& request,
                                                    int available_verify_rows = 0) {
    using execution::DrafterKind;
    auto fail = [](const char* msg) -> execution::ExecutionSchedule {
        execution::ExecutionSchedule out{};
        out.error = msg;
        return out;
    };
    if (state.mtp && state.dfly) {
        return fail("MTP and DFly drafters are mutually exclusive");
    }
    execution::ExecutionCapabilities caps{};
    caps.backend = serve_backend();
    caps.max_sequences = caps.max_decode_rows = 1;
    if (state.cache) {
        const auto fmt = serve_kv_format(state.cache->format);
        if (!fmt) return fail("invalid Hy4 KV cache format");
        caps.kv = *fmt;
        caps.features.grow_kv = state.cache->elastic;
    }
    caps.features.cancel = true;
    caps.features.sampling = true;
    if (!state.vision_shard.empty()) caps.features.vision = execution::VisionMode::exclusive;
    int cap_verify = 1;
    if (state.mtp) {
        if (state.draft_tokens > kMaxMtpDraftTokens)
            return fail("MTP draft_tokens exceeds Hy4 limit (7)");
        const int k = state.draft_tokens > 0 ? state.draft_tokens : 0;
        caps.draft = {DrafterKind::mtp, k, false, false};
        cap_verify = 1 + k;
    } else if (state.dfly && (state.dfly_model || state.enable_suffix)) {
        if (state.cache && state.cache->format == kKvF32)
            return fail("DFly/suffix speculation requires non-F32 KV cache");
        const int cap_k = state.dfly_model ? kMaxDflyDraftTokens : kMaxSuffixDraftTokens;
        if (state.dfly_k_max > cap_k)
            return fail(state.dfly_model ? "DFly2 draft width exceeds kMaxK (7)"
                                         : "suffix draft width exceeds kMaxDraftTokens (32)");
        const int k = state.dfly_k_max > 0 ? state.dfly_k_max : 0;
        caps.draft = {state.dfly_model ? DrafterKind::dfly2 : DrafterKind::suffix,
                      k, false, true};
        cap_verify = 1 + k;
    }
    caps.max_verify_rows = cap_verify;
    const int verify_budget = available_verify_rows == 0 ? cap_verify : available_verify_rows;
    return execution::EngineBuilder{}.with_capabilities(caps).build_schedule(request, verify_budget);
}

} // namespace strata::hy4_flash

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
