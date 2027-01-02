#pragma once

// Thin Ling-3.2-Air adapter over `strata::execution::plan_json` (`strata-engine-plan` v1).

#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/execution/plan_json.hpp"
#include "strata/ling32/ling32_tier_planner.hpp"
#include "strata/ling32/serve_execution.hpp"
#include "strata/memory/kv_format.hpp"

#include <string>

namespace strata::ling32 {

struct Ling32ProbeRejection {
    const char* code = "engine_probe_failed";
    std::string message;
    const char* component = "builder";
};

struct Ling32ProbeV1Input : execution::plan_json::EnginePlanProbeBase {
    Ling32ProbeV1Input() {
        context_tokens = 8192;
        has_kv_grow = true;
        has_prefill_chunk = true;
        prefill_chunk = 1024;
        max_resident_safe = 1;
        private_state_isolated = true;
        cancel_supported = true;
        drafter_compat_sampling = true;
        vision_supported_in_builder = true;
    }

    Ling32ProbeRejection rejection{};
    memory::KvFormat kv_format = memory::KvFormat::Fp32;
    bool kv_elastic = false;
    int kv_elastic_start_ctx = 0;
    double kv_mib_at_ctx = 0.0;
    TierMode tier_mode = TierMode::A;
    bool pool_mode = false;
    bool has_host_ram = false;
    double host_ram_pageable_mib = 0.0;
};

inline std::string format_ling32_probe_v1_json(const Ling32ProbeV1Input& in) {
    namespace pj = execution::plan_json;
    pj::EnginePlanFormatSpec sp{};
    sp.family = "ling32";
    sp.engine_name = "strata-ling32";
    sp.rej_code = in.rejection.code;
    sp.rej_msg = in.rejection.message;
    sp.rej_comp = in.rejection.component;
    sp.kv_format = memory::kv_format_name(in.kv_format);
    sp.kv_placement = in.kv_elastic ? "vram_elastic_vmm" : "vram_static";
    sp.expert_mode = !in.has_expert_metrics ? "unknown"
        : (in.tier_mode == TierMode::A ? "full_vram"
           : (in.tier_mode == TierMode::C ? "ssd_stream"
              : (in.pool_mode ? "dynamic_pool" : "ram_overflow")));
    sp.kv_elastic = in.kv_elastic;
    sp.has_elastic_start_ctx = in.kv_elastic;
    sp.elastic_start_ctx = in.kv_elastic_start_ctx;
    sp.use_shared_kv_mib = true;
    sp.shared_kv_mib = in.kv_mib_at_ctx;
    sp.use_chunk_as_window = true;
    sp.force_host_ram_present = true;
    sp.host_ram_present = in.has_host_ram;
    sp.host_ram_pageable_override = in.host_ram_pageable_mib;
    sp.force_ssd_flag = true;
    sp.ssd_flag = in.has_expert_metrics;
    return pj::format_engine_plan_v1_json(in, sp);
}

}  // namespace strata::ling32

#pragma pop_macro("max")
#pragma pop_macro("min")
