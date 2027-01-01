#pragma once

// Thin NCX adapter over `strata::execution::plan_json` (`strata-engine-plan` v1).

#include "ncx_batch_plan.hpp"
#include "strata/execution/plan_json.hpp"

#include <cstring>
#include <string>
#include <string_view>

namespace ncx {

inline const char* normalize_rejection_code(const char* code) noexcept {
    return strata::execution::plan_json::normalize_rejection_code(code);
}

inline const char* normalize_vision_mode(std::string_view mode, bool has_vision) noexcept {
    if (!has_vision) return "off";
    if (mode == "gpu") return "gpu";
    if (mode == "cpu") return "cpu";
    return "on";
}

inline const char* kv_placement_name(KvStorageMode m, bool ssd_spill, bool known = true) noexcept {
    if (!known) return "unknown";
    switch (m) {
    case KvStorageMode::fixed_vram:  return "vram_static";
    case KvStorageMode::elastic_vmm: return "vram_elastic_vmm";
    case KvStorageMode::host_stream: return ssd_spill ? "ssd_spill" : "vram_plus_host_stream";
    }
    return "unknown";
}

struct LegacyNcxPlanFields {
    bool present = false;
    double context_gib = 0.0, trunk_gib = 0.0, state_gib = 0.0, kv_max_gib = 0.0;
    bool kv_elastic = false;
    double scratch_gib = 0.0, experts_gib = 0.0;
    bool full = false;
    int pool_slots = 0, slots_at_context = 0, scratch_slots = 0;
    double planned_start_vram_gib = 0.0, budget_gib = 0.0;
};

struct EngineProbeV1Input : strata::execution::plan_json::EnginePlanProbeBase {
    Rejection rejection{};
    KvFormatId kv_format = KvFormatId::bf16;
    bool kv_placement_known = true;
    KvStorageMode kv_storage = KvStorageMode::fixed_vram;
    bool ssd_spill = false;
    bool full_vram = false;
    LegacyNcxPlanFields legacy{};
};

inline std::string infer_limiting_factor(bool feasible, const Rejection& rej,
                                         bool has_expert_metrics, bool full_vram) noexcept {
    if (feasible) return "none";
    const char* c = normalize_rejection_code(rej.code);
    if (std::strcmp(c, "kv_full_context_breaches_expert_pool_floor") == 0) return "expert_pool_floor";
    if (std::strcmp(c, "out_of_vram_budget") == 0) return has_expert_metrics && !full_vram ? "expert_pool_floor" : "kv_vram";
    if (std::strcmp(c, "out_of_host_ram_budget") == 0) return "host_ram";
    if (std::strcmp(c, "vision_unsupported_in_engine_builder") == 0) return "vision_headroom";
    return "unknown";
}

inline std::string format_engine_probe_v1_json(const EngineProbeV1Input& in) {
    namespace pj = strata::execution::plan_json;
    const bool elastic = (in.kv_storage == KvStorageMode::elastic_vmm);
    std::string legacy_json;
    if (in.legacy.present) {
        pj::JsonWriter lw;
        lw.raw("{");
        lw.kv_f("context_gib", in.legacy.context_gib, false, false);
        lw.kv_f("trunk_gib", in.legacy.trunk_gib);
        lw.kv_f("state_gib", in.legacy.state_gib);
        lw.kv_f("kv_max_gib", in.legacy.kv_max_gib);
        lw.kv_b("kv_elastic", in.legacy.kv_elastic);
        lw.kv_f("scratch_gib", in.legacy.scratch_gib);
        lw.kv_f("experts_gib", in.legacy.experts_gib);
        lw.kv_s("expert_mode", in.legacy.full ? "full" : "pool");
        lw.kv_i("pool_slots", in.legacy.pool_slots);
        lw.kv_i("slots_at_context", in.legacy.slots_at_context);
        lw.kv_i("scratch_slots", in.legacy.scratch_slots);
        lw.kv_f("planned_start_vram_gib", in.legacy.planned_start_vram_gib);
        lw.kv_f("budget_gib", in.legacy.budget_gib);
        lw.raw("}");
        legacy_json = std::move(lw.out);
    }

    pj::EnginePlanFormatSpec sp{};
    sp.family = "nemochonk";
    sp.engine_name = "ncx";
    sp.rej_code = in.rejection.code;
    sp.rej_msg = in.rejection.message ? std::string_view(in.rejection.message) : std::string_view{};
    sp.rej_comp = in.rejection.component;
    sp.kv_format = kv_format_name(in.kv_format);
    sp.kv_placement = kv_placement_name(in.kv_storage, in.ssd_spill, in.kv_placement_known);
    sp.expert_mode = !in.has_expert_metrics ? "unknown" : (in.full_vram ? "full_vram" : "dynamic_pool");
    sp.kv_elastic = elastic;
    sp.has_elastic_start_ctx = elastic && in.kv_placement_known;
    sp.detailed_vram = true;
    sp.legacy_ncx_json = legacy_json;
    return pj::format_engine_plan_v1_json(in, sp);
}

}  // namespace ncx
