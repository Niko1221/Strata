#pragma once

// Portable C++17 JSON serializer for the `strata-engine-plan` v1 schema
// (`#/$defs/engine_probe_v1`). Shared by engine dry-run planners (`ncx`,
// `strata-ling32`, and future engines) so JSON escaping, finite-number
// sanitization, rejection-code normalization, and schema structure live in one
// single source of truth.

#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

namespace strata::execution::plan_json {

inline const char* normalize_rejection_code(const char* code) noexcept {
    if (!code || !code[0]) return "engine_probe_failed";
    static constexpr const char* kValid[] = {
        "kv_full_context_breaches_expert_pool_floor",
        "vision_unsupported_in_engine_builder",
        "drafter_unsupported_in_engine_builder",
        "kv_format_unsupported",
        "kv_growth_required",
        "parallel_exceeds_max_sequences",
        "private_state_unavailable",
        "provider_op_missing",
        "backend_unsupported",
        "out_of_vram_budget",
        "out_of_host_ram_budget",
        "pack_open_failed",
        "invalid_argument",
        "engine_probe_failed",
    };
    for (const char* v : kValid) {
        if (std::strcmp(code, v) == 0) return v;
    }
    return "engine_probe_failed";
}

struct JsonWriter {
    std::string out;

    void raw(std::string_view s) { out.append(s.data(), s.size()); }
    void key(std::string_view k, bool comma = true) {
        if (comma) out.push_back(',');
        out.push_back('"');
        out.append(k.data(), k.size());
        out.append("\":");
    }
    void escaped(std::string_view s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b");  break;
            case '\f': out.append("\\f");  break;
            case '\n': out.append("\\n");  break;
            case '\r': out.append("\\r");  break;
            case '\t': out.append("\\t");  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
            }
        }
        out.push_back('"');
    }
    void num(double v, bool non_neg = false) {
        if (!std::isfinite(v)) { out.append("0.000"); return; }
        if (non_neg && v < 0.0) v = 0.0;
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.3f", v);
        out.append(buf);
    }
    void kv_s(std::string_view k, std::string_view v, bool c = true) { key(k, c); escaped(v); }
    void kv_os(std::string_view k, std::string_view v, bool c = true) { key(k, c); if (v.empty()) raw("null"); else escaped(v); }
    void kv_b(std::string_view k, bool v, bool c = true) { key(k, c); raw(v ? "true" : "false"); }
    void kv_i(std::string_view k, std::int64_t v, bool c = true) { key(k, c); out.append(std::to_string(v)); }
    void kv_oi(std::string_view k, std::int64_t v, bool ok, bool c = true) { key(k, c); if (!ok) raw("null"); else out.append(std::to_string(v)); }
    void kv_f(std::string_view k, double v, bool non_neg = false, bool c = true) { key(k, c); num(v, non_neg); }
    void kv_of(std::string_view k, double v, bool ok, bool non_neg = false, bool c = true) {
        key(k, c);
        if (!ok || !std::isfinite(v)) raw("null"); else num(v, non_neg);
    }
};

// Shared probe payload fields for all engines emitting `strata-engine-plan` v1.
struct EnginePlanProbeBase {
    std::string backend = "cuda", commit_sha, engine_version;
    bool feasible = false;

    std::string model_pack;
    int context_tokens = 1, requested_sequences = 1;
    bool has_kv_grow = false, kv_grow = false, has_prefill_chunk = false;
    int prefill_chunk = 0;
    std::string vision_mode = "off", drafter = "none";
    bool has_vram_budget_gib = false, has_gpu_total_gib = false, has_vram_reserve_mib = false;
    double vram_budget_gib = 0.0, gpu_total_gib = 0.0;
    int vram_reserve_mib = 0;

    int resident_conversations = 0, max_resident_safe = 0, effective_decode_width = 0;
    int min_decode_rows = 0, verification_rows = 0;
    bool split_windows = false, private_state_isolated = false, cancel_supported = true;
    std::string quality_mode = "bounded";

    bool has_max_safe_tokens = false;
    std::int64_t max_safe_tokens = 0;
    std::string limiting_factor = "unknown";

    bool has_kv_mib = false, kv_growth_safe = false;
    double per_slot_mib_at_ctx = 0.0, total_mib_at_ctx = 0.0;

    bool has_expert_metrics = false;
    int total_experts = 0, vram_slots_at_idle = 0, vram_slots_at_full_ctx = 0;
    int floor_slots_required = 0, unshrinkable_scratch_slots = 0;
    double vram_resident_pct = 0.0, experts_vram_mib = 0.0, experts_ram_mib = 0.0, experts_ssd_mib = 0.0;

    bool has_prefill_metrics = false;
    int chunk_tokens = 0, effective_window_tokens = 0, logits_rows = 0;
    double scratch_vram_mib = 0.0;
    std::string chunk_cap_reason;

    std::string drafter_selected = "none";
    int drafter_k_max = 0;
    double drafter_vram_delta_mib = 0.0;
    bool drafter_compat_concurrency = false, drafter_compat_sampling = false;
    std::string drafter_rejection_reason;

    std::string vision_resolved_mode = "off";
    double vision_vram_idle_mib = 0.0, vision_vram_encode_peak_mib = 0.0;
    bool has_vision_transient_ram = false, vision_supported_in_builder = false;
    double vision_transient_ram_spike_mib = 0.0;
    std::string vision_rejection_reason;

    bool has_vram_metrics = false, has_free_vram_probe = false, has_cuda_graph_pool = false;
    double usable_budget_mib = 0.0, free_vram_at_probe_mib = 0.0, external_vram_used_mib = 0.0;
    double safety_reserve_mib = 0.0, context_overhead_mib = 0.0, trunk_mib = 0.0;
    double state_mib = 0.0, state_per_slot_mib = 0.0, sm120_idx_cache_mib = 0.0;
    double vmm_granule_rounding_mib = 0.0, cuda_graph_pool_mib = 0.0;
    double init_peak_mib = 0.0, steady_idle_mib = 0.0;
    double kv_at_0pct_mib = 0.0, kv_at_50pct_mib = 0.0, kv_at_100pct_mib = 0.0;
    double prefill_scratch_peak_mib = 0.0, vision_encode_peak_mib = 0.0;
    double worst_case_total_peak_mib = 0.0, headroom_at_peak_mib = 0.0;

    bool has_host_ram_avail = false, has_host_ram_pinned = false, has_host_ram_pageable = false;
    bool has_host_ram_rss_steady = false, has_host_ram_rss_peak = false, has_ssd_working_set = false;
    double host_ram_available_mib = 0.0, host_ram_pinned_mib = 0.0, host_ram_pageable_weights_mib = 0.0;
    double host_ram_rss_steady_mib = 0.0, host_ram_rss_peak_mib = 0.0;
    double ssd_working_set_gib = 0.0;
    bool ssd_streaming_active = false;
};

struct EnginePlanFormatSpec {
    std::string_view family, engine_name;
    const char* rej_code = nullptr;
    std::string_view rej_msg;
    const char* rej_comp = nullptr;
    std::string_view kv_format, kv_placement = "unknown", expert_mode = "unknown";
    bool kv_elastic = false, has_elastic_start_ctx = false, detailed_vram = false;
    int elastic_start_ctx = 0;
    bool use_shared_kv_mib = false, use_chunk_as_window = false;
    double shared_kv_mib = 0.0;
    bool force_host_ram_present = false, host_ram_present = false;
    double host_ram_pageable_override = 0.0;
    bool force_ssd_flag = false, ssd_flag = false;
    std::string_view legacy_ncx_json;
};

inline std::string format_engine_plan_v1_json(const EnginePlanProbeBase& in,
                                              const EnginePlanFormatSpec& sp) {
    JsonWriter w;
    w.out.reserve(2600);
    const int req_ctx = (std::max)(1, in.context_tokens);
    const int req_seq = (std::max)(1, in.requested_sequences);
    const std::string_view vis_req = in.vision_mode.empty() ? std::string_view("off") : std::string_view(in.vision_mode);
    const double kv_slot = sp.use_shared_kv_mib ? sp.shared_kv_mib : in.per_slot_mib_at_ctx;
    const double kv_tot  = sp.use_shared_kv_mib ? sp.shared_kv_mib : in.total_mib_at_ctx;
    const bool hr_av = sp.force_host_ram_present ? sp.host_ram_present : in.has_host_ram_avail;
    const bool hr_pi = sp.force_host_ram_present ? sp.host_ram_present : in.has_host_ram_pinned;
    const bool hr_pg = sp.force_host_ram_present ? sp.host_ram_present : in.has_host_ram_pageable;
    const bool hr_rs = sp.force_host_ram_present ? sp.host_ram_present : in.has_host_ram_rss_steady;
    const bool hr_rp = sp.force_host_ram_present ? sp.host_ram_present : in.has_host_ram_rss_peak;
    const double pg_mib = sp.force_host_ram_present ? sp.host_ram_pageable_override : in.host_ram_pageable_weights_mib;
    const bool ssd_ok = sp.force_ssd_flag ? sp.ssd_flag : in.has_ssd_working_set;

    w.raw("{\"schema\":\"strata-engine-plan\",\"schema_version\":1,\"engine\":{");
    w.kv_s("family", sp.family, false);
    w.kv_s("engine_name", sp.engine_name);
    w.kv_s("backend", in.backend.empty() ? std::string_view("cuda") : std::string_view(in.backend));
    w.kv_os("commit_sha", in.commit_sha);
    w.kv_os("engine_version", in.engine_version);
    w.raw("}");
    w.kv_b("feasible", in.feasible);
    w.key("rejection");
    if (in.feasible) {
        w.raw("null");
    } else {
        w.raw("{");
        w.kv_s("code", normalize_rejection_code(sp.rej_code), false);
        w.kv_s("message", sp.rej_msg.empty() ? std::string_view("plan rejected") : sp.rej_msg);
        w.kv_s("component", (sp.rej_comp && sp.rej_comp[0]) ? std::string_view(sp.rej_comp) : std::string_view("builder"));
        w.raw("}");
    }

    w.raw(",\"request\":{");
    w.kv_os("model_pack", in.model_pack, false);
    w.kv_i("context_tokens", req_ctx);
    w.kv_i("requested_sequences", req_seq);
    w.kv_s("kv_format", sp.kv_format);
    if (!in.has_kv_grow) { w.key("kv_grow"); w.raw("null"); } else w.kv_b("kv_grow", in.kv_grow);
    w.kv_oi("prefill_chunk", in.prefill_chunk, in.has_prefill_chunk && in.prefill_chunk > 0);
    w.kv_s("vision_mode", vis_req);
    w.kv_s("drafter", in.drafter.empty() ? std::string_view("none") : std::string_view(in.drafter));
    w.kv_of("vram_budget_gib", in.vram_budget_gib, in.has_vram_budget_gib);
    w.kv_of("gpu_total_gib", in.gpu_total_gib, in.has_gpu_total_gib);
    w.kv_oi("vram_reserve_mib", in.vram_reserve_mib, in.has_vram_reserve_mib);

    w.raw("},\"schedule\":{");
    w.kv_i("resident_conversations", (std::max)(0, in.resident_conversations), false);
    w.kv_i("max_resident_safe", (std::max)(0, in.max_resident_safe));
    w.kv_i("effective_decode_width", (std::max)(0, in.effective_decode_width));
    w.kv_i("min_decode_rows", (std::max)(0, in.min_decode_rows));
    w.kv_i("verification_rows", (std::max)(0, in.verification_rows));
    w.kv_b("split_windows", in.split_windows);
    w.kv_b("private_state_isolated", in.private_state_isolated);
    w.kv_b("cancel_supported", in.cancel_supported);
    w.kv_s("quality_mode", in.quality_mode.empty() ? std::string_view("unknown") : std::string_view(in.quality_mode));

    w.raw("},\"context\":{");
    w.kv_i("requested_tokens", req_ctx, false);
    w.kv_oi("max_safe_tokens", (std::max)(std::int64_t{0}, in.max_safe_tokens), in.has_max_safe_tokens);
    w.kv_s("limiting_factor", in.limiting_factor.empty() ? std::string_view("unknown") : std::string_view(in.limiting_factor));

    w.raw("},\"kv\":{");
    w.kv_s("format", sp.kv_format, false);
    w.kv_s("placement", sp.kv_placement);
    w.kv_b("elastic", sp.kv_elastic);
    w.kv_oi("elastic_start_ctx", sp.elastic_start_ctx, sp.has_elastic_start_ctx);
    w.kv_of("per_slot_mib_at_ctx", kv_slot, in.has_kv_mib, true);
    w.kv_of("total_mib_at_ctx", kv_tot, in.has_kv_mib, true);
    w.kv_b("kv_growth_safe", in.kv_growth_safe);

    w.raw("},\"experts\":{");
    w.kv_s("mode", sp.expert_mode, false);
    w.kv_oi("total_count", in.total_experts, in.has_expert_metrics);
    w.kv_oi("vram_slots_at_idle", in.vram_slots_at_idle, in.has_expert_metrics);
    w.kv_oi("vram_slots_at_full_ctx", in.vram_slots_at_full_ctx, in.has_expert_metrics);
    w.kv_oi("floor_slots_required", in.floor_slots_required, in.has_expert_metrics);
    w.kv_oi("unshrinkable_scratch_slots", in.unshrinkable_scratch_slots, in.has_expert_metrics);
    w.kv_of("vram_resident_pct", in.vram_resident_pct, in.has_expert_metrics, true);
    w.kv_of("experts_vram_mib", in.experts_vram_mib, in.has_expert_metrics, true);
    w.kv_of("experts_ram_mib", in.experts_ram_mib, in.has_expert_metrics, true);
    w.kv_of("experts_ssd_mib", in.experts_ssd_mib, in.has_expert_metrics, true);

    w.raw("},\"prefill\":{");
    w.kv_oi("chunk_tokens", in.chunk_tokens, in.has_prefill_metrics, false);
    w.kv_oi("effective_window_tokens", sp.use_chunk_as_window ? in.chunk_tokens : in.effective_window_tokens, in.has_prefill_metrics);
    w.kv_of("scratch_vram_mib", in.scratch_vram_mib, in.has_prefill_metrics, true);
    w.kv_oi("logits_rows", in.logits_rows, in.has_prefill_metrics);
    w.kv_os("chunk_cap_reason", in.chunk_cap_reason);

    w.raw("},\"drafter\":{");
    w.kv_s("selected", in.drafter_selected.empty() ? std::string_view("none") : std::string_view(in.drafter_selected), false);
    w.kv_i("k_max", (std::max)(0, in.drafter_k_max));
    w.kv_f("vram_delta_mib", in.drafter_vram_delta_mib, true);
    w.kv_b("compatible_with_concurrency", in.drafter_compat_concurrency);
    w.kv_b("compatible_with_sampling", in.drafter_compat_sampling);
    w.kv_os("rejection_reason", in.drafter_rejection_reason);

    w.raw("},\"vision\":{");
    w.kv_s("requested_mode", vis_req, false);
    w.kv_s("resolved_mode", in.vision_resolved_mode.empty() ? std::string_view("off") : std::string_view(in.vision_resolved_mode));
    w.kv_f("vram_idle_mib", in.vision_vram_idle_mib, true);
    w.kv_f("vram_encode_peak_mib", in.vision_vram_encode_peak_mib, true);
    w.kv_of("transient_ram_spike_mib", in.vision_transient_ram_spike_mib, in.has_vision_transient_ram, true);
    w.kv_b("supported_in_builder", in.vision_supported_in_builder);
    w.kv_os("rejection_reason", in.vision_rejection_reason);

    w.raw("},\"memory\":{\"vram\":{");
    w.kv_of("usable_budget_mib", in.usable_budget_mib, in.has_vram_metrics, false, false);
    if (sp.detailed_vram) {
        w.kv_of("free_vram_at_probe_mib", in.free_vram_at_probe_mib, in.has_free_vram_probe);
        w.kv_of("external_vram_used_mib", in.external_vram_used_mib, in.has_free_vram_probe);
    }
    w.kv_of("safety_reserve_mib", in.safety_reserve_mib, in.has_vram_metrics);
    if (sp.detailed_vram) w.kv_of("context_overhead_mib", in.context_overhead_mib, in.has_vram_metrics);
    w.kv_of("trunk_mib", in.trunk_mib, in.has_vram_metrics);
    if (sp.detailed_vram) {
        w.kv_of("state_mib", in.state_mib, in.has_vram_metrics);
        w.kv_of("state_per_slot_mib", in.state_per_slot_mib, in.has_vram_metrics);
        w.kv_of("sm120_idx_cache_mib", in.sm120_idx_cache_mib, in.has_vram_metrics);
        w.kv_of("vmm_granule_rounding_mib", in.vmm_granule_rounding_mib, in.has_vram_metrics);
        w.kv_of("cuda_graph_pool_mib", in.cuda_graph_pool_mib, in.has_cuda_graph_pool);
    }
    w.kv_of("init_peak_mib", in.init_peak_mib, in.has_vram_metrics);
    w.kv_of("steady_idle_mib", in.steady_idle_mib, in.has_vram_metrics);
    w.kv_of("kv_at_0pct_mib", in.kv_at_0pct_mib, in.has_vram_metrics);
    w.kv_of("kv_at_50pct_mib", in.kv_at_50pct_mib, in.has_vram_metrics);
    w.kv_of("kv_at_100pct_mib", in.kv_at_100pct_mib, in.has_vram_metrics);
    w.kv_of("prefill_scratch_peak_mib", in.prefill_scratch_peak_mib, in.has_vram_metrics);
    w.kv_of("vision_encode_peak_mib", in.vision_encode_peak_mib, in.has_vram_metrics);
    w.kv_of("worst_case_total_peak_mib", in.worst_case_total_peak_mib, in.has_vram_metrics);
    w.kv_of("headroom_at_peak_mib", in.headroom_at_peak_mib, in.has_vram_metrics);

    w.raw("},\"host_ram\":{");
    w.kv_of("available_mib", in.host_ram_available_mib, hr_av, false, false);
    w.kv_of("pinned_mib", in.host_ram_pinned_mib, hr_pi);
    w.kv_of("pageable_weights_mib", pg_mib, hr_pg);
    w.kv_of("rss_steady_mib", in.host_ram_rss_steady_mib, hr_rs);
    w.kv_of("rss_peak_mib", in.host_ram_rss_peak_mib, hr_rp);

    w.raw("},\"ssd\":{");
    w.kv_of("working_set_gib", in.ssd_working_set_gib, ssd_ok, false, false);
    w.kv_b("streaming_active", in.ssd_streaming_active);
    w.raw("}},\"legacy_ncx_fields\":");
    w.raw(sp.legacy_ncx_json.empty() ? std::string_view("null") : sp.legacy_ncx_json);
    w.raw("}");
    return w.out;
}

}  // namespace strata::execution::plan_json

#pragma pop_macro("max")
#pragma pop_macro("min")
