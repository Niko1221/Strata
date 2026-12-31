#pragma once

#include "strata/execution/engine_builder.hpp"
#include "strata/models/nemochonk/descriptor.hpp"

#include <algorithm>
#include <cstdint>

namespace ncx {

inline constexpr int max_request_slots = 4;
inline constexpr int min_expert_pool_slots = 8;
inline constexpr int dsa_layers_count = strata::models::nemochonk::kDsaLayers;
inline constexpr int dsa_head_dim = strata::models::nemochonk::kDsaHeadDim;
inline constexpr int dsa_idx_dim = strata::models::nemochonk::kDsaIdxDim;
inline constexpr std::uint64_t kv_vmm_granule_cuda = 2ull << 20;
inline constexpr std::uint64_t kv_headroom_bytes_cuda = 128ull << 20;
inline constexpr std::uint64_t kv_static_extra_headroom = 128ull << 20;  // static fallback holds kv_reserved + 256 MiB

enum class KvFormatId : std::uint8_t {
    bf16 = 0,
    q8_0 = 1,
    q4_0 = 2,
    fp8 = 3,
};

enum class KvLayoutId : std::uint8_t {
    interleaved = 0,
    sm120_planar = 1,
};

enum class KvStorageMode : std::uint8_t {
    fixed_vram = 0,
    elastic_vmm = 1,
    host_stream = 2,
};

inline constexpr strata::memory::KvFormat to_strata_kv_format(KvFormatId fmt) noexcept {
    switch (fmt) {
    case KvFormatId::bf16: return strata::memory::KvFormat::Bf16;
    case KvFormatId::q8_0: return strata::memory::KvFormat::Q8_0;
    case KvFormatId::q4_0: return strata::memory::KvFormat::Q4_0;
    case KvFormatId::fp8:  return strata::memory::KvFormat::Fp8;
    }
    return strata::memory::KvFormat::Bf16;
}

inline constexpr const char* kv_format_name(KvFormatId fmt) noexcept {
    return strata::memory::kv_format_name(to_strata_kv_format(fmt)).data();
}

inline constexpr const char* kv_storage_name(KvStorageMode m) noexcept {
    switch (m) {
    case KvStorageMode::fixed_vram: return "vram_static";
    case KvStorageMode::elastic_vmm: return "vram_elastic_vmm";
    case KvStorageMode::host_stream: return "vram_plus_host_stream";
    }
    return "unknown";
}

inline constexpr std::size_t kv_row_bytes_for(KvFormatId fmt, int head_dim = dsa_head_dim) noexcept {
    switch (fmt) {
    case KvFormatId::q8_0: return static_cast<std::size_t>(head_dim / 32) * 34u;
    case KvFormatId::q4_0: return static_cast<std::size_t>(head_dim / 32) * 18u;
    case KvFormatId::fp8: return static_cast<std::size_t>(head_dim);
    case KvFormatId::bf16:
    default: return static_cast<std::size_t>(head_dim) * 2u;
    }
}

inline constexpr std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t gran) noexcept {
    if (gran == 0 || value == 0) return value;
    return ((value + gran - 1u) / gran) * gran;
}

// A pool can hold every expert at startup and still lend its tail to growing KV.
// Only FULL placement guarantees that every expert stays resident.
// scratch_slots defaults to 0 for backward compatibility with existing callers;
// Engine::plan() and build_plan() populate the exact un-shrinkable nscratch count.
struct ExpertPlacement {
    std::int64_t total;
    bool full;
    std::int64_t pool_slots;  // remaining total slots after every requested context fills
    std::int64_t scratch_slots = 0;  // permanent un-shrinkable scratch slots [0, scratch_end)
};

// Matches setup_experts() in ncx_main.cu so planner and allocator agree on un-shrinkable scratch.
inline constexpr int pool_scratch_slots(int startup_slots,
                                        int scratch_div = 8,
                                        int scratch_min = 16,
                                        int scratch_max = 128) noexcept {
    if (startup_slots <= 0) return 0;
    const int div = scratch_div > 0 ? scratch_div : 1;
    int ns = (std::min)((std::max)(scratch_min, startup_slots / div), scratch_max);
    ns = (std::max)(2, (std::min)(ns, (std::max)(2, startup_slots / 2)));
    return (std::min)(ns, startup_slots);
}

inline constexpr bool is_finite_double(double x) noexcept {
    return x == x && (x - x) == 0.0;
}

inline constexpr bool is_sm120a_capable(int sm_version) noexcept {
    // Matches ncx_sm120.cu (p.major == 12 && p.minor == 0): excludes GB10 sm_121.
    return sm_version == 120;
}

inline constexpr bool full_fits(double available_gib, double experts_gib, double growth_gib) {
    if (!is_finite_double(available_gib) || !is_finite_double(experts_gib) || !is_finite_double(growth_gib)) {
        return false;
    }
    return experts_gib >= 0.0 && growth_gib >= 0.0 &&
           experts_gib + 0.0625 <= available_gib && experts_gib + growth_gib <= available_gib;
}

// Convert only after clamping. A negative or non-finite balance cannot fund a pool.
inline constexpr int pool_capacity(double available_gib, std::uint32_t slab_bytes, int total) {
    if (!slab_bytes || total <= 0 || !is_finite_double(available_gib) || !(available_gib > 0.0)) return 0;
    const double cap = available_gib * static_cast<double>(1ull << 30) / static_cast<double>(slab_bytes);
    if (!is_finite_double(cap) || !(cap > 0.0)) return 0;
    return static_cast<int>(cap < static_cast<double>(total) ? cap : static_cast<double>(total));
}

inline constexpr double reserve_gib(double default_gib, double user_mib, double cap_gib) {
    // An explicit cap is already net of the user's reserve.
    return user_mib >= 0 && cap_gib <= 0 ? user_mib / 1024.0 : default_gib;
}

inline constexpr double effective_vram_gib(double physical_gib, double cap_gib) noexcept {
    return cap_gib > 0.0 ? (std::min)(physical_gib, cap_gib) : physical_gib;
}

inline constexpr int logits_rows(int tmax, bool golden, bool large_card) {
    return golden ? (std::min)(tmax, 128) : (large_card && tmax >= 16 ? 16 : 8);
}

inline constexpr int kKvResidentMinCellsPlan = 4096;

struct KvMemoryEstimate {
    std::uint64_t raw_kv_bytes = 0;         // unrounded full-context K+V+idx (+fp16 idx if sm120_idx_on)
    std::uint64_t sm120_idx_bytes = 0;      // extra FP16 indexer keys across all slots/layers
    std::uint64_t vmm_reserved_bytes = 0;   // exact KvArena per-region rounded bytes (elastic_vmm only)
    std::uint64_t vmm_rounding_bytes = 0;   // vmm_reserved_bytes - raw_kv_bytes (elastic_vmm only)
    std::uint64_t headroom_bytes = 0;       // KV_HEADROOM required by ensure_kv_for (elastic_vmm only)
    std::uint64_t peak_growth_bytes = 0;    // total VRAM elastic KV growth claims from avail/pool
    std::uint64_t static_vram_bytes = 0;    // upfront VRAM charged in state (fixed_vram or host_stream ring)
    std::uint64_t host_pinned_bytes = 0;    // pinned host RAM bytes for full KV (host_stream only)
};

inline constexpr KvMemoryEstimate estimate_kv_memory(int slots,
                                                     int max_ctx,
                                                     KvFormatId fmt,
                                                     KvLayoutId layout,
                                                     KvStorageMode storage,
                                                     bool sm120_idx_on = false,
                                                     int resident_cells = 0,
                                                     bool idx_vram_on = true,
                                                     std::uint64_t vmm_granule = kv_vmm_granule_cuda,
                                                     int n_dsa = dsa_layers_count) noexcept {
    KvMemoryEstimate est{};
    if (slots <= 0 || max_ctx <= 0 || n_dsa <= 0) return est;
    const std::uint64_t u_slots = static_cast<std::uint64_t>(slots);
    const std::uint64_t u_ctx = static_cast<std::uint64_t>(max_ctx);
    const std::uint64_t u_dsa = static_cast<std::uint64_t>(n_dsa);
    const std::uint64_t kv_rb = kv_row_bytes_for(fmt);
    const std::uint64_t idx_bpt = static_cast<std::uint64_t>(dsa_idx_dim) * 2u;
    const bool planar = (layout == KvLayoutId::sm120_planar) && (fmt == KvFormatId::fp8 || fmt == KvFormatId::q8_0);
    const std::uint64_t scale_bpt =
        (fmt == KvFormatId::fp8) ? 4u : (planar ? static_cast<std::uint64_t>(dsa_head_dim / 32) * 2u : 0u);
    const std::uint64_t code_bpt = planar ? static_cast<std::uint64_t>(dsa_head_dim) : kv_rb;

    const std::uint64_t per_tok_kv = 2u * (code_bpt + scale_bpt);
    const std::uint64_t per_tok_idx = idx_bpt + (sm120_idx_on ? idx_bpt : 0u);
    est.sm120_idx_bytes = sm120_idx_on ? (u_slots * u_dsa * u_ctx * idx_bpt) : 0u;
    est.raw_kv_bytes = u_slots * u_dsa * u_ctx * (per_tok_kv + per_tok_idx);

    if (storage == KvStorageMode::elastic_vmm) {
        std::uint64_t per_layer_res = 0;
        if (planar) {
            per_layer_res += 2u * align_up_u64(u_ctx * code_bpt, vmm_granule);
            per_layer_res += 2u * align_up_u64(u_ctx * scale_bpt, vmm_granule);
        } else {
            per_layer_res += 2u * align_up_u64(u_ctx * kv_rb, vmm_granule);
            if (scale_bpt > 0u) per_layer_res += 2u * align_up_u64(u_ctx * scale_bpt, vmm_granule);
        }
        per_layer_res += align_up_u64(u_ctx * idx_bpt, vmm_granule);
        if (sm120_idx_on) per_layer_res += align_up_u64(u_ctx * idx_bpt, vmm_granule);
        est.vmm_reserved_bytes = u_slots * u_dsa * per_layer_res;
        est.vmm_rounding_bytes = est.vmm_reserved_bytes > est.raw_kv_bytes
            ? (est.vmm_reserved_bytes - est.raw_kv_bytes) : 0u;
        est.headroom_bytes = kv_headroom_bytes_cuda;
        est.peak_growth_bytes = est.vmm_reserved_bytes + est.headroom_bytes;
    } else if (storage == KvStorageMode::fixed_vram) {
        est.static_vram_bytes = est.raw_kv_bytes;
    } else if (storage == KvStorageMode::host_stream) {
        const std::uint64_t res_cells = static_cast<std::uint64_t>(
            resident_cells > 0 ? resident_cells : kKvResidentMinCellsPlan);
        const std::uint64_t idx_cells = idx_vram_on ? u_ctx : res_cells;
        est.static_vram_bytes = u_dsa * (res_cells * 2u * kv_rb + idx_cells * idx_bpt);
        est.host_pinned_bytes = u_dsa * u_ctx * (2u * kv_rb + (idx_vram_on ? 0u : idx_bpt));
    }
    return est;
}

inline constexpr bool default_cuda_elastic_kv(double budget_gib, int max_ctx) noexcept {
    return (budget_gib > 0.0 && budget_gib <= 24.5) || max_ctx > 131072;
}

struct Rejection {
    const char* code = nullptr;
    const char* message = nullptr;
    const char* component = nullptr;

    constexpr explicit operator bool() const noexcept { return code != nullptr; }
};

struct CliPlanRequest {
    strata::execution::Backend backend = strata::execution::Backend::cuda;
    bool is_plan_cmd = false;
    bool is_serve_cmd = false;
    int slots = 1;
    int ctx = 8192;
    int tmax = 512;
    double plan_total_gib = 0.0;
    double budget_gib = 0.0;
    bool vram_cap_invalid = false;
    bool plan_total_invalid = false;
    bool reserve_mib_invalid = false;
    bool integrated = false;
    bool kv_arg_set = false;
    bool kv_arg_invalid = false;
    KvFormatId kv_format = KvFormatId::bf16;
    KvLayoutId kv_layout = KvLayoutId::interleaved;
    int kv_grow_cli = -1;      // -1 auto, 0 fixed, 1 grow
    int kv_resident_cli = -1;  // -1 auto, 0 off, >0 resident cells
    bool sm120_ready = false;
    bool sm120_idx_on = false;
    bool no_split_k = false;
    int sm_version = 0;        // 0 = unknown/offline plan
    bool has_vision = false;
    bool has_dmtp5 = false;
    bool has_predict = false;
    int spec_arg = -1;
    bool has_peer = false;     // multi-GPU topology requested (see has_multi_gpu_request)
    bool has_head_lora = false; // --head-lora / --head-loras output LoRA adapters (v0.2.48 #12536)
    bool require_bitwise = false;
};

struct MultiGpuRequestFlags {
    int req_gpu_count = 0;         // max(gpus_arg, gpu_ids.size())
    int gpus_arg = -1;
    int peer_dev_arg = -1;
    bool peer_pool_arg = false;
    bool peer_staged_arg = false;
    double peer_share0_arg = -1.0;
    double vram_cap1_gib = 0.0;
    int split_k = 0;
    bool split_dev_explicit = false;
    double split_vram_gib = 0.0;
    int tp_arg = -1;
    bool tp_dev_explicit = false;
    bool tp_staged_arg = false;
};

inline constexpr bool has_multi_gpu_request(const MultiGpuRequestFlags& f) noexcept {
    return f.req_gpu_count > 1 || f.gpus_arg > 1 ||
           f.peer_dev_arg != -1 || f.peer_pool_arg || f.peer_staged_arg ||
           (!is_finite_double(f.peer_share0_arg) || f.peer_share0_arg >= 0.0) ||
           (!is_finite_double(f.vram_cap1_gib) || f.vram_cap1_gib > 0.0) ||
           f.split_k > 0 || f.split_dev_explicit ||
           (!is_finite_double(f.split_vram_gib) || f.split_vram_gib > 0.0) ||
           f.tp_arg == 2 || f.tp_dev_explicit || f.tp_staged_arg;
}

struct CliValidationResult {
    bool ok = false;
    KvStorageMode storage = KvStorageMode::fixed_vram;
    Rejection rejection{};
};

inline constexpr CliValidationResult validate_cli_request(const CliPlanRequest& req) noexcept {
    using strata::execution::Backend;
    if (req.backend != Backend::cuda) {
        return {false, KvStorageMode::fixed_vram,
                {"backend_unsupported", "NCX --engine-builder requires the CUDA backend", "backend"}};
    }
    if (!req.is_plan_cmd && !req.is_serve_cmd) {
        return {false, KvStorageMode::fixed_vram,
                {"invalid_argument", "NCX --engine-builder requires plan or serve", "cli"}};
    }
    if (req.vram_cap_invalid || req.plan_total_invalid) {
        return {false, KvStorageMode::fixed_vram,
                {"invalid_argument", "--vram-gib and --gpu-total-gib require finite positive values under --engine-builder", "cli"}};
    }
    if (req.reserve_mib_invalid) {
        return {false, KvStorageMode::fixed_vram,
                {"invalid_argument", "--vram-reserve-mib and --vram-reserve require finite non-negative values under --engine-builder", "cli"}};
    }
    // E-1: never silently ignore --gpu-total-gib in serve mode.
    if (req.is_serve_cmd && req.plan_total_gib > 0.0) {
        return {false, KvStorageMode::fixed_vram,
                {"invalid_argument", "--gpu-total-gib is plan-only under --engine-builder; use --vram-gib for serve", "cli"}};
    }
    if (req.has_peer) {
        return {false, KvStorageMode::fixed_vram,
                {"backend_unsupported", "NCX --engine-builder requires a single GPU without multi-GPU routing", "topology"}};
    }
    if (req.has_head_lora) {
        return {false, KvStorageMode::fixed_vram,
                {"invalid_argument", "NCX --engine-builder does not yet certify --head-lora output adapters", "cli"}};
    }
    if (req.slots < 1 || req.slots > max_request_slots) {
        return {false, KvStorageMode::fixed_vram,
                {"parallel_exceeds_max_sequences", "NCX --parallel expects 1 to 4 request slots", "schedule"}};
    }
    if (req.ctx < req.slots || req.tmax < req.slots) {
        return {false, KvStorageMode::fixed_vram,
                {"invalid_argument", "NCX requires --ctx and --tmax >= --parallel", "cli"}};
    }
    if (req.has_vision) {
        return {false, KvStorageMode::fixed_vram,
                {"vision_unsupported_in_engine_builder", "NCX --engine-builder does not yet certify vision workloads", "vision"}};
    }
    if (req.has_dmtp5 || req.spec_arg > 0 || req.has_predict) {
        return {false, KvStorageMode::fixed_vram,
                {"drafter_unsupported_in_engine_builder", "NCX --engine-builder does not yet certify speculative drafting", "drafter"}};
    }
    if (req.no_split_k && req.sm_version > 0 && req.sm_version < 80) {
        return {false, KvStorageMode::fixed_vram,
                {"invalid_argument", "NCX_PREFILL_NO_SPLIT_K requires CUDA sm_80 or newer", "numerics"}};
    }
    if (req.kv_arg_invalid) {
        return {false, KvStorageMode::fixed_vram,
                {"kv_format_unsupported", "unsupported --kv format under --engine-builder (expected bf16, q8_0, q4_0, or fp8)", "kv"}};
    }
    if (req.slots > 1 && (req.kv_resident_cli > 0 || req.kv_grow_cli == 0)) {
        return {false, KvStorageMode::fixed_vram,
                {"kv_growth_required", "NCX --parallel 2..4 requires growing GPU VMM KV (--kv-grow) and forbids --kv-resident", "kv"}};
    }
    if (req.kv_resident_cli > 0) {
        const int aligned_res = (std::max)(kKvResidentMinCellsPlan, (req.kv_resident_cli + 255) & ~255);
        if (req.ctx <= kKvResidentMinCellsPlan || aligned_res >= req.ctx) {
            return {false, KvStorageMode::fixed_vram,
                    {"invalid_argument", "--kv-resident host streaming requires --ctx > max(4096, aligned --kv-resident)", "kv"}};
        }
    }

    // Resolve storage mode without silently forcing elastic KV when serial auto picks fixed.
    KvStorageMode storage = KvStorageMode::fixed_vram;
    if (req.slots > 1) {
        storage = KvStorageMode::elastic_vmm;
    } else if (req.kv_resident_cli > 0) {
        storage = KvStorageMode::host_stream;
    } else if (req.kv_grow_cli > 0) {
        storage = KvStorageMode::elastic_vmm;
    } else if (req.kv_grow_cli == 0) {
        storage = KvStorageMode::fixed_vram;
    } else {
        storage = default_cuda_elastic_kv(req.budget_gib, req.ctx)
            ? KvStorageMode::elastic_vmm : KvStorageMode::fixed_vram;
    }

    if (req.kv_format == KvFormatId::fp8) {
        if (req.sm_version > 0 && !req.sm120_ready) {
            return {false, storage,
                    {"kv_format_unsupported", "--kv fp8 requires Blackwell sm_120a (silent Q8_0 downgrade forbidden)", "kv"}};
        }
        if (storage == KvStorageMode::host_stream) {
            return {false, storage,
                    {"kv_format_unsupported", "--kv fp8 cannot combine with --kv-resident host streaming", "kv"}};
        }
    }
    if (req.kv_layout == KvLayoutId::sm120_planar) {
        if (req.sm_version > 0 && !req.sm120_ready) {
            return {false, storage,
                    {"kv_format_unsupported", "sm120 planar KV requires Blackwell sm_120a", "kv"}};
        }
        if (storage == KvStorageMode::host_stream ||
            (req.kv_format != KvFormatId::fp8 && req.kv_format != KvFormatId::q8_0)) {
            return {false, storage,
                    {"kv_format_unsupported", "sm120 planar KV requires GPU Q8_0 or FP8 KV without host streaming", "kv"}};
        }
    }
    if (req.sm120_idx_on) {
        if (req.sm_version > 0 && !req.sm120_ready) {
            return {false, storage,
                    {"kv_format_unsupported", "NCX_SM120_IDX requires Blackwell sm_120a", "kv"}};
        }
        if (storage == KvStorageMode::host_stream) {
            return {false, storage,
                    {"kv_format_unsupported", "NCX_SM120_IDX cannot combine with host-streamed KV", "kv"}};
        }
    }
    if (req.require_bitwise && (req.kv_format == KvFormatId::q4_0 || req.kv_format == KvFormatId::fp8)) {
        return {false, storage,
                {"kv_format_unsupported", "bitwise numerical contract forbids Q4_0 or FP8 KV quantization", "numerics"}};
    }
    return {true, storage, {}};
}

// Serial GEN owns the whole engine. Only the indexed loop can yield between prompts.
inline strata::execution::ExecutionCapabilities text_capabilities(bool indexed,
                                                                  bool growing_kv,
                                                                  KvFormatId fmt = KvFormatId::bf16) {
    using namespace strata::execution;
    ExecutionCapabilities caps{};
    caps.backend = Backend::cuda;
    caps.max_sequences = caps.max_decode_rows = caps.max_verify_rows = indexed ? max_request_slots : 1;
    caps.kv = to_strata_kv_format(fmt);
    caps.features.private_state = indexed;
    caps.features.grow_kv = growing_kv;
    caps.features.yield_prefill = indexed;
    caps.features.cancel = true;
    caps.features.resume = true;
    caps.features.sampling = true;
    return caps;
}

struct PlanOutcome {
    strata::execution::BuildResult build{};
    Rejection rejection{};
    KvFormatId kv_format = KvFormatId::bf16;
    KvStorageMode kv_storage = KvStorageMode::fixed_vram;
    int decode_rows = 0;

    constexpr explicit operator bool() const noexcept { return build.ok() && !rejection; }
};

inline PlanOutcome build_plan(int requests,
                              strata::execution::ExecutionBudget budget,
                              ExpertPlacement experts,
                              KvFormatId kv_format,
                              KvStorageMode kv_storage) {
    using namespace strata::execution;
    PlanOutcome out{};
    out.kv_format = kv_format;
    out.kv_storage = kv_storage;
    if (requests < 1 || requests > max_request_slots) {
        out.build = {BuildError::invalid_contract, "expected one to four request slots", {}};
        out.rejection = {"parallel_exceeds_max_sequences", out.build.reason, "schedule"};
        return out;
    }
    const bool growing_kv = (kv_storage == KvStorageMode::elastic_vmm);
    if (requests > 1 && !growing_kv) {
        out.build = {BuildError::unsupported_execution, "KV growth unavailable", {}};
        out.rejection = {"kv_growth_required", "parallel NCX requests require growing GPU VMM KV", "kv"};
        return out;
    }
    if (experts.total <= 0 || experts.pool_slots < 0 || experts.pool_slots > experts.total ||
        experts.scratch_slots < 0 || experts.scratch_slots > experts.total ||
        (experts.full && (experts.pool_slots != 0 || experts.scratch_slots != 0))) {
        out.build = {BuildError::invalid_runtime_policy, "invalid NCX expert placement", {}};
        out.rejection = {"invalid_argument", out.build.reason, "experts"};
        return out;
    }
    if (!experts.full && experts.pool_slots < experts.scratch_slots + min_expert_pool_slots) {
        out.build = {BuildError::budget_exhausted,
                     "NCX needs at least eight usable hot expert slots above permanent scratch at full context", {}};
        out.rejection = {"kv_full_context_breaches_expert_pool_floor", out.build.reason, "experts"};
        return out;
    }

    const bool indexed = requests > 1;
    ExecutionContract contract{};
    contract.numerical.profile.backend = Backend::cuda;
    contract.acceptance.indexed_slots = indexed;
    contract.acceptance.max_slots = requests;
    contract.acceptance.max_verify_rows = requests;

    auto& required = contract.features.emplace();
    required.grow_kv = indexed || growing_kv;
    required.yield_prefill = indexed;
    required.cancel = true;
    required.resume = true;
    required.sampling = true;

    auto caps = text_capabilities(indexed, growing_kv, kv_format);
    caps.min_expert_pool_slots = experts.full ? 0 : min_expert_pool_slots;
    SchedulerConfig cfg{};
    cfg.backend_caps = {caps.backend, caps.max_decode_rows, caps.max_sequences, indexed, true, alignof(float)};
    cfg.budget = budget;
    cfg.placement_facts.batch = requests;
    cfg.placement_facts.native = true;
    cfg.placement_facts.slots = experts.full ? experts.total : 0;
    cfg.placement_facts.total_slots = cfg.memory_policy.total_slots = experts.total;
    const auto policy_kv = caps.kv.value_or(strata::memory::KvFormat::Int8);
    cfg.placement_facts.kv = cfg.memory_policy.kv = cfg.prepared.kv = policy_kv;

    out.build = EngineBuilder{}.with_model(strata::models::nemochonk::kDescriptor)
                               .with_capabilities(caps)
                               .with_contract(contract)
                               .with_scheduler(cfg)
                               .build();
    if (!out.build) {
        const char* code = out.build.error == BuildError::budget_exhausted
            ? "out_of_vram_budget" : "invalid_argument";
        out.rejection = {code, out.build.reason, "builder"};
        return out;
    }
    out.decode_rows = out.build.plan.execution.decode_rows;
    return out;
}

inline strata::execution::BuildResult build_bf16_plan(
    int requests, strata::execution::ExecutionBudget budget, ExpertPlacement experts, bool growing_kv) {
    return build_plan(requests, budget, experts, KvFormatId::bf16,
                      growing_kv ? KvStorageMode::elastic_vmm : KvStorageMode::fixed_vram).build;
}

// Single authoritative pre-load hardware limit resolver & feasibility evaluator
// shared between `ncx plan` and `ncx serve` (before Section 1 read or model/KV alloc).
enum class LoadFailureKind : std::uint8_t {
    none = 0,
    io_or_pack_error = 1,
    builder_rejected = 2,
};

inline constexpr int load_failure_exit_code(LoadFailureKind k) noexcept {
    switch (k) {
    case LoadFailureKind::none: return 0;
    case LoadFailureKind::builder_rejected: return 2;
    case LoadFailureKind::io_or_pack_error:
    default: return 1;
    }
}

struct PreloadHardwareLimits {
    double declared_gpu_total_gib = 0.0;   // --gpu-total-gib (offline plan only)
    double requested_vram_cap_gib = 0.0;   // --vram-gib (explicit user cap)
    bool has_device_props = false;         // lightweight cudaGetDeviceProperties (no context init)
    double device_total_gib = 0.0;         // discovered physical total VRAM
    bool has_live_free_probe = false;      // live cudaMemGetInfo probe (minimal device init)
    double live_free_plus_ctx_gib = 0.0;   // min(total, free + 0.78 GiB)
    double fallback_total_gib = 94.97;     // offline plan default when no GPU/flag
};

inline constexpr double resolve_preload_total_gib(const PreloadHardwareLimits& hw,
                                                  bool use_live_free) noexcept {
    if (is_finite_double(hw.declared_gpu_total_gib) && hw.declared_gpu_total_gib > 0.0) {
        return hw.declared_gpu_total_gib;
    }
    if (use_live_free && hw.has_live_free_probe &&
        is_finite_double(hw.live_free_plus_ctx_gib) && hw.live_free_plus_ctx_gib > 0.0) {
        return hw.live_free_plus_ctx_gib;
    }
    if (hw.has_device_props && is_finite_double(hw.device_total_gib) && hw.device_total_gib > 0.0) {
        return hw.device_total_gib;
    }
    return is_finite_double(hw.fallback_total_gib) && hw.fallback_total_gib > 0.0 ? hw.fallback_total_gib : 0.0;
}

inline constexpr double resolve_effective_budget_gib(const PreloadHardwareLimits& hw,
                                                     bool use_live_free) noexcept {
    const double base = resolve_preload_total_gib(hw, use_live_free);
    if (is_finite_double(hw.requested_vram_cap_gib) && hw.requested_vram_cap_gib > 0.0) {
        return hw.requested_vram_cap_gib < base ? hw.requested_vram_cap_gib : base;
    }
    return base;
}

inline constexpr bool needs_live_free_probe(bool is_serve_cmd,
                                            const PreloadHardwareLimits& hw) noexcept {
    return is_serve_cmd || hw.declared_gpu_total_gib <= 0.0;
}

struct PreloadPlacement {
    bool full = false;
    int startup_slots = 0;
    int scratch_slots = 0;
    int slots_at_context = 0;
    double experts_gib = 0.0;
    double total_gib = 0.0;
};

inline constexpr PreloadPlacement compute_preload_placement(double budget_gib,
                                                            double fixed_gib,
                                                            double reserve_gib_val,
                                                            double experts_total_gib,
                                                            std::uint32_t max_slab_bytes,
                                                            int total_experts,
                                                            double elastic_kv_growth_gib,
                                                            bool compute_builder_slots,
                                                            int scratch_div = 8,
                                                            int scratch_min = 16,
                                                            int scratch_max = 128) noexcept {
    PreloadPlacement out{};
    if (!is_finite_double(budget_gib) || !is_finite_double(fixed_gib) ||
        !is_finite_double(reserve_gib_val) || !is_finite_double(experts_total_gib) ||
        !is_finite_double(elastic_kv_growth_gib) ||
        !(budget_gib > 0.0) || fixed_gib < 0.0 || reserve_gib_val < 0.0 ||
        experts_total_gib < 0.0 || elastic_kv_growth_gib < 0.0) {
        return out;
    }
    const double avail = budget_gib - fixed_gib - reserve_gib_val;
    const double growth = compute_builder_slots ? elastic_kv_growth_gib : 0.0;
    if (full_fits(avail, experts_total_gib, growth)) {
        out.full = true;
        out.experts_gib = experts_total_gib;
    } else {
        out.full = false;
        out.startup_slots = pool_capacity(avail, max_slab_bytes, total_experts);
        if (compute_builder_slots) {
            out.scratch_slots = pool_scratch_slots(out.startup_slots, scratch_div, scratch_min, scratch_max);
            out.slots_at_context = pool_capacity(avail - growth, max_slab_bytes, out.startup_slots);
        }
        out.experts_gib = (is_finite_double(avail) && avail > 0.0) ? avail : 0.0;
    }
    out.total_gib = fixed_gib + out.experts_gib;
    return out;
}

struct PreloadFeasibilityResult {
    PreloadPlacement placement{};
    PlanOutcome outcome{};
    LoadFailureKind failure = LoadFailureKind::none;

    constexpr explicit operator bool() const noexcept {
        return static_cast<bool>(outcome) && failure == LoadFailureKind::none;
    }
};

inline PreloadFeasibilityResult evaluate_preload_feasibility(int requests,
                                                             int tmax,
                                                             double budget_gib,
                                                             double fixed_gib,
                                                             double reserve_gib_val,
                                                             double experts_total_gib,
                                                             std::uint32_t max_slab_bytes,
                                                             int total_experts,
                                                             KvFormatId kv_format,
                                                             KvStorageMode kv_storage,
                                                             double peak_kv_growth_gib,
                                                             int scratch_div = 8,
                                                             int scratch_min = 16,
                                                             int scratch_max = 128) {
    PreloadFeasibilityResult res{};
    constexpr double gib = 1073741824.0;
    if (!is_finite_double(budget_gib) || !is_finite_double(fixed_gib) ||
        !is_finite_double(reserve_gib_val) || !is_finite_double(experts_total_gib) ||
        !is_finite_double(peak_kv_growth_gib) ||
        !(budget_gib > 0.0) || fixed_gib < 0.0 || reserve_gib_val < 0.0 ||
        experts_total_gib < 0.0 || peak_kv_growth_gib < 0.0) {
        res.outcome.rejection = {"invalid_argument", "non-finite or negative preload memory parameter", "memory"};
        res.failure = LoadFailureKind::builder_rejected;
        return res;
    }
    const double growth = (kv_storage == KvStorageMode::elastic_vmm) ? peak_kv_growth_gib : 0.0;
    res.placement = compute_preload_placement(budget_gib, fixed_gib, reserve_gib_val,
                                              experts_total_gib, max_slab_bytes, total_experts,
                                              growth, true, scratch_div, scratch_min, scratch_max);
    if (!(budget_gib > 0.0 && budget_gib < static_cast<double>(SIZE_MAX) / gib &&
          is_finite_double(res.placement.total_gib) && res.placement.total_gib >= 0.0 &&
          res.placement.total_gib < static_cast<double>(SIZE_MAX) / gib)) {
        res.outcome.rejection = {"out_of_vram_budget", "invalid engine memory estimate", "memory"};
        res.failure = LoadFailureKind::builder_rejected;
        return res;
    }
    const strata::execution::ExecutionBudget eb{
        tmax,
        static_cast<std::size_t>(budget_gib * gib),
        static_cast<std::size_t>(res.placement.total_gib * gib)};
    const ExpertPlacement ep{
        static_cast<std::int64_t>(total_experts),
        res.placement.full,
        res.placement.full ? 0 : res.placement.slots_at_context,
        res.placement.full ? 0 : res.placement.scratch_slots};
    res.outcome = build_plan(requests, eb, ep, kv_format, kv_storage);
    res.failure = res.outcome ? LoadFailureKind::none : LoadFailureKind::builder_rejected;
    return res;
}

// Checkpoint II: post-allocation verification after setup_experts(), before READY.
struct PostAllocFacts {
    bool planned_full = false;
    bool actual_full = false;
    KvStorageMode kv_storage = KvStorageMode::fixed_vram;
    bool pool_elastic = false;
    std::uint64_t actual_pool_bytes = 0;
    int actual_nslots = 0;
    int actual_nscratch = 0;
    std::uint32_t slot_bytes = 0;
    std::uint64_t free_bytes_after_experts = 0;
    std::uint64_t kv_peak_growth_bytes = 0;  // sum(slot_kv(i).reserved_bytes()) + KV_HEADROOM
};

struct PostAllocCheck {
    bool ok = false;
    int remaining_total_slots = 0;
    int remaining_hot_slots = 0;
    Rejection rejection{};
};

inline constexpr PostAllocCheck verify_post_alloc(const PostAllocFacts& f) noexcept {
    if (f.actual_full != f.planned_full) {
        return {false, 0, 0,
                {"out_of_vram_budget", "allocated expert placement (FULL vs POOL) differs from builder plan", "experts"}};
    }
    if (f.actual_full) {
        if (f.kv_storage == KvStorageMode::elastic_vmm && f.free_bytes_after_experts < f.kv_peak_growth_bytes) {
            return {false, 0, 0,
                    {"out_of_vram_budget", "FULL expert allocation left insufficient free VRAM for full-context growing KV", "kv"}};
        }
        return {true, 0, 0, {}};
    }
    if (f.actual_nslots < min_expert_pool_slots || f.slot_bytes == 0) {
        return {false, 0, 0,
                {"kv_full_context_breaches_expert_pool_floor", "allocated expert pool has fewer than eight slots", "experts"}};
    }
    if (f.kv_storage != KvStorageMode::elastic_vmm) {
        const int hot = (std::max)(0, f.actual_nslots - f.actual_nscratch);
        if (hot < min_expert_pool_slots) {
            return {false, f.actual_nslots, hot,
                    {"kv_full_context_breaches_expert_pool_floor",
                     "allocated expert pool has fewer than eight usable hot slots above scratch", "experts"}};
        }
        return {true, f.actual_nslots, hot, {}};
    }
    if (f.pool_elastic) {
        if (f.actual_pool_bytes < f.kv_peak_growth_bytes) {
            return {false, 0, 0,
                    {"kv_full_context_breaches_expert_pool_floor",
                     "allocated elastic expert pool cannot fund full-context KV growth", "experts"}};
        }
        const std::uint64_t rem_bytes = f.actual_pool_bytes - f.kv_peak_growth_bytes;
        const int rem_slots = static_cast<int>(rem_bytes / f.slot_bytes);
        const int rem_hot = (std::max)(0, rem_slots - f.actual_nscratch);
        if (rem_slots < f.actual_nscratch + min_expert_pool_slots) {
            return {false, rem_slots, rem_hot,
                    {"kv_full_context_breaches_expert_pool_floor",
                     "post-allocation pool leaves fewer than eight usable hot slots above permanent scratch at full context",
                     "experts"}};
        }
        return {true, rem_slots, rem_hot, {}};
    }
    // Static cudaMalloc pool fallback cannot lend memory to elastic KV:
    // free VRAM after pool allocation must cover the full kv_hold (kv_reserved + 256 MiB).
    const std::uint64_t static_kv_hold = f.kv_peak_growth_bytes + kv_static_extra_headroom;
    if (f.free_bytes_after_experts < static_kv_hold) {
        return {false, f.actual_nslots, (std::max)(0, f.actual_nslots - f.actual_nscratch),
                {"out_of_vram_budget",
                 "static pool fallback left insufficient free VRAM for full-context elastic KV growth", "kv"}};
    }
    const int hot = (std::max)(0, f.actual_nslots - f.actual_nscratch);
    if (hot < min_expert_pool_slots) {
        return {false, f.actual_nslots, hot,
                {"kv_full_context_breaches_expert_pool_floor",
                 "static pool fallback leaves fewer than eight usable hot slots above scratch", "experts"}};
    }
    return {true, f.actual_nslots, hot, {}};
}

// Unified Checkpoint II: combines NCX physical VMM/VRAM pool verification with
// shared strata::execution::reconcile_allocation(BuiltExecutionPlan, AllocationSnapshot)
// so pre-load plan invariants (sequences, decode width, concrete KV format,
// dynamic KV growth, FULL-vs-POOL residency, and hot-slot floor) are verified
// through one non-tautological contract before advertising READY.
inline PostAllocCheck verify_post_alloc(const strata::execution::BuiltExecutionPlan& plan,
                                        const PostAllocFacts& f,
                                        int actual_sequences,
                                        int actual_decode_writers,
                                        KvFormatId actual_kv,
                                        bool actual_kv_growing) noexcept {
    const PostAllocCheck mem_chk = verify_post_alloc(f);
    if (!mem_chk.ok) return mem_chk;

    strata::execution::AllocationSnapshot snap{};
    snap.allocated_sequences = actual_sequences;
    snap.allocated_decode_writers = actual_decode_writers;
    snap.allocated_verify_rows = actual_decode_writers;
    snap.allocated_kv = to_strata_kv_format(actual_kv);
    snap.kv_growing = actual_kv_growing;
    snap.all_resident_actual = f.actual_full;
    snap.expert_pool_slots = f.actual_full ? 0 : mem_chk.remaining_hot_slots;

    const auto rec = strata::execution::reconcile_allocation(plan, snap);
    if (rec) return mem_chk;

    using strata::execution::ReconcileError;
    const char* code = "schedule_mismatch";
    const char* comp = "schedule";
    switch (rec.error) {
    case ReconcileError::kv_format_mismatch:
        code = "kv_format_unsupported"; comp = "kv"; break;
    case ReconcileError::feature_downgrade:
        code = "kv_growth_required"; comp = "kv"; break;
    case ReconcileError::residency_downgrade:
        code = "out_of_vram_budget"; comp = "experts"; break;
    case ReconcileError::expert_pool_below_floor:
        code = "kv_full_context_breaches_expert_pool_floor"; comp = "experts"; break;
    default:
        break;
    }
    return {false, mem_chk.remaining_total_slots, mem_chk.remaining_hot_slots, {code, rec.reason, comp}};
}

// Guard GPU Warm-Keep vision so it never steals free VRAM needed by unmapped growing KV.
inline constexpr bool warm_keep_vision_safe(bool tier_full,
                                            std::uint64_t free_vram_bytes,
                                            std::uint64_t vit_weight_bytes,
                                            std::uint64_t unmapped_kv_growth_bytes) noexcept {
    if (!tier_full) return false;
    const std::uint64_t need = vit_weight_bytes + (1ull << 30) + unmapped_kv_growth_bytes;
    return free_vram_bytes >= need;
}

} // namespace ncx
