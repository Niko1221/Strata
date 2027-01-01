// Host fixture for comparing two checkouts. No hardware probe, weights or inference.
#include "strata/execution/qwen4_engine.hpp"
#include "strata/models/qwen4/descriptor.hpp"
#include "strata/program/serve_execution.hpp"
#include "strata/qwen35/serve_plan.hpp"
#include "strata/models/inkling2/execution.hpp"
#include "strata/hy4flash_gguf/serve_execution.hpp"
#include "strata/ling32/serve_execution.hpp"
#include "backends/cuda/provider.hpp"
#include "backends/hip/provider.hpp"
#include "backends/metal/provider.hpp"
#include "backends/sycl/provider.hpp"
#include "nemochonk/ncx/ncx_batch_plan.hpp"
#include "dsv41/ds4_sched.hpp"
#include "glimmer/glimmer_execution.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::execution;
using strata::memory::KvFormat;

#ifndef STRATA_PROBE_GIT_TREE
#define STRATA_PROBE_GIT_TREE "unknown"
#endif

static void record(const char* path, int requested, ExecutionSchedule plan) {
    const char* result = plan ? (plan.split() ? "split" : "ok") : (plan.error ? plan.error : "invalid");
    std::printf("%s\t%d\t%d\t%d\t%s\n", path, requested, plan.sequences, plan.decode_rows, result);
}

static void record_build(const char* path, int requested, const BuildResult& res) {
    if (res) {
        if (res.plan.execution) {
            record(path, requested, res.plan.execution);
        } else {
            const int w = res.plan.effective_window_rows < requested ? res.plan.effective_window_rows : requested;
            const char* status = w < requested ? "split" : "ok";
            std::printf("%s\t%d\t%d\t%d\t%s\n", path, requested, requested, w, status);
        }
    } else {
        std::printf("%s\t%d\t0\t0\t%s\n", path, requested, res.reason ? res.reason : "rejected");
    }
}

static void record_compiled(const char* path, int requested, const CompiledEngine& ce) {
    if (ce.ok()) {
        if (ce.plan.execution) {
            record(path, requested, ce.plan.execution);
        } else {
            const int w = ce.plan.effective_window_rows < requested ? ce.plan.effective_window_rows : requested;
            const char* status = w < requested ? "split" : "ok";
            std::printf("%s\t%d\t%d\t%d\t%s\n", path, requested, requested, w, status);
        }
    } else {
        std::printf("%s\t%d\t0\t0\t%s\n", path, requested, ce.reason ? ce.reason : "compile_failed");
    }
}

static void record_reconcile(const char* path, int requested, const BuiltExecutionPlan& plan,
                             const ReconcileResult& rr) {
    if (rr.ok() && plan.execution) {
        record(path, requested, plan.execution);
    } else if (rr.ok()) {
        std::printf("%s\t%d\t%d\t%d\tok\n", path, requested, requested, requested);
    } else {
        std::printf("%s\t%d\t0\t0\t%s\n", path, requested,
                    (rr.reason && rr.reason[0]) ? rr.reason : "reconcile_failed");
    }
}

static strata::backends::ProviderContract probe_cuda_provider(int cc = 120, int sms = 170, bool unified = false) {
    const DeviceLimits lim{sms, 48, 228u << 10, 101376, 96ull << 20, 32ull << 30, 1024};
    const DeviceCapabilities caps{Backend::cuda, cc, lim, unified};
    const auto prof = strata::cuda_provider::snapshot(caps, {false, 0});
    return strata::cuda_provider::to_provider_contract(prof);
}

static std::vector<LayerWeightFact> probe_qwen4_layers(bool nvfp4 = false) {
    std::vector<LayerWeightFact> layers;
    for (int i = 0; i < 3; ++i) {
        LayerWeightFact lf{};
        lf.layer_index = i;
        lf.gate_up_type = static_cast<int>(nvfp4 ? strata::quant::Type::NVFP4 : strata::quant::Type::Q4_K);
        lf.down_type = static_cast<int>(nvfp4 ? strata::quant::Type::NVFP4 : strata::quant::Type::Q4_K);
        lf.fused_int8_supported = true;
        if (nvfp4) {
            lf.tail_off = 4096u;
            lf.blob_bytes = 4096u + strata::quant::Nvfp4ScaleTail::kBytes;
            lf.scale_layout = strata::quant::Nvfp4ScaleLayout::blob_tail_16b;
            lf.calibration_state = strata::quant::CalibrationState::valid;
        }
        layers.push_back(lf);
    }
    return layers;
}

static EngineSpec make_qwen4_spec(const strata::backends::ProviderContract& provider,
                                  const std::vector<LayerWeightFact>& layers, int n) {
    EngineSpec spec{};
    spec.provider = &provider;
    spec.model = strata::models::qwen4::kDescriptor;
    spec.layers = {layers.data(), layers.size()};
    spec.native_pack = true;
    spec.fp4_tc_runnable = true;
    spec.expert_mode = 8;
    spec.has_moe_geometry = true;
    spec.moe_top_k = spec.model.moe.top_k;
    spec.moe_hidden_dim = spec.model.moe.hidden_dim;
    spec.moe_intermediate_dim = spec.model.moe.intermediate_dim;
    spec.moe_num_experts = spec.model.moe.num_experts;

    spec.contract.numerical = NumericalContract::stock(provider.backend, true);
    spec.contract.acceptance.mode = Acceptance::greedy;
    spec.contract.acceptance.max_verify_rows = 8;
    spec.contract.acceptance.max_slots = n;
    spec.contract.acceptance.indexed_slots = n > 1;
    spec.contract.acceptance.residual_precision = Precision::fp32;
    spec.contract.evidence_required = EvidenceKind::bitwise_parity;

    ExecutionCapabilities caps{};
    caps.backend = provider.backend;
    caps.max_sequences = 16;
    caps.max_decode_rows = 8;
    caps.split_windows = true;
    caps.features.private_state = true;
    caps.features.cancel = true;
    caps.kv = KvFormat::Fp16;
    caps.quality = Quality::bitwise;
    spec.capabilities = caps;

    spec.scheduler.placement_facts.native = true;
    spec.scheduler.placement_facts.slots = 1024;
    spec.scheduler.placement_facts.total_slots = 1024;
    spec.scheduler.placement_facts.batch = 1;
    spec.scheduler.placement_facts.kv = KvFormat::Fp16;
    spec.scheduler.memory_policy.kv = KvFormat::Fp16;
    spec.scheduler.memory_policy.total_slots = 1024;
    spec.scheduler.prepared.kv = KvFormat::Fp16;
    spec.scheduler.backend_caps = {provider.backend, 8, 16, true, true, 16};
    spec.scheduler.budget = {8, 32ull << 30, 16ull << 30};
    spec.scheduler.prefill.depth = 16;
    spec.scheduler.reported_device_code = provider.profile.hardware_code;
    return spec;
}

static BuildResult run_direct_builder(int n, bool over_kld, bool over_budget,
                                      const strata::backends::ProviderContract* prov = nullptr,
                                      bool nvfp4 = false, bool resident = true) {
    const Backend bk = prov ? prov->backend : Backend::cuda;
    ExecutionCapabilities caps{};
    caps.backend = bk;
    caps.max_sequences = 16;
    caps.max_decode_rows = 8;
    caps.split_windows = true;
    caps.features.private_state = true;
    caps.features.cancel = true;
    caps.kv = over_kld ? KvFormat::Int8 : KvFormat::Fp16;
    caps.quality = over_kld ? Quality::bounded_drift : Quality::bitwise;

    ExecutionContract contract{};
    contract.acceptance.mode = Acceptance::greedy;
    contract.acceptance.max_verify_rows = 8;
    contract.acceptance.max_slots = n;
    contract.acceptance.indexed_slots = n > 1;
    contract.acceptance.residual_precision = Precision::fp32;
    if (over_kld) {
        contract.numerical = {Quality::bounded_drift, 0, {bk, resident ? Placement::all_gpu : Placement::hybrid, 0}};
        contract.evidence_required = EvidenceKind::bounded_drift_gate;
        contract.drift_limits = {0.008, 1.0};
    } else {
        contract.numerical = NumericalContract::stock(bk, resident);
        contract.evidence_required = EvidenceKind::bitwise_parity;
    }

    SchedulerConfig cfg{};
    cfg.backend_caps = {bk, 8, 16, true, true, 16};
    cfg.budget = over_budget ? ExecutionBudget{512, 8ull << 30, 10ull << 30}
                             : ExecutionBudget{512, 32ull << 30, 24ull << 30};
    cfg.placement_facts.native = resident;
    cfg.placement_facts.batch = 1;
    cfg.placement_facts.slots = resident ? 1024 : 512;
    cfg.placement_facts.total_slots = 1024;
    const auto kv_fmt = over_kld ? KvFormat::Int8 : KvFormat::Fp16;
    cfg.placement_facts.kv = cfg.memory_policy.kv = cfg.prepared.kv = kv_fmt;
    cfg.memory_policy.total_slots = 1024;
    if (prov) cfg.reported_device_code = prov->profile.hardware_code;
    if (over_kld) {
        cfg.prepared.experts = strata::operations::ExpertPrecision::W4A8;
        cfg.prepared.contract = BoundedDrift{0.012, 1.0};
        cfg.prepared.scales.push_back({1.0f, 1.0f});
    }

    EngineBuilder b;
    b.with_capabilities(caps).with_contract(contract).with_scheduler(cfg);
    if (prov) b.with_provider(*prov);
    if (nvfp4) {
        Nvfp4WeightConfig nv{};
        nv.enabled = true;
        nv.gate_up_type = static_cast<int>(strata::quant::Type::NVFP4);
        nv.down_type = static_cast<int>(strata::quant::Type::NVFP4);
        nv.has_scale_tail = true;
        nv.has_input_scale = true;
        nv.input_scale_valid = true;
        nv.fp4_tc_available = true;
        nv.requested_prefill = Nvfp4PrefillPolicy::w4a4;
        b.with_model(strata::models::qwen4::kDescriptor).with_nvfp4(nv);
    }
    return b.build();
}

static bool valid_git_tree_arg(const char* s) {
    if (!s || !*s) return false;
    for (const char* p = s; *p; ++p) {
        if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '=' || *p == '#') return false;
    }
    return true;
}

int main(int argc, char** argv) {
    const char* git_tree = STRATA_PROBE_GIT_TREE;
    bool multi = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--git-tree") == 0 && i + 1 < argc) {
            git_tree = argv[++i];
            if (!valid_git_tree_arg(git_tree)) {
                std::fprintf(stderr, "serve_decision_probe: invalid --git-tree value\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
            ++i;
            if (std::strcmp(argv[i], "multi") == 0) multi = true;
            else if (std::strcmp(argv[i], "stock") == 0) multi = false;
            else {
                std::fprintf(stderr, "serve_decision_probe: unknown profile '%s'\n", argv[i]);
                return 2;
            }
        } else {
            std::fprintf(stderr, "usage: %s [--git-tree SHA] [--profile multi|stock]\n", argv[0]);
            return 2;
        }
    }

    std::printf("# schema=strata-decision-table-v1\tgit_tree=%s\tprofile=%s\taxes=path,requested\n",
                git_tree, multi ? "multi" : "stock");
    std::puts("path\trequested\tresident\tdecode_rows\tresult");

    constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
    const auto full_provider = probe_cuda_provider(120, 170);
    const auto sm52_provider = probe_cuda_provider(52, 24);
    const auto sm100_provider = probe_cuda_provider(100, 160);
    const auto hip_xtx = strata::hip_provider::to_provider_contract(
        {"gfx1100", "AMD Radeon RX 7900 XTX", 96, 32, 24 * kGiB, false, true, 0x744c, 6, 1100});
    const auto hip_strix = strata::hip_provider::to_provider_contract(
        {"gfx1151", "AMD Radeon 8060S", 40, 32, 96 * kGiB, true, true, 0, 7, 1151});
    const auto metal_m4 = strata::metal_provider::to_provider_contract(
        {"apple-m4", 10, 32000000000ull, 24000000000ull, 0, 32768, 1024, true, true, true});
    const auto sycl_bmg = strata::sycl_provider::to_provider_contract(
        {"bmg-g21", 20, 16, 12 * kGiB, false, 65536, 1024, true});
    const auto sycl_lnl = strata::sycl_provider::to_provider_contract(
        {"lnl-m", 8, 16, 16 * kGiB, true, 65536, 1024, true});

    auto missing_op_provider = full_provider;
    missing_op_provider.operations[static_cast<std::size_t>(strata::backends::OperationKind::attention)].supported = false;
    const auto qwen4_layers = probe_qwen4_layers(false);
    const auto qwen4_nv_layers = probe_qwen4_layers(true);

    for (int n = 1; n <= 65; ++n) {
        BuiltExecutionPlan q{};
        q.backend = Backend::cuda;
        q.verification = {Kernel::slot_rows, 8};
        record("qwen", n, strata::program::serve_execution(q, n, 64, 8, true, "fp16", "fp16"));
        const auto nc = ncx::build_bf16_plan(n, {8, 100, 90}, {10, false, 8}, true);
        record_build("ncx", n, nc);
        record("ds4", n, strata::ds4::sched::serve_schedule(Backend::cuda, n, 8, 8));
        record("glimmer", n, strata::glimmer::serve_schedule(Backend::cuda, n, 64, 1, true, false, false));
        record("ink", n, strata::models::inkling2::serve_schedule({"cuda", 64, true, false, false, false, false}, n, false));
        record("q36", n, strata::qwen35::serve_plan(Backend::cuda, n, false, 0, false));
        ExecutionRequest r{};
        r.sequences = n;
        r.backend = strata::ling32::serve_backend();
        record("ling", n, strata::ling32::serve_execution(r, 64, 0, 0, false, false));
        r.backend = Backend::cuda;
        record("hy4", n, strata::hy4_flash::serve_execution({}, r));

        if (!multi) continue;

        // Direct EngineBuilder::build(), multi-backend providers, and NVFP4 hardware axes.
        const auto ok_b = run_direct_builder(n, false, false);
        record_build("builder:cuda_ok", n, ok_b);
        record_build("builder:kld_over", n, run_direct_builder(n, true, false));
        record_build("builder:budget_over", n, run_direct_builder(n, false, true));
        record_build("builder:nvfp4_sm120", n, run_direct_builder(n, false, false, &full_provider, true, true));
        record_build("builder:nvfp4_sm100", n, run_direct_builder(n, false, false, &sm100_provider, true, true));
        record_build("builder:nvfp4_sm52", n, run_direct_builder(n, false, false, &sm52_provider, true, true));
        record_build("builder:nvfp4_metal", n, run_direct_builder(n, false, false, &metal_m4, true, true));
        record_build("builder:nvfp4_hip_xtx", n, run_direct_builder(n, false, false, &hip_xtx, true, true));
        record_build("builder:nvfp4_sycl_bmg", n, run_direct_builder(n, false, false, &sycl_bmg, true, true));
        record_build("builder:hip_strix_hyb", n, run_direct_builder(n, false, false, &hip_strix, false, false));
        record_build("builder:sycl_lnl_hyb", n, run_direct_builder(n, false, false, &sycl_lnl, false, false));
        record_compiled("builder:qwen4_full_op", n, compile_engine(make_qwen4_spec(full_provider, qwen4_layers, n)));
        record_compiled("builder:qwen4_missing_op", n, compile_engine(make_qwen4_spec(missing_op_provider, qwen4_layers, n)));
        record_compiled("builder:qwen4_nvfp4_sm52", n, compile_engine(make_qwen4_spec(sm52_provider, qwen4_nv_layers, n)));

        // Checkpoint II KV substitution and residency downgrade reconciliation axes.
        if (ok_b.ok()) {
            AllocationSnapshot a{};
            a.allocated_sequences = ok_b.plan.execution.sequences;
            a.allocated_decode_writers = ok_b.plan.execution.decode_rows;
            a.allocated_verify_rows = ok_b.plan.execution.verify_rows;
            a.allocated_kv = KvFormat::Fp16;
            a.all_resident_actual = true;
            record_reconcile("ckpt2:match", n, ok_b.plan, reconcile_allocation(ok_b.plan, a));
            auto a_kv = a;
            a_kv.allocated_kv = KvFormat::Q4_0;
            record_reconcile("ckpt2:kv_sub_q4", n, ok_b.plan, reconcile_allocation(ok_b.plan, a_kv));
            auto a_res = a;
            a_res.all_resident_actual = false;
            record_reconcile("ckpt2:residency_down", n, ok_b.plan, reconcile_allocation(ok_b.plan, a_res));
        } else {
            record_build("ckpt2:match", n, ok_b);
            record_build("ckpt2:kv_sub_q4", n, ok_b);
            record_build("ckpt2:residency_down", n, ok_b);
        }

        // Synthetic build_bf16_plan() boundary fixture exercising ncx::full_fits(),
        // ncx::pool_capacity(), and ncx::reserve_gib() (not ncx_main.cu Engine::plan()
        // or sm120_idx_on / un-shrinkable nscratch VRAM accounting).
        record_build("ncx:pool7", n, ncx::build_bf16_plan(n, {8, 100, 90}, {10, false, 7}, true));
        record_build("ncx:full_fixed", n, ncx::build_bf16_plan(n, {8, 100, 90}, {10, true, 0}, false));
        {
            constexpr double total_gib = 8.0;
            constexpr double fixed_gib = 3.2;
            constexpr double experts_gib = 6.0;
            constexpr double kv_per_seq_131k_gib = 1.15;
            constexpr std::uint32_t slab_bytes = 16u << 20;
            constexpr int total_experts = 384;
            const double avail = total_gib - fixed_gib - ncx::reserve_gib(0.5, -1.0, 0.0);
            const double growth = static_cast<double>(n) * kv_per_seq_131k_gib;
            const bool full = ncx::full_fits(avail, experts_gib, growth);
            const int pool_at_ctx = full ? 0 : ncx::pool_capacity(avail - growth, slab_bytes, total_experts);
            constexpr std::uint64_t gib_b = 1ull << 30;
            const std::uint64_t est_used = static_cast<std::uint64_t>((fixed_gib + growth) * static_cast<double>(gib_b));
            record_build("ncx:synth_vram8g_131k", n,
                         ncx::build_bf16_plan(n, {512, 8ull * gib_b, est_used}, {total_experts, full, pool_at_ctx}, true));
        }

        // Qwen shared multi-axis: unsplittable, KV mismatch, pipeline group width, Metal clamp.
        {
            BuiltExecutionPlan q_ns{};
            q_ns.backend = Backend::cuda;
            q_ns.verification = {Kernel::slot_rows, 8};
            record("qwen:nosplit", n, strata::program::serve_execution(q_ns, n, 64, 8, false, "fp16", "fp16"));
            BuiltExecutionPlan q_kv{};
            q_kv.backend = Backend::cuda;
            q_kv.verification = {Kernel::slot_rows, 8};
            record("qwen:kv_mismatch", n, strata::program::serve_execution(q_kv, n, 64, 8, true, "fp16", "int8"));
            BuiltExecutionPlan q_grp{};
            q_grp.backend = Backend::cuda;
            q_grp.verification = {Kernel::slot_rows, 8};
            record("qwen:group4", n, strata::program::serve_execution(q_grp, n, 16, 8, true, "fp16", "fp16", 4));
            BuiltExecutionPlan q_metal{};
            q_metal.backend = Backend::metal;
            q_metal.verification = {Kernel::slot_rows, 8};
            q_metal.runtime_policy.memory.kv = KvFormat::Int8;
            q_metal.runtime_policy.prepared.kv = KvFormat::Int8;
            const int m_win = strata::program::serve_window_rows(Backend::metal, 4, 8, true, 8);
            record("qwen:metal", n, strata::program::serve_execution(q_metal, n, 16, m_win, true, "int8", "int8"));
        }

        // DS4, Glimmer, Inkling, Q36, Ling, Hy4 multi-axis coverage.
        record("ds4:narrow4", n, strata::ds4::sched::serve_schedule(Backend::cuda, n, 8, 4));
        record("glimmer:mgpu2", n, strata::glimmer::serve_schedule(Backend::cuda, n, 64, 2, true, false, false));
        record("glimmer:vision_missing", n, strata::glimmer::serve_schedule(Backend::cuda, n, 64, 1, true, false, true));
        record("glimmer:dflash_ok", n, strata::glimmer::serve_schedule(Backend::cuda, n, 64, 1, true, false, false, true, true, 15));
        record("glimmer:dflash_missing", n, strata::glimmer::serve_schedule(Backend::cuda, n, 64, 1, true, false, false, false, true, 4));
        record("ink:dspark_nobatch", n, strata::models::inkling2::serve_schedule({"cuda", 64, true, false, true, false, false}, n, true));
        record("ink:dspark_batch", n, strata::models::inkling2::serve_schedule({"cuda", 64, true, false, true, true, false}, n, true));
        record("ink:hip_ep2", n, strata::models::inkling2::serve_schedule({"hip-ep2", 16, true, true, false, false, false}, n, false));
        record("q36:mtp4_batch", n, strata::qwen35::serve_plan(Backend::cuda, n, true, 4, true));
        record("q36:mtp_missing", n, strata::qwen35::serve_plan(Backend::cuda, n, false, 2, false));
        {
            ExecutionRequest lr{};
            lr.sequences = n;
            lr.backend = strata::ling32::serve_backend();
            lr.drafter = DrafterKind::mtp;
            lr.draft_tokens = 4;
            record("ling:mtp4_tight", n, strata::ling32::serve_execution(lr, 64, 8, 4, true, false));
            lr.required.vision = VisionMode::exclusive;
            record("ling:vision_mtp_conflict", n, strata::ling32::serve_execution(lr, 64, 8, 8, true, true));
        }
        {
            ExecutionRequest hr{};
            hr.sequences = n;
            hr.backend = Backend::cuda;
            hr.required.vision = VisionMode::exclusive;
            record("hy4:vision_missing", n, strata::hy4_flash::serve_execution({}, hr));
            strata::hy4_flash::ServeState hs{};
            hs.vision_shard = "vision.gguf";
            record("hy4:vision_ok", n, strata::hy4_flash::serve_execution(hs, hr));
        }
    }
}
