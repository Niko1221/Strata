// SPDX-License-Identifier: MIT
// tests/core/prefill_dispatch_plan_test.cpp - CPU tests for strata::prefill::plan_prefill_dispatch.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/prefill/dispatch_plan.hpp"
#include "strata/program/serve_execution.hpp"

#include "backends/cuda/provider.hpp"
#include "strata/models/ling32/descriptor.hpp"
#include "strata/models/qwen4/descriptor.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata;
using namespace strata::prefill;
using strata::execution::Acceptance;
using strata::execution::Backend;
using strata::execution::CompiledEngine;
using strata::execution::DeviceCapabilities;
using strata::execution::DeviceLimits;
using strata::execution::EngineSpec;
using strata::execution::EvidenceKind;
using strata::execution::LayerWeightFact;
using strata::execution::NumericalContract;
using strata::execution::Precision;
using strata::execution::PrefillExpertKind;
using strata::execution::SettingKV;
using strata::execution::Slice;

namespace {

int g_pass = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "prefill_dispatch_plan_test line %d failed: %s\n", line, expr);
        std::exit(1);
    }
    ++g_pass;
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

backends::ProviderContract cuda_contract(int cc, int sms) {
    const DeviceLimits lim{sms, 48, 228u << 10, 101376, 96ull << 20, 32ull << 30, 1024};
    const DeviceCapabilities caps{Backend::cuda, cc, lim, false};
    const auto prof = cuda_provider::snapshot(caps, {false, 0});
    return cuda_provider::to_provider_contract(prof);
}

std::vector<LayerWeightFact> make_layers(bool nvfp4_w4a4_ready) {
    std::vector<LayerWeightFact> layers;
    for (int i = 0; i < 3; ++i) {
        LayerWeightFact lf{};
        lf.layer_index = i;
        if (i == 0 && nvfp4_w4a4_ready) {
            lf.gate_up_type = static_cast<int>(quant::Type::NVFP4);
            lf.down_type = static_cast<int>(quant::Type::NVFP4);
            lf.scale_layout = quant::Nvfp4ScaleLayout::blob_tail_16b;
            lf.calibration_state = quant::CalibrationState::valid;
            lf.tail_off = 4096;
            lf.blob_bytes = 4096 + quant::Nvfp4ScaleTail::kBytes;
            lf.fused_int8_supported = true;
        } else if (i == 1) {
            lf.gate_up_type = static_cast<int>(quant::Type::Q4_K);
            lf.down_type = static_cast<int>(quant::Type::Q4_K);
            lf.fp8_mxf_supported = true;
        } else {
            lf.gate_up_type = static_cast<int>(quant::Type::Q4_K);
            lf.down_type = static_cast<int>(quant::Type::Q4_K);
            lf.fused_int8_supported = true;
        }
        layers.push_back(lf);
    }
    return layers;
}

CompiledEngine make_engine(const backends::ProviderContract& provider,
                           const std::vector<LayerWeightFact>& layers,
                           Slice<SettingKV> settings,
                           bool fp4_tc_runnable = true,
                           int verifier_rows = 24,
                           std::optional<execution::ExecutionCapabilities> capabilities = {},
                           backends::OperationMask required_ops = backends::kAllOperationMask) {
    EngineSpec spec{};
    spec.settings = settings;
    spec.capabilities = capabilities;
    spec.required_ops = required_ops;
    spec.provider = &provider;
    spec.model = models::qwen4::kDescriptor;
    spec.layers = {layers.data(), layers.size()};
    spec.native_pack = true;
    spec.fp4_tc_runnable = fp4_tc_runnable;
    spec.expert_mode = 8;
    spec.has_moe_geometry = true;
    spec.moe_top_k = spec.model.moe.top_k;
    spec.moe_hidden_dim = spec.model.moe.hidden_dim;
    spec.moe_intermediate_dim = spec.model.moe.intermediate_dim;
    spec.moe_num_experts = spec.model.moe.num_experts;

    spec.contract.numerical = NumericalContract::stock(provider.backend, true);
    spec.contract.acceptance.mode = Acceptance::greedy;
    spec.contract.acceptance.max_verify_rows = 16;
    spec.contract.acceptance.max_slots = 4;
    spec.contract.acceptance.indexed_slots = true;
    spec.contract.acceptance.residual_precision = Precision::fp32;
    spec.contract.evidence_required = EvidenceKind::bitwise_parity;

    spec.scheduler.placement_facts.native = true;
    spec.scheduler.placement_facts.slots = 1024;
    spec.scheduler.placement_facts.total_slots = 1024;
    spec.scheduler.placement_facts.batch = 1;
    spec.scheduler.placement_facts.kv = memory::KvFormat::Fp16;
    spec.scheduler.memory_policy.kv = memory::KvFormat::Fp16;
    spec.scheduler.memory_policy.total_slots = 1024;
    spec.scheduler.prepared.kv = memory::KvFormat::Fp16;
    spec.scheduler.backend_caps = {provider.backend, 32, 8, true, true, 16};
    spec.scheduler.budget = {verifier_rows, 8ull << 30, 1ull << 30};
    spec.scheduler.prefill.depth = 16;
    spec.scheduler.reported_device_code = provider.profile.hardware_code;

    return execution::compile_engine(spec);
}

ChunkDispatchRequest base_req(const CompiledEngine* eng) {
    ChunkDispatchRequest r{};
    r.engine = eng;
    r.mode = PrefillExecMode::long_chunk;
    r.cc = 120;
    r.sms = 170;
    r.cudart_version = 13000;
    r.optin_smem_bytes = 101376;
    r.single_gpu = true;
    r.emulated = false;
    r.gdn_qkv_y_disjoint = true;
    r.q4_opt = true;
    r.gdn_tc_requested = true;
    r.gdn_convl2_mode = 2;
    r.gdn_tc_np = 3;
    r.gdn_tc_tiles = 4;
    r.chunk_tokens = 8192;
    r.kv_is_int8 = true;
    r.allow_dm16 = true;
    r.allow_r16 = true;
    r.allow_fuse_combine_write = true;
    r.allow_fp4_row_scale = true;
    r.allow_fp4_wide_batch = true;
    return r;
}

void test_compiled_window_budget() {
    const auto provider = cuda_contract(120, 170);
    const auto layers = make_layers(false);
    execution::ExecutionCapabilities caps{};
    caps.backend = Backend::cuda;
    caps.max_sequences = caps.max_decode_rows = 4;
    caps.features.private_state = true;
    caps.kv = memory::KvFormat::Fp16;
    caps.quality = execution::Quality::bitwise;
    CHECK(!make_engine(provider, layers, {}, true, 3, caps).ok());
    caps.split_windows = true;
    const auto engine = make_engine(provider, layers, {}, true, 3, caps);
    CHECK(engine.ok() && engine.plan.execution.split());
    CHECK(prepare_decode_window(engine, {3}).valid);
    CHECK(!prepare_decode_window(engine, {4}).valid);

    caps.max_decode_rows = 2;
    const auto narrow = make_engine(provider, layers, {}, true, 3, caps);
    CHECK(narrow.ok() && narrow.plan.verification.rows == 3);
    CHECK(narrow.plan.effective_window_rows == 2);
    CHECK(prepare_decode_window(narrow, {2}).valid);
    CHECK(!prepare_decode_window(narrow, {3}).valid);

    // Session placement can narrow a compiled engine after verification is set.
    auto fitted = make_engine(provider, layers, {}, true, 4);
    CHECK(fitted.ok() && prepare_decode_window(fitted, {3}).valid);
    const auto fit = [&](int allocated) {
        return program::serve_execution(fitted.plan, 4, allocated, 2, true, "fp16", "fp16");
    };
    CHECK(bool(fit(4)));
    CHECK(fitted.plan.execution.sequences == 4 && fitted.plan.execution.decode_rows == 2);
    CHECK(fitted.plan.verification.rows == 4);
    CHECK(prepare_decode_window(fitted, {2}).valid);
    CHECK(!prepare_decode_window(fitted, {3}).valid);
    CHECK(!fit(3));
    CHECK(fitted.plan.execution.sequences == 4 && fitted.plan.effective_window_rows == 2);
}

void test_gdn_double_stage_capability_thresholds() {
    const auto prov = cuda_contract(120, 170);
    const auto layers = make_layers(true);
    const SettingKV kv[] = {{"STRATA_PREFILL_NVFP4", "w4a4"}};
    const auto eng = make_engine(prov, layers, {kv, 1}, true);
    CHECK(eng.ok());

    // RTX 5090 (170 SMs, CUDA 13.0).
    auto r = base_req(&eng);
    auto p = plan_prefill_dispatch(r);
    CHECK(p.valid && p.layers.size() == 3);
    CHECK(p.layers[0].gdn_path == GdnKernelPath::double_stage);

    // CUDA 13.1 (13010) and RTX PRO 6000 (188 SMs) still qualify.
    r.sms = 188;
    r.cudart_version = 13010;
    p = plan_prefill_dispatch(r);
    CHECK(p.valid && p.layers[0].gdn_path == GdnKernelPath::double_stage);

    // DGX Spark sm_121 qualifies.
    r.cc = 121;
    r.sms = 48;
    r.cudart_version = 13000;
    p = plan_prefill_dispatch(r);
    CHECK(p.valid && p.layers[0].gdn_path == GdnKernelPath::double_stage);

    // Aliased qkv/y drops double_stage to inline_tc.
    r.gdn_qkv_y_disjoint = false;
    p = plan_prefill_dispatch(r);
    CHECK(p.valid && p.layers[0].gdn_path == GdnKernelPath::inline_tc);

    // Insufficient optin shared memory drops double_stage to inline_tc.
    r.gdn_qkv_y_disjoint = true;
    r.optin_smem_bytes = 99000;
    p = plan_prefill_dispatch(r);
    CHECK(p.valid && p.layers[0].gdn_path == GdnKernelPath::inline_tc);

    // Emulated device never gets double_stage or inline_tc.
    r.optin_smem_bytes = 101376;
    r.emulated = true;
    p = plan_prefill_dispatch(r);
    CHECK(p.valid && p.layers[0].gdn_path == GdnKernelPath::tc_split);

    // Chunk below 2048 drops to tc_split.
    r.emulated = false;
    r.chunk_tokens = 1024;
    p = plan_prefill_dispatch(r);
    CHECK(p.valid && p.layers[0].gdn_path == GdnKernelPath::tc_split);

    // Chunk above 32768 drops to tc_split.
    r.chunk_tokens = 65536;
    p = plan_prefill_dispatch(r);
    CHECK(p.valid && p.layers[0].gdn_path == GdnKernelPath::tc_split);

    // Older CUDA toolkit drops to tc_split.
    r.chunk_tokens = 8192;
    r.cudart_version = 12080;
    p = plan_prefill_dispatch(r);
    CHECK(p.valid && p.layers[0].gdn_path == GdnKernelPath::tc_split);
}

void test_qsa_unified_dispatch_no_shadowing() {
    const auto prov = cuda_contract(120, 170);
    const auto layers = make_layers(false);
    const auto eng = make_engine(prov, layers, {}, false);
    CHECK(eng.ok());

    auto r = base_req(&eng);

    // Non-INT8 KV -> reference.
    r.kv_is_int8 = false;
    CHECK(plan_prefill_dispatch(r).layers[0].qsa_attn_path == QsaAttnPath::reference);

    r.kv_is_int8 = true;
    // Default INT8 -> i8_v3.
    CHECK(plan_prefill_dispatch(r).layers[0].qsa_attn_path == QsaAttnPath::i8_v3);

    // Union takes highest priority.
    r.qsa_try_union = true;
    r.qsa_p2_mode = 3;
    r.qsa_int8_staged_requested = true;
    r.qsa_tr_mode = 2;
    CHECK(plan_prefill_dispatch(r).layers[0].qsa_attn_path == QsaAttnPath::int8_union);

    // p2_mode >= 3 selects v4 / v4_gated.
    r.qsa_try_union = false;
    r.qsa_gated = false;
    CHECK(plan_prefill_dispatch(r).layers[0].qsa_attn_path == QsaAttnPath::int8_v4);
    r.qsa_gated = true;
    CHECK(plan_prefill_dispatch(r).layers[0].qsa_attn_path == QsaAttnPath::int8_v4_gated);

    // int8_staged is NOT shadowed by qsa_tr_mode > 0 when p2_mode < 3.
    r.qsa_p2_mode = 0;
    r.qsa_int8_staged_requested = true;
    r.qsa_tr_mode = 2;
    r.optin_smem_bytes = 65536;
    r.qsa_gated = false;
    CHECK(plan_prefill_dispatch(r).layers[0].qsa_attn_path == QsaAttnPath::int8_staged);
    r.qsa_gated = true;
    CHECK(plan_prefill_dispatch(r).layers[0].qsa_attn_path == QsaAttnPath::int8_staged_gated);

    // q4_opt = false falls through staged to tr / tr_gated with diagnostic.
    r.q4_opt = false;
    r.qsa_gated = false;
    auto p_no_opt = plan_prefill_dispatch(r);
    CHECK(p_no_opt.layers[0].qsa_attn_path == QsaAttnPath::int8_tr);
    CHECK(!p_no_opt.diagnostics.empty());
    r.qsa_gated = true;
    CHECK(plan_prefill_dispatch(r).layers[0].qsa_attn_path == QsaAttnPath::int8_tr_gated);
    r.q4_opt = true;

    // Insufficient smem falls through staged to tr / tr_gated with diagnostic.
    r.optin_smem_bytes = 32768;
    r.qsa_gated = false;
    auto p = plan_prefill_dispatch(r);
    CHECK(p.layers[0].qsa_attn_path == QsaAttnPath::int8_tr);
    CHECK(!p.diagnostics.empty());
    r.qsa_gated = true;
    CHECK(plan_prefill_dispatch(r).layers[0].qsa_attn_path == QsaAttnPath::int8_tr_gated);

    // Without staged or tr -> i8_v3.
    r.qsa_int8_staged_requested = false;
    r.qsa_tr_mode = 0;
    CHECK(plan_prefill_dispatch(r).layers[0].qsa_attn_path == QsaAttnPath::i8_v3);
}

void test_all_exec_modes_and_dense_fp4_and_batch_width() {
    const auto prov = cuda_contract(120, 170);
    const auto layers = make_layers(true);
    const SettingKV kv_off[] = {{"STRATA_PREFILL_NVFP4", "w4a4"}, {"STRATA_PF_DENSE_FP4", "0"}};
    const auto eng = make_engine(prov, layers, {kv_off, 2}, true);
    CHECK(eng.ok());
    CHECK(!eng.frozen.dense_fp4_enabled);

    const PrefillExecMode modes[] = {
        PrefillExecMode::long_chunk,
        PrefillExecMode::fz_staged,
        PrefillExecMode::suffix_batch,
        PrefillExecMode::layer_major,
    };
    for (auto m : modes) {
        auto r = base_req(&eng);
        r.mode = m;
        const auto p = plan_prefill_dispatch(r);
        CHECK(p.valid && p.layers.size() == 3);
        CHECK(p.layers[0].moe_kind == PrefillExpertKind::nvfp4_w4a4_tc);
        CHECK(p.layers[1].moe_kind == PrefillExpertKind::mxfp8_tc);
        CHECK(p.layers[2].moe_kind == PrefillExpertKind::fused_int8);
        CHECK(!p.layers[0].dense_fp4_enabled);
        CHECK(p.layers[0].moe_dm16 == (m == PrefillExecMode::long_chunk));
        CHECK(p.layers[0].moe_max_batch == 256);
        CHECK(p.layers[0].moe_wide_batch);
        CHECK(p.layers[1].moe_max_batch == 128);
        CHECK(!p.layers[1].moe_wide_batch);
        CHECK(p.layers[2].moe_max_batch == 128);
        CHECK(p.layers[0].hc_r16);
        CHECK(p.layers[0].hc_fuse_combine_write);
        CHECK(p.layers[0].hc_fuse_inject);
    }

    // q4_lite has 256 experts and fused::kMaxBatch == 256; never cap W4A4 down to 128.
    auto r = base_req(&eng);
    r.allow_fp4_wide_batch = false;
    const auto p = plan_prefill_dispatch(r);
    CHECK(p.valid && p.layers[0].moe_max_batch == 256 && !p.layers[0].moe_wide_batch);
}

void test_sm100_w4a4_defense_in_depth_and_invalid_inputs() {
    const auto prov = cuda_contract(120, 170);
    const auto layers = make_layers(true);
    const SettingKV kv[] = {{"STRATA_PREFILL_NVFP4", "w4a4"}};
    const auto eng = make_engine(prov, layers, {kv, 1}, true);
    CHECK(eng.ok());

    auto r = base_req(&eng);
    r.cc = 100;
    const auto p = plan_prefill_dispatch(r);
    CHECK(p.valid);
    CHECK(p.layers[0].moe_kind == PrefillExpertKind::fused_int8);
    CHECK(p.layers[0].moe_max_batch == 128);
    CHECK(!p.layers[0].moe_wide_batch);
    CHECK(!p.diagnostics.empty());

    // Null engine and invalid chunk_tokens.
    r.engine = nullptr;
    CHECK(!plan_prefill_dispatch(r).valid);
    r.engine = &eng;
    r.chunk_tokens = 0;
    CHECK(!plan_prefill_dispatch(r).valid);
    CompiledEngine bad{};
    r.engine = &bad;
    r.chunk_tokens = 1024;
    CHECK(!plan_prefill_dispatch(r).valid);
}

void test_required_qwen4_operations() {
    const auto layers = make_layers(false);
    const auto provider = cuda_contract(120, 170);
    CHECK(make_engine(provider, layers, {}).ok());
    const auto moe_only = backends::operation_bit(backends::OperationKind::moe);
    CHECK(make_engine(provider, layers, {}, true, 24, {}, moe_only).ok());
    for (const auto op : backends::kAllOperations) {
        auto missing = provider;
        missing.operations[static_cast<std::size_t>(op)].supported = false;
        CHECK(missing.consistent());
        // A caller can narrow its own requirements, but Qwen4 still needs its full graph.
        const auto narrowed = make_engine(missing, layers, {}, true, 24, {}, moe_only);
        CHECK(!narrowed.ok() && narrowed.error == execution::BuildError::backend_mismatch);
        const auto compiled = make_engine(missing, layers, {});
        CHECK(!compiled.ok() && compiled.error == execution::BuildError::backend_mismatch);
    }

    // Generalized provider validation (SV-2): non-Qwen4 families must also reject
    // missing operations, insufficient quality, or unsupported hybrid residency.
    auto make_non_qwen4_spec = [&](const backends::ProviderContract& prov, bool resident) {
        EngineSpec spec{};
        spec.provider = &prov;
        spec.model = models::ling32::kDescriptor;
        spec.layers = {layers.data(), layers.size()};
        spec.native_pack = true;
        spec.contract.numerical = NumericalContract::stock(prov.backend, resident);
        spec.contract.acceptance.mode = Acceptance::greedy;
        spec.contract.acceptance.max_verify_rows = 16;
        spec.contract.acceptance.max_slots = 4;
        spec.contract.acceptance.indexed_slots = true;
        spec.contract.acceptance.residual_precision = Precision::fp32;
        spec.contract.evidence_required = EvidenceKind::bitwise_parity;
        spec.scheduler.placement_facts.native = resident;
        spec.scheduler.placement_facts.slots = resident ? 1024 : 512;
        spec.scheduler.placement_facts.total_slots = 1024;
        spec.scheduler.placement_facts.batch = 1;
        spec.scheduler.placement_facts.kv = memory::KvFormat::Fp16;
        spec.scheduler.memory_policy.kv = memory::KvFormat::Fp16;
        spec.scheduler.memory_policy.total_slots = 1024;
        spec.scheduler.prepared.kv = memory::KvFormat::Fp16;
        spec.scheduler.backend_caps = {prov.backend, 32, 8, true, true, 16};
        spec.scheduler.budget = {24, 8ull << 30, 1ull << 30};
        spec.scheduler.prefill.depth = 16;
        spec.scheduler.reported_device_code = prov.profile.hardware_code;
        return spec;
    };

    CHECK(execution::compile_engine(make_non_qwen4_spec(provider, true)).ok());

    auto missing_op = provider;
    missing_op.operations[static_cast<std::size_t>(backends::OperationKind::attention)].supported = false;
    const auto r_missing = execution::compile_engine(make_non_qwen4_spec(missing_op, true));
    CHECK(!r_missing.ok() && r_missing.error == execution::BuildError::backend_mismatch);

    auto drift_only = provider;
    drift_only.operations[static_cast<std::size_t>(backends::OperationKind::moe)].max_quality =
        execution::Quality::bounded_drift;
    const auto r_quality = execution::compile_engine(make_non_qwen4_spec(drift_only, true));
    CHECK(!r_quality.ok() && r_quality.error == execution::BuildError::backend_mismatch);

    auto no_hybrid = provider;
    no_hybrid.operations[static_cast<std::size_t>(backends::OperationKind::moe)].supports_hybrid = false;
    const auto r_hybrid = execution::compile_engine(make_non_qwen4_spec(no_hybrid, false));
    CHECK(!r_hybrid.ok() && r_hybrid.error == execution::BuildError::backend_mismatch);
}

} // namespace

int main() {
    test_compiled_window_budget();
    test_gdn_double_stage_capability_thresholds();
    test_qsa_unified_dispatch_no_shadowing();
    test_all_exec_modes_and_dense_fp4_and_batch_width();
    test_sm100_w4a4_defense_in_depth_and_invalid_inputs();
    test_required_qwen4_operations();
    std::printf("prefill_dispatch_plan_test: %d checks passed\n", g_pass);
    return 0;
}
