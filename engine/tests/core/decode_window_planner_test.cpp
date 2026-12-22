// SPDX-License-Identifier: MIT
// tests/core/decode_window_planner_test.cpp - Standalone CPU test for DecodeWindowPlanner seam.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/execution/decode_window_planner.hpp"
#include "strata/models/qwen4/descriptor.hpp"
#include "backends/cuda/provider.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata;
using namespace strata::execution;

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "decode_window_planner_test line %d failed: %s\n", __LINE__, \
                         #expr);                                                            \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (false)

namespace {

backends::ProviderContract make_cuda_contract(int cc, int sms = 170) {
    const DeviceLimits lim{sms, 48, 228u << 10, 101376, 96ull << 20, 32ull << 30, 1024};
    const DeviceCapabilities caps{Backend::cuda, cc, lim, false};
    const auto prof = cuda_provider::snapshot(caps, {false, 0});
    return cuda_provider::to_provider_contract(prof);
}

LayerWeightFact make_nvfp4_layer(int idx, bool valid_tail = true) {
    LayerWeightFact lf{};
    lf.layer_index = idx;
    lf.gate_up_type = static_cast<int>(quant::Type::NVFP4);
    lf.down_type = static_cast<int>(quant::Type::NVFP4);
    lf.gu_row_bytes = 2048;
    lf.down_row_bytes = 512;
    lf.up_off = 1024;
    lf.down_off = 2048;
    lf.tail_off = valid_tail ? 4096 : 0;
    lf.blob_bytes = valid_tail ? (4096 + quant::Nvfp4ScaleTail::kBytes) : 4096;
    lf.scale_layout = valid_tail ? quant::Nvfp4ScaleLayout::blob_tail_16b
                                 : quant::Nvfp4ScaleLayout::none;
    lf.calibration_state = quant::CalibrationState::valid;
    lf.fused_int8_supported = true;
    return lf;
}

LayerWeightFact make_kquant_layer(int idx) {
    LayerWeightFact lf{};
    lf.layer_index = idx;
    lf.gate_up_type = static_cast<int>(quant::Type::Q4_K);
    lf.down_type = static_cast<int>(quant::Type::Q4_K);
    lf.fused_int8_supported = true;
    return lf;
}

CompiledEngine make_compiled_engine(const backends::ProviderContract& provider,
                                    const std::vector<LayerWeightFact>& layers,
                                    int max_verify_rows = 32,
                                    int expert_mode = 8,
                                    bool legacy_routes = false,
                                    bool nt512 = false) {
    EngineSpec spec{};
    spec.provider = &provider;
    spec.model = models::qwen4::kDescriptor;
    spec.layers = {layers.data(), layers.size()};
    spec.native_pack = true;
    spec.fp4_tc_runnable = true;
    spec.expert_mode = expert_mode;
    spec.legacy_routes = legacy_routes;
    spec.nt512 = nt512;
    spec.has_moe_geometry = true;
    spec.moe_top_k = models::qwen4::kDescriptor.moe.top_k;
    spec.moe_hidden_dim = models::qwen4::kDescriptor.moe.hidden_dim;
    spec.moe_intermediate_dim = models::qwen4::kDescriptor.moe.intermediate_dim;
    spec.moe_num_experts = models::qwen4::kDescriptor.moe.num_experts;

    spec.contract.numerical = NumericalContract::stock(provider.backend, true);
    spec.contract.acceptance.mode = Acceptance::greedy;
    spec.contract.acceptance.max_verify_rows = max_verify_rows;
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
    spec.scheduler.backend_caps = {provider.backend, 32, 8, true, true,
                                   static_cast<std::size_t>(max_verify_rows)};
    spec.scheduler.budget = {24, 8ull << 30, 1ull << 30};
    spec.scheduler.prefill.depth = max_verify_rows;
    spec.scheduler.reported_device_code = provider.profile.hardware_code;

    return compile_engine(spec);
}

void test_validation_guards() {
    CompiledEngine invalid{};
    DecodeWindowPlanRequest req{};
    req.rows = 8;
    const auto p_bad_eng = plan_decode_window(invalid, req);
    CHECK(!p_bad_eng.valid);
    CHECK(p_bad_eng.error != nullptr && p_bad_eng.error[0] != '\0');

    const auto cuda120 = make_cuda_contract(120);
    const std::vector<LayerWeightFact> layers = {make_nvfp4_layer(0)};
    const auto eng = make_compiled_engine(cuda120, layers, /*max_verify_rows=*/16);
    CHECK(eng.ok());

    req.rows = 0;
    CHECK(!plan_decode_window(eng, req).valid);

    req.rows = -4;
    CHECK(!plan_decode_window(eng, req).valid);

    req.rows = 17;
    CHECK(!plan_decode_window(eng, req).valid);

    req.rows = 8;
    req.groups_per_layer = 0;
    CHECK(!plan_decode_window(eng, req).valid);
}

void test_non_shadowed_nvfp4_tc_sm120() {
    const auto cuda120 = make_cuda_contract(120);
    const std::vector<LayerWeightFact> layers = {make_nvfp4_layer(0), make_nvfp4_layer(1)};
    const auto eng = make_compiled_engine(cuda120, layers, /*max_verify_rows=*/32, /*expert_mode=*/8);
    CHECK(eng.ok());

    // Even with expert_mode == 8, allow_nvfp4_tc_sm120 && rows >= min_rows MUST win.
    DecodeWindowPlanRequest req{};
    req.rows = 16;
    req.groups_per_layer = 2;
    req.allow_nvfp4_tc_sm120 = true;
    req.nvfp4_tc_min_rows = 8;
    const auto plan = plan_decode_window(eng, req);
    CHECK(plan.valid);
    CHECK(plan.entries.size() == 4);
    for (int l = 0; l < 2; ++l) {
        for (int g = 0; g < 2; ++g) {
            const auto* e = plan.at(l, g);
            CHECK(e != nullptr);
            CHECK(e->layer_index == l);
            CHECK(e->group_index == g);
            CHECK(e->routed == RoutedDecodePath::nvfp4_tc_sm120);
            CHECK(e->routed_threads == 256);
            CHECK(e->routed_use_lds);
            CHECK(e->nvfp4_tail_required);
        }
    }
    CHECK(plan.at(-1, 0) == nullptr);
    CHECK(plan.at(0, 2) == nullptr);
    CHECK(plan.at(2, 0) == nullptr);

    // Below min_rows -> falls back to nvfp4_subwarp_m8 when expert_mode == 8.
    req.rows = 7;
    const auto p_narrow = plan_decode_window(eng, req);
    CHECK(p_narrow.valid);
    CHECK(p_narrow.at(0, 0)->routed == RoutedDecodePath::nvfp4_subwarp_m8);
    CHECK(p_narrow.at(0, 0)->nvfp4_tail_required);

    // Flag disabled -> falls back to nvfp4_subwarp_m8.
    req.rows = 16;
    req.allow_nvfp4_tc_sm120 = false;
    const auto p_subwarp = plan_decode_window(eng, req);
    CHECK(p_subwarp.valid);
    CHECK(p_subwarp.at(0, 0)->routed == RoutedDecodePath::nvfp4_subwarp_m8);

    // Strided, force_legacy, engine.legacy_routes bypass NVFP4 fast paths.
    req.allow_nvfp4_tc_sm120 = true;
    req.strided = true;
    CHECK(plan_decode_window(eng, req).at(0, 0)->routed == RoutedDecodePath::legacy_passthrough);

    req.strided = false;
    req.force_legacy = true;
    CHECK(plan_decode_window(eng, req).at(0, 0)->routed == RoutedDecodePath::legacy_passthrough);

    const auto eng_legacy = make_compiled_engine(cuda120, layers, 32, 8, /*legacy_routes=*/true);
    CHECK(eng_legacy.ok());
    req.force_legacy = false;
    CHECK(plan_decode_window(eng_legacy, req).at(0, 0)->routed == RoutedDecodePath::legacy_passthrough);

    // Missing tail / disabled provider NVFP4 decode bypasses both NVFP4 paths.
    auto eng_no_tail = eng;
    eng_no_tail.layer_facts[0].tail_off = 0;
    const auto p_no_tail = plan_decode_window(eng_no_tail, req);
    CHECK(p_no_tail.at(0, 0)->routed == RoutedDecodePath::legacy_passthrough);
    CHECK(p_no_tail.at(1, 0)->routed == RoutedDecodePath::nvfp4_tc_sm120);

    auto eng_no_prov = eng;
    eng_no_prov.provider_nvfp4_routed_decode = false;
    CHECK(plan_decode_window(eng_no_prov, req).at(0, 0)->routed == RoutedDecodePath::legacy_passthrough);
}

void test_kquant_routes() {
    const auto cuda120 = make_cuda_contract(120);
    const std::vector<LayerWeightFact> layers = {make_kquant_layer(0)};

    DecodeWindowPlanRequest req{};
    req.rows = 8;

    const auto e_m8 = make_compiled_engine(cuda120, layers, 16, 8, false, false);
    const auto p_m8 = plan_decode_window(e_m8, req);
    CHECK(p_m8.at(0, 0)->routed == RoutedDecodePath::fused_gu_m8);
    CHECK(p_m8.at(0, 0)->routed_threads == 256);
    CHECK(p_m8.at(0, 0)->routed_use_lds);

    const auto e_m8_512 = make_compiled_engine(cuda120, layers, 16, 8, false, true);
    CHECK(plan_decode_window(e_m8_512, req).at(0, 0)->routed_threads == 512);

    const auto e_m4 = make_compiled_engine(cuda120, layers, 16, 4);
    CHECK(plan_decode_window(e_m4, req).at(0, 0)->routed == RoutedDecodePath::split_m4);
    CHECK(plan_decode_window(e_m4, req).at(0, 0)->routed_use_lds);

    const auto e_m0 = make_compiled_engine(cuda120, layers, 16, 0);
    CHECK(plan_decode_window(e_m0, req).at(0, 0)->routed == RoutedDecodePath::split_m0);
    CHECK(!plan_decode_window(e_m0, req).at(0, 0)->routed_use_lds);
}

void test_hc_q8_qsa_and_head_invariants() {
    const auto cuda120 = make_cuda_contract(120);
    const std::vector<LayerWeightFact> layers = {make_nvfp4_layer(0)};
    const auto eng = make_compiled_engine(cuda120, layers, /*max_verify_rows=*/32, 8);

    // rows <= 8: bf16_tc_narrow when hc_bf16tc_enabled && !hc_is_q8.
    DecodeWindowPlanRequest req{};
    req.rows = 8;
    req.hc_bf16tc_enabled = true;
    req.hc_is_q8 = false;
    req.q8_mixed_available = true;
    req.q8_cnt_available = true;
    auto p = plan_decode_window(eng, req);
    CHECK(p.at(0, 0)->hc_path == HcKernelPath::bf16_tc_narrow);
    CHECK(p.at(0, 0)->hc_writes_q8);
    CHECK(p.at(0, 0)->sh_q8_reuse);
    CHECK(p.head.h_step == 8);
    CHECK(p.head.single_pass_head);
    CHECK(p.head.vhead_tile_cols == 8);
    CHECK(p.head.vhead_n_passes == 1);

    // Missing q8_cnt_available MUST clear hc_writes_q8 and sh_q8_reuse.
    req.q8_cnt_available = false;
    p = plan_decode_window(eng, req);
    CHECK(p.at(0, 0)->hc_path == HcKernelPath::bf16_tc_narrow);
    CHECK(!p.at(0, 0)->hc_writes_q8);
    CHECK(!p.at(0, 0)->sh_q8_reuse);

    // slice8 never writes q8 even if both buffers are available.
    req.hc_bf16tc_enabled = false;
    req.q8_mixed_available = true;
    req.q8_cnt_available = true;
    p = plan_decode_window(eng, req);
    CHECK(p.at(0, 0)->hc_path == HcKernelPath::slice8);
    CHECK(!p.at(0, 0)->hc_writes_q8);
    CHECK(!p.at(0, 0)->sh_q8_reuse);

    // rows >= 9: q8_wide_k11a wins when hc_is_q8 && hc_q8_wide_eligible.
    req.rows = 16;
    req.hc_is_q8 = true;
    req.hc_q8_wide_eligible = true;
    req.hc_bf16tc_enabled = true;
    req.output_hc_q8_all = true;
    req.qsa_split_attn_enabled = true;
    req.qsa_kv_is_int8 = true;
    p = plan_decode_window(eng, req);
    CHECK(p.at(0, 0)->hc_path == HcKernelPath::q8_wide_k11a);
    CHECK(p.at(0, 0)->hc_writes_q8);
    CHECK(p.at(0, 0)->sh_q8_reuse);
    CHECK(p.at(0, 0)->qsa_path == QsaDecodePath::split_gated_q8);
    CHECK(p.head.h_step == 16);
    CHECK(p.head.single_pass_head);
    CHECK(p.head.vhead_tile_cols == 16);
    CHECK(p.head.vhead_n_passes == 1);

    // rows == 16 BF16 wide with split non-int8 QSA.
    req.hc_is_q8 = false;
    req.output_hc_q8_all = false;
    req.output_hc_is_bf16 = true;
    req.qsa_kv_is_int8 = false;
    p = plan_decode_window(eng, req);
    CHECK(p.at(0, 0)->hc_path == HcKernelPath::bf16_tc_wide);
    CHECK(p.at(0, 0)->hc_writes_q8);
    CHECK(p.at(0, 0)->qsa_path == QsaDecodePath::split);
    CHECK(p.head.single_pass_head);
    CHECK(p.head.vhead_tile_cols == 16);

    // rows == 25 exceeds bf16_tc_wide (<= 24) and single_pass_head (<= 24).
    req.rows = 25;
    req.qsa_split_attn_enabled = false;
    p = plan_decode_window(eng, req);
    CHECK(p.at(0, 0)->hc_path == HcKernelPath::slice8);
    CHECK(!p.at(0, 0)->hc_writes_q8);
    CHECK(p.at(0, 0)->qsa_path == QsaDecodePath::batch);
    CHECK(p.head.h_step == 8);
    CHECK(!p.head.single_pass_head);
    CHECK(p.head.vhead_n_passes == 4);
}

} // namespace

int main() {
    test_validation_guards();
    test_non_shadowed_nvfp4_tc_sm120();
    test_kquant_routes();
    test_hc_q8_qsa_and_head_invariants();
    std::printf("decode_window_planner_test: PASS\n");
    return 0;
}
