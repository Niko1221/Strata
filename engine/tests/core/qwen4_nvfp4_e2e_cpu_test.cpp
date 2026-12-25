// SPDX-License-Identifier: MIT
// tests/core/qwen4_nvfp4_e2e_cpu_test.cpp - <1s CPU E2E verification for Qwen4 + NVFP4 seam.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/execution/cpu_nvfp4_adapter.hpp"
#include "strata/execution/qwen4_engine.hpp"
#include "strata/models/ling32/descriptor.hpp"
#include "strata/models/qwen4/descriptor.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/nvfp4_math.hpp"
#include "backends/cuda/provider.hpp"
#include "backends/hip/provider.hpp"
#include "backends/metal/provider.hpp"
#include "backends/sycl/provider.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace strata;
using namespace strata::execution;

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "qwen4_nvfp4_e2e_cpu_test line %d failed: %s\n", __LINE__, \
                         #expr);                                                            \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (false)

namespace {

EngineSpec make_spec(const backends::ProviderContract& provider,
                     const SyntheticQwen4Nvfp4Fixture& fx,
                     const models::ModelFamilyDescriptor& model,
                     Slice<SettingKV> settings,
                     bool fp4_tc_runnable = true,
                     int expert_mode = 8) {
    EngineSpec spec{};
    spec.settings = settings;
    spec.provider = &provider;
    spec.model = model;
    spec.layers = {fx.layer_facts.data(), fx.layer_facts.size()};
    spec.native_pack = true;
    spec.fp4_tc_runnable = fp4_tc_runnable;
    spec.expert_mode = expert_mode;
    spec.has_moe_geometry = true;
    spec.moe_top_k = model.moe.top_k;
    spec.moe_hidden_dim = model.moe.hidden_dim;
    spec.moe_intermediate_dim = model.moe.intermediate_dim;
    spec.moe_num_experts = model.moe.num_experts;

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
    spec.scheduler.budget = {24, 8ull << 30, 1ull << 30};
    spec.scheduler.prefill.depth = 16;
    spec.scheduler.reported_device_code = provider.profile.hardware_code;
    return spec;
}

backends::ProviderContract cuda_contract(int cc, int sms) {
    const DeviceLimits lim{sms, 48, 228u << 10, 101376, 96ull << 20, 32ull << 30, 1024};
    const DeviceCapabilities caps{Backend::cuda, cc, lim, false};
    const auto prof = cuda_provider::snapshot(caps, {false, 0});
    return cuda_provider::to_provider_contract(prof);
}

backends::ProviderContract hip_contract(const char* arch, int code) {
    hip_provider::DeviceSnapshot snap{};
    snap.gcn_arch = arch;
    snap.name = arch;
    snap.processors = 96;
    snap.warp_size = 32;
    snap.memory_bytes = 24ull << 30;
    snap.reported_code = code;
    return hip_provider::to_provider_contract(snap);
}

backends::ProviderContract sycl_contract(const char* target) {
    sycl_provider::DeviceSnapshot snap{};
    snap.target_name = target;
    snap.xe_cores = 20;
    snap.subgroup_size = 16;
    snap.memory_bytes = 12ull << 30;
    return sycl_provider::to_provider_contract(snap);
}

backends::ProviderContract metal_contract() {
    metal_provider::DeviceSnapshot snap{};
    snap.chip_name = "apple-m4-max";
    snap.gpu_cores = 40;
    snap.phys_bytes = 128ull << 30;
    snap.working_set_bytes = 96ull << 30;
    return metal_provider::to_provider_contract(snap);
}

} // namespace

int main() {
    // 1. Build synthetic Qwen4 NVFP4 fixture (2048/512, top_k=8, 2 layers, 16 active experts).
    const auto fx = SyntheticQwen4Nvfp4Fixture::build();
    const SettingKV req_w4a4[] = {{"STRATA_PREFILL_NVFP4", "w4a4"}};
    const Slice<SettingKV> w4a4_settings{req_w4a4, 1};

    // 2. Backend matrix via compile_engine().
    const auto sm120 = cuda_contract(120, 170);
    const auto sm100 = cuda_contract(100, 160);
    const auto gfx1100 = hip_contract("gfx1100", 1100);
    const auto gfx1201 = hip_contract("gfx1201", 1201);
    const auto bmg21 = sycl_contract("bmg-g21");
    const auto m4max = metal_contract();

    // sm_120 calibrated -> nvfp4_w4a4_tc
    const auto ce_sm120_cal = compile_engine(make_spec(sm120, fx, models::qwen4::kDescriptor, w4a4_settings));
    CHECK(ce_sm120_cal.ok());
    CHECK(ce_sm120_cal.all_layers_have_valid_input_scale);
    CHECK(ce_sm120_cal.all_layers_calibrated_w4a4);
    CHECK(ce_sm120_cal.prefill_for(0)->kind == PrefillExpertKind::nvfp4_w4a4_tc);
    CHECK(ce_sm120_cal.prefill_for(1)->kind == PrefillExpertKind::nvfp4_w4a4_tc);

    // sm_120 uncalibrated -> degraded to fused_int8 with warning notice
    const auto fx_uncal = fx.without_input_scale();
    const auto ce_sm120_uncal = compile_engine(make_spec(sm120, fx_uncal, models::qwen4::kDescriptor, w4a4_settings));
    CHECK(ce_sm120_uncal.ok());
    CHECK(!ce_sm120_uncal.all_layers_have_valid_input_scale);
    CHECK(!ce_sm120_uncal.all_layers_calibrated_w4a4);
    CHECK(ce_sm120_uncal.prefill_for(0)->kind == PrefillExpertKind::fused_int8);
    CHECK(!ce_sm120_uncal.notices.empty());
    CHECK(ce_sm120_uncal.notices[0].severity == NoticeSeverity::warning);

    // sm_100 -> degraded to fused_int8 (no warp-level mxf4nvf4)
    const auto ce_sm100 = compile_engine(make_spec(sm100, fx, models::qwen4::kDescriptor, w4a4_settings));
    CHECK(ce_sm100.ok());
    CHECK(ce_sm100.all_layers_have_valid_input_scale);
    CHECK(!ce_sm100.all_layers_calibrated_w4a4);
    CHECK(ce_sm100.prefill_for(0)->kind == PrefillExpertKind::fused_int8);

    // HIP gfx1100 -> fused_int8 (WMMA W4A8); HIP gfx1201 -> fallback_reference
    const auto ce_gfx11 = compile_engine(make_spec(gfx1100, fx, models::qwen4::kDescriptor, w4a4_settings, false));
    CHECK(ce_gfx11.ok());
    CHECK(ce_gfx11.prefill_for(0)->kind == PrefillExpertKind::fused_int8);

    const auto ce_gfx12 = compile_engine(make_spec(gfx1201, fx, models::qwen4::kDescriptor, w4a4_settings, false));
    CHECK(ce_gfx12.ok());
    CHECK(ce_gfx12.prefill_for(0)->kind == PrefillExpertKind::fallback_reference);

    // SYCL bmg-g21 -> fallback_reference for prefill, decode still allowed
    const auto ce_bmg = compile_engine(make_spec(bmg21, fx, models::qwen4::kDescriptor, w4a4_settings, false));
    CHECK(ce_bmg.ok());
    CHECK(ce_bmg.prefill_for(0)->kind == PrefillExpertKind::fallback_reference);
    const auto bmg_dec = prepare_decode_window(ce_bmg, {8, 1, false, false});
    CHECK(bmg_dec.valid && bmg_dec.at(0, 0)->dispatch.kind == RoutedPathKind::nvfp4_subwarp_m8);

    // Metal -> rejected honestly
    const auto ce_metal = compile_engine(make_spec(m4max, fx, models::qwen4::kDescriptor, w4a4_settings, false));
    CHECK(!ce_metal.ok());
    CHECK(ce_metal.error == BuildError::backend_unsupported_nvfp4);

    // 3. Negative contract faults
    {
        const auto fx_notail = fx.with_dropped_tail();
        const auto ce = compile_engine(make_spec(sm120, fx_notail, models::qwen4::kDescriptor, w4a4_settings));
        CHECK(!ce.ok() && ce.error == BuildError::invalid_nvfp4_contract);
    }
    {
        const auto fx_nan = fx.with_invalid_input_scale(std::numeric_limits<float>::quiet_NaN());
        const auto ce = compile_engine(make_spec(sm120, fx_nan, models::qwen4::kDescriptor, w4a4_settings));
        CHECK(!ce.ok() && ce.error == BuildError::invalid_nvfp4_contract);
    }
    {
        const auto fx_zero = fx.with_invalid_input_scale(0.0f);
        const auto ce = compile_engine(make_spec(sm120, fx_zero, models::qwen4::kDescriptor, w4a4_settings));
        CHECK(!ce.ok() && ce.error == BuildError::invalid_nvfp4_contract);
    }
    {
        const auto fx_sens = fx.with_sensitive_nvfp4();
        const auto ce = compile_engine(make_spec(sm120, fx_sens, models::qwen4::kDescriptor, w4a4_settings));
        CHECK(!ce.ok() && ce.error == BuildError::sensitive_tensor_nvfp4);
    }
    {
        auto bad_geo = make_spec(sm120, fx, models::qwen4::kDescriptor, w4a4_settings);
        bad_geo.moe_hidden_dim = 2560;
        const auto ce = compile_engine(bad_geo);
        CHECK(!ce.ok() && ce.error == BuildError::model_geometry_mismatch);
    }
    {
        const auto ce = compile_engine(make_spec(sm120, fx, models::ling32::kDescriptor, w4a4_settings));
        CHECK(!ce.ok() && ce.error == BuildError::invalid_nvfp4_contract);
    }

    // 4. Exhaustive 256-byte UE4M3 table exactness vs dequant_row(Type::NVFP4) (memcmp == 0).
    {
        for (int sbyte = 0; sbyte < 256; ++sbyte) {
            quant::Nvfp4Block blk{};
            for (int s = 0; s < 4; ++s) blk.d[s] = static_cast<std::uint8_t>(sbyte);
            for (int j = 0; j < 32; ++j) {
                const std::uint8_t lo = static_cast<std::uint8_t>(j & 0x0F);
                const std::uint8_t hi = static_cast<std::uint8_t>((15 - j) & 0x0F);
                blk.qs[j] = static_cast<std::uint8_t>(lo | (hi << 4));
            }
            float a[64]{};
            float b[64]{};
            quant::decode_nvfp4_block(blk, a, 1.0f);
            CHECK(quant::dequant_row(quant::Type::NVFP4, &blk, b, 64));
            CHECK(std::memcmp(a, b, sizeof(a)) == 0);
        }
    }

    // Prepare deterministic 16-token inputs and routing.
    constexpr int kT = 16;
    constexpr int kH = SyntheticQwen4Nvfp4Fixture::kHidden;
    constexpr int kK = SyntheticQwen4Nvfp4Fixture::kTopK;
    std::vector<float> x_rows(static_cast<std::size_t>(kT * kH));
    std::vector<std::int32_t> eids(static_cast<std::size_t>(kT * kK));
    std::vector<float> ewts(static_cast<std::size_t>(kT * kK));
    std::uint32_t rng = 0xC0DEC0DEu;
    for (int t = 0; t < kT; ++t) {
        for (int c = 0; c < kH; ++c) {
            x_rows[static_cast<std::size_t>(t * kH + c)] = SyntheticQwen4Nvfp4Fixture::next_unit(rng) * 0.5f;
        }
        float wsum = 0.0f;
        for (int k = 0; k < kK; ++k) {
            eids[static_cast<std::size_t>(t * kK + k)] = (t * 3 + k * 2) % SyntheticQwen4Nvfp4Fixture::kActiveExperts;
            const float w = 0.5f + 0.1f * static_cast<float>(k);
            ewts[static_cast<std::size_t>(t * kK + k)] = w;
            wsum += w;
        }
        for (int k = 0; k < kK; ++k) {
            ewts[static_cast<std::size_t>(t * kK + k)] /= wsum;
        }
    }

    CpuNvfp4ReferenceExecutor exec(fx);

    // 5. W4A8 decode WindowInvariant (rows=16 vs rows=1 memcmp == 0) + accuracy vs FP32 oracle.
    std::vector<float> out_w16(static_cast<std::size_t>(kT * kH));
    std::vector<float> out_w1(static_cast<std::size_t>(kT * kH));
    CHECK(exec.run_decode(ce_sm120_cal, 0, kT, x_rows.data(), eids.data(), ewts.data(), out_w16.data()));
    CHECK(exec.run_decode(ce_sm120_cal, 0, 1, x_rows.data(), eids.data(), ewts.data(), out_w1.data()));
    CHECK(std::memcmp(out_w16.data(), out_w1.data(), static_cast<std::size_t>(kH) * sizeof(float)) == 0);
    // Also spot-check middle and final rows to ensure offset arithmetic is exact.
    CHECK(exec.run_decode(ce_sm120_cal, 0, 1,
                          x_rows.data() + static_cast<std::size_t>((kT - 1) * kH),
                          eids.data() + static_cast<std::size_t>((kT - 1) * kK),
                          ewts.data() + static_cast<std::size_t>((kT - 1) * kK),
                          out_w1.data() + static_cast<std::size_t>((kT - 1) * kH)));
    CHECK(std::memcmp(out_w16.data() + static_cast<std::size_t>((kT - 1) * kH),
                      out_w1.data() + static_cast<std::size_t>((kT - 1) * kH),
                      static_cast<std::size_t>(kH) * sizeof(float)) == 0);

    // Oracle prefill via compile_engine(fp16_reference)
    const SettingKV req_ref[] = {{"STRATA_PREFILL_NVFP4", "fp16"}};
    const auto ce_oracle = compile_engine(make_spec(sm120, fx, models::qwen4::kDescriptor, {req_ref, 1}));
    CHECK(ce_oracle.ok() && ce_oracle.prefill_for(0)->kind == PrefillExpertKind::fallback_reference);

    std::vector<float> out_oracle(static_cast<std::size_t>(kT * kH));
    PrefillBatchDesc b_all{};
    b_all.layer_index = 0;
    b_all.hidden = x_rows.data();
    b_all.out = out_oracle.data();
    b_all.expert_ids = eids.data();
    b_all.expert_weights = ewts.data();
    b_all.total_tokens = kT;
    b_all.top_k = kK;
    CHECK(exec.run_prefill(ce_oracle, b_all));

    const double w4a8_l2 = CpuNvfp4ReferenceExecutor::relative_l2(out_w16.data(), out_oracle.data(), kT * kH);
    std::printf("  w4a8 vs fp32 oracle rel_l2=%.6f\n", w4a8_l2);
    CHECK(w4a8_l2 < 0.025);

    // 6. s_down folded-into-up fault detector shows sharply higher error.
    constexpr int kFoldedT = 4;
    const auto fx_folded = fx.with_sdown_folded_into_up();
    CpuNvfp4ReferenceExecutor exec_folded(fx_folded);
    std::vector<float> out_folded(static_cast<std::size_t>(kFoldedT * kH));
    CHECK(exec_folded.run_decode(ce_sm120_cal, 0, kFoldedT, x_rows.data(), eids.data(), ewts.data(), out_folded.data()));
    const double folded_l2 = CpuNvfp4ReferenceExecutor::relative_l2(out_folded.data(), out_oracle.data(), kFoldedT * kH);
    std::printf("  s_down_folded_into_up rel_l2=%.6f\n", folded_l2);
    CHECK(folded_l2 > w4a8_l2 * 2.0);

    // 7. W4A4 3-segment suffix_batch ({0,5},{5,7},{12,4}) matches single-segment {0,16} (memcmp == 0),
    //    achieves cosine > 0.98 vs FP32 oracle, and beats uncalibrated outlier W4A4.
    std::vector<float> out_w4a4_single(static_cast<std::size_t>(kT * kH));
    std::vector<float> out_w4a4_seg(static_cast<std::size_t>(kT * kH));
    PrefillBatchDesc b_single = b_all;
    b_single.out = out_w4a4_single.data();
    const PrefillSegment one_seg[] = {{0, 16}};
    b_single.segments = {one_seg, 1};
    CHECK(exec.run_prefill(ce_sm120_cal, b_single));

    PrefillBatchDesc b_seg = b_all;
    b_seg.out = out_w4a4_seg.data();
    const PrefillSegment three_segs[] = {{0, 5}, {5, 7}, {12, 4}};
    b_seg.segments = {three_segs, 3};
    CHECK(exec.run_prefill(ce_sm120_cal, b_seg));
    CHECK(std::memcmp(out_w4a4_single.data(), out_w4a4_seg.data(), out_w4a4_single.size() * sizeof(float)) == 0);

    const double w4a4_cos = CpuNvfp4ReferenceExecutor::cosine_similarity(out_w4a4_single.data(), out_oracle.data(), kT * kH);
    std::printf("  w4a4 vs fp32 oracle cosine=%.6f\n", w4a4_cos);
    CHECK(w4a4_cos > 0.98);

    std::vector<float> x_outlier(x_rows.begin(), x_rows.begin() + kH);
    // Inject a massive transient outlier in channel 0; QAT clamp (2688 * input_scale = 5.376)
    // protects channels 1..63 of block 0 from dynamic g_blk collapse.
    x_outlier[0] = 500.0f;
    std::vector<float> x_clean(x_rows.begin(), x_rows.begin() + kH);
    quant::Nvfp4ActBlock blk_cal{};
    quant::Nvfp4ActBlock blk_unc{};
    quant::encode_nvfp4_act_block(x_outlier.data(), blk_cal, true, fx.input_scale_gu);
    quant::encode_nvfp4_act_block(x_outlier.data(), blk_unc, false, fx.input_scale_gu);
    // Compare reconstruction error on the non-outlier channels 1..63 of block 0.
    double cal_blk_err = 0.0;
    double unc_blk_err = 0.0;
    double ref_blk_norm = 0.0;
    for (int s = 0; s < 4; ++s) {
        const float cd = quant::ue4m3_to_fp32_full(blk_cal.d[s]) * blk_cal.g_blk;
        const float ud = quant::ue4m3_to_fp32_full(blk_unc.d[s]) * blk_unc.g_blk;
        for (int j = 0; j < 8; ++j) {
            const int i0 = s * 16 + j;
            const int i1 = i0 + 8;
            const float vc0 = quant::e2m1_to_fp32(blk_cal.qs[s * 8 + j] & 0x0Fu) * cd;
            const float vc1 = quant::e2m1_to_fp32(blk_cal.qs[s * 8 + j] >> 4) * cd;
            const float vu0 = quant::e2m1_to_fp32(blk_unc.qs[s * 8 + j] & 0x0Fu) * ud;
            const float vu1 = quant::e2m1_to_fp32(blk_unc.qs[s * 8 + j] >> 4) * ud;
            if (i0 != 0) {
                cal_blk_err += (vc0 - x_clean[i0]) * (vc0 - x_clean[i0]);
                unc_blk_err += (vu0 - x_clean[i0]) * (vu0 - x_clean[i0]);
                ref_blk_norm += x_clean[i0] * x_clean[i0];
            }
            cal_blk_err += (vc1 - x_clean[i1]) * (vc1 - x_clean[i1]);
            unc_blk_err += (vu1 - x_clean[i1]) * (vu1 - x_clean[i1]);
            ref_blk_norm += x_clean[i1] * x_clean[i1];
        }
    }
    const double cal_l2 = std::sqrt(cal_blk_err / ref_blk_norm);
    const double unc_l2 = std::sqrt(unc_blk_err / ref_blk_norm);
    std::printf("  outlier block non-outlier rel_l2 cal=%.6f unc=%.6f\n", cal_l2, unc_l2);
    CHECK(cal_l2 < unc_l2);

    std::printf("qwen4_nvfp4_e2e_cpu_test passed\n");
    return 0;
}
