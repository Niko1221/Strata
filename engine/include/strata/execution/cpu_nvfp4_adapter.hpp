// SPDX-License-Identifier: MIT
// include/strata/execution/cpu_nvfp4_adapter.hpp - Fast <1s CPU reference adapter for Qwen4 + NVFP4.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strict C++17 portable header: zero GPU SDK headers.  Crosses the exact 3 entry points of
// qwen4_engine.hpp using real strata_quant row decode/Q8_0/dot math and shared nvfp4_math.hpp
// block math so correctness, fault detection, and backend matrices run on CPU in under 1 second.
#pragma once

#include "strata/execution/qwen4_engine.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/nvfp4_math.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::execution {

struct SyntheticQwen4Nvfp4Fixture {
    static constexpr int kHidden = 2048;
    static constexpr int kInter = 512;
    static constexpr int kTopK = 8;
    static constexpr int kNumExperts = 256;
    static constexpr int kNumLayers = 2;
    static constexpr int kActiveExperts = 16;

    static constexpr std::size_t kGuRowBlocks = static_cast<std::size_t>(kHidden / quant::kNvfp4BlockElems);
    static constexpr std::size_t kDownRowBlocks = static_cast<std::size_t>(kInter / quant::kNvfp4BlockElems);
    static constexpr std::size_t kGuRowBytes = kGuRowBlocks * static_cast<std::size_t>(quant::kNvfp4BlockBytes);
    static constexpr std::size_t kDownRowBytes = kDownRowBlocks * static_cast<std::size_t>(quant::kNvfp4BlockBytes);
    static constexpr std::size_t kUpOff = static_cast<std::size_t>(kInter) * kGuRowBytes;
    static constexpr std::size_t kDownOff = 2u * kUpOff;
    static constexpr std::size_t kTailOff = kDownOff + static_cast<std::size_t>(kHidden) * kDownRowBytes;
    static constexpr std::size_t kFullBlobBytes = kTailOff + quant::Nvfp4ScaleTail::kBytes;

    struct ExpertSlot {
        std::vector<std::uint8_t> blob;
    };

    std::vector<std::vector<ExpertSlot>> experts; // [kNumLayers][kActiveExperts]
    std::vector<LayerWeightFact> layer_facts;
    float input_scale_gu = 1.0f;
    float input_scale_down = 1.0f;
    bool sdown_folded_into_up = false;

    static float next_unit(std::uint32_t& state) noexcept {
        // Deterministic xorshift32 in [-1.0f, 1.0f].
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state & 0x00FFFFFFu) * (2.0f / 16777215.0f) - 1.0f;
    }

    static float silu(float x) noexcept {
        return x / (1.0f + std::exp(-x));
    }

    static SyntheticQwen4Nvfp4Fixture build(std::uint32_t seed = 0x51A7A040u) {
        SyntheticQwen4Nvfp4Fixture fx{};
        fx.experts.resize(1);
        fx.layer_facts.resize(static_cast<std::size_t>(kNumLayers));
        fx.input_scale_gu = 0.002f;
        fx.input_scale_down = 0.001f;

        std::uint32_t rng = seed;
        std::vector<float> tmp_gu(static_cast<std::size_t>(kHidden));
        std::vector<float> tmp_dn(static_cast<std::size_t>(kInter));

        fx.experts[0].resize(static_cast<std::size_t>(kActiveExperts));
        for (int e = 0; e < kActiveExperts; ++e) {
            auto& blob = fx.experts[0][static_cast<std::size_t>(e)].blob;
            blob.resize(kFullBlobBytes, 0u);

            // Realistic FP32 outer scales matching ModelOpt Qwen4 NVFP4 exports:
            // gate/up keep SwiGLU hidden activations in clean FP16 normal range; s_down is
            // small (1.2e-4f) so folding it into up reproduces Q8_0 FP16 subnormal collapse.
            const quant::Nvfp4ScaleTail tail{2.5e-2f, 2.2e-2f, 1.2e-4f, 0.0f};
            std::memcpy(blob.data() + kTailOff, &tail, quant::Nvfp4ScaleTail::kBytes);

            // Encode gate rows [0, kInter)
            for (int r = 0; r < kInter; ++r) {
                for (int c = 0; c < kHidden; ++c) {
                    tmp_gu[static_cast<std::size_t>(c)] = next_unit(rng) * 0.8f * tail.s_gate;
                }
                auto* dst = reinterpret_cast<quant::Nvfp4Block*>(
                    blob.data() + static_cast<std::size_t>(r) * kGuRowBytes);
                for (std::size_t b = 0; b < kGuRowBlocks; ++b) {
                    quant::encode_nvfp4_block(tmp_gu.data() + b * 64u, dst[b], tail.s_gate);
                }
            }
            // Encode up rows [0, kInter)
            for (int r = 0; r < kInter; ++r) {
                for (int c = 0; c < kHidden; ++c) {
                    tmp_gu[static_cast<std::size_t>(c)] = next_unit(rng) * 0.8f * tail.s_up;
                }
                auto* dst = reinterpret_cast<quant::Nvfp4Block*>(
                    blob.data() + kUpOff + static_cast<std::size_t>(r) * kGuRowBytes);
                for (std::size_t b = 0; b < kGuRowBlocks; ++b) {
                    quant::encode_nvfp4_block(tmp_gu.data() + b * 64u, dst[b], tail.s_up);
                }
            }
            // Encode down rows [0, kHidden)
            for (int r = 0; r < kHidden; ++r) {
                for (int c = 0; c < kInter; ++c) {
                    tmp_dn[static_cast<std::size_t>(c)] = next_unit(rng) * 0.8f * tail.s_down;
                }
                auto* dst = reinterpret_cast<quant::Nvfp4Block*>(
                    blob.data() + kDownOff + static_cast<std::size_t>(r) * kDownRowBytes);
                for (std::size_t b = 0; b < kDownRowBlocks; ++b) {
                    quant::encode_nvfp4_block(tmp_dn.data() + b * 64u, dst[b], tail.s_down);
                }
            }
        }

        for (int l = 0; l < kNumLayers; ++l) {
            LayerWeightFact lf{};
            lf.layer_index = l;
            lf.gate_up_type = static_cast<int>(quant::Type::NVFP4);
            lf.down_type = static_cast<int>(quant::Type::NVFP4);
            lf.gu_row_bytes = static_cast<int>(kGuRowBytes);
            lf.down_row_bytes = static_cast<int>(kDownRowBytes);
            lf.up_off = kUpOff;
            lf.down_off = kDownOff;
            lf.tail_off = kTailOff;
            lf.blob_bytes = kFullBlobBytes;
            lf.scale_layout = quant::Nvfp4ScaleLayout::blob_tail_16b;
            lf.calibration_state = quant::CalibrationState::valid;
            lf.fused_int8_supported = true;
            fx.layer_facts[static_cast<std::size_t>(l)] = lf;
        }
        return fx;
    }

    SyntheticQwen4Nvfp4Fixture with_dropped_tail() const {
        SyntheticQwen4Nvfp4Fixture copy = *this;
        for (auto& lf : copy.layer_facts) {
            lf.tail_off = 0;
            lf.scale_layout = quant::Nvfp4ScaleLayout::inline_block;
        }
        return copy;
    }

    SyntheticQwen4Nvfp4Fixture with_sdown_folded_into_up() const {
        SyntheticQwen4Nvfp4Fixture copy = *this;
        copy.sdown_folded_into_up = true;
        return copy;
    }

    SyntheticQwen4Nvfp4Fixture without_input_scale() const {
        SyntheticQwen4Nvfp4Fixture copy = *this;
        for (auto& lf : copy.layer_facts) {
            lf.calibration_state = quant::CalibrationState::absent;
        }
        return copy;
    }

    SyntheticQwen4Nvfp4Fixture with_invalid_input_scale(float bad_val) const {
        SyntheticQwen4Nvfp4Fixture copy = *this;
        copy.input_scale_gu = bad_val;
        for (auto& lf : copy.layer_facts) {
            lf.calibration_state = (!std::isfinite(bad_val) || bad_val <= 0.0f)
                                       ? quant::CalibrationState::invalid
                                       : quant::CalibrationState::valid;
        }
        return copy;
    }

    SyntheticQwen4Nvfp4Fixture with_sensitive_nvfp4() const {
        SyntheticQwen4Nvfp4Fixture copy = *this;
        copy.layer_facts[0].sensitive_tensor_nvfp4 = true;
        return copy;
    }

    const std::uint8_t* expert_blob(int /*layer*/, int expert_id) const noexcept {
        const std::size_t e = static_cast<std::size_t>(expert_id % kActiveExperts);
        return experts[0][e].blob.data();
    }

    static quant::Nvfp4ScaleTail read_tail(const std::uint8_t* blob) noexcept {
        quant::Nvfp4ScaleTail tail{};
        std::memcpy(&tail, blob + kTailOff, quant::Nvfp4ScaleTail::kBytes);
        return tail;
    }
};

class CpuNvfp4ReferenceExecutor {
public:
    explicit CpuNvfp4ReferenceExecutor(const SyntheticQwen4Nvfp4Fixture& fixture)
        : fx_(fixture) {}

    // Exact FP32 oracle using strata_quant::dequant_row(Type::NVFP4) + outer scale tails.
    void run_expert_fp32_oracle(int layer, int expert_id, const float* x, float* out) const {
        const std::uint8_t* blob = fx_.expert_blob(layer, expert_id);
        const quant::Nvfp4ScaleTail tail = SyntheticQwen4Nvfp4Fixture::read_tail(blob);
        std::vector<float> w_row(SyntheticQwen4Nvfp4Fixture::kHidden);
        std::vector<float> h(SyntheticQwen4Nvfp4Fixture::kInter);

        for (int r = 0; r < SyntheticQwen4Nvfp4Fixture::kInter; ++r) {
            quant::dequant_row(quant::Type::NVFP4,
                               blob + static_cast<std::size_t>(r) * SyntheticQwen4Nvfp4Fixture::kGuRowBytes,
                               w_row.data(), SyntheticQwen4Nvfp4Fixture::kHidden);
            float g = 0.0f;
            for (int c = 0; c < SyntheticQwen4Nvfp4Fixture::kHidden; ++c) {
                g += w_row[static_cast<std::size_t>(c)] * x[c];
            }
            g *= tail.s_gate;

            quant::dequant_row(quant::Type::NVFP4,
                               blob + SyntheticQwen4Nvfp4Fixture::kUpOff +
                                   static_cast<std::size_t>(r) * SyntheticQwen4Nvfp4Fixture::kGuRowBytes,
                               w_row.data(), SyntheticQwen4Nvfp4Fixture::kHidden);
            float u = 0.0f;
            for (int c = 0; c < SyntheticQwen4Nvfp4Fixture::kHidden; ++c) {
                u += w_row[static_cast<std::size_t>(c)] * x[c];
            }
            u *= tail.s_up;
            h[static_cast<std::size_t>(r)] = SyntheticQwen4Nvfp4Fixture::silu(g) * u;
        }

        for (int r = 0; r < SyntheticQwen4Nvfp4Fixture::kHidden; ++r) {
            quant::dequant_row(quant::Type::NVFP4,
                               blob + SyntheticQwen4Nvfp4Fixture::kDownOff +
                                   static_cast<std::size_t>(r) * SyntheticQwen4Nvfp4Fixture::kDownRowBytes,
                               w_row.data(), SyntheticQwen4Nvfp4Fixture::kInter);
            float d = 0.0f;
            for (int c = 0; c < SyntheticQwen4Nvfp4Fixture::kInter; ++c) {
                d += w_row[static_cast<std::size_t>(c)] * h[static_cast<std::size_t>(c)];
            }
            out[r] = d * tail.s_down;
        }
    }

    // Real W4A8 expert evaluation using strata_quant::quantize_q8_0_ref + NVFP4 dot kernel (with dot_ref fallback).
    void run_expert_w4a8(int layer, int expert_id, const float* x, float* out) const {
        const std::uint8_t* blob = fx_.expert_blob(layer, expert_id);
        const quant::Nvfp4ScaleTail tail = SyntheticQwen4Nvfp4Fixture::read_tail(blob);
        constexpr int kH = SyntheticQwen4Nvfp4Fixture::kHidden;
        constexpr int kI = SyntheticQwen4Nvfp4Fixture::kInter;
        const auto* dk = quant::dot_kernel(quant::Type::NVFP4, quant::Arith::Generic);
        const auto dot_one = [dk](int n, float* s, const void* w, const void* a) {
            if (dk && dk->fn) {
                dk->fn(n, s, w, a);
            } else {
                quant::dot_ref(quant::Type::NVFP4, n, s, w, a);
            }
        };
        std::vector<std::uint8_t> x_q8(static_cast<std::size_t>(kH / 32) * static_cast<std::size_t>(quant::kBlockQ8_0));
        std::vector<std::uint8_t> h_q8(static_cast<std::size_t>(kI / 32) * static_cast<std::size_t>(quant::kBlockQ8_0));
        std::vector<float> h(static_cast<std::size_t>(kI));

        quant::quantize_q8_0_ref(x, x_q8.data(), kH);
        for (int r = 0; r < kI; ++r) {
            float g = 0.0f;
            float u = 0.0f;
            dot_one(kH, &g,
                    blob + static_cast<std::size_t>(r) * SyntheticQwen4Nvfp4Fixture::kGuRowBytes,
                    x_q8.data());
            dot_one(kH, &u,
                    blob + SyntheticQwen4Nvfp4Fixture::kUpOff +
                        static_cast<std::size_t>(r) * SyntheticQwen4Nvfp4Fixture::kGuRowBytes,
                    x_q8.data());
            g *= tail.s_gate;
            u *= tail.s_up;
            if (fx_.sdown_folded_into_up) {
                // Reproduces the FP16 subnormal collapse bug warned against in native_expert.hpp.
                u *= tail.s_down;
            }
            h[static_cast<std::size_t>(r)] = SyntheticQwen4Nvfp4Fixture::silu(g) * u;
        }

        quant::quantize_q8_0_ref(h.data(), h_q8.data(), kI);
        for (int r = 0; r < kH; ++r) {
            float d = 0.0f;
            dot_one(kI, &d,
                    blob + SyntheticQwen4Nvfp4Fixture::kDownOff +
                        static_cast<std::size_t>(r) * SyntheticQwen4Nvfp4Fixture::kDownRowBytes,
                    h_q8.data());
            out[r] = fx_.sdown_folded_into_up ? d : (d * tail.s_down);
        }
    }

    // Real calibrated W4A4 expert evaluation using shared nvfp4_math.hpp block math.
    void run_expert_w4a4(int layer, int expert_id, const float* x, float* out,
                         bool use_qat_clamp = true) const {
        const std::uint8_t* blob = fx_.expert_blob(layer, expert_id);
        const quant::Nvfp4ScaleTail tail = SyntheticQwen4Nvfp4Fixture::read_tail(blob);
        constexpr int kH = SyntheticQwen4Nvfp4Fixture::kHidden;
        constexpr int kI = SyntheticQwen4Nvfp4Fixture::kInter;
        constexpr int kGuBlk = static_cast<int>(SyntheticQwen4Nvfp4Fixture::kGuRowBlocks);
        constexpr int kDnBlk = static_cast<int>(SyntheticQwen4Nvfp4Fixture::kDownRowBlocks);

        std::vector<quant::Nvfp4ActBlock> x_act(static_cast<std::size_t>(kGuBlk));
        std::vector<quant::Nvfp4ActBlock> h_act(static_cast<std::size_t>(kDnBlk));
        std::vector<float> h(static_cast<std::size_t>(kI));

        for (int b = 0; b < kGuBlk; ++b) {
            quant::encode_nvfp4_act_block(x + b * 64, x_act[static_cast<std::size_t>(b)],
                                          use_qat_clamp, fx_.input_scale_gu);
        }
        for (int r = 0; r < kI; ++r) {
            const auto* gw = reinterpret_cast<const quant::Nvfp4Block*>(
                blob + static_cast<std::size_t>(r) * SyntheticQwen4Nvfp4Fixture::kGuRowBytes);
            const auto* uw = reinterpret_cast<const quant::Nvfp4Block*>(
                blob + SyntheticQwen4Nvfp4Fixture::kUpOff +
                static_cast<std::size_t>(r) * SyntheticQwen4Nvfp4Fixture::kGuRowBytes);
            const float g = quant::dot_nvfp4_w4a4_row(gw, x_act.data(), kGuBlk, tail.s_gate);
            const float u = quant::dot_nvfp4_w4a4_row(uw, x_act.data(), kGuBlk, tail.s_up);
            h[static_cast<std::size_t>(r)] = SyntheticQwen4Nvfp4Fixture::silu(g) * u;
        }
        for (int b = 0; b < kDnBlk; ++b) {
            quant::encode_nvfp4_act_block(h.data() + b * 64, h_act[static_cast<std::size_t>(b)],
                                          use_qat_clamp, fx_.input_scale_down);
        }
        for (int r = 0; r < kH; ++r) {
            const auto* dw = reinterpret_cast<const quant::Nvfp4Block*>(
                blob + SyntheticQwen4Nvfp4Fixture::kDownOff +
                static_cast<std::size_t>(r) * SyntheticQwen4Nvfp4Fixture::kDownRowBytes);
            out[r] = quant::dot_nvfp4_w4a4_row(dw, h_act.data(), kDnBlk, tail.s_down);
        }
    }

    // Decode window crossing entry point 2 (prepare_decode_window).
    bool run_decode(const CompiledEngine& engine, int layer, int rows,
                    const float* x_rows, const std::int32_t* expert_ids,
                    const float* expert_weights, float* out_rows) const {
        DecodeWindowRequest req{};
        req.rows = rows;
        req.groups_per_layer = 1;
        req.strided = false;
        const DecodeWindowPlan plan = prepare_decode_window(engine, req);
        if (!plan.valid) return false;
        const LayerGroupPlan* lg = plan.at(layer, 0);
        if (lg == nullptr || lg->dispatch.kind != RoutedPathKind::nvfp4_subwarp_m8) return false;

        constexpr int kH = SyntheticQwen4Nvfp4Fixture::kHidden;
        constexpr int kK = SyntheticQwen4Nvfp4Fixture::kTopK;
        std::vector<float> tmp(static_cast<std::size_t>(kH));
        for (int t = 0; t < rows; ++t) {
            float* dst = out_rows + static_cast<std::size_t>(t) * kH;
            std::fill(dst, dst + kH, 0.0f);
            const float* xt = x_rows + static_cast<std::size_t>(t) * kH;
            // Ascending rank_order FP32 combine for deterministic WindowInvariant parity.
            for (int k = 0; k < kK; ++k) {
                const int eid = expert_ids[t * kK + k];
                const float wt = expert_weights[t * kK + k];
                run_expert_w4a8(layer, eid, xt, tmp.data());
                for (int c = 0; c < kH; ++c) {
                    dst[c] += wt * tmp[static_cast<std::size_t>(c)];
                }
            }
        }
        return true;
    }

    PrefillKernelOps make_prefill_ops() {
        PrefillKernelOps ops{};
        ops.user_ctx = this;
        ops.dispatch[static_cast<std::size_t>(PrefillExpertKind::fallback_reference)] = &dispatch_oracle;
        ops.dispatch[static_cast<std::size_t>(PrefillExpertKind::fused_int8)] = &dispatch_w4a8;
        ops.dispatch[static_cast<std::size_t>(PrefillExpertKind::mxfp8_tc)] = &dispatch_w4a8;
        ops.dispatch[static_cast<std::size_t>(PrefillExpertKind::nvfp4_w4a4_tc)] = &dispatch_w4a4;
        return ops;
    }

    // Prefill crossing entry point 3 (bind_prefill_layer).
    bool run_prefill(const CompiledEngine& engine, const PrefillBatchDesc& batch) {
        const PrefillKernelOps ops = make_prefill_ops();
        const PrefillLayerExec exec = bind_prefill_layer(engine, batch.layer_index, ops);
        return exec.run(batch);
    }

    double measure_uncalibrated_outlier_error(int layer, int expert_id, const float* x_with_outlier,
                                              double* out_calibrated_l2, double* out_uncalibrated_l2) const {
        constexpr int kH = SyntheticQwen4Nvfp4Fixture::kHidden;
        std::vector<float> ref(static_cast<std::size_t>(kH));
        std::vector<float> cal(static_cast<std::size_t>(kH));
        std::vector<float> unc(static_cast<std::size_t>(kH));
        run_expert_fp32_oracle(layer, expert_id, x_with_outlier, ref.data());
        run_expert_w4a4(layer, expert_id, x_with_outlier, cal.data(), true);
        run_expert_w4a4(layer, expert_id, x_with_outlier, unc.data(), false);
        const double e_cal = relative_l2(cal.data(), ref.data(), kH);
        const double e_unc = relative_l2(unc.data(), ref.data(), kH);
        if (out_calibrated_l2) *out_calibrated_l2 = e_cal;
        if (out_uncalibrated_l2) *out_uncalibrated_l2 = e_unc;
        return e_unc - e_cal;
    }

    static double relative_l2(const float* a, const float* b, int n) noexcept {
        double num = 0.0;
        double den = 0.0;
        for (int i = 0; i < n; ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    }

    static double cosine_similarity(const float* a, const float* b, int n) noexcept {
        double dot = 0.0;
        double na = 0.0;
        double nb = 0.0;
        for (int i = 0; i < n; ++i) {
            const double va = static_cast<double>(a[i]);
            const double vb = static_cast<double>(b[i]);
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        const double denom = std::sqrt(na) * std::sqrt(nb);
        return (denom > 0.0) ? (dot / denom) : 0.0;
    }

private:
    static bool run_batch_impl(const CpuNvfp4ReferenceExecutor* self, const PrefillLayerPlan& plan,
                               const PrefillBatchDesc& batch, int mode) {
        if (self == nullptr || batch.hidden == nullptr || batch.out == nullptr ||
            batch.expert_ids == nullptr || batch.expert_weights == nullptr ||
            batch.total_tokens <= 0 || batch.top_k <= 0) {
            return false;
        }
        constexpr int kH = SyntheticQwen4Nvfp4Fixture::kHidden;
        std::vector<float> tmp(static_cast<std::size_t>(kH));
        const auto run_range = [&](std::int64_t off, std::int64_t len) {
            for (std::int64_t t = off; t < off + len; ++t) {
                float* dst = batch.out + static_cast<std::size_t>(t) * kH;
                std::fill(dst, dst + kH, 0.0f);
                const float* xt = batch.hidden + static_cast<std::size_t>(t) * kH;
                for (int k = 0; k < batch.top_k; ++k) {
                    const int eid = batch.expert_ids[t * batch.top_k + k];
                    const float wt = batch.expert_weights[t * batch.top_k + k];
                    if (mode == 0) {
                        self->run_expert_fp32_oracle(plan.layer_index, eid, xt, tmp.data());
                    } else if (mode == 1) {
                        self->run_expert_w4a8(plan.layer_index, eid, xt, tmp.data());
                    } else {
                        self->run_expert_w4a4(plan.layer_index, eid, xt, tmp.data(), true);
                    }
                    for (int c = 0; c < kH; ++c) {
                        dst[c] += wt * tmp[static_cast<std::size_t>(c)];
                    }
                }
            }
        };
        if (batch.segments.empty()) {
            run_range(0, batch.total_tokens);
        } else {
            for (const auto& seg : batch.segments) {
                run_range(seg.offset, seg.length);
            }
        }
        return true;
    }

    static bool dispatch_oracle(void* ctx, const PrefillLayerPlan& plan, const PrefillBatchDesc& batch) {
        return run_batch_impl(static_cast<const CpuNvfp4ReferenceExecutor*>(ctx), plan, batch, 0);
    }
    static bool dispatch_w4a8(void* ctx, const PrefillLayerPlan& plan, const PrefillBatchDesc& batch) {
        return run_batch_impl(static_cast<const CpuNvfp4ReferenceExecutor*>(ctx), plan, batch, 1);
    }
    static bool dispatch_w4a4(void* ctx, const PrefillLayerPlan& plan, const PrefillBatchDesc& batch) {
        return run_batch_impl(static_cast<const CpuNvfp4ReferenceExecutor*>(ctx), plan, batch, 2);
    }

    const SyntheticQwen4Nvfp4Fixture& fx_;
};

} // namespace strata::execution
