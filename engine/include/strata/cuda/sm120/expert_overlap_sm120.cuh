#pragma once
// expert_overlap_sm120.cuh — the four models' experts for moe::OverlappedMoe: a layer whose missing experts arrive over PCIe while the resident ones
// compute. Optional: include it only where experts can live in host memory. moe_overlap_sm120.cuh explains the step, the capture and the expert blobs.
//
//   const moe::ExpertShape shape = hy41::expert_shape(WeightFormat::IQ2_XXS, WeightFormat::IQ3_XXS);
//   moe::OverlappedMoe step;  step.init(shape, layers, moe::default_step_config(link, shape));  step.set_tables(stream, resident, host);
//   step.set_bias(bias);                                                                       // device, [layers][experts], before the capture
//   const auto up = hy41::gate_up_product(dev, WeightFormat::IQ2_XXS);  const auto down = hy41::down_product(dev, WeightFormat::IQ3_XXS);
//   step.layer(stream, l, logits, x, out, up, down);                                          // while the stream is being captured
//   step.launch_step(exec, stream);                                                           // once per token, instead of cudaGraphLaunch
//
// The weight kernels are those of model_ops_sm120.cuh with their default configuration, and the codebooks those of register_codebook(). Task 15 timed
// the step with iq_sm120.cuh for Hy4.1 and DeepSeek-V4.1 on two cards. The speed of the other models and formats inside the step has not been measured.
#include "dsv41_sm120.cuh"
#include "hy41_sm120.cuh"
#include "moe_overlap_sm120.cuh"
#include "nemochonk_sm120.cuh"
#include "qwen4_sm120.cuh"

namespace strata::cuda::sm120 {
namespace models {

// A matrix product of the pack as the callable that OverlappedMoe::layer() takes.
// The configuration is chosen once. The Device must outlive the product. status() is not cudaSuccess if the operation does not have the format or its
// codebook was not registered; every call then returns the same error.
template <const Op& op, std::uint32_t kFormats = kAnyFormat>
class ExpertProduct {
  public:
    ExpertProduct(const Device& d, WeightFormat q) : device_(&d), format_(q) {
        if (static_cast<int>(q) < kQuants && (kUse & formats(q)) != 0) plan_ = make_plan<op, ActQ81>(d, q, 1, op.top_k, false, true);
    }
    cudaError_t status() const { return plan_.status; }
    Plan& plan() { return plan_; }  // to change the configuration before the capture
    cudaError_t operator()(const GroupedGemv<ActQ81>& g, cudaStream_t stream, bool pdl) const {
        return plan_.status != cudaSuccess ? plan_.status : run<op, ActQ81, kUse>(*device_, format_, g, stream, pdl, &plan_);
    }

  private:
    static constexpr std::uint32_t kUse = kFormats == kAnyFormat ? op.listed : kFormats;
    const Device* device_;
    WeightFormat format_;
    Plan plan_;
};

// The blob of one expert: gate/up (or w1) at 0, down (or w2) at the next multiple of 16 bytes.
template <const Op& up, const Op& down>
constexpr moe::ExpertShape expert_shape(WeightFormat q_up, WeightFormat q_down, moe::Activation act, float limit, moe::Score score, bool normalize,
                                        float gate_scale = 1.0f, float norm_floor = 6.103515625e-5f, bool norm_additive_eps = false,
                                        bool bias_in_score_space = true) {
    moe::ExpertShape s;
    s.top_k = up.top_k;
    s.experts = up.experts;
    s.n1 = up.N;
    s.k1 = up.K;
    s.n2 = down.N;
    s.k2 = down.K;
    s.bytes1 = (static_cast<std::size_t>(up.N) * row_bytes(q_up, up.K) + 15) & ~static_cast<std::size_t>(15);
    s.offset2 = s.bytes1;
    s.bytes2 = (static_cast<std::size_t>(down.N) * row_bytes(q_down, down.K) + 15) & ~static_cast<std::size_t>(15);
    s.act = act;
    s.act_limit = limit;
    s.score = score;
    s.normalize = normalize;
    s.gate_scale = gate_scale;
    s.norm_floor = norm_floor;
    s.norm_additive_eps = norm_additive_eps;
    s.bias_in_score_space = bias_in_score_space;
    return s;
}

}  // namespace models

// STRATA VERIFIED ROUTER SCALING & NORMALIZATION (Wave 0 patches):
//   Hy4.1:     normalize with fmaxf(sum, 2^-14) * routed_scale (pass GGUF expert_weights_scale)
//   NemoChonk: normalize with (sum > 0 ? routed_scale / sum : 0), default routed_scale = 3.16f
//   DSV41:     normalize with routed_scale / (sum + 1e-20f), default routed_scale = 1.5f
//   Qwen4:     top-8 raw logits -> softmax with fmaxf(sum, 2^-14) * routed_scale (default 1.0f)
namespace hy41 {
constexpr moe::ExpertShape expert_shape(WeightFormat up, WeightFormat down, float routed_scale = 1.0f) {
    return models::expert_shape<ops::moe_routed_gate_up, ops::moe_routed_down>(
        up, down, moe::Activation::kSwiGLU, 10.0f, moe::Score::kSigmoid, true, routed_scale != 0.0f ? routed_scale : 1.0f, 6.103515625e-5f, false);
}
template <std::uint32_t kFormats = models::kAnyFormat>
inline models::ExpertProduct<ops::moe_routed_gate_up, kFormats> gate_up_product(const models::Device& d, WeightFormat q) { return {d, q}; }
template <std::uint32_t kFormats = models::kAnyFormat>
inline models::ExpertProduct<ops::moe_routed_down, kFormats> down_product(const models::Device& d, WeightFormat q) { return {d, q}; }
}  // namespace hy41

namespace nemochonk {
constexpr moe::ExpertShape expert_shape(WeightFormat w1, WeightFormat w2, float routed_scale = kRoutedScale, bool bias_in_score_space = true) {
    return models::expert_shape<ops::moe_routed_w1, ops::moe_routed_w2>(
        w1, w2, moe::Activation::kReLU2, 16.0f, moe::Score::kSigmoid, true, routed_scale, 0.0f, false, bias_in_score_space);
}
template <std::uint32_t kFormats = models::kAnyFormat>
inline models::ExpertProduct<ops::moe_routed_w1, kFormats> w1_product(const models::Device& d, WeightFormat q) { return {d, q}; }
template <std::uint32_t kFormats = models::kAnyFormat>
inline models::ExpertProduct<ops::moe_routed_w2, kFormats> w2_product(const models::Device& d, WeightFormat q) { return {d, q}; }
}  // namespace nemochonk

namespace dsv41 {
constexpr moe::ExpertShape expert_shape(WeightFormat up, WeightFormat down, float routed_scale = kRoutedScale) {
    return models::expert_shape<ops::moe_routed_gate_up, ops::moe_routed_down>(
        up, down, moe::Activation::kSwiGLU, 10.0f, moe::Score::kSqrtSoftplus, true, routed_scale, 1e-20f, true);
}
template <std::uint32_t kFormats = models::kAnyFormat>
inline models::ExpertProduct<ops::moe_routed_gate_up, kFormats> gate_up_product(const models::Device& d, WeightFormat q) { return {d, q}; }
template <std::uint32_t kFormats = models::kAnyFormat>
inline models::ExpertProduct<ops::moe_routed_down, kFormats> down_product(const models::Device& d, WeightFormat q) { return {d, q}; }
}  // namespace dsv41

namespace qwen4 {
constexpr moe::ExpertShape expert_shape(WeightFormat up, WeightFormat down, moe::Score score = moe::Score::kSoftmaxTopK, bool normalize = true,
                                        float routed_scale = 1.0f) {
    return models::expert_shape<ops::moe_routed_gate_up, ops::moe_routed_down>(
        up, down, moe::Activation::kSwiGLU, HUGE_VALF, score, normalize, routed_scale, 6.103515625e-5f, false);
}
template <std::uint32_t kFormats = models::kAnyFormat>
inline models::ExpertProduct<ops::moe_routed_gate_up, kFormats> gate_up_product(const models::Device& d, WeightFormat q) { return {d, q}; }
template <std::uint32_t kFormats = models::kAnyFormat>
inline models::ExpertProduct<ops::moe_routed_down, kFormats> down_product(const models::Device& d, WeightFormat q) { return {d, q}; }
}  // namespace qwen4

}  // namespace strata::cuda::sm120