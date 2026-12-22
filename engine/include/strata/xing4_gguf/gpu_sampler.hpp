// Opt-in device sampler for a single logits row (STRATA_XING4_GPU_SAMPLE=1): the same
// filter order and the same SplitMix64 draw sequence as the host Sampler, but the candidate
// build, the sort and the softmax run on the GPU. A sampled request on a 131k vocabulary
// otherwise costs about 20 ms a token of one host core.
#pragma once

#include "strata/xing4_gguf/sampler.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace strata::xing4_0 {

class GpuSampler {
public:
    GpuSampler();
    ~GpuSampler();
    GpuSampler(const GpuSampler&) = delete;
    GpuSampler& operator=(const GpuSampler&) = delete;

    /// Seed the device RNG. `config.seed == 0` resolves to the same clock-derived value the
    /// host Sampler reports through `Sampler::seed()`: pass that resolved value in.
    void configure(const SamplerConfig& config);

    /// Sample one row of device logits. `history` is every token so far (the repetition
    /// penalty window is the last `repeat_last` of it, as on the host). Returns the chosen
    /// id, or -1 when the row holds a non-finite value.
    std::int32_t pick(const float* device_logits, std::int32_t n_vocab,
                      const std::vector<std::int32_t>& history);

    /// The stream the sampler enqueues on; ordering with the forward pass's own stream.
    void* stream() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::xing4_0
