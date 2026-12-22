// engine/src/universal_gguf/universal_gpu.hpp
// Pure-native CUDA 13.5 Multi-GPU + VRAM/RAM Hybrid Universal GGUF Runner interface.
#pragma once

#include "universal_config.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace strata::universal {

class GpuUniversalRunner {
public:
    GpuUniversalRunner(const GgufModel& model, const ModelConfig& cfg,
                       int64_t max_ctx, const std::vector<int>& gpu_ids);
    ~GpuUniversalRunner();

    GpuUniversalRunner(const GpuUniversalRunner&) = delete;
    GpuUniversalRunner& operator=(const GpuUniversalRunner&) = delete;

    void reset_state();
    void forward_token(int32_t token_id, int64_t pos, std::vector<float>& logits_out);
    std::string summary() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::universal
