// engine/src/universal_gguf/universal_gpu.hpp
// Pure-native CUDA 13.5 Multi-GPU + VRAM/RAM Hybrid Universal GGUF Runner interface.
#pragma once

#include "universal_config.hpp"
#include "universal_ple.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace strata::universal {

class GpuUniversalRunner {
public:
    GpuUniversalRunner(const GgufModel& model, const ModelConfig& cfg,
                       int64_t max_ctx, const std::vector<int>& gpu_ids,
                       bool optimize_glm54 = false);
    ~GpuUniversalRunner();

    GpuUniversalRunner(const GpuUniversalRunner&) = delete;
    GpuUniversalRunner& operator=(const GpuUniversalRunner&) = delete;

    /// Attach the n-gram (PLE/Engram) sidecar; the runner injects its per-layer token
    /// embedding at every configured layer of the forward. Optional; off when not attached.
    void attach_ple(std::shared_ptr<PleSidecar> ple);

    void reset_state();
    void forward_token(int32_t token_id, int64_t pos, std::vector<float>& logits_out,
                       int32_t next_token_hint = -1, bool need_logits = true);
    std::string summary() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::universal
