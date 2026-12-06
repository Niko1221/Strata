// engine/src/inkling2/vulkan/ink_vk_backend.cpp - InkBackend plugin for Linux
// Vulkan (Apple Silicon asahi first). Phase-1 scaffold: the context comes up,
// device_info/stats are real, init parses the model and reports the runner as
// not yet implemented. Phase 2 lands ink_vk_runner.h (decode kernels) and the
// forward paths. See engine/vulkan/docs/PORT_PLAN.md.
// MIT License - Copyright (c) 2026 Strata contributors
#include "../ink_backend.h"
#include "../ink_vision.h"

#include "../../../vulkan/src/vk_rt.h"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace ink2 {

class VkInkBackend final : public InkBackend {
public:
    const char* backend_name() const noexcept override { return "vulkan"; }

    std::string device_info() const override {
        char b[256];
        std::snprintf(b, sizeof(b), "vulkan:%s%s", cx_.device_name().c_str(),
                      cx_.has_cooperative_matrix() ? " +coopmat" : "");
        return b;
    }

    BackendStats stats() const override {
        BackendStats s{};
        s.vram_total_bytes = cx_.recommended_working_set();
        return s;
    }

    int effective_max_ctx() const override { return 0; }
    int kv_capacity_tokens() const override { return 0; }

    bool init(const InkModelFile& model, const BackendOpts& opts, std::string& err) override {
        (void)model; (void)opts;
        // Phase 1: context is up (constructed above); weight load + runner land
        // with the decode kernel set. Fail honestly until then.
        err = "vulkan backend: Phase-1 scaffold - runner not implemented yet";
        return false;
    }

    bool alloc_slot(int, int, KvDtype, std::string& err) override {
        err = "vulkan backend: not implemented";
        return false;
    }
    void free_slot(int) override {}
    void reset_slot(int) override {}
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override {}

    bool forward_batch(const StepBatch& batch, float* logits_out, TapCapture* taps_out,
                       std::string& err) override {
        (void)batch; (void)logits_out; (void)taps_out;
        err = "vulkan backend: forward not implemented (Phase 2)";
        return false;
    }

    bool selfcheck(std::string& err) override {
        err = "vulkan backend: Phase-1 scaffold";
        return false;
    }

private:
    vk::Context cx_;
};

std::unique_ptr<InkBackend> make_vulkan_backend(const BackendOpts*) {
    return std::make_unique<VkInkBackend>();
}

}  // namespace ink2
