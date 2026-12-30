// nc_vision_metal.hpp - Native Apple Silicon Metal GPU Pixtral vision encoder for NemoChonk (#12663).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ncx {
struct Pack;
}

namespace ncxv_metal {

struct MetalVisionImpl;

struct MetalVision {
    bool keep_scratch = false;  // false (default): free activation scratch buffers after each encode (0 MiB idle scratch)
    MetalVision();
    ~MetalVision();
    MetalVision(const MetalVision&) = delete;
    MetalVision& operator=(const MetalVision&) = delete;

    // mtl_device: bridged id<MTLDevice> (e.g. (__bridge void*)eng.dev). If nullptr, uses MTLCreateSystemDefaultDevice().
    bool load(void* mtl_device, const ncx::Pack& pk, std::string& err);

    // chw: [3, h, w] normalized RGB float tensor; h, w positive multiples of 28.
    // out_bf16: (h/28)*(w/28) * 3072 bf16 bit patterns (uint16_t).
    // ms[4]: [0] patch+ln_pre, [1] 30 transformer layers, [2] merger+adapter, [3] total (ms).
    bool encode(const float* chw, int h, int w, std::vector<uint16_t>& out_bf16, double ms[4], std::string& err,
                const std::function<bool()>& cancel_fn = {});

    void release_scratch();
    size_t weight_bytes() const;
    size_t scratch_bytes() const;

    std::unique_ptr<MetalVisionImpl> impl_;
};

}  // namespace ncxv_metal
