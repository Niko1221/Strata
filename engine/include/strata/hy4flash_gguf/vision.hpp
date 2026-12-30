#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::hy4_flash {

enum class VisionMode : int {
    Auto = 0,   // Universal ALL-GPU Elastic Vision (v0.2.47): GPU on all GPUs (0 MiB idle VRAM), CPU fallback on OOM
    Cpu  = 1,   // Always run SigLIP2 vision encoder on CPU (0 VRAM for weights & ViT)
    Gpu  = 2,   // Always run SigLIP2 vision encoder on GPU
};

struct VisionLendHooks {
    std::function<bool(size_t)> borrow;
    std::function<void()> restore;
};

const char* vision_mode_name(VisionMode m);
bool parse_vision_mode(const char* s, VisionMode& out);
VisionMode resolve_vision_mode(VisionMode requested);

// The KV and causal positions stay sequential. Only the RoPE angles use these
// three device planes, with a constant position offset after the prompt.
struct ImageRope {
    const int32_t* axes = nullptr;
    int length = 0;
    int delta = 0;
};

/// Plan 2 G4: content hash and token span of an encoded image in a prompt, used to verify
/// prefix reuse across multi-turn vision chats without mistaking two same-sized images.
struct ImageSpanHash {
    int start = 0;
    int rows = 0;
    uint64_t hash = 0;
    bool operator==(const ImageSpanHash& o) const noexcept {
        return start == o.start && rows == o.rows && hash == o.hash;
    }
    bool operator!=(const ImageSpanHash& o) const noexcept { return !(*this == o); }
};

struct VisionPrompt {
    virtual ~VisionPrompt() = default;
    ImageRope rope;
    std::vector<uint8_t> image_mask;
    std::vector<ImageSpanHash> image_hashes;
    virtual void embed(float* state, int base, int count, void* stream) = 0;
};

bool probe_vision(const std::string& shard, std::string& error);
std::unique_ptr<VisionPrompt> encode_pictures(const std::string& shard, const std::string& file,
    const std::vector<int32_t>& ids, std::string& error, VisionMode mode = VisionMode::Auto,
    const VisionLendHooks& lend = {}, std::int64_t id_shift = 0);

// Internal CPU SigLIP2 vision encoder entry point (0 VRAM).
struct CpuPictureInput {
    int width = 0;
    int height = 0;
    const unsigned char* rgb = nullptr;
    int rows() const { return (height / 32) * (width / 32 + 1); }
};

bool encode_pictures_cpu(const std::string& shard, const std::vector<CpuPictureInput>& images,
                         std::vector<float>& out_rows, std::string& error);

}  // namespace strata::hy4_flash
