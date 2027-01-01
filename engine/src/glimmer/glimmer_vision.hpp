#pragma once
// engine/src/glimmer/glimmer_vision.hpp - Native CPU/RAM & optional GPU vision encoder for Muse-Glimmer 1.5 mmproj GGUF
// Supports F32, F16, BF16, Q8_0, Q4_1, Q4_K (and host-dequant fallback for all 25 GGUF formats).

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::glimmer {

struct VisionImageResult {
    int n_tokens = 0;   // number of projected image tokens after 2x2 spatial merge
    int nx = 0;         // grid width after merge
    int ny = 0;         // grid height after merge
    int proj_dim = 0;   // output width (6656 for Muse-Glimmer-1.5-30B)
    std::vector<float> emb; // [n_tokens, proj_dim] row-major, after perception_emb_norm
};

// Opt-in cuBLAS BF16 ViT execution mode (default: Off).
// Stream2Slot keeps ~148 MiB transient layer buffers per encode call (0 MiB idle).
// Resident holds BF16 weights persistently in GlimmerVision::Impl until release_gpu_cache(),
// mode change, reload, or destruction.
enum class VisionGpuMode : int {
    Off = 0,
    Stream2Slot = 1,
    Resident = 2,
};

struct VisionTrace {
    int grid = 0;
    int grid_w = 0;
    int grid_h = 0;
    int n_patches = 0;
    int n_embd = 0;
    int n_layers = 0;
    int mid_layer = 0;
    int final_layer = 0;
    std::vector<float> patch_out;  // [n_patches, n_embd] after patch + pos_embd + pre_ln
    std::vector<float> layer0_out; // [n_patches, n_embd] after layer 0
    std::vector<float> mid_out;    // [n_patches, n_embd] after layer n_layers / 2
    std::vector<float> final_out;  // [n_patches, n_embd] after last layer + post_ln
    std::vector<float> merged_out; // [n_tokens, merge * merge * n_embd] after pixel-shuffle
    std::vector<float> proj_out;   // [n_tokens, proj_dim] final projector output (after perception_emb_norm)
};

namespace vision_detail {

struct TensorView {
    const std::uint8_t* data = nullptr;
    int type = 0;
    int n_in = 0;
    int n_out = 0;
    std::size_t row_bytes = 0;
};

struct LayerView {
    const float* ln1_w = nullptr;
    const float* ln1_b = nullptr;
    const float* ln2_w = nullptr;
    const float* ln2_b = nullptr;
    TensorView q_w;
    const float* q_b = nullptr;
    TensorView k_w;
    const float* k_b = nullptr;
    TensorView v_w;
    const float* v_b = nullptr;
    TensorView out_w;
    const float* out_b = nullptr;
    TensorView ffn_up_w;
    const float* ffn_up_b = nullptr;
    TensorView ffn_down_w;
    const float* ffn_down_b = nullptr;
};

struct ModelView {
    int n_embd = 0;
    int n_ff = 0;
    int n_layers = 0;
    int n_head = 0;
    int merge_size = 0;
    int proj_dim = 0;
    float eps = 1e-5f;
    const float* pre_ln_w = nullptr;
    const float* pre_ln_b = nullptr;
    const float* post_ln_w = nullptr;
    const float* post_ln_b = nullptr;
    TensorView mm0;
    TensorView mm1;
    TensorView mm2;
    const LayerView* layers = nullptr;
};

struct GpuResult {
    std::vector<float> layer0_out;
    std::vector<float> mid_out;
    std::vector<float> final_out;
    std::vector<float> merged_out;
    std::vector<float> proj_out;
};

struct CudaVisionState;
struct CudaVisionStateDeleter {
    void operator()(CudaVisionState* p) const noexcept;
};
using CudaVisionStatePtr = std::unique_ptr<CudaVisionState, CudaVisionStateDeleter>;

bool cuda_vision_available() noexcept;
bool cuda_vision_encode(const ModelView& model, const float* patch_plus_pos_f32, int grid_w, int grid_h,
                        VisionGpuMode mode, bool capture_trace,
                        CudaVisionStatePtr& state, GpuResult& out, std::string& err,
                        int device = -1,
                        const std::function<bool()>* should_cancel = nullptr);

} // namespace vision_detail

class GlimmerVision {
public:
    GlimmerVision();
    ~GlimmerVision();

    bool load(const std::string& mmproj_gguf, std::string& err);
    void set_use_gpu(bool enable);
    bool use_gpu() const { return use_gpu_; }
    void set_gpu_device(int device) { gpu_device_ = device; }
    int gpu_device() const { return gpu_device_; }
    void set_gpu_mode(VisionGpuMode mode);
    void set_gpu_options(bool enabled, bool resident = false);
    void set_gpu_auto_resident(bool allow_resident) { auto_resident_ = allow_resident; }
    void set_cpu_thread_cap_pct(int pct) { cpu_thread_cap_pct_ = pct; }
    VisionGpuMode gpu_mode() const { return gpu_mode_; }
    bool gpu_enabled() const { return gpu_mode_ != VisionGpuMode::Off; }
    bool gpu_resident() const { return gpu_mode_ == VisionGpuMode::Resident; }
    size_t estimated_resident_bytes() const noexcept;
    void release_gpu_cache();
    bool loaded() const { return loaded_; }
    int proj_dim() const { return proj_dim_; }
    int image_size() const { return image_size_; }
    int patch_size() const { return patch_size_; }
    int merge_size() const { return merge_size_; }

    // Encode an in-memory PNG/JPEG/BMP byte buffer into [n_tokens, proj_dim] float32 embeddings.
    bool encode_image_bytes(const uint8_t* bytes, size_t n_bytes, VisionImageResult& out, std::string& err,
                            const std::function<bool()>& should_cancel = nullptr) const;

    // Encode in-memory image bytes with optional per-stage trace capture (never alters arithmetic).
    bool encode_image_bytes_traced(const uint8_t* bytes, size_t n_bytes, VisionImageResult& out,
                                   VisionTrace* trace, std::string& err,
                                   const std::function<bool()>& should_cancel = nullptr) const;

    // Encode a PNG/JPEG/BMP image file into [n_tokens, proj_dim] float32 embeddings.
    // Optional `should_cancel` callback is polled periodically; if it returns true, encoding
    // aborts cleanly with err="cancelled" and returns false.
    bool encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err,
                           const std::function<bool()>& should_cancel = nullptr) const;

    // Encode with optional per-stage trace capture (never alters arithmetic).
    bool encode_image_file_traced(const std::string& image_path, VisionImageResult& out,
                                  VisionTrace* trace, std::string& err,
                                  const std::function<bool()>& should_cancel = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    bool use_gpu_ = false;
    bool gpu_opt_explicit_ = false;
    bool auto_resident_ = false;
    int gpu_device_ = 0;
    int cpu_thread_cap_pct_ = 70;
    VisionGpuMode gpu_mode_ = VisionGpuMode::Off;
    int proj_dim_ = 0;
    int image_size_ = 896;
    int patch_size_ = 14;
    int merge_size_ = 2;
};

} // namespace strata::glimmer
