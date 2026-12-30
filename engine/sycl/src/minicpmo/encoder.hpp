// MiniCPM-o 5.5 encoders share a pre-LN transformer. Attention has three
// domains: an image, each 2x2 image window, or the available audio chunks.
#pragma once
#include "media.hpp"

namespace strata::minicpmo {

struct Linear {
    int in, out;
    const Half* w;
    const float* b;
};
struct Norm {
    int width;
    const float *w, *b;
    float eps;
};
struct Block {
    Norm attention, mlp;
    Linear qkv, output, up, down;
};
struct Tower {
    std::unique_ptr<Memory> mem;
    bool image;
    int width, intermediate;
    Linear stem{}, conv{}, project{}, project_out{};
    const Half* patch_pos = nullptr;
    const float* audio_pos = nullptr;
    std::vector<Block> layers;
    Block merger{};
    Norm final{}, project_norm{};

    // A null queue walks the same metadata and tensor checks without a device.
    Tower(sycl::queue* q, const std::string& path, bool image);
    void encode(sycl::queue& q, const float* data, int h, int w, float* target) const;
};

// The realtime encoder is session-local. It never borrows state from a
// file-based request or feeds synthesized speech back into the microphone.
class AudioStream {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    AudioStream(sycl::queue&, const std::string& path);
    ~AudioStream();
    void reset();
    void reference(const float* mel, int frames, float* output);
    int append(const float* mel, int frames, float* output);
};

} // namespace strata::minicpmo
