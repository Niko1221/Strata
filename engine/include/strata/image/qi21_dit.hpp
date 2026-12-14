// include/strata/image/qi21_dit.hpp - Strata's Qwen-Image-2.1 DiT without ggml (step 4, D4): one denoising step,
// latent + text condition + timestep -> velocity, on CUDA / HIP.
//
// The weights come from the DiT GGUF through our own reader (strata/artifact/gguf_reader.hpp) into one device buffer
// as the file's bytes (Q8_0 / Q4_K / Q6_K ... blocks; q, k and v of a block laid one after the other, so one GEMM
// reads all three); the 1-D norm weights as f32.  Every multiply is dit_gemm (the weight decoded to f16, activations
// to f16, float32 sums); the element-wise steps and the attention are src/image/dit/qi21_kernels.cu.  The text prefix
// (causal within the text, modulation row t = 0) runs once per condition and leaves each block's K / V behind, as the
// native runner in stable-diffusion.cpp does; a step with the same condition reuses it.
//
// Test program only so far (strata-dit-step); nothing in a build or in sd-cli calls it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::image {

struct Qi21Dit;

struct Qi21DitStats {
    double step_ms = 0;          // this call, the stream's events (prefix pass included when it ran)
    double prefix_ms = 0;        // the text prefix pass when it ran in this call, else 0
    bool prefix_ran = false;
    size_t weight_bytes = 0;     // weights on the device (raw blocks + f32 norms)
    size_t work_bytes = 0;       // activations, K / V, the prefix cache, the GEMM's f16 buffers
    size_t peak_bytes = 0;       // weight_bytes + work_bytes at their largest so far
    bool streamed = false;       // the block weights come through the slots (qi21_dit_stream)
    size_t slots = 0;
    size_t blocks_copied = 0;    // this run: blocks copied into the slots, their bytes (the prefetch traffic)
    size_t bytes_copied = 0;
    size_t full_weight_bytes = 0;  // what the file's weights are (resident mode would hold this)
};

// QI21_DIT_F16_RESIDENT: a MEASUREMENT switch for the test program, not a default and not a memory plan (that is D5's,
// and waits for the cards): every 2-D weight decoded once to f16 at open (about 2x the Q8_0 bytes on the device), the
// GEMMs read the f16 weights in place instead of decoding them on every call.  Same f16 values, same GEMMs.
// QI21_DIT_STREAMED / QI21_DIT_RESIDENT force the block weights' mode (unset: QI21_DIT_MODE, else auto: resident on
// cards of 14 GiB and more, streamed below, as the text encoder decides).
enum : int { QI21_DIT_F16_RESIDENT = 1, QI21_DIT_STREAMED = 2, QI21_DIT_RESIDENT = 4 };

// device < 0: the current device.  nullptr on failure (*err says why).
Qi21Dit* qi21_dit_open(const std::string& gguf_path, int device, std::string* err, int flags = 0);

int qi21_dit_in_channels(const Qi21Dit* dit);
int qi21_dit_out_channels(const Qi21Dit* dit);
int qi21_dit_context_dim(const Qi21Dit* dit);

// latent: [in_channels][H][W] f32 (sd.cpp's DiT input, x), cond: [L][context_dim] f32, t: the timestep as sd.cpp
// passes it; velocity: [out_channels][H][W] f32.  "" on success.
std::string qi21_dit_step(Qi21Dit* dit, const float* latent, int W, int H, const float* cond, int L, float t,
                          float* velocity, Qi21DitStats* stats = nullptr);

// CFG: prefix_slot 0/1 keeps the text prefix pass of two conditions (cond and the empty negative) apart
std::string qi21_dit_step_slot(Qi21Dit* dit, const float* latent, int W, int H, const float* cond, int L, float t,
                               float* velocity, Qi21DitStats* stats, int prefix_slot);

std::string qi21_dit_open_report(const Qi21Dit* dit);

void qi21_dit_close(Qi21Dit* dit);

}  // namespace strata::image
