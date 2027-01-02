#pragma once

namespace strata::kernels {
struct Df2Mat;
#ifdef STRATA_Q4_LITE
// The Qwen4 MLP has 2048 input and 6144 intermediate channels. Prefetch
// sparse panel lines during convolution and SwiGLU for the next XMX read.
void df2_mlp_conv_quant(const float* x, const float* dyn, const float* base, const uint8_t* gate_panel,
                        const uint8_t* up_panel, void* xq, float* xd, void* stream);
void df2_mlp_swiglu_quant(const float* gate, const float* up, const uint8_t* down_panel,
                          void* xq, float* xd, void* stream);
#endif
void df2_q4_panel(const void* tiled, void* panel, int k, int rows, void* stream);
bool df2_q4_panel_gemm(const Df2Mat* mats, const void* const* panels, int n,
                       const void* xq, const float* xd, int k, int columns, void* stream);
}  // namespace strata::kernels
