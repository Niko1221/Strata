#pragma once

namespace strata::kernels {
struct Df2Mat;
void df2_q4_panel(const void* tiled, void* panel, int k, int rows, void* stream);
bool df2_q4_panel_gemm(const Df2Mat* mats, const void* const* panels, int n,
                       const void* xq, const float* xd, int k, int columns, void* stream);
}  // namespace strata::kernels
