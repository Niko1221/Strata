// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <span>

namespace ink2::fv51 {

// Evaluate one expert projection in its rotated basis. The caller supplies
// FP32 row scales and the expanded, interleaved 65536-by-4 codebook.
bool project_host(std::span<const unsigned char> packed, std::span<const float> scales,
                  std::span<const float> codebook, std::span<const float> input,
                  std::span<float> output, unsigned rate);

} // namespace ink2::fv51
