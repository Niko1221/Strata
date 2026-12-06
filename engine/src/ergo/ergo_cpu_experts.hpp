// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_cpu_experts.hpp - Routed MXFP4 experts computed on the CPU straight from host RAM.
// A routed expert is 34 MiB. Uploading the 8 experts of a layer costs more time than computing them on
// the CPU cores when they already sit in host RAM, so the CUDA engine can leave non-resident experts here.
#pragma once

#include <cstdint>

namespace strata::ergo {

// True when the vectorised (AVX-512) MXFP4 kernel is used on this CPU; otherwise a scalar loop runs.
bool ergo_cpu_mxfp4_is_vectorised() noexcept;

// y[rows] = W_mxfp4[rows, cols] * x[cols]   (packed: [rows, cols/2] U8, scales: [rows, cols/32] U8)
void ergo_cpu_mxfp4_gemv(const uint8_t* packed, const uint8_t* scales, const float* x, float* y,
                         int rows, int cols) noexcept;

// One routed expert: out[H] = weight * RMSNorm(down * relu(up * x)^2) * norm_scale   (norm optional).
// `hid` is caller scratch of I floats.
void ergo_cpu_expert_forward(const uint8_t* up_packed, const uint8_t* up_scale,
                             const uint8_t* down_packed, const uint8_t* down_scale,
                             const float* norm_scale, const float* x, int H, int I,
                             float eps, float weight, bool use_norm,
                             float* hid, float* out) noexcept;

// The pieces of ergo_cpu_expert_forward, for callers that split the two projections by rows over threads:
// v = relu(v)^2 in place, and the output norm + routing weight applied to a finished down projection.
void ergo_cpu_relu2(float* v, int n) noexcept;
void ergo_cpu_expert_finish(const float* norm_scale, int H, float eps, float weight, bool use_norm, float* out) noexcept;

}  // namespace strata::ergo
