#pragma once
// weight_format.hpp - the weight formats of the model files, for model_ops_sm120.cuh and for loaders that need no kernels.
namespace strata::cuda::sm120_v3 {
enum class WeightFormat : unsigned char { IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q4_0, Q6_K, Q8_0, BF16, F32, MXFP4 };
}  // namespace strata::cuda::sm120_v3
