#pragma once
#include "tp.hpp"
#include "glimmer/kernels/attn_prep.cuh"
namespace glimmer::comm {
// Alternative to SUM -> cast -> norm for a full M16 O/down branch.
// One CTA per row, BF16 transport, ordinary (not ordered CPU) RMS.
struct NormOutput {
    target::B *residual,*out;
    const target::B *post,*pre;
    target::Quant quant;
    bool final;
};
cudaError_t sum_norm(Rank,const float*,NormOutput,cudaStream_t);
}
