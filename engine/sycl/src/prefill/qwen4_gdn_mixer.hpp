#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace strata::prefill::qwen4_gdn_mixer {

struct Inputs {
    float* state;
    float* history;
    const float* qkv;
    const float* alpha_beta;
    const float* z;
    const float* conv;
    const float* dt;
    const float* rate;
    const float* norm;
    uint16_t* output;
    int tokens;
    int output_stride;
    float eps;
};

#ifdef STRATA_HAS_QWEN4_GDN_C16
bool supports(const sycl::device& device);
bool project_gates(sycl::queue& q, const uint16_t* input, const uint16_t* alpha, const uint16_t* beta,
                   float* output, int rows);
void run(sycl::queue& queue, const Inputs& inputs);
#endif

}  // namespace strata::prefill::qwen4_gdn_mixer
