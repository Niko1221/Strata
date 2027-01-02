#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"
#include <sycl/sycl.hpp>

namespace strata::kernels {
struct RopeScaling;
}
namespace strata::prefill::qwen4_qsa {

struct Inputs {
    const float* query;
    const float* query_gate;
    kernels::QsaAttnPools pools;
    const int32_t* ids;
    uint16_t* output;
    int64_t cells, rows, capacity, stride;
    void* scratch;
    size_t bytes;
};

#ifdef STRATA_HAS_QWEN4_QSA_PACKED
bool enabled();
bool prepare_queries(sycl::queue&, const float*, const float*, float*, int64_t rows, int64_t first,
                     float eps, const kernels::RopeScaling&);
bool run(sycl::queue& q, const Inputs& p);
#else
inline bool prepare_queries(sycl::queue&, const float*, const float*, float*, int64_t, int64_t,
                            float, const kernels::RopeScaling&) {
    return false;
}
inline bool run(sycl::queue&, const Inputs&) { return false; }
#endif

} // namespace strata::prefill::qwen4_qsa
