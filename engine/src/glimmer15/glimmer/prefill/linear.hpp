#pragma once
#include "glimmer/kernels/linear.cuh"
#include <memory>

namespace glimmer::prefill {
enum class Method { Exact, LtBF16, LtHalf, LtHalfFloat, Blocks };
class Linear {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit Linear(Method, int tile=128);
    ~Linear();
    // M=256 or 512, native row- and column-parallel projections only.
    cudaError_t run(const linear::Job&,void*,size_t,cudaStream_t,bool draft=false);
};
}
