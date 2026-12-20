#pragma once
// Optional integration header, requires the Block B worktree on the include path.
#include "dflash_engine.hpp"
#include "glimmer/kernels/linear.cuh"
namespace glimmer::draft {
struct LinearAdapter {
    void* scratch;
    size_t bytes;
    // Bind to Ops::linear through a user context containing this adapter.
    // Ops::conv_projection may directly use linear::conv_projection.
    cudaError_t run(const void* matrix,const B* x,B* y,int rows,int n,int k,cudaStream_t st) const {
        linear::Job job{};
        job.w[0]=*static_cast<const linear::Weight*>(matrix);
        job.m=rows;
        job.x=x;
        job.rounded=y;
        if(job.w[0].l.n!=n || job.w[0].l.k!=k)return cudaErrorInvalidValue;
        return linear::launch(job,scratch,bytes,st);
    }
};
}
