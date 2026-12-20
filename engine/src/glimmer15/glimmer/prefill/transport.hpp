#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace glimmer::prefill {
struct Mailbox;
struct Link {
    int rank=0,size=0;
    Mailbox *box[4]{};
};
// Direct peer access is established by the existing decode group first.
// Separate epochs and buffers keep big messages independent of decode.
struct Group {
    Link links[4]{};
    Group()=default;
    Group(const Group&)=delete;
    Group& operator=(const Group&)=delete;
    void init(int devices);
    bool healthy() const;
    ~Group();
};
cudaError_t sum(Link l,const float* in,float* scratch,__nv_bfloat16* branch,int rows,bool bf16,int ctas,cudaStream_t st);
}
