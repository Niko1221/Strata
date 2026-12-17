#include "strata/kernels/native_flash_attn.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>
using namespace strata::kernels;
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"failure line %d: %s\n",__LINE__,#x); exit(1); } } while(0)
template<class T> T* alloc(int n) {
    T* p; CHECK(cudaMallocManaged(&p,n*sizeof(T))==cudaSuccess); return p;
}
int main(int argc,char** argv) {
    CHECK(argc==2 && cudaSetDevice(atoi(argv[1]))==cudaSuccess);
    cudaStream_t stream; CHECK(cudaStreamCreate(&stream)==cudaSuccess);
    QsaShapes s{}; s.n_head=24; s.n_head_kv=2; s.head_dim=256; s.idx_block=4; s.idx_top_k=256;
    auto q=alloc<float>(6144), out=alloc<float>(6144);
    auto k=alloc<half>(131072), v=alloc<half>(131072), mask=alloc<half>(256);
    auto step=alloc<int>(kStepCount), status=alloc<int>(1);
    for(int i=0;i<6144;i++) q[i]=sinf(i*0.137f);
    double worst=0;
    for(int n : {1,15,16,17,31,32,33,65,255,256,257}) {
        step[kStepPos]=n-1; step[kStepWidth]=step[kStepNKv]=n; step[kStepNBid]=n/4;
        for(int i=0;i<131072;i++) {
            k[i]=__float2half(i/512<n ? cosf(i*.113f) : NAN);
            v[i]=__float2half(i/512<n ? sinf(i*.023f) : NAN);
        }
        for(int i=0;i<256;i++) mask[i]=__float2half(i>=n ? NAN : n>=65 && i<32 ? -INFINITY : i==64 ? 11.f : i*.03f);
        const bool masked=n%2;
        native_flash_attn_short_step(q,(uint16_t*)k,(uint16_t*)v,step,256,256,s,out,status,masked?(uint16_t*)mask:nullptr,stream);
        CHECK(cudaStreamSynchronize(stream)==cudaSuccess);
        if(n>256) { CHECK(*status==1 && std::isnan(out[0])); continue; }
        CHECK(*status==0);
        for(int h=0;h<24;h++) {
            double sum=0, ref[256]={};
            for(int j=0;j<n;j++) {
                int off=(2*j+h/12)*256;
                double dot=masked ? float(mask[j]) : 0;
                for(int d=0;d<256;d++) dot+=double(q[h*256+d])*float(k[off+d])/16;
                double p=exp(dot); sum+=p;
                for(int d=0;d<256;d++) ref[d]+=p*float(v[off+d]);
            }
            for(int d=0;d<256;d++) {
                double err=fabs(out[h*256+d]-ref[d]/sum);
                CHECK(err<0.001); worst=std::max(worst,err);
            }
        }
    }
    printf("device=%s max_abs=%g\n",argv[1],worst);
    CHECK(cudaDeviceReset()==cudaSuccess);
}
