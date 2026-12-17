#include <cuda_runtime.h>
#include <cstdio>
#include <cassert>
#include "strata/kernels/cvec.hpp"
namespace k=strata::kernels;
#define CK(x) do { auto status=(x); if(status!=cudaSuccess){fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(status));return 2;} }while(false)
int main(){
 int count=0; CK(cudaGetDeviceCount(&count)); assert(count>=2 && !k::cvec().loaded());
 std::string err;
 for(int mode:{0,1}){
  CK(cudaSetDevice(0)); assert(k::cvec_upload({1,0,0,0,0,1},{0.5f,0,-1},mode,0,2,2,2,err));
  assert(k::cvec().covers(0)&&!k::cvec().covers(1)&&k::cvec().covers(2)&&!k::cvec().covers(3));
  CK(cudaSetDevice(1)); assert(k::cvec_replicate(err));
  for(bool enabled:{true,false,true}){
   k::cvec_set_enabled(enabled);
   for(int dev:{0,1}){CK(cudaSetDevice(dev));
    for(int t:{1,7})for(int l:{0,2})for(bool pending:{false,true}){
     float *p; CK(cudaMalloc(&p,8*t*sizeof(float))); std::vector<float> h(8*t,2);
     std::fill(h.begin()+6*t,h.end(),0.0f); CK(cudaMemcpy(p,h.data(),8*t*sizeof(float),cudaMemcpyHostToDevice));
     k::cvec_apply(p,l,t,4,p+4*t,2,p+6*t,2,pending,nullptr);
     CK(cudaMemcpy(h.data(),p,4*t*sizeof(float),cudaMemcpyDeviceToHost)); CK(cudaFree(p));
     for(int i=0;i<4*t;++i){float x=pending?4:2; if(enabled&&i%2==l/2)x=mode?x+1:x*(l?2:0.5f);assert(h[i]==x);}
    }
   }
  }
 }
 puts("PASS 2 GPU project/add, FFN pending/materialized, 1/7 tokens, 2 streams, OFF/ON, endpoints and gap");
}
