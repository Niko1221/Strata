#include "graph.cuh"
#include "transport.cuh"
#include "glimmer/weights/layout.hpp"
namespace glimmer::draft {
#include "glimmer/draft/conv.cuh"
}
namespace glimmer::tp {
template __global__ void butterfly<float,false>(Link,const float*,float*,int);
template __global__ void butterfly<__nv_bfloat16,false>(Link,const float*,float*,int);
template __global__ void butterfly<float,false,true>(Link,const float*,float*,int);
template __global__ void butterfly<float,true>(Link,const float*,float*,int);
}
namespace glimmer {
cudaError_t graph_compile_test(Graph& g,cudaStream_t s,void* out){
    return g.capture(s,[out](cudaStream_t st){return cudaMemsetAsync(out,0,16,st);});
}
}
