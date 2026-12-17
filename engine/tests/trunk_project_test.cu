#include "strata/kernels/trunk_project.hpp"
using namespace strata::trunk_project;
int main(int argc, char** argv) {
    Session s;
    if (!s.parse(argc,argv) || !s.load(3,3,true)) return 2;
    if (argc!=1 || !active || s.covers(0) || !s.covers(1) || !s.covers(2) || s.covers(3)) return 3;
    float x[]={3,4,7, 1,0,9};
    float* d=nullptr;
    if (cudaMalloc(&d,sizeof x)!=cudaSuccess || cudaMemcpy(d,x,sizeof x,cudaMemcpyHostToDevice)!=cudaSuccess) return 4;
    if (gpu(0,d,2,nullptr) || !gpu(1,d,2,nullptr) || !gpu(2,d,1,nullptr) || gpu(3,d,1,nullptr)) return 5;
    cpu(1,x); cpu(1,x+3); cpu(2,x);
    float y[6];
    if (cudaMemcpy(y,d,sizeof y,cudaMemcpyDeviceToHost)!=cudaSuccess) return 6;
    cudaFree(d);
    for (int i=0;i<6;++i) if (!(std::abs(y[i]-x[i]) < 1e-5f)) return 7;
    if (std::abs(y[0])+std::abs(y[1])+std::abs(y[2])>1e-5f || std::abs(y[3]-.64f)>1e-5f || y[5]!=9) return 8;
    puts("PASS CPU/CUDA normalized range 2..3, batch 2 + single, outside and MTP untouched");
}
