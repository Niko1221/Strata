// CUDA 13.5 / C++20 local calibration. No model throughput is inferred here.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { int rc = int(x); if(rc) { std::fprintf(stderr, "%s: %d\n", #x, rc); std::exit(1); } } while(false)

template<class Op> float median_ms(Op op) {
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    for(int i=0;i<5;i++) op();
    std::array<float,9> ms{};
    for(auto& t:ms) {
        CHECK(cudaEventRecord(a));
        for(int i=0;i<32;i++) op();
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        CHECK(cudaEventElapsedTime(&t,a,b));
        t/=32;
    }
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    std::sort(ms.begin(),ms.end());
    return ms[4];
}

int main() {
    int devices=0;
    CHECK(cudaGetDeviceCount(&devices));
    for(int gpu=0;gpu<devices;gpu++) {
        CHECK(cudaSetDevice(gpu));
        cudaDeviceProp prop{};
        CHECK(cudaGetDeviceProperties(&prop,gpu));
        std::printf("%s sm_%d%d bus=%d bits\n",prop.name,prop.major,prop.minor,prop.memoryBusWidth);
        constexpr size_t bytes=512ull<<20;
        void *a,*b,*c;
        CHECK(cudaMalloc(&a,bytes));
        CHECK(cudaMalloc(&b,bytes));
        CHECK(cudaMalloc(&c,128ull<<20));
        CHECK(cudaMemset(a,1,bytes));
        CHECK(cudaMemset(b,2,bytes));
        float ms=median_ms([&]{ CHECK(cudaMemcpyAsync(b,a,bytes,cudaMemcpyDeviceToDevice)); });
        std::printf("D2D effective GB/s %.2f (read+write)\n",2.*bytes/(1e6*ms));
        cublasHandle_t handle;
        CHECK(cublasCreate(&handle));
        constexpr int m=19968,k=6656;
        for(int n:{128,512,1024}) {
            const int one=1,zero=0;
            float t=median_ms([&]{
                CHECK(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,
                    a,CUDA_R_8I,k,b,CUDA_R_8I,k,&zero,c,CUDA_R_32I,m,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            });
            int value=0;
            CHECK(cudaMemcpy(&value,c,sizeof(int),cudaMemcpyDeviceToHost));
            if(value!=k) return 2;
            std::printf("INT8 %d x %d x %d %.4f ms %.3f TOPS\n",m,n,k,t,2.*m*n*k/(1e9*t));
        }
        CHECK(cublasDestroy(handle));
        CHECK(cudaFree(a)); CHECK(cudaFree(b)); CHECK(cudaFree(c));
    }
}
