// Verify native MoE combine can consume pinned, mapped host rows directly.
// The reference copies the same rows to device memory before invoking the same kernel.
#include "strata/kernels/native_moe.hpp"
#include "strata/core/geometry.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

#define CK(call) do { cudaError_t e=(call); if(e!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); return 1; } } while(0)

int main() {
    int count_devices=0;
    CK(cudaGetDeviceCount(&count_devices));
    if(count_devices==0) return 77;
    CK(cudaSetDevice(0));
    constexpr int K=int(strata::core::kCompiledGeometry.n_expert_used), N=256;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop,0));
    if(!prop.canMapHostMemory) {
        std::puts("SKIP: device cannot map host memory");
        return 77;
    }
    float *host=nullptr,*mapped=nullptr;
    CK(cudaHostAlloc(&host,size_t(8)*K*N*sizeof(float),cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&mapped,host,0));
    float *parts=nullptr,*hits=nullptr,*weights=nullptr,*shared=nullptr,*out_mapped=nullptr,*out_device=nullptr;
    int *dst=nullptr,*n_dst=nullptr;
    CK(cudaMalloc(&parts,size_t(8)*K*N*sizeof(float)));
    CK(cudaMalloc(&hits,size_t(8)*K*N*sizeof(float)));
    CK(cudaMalloc(&weights,size_t(8)*K*sizeof(float)));
    CK(cudaMalloc(&shared,size_t(8)*N*sizeof(float)));
    CK(cudaMalloc(&out_mapped,size_t(8)*N*sizeof(float)));
    CK(cudaMalloc(&out_device,size_t(8)*N*sizeof(float)));
    CK(cudaMalloc(&dst,size_t(8)*K*sizeof(int)));
    CK(cudaMalloc(&n_dst,sizeof(int)));
    std::vector<float> h_hits(size_t(8)*K*N),h_weights(size_t(8)*K),h_shared(size_t(8)*N);
    std::vector<int> h_dst;
    for(int t=0;t<8;++t) {
        for(int e=0;e<K;++e) {
            h_weights[size_t(t)*K+e]=0.01f*float(e+1)+0.001f*float(t);
            const bool gpu_hit=((e+t)%3)==0;
            if(gpu_hit) h_dst.push_back(t*K+e);
            for(int j=0;j<N;++j) {
                const size_t ix=(size_t(t)*K+e)*N+j;
                host[ix]=0.125f*float((ix%97)+1)-3.0f;
                h_hits[ix]=0.0625f*float((ix%53)+1)-1.0f;
            }
        }
        for(int j=0;j<N;++j) h_shared[size_t(t)*N+j]=0.03125f*float((t+j)%31);
    }
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CK(cudaMemcpyAsync(hits,h_hits.data(),h_hits.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    CK(cudaMemcpyAsync(weights,h_weights.data(),h_weights.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    CK(cudaMemcpyAsync(shared,h_shared.data(),h_shared.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
    CK(cudaMemcpyAsync(dst,h_dst.data(),h_dst.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
    const int nd=int(h_dst.size());
    CK(cudaMemcpyAsync(n_dst,&nd,sizeof(nd),cudaMemcpyHostToDevice,stream));
    std::printf("alignment mapped=%zu parts=%zu hits=%zu shared=%zu out_mapped=%zu out_device=%zu N_mod4=%d max_tokens=%d\n",
        reinterpret_cast<uintptr_t>(mapped)&15u, reinterpret_cast<uintptr_t>(parts)&15u,
        reinterpret_cast<uintptr_t>(hits)&15u, reinterpret_cast<uintptr_t>(shared)&15u,
        reinterpret_cast<uintptr_t>(out_mapped)&15u, reinterpret_cast<uintptr_t>(out_device)&15u,
        N&3, strata::kernels::native_moe_combine_hits_supported(mapped,shared,out_mapped,N,K,8));
    if (!strata::kernels::native_moe_combine_hits_supported(mapped,shared,out_mapped,N,K,8)) {
        std::fprintf(stderr,"compiled geometry does not admit mapped combine: K=%d N=%d\\n",K,N);
        return 3;
    }
    int cases=0;
    for(int tokens : {1,2,4,8}) {
        const size_t part_bytes=size_t(tokens)*K*N*sizeof(float);
        const size_t out_bytes=size_t(tokens)*N*sizeof(float);
        CK(cudaMemcpyAsync(parts,mapped,part_bytes,cudaMemcpyDeviceToDevice,stream));
        try {
            strata::kernels::native_moe_combine_multi_hits_added(
                mapped,hits,dst,n_dst,weights,shared,out_mapped,N,K,tokens,stream);
            strata::kernels::native_moe_combine_multi_hits_added(
                parts,hits,dst,n_dst,weights,shared,out_device,N,K,tokens,stream);
        } catch(const std::exception& e) {
            std::fprintf(stderr,"native combine: %s\n",e.what());
            return 1;
        }
        std::vector<float> a(size_t(tokens)*N),b(size_t(tokens)*N);
        CK(cudaMemcpyAsync(a.data(),out_mapped,out_bytes,cudaMemcpyDeviceToHost,stream));
        CK(cudaMemcpyAsync(b.data(),out_device,out_bytes,cudaMemcpyDeviceToHost,stream));
        CK(cudaStreamSynchronize(stream));
        if(std::memcmp(a.data(),b.data(),out_bytes)!=0) {
            size_t i=0; while(i<a.size() && std::memcmp(&a[i],&b[i],sizeof(float))==0) ++i;
            std::fprintf(stderr,"mapped/device mismatch tokens=%d index=%zu mapped=%.9g device=%.9g\n",
                         tokens,i,i<a.size()?a[i]:0.0f,i<b.size()?b[i]:0.0f);
            return 2;
        }
        std::printf("PASS mapped-host/device parity tokens=%d bytes=%zu\n",tokens,out_bytes);
        ++cases;
    }
    std::printf("PASS: %d pinned-mapped combine parity cases (K=%d N=%d)\n",cases,K,N);
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(n_dst)); CK(cudaFree(dst)); CK(cudaFree(out_device)); CK(cudaFree(out_mapped));
    CK(cudaFree(shared)); CK(cudaFree(weights)); CK(cudaFree(hits)); CK(cudaFree(parts));
    CK(cudaFreeHost(host));
    return 0;
}
