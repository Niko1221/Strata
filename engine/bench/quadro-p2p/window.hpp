#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
namespace vm103 {
inline constexpr size_t capacity=16u<<20, reserved=2u<<20;
inline CUdeviceptr address=0;
inline void setup() {
#define REQUIRE_GPU(call) do { auto rc=(call); if(rc!=0){ std::fprintf(stderr,"P2P setup failed: %s returned %d\n",#call,int(rc)); std::exit(1); } }while(0)
    int old=0;
    REQUIRE_GPU(cudaGetDevice(&old));
    REQUIRE_GPU(cudaSetDevice(1));
    REQUIRE_GPU(cudaFree(nullptr));
    REQUIRE_GPU(cudaSetDevice(0));
    REQUIRE_GPU(cudaFree(nullptr));
    CUmemAllocationProp prop{};
    prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location={CU_MEM_LOCATION_TYPE_DEVICE,1};
    CUmemGenericAllocationHandle handle;
    REQUIRE_GPU(cuMemAddressReserve(&address,capacity,0,0,0));
    REQUIRE_GPU(cuMemCreate(&handle,capacity,&prop,0));
    REQUIRE_GPU(cuMemMap(address,capacity,0,handle,0));
    REQUIRE_GPU(cuMemRelease(handle));
    for(int i=1;i>=0;--i){
        CUmemAccessDesc desc{};
        desc.location={CU_MEM_LOCATION_TYPE_DEVICE,i};
        desc.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        REQUIRE_GPU(cuMemSetAccess(address,capacity,&desc,1));
    }
    REQUIRE_GPU(cudaSetDevice(old));
    std::fprintf(stderr,"transfer check: 16 MiB on CUDA1 mapped for CUDA0 and CUDA1\n");
#undef REQUIRE_GPU
}
inline bool copy(void* dst,void* src,size_t bytes,cudaStream_t stream) {
    if(!address)return false;
    void* window=reinterpret_cast<void*>(address+reserved);
    for(size_t off=0;off<bytes;){
        size_t n=bytes-off<capacity-reserved?bytes-off:capacity-reserved;
        if(cudaMemcpyAsync(window,static_cast<char*>(src)+off,n,cudaMemcpyDeviceToDevice,stream)!=cudaSuccess ||
           cudaStreamSynchronize(stream)!=cudaSuccess || cudaSetDevice(1)!=cudaSuccess)return false;
        cudaError_t status=cudaMemcpyAsync(static_cast<char*>(dst)+off,window,n,cudaMemcpyDeviceToDevice,0);
        if(status==cudaSuccess) status=cudaStreamSynchronize(0);
        if(cudaSetDevice(0)!=cudaSuccess || status!=cudaSuccess)return false;
        off+=n;
    }
    return true;
}
}
