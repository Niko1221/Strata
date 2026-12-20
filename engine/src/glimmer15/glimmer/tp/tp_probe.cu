#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
constexpr int N=106496;
__global__ void post(unsigned* dst,unsigned salt,unsigned* flag){
    for(int i=threadIdx.x;i<N;i+=blockDim.x)dst[i]=i^salt;
    __threadfence_system();
    __syncthreads();
    if(!threadIdx.x)asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(flag),"r"(salt):"memory");
}
__global__ void check(unsigned* dst,unsigned salt,unsigned* flag){
    unsigned got;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(got):"l"(flag):"memory");
    if(got!=salt)dst[0]=0;
}
#define TRY(x) do{auto e=(x);if(e){fprintf(stderr,"probe line %d: %s\n",__LINE__,cudaGetErrorString(e));return false;}}while(0)
bool test(int a,int b,unsigned* src,unsigned* dst,unsigned* flag){
    unsigned host[N],salt=0x174000+a*256+b;
    TRY(cudaSetDevice(a));
    TRY(cudaDeviceEnablePeerAccess(b,0));
    for(int mode=0;mode<2;mode++,salt+=65536){
        if(!mode){
            for(int i=0;i<N;i++)host[i]=i^salt;
            TRY(cudaMemcpy(src,host,sizeof(host),cudaMemcpyHostToDevice));
            TRY(cudaMemcpyPeerAsync(dst,b,src,a,sizeof(host)));
        }else post<<<1,256>>>(dst,salt,flag);
        TRY(cudaDeviceSynchronize());
        TRY(cudaSetDevice(b));
        if(mode)check<<<1,1>>>(dst,salt,flag);
        TRY(cudaMemcpy(host,dst,sizeof(host),cudaMemcpyDeviceToHost));
        for(int i=0;i<N;i++)if(host[i]!=(i^salt))return false;
        TRY(cudaSetDevice(a));
    }
    return true;
}
bool run(int n,char** args){
    int ids[4];unsigned* buf[4];unsigned* flag;
    TRY(cudaHostAlloc(&flag,128,cudaHostAllocMapped|cudaHostAllocPortable));
    for(int i=0;i<n;i++){
        ids[i]=atoi(args[i]);TRY(cudaSetDevice(ids[i]));TRY(cudaMalloc(&buf[i],N*4));
    }
    bool ok=true;
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(i!=j){
        bool pass=test(ids[i],ids[j],buf[i],buf[j],flag);
        fprintf(stderr,"probe %d -> %d %s\n",ids[i],ids[j],pass?"OK":"FAIL");
        ok&=pass;
    }
    return ok;
}
int main(int argc,char** argv){return (argc==3||argc==5)&&run(argc-1,argv+1)?0:1;}
