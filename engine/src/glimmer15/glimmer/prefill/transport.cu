#include "transport.hpp"
#include <stdexcept>

namespace glimmer::prefill {
constexpr int CTAS=32,items=512*6656/4;
struct alignas(128) Signal { unsigned epoch; };
struct Mailbox{
    unsigned fault,seq[CTAS];
    Signal signal[4][CTAS];
    uint4 scatter[2][items];
    uint4 gather[2][items/2];
};
void Group::init(int devices){
    for(int i=0;i<devices;i++){
        links[i].rank=i;links[i].size=devices;
        auto& box=links[i].box[i];
        if(cudaSetDevice(i)||cudaMalloc(&box,sizeof(Mailbox))||
           cudaMemset(box,0,offsetof(Mailbox,scatter))||cudaDeviceSynchronize())
            throw std::runtime_error("prefill mailbox allocation");
        for(int j=0;j<devices;j++)links[j].box[i]=box;
    }
}
Group::~Group(){
    for(int i=0;i<4;i++)if(links[i].box[i]){
        cudaSetDevice(i);cudaFree(links[i].box[i]);
    }
}
bool Group::healthy() const{
    for(int i=0;i<links[0].size;i++){
        unsigned fault;
        if(cudaSetDevice(i)||cudaMemcpy(&fault,&links[i].box[i]->fault,4,cudaMemcpyDeviceToHost)||fault)
            return false;
    }
    return true;
}
namespace {
using B=__nv_bfloat16;
__device__ __forceinline__ uint4 pack(float4 lo,float4 hi){
    uint4 a;
    auto p=reinterpret_cast<__nv_bfloat162*>(&a);
    p[0]=__floats2bfloat162_rn(lo.x,lo.y);p[1]=__floats2bfloat162_rn(lo.z,lo.w);
    p[2]=__floats2bfloat162_rn(hi.x,hi.y);p[3]=__floats2bfloat162_rn(hi.z,hi.w);
    return a;
}
// Each CTA owns the same quarter-relative stripe on both partners.
// Ordered CTA stores, a system release to the partner's doorbell and an
// acquire of our local doorbell. Double buffering allows one epoch of
// skew. Epoch e+1 cannot start until the partner completed reads of e-1.
__device__ __forceinline__ bool ready(const Link& l,int stage,int peer,unsigned epoch){
    int b=blockIdx.x;
    auto box=l.box[l.rank];
    __shared__ int bad;
    __syncthreads();
    if(!threadIdx.x){
        bad=0;
        auto dst=&l.box[peer]->signal[stage][b].epoch;
        asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(dst),"r"(epoch):"memory");
        auto src=&box->signal[stage][b].epoch;
        auto start=clock64();
        while(true){
            unsigned value;
            asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(value):"l"(src):"memory");
            if(int(value-epoch)>=0)break;
            if(clock64()-start>3000000000ULL){
                bad=1;atomicExch(&box->fault,1u);break;
            }
        }
    }
    __syncthreads();
    return !bad;
}
template<bool BF,int P>
__global__ void exchange(Link l,const float4* src,float4* tmp,uint4* dest,int n){
    int r=l.rank,b=blockIdx.x,t=threadIdx.x;
    auto me=l.box[r];
    __shared__ unsigned step,failed;
    if(!t){step=++me->seq[b];failed=atomicAdd(&me->fault,0u);}
    __syncthreads();
    if(failed)return;
    int bank=step&1,half=(r&1)*2,own=half+(r>>1);
    int span=n/32;
    int start=b*blockDim.x+t,stride=gridDim.x*blockDim.x;
    // Halving and doubling with one destination per stage on PCIe NODE.
    // Pair reduction order (0+1)+(2+3) matches decode. Preserve the FP32
    // partial until the owning rank's final BF16 branch conversion.
    // TP2 with FP32 input can send half in FP32 and return half of the
    // BF16 branch. This saves 25% on the wire and keeps one rounding.
    constexpr bool halve=P==2&&!BF;
    #pragma unroll
    for(int stage=0;stage<(P==4?4:halve?2:1);stage++){
        int peer=r^((halve||stage==0||stage==3)?1:2);
        int count=halve?2:P==2?4:stage==0||stage==3?2:1;
        int send=halve?(stage?half:2-half):P==2?0:stage==0?2-half:stage==1?(own^1):stage==2?own:half;
        int recv=halve?(stage?2-half:half):P==2?0:stage==0?half:stage==1?own:stage==2?(own^1):2-half;
        bool gather=stage>=2||(halve&&stage==1);
        const float4* x=stage?tmp:src;
        int off=halve?0:stage==1?2*span:stage==3?span:0;
        for(int i=start;i<span;i+=stride){
            #pragma unroll
            for(int j=0;j<count;j++){
                int idx=(send+j)*span+i,z=off+j*span+i;
                auto box=l.box[peer];
                if(gather)box->gather[bank][z]=dest[idx];
                else if(BF)box->scatter[bank][z]=pack(x[2*idx],x[2*idx+1]);
                else{
                    box->scatter[bank][2*z]=((const uint4*)x)[idx*2];
                    box->scatter[bank][2*z+1]=((const uint4*)x)[idx*2+1];
                }
            }
        }
        if(!ready(l,stage,peer,step))return;
        for(int i=start;i<span;i+=stride){
            #pragma unroll
            for(int j=0;j<count;j++){
                int idx=(recv+j)*span+i,z=off+j*span+i;
                if(gather){dest[idx]=me->gather[bank][z];continue;}
                float4 a[2]={x[2*idx],x[2*idx+1]},v[2];
                if constexpr(BF){
                    auto y=me->scatter[bank][z];
                    #pragma unroll
                    for(int k=0;k<8;k++)((float*)v)[k]=float(B(((float*)a)[k]))+float(((B*)&y)[k]);
                }else{
                    float4 y[2]={((float4*)me->scatter[bank])[2*z],((float4*)me->scatter[bank])[2*z+1]};
                    #pragma unroll
                    for(int k=0;k<8;k++)((float*)v)[k]=((float*)a)[k]+((float*)y)[k];
                }
                if(P==2||stage==1)dest[idx]=pack(v[0],v[1]);
                else{tmp[2*idx]=v[0];tmp[2*idx+1]=v[1];}
            }
        }
        __syncthreads();
    }
}
} // namespace
cudaError_t sum(Link l,const float* in,float* scratch,B* branch,int rows,bool bf16,int ctas,cudaStream_t st){
    if((l.size!=2&&l.size!=4)||ctas<1||ctas>CTAS||rows>512||rows<128)return cudaErrorInvalidValue;
    auto x=(const float4*)in;
    auto z=(uint4*)branch;
    int n=rows*6656;
    if(l.size==2){
        if(bf16)exchange<true,2><<<ctas,256,0,st>>>(l,x,(float4*)scratch,z,n);
        else exchange<false,2><<<ctas,256,0,st>>>(l,x,(float4*)scratch,z,n);
    }else{
        if(bf16)exchange<true,4><<<ctas,256,0,st>>>(l,x,(float4*)scratch,z,n);
        else exchange<false,4><<<ctas,256,0,st>>>(l,x,(float4*)scratch,z,n);
    }
    return cudaGetLastError();
}
} // namespace glimmer::prefill
