#include "norm_exchange.hpp"
#include "glimmer/kernels/norm_internal.cuh"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <filesystem>
#include <spawn.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
namespace glimmer::comm {
constexpr int capacity=128*6656, vecs=capacity/4, small=120;
constexpr int bank_size=4*vecs+4*small;
constexpr int panel=16*6656/8,aux=6*panel;
struct alignas(128) Bell {unsigned ready;};
struct Bells {Bell stage[4][32],fan[4],wide[2][32][4],pair[8];};
struct Counters {unsigned seq[4][32],fan,fault,wide[2][32],pair[8];};
bool valid(const std::vector<int>& ids){
    if(ids.size()!=2&&ids.size()!=4)return false;
    for(int d:ids)if(d<0||std::count(ids.begin(),ids.end(),d)!=1)return false;
    return true;
}
bool probe(const std::vector<int>& ids,int timeout_ms){
    if(!valid(ids)||getenv("GLIMMER_FORCE_HOST"))return false;
    std::error_code ec;
    auto exe=std::filesystem::read_symlink("/proc/self/exe",ec);
    if(ec)return false;
    std::string a[5]={(exe.parent_path()/"tp_probe").string()};
    char* argv[6]={a[0].data()};
    for(int r=0;r<int(ids.size());r++){a[r+1]=std::to_string(ids[r]);argv[r+1]=a[r+1].data();}
    pid_t p;
    if(posix_spawn(&p,argv[0],nullptr,nullptr,argv,environ))return false;
    auto until=std::chrono::steady_clock::now()+std::chrono::milliseconds(timeout_ms);
    while(std::chrono::steady_clock::now()<until){
        int status=0;
        auto rc=waitpid(p,&status,WNOHANG);
        if(rc==p)return WIFEXITED(status)&&WEXITSTATUS(status)==0;
        if(rc<0&&errno!=EINTR)return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    kill(p,SIGKILL);
    for(int i=0;i<50&&waitpid(p,nullptr,WNOHANG)==0;i++)usleep(2000);
    return false;
}
bool Group::init(const std::vector<int>& ids,bool ok){
    if(count||!valid(ids))return false;
    count=ids.size();peer=ok;
    for(int i=0;i<count;i++){
        dev[i]=ids[i];
        if(cudaSetDevice(dev[i]))return false;
        if(peer)for(int j:ids)if(j!=dev[i]){
            auto e=cudaDeviceEnablePeerAccess(j,0);
            if(e==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();
            else if(e){cudaGetLastError();peer=false;break;}
        }
    }
    for(int i=0;i<count;i++){
        auto& l=ranks[i];l.id=i;l.size=count;
        if(cudaSetDevice(dev[i])||cudaMalloc(&l.counter,sizeof(Counters))||
           cudaMemset(l.counter,0,sizeof(Counters))||cudaDeviceSynchronize())return false;
        auto flags=cudaHostAllocPortable|cudaHostAllocMapped;
        if(peer){
            if(cudaMalloc(&l.bell[i],sizeof(Bells))||
               cudaMemset(l.bell[i],0,sizeof(Bells))||cudaDeviceSynchronize())return false;
        }else{
            if(cudaHostAlloc(&l.bell[i],sizeof(Bells),flags))return false;
            *l.bell[i]=Bells{};
        }
        size_t bytes=(2*bank_size+2*aux)*sizeof(uint4);
        if(peer?cudaMalloc(&l.data[i],bytes):cudaHostAlloc(&l.data[i],bytes,flags))return false;
        for(int j=0;j<count;j++){ranks[j].bell[i]=l.bell[i];ranks[j].data[i]=l.data[i];}
    }
    return true;
}
Group::~Group(){
    for(int i=0;i<count;i++){
        auto& l=ranks[i];cudaSetDevice(dev[i]);
        if(l.counter)cudaFree(l.counter);
        if(l.bell[i]){if(peer)cudaFree(l.bell[i]);else cudaFreeHost(l.bell[i]);}
        if(l.data[i]){if(peer)cudaFree(l.data[i]);else cudaFreeHost(l.data[i]);}
    }
}
bool Group::healthy()const{
    for(int i=0;i<count;i++){
        unsigned f;
        if(cudaSetDevice(dev[i])||cudaMemcpy(&f,&ranks[i].counter->fault,4,cudaMemcpyDeviceToHost)||f)return false;
    }
    return count>0;
}
__device__ void signal(unsigned* p,unsigned v){
    asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(p),"r"(v):"memory");
}
__device__ bool await(unsigned* p,unsigned v,Counters* c){
    auto start=clock64();
    while(true){
        unsigned x;
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(x):"l"(p):"memory");
        if(int(x-v)>=0)return true;
        if(clock64()-start>2000000000ULL){atomicExch(&c->fault,1u);return false;}
    }
}
// Two alternating banks. Before posting epoch e, this CTA received
// e-1 from the same peer. That peer could only post e-1 after finishing
// its reads of e-2 on the same stream. No separate remote ACK is needed.
// Keep stage and CTA indices stable within each graph, including RSAG.
__device__ __forceinline__ uint4 pack8(const float* x){
    uint4 w;
    #pragma unroll
    for(int j=0;j<2;j++){
        float4 v=reinterpret_cast<const float4*>(x)[j];
        auto a=reinterpret_cast<__nv_bfloat162*>(&w);
        a[2*j]=__floats2bfloat162_rn(v.x,v.y);
        a[2*j+1]=__floats2bfloat162_rn(v.z,v.w);
    }
    return w;
}
__device__ __forceinline__ void quant_block(const float* x,float* local,uint4* send,int n,int i){
    float4 v=((const float4*)x)[i];
    float mx=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    for(int d=16;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d));
    half scale=__float2half_rn(fmaxf(mx*(1.f/127),0x1p-24f));
    if(!(i%32))((half*)((char*)send+n))[i/32]=scale;
    unsigned code=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int q=min(127,max(-127,__float2int_rn(__fdiv_rn(((float*)&v)[j],float(scale)))));
        code|=unsigned(q&255)<<(8*j);
        ((float*)&v)[j]=q*float(scale);
    }
    ((unsigned*)send)[i]=code;
    ((float4*)local)[i]=v;
}
template<bool Int8>
__global__ void butterfly(const __grid_constant__ Rank l,const float* src,float* dst,int n){
    int r=l.id,b=blockIdx.x,t=threadIdx.x;
    __shared__ unsigned epoch,bad;
    for(int h=0;h<l.size/2;h++){
        int peer=r^(1<<h);
        if(!t){
            epoch=++l.counter->seq[h][b];
            bad=atomicAdd(&l.counter->fault,0u);
        }
        __syncthreads();if(bad)return;
        int bank=(epoch&1)*bank_size+h*vecs+b*(vecs/gridDim.x);
        auto send=l.data[peer]+bank,recv=l.data[r]+bank;
        constexpr int unit=Int8?128:8;
        int units=n/unit,base=unit*(units*b/gridDim.x);
        int count=unit*(units*(b+1)/gridDim.x)-base;
        const float* x=(h?dst:src)+base;
        float* out=dst+base;
        int start=t,stride=blockDim.x;
        for(int i=start;i<count/(Int8?4:8);i+=stride){
            if constexpr(Int8)quant_block(x,out,send,count,i);
            else send[i]=pack8(x+8*i);
        }
        // CTA barrier orders all stores before the leader's system release.
        __syncthreads();
        if(!t){
            signal(&l.bell[peer]->stage[h][b].ready,epoch);
            bad=!await(&l.bell[r]->stage[h][b].ready,epoch,l.counter);
        }
        __syncthreads();if(bad)return;
        for(int i=start;i<count/(Int8?4:8);i+=stride){
            if constexpr(Int8){
                unsigned code=((unsigned*)recv)[i];
                float scale=float(((half*)((char*)recv+count))[i/32]);
                float4 v=((float4*)out)[i];
                #pragma unroll
                for(int j=0;j<4;j++)((float*)&v)[j]+=((signed char*)&code)[j]*scale;
                ((float4*)out)[i]=v;
            }else{
                uint4 mine=pack8(x+8*i),other=recv[i];
                #pragma unroll
                for(int j=0;j<2;j++){
                    float4 v;
                    #pragma unroll
                    for(int k=0;k<2;k++){
                        float2 a=__bfloat1622float2(((const __nv_bfloat162*)&mine)[2*j+k]);
                        float2 b2=__bfloat1622float2(((const __nv_bfloat162*)&other)[2*j+k]);
                        ((float2*)&v)[k]=make_float2(a.x+b2.x,a.y+b2.y);
                    }
                    ((float4*)out)[2*i+j]=v;
                }
            }
        }
        __syncthreads();
    }
}
// Keep the BF16 wire image of each partial in registers. The second
// hop consumes the rounded pair sum directly, without a DRAM round trip.
__device__ __forceinline__ uint4 add_wire(uint4 a,uint4 b){
    uint4 v;
    #pragma unroll
    for(int j=0;j<4;j++){
        auto u=((__nv_bfloat162*)&a)[j],w=((__nv_bfloat162*)&b)[j];
        ((__nv_bfloat162*)&v)[j]=__hadd2(u,w);
    }
    return v;
}
__device__ __forceinline__ void store_sum(float* y,uint4 a,uint4 b){
    #pragma unroll
    for(int j=0;j<2;j++){
        float4 v;
        #pragma unroll
        for(int k=0;k<2;k++){
            auto u=__bfloat1622float2(((__nv_bfloat162*)&a)[2*j+k]);
            auto w=__bfloat1622float2(((__nv_bfloat162*)&b)[2*j+k]);
            ((float2*)&v)[k]=make_float2(u.x+w.x,u.y+w.y);
        }
        ((float4*)y)[j]=v;
    }
}
__device__ __forceinline__ void finish_norm(NormOutput o,const target::B* branch){
    using target::B;
    int lane=threadIdx.x,row=blockIdx.x*6656;
    B a[13];
    float sum=0;
    #pragma unroll
    for(int j=0;j<13;j++){
        a[j]=branch[lane+512*j];
        sum+=float(a[j])*float(a[j]);
    }
    float inv=1.f/sqrtf(target::reduce<false>(sum)/6656+1e-8f);
    sum=0;
    #pragma unroll
    for(int j=0;j<13;j++){
        int c=lane+512*j;
        B y=B(float(a[j])*inv*float(B(float(o.post[c])+1.f)));
        a[j]=B(float(o.residual[row+c])+float(y));
        o.residual[row+c]=a[j];
        sum+=float(a[j])*float(a[j]);
    }
    inv=1.f/sqrtf(target::reduce<false>(sum)/6656+1e-5f);
    #pragma unroll
    for(int j=0;j<13;j++){
        int c=lane+512*j;
        a[j]=B(float(a[j])*inv*float(B(float(o.pre[c])+(o.final?0.f:1.f))));
    }
    target::emit(a,6656,o.out,o.quant);
}
template<int N,bool Norm=false>
__global__ void relay(const __grid_constant__ Rank l,const float* src,float* dst,int words,NormOutput o={}){
    __shared__ uint4 branch[Norm?832:1];
    int r=l.id,b=blockIdx.x,t=threadIdx.x;
    int start=words*b/gridDim.x,count=words*(b+1)/gridDim.x-start;
    __shared__ unsigned epoch,bad;
    uint4 a[N];
    #pragma unroll
    for(int j=0;j<N;j++){
        int i=t+j*blockDim.x;
        if(i<count)a[j]=pack8(src+8*(start+i));
    }
    for(int h=0;h<l.size/2;h++){
        if(!t){epoch=++l.counter->seq[h][b];bad=atomicAdd(&l.counter->fault,0u);}
        __syncthreads();if(bad)return;
        int peer=r^(1<<h),offset=(epoch&1)*bank_size+h*vecs+b*(vecs/gridDim.x);
        #pragma unroll
        for(int j=0;j<N;j++){
            int i=t+j*blockDim.x;
            if(i<count)l.data[peer][offset+i]=a[j];
        }
        __syncthreads();
        if(!t){
            signal(&l.bell[peer]->stage[h][b].ready,epoch);
            bad=!await(&l.bell[r]->stage[h][b].ready,epoch,l.counter);
        }
        __syncthreads();if(bad)return;
        #pragma unroll
        for(int j=0;j<N;j++){
            int i=t+j*blockDim.x;
            if(i<count){
                uint4 v=l.data[r][offset+i];
                if(h==0&&l.size==4)a[j]=add_wire(a[j],v);
                else if constexpr(Norm)branch[i]=add_wire(a[j],v);
                else store_sum(dst+8*(start+i),a[j],v);
            }
        }
        __syncthreads();
    }
    if constexpr(Norm)finish_norm(o,(const target::B*)branch);
}
cudaError_t sum_norm(Rank l,const float* x,NormOutput o,cudaStream_t st){
    if(!x||!o.residual||!o.pre||!o.post||((uintptr_t)x&15))return cudaErrorInvalidValue;
    relay<2,true><<<16,512,0,st>>>(l,x,nullptr,panel,o);
    return cudaGetLastError();
}
// Separate epochs and storage for paired draft gathers. All calls on
// one stream. Do not alias the shard and full destination.
__global__ void gather(const __grid_constant__ Rank l,const __nv_bfloat16* src,
                       __nv_bfloat16* dst,int cols,int words){
    int r=l.id,b=blockIdx.x,t=threadIdx.x;
    __shared__ unsigned epoch,bad;
    if(!t){epoch=++l.counter->pair[b];bad=atomicAdd(&l.counter->fault,0u);}
    __syncthreads();if(bad)return;
    int off=2*bank_size+(epoch&1)*aux+5*panel;
    for(int i=t+b*blockDim.x;i<words;i+=gridDim.x*blockDim.x){
        uint4 x=((const uint4*)src)[i];
        l.data[r^1][off+i]=x;
        ((uint4*)dst)[i+(i/cols+r)*cols]=x;
    }
    __syncthreads();
    if(!t){
        signal(&l.bell[r^1]->pair[b].ready,epoch);
        bad=!await(&l.bell[r]->pair[b].ready,epoch,l.counter);
    }
    __syncthreads();if(bad)return;
    for(int i=t+b*blockDim.x;i<words;i+=gridDim.x*blockDim.x)
        ((uint4*)dst)[i+(i/cols+(r^1))*cols]=l.data[r][off+i];
}
cudaError_t gather_pair(Rank l,const __nv_bfloat16* x,__nv_bfloat16* y,int rows,int width,cudaStream_t st){
    if(l.size!=2||rows<1||rows>16||width<=0||width>6656||width%8||x==y)return cudaErrorInvalidValue;
    gather<<<8,256,0,st>>>(l,x,y,width/8,rows*width/8);
    return cudaGetLastError();
}
__device__ __forceinline__ bool exchange_flags(const Rank& l,int h,int b,unsigned epoch,unsigned* bad){
    int t=threadIdx.x;
    __syncthreads();
    int peer=t/32;
    bool send=!(t%32)&&peer<4&&peer!=l.id;
    if(send)signal(&l.bell[peer]->wide[h][b][l.id].ready,epoch);
    __syncthreads();
    if(send&&!await(&l.bell[l.id]->wide[h][b][peer].ready,epoch,l.counter))
        atomicExch(bad,1u);
    __syncthreads();
    return !*bad;
}
// Direct posts all three copies; scatter sends only the owned quarters.
// Scatter all-gathers FP32 to preserve the exact two-round BF16 tree.
template<bool Scatter>
__global__ void wide(const __grid_constant__ Rank l,const float* x,float* y,int words){
    int b=blockIdx.x,r=l.id,t=threadIdx.x,q=words/4;
    int size=Scatter?q:words,lo=size*b/gridDim.x,hi=size*(b+1)/gridDim.x;
    __shared__ unsigned epoch,bad;
    if(!t){epoch=++l.counter->wide[0][b];bad=atomicAdd(&l.counter->fault,0u);}
    __syncthreads();if(bad)return;
    int off=2*bank_size+(epoch&1)*aux;
    #pragma unroll 1
    for(int mask=1;mask<4;mask++){
        int j=mask^r;
        for(int i=lo+t;i<hi;i+=blockDim.x)
            l.data[j][off+r*size+i]=pack8(x+8*(i+(Scatter?j*q:0)));
    }
    if(!exchange_flags(l,0,b,epoch,&bad))return;
    for(int i=lo+t;i<hi;i+=blockDim.x){
        int index=i+(Scatter?r*q:0);
        uint4 a[4];
        #pragma unroll
        for(int j=0;j<4;j++)a[j]=j==r?pack8(x+8*index):l.data[r][off+j*size+i];
        alignas(16) float v[8];
        store_sum(v,add_wire(a[0],a[1]),add_wire(a[2],a[3]));
        #pragma unroll
        for(int k=0;k<2;k++){
            float4 z=((float4*)v)[k];
            ((float4*)y)[2*index+k]=z;
            if constexpr(Scatter){
                #pragma unroll
                for(int j=0;j<4;j++)if(j!=r)
                    ((float4*)(l.data[j]+off+panel))[2*index+k]=z;
            }
        }
    }
    if constexpr(Scatter){
        __syncthreads();
        if(!t)epoch=++l.counter->wide[1][b];
        __syncthreads();
        if(!exchange_flags(l,1,b,epoch,&bad))return;
        for(int i=lo+t;i<hi;i+=blockDim.x)
            for(int j=0;j<4;j++)if(j!=r){
                int z=2*(q*j+i);
                ((uint4*)y)[z]=l.data[r][off+panel+z];
                ((uint4*)y)[z+1]=l.data[r][off+panel+z+1];
            }
    }
}
cudaError_t sum16(Rank l,const float* x,float* y,int n,Algorithm a,int blocks,int threads,cudaStream_t st){
    if(n<32||n%32||n>panel*8||blocks<1||blocks>32||(threads!=128&&threads!=256)||
       ((uintptr_t(x)|uintptr_t(y))&15))return cudaErrorInvalidValue;
    if(a==Algorithm::Butterfly){
        int loops=(n/8+blocks*threads-1)/(blocks*threads);
        if(loops<=2)relay<2><<<blocks,threads,0,st>>>(l,x,y,n/8);
        else if(loops<=4)relay<4><<<blocks,threads,0,st>>>(l,x,y,n/8);
        else if(loops<=8)relay<8><<<blocks,threads,0,st>>>(l,x,y,n/8);
        else butterfly<false><<<blocks,threads,0,st>>>(l,x,y,n);
    }else if(l.size!=4)return cudaErrorInvalidValue;
    else if(a==Algorithm::Scatter)wide<true><<<blocks,threads,0,st>>>(l,x,y,n/8);
    else wide<false><<<blocks,threads,0,st>>>(l,x,y,n/8);
    return cudaGetLastError();
}
// Keep quarter-relative stripes unchanged across all stages. No CTA ever
// consumes another CTA's partial sum. Stage peers are fixed even when
// alternating butterfly (1,2) and recursive halving/doubling (1,2,2,1).
template<class T>
__global__ void exchange(const __grid_constant__ Rank l,const float* src,float* dst,int n,bool rsag){
    constexpr int width=16/sizeof(T);
    int r=l.id,b=blockIdx.x,t=threadIdx.x;
    int quarter=n/(4*width),chunk=quarter/gridDim.x;
    __shared__ unsigned epoch,bad;
    for(int h=0;h<(rsag?4:l.size/2);h++){
        int mask=(h==0||h==3)?1:2,peer=r^mask;
        auto& mine=l.bell[r]->stage[h][b];
        auto& remote=l.bell[peer]->stage[h][b];
        if(!t){
            epoch=++l.counter->seq[h][b];
            bad=atomicAdd(&l.counter->fault,0u);
        }
        __syncthreads();if(bad)return;
        int bank=(epoch&1)*bank_size+h*vecs+b*(vecs/gridDim.x);
        int half=(r&1)*2,own=half+(r>>1);
        int size=rsag?(mask==1?2:1):4;
        int send=rsag?(h==0?2-half:h==1?(own^1):h==2?own:half):0;
        int recv=rsag?(h==0?half:h==1?own:h==2?(own^1):2-half):0;
        const float* x=h?dst:src;
        for(int u=t;u<size*chunk;u+=blockDim.x){
            int i=(u/chunk)*quarter+b*chunk+(u%chunk);
            uint4 word;
            T* a=reinterpret_cast<T*>(&word);
            #pragma unroll
            for(int j=0;j<width;j++)a[j]=T(x[(send*quarter+i)*width+j]);
            l.data[peer][bank+u]=word;
        }
        __threadfence_system();__syncthreads();
        if(!t){signal(&remote.ready,epoch);bad=!await(&mine.ready,epoch,l.counter);}
        __syncthreads();if(bad)return;
        for(int u=t;u<size*chunk;u+=blockDim.x){
            int i=(u/chunk)*quarter+b*chunk+(u%chunk);
            uint4 word=l.data[r][bank+u];
            T* a=reinterpret_cast<T*>(&word);
            #pragma unroll
            for(int j=0;j<width;j++){
                int idx=(recv*quarter+i)*width+j;
                float other=float(a[j]);
                if(h>=2)dst[idx]=other;
                else{
                    float local=float(T(x[idx]));
                    float val=(r&mask)?other+local:local+other;
                    dst[idx]=(rsag&&h==1)?float(T(val)):val;
                }
            }
        }
        __syncthreads();

    }
}
cudaError_t sum(Rank l,const float* src,float* dst,int n,Wire wire,bool rsag,int blocks,int threads,cudaStream_t st){
    if(n<=0||n>capacity||n%32||blocks<1||blocks>32||
       (threads!=128&&threads!=256))return cudaErrorInvalidValue;
    rsag=rsag&&l.size==4;
    bool aligned=((uintptr_t(src)|uintptr_t(dst))&15)==0;
    if(wire==Wire::INT8){
        if(rsag||n%128||!aligned)return cudaErrorInvalidValue;
        butterfly<true><<<blocks,threads,0,st>>>(l,src,dst,n);
        return cudaGetLastError();
    }
    if(wire==Wire::BF16&&!rsag&&aligned){
        static const bool fused=getenv("GLIMMER_RELAY")&&atoi(getenv("GLIMMER_RELAY"));
        if(fused&&n<=panel*8)return sum16(l,src,dst,n,Algorithm::Butterfly,blocks,threads,st);
        butterfly<false><<<blocks,threads,0,st>>>(l,src,dst,n);
        return cudaGetLastError();
    }
    if((blocks&(blocks-1))||n%((wire==Wire::FP32?16:32)*blocks))return cudaErrorInvalidValue;
    if(wire==Wire::FP32)exchange<float><<<blocks,threads,0,st>>>(l,src,dst,n,rsag);
    else if(wire==Wire::BF16)exchange<__nv_bfloat16><<<blocks,threads,0,st>>>(l,src,dst,n,rsag);
    else exchange<__half><<<blocks,threads,0,st>>>(l,src,dst,n,rsag);
    return cudaGetLastError();
}
// One posted fanout stage for small messages. Load all lists locally before
// writing the output, so callers may use the input buffer in-place.
template<int Rows,int Top>
__global__ void fanout(const __grid_constant__ Rank l,const uint4* src,uint4* dst){
    constexpr int words=Top?Rows*Top/2:Rows/4;
    __shared__ uint4 lists[4][words];
    __shared__ unsigned epoch,bad;
    int r=l.id,t=threadIdx.x;
    if(!t){
        bad=atomicAdd(&l.counter->fault,0u);
        epoch=++l.counter->fan;

    }
    __syncthreads();if(bad)return;
    int base=(epoch&1)*bank_size+4*vecs;
    if(t<words){
        uint4 v=src[t];lists[r][t]=v;
        for(int p=0;p<l.size;p++)if(p!=r)l.data[p][base+r*small+t]=v;
        __threadfence_system();
    }
    __syncthreads();
    if(t<l.size&&t!=r){
        signal(&l.bell[t]->fan[r].ready,epoch);
        if(!await(&l.bell[r]->fan[t].ready,epoch,l.counter))atomicExch(&bad,1u);
    }
    __syncthreads();if(bad)return;
    if(t<words)for(int p=0;p<l.size;p++)if(p!=r)lists[p][t]=l.data[r][base+p*small+t];
    __syncthreads();
    if(t<Rows){
        if constexpr(!Top){
            float x=-INFINITY;
            for(int p=0;p<l.size;p++)x=fmaxf(x,reinterpret_cast<float*>(lists[p])[t]);
            reinterpret_cast<float*>(dst)[t]=x;
        }else{
            unsigned cursors=0;
            for(int j=0;j<Top;j++){
                Candidate best{-INFINITY,INT_MAX};
                int winner=0;
                for(int p=0;p<l.size;p++){
                    int i=(cursors>>(p*8))&255;
                    auto a=reinterpret_cast<Candidate*>(lists[p])[t*Top+i];
                    if(a.score>best.score||(a.score==best.score&&a.id<best.id)){best=a;winner=p;}
                }
                cursors+=1u<<(winner*8);
                reinterpret_cast<Candidate*>(dst)[t*Top+j]=best;
            }
        }
    }
}
void amax(Rank l,const float* x,float* y,cudaStream_t st,int rows){
    if(rows==128)fanout<128,0><<<1,128,0,st>>>(l,(const uint4*)x,(uint4*)y);
    else if(rows==64)fanout<64,0><<<1,64,0,st>>>(l,(const uint4*)x,(uint4*)y);
    else fanout<16,0><<<1,32,0,st>>>(l,(const uint4*)x,(uint4*)y);
}
void merge(Rank l,const Candidate* x,Candidate* y,bool draft,cudaStream_t st){
    if(draft)fanout<15,16><<<1,128,0,st>>>(l,(const uint4*)x,(uint4*)y);
    else fanout<16,1><<<1,32,0,st>>>(l,(const uint4*)x,(uint4*)y);
}
}
