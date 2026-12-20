#include "linear.hpp"
#include <algorithm>
#include <map>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef GLIMMER_USE_LT
#include <cublasLt.h>
#endif
namespace glimmer::prefill {
using namespace glimmer::linear;
namespace {
using U=unsigned;
using B=bf;
#define D __device__ __forceinline__
D float2 affine(Params v){
    return {__half2float(__ushort_as_half(v.scale)),__half2float(__ushort_as_half(v.offset))};
}
D float correct(int j,int a,float2 b){
    return __fmul_rn(b.x,__fadd_rn(float(j),__fmul_rn(float(a),b.y)));
}
D float silu(float g,float u,bool single){
    float t=B(g);
    return single?(t*(1.f/(1.f+expf(-t))))*float(B(u)):float(B(t/(1.f+expf(-t))))*float(B(u));
}
D void cp(U* dst,const void* src){
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(U(__cvta_generic_to_shared(dst))),"l"(src):"memory");
}
D uint4 load(const U* ptr){
    uint4 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      :"=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"r"(U(__cvta_generic_to_shared(ptr))));
    return x;
}
D void mma(int *y,uint4 a,U q){
    U b0=__byte_perm(q,q>>4,0x5140)&0x0f0f0f0f;
    U b1=__byte_perm(q,q>>4,0x7362)&0x0f0f0f0f;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(y[0]),"+r"(y[1]),"+r"(y[2]),"+r"(y[3])
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
D void mma(float* y,uint4 a,U low,U high){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(y[0]),"+f"(y[1]),"+f"(y[2]),"+f"(y[3])
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(low),"r"(high));
}
struct Work {
    Weight w,u;
    const B* x;
    A8 a;
    B* y;
    float* out;
    float* temp;
    const int* halves;
    int split,m;
    bool quarters,single;
    Weight v{},gate{};
};
D void store(const Work& p,int row,int n,float x) {
    int z=row*p.w.l.n+n;
    if(p.out)p.out[z]=x;
    if(p.y)p.y[z]=B(x);
}
__global__ void halves(A8 a,int k,int* out){
    int row=blockIdx.x,w=threadIdx.x/32,t=threadIdx.x%32;
    if(w>=k/4992)return;
    int pos=row*k+(w/2)*9984+19*256+(w%2)*128;
    int s=__dp4a(((const int*)(a.a+pos))[t],0x01010101,0);
    s=__reduce_add_sync(~0u,s);
    if(!t)out[4*row+w]=s;
}
template<bool Int> __global__ void finish(Work p){
    int row=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=p.w.l.n)return;
    int stride=p.w.l.n*p.m;
    auto a=p.temp+row*p.w.l.n+i;
    float scale=Int?float(p.a.scale[row]):1.f;
    float z=0;
    if(Int&&p.quarters){
        z=__fadd_rn(__fmul_rn(a[0],scale),__fmul_rn(a[stride],scale));
        if(p.split==4)z=__fadd_rn(z,__fadd_rn(__fmul_rn(a[2*stride],scale),__fmul_rn(a[3*stride],scale)));
    }else{
        for(int t=0;t<p.split;t++)z=__fadd_rn(z,a[t*stride]);
        z*=scale;
    }
    store(p,row,i,z);
}
template<int R,int N,bool Int> struct Stage{
    alignas(16) U a[R][16];
    alignas(16) U b[N/8][Int?64:32];
};
D int sw(int r,int v){return 4*r+(v^((r/2)&3));}
template<int R,int N,bool Pair,bool Int>
D void prefetch(Stage<R,N,Int>& s,const Work& p,int pos,int mblock,int nblock){
    constexpr int nt=R*N/32;
    int tid=threadIdx.x;
    #pragma unroll
    for(int i=tid;i<4*R;i+=nt){
        int row=i/4,v=i%4;
        int idx=(mblock*R+row)*p.w.l.k+pos;
        const void* src=Int?(const void*)(p.a.a+idx+16*v):(const void*)(p.x+idx+8*v);
        cp(&s.a[0][0]+4*sw(row,v),src);
    }
    constexpr int vec=Int?16:8;
    #pragma unroll
    for(int i=tid;i<N/8*vec;i+=nt){
        int tile=i/vec,col=nblock*(Pair?N/16:N/8)+(Pair?tile/2:tile);
        auto w=Pair&&(tile%2)?p.u:p.w;
        cp(s.b[tile]+4*(i%vec),w.codes+size_t(col)*p.w.l.k*4+pos*4+16*(i%vec));
    }
}
D U pack_bf(U q,float2 p){
    float x=__fmul_rn(__fadd_rn(__uint_as_float(0x4b000000u|(q&15))-8388608.f,p.y),p.x);
    float y=__fmul_rn(__fadd_rn(__uint_as_float(0x4b000000u|((q>>4)&15))-8388608.f,p.y),p.x);
    U z;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(z):"f"(y),"f"(x));
    return z;
}
// 32x32 output per warp. The A tile is permuted once in shared memory,
// the B tile follows the N8/K32 disk permutation. Keep the original
// split tree, including the two distinct sums at every cut group.
template<int R,int N,bool Pair,bool Int,bool Join=false,bool Quad=false,int Stages=4>
__global__ void gemm(Work p){
    __shared__ Stage<R,N,Int> s[Stages];
    int lane=threadIdx.x%32,r=lane/4,t=lane%4,warp=threadIdx.x/32;
    int mblock=blockIdx.x,nblock=blockIdx.z;
    if constexpr(Quad){
        // One grid for Q/K/V/gate. The tiny K and V projections alone
        // cannot fill the machine, especially on a TP shard.
        int q=p.w.l.n/N,k=p.u.l.n/N;
        int off=0;
        if(nblock>=q+2*k){off=q+2*k;p.w=p.gate;}
        else if(nblock>=q+k){off=q+k;p.w=p.v;}
        else if(nblock>=q){off=q;p.w=p.u;}
        nblock-=off;
        p.temp+=off*N*p.m*p.split;
    }
    int base=nblock*(Pair?N/16:N/8),wr=(warp/(N/32))*32,wn=(warp%(N/32))*4;
    int m0=mblock*R+wr+r;
    int k=p.w.l.k,phase=p.w.l.phase,G=(k+phase+255)/256;
    float total[2][4][4]={},left[2][4][4]={};
    #pragma unroll 1
    for(int part=Join?0:int(blockIdx.y);part<(Join?p.split:int(blockIdx.y)+1);++part){
        int first=Pair?0:int(G*part/p.split),last=Pair?G:int(G*(part+1)/p.split);
        if(Pair)phase=0;
        int lo=max(0,first*256-phase),hi=min(k,last*256-phase);
        if(Int&&!Pair&&p.quarters){
            lo=part*(k/p.split); hi=lo+k/p.split;
            first=lo/256;last=(hi+255)/256;
        }
        constexpr int Depth=Int?64:32;
        constexpr int Steps=4;
        if(!Int){first=lo/128;last=hi/128;}
        float acc[2][4][4]={};
        int start=Int?first*256-phase:lo;
        #pragma unroll
        for(int j=0;j<2;j++){
            if(start>=lo)prefetch<R,N,Pair,Int>(s[j],p,start+j*Depth,mblock,nblock);
            asm volatile("cp.async.commit_group;":::"memory");
        }
        for(int g=first;g<last;g++){
            using T=typename std::conditional<Int,int,float>::type;
            T z[2][4][4]={};
            float2 param[4];
            if constexpr(!Int){
                #pragma unroll
                for(int j=0;j<4;++j){
                    int tile=base+wn+j,group=(g*128+phase)/256;
                    param[j]=affine(p.w.meta[(tile*G+group)*8+r]);
                }
            }
            #pragma unroll
            for(int step=0;step<Steps;step++){
                int pos=g*4*Depth+step*Depth-(Int?phase:0);
                if(pos+2*Depth<hi)prefetch<R,N,Pair,Int>(s[(step+2)%Stages],p,pos+2*Depth,mblock,nblock);
                asm volatile("cp.async.commit_group; cp.async.wait_group 2;":::"memory");
                __syncthreads();
                if(Int&&!Pair&&(pos<lo||pos>=hi))continue;
                auto& buf=s[step];
                #pragma unroll
                for(int b=0;b<2;b++){
                    auto fragment=[&](int row){
                        if constexpr(Int)return load(&buf.a[0][0]+4*sw(row+lane%16,2*b+lane/16));
                        int v=2*b+t/2;
                        auto a0=((const uint2*)(&buf.a[0][0]+4*sw(row+r,v)))[t%2];
                        auto a1=((const uint2*)(&buf.a[0][0]+4*sw(row+r+8,v)))[t%2];
                        return make_uint4(a0.x,a1.x,a0.y,a1.y);
                    };
                    auto a=fragment(wr),c=fragment(wr+16);
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        if constexpr(Int){
                            U q=buf.b[wn+j][b*32+lane];
                            mma(z[0][j],a,q);mma(z[1][j],c,q);
                        }else{
                            U q=buf.b[wn+j][lane]>>(b*16);
                            U x=pack_bf(q,param[j]),y=pack_bf(q>>8,param[j]);
                            mma(z[0][j],a,x,y);mma(z[1][j],c,x,y);
                        }
                    }
                }
            }
            #pragma unroll
            for(int j=0;j<4;j++){
                int n=base+(Pair?(wn+j)/2:wn+j);
                float2 a,b;
                if constexpr(Int){
                    auto src=(Pair&&(j&1)?p.u:p.w).meta+(n*G+g)*8+2*t;
                    a=affine(src[0]);b=affine(src[1]);
                }
                #pragma unroll
                for(int h=0;h<2;h++){
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        int row=m0+16*h+8*(i/2);
                        float x;
                        if constexpr(Int){
                            int sum=(!Pair&&p.quarters&&k>=9984&&g==19+int(part/2)*39)?
                                      p.halves[row*4+part]:p.a.sums[row*G+g];
                            x=correct(z[h][j][i],sum,i%2?b:a);
                        }else x=z[h][j][i];
                        acc[h][j][i]=__fadd_rn(acc[h][j][i],x);
                    }
                }
            }
        }
        if constexpr(Join){
            #pragma unroll
            for(int h=0;h<2;h++)
                #pragma unroll
                for(int i=0;i<4;i++){
                    int row=m0+16*h+8*(i/2);
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        float v=acc[h][j][i];
                        if(Int&&p.quarters){
                            v=__fmul_rn(v,float(p.a.scale[row]));
                            if(part%2)total[h][j][i]=__fadd_rn(total[h][j][i],__fadd_rn(left[h][j][i],v));
                            else left[h][j][i]=v;
                        }else total[h][j][i]=__fadd_rn(total[h][j][i],v);
                    }
                }
            __syncthreads();
        }else{
            #pragma unroll
            for(int h=0;h<2;h++)
                #pragma unroll
                for(int i=0;i<4;i++)
                    #pragma unroll
                    for(int j=0;j<4;j++)total[h][j][i]=acc[h][j][i];
        }
    }
    #pragma unroll
    for(int h=0;h<2;h++)
        #pragma unroll
        for(int i=0;i<4;i++){
            int row=m0+16*h+8*(i/2);
            float scale=Int&&!(Join&&p.quarters)?float(p.a.scale[row]):1.f;
            #pragma unroll
            for(int j=0;j<4;j+=Pair?2:1){
                int col=(base+(Pair?(wn+j)/2:wn+j))*8+2*t+i%2;
                float v=total[h][j][i];
                if(!Join&&!Pair&&p.split>1)p.temp[(blockIdx.y*p.m+row)*p.w.l.n+col]=v;
                else if constexpr(Pair)store(p,row,col,silu(v*scale,total[h][j+1][i]*scale,p.single));
                else store(p,row,col,v*scale);
            }
        }
}

cudaError_t blocks(const Job& j,void* scratch,size_t bytes,cudaStream_t st){
    for(int r=0;r<j.m;r+=128){
        Job b=j;b.m=128;
        int k=j.w[0].l.k,n=0;
        for(int i=0;i<j.count;i++){
            int w=j.w[i].l.n;
            n+=w;
            if(b.direct[i])b.direct[i]+=r*w;
        }
        if(j.swiglu)n/=2;
        if(b.x)b.x+=r*k;
        if(b.a.a){
            b.a.a+=r*k;b.a.sums+=r*j.w[0].l.groups();b.a.scale+=r;
        }
        if(b.out)b.out+=r*n;
        if(b.rounded)b.rounded+=r*n;
        auto err=launch(b,scratch,bytes,st);
        if(err)return err;
    }
    return cudaSuccess;
}
template<int R,int N,bool Int>
void exact(Work p,bool pair,cudaStream_t st){
    dim3 grid(p.m/R,p.split,p.w.l.n/(pair?N/2:N));
    constexpr int threads=R*N/32;
    if constexpr(Int){
        if(pair)gemm<R,N,true,true><<<grid,threads,0,st>>>(p);
        else gemm<R,N,false,true><<<grid,threads,0,st>>>(p);
    }else gemm<R,N,false,false><<<grid,threads,0,st>>>(p);
    if(p.split>1)finish<Int><<<dim3((p.w.l.n+255)/256,p.m),256,0,st>>>(p);
}
#ifdef GLIMMER_USE_LT
// The Lt controls intentionally change rounding. Include every conversion
// in timing, including the 160 MiB reusable dense-weight slab.
template<class T> __global__ void dequant(Weight w,T* dst,int first){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int n=i/(w.l.k/8),k=(i%(w.l.k/8))*8;
    float2 p=affine(w.meta[w.l.param(n+first,k)]);
    auto src=w.codes+w.l.code(n+first,k);
    unsigned q=*(const unsigned short*)src|unsigned(*(const unsigned short*)(src+4))<<16;
    union Vec{uint4 v;unsigned short u[8];}z;
    #pragma unroll
    for(int t=0;t<8;t++){
        T x=T(__fmul_rn(p.x,__fadd_rn(float((q>>(4*t))&15),p.y)));
        z.u[t]=*(unsigned short*)&x;
    }
    ((uint4*)dst)[i]=z.v;
}
template<class T> __global__ void convert(Work p,T* x){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    x[i]=p.a.a?T(float(p.a.a[i])):T(float(p.x[i]));
}
template<class T> __global__ void epilogue(Work p,T* z,bool pair){
    int i=blockIdx.x*blockDim.x+threadIdx.x,m=i/p.w.l.n;
    float a=p.a.a?float(p.a.scale[m]):1.f;
    float x=float(z[i])*a;
    store(p,m,i%p.w.l.n,pair?silu(x,float(z[p.m*p.w.l.n+i])*a,p.single):x);
}
void ok(cublasStatus_t e){
    if(e)throw std::runtime_error("Lt status "+std::to_string(int(e)));
}
struct Plan {
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t a{},b{},c{};
    cublasLtMatmulHeuristicResult_t hit{};
    ~Plan(){if(desc)cublasLtMatmulDescDestroy(desc);if(a)cublasLtMatrixLayoutDestroy(a);
            if(b)cublasLtMatrixLayoutDestroy(b);if(c)cublasLtMatrixLayoutDestroy(c);}
};
struct Lt {
    cublasLtHandle_t handle{};
    void *x{},*w{},*work{},*y{};
    static constexpr size_t ws=16<<20,slab=160<<20;
    std::map<std::array<int,4>,Plan> plans;
    Lt(){
        ok(cublasLtCreate(&handle));
        if(cudaMalloc(&x,512*33280*2)||cudaMalloc(&w,slab)||cudaMalloc(&work,ws)||cudaMalloc(&y,512*19968*8))
            throw std::runtime_error("prefill Lt allocation");
    }
    ~Lt(){cudaFree(x);cudaFree(w);cudaFree(y);cudaFree(work);cublasLtDestroy(handle);}
    template<class T,class Z>
    void run(Work p,bool pair,cudaStream_t st){
        int n=p.w.l.n,m=p.m,k=p.w.l.k,cols=slab/(2*k)/128*128;
        convert<<<m*k/256,256,0,st>>>(p,(T*)x);
        for(int i=0;i<=int(pair);i++)for(int offset=0;offset<n;offset+=cols){
            int part=std::min(cols,n-offset);
            dequant<<<part*k/2048,256,0,st>>>(i?p.u:p.w,(T*)w,offset);
            auto& plan=plans[{m,n,k,part}];
            constexpr bool low=sizeof(Z)==2;
            if(!plan.desc){
                auto t=std::is_same<T,B>::value ? CUDA_R_16BF:CUDA_R_16F;
                auto out=low?CUDA_R_16F:CUDA_R_32F;
                ok(cublasLtMatmulDescCreate(&plan.desc,low?CUBLAS_COMPUTE_16F:CUBLAS_COMPUTE_32F,out));
                auto op=CUBLAS_OP_T;
                ok(cublasLtMatmulDescSetAttribute(plan.desc,CUBLASLT_MATMUL_DESC_TRANSA,&op,sizeof(op)));
                ok(cublasLtMatrixLayoutCreate(&plan.a,t,k,part,k));
                ok(cublasLtMatrixLayoutCreate(&plan.b,t,k,m,k));
                ok(cublasLtMatrixLayoutCreate(&plan.c,out,part,m,n));
                cublasLtMatmulPreference_t pref;
                ok(cublasLtMatmulPreferenceCreate(&pref));
                ok(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws)));
                int count=0;
                ok(cublasLtMatmulAlgoGetHeuristic(handle,plan.desc,plan.a,plan.b,plan.c,plan.c,pref,1,&plan.hit,&count));
                cublasLtMatmulPreferenceDestroy(pref);
                if(!count)throw std::runtime_error("no Lt matmul algorithm");
            }
            Z one=Z(1.f),zero=Z(0.f);
            auto c=(Z*)y+i*m*n+offset;
            ok(cublasLtMatmul(handle,plan.desc,&one,w,plan.a,x,plan.b,&zero,c,plan.c,c,plan.c,
                              &plan.hit.algo,work,ws,st));
        }
        epilogue<<<m*n/256,256,0,st>>>(p,(Z*)y,pair);
    }
};
#endif
} // namespace
struct Linear::Impl{
    Method method;
    int tile;
#ifdef GLIMMER_USE_LT
    std::unique_ptr<Lt> lt;
#endif
    Impl(Method m,int t):method(m),tile(t){
        if(m!=Method::Blocks&&m!=Method::Exact){
#ifdef GLIMMER_USE_LT
            lt=std::make_unique<Lt>();
#else
            throw std::runtime_error("configure GLIMMER_LT_ROOT to enable Lt comparison");
#endif
        }
    }
};
Linear::Linear(Method m,int t):impl(std::make_unique<Impl>(m,t)){}
Linear::~Linear()=default;
cudaError_t Linear::run(const Job& j,void* scratch,size_t bytes,cudaStream_t st,bool draft){
    if(j.m!=256&&j.m!=512)return cudaErrorInvalidValue;
    Method method=draft?Method::Exact:impl->method;
    if(method==Method::Blocks||(j.count>1&&!j.direct[0]&&(!j.swiglu||!j.a.a||j.split!=1))||
       (j.a.a&&j.split>1&&!j.compact))return blocks(j,scratch,bytes,st);
    if(j.quarters&&j.w[0].l.k>=9984)
        halves<<<j.m,128,0,st>>>(j.a,j.w[0].l.k,j.half_sums);
    if(method==Method::Exact&&j.count==4&&j.direct[0]&&j.a.a&&j.split==4&&impl->tile!=128){
        int width=2*(j.w[0].l.n+j.w[1].l.n);
        if(size_t(width)*j.split*j.m*sizeof(float)>bytes)return cudaErrorInvalidValue;
        Work p{j.w[0],j.w[1],nullptr,j.a,nullptr,nullptr,(float*)scratch,nullptr,j.split,j.m,false,false,j.w[2],j.w[3]};
        gemm<64,64,false,true,false,true><<<dim3(j.m/64,j.split,width/64),128,0,st>>>(p);
        for(int i=0;i<4;i++){
            p.w=j.w[i];p.y=j.direct[i];
            finish<true><<<dim3((p.w.l.n+255)/256,p.m),256,0,st>>>(p);
            p.temp+=p.w.l.n*p.m*p.split;
        }
        return cudaGetLastError();
    }
    for(int i=0;i<(j.swiglu?1:j.count);i++){
        Work p{j.w[i],j.w[1],j.x,j.a,j.direct[i]?j.direct[i]:j.rounded,j.out,(float*)scratch,
               j.half_sums,j.split,j.m,j.quarters,j.single_silu};
        if(p.w.l.n%128||p.w.l.k%128||size_t(p.split)*j.m*p.w.l.n*4>bytes)return cudaErrorInvalidValue;
        if(method==Method::Exact){
            bool join=impl->tile==32||(impl->tile==0&&!draft&&p.w.l.k<=4096&&p.w.l.n==6656&&j.split>1);
            if(join&&!j.swiglu){
                dim3 grid(p.m/64,1,p.w.l.n/64);
                if(j.a.a)gemm<64,64,false,true,true><<<grid,128,0,st>>>(p);
                else gemm<64,64,false,false,true><<<grid,128,0,st>>>(p);
            }else if(j.a.a){
                if(impl->tile!=128)exact<64,64,true>(p,j.swiglu,st);
                else exact<64,128,true>(p,j.swiglu,st);
            }else{
                if(impl->tile!=128)exact<64,64,false>(p,false,st);
                else exact<64,128,false>(p,false,st);
            }
        }
#ifdef GLIMMER_USE_LT
        else if(method==Method::LtBF16)impl->lt->run<B,float>(p,j.swiglu,st);
        else if(method==Method::LtHalf)impl->lt->run<half,half>(p,j.swiglu,st);
        else impl->lt->run<half,float>(p,j.swiglu,st);
#endif
    }
    return cudaGetLastError();
}
} // namespace glimmer::prefill
