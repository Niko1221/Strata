#include "norm_internal.cuh"
#include <cstdlib>
namespace glimmer::target {
constexpr int H=6656;
__device__ inline float rms(float sum,float eps) {
    return 1.f/sqrtf(reduce<false>(sum)/H+eps);
}
// Match the ATen contiguous float32 reduction on AVX2 for H=6656.
// 13 blocks of 16 groups of four eight-float vectors. Preserve the
// local sum order before reducing the vectors and their lanes.
__device__ inline float ordered_rms(const B (&x)[13],float eps){
    __shared__ float s[512];
    int t=threadIdx.x;
    float z=0;
    for(int j=0;j<13;j++){
        __syncthreads();
        s[t]=__fmul_rn(float(x[j]),float(x[j]));
        __syncthreads();
        if(t<32){
            float r=0;
            for(int k=0;k<16;k++)r=__fadd_rn(r,s[t+32*k]);
            z=__fadd_rn(z,r);
        }
    }
    __syncthreads();
    if(t<32)s[t]=z;
    __syncthreads();
    if(t<8){
        float r=s[t];
        for(int k=1;k<4;k++)r=__fadd_rn(r,s[t+k*8]);
        s[t]=r;
    }
    __syncthreads();
    if(!t){
        float r=s[0];
        for(int k=1;k<8;k++)r=__fadd_rn(r,s[k]);
        s[0]=__fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(__fdiv_rn(r,float(H)),eps)));
    }
    __syncthreads();
    float result=s[0];
    __syncthreads();
    return result;
}
// Phase-zero decode. Keep all BF16 samples in registers across the
// row maximum. Each warp deposits one signed sum, so a single 8-lane
// shuffle reduction finishes each group without shared atomics.
template<int Width,int Threads,int N>
__device__ inline void quant_row(const B (&x)[N],B *out,Quant z){
    constexpr int groups=Width/256,warps=Threads/32;
    __shared__ unsigned maxima[warps];
    __shared__ int sums[groups*8];
    int i=threadIdx.x,r=blockIdx.x;
    float a=0;
    #pragma unroll
    for(int j=0;j<N;j++){
        int c=j*Threads+i;
        if(c<Width){
            if(out)out[r*Width+c]=x[j];
            a=fmaxf(a,fabsf(float(x[j])));
        }
    }
    unsigned peak=__reduce_max_sync(~0u,__float_as_uint(a));
    if(i%32==0)maxima[i/32]=peak;
    __syncthreads();
    a=__uint_as_float(__reduce_max_sync(~0u,maxima[i%warps]));
    half scale=__float2half_rn(fmaxf(a*(1.f/127),0x1p-24f));
    if(!i){
        z.scale[r]=scale;
        if(z.amax)z.amax[r]=a;
    }
    #pragma unroll
    for(int j=0;j<N;j++){
        int c=j*Threads+i;
        if(c<Width){
            int q=min(127,max(-127,__float2int_rn(__fdiv_rn(float(x[j]),float(scale)))));
            z.a[r*Width+c]=q;
            int subtotal=__reduce_add_sync(~0u,q);
            if(i%32==0)sums[c/32]=subtotal;
        }
    }
    __syncthreads();
    int value=i<groups*8?sums[i]:0;
    #pragma unroll
    for(int d=4;d;d/=2)value+=__shfl_xor_sync(~0u,value,d);
    if(i<groups*8&&i%8==0)z.sum[r*groups+i/8]=value;
}
__global__ void local_ffn(const B *in,Quant z){
    B x[20];
    #pragma unroll
    for(int j=0;j<20;j++){
        int c=j*1024+threadIdx.x;
        if(c<19968)x[j]=in[blockIdx.x*19968+c];
    }
    quant_row<19968,1024>(x,nullptr,z);
}
template<bool Ordered,bool Decode=false>
__global__ void residual_norm(B *res,const B *branch,const B *post,const B *pre,
                              B *out,Quant z,bool final) {
    B x[13],res0[13],after[13],before[13];
    int i=threadIdx.x,r=blockIdx.x*H;
    float sum=0;
    #pragma unroll
    for(int j=0;j<13;j++) {
        int p=r+i+j*512;
        x[j]=(Decode||branch)?branch[p]:res[p];
        if constexpr(Decode){
            res0[j]=res[p];
            after[j]=B(float(post[i+j*512])+1.f);
            before[j]=B(float(pre[i+j*512])+(final?0.f:1.f));
        }
        sum+=float(x[j])*float(x[j]);
    }
    if(Decode||branch) {
        float inv=Ordered?ordered_rms(x,1e-8f):rms(sum,1e-8f);
        sum=0;
        #pragma unroll
        for(int j=0;j<13;j++) {
            int c=i+j*512;
            B y=x[j];
            if constexpr(Decode)y=B(float(x[j])*inv*float(after[j]));
            else if(post)y=B(float(x[j])*inv*float(B(float(post[c])+1.f)));
            x[j]=B(float(Decode?res0[j]:res[r+c])+float(y));
            res[r+c]=x[j];
            sum+=float(x[j])*float(x[j]);
        }
    }
    float inv=Ordered?ordered_rms(x,1e-5f):rms(sum,1e-5f);
    #pragma unroll
    for(int j=0;j<13;j++) {
        int c=i+j*512;
        float gain=1.f;
        if constexpr(Decode)gain=float(before[j]);
        else if(pre)gain=float(B(float(pre[c])+(final?0.f:1.f)));
        x[j]=B(float(x[j])*inv*gain);
    }
    if constexpr(Decode)quant_row<H,512>(x,out,z);
    else emit(x,H,out,z);
}
template<int N,bool Act,bool Single=false,bool External=!Act>
__global__ void activate(int width,const B *gate,const B *up,B *out,Quant z) {
    B x[N];
    #pragma unroll
    for(int j=0;j<N;j++) {
        int c=threadIdx.x+j*512,p=blockIdx.x*width+c;
        if(c<width) {
            float a=float(gate[p]);
            if constexpr(!Act)x[j]=B(a);
            else if constexpr(Single)x[j]=B((a*(1.f/(1.f+expf(-a))))*float(up[p]));
            else x[j]=B(float(B(a/(1.f+expf(-a))))*float(up[p]));
        }
    }
    emit(x,width,out,z,External);
}
void norm(int m,B *res,const B *branch,const B *post,const B *pre,B *out,
          Quant z,bool final,cudaStream_t s) {
    static const bool ordered=std::getenv("GLIMMER_STRICT_FP32")!=nullptr;
    if(ordered)residual_norm<true><<<m,512,0,s>>>(res,branch,post,pre,out,z,final);
    else if(m<=16&&branch&&post&&pre&&z.a&&!z.phase)
        residual_norm<false,true><<<m,512,0,s>>>(res,branch,post,pre,out,z,final);
    else residual_norm<false><<<m,512,0,s>>>(res,branch,post,pre,out,z,final);
}
void quantize_local(int m,int w,const B *x,Quant z,cudaStream_t s) {
    if(m<=16&&w==19968&&z.a&&!z.phase){
        local_ffn<<<m,1024,0,s>>>(x,z);
        return;
    }
    activate<39,false,false,false><<<m,512,0,s>>>(w,x,nullptr,nullptr,z);
}
void quantize(int m,int w,const B *x,Quant z,cudaStream_t s) {
    activate<39,false><<<m,512,0,s>>>(w,x,nullptr,nullptr,z);
}
void swiglu(int m,int w,const B *g,const B *u,B *out,Quant z,cudaStream_t s,bool legacy) {
    // Meta Glimmer 1.5 performs one FP32 SwiGLU and rounds once to BF16.
    // Keep the original two-round result for the legacy CPU fixtures.
    static const char *setting=std::getenv("GLIMMER_SINGLE_SILU");
    static const bool single=!setting||std::atoi(setting)!=0;
    if(single&&!legacy)activate<39,true,true><<<m,512,0,s>>>(w,g,u,out,z);
    else activate<39,true><<<m,512,0,s>>>(w,g,u,out,z);
}
}
