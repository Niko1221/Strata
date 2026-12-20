#include "linear.cuh"
#include <cooperative_groups.h>
#include <math_constants.h>
#include <climits>
#include <cmath>
#include <type_traits>
namespace glimmer::linear {
namespace {
using U=unsigned;
constexpr U mask=0xffffffff;
#define D __device__ __forceinline__
D float bfval(bf x){return __bfloat162float(x);}
D float rounded(float x){return bfval(__float2bfloat16_rn(x));}
D float swish(float g,float u,bool single){
    g=rounded(g);
    if(single)return rounded((g*(1.f/(1.f+expf(-g))))*rounded(u));
    return rounded(rounded(g/(1.f+expf(-g)))*rounded(u));
}
D float2 decode(Params p){
    return {__half2float(__ushort_as_half(p.scale)),__half2float(__ushort_as_half(p.offset))};
}
D float term(int j,int a,float2 p){
    // Match tests/reference/oracle.py even when the translation unit enables FMA.
    return __fmul_rn(p.x,__fadd_rn(float(j),__fmul_rn(p.y,float(a))));
}
// The OR and mask lower to LOP3. The subtraction is exact for all 16
// nibbles. Keep the affine transform in FP32, including fractional offsets.
D float unpack4(U q,float2 p){
    U biased;
    asm("lop3.b32 %0,%1,0xf,0x4b000000,0xea;":"=r"(biased):"r"(q));
    float x=__uint_as_float(biased)-8388608.f;
    return __fmul_rn(__fadd_rn(x,p.y),p.x);
}
D U qpair(U q,float2 p){
    float x=unpack4(q,p),y=unpack4(q>>4,p);
    U v; asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(v):"f"(y),"f"(x));return v;
}
D int lo(U q){return __byte_perm(q,q>>4,0x5140)&0x0f0f0f0f;}
D int hi(U q){return __byte_perm(q,q>>4,0x7362)&0x0f0f0f0f;}
D int dp(int x,int y,int j){
    asm("dp4a.s32.s32 %0,%1,%2,%0;":"+r"(j):"r"(x),"r"(y));
    return j;
}
__global__ void row_scale(const bf *x,int k,half *scale){
    __shared__ float r[8];
    int t=threadIdx.x;
    float v=0;
    for(int i=t;i<k;i+=256)v=fmaxf(v,fabsf(bfval(x[blockIdx.x*k+i])));
    for(int d=16;d;d>>=1)v=fmaxf(v,__shfl_xor_sync(mask,v,d));
    if(t%32==0)r[t/32]=v;
    __syncthreads();
    if(t<32){
        v=r[t&7];
        for(int d=4;d;d>>=1)v=fmaxf(v,__shfl_xor_sync(mask,v,d));
        if(!t)scale[blockIdx.x]=__float2half_rn(fmaxf(0x1p-24f,v*(1.f/127.f)));
    }
}
__global__ void quant_groups(const bf *x,int k,int phase,A8 a,bf *qdq,const half *scale){
    int m=blockIdx.y,g=blockIdx.x,t=threadIdx.x;
    int i=g*256+t-phase;
    float s=__half2float(scale[m]);
    if(!t&&!g&&a.scale!=scale)a.scale[m]=scale[m];
    int z=0;
    if(U(i)<U(k)){
        i+=m*k;
        z=max(-127,min(127,__float2int_rn(__fdiv_rn(bfval(x[i]),s))));
        a.a[i]=int8_t(z);
        if(qdq)qdq[i]=__float2bfloat16_rn(z*s);
    }
    __shared__ int tmp[8];
    z=__reduce_add_sync(mask,z);
    if(t%32==0)tmp[t/32]=z;
    __syncthreads();
    if(t<32){
        z=__reduce_add_sync(mask,t<8?tmp[t]:0);
        if(t==0)a.sums[m*gridDim.x+g]=z;
    }
}
struct Plan {
    Job job;
    int offset[4],end[4],width;
    float *partials;
    Hit *pool;
    D int select(int &tile)const{
        int i=0;
        while(tile>=end[i])++i;
        if(i)tile-=end[i-1];
        return i;
    }
    D void store(int m,int n,float v)const{
        int i=m*width+n;
        if(job.out)job.out[i]=v;
        if(job.direct[0]){
            int w=(n>=offset[1])+(n>=offset[2])+(job.count==4&&n>=offset[3]);
            job.direct[w][m*job.w[w].l.n+n-offset[w]]=__float2bfloat16_rn(v);
        }else if(job.rounded)job.rounded[i]=__float2bfloat16_rn(v);
    }
};
D float logit(float x,Head mode){
    x=rounded(x);
    return mode==Head::draft16?x:20.f*tanhf((x*0.19611613513818404f)/20.f);
}
D Hit empty_hit(){return {-CUDART_INF_F,INT_MAX};}
D bool before(Hit a,Hit b){
    return a.score>b.score||(a.score==b.score&&a.id<b.id);
}
D Hit exchange(Hit h,int d){
    return {__shfl_xor_sync(mask,h.score,d),__shfl_xor_sync(mask,h.id,d)};
}
D Hit order(Hit x,int d,bool small){
    Hit y=exchange(x,d);
    return before(y,x)==small?y:x;
}
D Hit best64(Hit x,Hit y){
    if(before(y,x))x=y;
    #pragma unroll
    for(int d=16;d;d/=2)x=order(x,d,true);
    return x;
}
template<int L> __global__ void merge(const Hit *in,Hit *out,int count,int rows){
    int row=blockIdx.y*4+threadIdx.x/32,l=threadIdx.x%32;
    if(row>=rows)return;
    int i=blockIdx.x*64+l;
    auto ptr=in+row*count;
    Hit h=i<count?ptr[i]:empty_hit();
    if constexpr(L==16){
        // Four sorted runs. Pair the reversed third and fourth runs
        // with the first two and keep the better half of each merge.
        int j=(i^15)+32;
        Hit y=j<count?ptr[j]:empty_hit();
        if(before(y,h))h=y;
        #pragma unroll
        for(int d=8;d;d/=2)h=order(h,d,bool(l&16)==bool(l&d));
        #pragma unroll
        for(int d=16;d;d/=2)h=order(h,d,!(l&d));
    }else h=best64(h,i+32<count?ptr[i+32]:empty_hit());
    if(l<L)out[(row*gridDim.x+blockIdx.x)*L+l]=h;
}
// One shuffle per compare instead of moving separate score and ID.
// Finite BF16 logits sort by their sign-adjusted bit pattern. Collapse
// +/-0 and break ties by the lower column. Zero is the padding sentinel.
D U draft_key(float score,int col){
    U bits=score==0.f?0:__float_as_uint(score)>>16;
    U ordered=bits^(bits&0x8000?0xffff:0x8000);
    return (ordered<<6)|(63-col);
}
D U rank_key(U x,int d,bool better){
    U y=__shfl_xor_sync(mask,x,d);
    return better?max(x,y):min(x,y);
}
D int best_index(const float* ptr,int n){
    int l=threadIdx.x%32;
    U x=l<n?draft_key(ptr[l],l):0;
    U y=l+32<n?draft_key(ptr[l+32],l+32):0;
    #pragma unroll
    for(int k=2;k<=32;k*=2){
        #pragma unroll
        for(int d=k/2;d;d/=2){
            bool better=bool(l&k)==bool(l&d);
            x=rank_key(x,d,better);
            y=rank_key(y,d,!better);
        }
    }
    x=max(x,y);
    #pragma unroll
    for(int d=16;d;d/=2)x=rank_key(x,d,!(l&d));
    return x?63-int(x&63):-1;
}
template<int L> D void head_epilogue(const Plan& p,float *scores){
    __syncthreads();
    int lane=threadIdx.x%32;
    for(int row=threadIdx.x/32;row<p.job.m;row+=4){
        int c=blockIdx.x*64+lane;
        auto ptr=scores+row*64;
        int n=p.width;
        if constexpr(L==16){
            int base=blockIdx.x*64;
            int i=best_index(ptr,n-base);
            if(lane<16)p.pool[(row*gridDim.x+blockIdx.x)*16+lane]=
                i<0?empty_hit():Hit{ptr[i],p.job.base_id+base+i};
            continue;
        }
        Hit x=c<n?Hit{ptr[lane],p.job.base_id+c}:empty_hit();
        Hit y=c+32<n?Hit{ptr[32+lane],p.job.base_id+c+32}:empty_hit();
        Hit h=best64(x,y);
        if(lane<L)p.pool[(row*gridDim.x+blockIdx.x)*L+lane]=h;
    }
}

__global__ void boundary_sums(const int8_t *a,int *sums,int k){
    int r=blockIdx.x,part=threadIdx.x/32;
    if(part>=k/4992)return;
    int start=(part/2)*9984+19*256+(part&1)*128;
    int x=((const int*)(a+r*k+start))[threadIdx.x%32];
    int y=__reduce_add_sync(mask,dp(x,0x01010101,0));
    if(!(threadIdx.x&31))sums[r*4+part]=y;
}
D int quant_sum(const Job& j,int m,int g,int G,int k){
    if(j.quarters&&k>=9984&&j.split>1&&g==19+int(blockIdx.y/2)*39)
        return j.half_sums[m*4+blockIdx.y];
    return j.a.sums[m*G+g];
}
template<bool I> __global__ void combine(Plan p,int terms){
    int m=blockIdx.y,n=blockIdx.x*blockDim.x+threadIdx.x;
    if(n>=p.width)return;
    size_t stride=p.width*p.job.m,idx=m*p.width+n;
    if(I&&p.job.quarters){
        float scale=float(p.job.a.scale[m]);
        float a=__fmul_rn(p.partials[idx],scale);
        float b=__fmul_rn(p.partials[stride+idx],scale);
        float v=__fadd_rn(a,b);
        if(terms==4){
            float c=__fmul_rn(p.partials[2*stride+idx],scale);
            float d=__fmul_rn(p.partials[3*stride+idx],scale);
            v=__fadd_rn(v,__fadd_rn(c,d));
        }
        p.store(m,n,v);return;
    }
    float first=0,last=0;
    for(int i=0;i<terms;++i){
        first=__fadd_rn(first,p.partials[i*stride+idx]);
        if(p.job.swiglu)last=__fadd_rn(last,p.partials[(i+terms)*stride+idx]);
    }
    if constexpr(I){
        float s=__half2float(p.job.a.scale[m]);
        first*=s;last*=s;
    }
    p.store(m,n,p.job.swiglu?swish(first,last,p.job.single_silu):first);
}
D int split_begin(int g,int split,int rank){return (rank*g)/split;}
D void partial(const Plan& p,int term_index,int m,int n,float value){
    p.partials[(size_t(term_index)*p.job.m+m)*p.width+n]=value;
}

// One GEMV subgroup owns one output. Eight lanes per group stream complete
// 16-byte K32 records, or 16/32 lanes stream 8/4 bytes each. K borders are
// clipped before the first load. No atomic reduction or inter-CTA spin.
template<int SG,int M,bool I> __global__ void gemv(Plan p){
    constexpr int V=32/SG;
    int block=blockIdx.x,wi=p.select(block);
    Weight w=p.job.w[wi];
    int row=block*(128/SG)+threadIdx.x/SG,l=threadIdx.x%SG;
    int k=w.l.k,G=w.l.groups(),n=p.offset[wi]+row;
    int begin=split_begin(G,p.job.split,blockIdx.y),end=split_begin(G,p.job.split,blockIdx.y+1);
    int low=0,high=k;
    if(p.job.quarters&&p.job.split>1){
        low=blockIdx.y*(k/p.job.split);high=low+k/p.job.split;
        begin=low/256;end=(high+255)/256;
    }
    float y[M]={};
    for(int g=begin;g<end;++g){
        int col=g*256-w.l.phase+(l/(4/V))*32;
        int t=(l%(4/V))*V;
        bool valid=row<w.l.n&&col>=low&&col<high;
        alignas(16) U b[V]={};
        if(valid){
            const U *ptr=(const U*)(w.codes+w.l.code(row,col))+t;
            if constexpr(V==4)*reinterpret_cast<uint4*>(b)=*reinterpret_cast<const uint4*>(ptr);
            if constexpr(V==2)*reinterpret_cast<uint2*>(b)=*reinterpret_cast<const uint2*>(ptr);
            if constexpr(V==1)b[0]=*ptr;
        }
        float2 h=row<w.l.n?decode(w.meta[(size_t(row/8)*G+g)*8+row%8]):make_float2(0,0);
        #pragma unroll
        for(int m=0;m<M;++m){
            int j=0;
            float f=0;
            if(valid){
                int i=m*k+col+t*4;
                #pragma unroll
                for(int v=0;v<V;++v){
                    if constexpr(I){
                        auto a=(const int*)(p.job.a.a+i);
                        j=dp(lo(b[v]),a[v],j);
                        j=dp(hi(b[v]),a[v+4],j);
                    }else{
                        #pragma unroll
                        for(int z=0;z<8;++z){
                            float q=float((b[v]>>(4*z))&15);
                            float wt=rounded(__fmul_rn(__fadd_rn(q,h.y),h.x));
                            f=fmaf(wt,bfval(p.job.x[i+4*v+(z/4)*16+z%4]),f);
                        }
                    }
                }
            }
            if constexpr(I){
                #pragma unroll
                for(int d=SG/2;d;d/=2)j+=__shfl_xor_sync(mask,j,d);
                if(l==0&&row<w.l.n){
                    float z=term(j,quant_sum(p.job,m,g,G,k),h);
                    if(p.job.split==1||p.job.compact)y[m]=__fadd_rn(y[m],z);
                    else partial(p,g,m,n,z);
                }
            }else y[m]+=f;
        }
    }
    #pragma unroll
    for(int m=0;m<M;++m){
        float v=y[m];
        if constexpr(!I){
            #pragma unroll
            for(int d=SG/2;d;d/=2)v+=__shfl_xor_sync(mask,v,d);
        }
        if(l==0&&row<w.l.n){
            if(p.job.split==1){
                if constexpr(I)v*=__half2float(p.job.a.scale[m]);
                p.store(m,n,v);
            }else if(!I||p.job.compact)partial(p,blockIdx.y,m,n,v);
        }
    }
}

D void mma8(int *d,U a0,U a1,U a2,U a3,U b){
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
        :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(lo(b)),"r"(hi(b)));
}
D void mma16(float *d,uint2 a,uint2 c,U b0,U b1){
    // Identical K permutation for both operands: lane t contributes
    // (4t,4t+1) then (4t+2,4t+3) rather than (2t,2t+1) and (2t+8,2t+9).
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        :"r"(a.x),"r"(c.x),"r"(a.y),"r"(c.y),"r"(b0),"r"(b1));
}
D void copy16(U *dst,const void *src,bool valid){
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
        ::"r"(U(__cvta_generic_to_shared(dst))),"l"(src),"r"(valid?16:0):"memory");
}
template<bool I> D int avector(int r,int v){
    // 4 x i8 per lane => 8 rows/transaction. 4 x BF16 => 4 rows/transaction.
    return I?r*8+(v^(r&7)):r*16+(v^((r&3)*2));
}
template<bool I,int NT> struct Stage {
    alignas(16) U a[I?512:1024];
    alignas(16) U b[NT/8][128];
};
template<bool I,int NT> D void fetch(Stage<I,NT> &s,const Job& job,
        Weight wa,Weight wb,int base,int col){
    constexpr int V=I?8:16;
    int t=threadIdx.x,warp=t/32,l=t%32;
    #pragma unroll
    for(int i=0;i<16*V;i+=NT*2){
        int r=(t+i)/V,v=(t+i)%V;
        bool ok=r<job.m;
        int offset=(ok?r:0)*wa.l.k+col;
        auto dest=s.a+4*avector<I>(r,v);
        if constexpr(I)copy16(dest,job.a.a+offset+16*v,ok);
        else copy16(dest,job.x+offset+8*v,ok);
    }
    #pragma unroll
    for(int j=0;j<2;++j){
        Weight w=j?wb:wa;
        int tile=base+(job.swiglu?warp:warp*2+j);
        bool ok=tile<w.l.tiles();
        auto src=w.codes+(ok?size_t(tile)*w.l.k*4:0)+col*4+16*l;
        copy16(s.b[warp*2+j]+4*l,src,ok);
    }
}
template<bool I,int NT> D void accumulate(const Stage<I,NT>& s,
                 int (&dots)[2][4],float (&acc)[2][4],float2 (&params)[2]){
    int w=threadIdx.x/32,l=threadIdx.x%32,r=l/4,t=l%4;
    #pragma unroll
    for(int u=0;u<4;++u){
        if constexpr(I){
            U a0,a1,a2,a3;
            U ptr=U(__cvta_generic_to_shared(s.a+4*avector<true>(l%16,u*2+l/16)));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                         :"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(ptr));
            #pragma unroll
            for(int j=0;j<2;++j)mma8(dots[j],a0,a1,a2,a3,s.b[w*2+j][u*32+l]);
        }else{
            #pragma unroll
            for(int h=0;h<2;++h){
                int v=u*4+2*h+t/2;
                uint2 a=*((const uint2*)(s.a+4*avector<I>(r,v))+t%2);
                uint2 c=*((const uint2*)(s.a+4*avector<I>(r+8,v))+t%2);
                #pragma unroll
                for(int j=0;j<2;++j){
                    U q=s.b[w*2+j][u*32+l]>>(16*h);
                    mma16(acc[j],a,c,qpair(q,params[j]),qpair(q>>8,params[j]));
                }
            }
        }
    }
}

template<bool I,int NT,bool Classic=false> __global__ void tensor(Plan p){
    constexpr int buffers=I&&!Classic?4:3;
    __shared__ union { Stage<I,NT> pipe[buffers]; float scores[16*NT]; } sm;
    int tile=blockIdx.x,wi=p.select(tile);
    Job const& job=p.job;
    Weight wa=job.w[wi],wb=job.swiglu?job.w[1]:wa;
    int lane=threadIdx.x&31,warp=threadIdx.x/32,r=lane/4,t=lane%4;
    int base=tile*(job.swiglu?NT/16:NT/8),local=base+(job.swiglu?warp:warp*2);
    int G=wa.l.groups(),k=wa.l.k,phase=wa.l.phase;
    int first=split_begin(G,job.split,blockIdx.y),last=split_begin(G,job.split,blockIdx.y+1);
    int start=max(0,first*256-phase)/128,stop=min(k,last*256-phase)/128;
    if(job.quarters&&job.split>1){
        start=blockIdx.y*(k/job.split/128);stop=start+k/job.split/128;
    }
    float acc[2][4]={};
    int dots[2][4]={};
    float2 params[2]={};
    #pragma unroll
    for(int i=0;i<2;++i){
        if(start+i<stop)fetch(sm.pipe[i],job,wa,wb,base,128*(start+i));
        asm volatile("cp.async.commit_group;":::"memory");
    }
    for(int u=start;u<stop;++u){
        int stage=(u-start)%buffers;
        if(u+2<stop)fetch(sm.pipe[(stage+2)%buffers],job,wa,wb,base,128*(u+2));
        asm volatile("cp.async.commit_group; cp.async.wait_group 2;":::"memory");
        __syncthreads();
        int g=(phase+128*u)/256;
        if constexpr(!I){
            if(u==start||((128*u+phase)%256)==0){
                #pragma unroll
                for(int j=0;j<2;++j){
                    Weight w=j?wb:wa;
                    int b=local+(job.swiglu?0:j);
                    if(b<w.l.tiles())params[j]=decode(w.meta[(b*G+g)*8+r]);
                }
            }
        }
        // Long HMMA chains lose low bits before BF16 rounding. Restart
        // each K128 and sum the fragments with round-to-nearest FP32.
        if constexpr(I)accumulate(sm.pipe[stage],dots,acc,params);
        else{
            float frag[2][4]={};
            accumulate(sm.pipe[stage],dots,frag,params);
            #pragma unroll
            for(int j=0;j<2;++j)
                #pragma unroll
                for(int z=0;z<4;++z)acc[j][z]=__fadd_rn(acc[j][z],frag[j][z]);
        }
        if constexpr(I){
            if((phase+128*(u+1))%256==0||u+1==stop){
                int A0=quant_sum(job,r<job.m?r:0,g,G,k),A1=quant_sum(job,r+8<job.m?r+8:0,g,G,k);
                #pragma unroll
                for(int j=0;j<2;++j){
                    Weight w=j?wb:wa;
                    int b=local+(job.swiglu?0:j);
                    int n=b*8+2*t;
                    if(n<w.l.n){
                        const Params *mp=w.meta+(b*G+g)*8+2*t;
                        float2 p0=decode(mp[0]),p1=decode(mp[1]);
                        #pragma unroll
                        for(int z=0;z<4;++z){
                            int row=r+(z/2)*8,col=n+z%2;
                            float f=term(dots[j][z],z<2?A0:A1,z%2?p1:p0);
                            if(job.split==1||job.compact)acc[j][z]=__fadd_rn(acc[j][z],f);
                            else if(row<job.m&&col<w.l.n)
                                partial(p,g+(job.swiglu?j*G:0),row,p.offset[wi]+col,f);
                            dots[j][z]=0;
                        }
                    }
                }
            }
        }
        // The fourth IMMA buffer lets the next barrier protect the reader.
        if constexpr(!I||Classic)__syncthreads();
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    if(I&&!Classic&&job.head!=Head::none)__syncthreads();
    #pragma unroll
    for(int z=0;z<4;++z){
        int m=r+(z/2)*8,n=local*8+2*t+z%2;
        if(m>=job.m)continue;
        if(job.split>1){
            if(!I||job.compact){
                #pragma unroll
                for(int j=0;j<2;++j){
                    int c=n+(job.swiglu?0:8*j);
                    if(c<wa.l.n)partial(p,blockIdx.y+(job.swiglu?j*job.split:0),m,p.offset[wi]+c,acc[j][z]);
                }
            }
            continue;
        }
        float a=acc[0][z],b=acc[1][z];
        if constexpr(I){float s=__half2float(job.a.scale[m]);a*=s;b*=s;}
        if(job.swiglu){
            if(n<wa.l.n)p.store(m,n,swish(a,b,job.single_silu));
        }else{
            #pragma unroll
            for(int j=0;j<2;++j){
                int c=n+j*8;
                if(c>=wa.l.n)continue;
                float v=j?b:a;
                if(job.head!=Head::none){
                    v=logit(v,job.head);
                    sm.scores[m*NT+(c%NT)]=v;
                }
                p.store(m,p.offset[wi]+c,v);
            }
        }
    }
    if constexpr(NT==64){
        if(job.head==Head::draft16)head_epilogue<16>(p,sm.scores);
        if(job.head==Head::greedy)head_epilogue<1>(p,sm.scores);
    }
}

#include "linear_turbo.cuh"
#include "linear_prefill.cuh"
#include "linear_narrow.cuh"

// Alternative narrow-grid path. Keep A in MMA order in an L2-resident
// vector array and issue one warp per N16 without CTA barriers.
__global__ void panel_a(const int *a,int4 *panel,int k){
    int stripe=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    int c=stripe*32;
    if(c>=k)return;
    auto r=a+((l/4)*k+c)/4+l%4;
    panel[c+l]={r[0],r[2*k],r[4],r[2*k+4]};
}
__global__ void panel_product(Plan p,const int4 *panel){
    int block=blockIdx.x,wi=p.select(block);
    auto& job=p.job;
    auto w=job.w[wi];
    int tile=block*8+(threadIdx.x/32)*2;
    if(tile>=w.l.tiles())return;
    int k=w.l.k,G=w.l.groups(),phase=w.l.phase;
    int lane=threadIdx.x%32,r=lane/4,t=lane%4;
    int begin=split_begin(G,job.split,blockIdx.y),end=split_begin(G,job.split,blockIdx.y+1);
    int low=0,high=k;
    if(job.quarters){
        low=blockIdx.y*(k/job.split);high=low+k/job.split;
        begin=low/256;end=(high+255)/256;
    }
    auto b=(const U*)w.codes+size_t(tile)*k+lane;
    float out[2][4]={};
    for(int g=begin;g<end;++g){
        int j[2][4]={};
        int start=g*256-phase;
        int A[2]={quant_sum(job,r,g,G,k),quant_sum(job,r+8,g,G,k)};
        #pragma unroll
        for(int i=0;i<8;i++){
            int x=start+i*32;
            if(x>=low&&x<high){
                int4 a=panel[x+lane];
                mma8(j[0],a.x,a.y,a.z,a.w,b[x]);
                mma8(j[1],a.x,a.y,a.z,a.w,b[x+k]);
            }
        }
        #pragma unroll
        for(int u=0;u<2;u++){
            const Params *mp=w.meta+((tile+u)*G+g)*8+2*t;
            float2 v0=decode(mp[0]),v1=decode(mp[1]);
            #pragma unroll
            for(int z=0;z<4;z++){
                float x=term(j[u][z],A[z/2],z%2?v1:v0);
                out[u][z]=__fadd_rn(out[u][z],x);
            }
        }
    }
    #pragma unroll
    for(int u=0;u<2;++u){
        #pragma unroll
        for(int z=0;z<4;++z){
            int row=r+8*(z/2),col=p.offset[wi]+(tile+u)*8+t*2+z%2;
            if(job.split==1)p.store(row,col,out[u][z]*float(job.a.scale[row]));
            else partial(p,blockIdx.y,row,col,out[u][z]);
        }
    }
}

// Narrow grids underfill SM86 with a CTA per 64 output channels. Each
// warp here computes one independent N8 x gs256 term. Reducing the terms
// in shared memory keeps the group order and avoids split-K DRAM traffic.
template<int Warps>
__global__ void group_tile(Plan p){
    extern __shared__ float terms[];
    int tile=blockIdx.x,wi=p.select(tile),tid=threadIdx.x,lane=tid%32;
    int r=lane/4,t=lane%4;
    const auto& job=p.job;
    auto w=job.w[wi];
    const int k=w.l.k,G=w.l.groups();
    const U* weights=reinterpret_cast<const U*>(w.codes)+size_t(tile)*k;
    for(int g=tid/32;g<G;g+=Warps){
        int start=max(0,g*256-w.l.phase),stop=min(k,(g+1)*256-w.l.phase);
        int dots[4]={};
        auto pos=(tile*G+g)*8+2*t;
        float2 a=decode(w.meta[pos]),b=decode(w.meta[pos+1]);
        int a0=job.a.sums[r*G+g],a1=job.a.sums[(r+8)*G+g];
        #pragma unroll
        for(int i=0;i<8;++i){
            int col=start+i*32;
            if(col<stop){
                const U* z=(const U*)(job.a.a+r*k+col)+t;
                mma8(dots,z[0],z[k*2],z[4],z[k*2+4],weights[col+lane]);
            }
        }
        #pragma unroll
        for(int z=0;z<4;++z)terms[g*128+32*z+lane]=term(dots[z],z<2?a0:a1,z%2?b:a);
    }
    __syncthreads();
    if(tid<128){
        float y=0;
        #pragma unroll 4
        for(int g=0;g<G;++g)y=__fadd_rn(y,terms[g*128+tid]);
        int m=r+8*(tid/64),col=tile*8+2*t+(tid/32)%2;
        if(col<w.l.n)p.store(m,p.offset[wi]+col,y*float(job.a.scale[m]));
    }
}

// Four warps share the K dimension of each N8 tile. 128-bit contiguous
// reads per lane, local reduction in canonical warp order, no global scratch.
template<int Rows>
__global__ void conv(const bf *x,const bf *w,bf *y,int n,int k){
    if constexpr(Rows>1){
        x+=blockIdx.y*Rows*16*k;
        y+=blockIdx.y*Rows*16*n;
    }
    int l=threadIdx.x%32,r=l/4,t=l%4,b=threadIdx.x/32,base=blockIdx.x*8;
    float d[Rows][4]={};
    for(int i=b*32+8*t;i<k;i+=128){
        uint4 q=*(const uint4*)(w+(base+r)*k+i);
        #pragma unroll
        for(int h=0;h<Rows;++h){
            auto pos=x+(h*16+r)*k+i;
            uint4 a=*(const uint4*)pos,c=*(const uint4*)(pos+8*k);
            mma16(d[h],{a.x,a.y},{c.x,c.y},q.x,q.y);
            mma16(d[h],{a.z,a.w},{c.z,c.w},q.z,q.w);
        }
    }
    __shared__ float sum[Rows][4][4][32];
    #pragma unroll
    for(int h=0;h<Rows;++h)
        #pragma unroll
        for(int z=0;z<4;++z)sum[h][b][z][l]=d[h][z];
    __syncthreads();
    #pragma unroll
    for(int h=0;h<Rows;++h){
        float v=0;
        #pragma unroll
        for(int u=0;u<4;++u)v+=sum[h][u][b][l];
        y[(h*16+r+b/2*8)*n+base+2*t+b%2]=__float2bfloat16_rn(v);
    }
}
// Four warps share the K dimension of each N8 tile. 128-bit contiguous
// reads per lane, local reduction in canonical warp order, no global scratch.
template<int Fixed=0> __global__ void conv16(const bf *x,const bf *w,bf *y,int n,int k){
    int l=threadIdx.x%32,r=l/4,t=l%4,b=threadIdx.x/32,base=blockIdx.x*8;
    float d[4]={};
    if constexpr(Fixed)k=Fixed;
    constexpr int unroll=Fixed?52:1;
    #pragma unroll unroll
    for(int i=b*32+8*t;i<k;i+=128){
        uint4 a=*(const uint4*)(x+r*k+i),c=*(const uint4*)(x+(r+8)*k+i);
        uint4 q=__ldcg((const uint4*)(w+(base+r)*k+i));
        mma16(d,{a.x,a.y},{c.x,c.y},q.x,q.y);
        mma16(d,{a.z,a.w},{c.z,c.w},q.z,q.w);
    }
    __shared__ float sum[4][4][32];
    #pragma unroll
    for(int z=0;z<4;++z)sum[b][z][l]=d[z];
    __syncthreads();
    float v=0;
    #pragma unroll
    for(int u=0;u<4;++u)v+=sum[u][b][l];
    y[(r+b/2*8)*n+base+2*t+b%2]=__float2bfloat16_rn(v);
}
#undef D
template<bool I,int M> void vec(Plan p,dim3 grid,cudaStream_t st){
    switch(p.job.subgroup){
    case 8: gemv<8,M,I><<<grid,128,0,st>>>(p); break;
    case 16: gemv<16,M,I><<<grid,128,0,st>>>(p); break;
    default: gemv<32,M,I><<<grid,128,0,st>>>(p);
    }
}
template<bool I> void run(Plan p,dim3 grid,cudaStream_t st){
    if(p.job.m==1)vec<I,1>(p,grid,st);
    else if(p.job.m==2)vec<I,2>(p,grid,st);
    else if(I&&p.job.head==Head::greedy&&p.width==50512)tensor<true,64,true><<<grid,128,0,st>>>(p);
    else if(p.job.tile==64)tensor<I,64><<<grid,128,0,st>>>(p);
    else tensor<I,32><<<grid,64,0,st>>>(p);
}
template<int L> cudaError_t finish_head(Plan p,int blocks,cudaStream_t st){
    int m=p.job.m;
    Hit *a=p.pool,*b=a+blocks*m*L;
    do{
        int count=blocks*L;
        blocks=(count+63)/64;
        Hit *out=blocks==1?p.job.top:b;
        merge<L><<<dim3(blocks,(m+3)/4),128,0,st>>>(a,out,count,m);
        auto e=cudaGetLastError();if(e!=cudaSuccess)return e;
        b=a;a=out;
    }while(blocks>1);
    return cudaSuccess;
}
bool valid_k(int k,int phase){return k>=128&&k<=33280&&k%128==0&&(phase==0||phase==128);}
} // namespace

cudaError_t swiglu_a8(const Job& j,A8 dst,float *peaks,cudaStream_t s){
    if(j.m!=16||j.count!=2||!j.swiglu||j.split!=1||!j.a.a||!j.a.sums||!j.a.scale||
       !dst.a||!dst.scale||!dst.sums||!peaks||dst.a==j.a.a||dst.sums==j.a.sums||
       dst.scale==j.a.scale||(uintptr_t(dst.a)&1)||(uintptr_t(j.a.a)&15))return cudaErrorInvalidValue;
    for(int i=0;i<2;i++){
        auto w=j.w[i];
        if(w.l.k!=6656||w.l.n!=19968||w.l.phase||!w.meta||!w.codes||
           (uintptr_t(w.codes)&15))return cudaErrorInvalidValue;
    }
    Job input=j;
    void *args[]={&input,&dst,&peaks};
    return cudaLaunchCooperativeKernel((const void*)swiglu_quant,ffn_ctas,128,args,0,s);
}
cudaError_t conv_projection(const bf *x,const bf *w,bf *y,int n,int k,cudaStream_t s){
    return conv_prefill(x,w,y,16,n,k,s);
}
cudaError_t conv_prefill(const bf *x,const bf *w,bf *y,int m,int n,int k,cudaStream_t s){
    if(m!=16&&m!=64&&m!=128)return cudaErrorInvalidValue;
    if(!x||!w||!y||n<=0||n%8||n>202048||!valid_k(k,0)||size_t(n)*k>INT_MAX||
       ((uintptr_t(x)|uintptr_t(w))&15))return cudaErrorInvalidValue;
    if(m==16&&k==6656)conv16<6656><<<n/8,128,0,s>>>(x,w,y,n,k);
    else if(m==16)conv16<><<<n/8,128,0,s>>>(x,w,y,n,k);
    else conv<4><<<dim3(n/8,m/64),128,0,s>>>(x,w,y,n,k);
    return cudaGetLastError();
}
cudaError_t quantize(const bf *x,int m,int k,int phase,A8 a,bf *qdq,
                     const half *fixed,cudaStream_t s){
    if(!x||!a.a||!a.scale||!a.sums||m<1||(m>16&&m!=64&&m!=128)||!valid_k(k,phase))return cudaErrorInvalidValue;
    if(!fixed){
        row_scale<<<m,256,0,s>>>(x,k,a.scale);
        auto e=cudaGetLastError();if(e!=cudaSuccess)return e;
        fixed=a.scale;
    }
    quant_groups<<<dim3((k+phase+255)/256,m),256,0,s>>>(x,k,phase,a,qdq,fixed);
    return cudaGetLastError();
}
namespace {
int select_tile(const Job& j){
    if(j.tile)return j.tile;
    if(j.m==16&&j.head==Head::none&&!j.swiglu){
        auto l=j.w[0].l;
        if(j.a.a&&(l.k<=4992||(l.k==6656&&l.n<=6656)||j.quarters))return 16;
        if(!j.a.a&&l.k<=1024)return 16;
    }
    return 64;
}
bool local_reduce(const Job& j,int tile){
    if(j.m!=16||j.head!=Head::none||j.quarters||(tile!=8&&tile!=16))return false;
    if(j.swiglu&&tile==8)return false;
    int pieces=j.a.a?j.w[0].l.groups():j.w[0].l.k/128;
    if(pieces>768/tile)return false; // <= 48 KiB
    if(j.a.a&&tile==16&&!j.swiglu&&j.w[0].l.k>=9984)return false;
    for(int i=0;i<j.count;i++)if(j.w[i].l.n%tile)return false;
    return true;
}
// The K panel consumes one byte per input value. The reduction
// itself stays in SMEM, with no global FP32 partials.
bool panel_merge(const Job& j,int tile){
    if(j.m!=16||tile!=16||!j.a.a||j.swiglu||j.head!=Head::none||
       j.split!=4||!j.compact||j.w[0].l.phase)return false;
    int n=0;
    for(int i=0;i<j.count;i++){
        if(j.w[i].l.n%16)return false;
        n+=j.w[i].l.n;
    }
    return j.quarters?(j.w[0].l.k==4096||j.w[0].l.k==19968):
                     (j.w[0].l.k==6656&&n>4352);
}
bool short_o(const Job& j,int tile){
    return j.m==16&&!j.a.a&&j.head==Head::none&&j.count==1&&j.w[0].l.n%16==0&&
           !j.w[0].l.phase&&(j.split==4||j.split==8)&&j.w[0].l.k==256*j.split&&
           (tile==16||tile==64);
}
bool half_o(const Job& j,int tile){
    return j.m==16&&tile==16&&j.quarters&&j.w[0].l.k==2048&&j.w[0].l.n%16==0;
}
} // namespace
size_t workspace(const Job& j){
    if(j.count<=0||j.count>4)return 0;
    if(j.head!=Head::none)
        return 2*sizeof(Hit)*j.m*((j.w[0].l.n+63)/64)*(j.head==Head::draft16?16:1);
    int tile=select_tile(j);
    if(panel_merge(j,tile))return size_t(j.w[0].l.k)*16;
    if(half_o(j,tile)||short_o(j,tile))return 0;
    if(local_reduce(j,tile))return 0;
    size_t extra=tile==16&&j.m==16&&j.a.a&&!j.swiglu?size_t(j.w[0].l.k)*16:0;
    if(j.split<=1)return extra;
    size_t n=0;
    for(int i=0;i<j.count;++i)n+=j.w[i].l.n;
    return extra+n*j.m*(j.a.a&&!j.compact?j.w[0].l.groups():j.split)*sizeof(float);
}
cudaError_t launch(const Job& request,void *scratch,size_t bytes,cudaStream_t s){
    Job j=request;
    j.tile=select_tile(request);
    if(j.m<1||(j.m>16&&j.m!=64&&j.m!=128)||j.count<=0||j.count>4||j.split<1||j.split>16||
       (j.subgroup!=8&&j.subgroup!=16&&j.subgroup!=32)||(j.tile!=64&&j.tile!=32&&j.tile!=8&&j.tile!=16)||
       (j.head!=Head::none&&j.head!=Head::greedy&&j.head!=Head::draft16)||
       (!j.out&&!j.rounded&&!j.direct[0]&&j.head==Head::none)||
       (j.direct[0]&&(j.count<3||j.swiglu||!j.direct[1]||!j.direct[2]||(j.count==4&&!j.direct[3])))||
       (j.a.a?(!j.a.scale||!j.a.sums||bool(uintptr_t(j.a.a)&15)):(!j.x||bool(uintptr_t(j.x)&15)))||
       (j.swiglu&&(j.m<3||j.count!=2||j.w[0].l.n!=j.w[1].l.n))||
       (j.head!=Head::none&&(j.m<3||j.m>16||j.count!=1||j.split!=1||j.tile!=64||!j.top||
        j.base_id<0||j.base_id>INT_MAX-202048)))return cudaErrorInvalidValue;
    if(j.q_split&&(j.q_split<1||j.q_split>j.split||j.count!=3||j.m!=16||j.a.a||
       j.tile!=64||j.w[0].l.k!=6656||j.w[0].l.phase))return cudaErrorInvalidValue;
    if(j.quarters&&(!j.a.a||!j.compact||j.count!=1||!j.half_sums||
       (j.split!=2&&j.split!=4)||j.w[0].l.phase||
       (j.w[0].l.k!=1024*j.split&&j.w[0].l.k!=4992*j.split)))return cudaErrorInvalidValue;
    Plan p{};p.job=j;
    bool local=local_reduce(j,j.tile);
    bool direct=(j.tile==8&&j.m==16&&j.a.a&&j.split==1&&j.head==Head::none&&!j.swiglu&&j.w[0].l.k<=19968);
    bool panel=j.tile==16&&j.m==16&&j.a.a&&!j.swiglu&&(j.split==1||j.compact);
    for(int i=0;i<j.count;++i)if(j.w[i].l.n%16)panel=false;
    if((!direct&&j.tile==8)||j.tile==16)p.job.tile=64;
    if(j.m>16)p.job.tile=j.tile==32?32:64;
    int tile=local?(j.swiglu?8:j.tile):direct?8:j.m<3?128/j.subgroup:(j.swiglu?p.job.tile/2:p.job.tile);
    int blocks=0;
    for(int i=0;i<j.count;++i){
        auto w=j.w[i];
        if(j.q_split&&w.l.n%16)return cudaErrorInvalidValue;
        if(!w.codes||!w.meta||(uintptr_t(w.codes)&15)||(uintptr_t(w.meta)&3)||
           w.l.n<=0||w.l.n>202048||!valid_k(w.l.k,w.l.phase)||
           j.split>w.l.groups()||w.l.k!=j.w[0].l.k||w.l.phase!=j.w[0].l.phase)
            return cudaErrorInvalidValue;
        if(j.swiglu&&i==1)continue;
        p.offset[i]=p.width;p.width+=w.l.n;
        blocks+=(w.l.n+tile-1)/tile;
        p.end[i]=blocks;
    }
    auto need=workspace(j);
    if(need&&(!scratch||bytes<need||(uintptr_t(scratch)&15)))return cudaErrorInvalidValue;
    p.partials=(float*)scratch;p.pool=(Hit*)scratch;
    if(panel_merge(j,j.tile)){
        int k=j.w[0].l.k;
        for(int i=0;i<j.count;i++)p.end[i]=(p.offset[i]+j.w[i].l.n)/16;
        auto panel=(int4*)scratch;
        panel_a<<<k/128,128,0,s>>>((const int*)j.a.a,panel,k);
        auto e=cudaGetLastError();if(e)return e;
        if(k==4096)panel_quarters<4096><<<p.width/16,128,0,s>>>(p,panel);
        else if(k==6656)panel_quarters<6656><<<p.width/16,128,0,s>>>(p,panel);
        else panel_quarters<19968><<<p.width/16,128,0,s>>>(p,panel);
        return cudaGetLastError();
    }
    if(half_o(j,j.tile)){
        p.end[0]=p.width/16;
        group16<2048><<<p.width/16,256,0,s>>>(p);
        return cudaGetLastError();
    }
    if(short_o(j,j.tile)){
        if(j.split==4)dual16<1024><<<p.width/16,256,0,s>>>(p);
        else dual16<2048><<<p.width/16,512,0,s>>>(p);
        return cudaGetLastError();
    }
    bool packed=false;
    if(j.m==1&&j.a.a&&j.subgroup==8&&j.w[0].l.phase==0&&j.w[0].l.k%256==0&&
       (j.split==1||j.compact)){
        bool aligned=true;
        for(int i=0;i<j.count;i++)aligned&=j.w[i].l.n%32==0;
        if(aligned){
            for(int i=0;i<j.count;i++)p.end[i]=(p.offset[i]+j.w[i].l.n)/32;
            blocks=p.width/32;
            packed=true;
        }
    }
    if(j.quarters&&j.w[0].l.k>=9984){
        boundary_sums<<<j.m,128,0,s>>>(j.a.a,j.half_sums,j.w[0].l.k);
        auto e=cudaGetLastError();if(e)return e;
    }
    dim3 grid(blocks,j.split);
    if(local&&tile==16&&j.a.a&&!j.swiglu){
        auto w=j.w[0].l;
        if(w.k==6656&&!w.phase&&(j.split==1||!j.compact||j.split==4)){
            if(j.split==4&&j.compact)group16<6656,true><<<blocks,416,0,s>>>(p);
            else group16<6656><<<blocks,832,0,s>>>(p);
            return cudaGetLastError();
        }
        if(w.k==1024&&!w.phase&&j.split==1){
            group16<1024><<<blocks,128,0,s>>>(p);
            return cudaGetLastError();
        }
        if(w.k==4992&&(j.split==1||!j.compact)){
            group16<4992><<<blocks,640,0,s>>>(p);
            return cudaGetLastError();
        }
    }
    if(local){
        if(j.a.a){
            if(tile==16||j.swiglu)launch_narrow<true,2>(p,blocks,s);
            else launch_narrow<true,1>(p,blocks,s);
        }else{
            if(tile==16||j.swiglu)launch_narrow<false,2>(p,blocks,s);
            else launch_narrow<false,1>(p,blocks,s);
        }
        return cudaGetLastError();
    }
    if(direct){
        group_tile<8><<<blocks,256,j.w[0].l.groups()*512,s>>>(p);
        return cudaGetLastError();
    }
    bool turbo=!j.a.a&&j.m>=3&&j.m<=16&&p.job.tile==64&&!j.swiglu&&
               j.head!=Head::greedy;
    bool fixed=j.w[0].l.k==6656&&!j.w[0].l.phase;
    if(!fixed&&j.head!=Head::none)turbo=false;
    for(int i=0;i<j.count;i++)if(j.w[i].l.n%16)turbo=false;
    if(!j.a.a&&j.m==16&&p.job.tile==64&&fixed&&j.swiglu&&j.w[0].l.n%32==0){
        turbo16<false,true,true><<<grid,128,0,s>>>(p);
    }else if(turbo){
        if(j.head==Head::draft16)turbo16<true><<<grid,128,0,s>>>(p);
        else if(fixed)turbo16<false><<<grid,128,0,s>>>(p);
        else turbo16<false,false><<<grid,128,0,s>>>(p);
    }else if(j.m>16){
        if(p.job.tile==32){
            grid.z=j.m/32;
            if(j.a.a)prefill<true,3,32><<<grid,32,0,s>>>(p);
            else prefill<false,3,32><<<grid,32,0,s>>>(p);
        }else{
            grid.z=j.m/64;
            bool aligned=j.a.a&&j.split==1&&!j.w[0].l.phase&&j.w[0].l.k%256==0&&j.subgroup==8;
            for(int i=0;i<j.count;i++)if(j.w[i].l.n%tile)aligned=false;
            bool partition=j.a.a&&j.split>1&&j.compact&&!j.swiglu&&
                           !j.w[0].l.phase&&j.w[0].l.k%256==0&&j.subgroup==8;
            for(int i=0;i<j.count;i++)if(j.w[i].l.n%64)partition=false;
            if(partition){
                aligned_prefill<false,false,true><<<grid,128,0,s>>>(p);
            }else if(j.a.a&&j.split==1&&j.count==1&&j.w[0].l.k==4992&&j.w[0].l.n%64==0&&j.subgroup==8){
                aligned_prefill<false,true><<<grid,128,0,s>>>(p);
            }else if(aligned){
                if(j.swiglu)aligned_prefill<true><<<grid,128,0,s>>>(p);
                else aligned_prefill<false><<<grid,128,0,s>>>(p);
            }else if(!j.a.a)prefill<false,3,64><<<grid,128,0,s>>>(p);
            else if(j.subgroup==16)prefill<true,2,64><<<grid,128,0,s>>>(p);
            else if(j.subgroup==32)prefill<true,4,64><<<grid,128,0,s>>>(p);
            else prefill<true,3,64><<<grid,128,0,s>>>(p);
        }
    }else if(panel){
        int k=j.w[0].l.k;
        panel_a<<<k/128,128,0,s>>>((const int*)j.a.a,(int4*)scratch,k);
        auto rc=cudaGetLastError();if(rc)return rc;
        p.partials=(float*)((int4*)scratch+k);
        panel_product<<<grid,128,0,s>>>(p,(const int4*)scratch);
    }else if(packed)packed_vec<<<grid,128,0,s>>>(p);
    else if(j.a.a)run<true>(p,grid,s);else run<false>(p,grid,s);
    auto e=cudaGetLastError();if(e!=cudaSuccess)return e;
    if(j.head==Head::draft16)return finish_head<16>(p,blocks,s);
    if(j.head==Head::greedy)return finish_head<1>(p,blocks,s);
    if(j.split>1){
        dim3 g((p.width+127)/128,j.m);
        if(j.a.a)combine<true><<<g,128,0,s>>>(p,j.compact?j.split:j.w[0].l.groups());
        else combine<false><<<g,128,0,s>>>(p,j.split);
        return cudaGetLastError();
    }
    return cudaSuccess;
}
} // namespace glimmer::linear
