#include "proposal.hpp"
#include "joint_kv.hpp"
#include "glimmer/kernels/attn_tile.cuh"
#include "dflash_engine.hpp"
namespace glimmer::draft {
__global__ void dynamic_conv(const B* x,const B* delta,const B* base,B* y,int side){
    int i=blockIdx.x*256+threadIdx.x,c=i%H;
    delta+=(i/H)*1664+side*832+c/16;
    base+=side*2*H+c;
    float a=__fmul_rn(float(base[0])+float(delta[0]),float(x[i]));
    float b=__fmul_rn(float(base[H])+float(delta[416]),i<H?0.f:float(x[i-H]));
    y[i]=B(__fadd_rn(a,b));
}
void convolve(const B* x,const B* d,const B* b,B* y,int side,cudaStream_t st){
    dynamic_conv<<<M*H/256,256,0,st>>>(x,d,b,y,side);
}
__global__ void pad(const State* s,const B* src,B* dst){
    int i=blockIdx.x*256+threadIdx.x;
    dst[i]=i<s->committed_count*(5*H)?src[((i/H)%5*M+i/(5*H))*H+i%H]:B(0.f);
}
__global__ void seed(const State* s,int* ids){ids[threadIdx.x]=threadIdx.x?201818:s->anchor;}
__device__ float reduce(float v){
    __shared__ float partial[8];
    int i=threadIdx.x;
    for(int j=16;j;j/=2)v+=__shfl_xor_sync(~0u,v,j);
    if(!(i%32))partial[i/32]=v;
    __syncthreads();
    v=partial[i%8];
    for(int j=4;j;j/=2)v+=__shfl_xor_sync(~0u,v,j);
    return v;
}
__global__ void rms(const B* x,const B* gain,B* y){
    int row=blockIdx.x*H;
    float sum=0;
    for(int i=threadIdx.x;i<H;i+=256){
        float u=x[row+i]; sum+=u*u;
    }
    float scale=rsqrtf(reduce(sum)/H+1e-5f);
    for(int i=threadIdx.x;i<H;i+=256)y[row+i]=B(float(x[row+i])*scale*float(gain[i]));
}
// Half-split HF RoPE. Each pair is owned by one lane, allowing in-place Q/K.
// Context uses hidden_norm directly and lives in the ring. Noise stays private.
template<bool Context>
__global__ void rope(const State* s,B* x,const B* g,int heads,const B* v,Cache* cache){
    int r=blockIdx.y,h=blockIdx.x,t=threadIdx.x;
    if(Context && r>=s->committed_count)return;
    int pos=s->pos+r-(Context?s->committed_count:0);
    int i=(r*heads+h)*128+t;
    float a=x[i],b=x[i+64],z=a*a+b*b;
    __shared__ float warp[2];
    for(int d=16;d;d/=2)z+=__shfl_xor_sync(~0u,z,d);
    if(!(t%32))warp[t/32]=z;
    __syncthreads();
    float inv=rsqrtf((warp[0]+warp[1])/128+1e-5f);
    a=float(B(a*inv*float(g[t])));
    b=float(B(b*inv*float(g[t+64])));
    float sn,cs;
    sincosf(pos*powf(500000.f,-float(t)/64),&sn,&cs);
    int j=Context?((pos%W)*8+h)*128+t:i;
    B* dst=Context?cache->key:x;
    dst[j]=B(a*cs-b*sn);dst[j+64]=B(b*cs+a*sn);
    if(Context){cache->value[j]=v[i];cache->value[j+64]=v[i+64];}
}
// Eight warps independently stream every eighth position, then merge their
// online softmax accumulators. Every query sees the entire 16-row noise block.
__global__ void swa(const State* s,const Cache* c,const B* q,const B* k,const B* v,B* out,int heads){
    int r=blockIdx.y,h=blockIdx.x,t=threadIdx.x,l=t%32,w=t/32;
    int pos=s->pos,lo=max(0,pos+r-W+1),off=(r*heads+h)*128+l;
    float a[4],y[4]={},mx=-INFINITY,den=0;
    #pragma unroll
    for(int j=0;j<4;j++)a[j]=q[off+32*j];
    for(int p=lo+w;p<pos+M;p+=8){
        int i=((p<pos?(p%W)*8:(p-pos)*(heads/4))+h/4)*128+l;
        const B* key=p<pos?c->key:k;
        const B* value=p<pos?c->value:v;
        float z=0;
        #pragma unroll
        for(int j=0;j<4;j++)z+=a[j]*float(key[i+j*32]);
        for(int d=16;d;d/=2)z+=__shfl_xor_sync(~0u,z,d);
        z*=0.08838834764831845f;
        float n=fmaxf(mx,z),old=expf(mx-n),add=expf(z-n);
        den=den*old+add;mx=n;
        #pragma unroll
        for(int j=0;j<4;j++)y[j]=y[j]*old+add*float(value[i+j*32]);
    }
    __shared__ float acc[8][128],m[8],d[8];
    if(!l){m[w]=mx;d[w]=den;}
    #pragma unroll
    for(int j=0;j<4;j++)acc[w][l+j*32]=y[j];
    __syncthreads();
    if(t<128){
        mx=m[0];for(int j=1;j<8;j++)mx=fmaxf(mx,m[j]);
        float val=0;den=0;
        for(int j=0;j<8;j++){float scale=expf(m[j]-mx);val+=scale*acc[j][t];den+=scale*d[j];}
        out[(r*heads+h)*128+t]=B(val/den);
    }
}
void attention(const State* s,const Cache* c,const B* q,const B* k,const B* v,B* out,cudaStream_t st,int heads){
    swa<<<dim3(heads,M),256,0,st>>>(s,c,q,k,v,out,heads);
}
__global__ void residual(B* x,const B* y){int i=blockIdx.x*256+threadIdx.x;x[i]=x[i]+y[i];}
__global__ void swiglu(B* x,const B* up){
    int i=blockIdx.x*256+threadIdx.x;
    float a=x[i];x[i]=B(a/(1.f+expf(-a)))*up[i];
}
#define LINEAR(weight,input,output,n,k) do{auto rc=o.linear(o.user,weight,input,output,M,n,k,st);if(rc)return rc;}while(0)
// Wide prompt blocks finish on the supplied State::pos boundary. The draft
// sees only committed history. The cache keeps its fixed physical stride.
__global__ void gather(const B* taps,B* x,int rows){
    int i=blockIdx.x*256+threadIdx.x;
    x[i]=taps[((i/H)%5*rows+i/(5*H))*H+i%H];
}
__global__ void consumed(State* s){s->committed_count=0;}
cudaError_t prefix(const Model& m,const Ops& o,State* s,const B* taps,Cache* c,
                   int rows,B* x,B* y,B* ctx,B* k,B* v,cudaStream_t st){
    gather<<<rows*5*H/256,256,0,st>>>(taps,x,rows);
    auto e=o.linear(o.user,m.fc,x,y,rows,H,5*H,st);
    if(e)return e;
    rms<<<rows,256,0,st>>>(y,m.hidden_norm,ctx);
    for(int i=0;i<5;i++){
        auto& l=m.layers[i];
        if((e=o.linear(o.user,l.k,ctx,k,rows,K/m.parts,H,st)))return e;
        if((e=o.linear(o.user,l.v,ctx,v,rows,K/m.parts,H,st)))return e;
        rope<true><<<dim3(8/m.parts,rows),64,0,st>>>(s,k,l.k_norm,8/m.parts,v,c+i);
    }
    consumed<<<1,1,0,st>>>(s);
    return cudaGetLastError();
}
cudaError_t append(const Model& m,const Ops& o,State* s,const B* taps,Cache* c,Scratch* w,cudaStream_t st){
    pad<<<M*5*H/256,256,0,st>>>(s,taps,w->taps);
    LINEAR(m.fc,w->taps,w->branch,H,5*H);
    rms<<<M,256,0,st>>>(w->branch,m.hidden_norm,w->ctx);
    for(int i=0;i<5;i++){
        auto& l=m.layers[i];
        LINEAR(l.k,w->ctx,w->k,K/m.parts,H);
        LINEAR(l.v,w->ctx,w->v,K/m.parts,H);
        rope<true><<<dim3(8/m.parts,M),64,0,st>>>(s,w->k,l.k_norm,8/m.parts,w->v,c+i);
    }
    return cudaGetLastError();
}
// One 64-key split per CTA and four heads per KV. Only the context
// is windowed; the private 16 noise rows are bidirectional.
constexpr int dsplits=34;
__global__ void draft_merge(const target::Partial* p,B* y){
    int t=threadIdx.x;
    p+=blockIdx.x*dsplits;
    __shared__ float coeff[dsplits],mass[dsplits];
    float d=t<dsplits?p[t].mass:0.f;
    float peak=d?p[t].peak:-INFINITY;
    __shared__ float mx[4];
    float v=peak;
    for(int j=16;j;j/=2)v=fmaxf(v,__shfl_xor_sync(~0u,v,j));
    if(!(t%32))mx[t/32]=v;
    __syncthreads();
    if(t<dsplits){
        float top=fmaxf(mx[0],mx[1]);
        coeff[t]=d?expf(peak-top):0;
        mass[t]=d*coeff[t];
    }
    __syncthreads();
    float value=0,den=0;
    #pragma unroll 4
    for(int i=0;i<dsplits;i++){
        if(coeff[i])value+=p[i].y[t]*coeff[i];
        den+=mass[i];
    }
    y[blockIdx.x*128+t]=B(value/den);
}
static void fast_swa(State* s,Cache* c,Scratch* w,int heads,float* buf,cudaStream_t st){
    target::Cache cache{c->key,c->value,&s->pos,0,heads,false};
    auto p=reinterpret_cast<target::Partial*>(buf);
    target::flash<false,4,false,true><<<dim3(dsplits,heads/4),128,0,st>>>
        (cache,M,64,w->q,p,w->k,w->v);
    draft_merge<<<M*heads,128,0,st>>>(p,w->attention);
}
static cudaError_t generate(const Model& m,const Ops& o,State* s,Cache* c,Scratch* w,
                            const Proposal* plan,cudaStream_t st){
    seed<<<1,M,0,st>>>(s,w->ids);
    auto rc=o.embed(o.user,w->ids,w->x,st);if(rc)return rc;
    auto prepare=[&](const B* g,Conv conv){
        rms<<<M,256,0,st>>>(w->x,g,w->norm);
        if(plan&&plan->pair&&plan->split_conv){
            auto& pair=*plan->pair;
            auto e=o.conv_projection(w->norm,conv.projection+pair.id*832*H,w->prepared,832,H,st);
            if(e)return e;
            if((e=comm::gather_pair(pair,w->prepared,w->delta,M,832,st)))return e;
        }else if(o.conv_projection){auto e=o.conv_projection(w->norm,conv.projection,w->delta,1664,H,st);if(e)return e;}else project(w->norm,conv.projection,w->delta,M,1664,st);
        convolve(w->norm,w->delta,conv.base,w->prepared,0,st);
        return cudaGetLastError();
    };
    auto finish=[&](Conv conv){
        convolve(w->branch,w->delta,conv.base,w->prepared,1,st);
        residual<<<M*H/256,256,0,st>>>(w->x,w->prepared);
    };
    for(int i=0;i<5;i++){
        auto& l=m.layers[i];
        rc=prepare(l.input_norm,l.attention);if(rc)return rc;
        bool qkv=o.project_pair&&!(plan&&plan->joint);
        if(qkv){rc=o.project_pair(o.user,l,w,true,st);if(rc)return rc;}
        else LINEAR(l.q,w->prepared,w->q,Q/m.parts,H);
        if(plan&&plan->joint){
            int width=K/m.parts;
            auto ck=w->gate,cv=w->up;
            joint_product<<<dim3(width/32,8,2),128,0,st>>>
                (*(const linear::Weight*)l.k,*(const linear::Weight*)l.v,w->ctx,w->prepared,plan->scratch,width);
            joint_finish<<<dim3(M*width/256,4),256,0,st>>>(plan->scratch,w->k,w->v,ck,cv,M*width);
            rope<true><<<dim3(8/m.parts,M),64,0,st>>>(s,ck,l.k_norm,8/m.parts,cv,c+i);
        }else if(!qkv){
            LINEAR(l.k,w->prepared,w->k,K/m.parts,H);
            LINEAR(l.v,w->prepared,w->v,K/m.parts,H);
        }
        rope<false><<<dim3(32/m.parts,M),64,0,st>>>(s,w->q,l.q_norm,32/m.parts,nullptr,nullptr);
        rope<false><<<dim3(8/m.parts,M),64,0,st>>>(s,w->k,l.k_norm,8/m.parts,nullptr,nullptr);
        if(plan&&plan->fast_attention)fast_swa(s,c+i,w,32/m.parts,plan->scratch,st);
        else attention(s,c+i,w->q,w->k,w->v,w->attention,st,32/m.parts);
        LINEAR(l.o,w->attention,w->branch,H,Q/m.parts);
        finish(l.attention);
        rc=prepare(l.post_attn_norm,l.mlp);if(rc)return rc;
        if(o.project_pair){rc=o.project_pair(o.user,l,w,false,st);if(rc)return rc;}
        else{
            LINEAR(l.gate,w->prepared,w->gate,I/m.parts,H);
            LINEAR(l.up,w->prepared,w->up,I/m.parts,H);
            swiglu<<<M*I/m.parts/256,256,0,st>>>(w->gate,w->up);
        }
        LINEAR(l.down,w->gate,w->branch,H,I/m.parts);
        finish(l.mlp);
    }
    rms<<<M,256,0,st>>>(w->x,m.norm,w->norm);
    rc=o.head(o.user,w->norm,w->candidates,st);if(rc)return rc;
    select(m.selector,s,w->candidates,w->norm+H,w->projected,w->lattice,w->ids,st);
    return cudaGetLastError();
}
cudaError_t draft16(const Model& m,const Ops& o,State* s,Cache* c,Scratch* w,cudaStream_t st){
    return generate(m,o,s,c,w,nullptr,st);
}
cudaError_t propose(const Model& m,const Ops& o,State* s,const B* taps,Cache* c,Scratch* w,
                    Proposal plan,cudaStream_t st){
    if(!plan.scratch||(m.parts!=1&&m.parts!=2)||
       (plan.pair&&(m.parts!=2||plan.pair->size!=2||!o.conv_projection)))return cudaErrorInvalidValue;
    pad<<<M*5*H/256,256,0,st>>>(s,taps,w->taps);
    if(plan.pair&&plan.split_fc){
        auto& rank=*plan.pair;
        auto fc=*(const linear::Weight*)m.fc;
        if(fc.l.n!=H||fc.l.k!=5*H)return cudaErrorInvalidValue;
        fc.l.n/=2;
        fc.codes+=rank.id*fc.l.bytes();
        fc.meta+=rank.id*fc.l.entries();
        LINEAR(&fc,w->taps,w->prepared,H/2,5*H);
        auto rc=comm::gather_pair(rank,w->prepared,w->branch,M,H/2,st);
        if(rc)return rc;
    }else LINEAR(m.fc,w->taps,w->branch,H,5*H);
    rms<<<M,256,0,st>>>(w->branch,m.hidden_norm,w->ctx);
    if(!plan.joint){
        for(int i=0;i<5;i++){
            auto& l=m.layers[i];
            LINEAR(l.k,w->ctx,w->k,K/m.parts,H);
            LINEAR(l.v,w->ctx,w->v,K/m.parts,H);
            rope<true><<<dim3(8/m.parts,M),64,0,st>>>(s,w->k,l.k_norm,8/m.parts,w->v,c+i);
        }
    }
    return generate(m,o,s,c,w,&plan,st);
}
#undef LINEAR
}
