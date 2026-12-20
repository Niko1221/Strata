// M64 x N64 or single-warp M32 x N32 CTA. Keep B in its
// on-disk N8/K32 order and reuse each dequantized fragment twice.
// Interleave gate/up tiles in shared memory for the paired epilogue.
template<bool I,int R> struct PrefillStage {
    alignas(16) U a[R*(I?16:32)];
    alignas(16) U b[R/8][64];
};
template<bool I> D int avec64(int r,int v){
    return I?4*r+(v^((r/2)&3)):8*r+(v^(r&7));
}
template<bool I,int R> D void fetch64(PrefillStage<I,R>& s,const Job& j,Weight w,int base,int col){
    constexpr int V=I?4:8;
    constexpr int Threads=R==64?128:32;
    int t=threadIdx.x;
    #pragma unroll
    for(int i=0;i<R*V;i+=Threads){
        int r=(i+t)/V,v=t%V;
        auto dst=s.a+4*avec64<I>(r,v);
        int x=(blockIdx.z*R+r)*w.l.k+col;
        if constexpr(I)copy16(dst,j.a.a+x+16*v,true);
        else copy16(dst,j.x+x+8*v,true);
    }
    #pragma unroll
    for(int v=t;v<R*2;v+=Threads){
        int tile=base+(j.swiglu?v/32:v/16);
        auto b=(j.swiglu&&(v&16))?j.w[1].codes:w.codes;
        bool ok=tile<w.l.tiles();
        copy16(s.b[v/16]+4*(v%16),b+(ok?size_t(tile)*w.l.k*4:0)+4*col+16*(v%16),ok);
    }
}
D uint4 load_i8(const U* a,int row,int v){
    int l=threadIdx.x%32;
    U ptr=U(__cvta_generic_to_shared(a+4*avec64<true>(row+l%16,v+l/16)));
    uint4 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 :"=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w):"r"(ptr));
    return x;
}
template<bool I,int Stages,int R>
__global__ void prefill(Plan p){
    __shared__ PrefillStage<I,R> pipe[Stages];
    int block=blockIdx.x,wi=p.select(block);
    const auto& job=p.job;
    auto w=job.w[wi];
    int k=w.l.k,G=w.l.groups(),phase=w.l.phase;
    int warp=threadIdx.x/32,l=threadIdx.x%32,r=l/4,t=l%4;
    int base=block*(job.swiglu?R/16:R/8),local=base+(warp%2)*(job.swiglu?2:4);
    int row=32*(warp/2),m0=blockIdx.z*R+row+r;
    int first=split_begin(G,job.split,blockIdx.y),last=split_begin(G,job.split,blockIdx.y+1);
    int low=max(0,first*256-phase),high=min(k,last*256-phase);
    if(job.quarters){
        low=blockIdx.y*(k/job.split);high=low+k/job.split;
    }
    float acc[2][4][4]={};
    using Dot=std::conditional_t<I,int,float>;
    Dot dots[2][4][4]={};
    #pragma unroll
    for(int u=0;u<Stages-1;++u){
        if(low+64*u<high)fetch64(pipe[u],job,w,base,low+64*u);
        asm volatile("cp.async.commit_group;":::"memory");
    }
    for(int col=low,stage=0;col<high;col+=64,stage=(stage+1)%Stages){
        int ahead=col+64*(Stages-1);
        if(ahead<high)fetch64(pipe[(stage+Stages-1)%Stages],job,w,base,ahead);
        asm volatile("cp.async.commit_group; cp.async.wait_group %0;"::"n"(Stages-1):"memory");
        if constexpr(R==64)__syncthreads();else __syncwarp();
        const auto& s=pipe[stage];
        int g=(col+phase)/256;
        #pragma unroll
        for(int u=0;u<2;++u){
            uint4 a[2];
            if constexpr(I){
                #pragma unroll
                for(int h=0;h<2;++h)a[h]=load_i8(s.a,row+h*16,u*2);
            }
            #pragma unroll
            for(int j=0;j<4;++j){
                U b=s.b[(warp%2)*4+j][u*32+l];
                if constexpr(I){
                    #pragma unroll
                    for(int h=0;h<2;++h)mma8(dots[h][j],a[h].x,a[h].y,a[h].z,a[h].w,b);
                }else{
                    int tile=local+(job.swiglu?j/2:j);
                    auto meta=job.swiglu&&(j&1)?job.w[1].meta:w.meta;
                    auto param=decode(meta[((tile<w.l.tiles()?tile:0)*G+g)*8+r]);
                    #pragma unroll
                    for(int d=0;d<2;++d){
                        U q=b>>(16*d),b0=qpair(q,param),b1=qpair(q>>8,param);
                        int v=u*4+d*2+t/2;
                        #pragma unroll
                        for(int h=0;h<2;++h){
                            int x=row+16*h+r;
                            auto a0=((const uint2*)(s.a+4*avec64<false>(x,v)))[t%2];
                            auto a1=((const uint2*)(s.a+4*avec64<false>(x+8,v)))[t%2];
                            mma16(dots[h][j],a0,a1,b0,b1);
                        }
                    }
                }
            }
        }
        if(I?((col+phase+64)%256==0||col+64==high):((col+64)%128==0)){
            #pragma unroll
            for(int j=0;j<4;++j){
                int tile=local+(job.swiglu?j/2:j);
                if(tile>=w.l.tiles())continue;
                float2 v[2];
                if constexpr(I){
                    auto meta=job.swiglu&&(j&1)?job.w[1].meta:w.meta;
                    v[0]=decode(meta[(tile*G+g)*8+2*t]);v[1]=decode(meta[(tile*G+g)*8+2*t+1]);
                }
                #pragma unroll
                for(int h=0;h<2;++h){
                    #pragma unroll
                    for(int z=0;z<4;++z){
                        int m=m0+16*h+8*(z/2),n=tile*8+2*t+z%2;
                        float x;
                        if constexpr(I)x=term(dots[h][j][z],quant_sum(job,m,g,G,k),v[z%2]);
                        else x=dots[h][j][z];
                        if(I&&job.split>1&&!job.compact){
                            if(n<w.l.n)partial(p,g+(job.swiglu?(j%2)*G:0),m,p.offset[wi]+n,x);
                        }else acc[h][j][z]=__fadd_rn(acc[h][j][z],x);
                        dots[h][j][z]=0;
                    }
                }
            }
        }
        // The oldest buffer is reused by the next fetch.
        if constexpr(R==64)__syncthreads();else __syncwarp();
    }
    if(I&&job.split>1&&!job.compact)return;
    #pragma unroll
    for(int h=0;h<2;++h){
        #pragma unroll
        for(int z=0;z<4;++z){
            int m=m0+16*h+8*(z/2);
            float scale=I?float(job.a.scale[m]):1.f;
            #pragma unroll
            for(int j=0;j<4;++j){
                int n=(local+(job.swiglu?j/2:j))*8+2*t+z%2;
                if(n>=w.l.n)continue;
                float x=acc[h][j][z];
                if(job.split>1)partial(p,blockIdx.y+(job.swiglu?(j%2)*job.split:0),m,p.offset[wi]+n,x);
                else if(!job.swiglu)p.store(m,p.offset[wi]+n,x*scale);
                else if(j%2==0)p.store(m,n,swish(x*scale,acc[h][j^1][z]*scale,job.single_silu));
            }
        }
    }
}

// Aligned gs256 path. Each CTA owns a complete M64 x N64 output tile.
// Four K64 buffers leave one free while three copy groups are in flight.
// No split scratch and only one barrier per K64. For K4992 pad just
// the schedule, not the operands: the missing half group has no copies
// and no MMAs. Empty commits preserve the wait_group distance.
template<bool Pair,bool Edge=false,bool Partition=false>
__global__ void aligned_prefill(Plan p){
    __shared__ PrefillStage<true,64> pipe[4];
    const auto& job=p.job;
    int block=blockIdx.x,wi=p.select(block);
    auto w=job.w[wi];
    int k=w.l.k,G=Edge?w.l.groups():k/256,phase=Edge?w.l.phase:0;
    // Preserve the exact compact FP32 partition order (including half
    // groups for the canonical 4992-column row-parallel slices).
    int lo=0,hi=k,first=0,last=G;
    if constexpr(Partition){
        if(job.quarters){
            lo=blockIdx.y*(k/job.split);hi=lo+k/job.split;
            first=lo/256;last=(hi+255)/256;
        }else{
            first=split_begin(G,job.split,blockIdx.y);
            last=split_begin(G,job.split,blockIdx.y+1);
            lo=first*256;hi=last*256;
        }
    }
    int warp=threadIdx.x/32,l=threadIdx.x%32,r=l/4,t=l%4;
    int base=block*(Pair?4:8),local=base+(warp%2)*(Pair?2:4);
    int row=32*(warp/2),m0=blockIdx.z*64+row+r;
    float acc[2][4][4]={};
    #pragma unroll
    for(int i=0;i<2;++i){
        if(first*256-phase>=lo)fetch64(pipe[i],job,w,base,first*256-phase+i*64);
        asm volatile("cp.async.commit_group;":::"memory");
    }
    for(int g=first;g<last;++g){
        int dots[2][4][4]={};
        #pragma unroll
        for(int step=0;step<4;++step){
            int pos=g*256+step*64-phase;
            if(pos+128<hi)fetch64(pipe[(step+2)%4],job,w,base,pos+128);
            asm volatile("cp.async.commit_group; cp.async.wait_group 2;":::"memory");
            __syncthreads();
            if((Edge||Partition)&&(pos<lo||pos>=hi))continue;
            const auto& s=pipe[step];
            #pragma unroll
            for(int u=0;u<2;++u){
                uint4 x=load_i8(s.a,row,u*2),y=load_i8(s.a,row+16,u*2);
                #pragma unroll
                for(int j=0;j<4;++j){
                    U b=s.b[(warp%2)*4+j][u*32+l];
                    mma8(dots[0][j],x.x,x.y,x.z,x.w,b);
                    mma8(dots[1][j],y.x,y.y,y.z,y.w,b);
                }
            }
        }
        #pragma unroll
        for(int j=0;j<4;++j){
            int tile=local+(Pair?j/2:j);
            auto meta=(Pair&&(j&1)?job.w[1].meta:w.meta)+(tile*G+g)*8+2*t;
            float2 a=decode(meta[0]),b=decode(meta[1]);
            #pragma unroll
            for(int h=0;h<2;++h)
                #pragma unroll
                for(int z=0;z<4;++z){
                    int m=m0+16*h+8*(z/2);
                    float x=term(dots[h][j][z],Partition?quant_sum(job,m,g,G,k):job.a.sums[m*G+g],z%2?b:a);
                    acc[h][j][z]=__fadd_rn(acc[h][j][z],x);
                }
        }
    }
    #pragma unroll
    for(int h=0;h<2;++h)
        #pragma unroll
        for(int z=0;z<4;++z){
            int m=m0+16*h+8*(z/2);
            float scale=float(job.a.scale[m]);
            #pragma unroll
            for(int j=0;j<4;j+=Pair?2:1){
                int n=(local+(Pair?j/2:j))*8+2*t+z%2;
                float x=acc[h][j][z]*scale;
                if constexpr(Pair)x=swish(x,acc[h][j+1][z]*scale,job.single_silu);
                if constexpr(Partition)
                    partial(p,blockIdx.y,m,p.offset[wi]+n,acc[h][j][z]);
                else p.store(m,p.offset[wi]+n,x);
            }
        }
}
