// Fast affine conversion for FP16 offsets in [-16,-4]. Both q+offset
// and offset-16 are exact multiples of 2^-8. The latter needs at most
// 13 significant bits, so multiplying by the 11-bit scale is exact.
// Outside that interval use the general FP32 path (including small offsets).
template<int Bit> D float affine4(U q,float2 p){
    U bits;
    if constexpr(Bit<=19)q<<=19-Bit;
    else q>>=Bit-19;
    asm("lop3.b32 %0,%1,0x00780000,0x41800000,0xea;":"=r"(bits):"r"(q));
    return __fmaf_rn(__uint_as_float(bits),p.x,p.y);
}
template<int Bit> D U affine_pair(U q,float2 p){
    float x=affine4<Bit>(q,p),y=affine4<Bit+4>(q,p);
    U v;asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(v):"f"(y),"f"(x));return v;
}
template<bool Fast> D void fragment16(const Stage<false,64>& s,float (&acc)[2][4],float2 a,float2 b){
    int warp=threadIdx.x/32,l=threadIdx.x%32,r=l/4,t=l%4;
    float2 p[2]={a,b};
    if constexpr(Fast){
        p[0].y=(p[0].y-16.f)*p[0].x;
        p[1].y=(p[1].y-16.f)*p[1].x;
    }
    float f[2][4]={};
    #pragma unroll
    for(int u=0;u<4;++u){
        #pragma unroll
        for(int h=0;h<2;++h){
            int v=u*4+h*2+t/2;
            auto x=((const uint2*)(s.a+4*avector<false>(r,v)))[t%2];
            auto y=((const uint2*)(s.a+4*avector<false>(r+8,v)))[t%2];
            #pragma unroll
            for(int j=0;j<2;++j){
                U q=s.b[warp*2+j][u*32+l];
                U q0,q1;
                if constexpr(Fast){
                    q0=h?affine_pair<16>(q,p[j]):affine_pair<0>(q,p[j]);
                    q1=h?affine_pair<24>(q,p[j]):affine_pair<8>(q,p[j]);
                }else{
                    q0=qpair(q>>(16*h),p[j]);q1=qpair(q>>(16*h+8),p[j]);
                }
                mma16(f[j],x,y,q0,q1);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<2;++j)
        #pragma unroll
        for(int z=0;z<4;++z)acc[j][z]=__fadd_rn(acc[j][z],f[j][z]);
}
template<bool Fixed,bool Swi> D void turbo_load(Stage<false,64>& s,const Job& job,Weight w,int tile,int u){
    int t=threadIdx.x,l=t%32,k=Fixed?6656:w.l.k;
    #pragma unroll
    for(int h=0;h<2;++h){
        int r=t/16+8*h,v=t%16;
        copy16(s.a+4*avector<false>(r,v),job.x+(r<job.m?r:0)*k+u*128+8*v,r<job.m);
        auto ptr=Swi&&h?job.w[1].codes:w.codes;
        copy16(s.b[t/32*2+h]+4*l,ptr+size_t(tile+(Swi?0:h))*4*k+512*u+16*l,true);
    }
}
// One extra buffer separates the incoming copy and the last reader.
// Only one CTA barrier per K128. Two groups of copies in flight.
template<bool Head16,bool Fixed=true,bool Swi=false>
__global__ void turbo16(Plan p){
    __shared__ union {Stage<false,64> pipe[3];float scores[1024];} sm;
    const auto& job=p.job;
    int block=blockIdx.x,wi=p.select(block);
    auto w=job.w[wi];
    int tile=(block*4+threadIdx.x/32)*(Swi?1:2),l=threadIdx.x%32;
    int safe=tile*8<w.l.n?tile:0;
    int G=Fixed?26:w.l.groups(),phase=Fixed?0:w.l.phase/128;
    // Only the fixed-width draft QKV grid can have unused Q partitions.
    // Keep this branch out of the variable-K O/down and head loops.
    constexpr bool qkv=Fixed&&!Head16&&!Swi;
    int parts=qkv&&job.q_split&&wi==0?job.q_split:job.split;
    int low=max(0,2*split_begin(G,parts,blockIdx.y)-phase);
    int high=min(w.l.k/128,2*split_begin(G,parts,blockIdx.y+1)-phase);
    float acc[2][4]={};
    if(!qkv||low<high)turbo_load<Fixed,Swi>(sm.pipe[low%3],job,w,safe,low);
    asm volatile("cp.async.commit_group;":::"memory");
    for(int u=low;u<high;++u){
        if(u+1<high)turbo_load<Fixed,Swi>(sm.pipe[(u+1)%3],job,w,safe,u+1);
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;":::"memory");
        auto meta=w.meta+(safe*G+(u+phase)/2)*8+l/4;
        auto other=Swi?job.w[1].meta+(safe*G+(u+phase)/2)*8+l/4:meta+G*8;
        float2 a=decode(meta[0]),b=decode(other[0]);
        bool fast=a.y>=-16&&a.y<=-4&&b.y>=-16&&b.y<=-4;
        __syncthreads();
        if(__all_sync(mask,fast))fragment16<true>(sm.pipe[u%3],acc,a,b);
        else fragment16<false>(sm.pipe[u%3],acc,a,b);
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    if constexpr(Swi){
        #pragma unroll
        for(int z=0;z<4;z++){
            int m=l/4+8*(z/2),n=8*tile+2*(l%4)+z%2;
            if(m>=job.m||n>=w.l.n)continue;
            if(job.split>1){
                partial(p,blockIdx.y,m,n,acc[0][z]);
                partial(p,blockIdx.y+job.split,m,n,acc[1][z]);
            }else p.store(m,n,swish(acc[0][z],acc[1][z],job.single_silu));
        }
    }else{
        if constexpr(Head16)__syncthreads();
        #pragma unroll
        for(int j=0;j<2;++j){
            #pragma unroll
            for(int z=0;z<4;++z){
                int m=l/4+8*(z/2),n=8*(tile+j)+2*(l%4)+z%2;
                if(m>=job.m||n>=w.l.n)continue;
                float v=acc[j][z];
                if constexpr(Head16){
                    v=rounded(v);
                    sm.scores[m*64+n%64]=v;
                    p.store(m,n,v);
                }else if(job.split>1)partial(p,blockIdx.y,m,p.offset[wi]+n,v);
                else p.store(m,p.offset[wi]+n,v);
            }
        }
        if constexpr(Head16)head_epilogue<16>(p,sm.scores);
    }
}
