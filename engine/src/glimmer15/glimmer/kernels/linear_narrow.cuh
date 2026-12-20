// Warp-level K parallelism: store one fragment per gs256 (IMMA) or
// K128 (HMMA). A CTA owns the entire reduction, including compact splits.
// No panel launch, atomics, global partials, or change in group order.
template<bool I,int Tiles,int Warps>
__global__ void narrow(Plan p){
    extern __shared__ float terms[];
    const auto& job=p.job;
    int block=blockIdx.x,wi=p.select(block),tid=threadIdx.x,l=tid%32;
    auto w=job.w[wi];
    int r=l/4,t=l%4,k=w.l.k,G=w.l.groups();
    int base=block*(job.swiglu?1:Tiles);
    int count=I?G:k/128;
    for(int part=tid/32;part<count;part+=Warps){
        int g=I?part:(part*128+w.l.phase)/256;
        int start=I?part*256-w.l.phase:part*128;
        using T=std::conditional_t<I,int,float>;
        T d[Tiles][4]={};
        float2 param[Tiles];
        #pragma unroll
        for(int j=0;j<Tiles;++j){
            auto a=j&&job.swiglu?job.w[1]:w;
            int tile=base+(job.swiglu?0:j);
            if constexpr(!I)param[j]=decode(a.meta[(tile*G+g)*8+r]);
        }
        #pragma unroll
        for(int i=0;i<(I?8:4);++i){
            int c=start+i*32;
            if(I&&U(c)>=U(k))continue;
            #pragma unroll
            for(int j=0;j<Tiles;++j){
                auto a=j&&job.swiglu?job.w[1]:w;
                int tile=base+(job.swiglu?0:j);
                U b=((const U*)a.codes)[tile*k+c+l];
                if constexpr(I){
                    auto x=(const int*)(job.a.a+r*k+c)+t;
                    mma8(d[j],x[0],x[2*k],x[4],x[2*k+4],b);
                }else{
                    #pragma unroll
                    for(int h=0;h<2;++h){
                        auto x=job.x+r*k+c+16*h+t*4;
                        U q=b>>(16*h);
                        mma16(d[j],*(const uint2*)x,*(const uint2*)(x+8*k),
                              qpair(q,param[j]),qpair(q>>8,param[j]));
                    }
                }
            }
        }
        #pragma unroll
        for(int j=0;j<Tiles;++j){
            auto a=j&&job.swiglu?job.w[1]:w;
            int tile=base+(job.swiglu?0:j);
            #pragma unroll
            for(int z=0;z<4;++z){
                float v;
                if constexpr(I){
                    auto q=decode(a.meta[(tile*G+g)*8+2*t+z%2]);
                    v=term(d[j][z],job.a.sums[(r+8*(z/2))*G+g],q);
                }else v=d[j][z];
                terms[(part*Tiles+j)*128+32*z+l]=v;
            }
        }
    }
    __syncthreads();
    if(tid>=128)return;
    int m=r+8*(tid/64),n=base*8+2*t+(tid/32)%2;
    float y[Tiles]={};
    int parts=I&&!job.compact?1:job.split;
    int first=0;
    for(int h=1;h<=parts;++h){
        int end=parts==1?count:split_begin(G,parts,h);
        if(!I&&parts>1)end=min(count,2*end-w.l.phase/128);
        float v[Tiles]={};
        #pragma unroll 4
        for(int u=first;u<end;++u){
            #pragma unroll
            for(int j=0;j<Tiles;++j)v[j]=__fadd_rn(v[j],terms[(u*Tiles+j)*128+tid]);
        }
        #pragma unroll
        for(int j=0;j<Tiles;++j)y[j]=__fadd_rn(y[j],v[j]);
        first=end;
    }
    float scale=I?float(job.a.scale[m]):1.f;
    if constexpr(Tiles==2){
        if(job.swiglu){p.store(m,n,swish(y[0]*scale,y[1]*scale,job.single_silu));return;}
        p.store(m,p.offset[wi]+n+8,y[1]*scale);
    }
    p.store(m,p.offset[wi]+n,y[0]*scale);
}

template<bool I,int Tiles> void launch_narrow(Plan p,int blocks,cudaStream_t stream){
    auto l=p.job.w[0].l;
    int bytes=512*Tiles*(I?l.groups():l.k/128);
    if(p.job.subgroup==8)narrow<I,Tiles,8><<<blocks,256,bytes,stream>>>(p);
    else narrow<I,Tiles,16><<<blocks,512,bytes,stream>>>(p);
}

// One warp per K256 group, or two groups per warp for small QKVG.
// TP4 down includes a 128-column half-group at the start or the end.
// TP2 O scales the two halves separately before the final addition.
template<int K,bool Four=false>
__global__ void group16(Plan p){
    constexpr int G=(K+255)/256;
    constexpr int warps=Four?13:G;
    __shared__ float sums[G][2][128];
    int block=blockIdx.x,wi=p.select(block),tid=threadIdx.x,l=tid%32;
    auto& job=p.job;
    auto w=job.w[wi];
    int r=l/4,t=l%4,base=block*2;
    #pragma unroll 1
    for(int g=tid/32;!Four||g<G;g+=warps){
        int start=g*256-(K==4992?w.l.phase:0);
        int d[2][4]={};
        int a0=job.a.sums[r*G+g],a1=job.a.sums[(r+8)*G+g];
        #pragma unroll
        for(int u=0;u<8;++u){
            int c=start+u*32;
            if(K==4992&&U(c)>=K)continue;
            auto x=(const int*)(job.a.a+r*K+c)+t;
            auto b=(const U*)w.codes+base*K+c+l;
            #pragma unroll
            for(int j=0;j<2;++j)mma8(d[j],x[0],x[2*K],x[4],x[2*K+4],b[j*K]);
        }
        #pragma unroll
        for(int j=0;j<2;++j){
            auto m=w.meta+((base+j)*G+g)*8+2*t;
            float2 v0=decode(m[0]),v1=decode(m[1]);
            #pragma unroll
            for(int z=0;z<4;++z)
                sums[g][j][z*32+l]=term(d[j][z],z<2?a0:a1,z%2?v1:v0);
        }
        if constexpr(!Four)break;
    }
    __syncthreads();
    if(tid>=256)return;
    for(;tid<256;tid+=32*G){
        int lane=tid%128,j=tid/128;
        int m=r+(lane/64)*8,n=p.offset[wi]+(base+j)*8+2*t+(lane/32)%2;
        float y=0,v=0;
        #pragma unroll
        for(int u=0;u<G;++u){
            v=__fadd_rn(v,sums[u][j][lane]);
            if(K==2048&&u+1==G/2){
                y=__fmul_rn(v,float(job.a.scale[m]));v=0;
            }
            if(Four&&(u+1==G/4||u+1==G/2||u+1==3*G/4)){
                y=__fadd_rn(y,v);v=0;
            }
        }
        if constexpr(Four)v=__fadd_rn(y,v);
        v=__fmul_rn(v,float(job.a.scale[m]));
        if constexpr(K==2048)v=__fadd_rn(y,v);
        p.store(m,n,v);
    }
}

// Two adjacent N8 fragments share A. Warp indices advance over K128
// in ascending order and only the final SMEM merge crosses split cuts.
template<int K>
__global__ void dual16(Plan p){
    constexpr int steps=K/128;
    int l=threadIdx.x%32,r=l/4,t=l%4;
    int tile=blockIdx.x*2;
    auto w=p.job.w[0];
    __shared__ float terms[steps][256];
    int u=threadIdx.x/32;
    {
        float2 meta[2];
        #pragma unroll
        for(int j=0;j<2;j++)meta[j]=decode(w.meta[((tile+j)*(K/256)+u/2)*8+r]);
        bool fast=__all_sync(mask,meta[0].y>=-16&&meta[0].y<=-4&&meta[1].y>=-16&&meta[1].y<=-4);
        if(fast){
            #pragma unroll
            for(int j=0;j<2;j++)meta[j].y=(meta[j].y-16.f)*meta[j].x;
        }
        float f[2][4]={};
        #pragma unroll
        for(int b=0;b<8;b++){
            int col=u*128+16*b;
            auto ptr=p.job.x+r*K+col+t*4;
            uint2 x=*(const uint2*)ptr,y=*(const uint2*)(ptr+K*8);
            #pragma unroll
            for(int j=0;j<2;j++){
                U q=((const U*)w.codes)[(tile+j)*K+u*128+b/2*32+l]>>(16*(b%2));
                U q0=fast?affine_pair<0>(q,meta[j]):qpair(q,meta[j]);
                U q1=fast?affine_pair<8>(q,meta[j]):qpair(q>>8,meta[j]);
                mma16(f[j],x,y,q0,q1);
            }
        }
        #pragma unroll
        for(int j=0;j<2;j++)
            #pragma unroll
            for(int a=0;a<4;a++)terms[u][j*128+a*32+l]=f[j][a];
    }
    __syncthreads();
    if(threadIdx.x>=256)return;
    int tid=threadIdx.x;
    float sum=0;
    #pragma unroll
    for(int g=0;g<steps;g+=2)
        sum=__fadd_rn(sum,__fadd_rn(terms[g][tid],terms[g+1][tid]));
    p.store(r+8*(tid/64%2),(tile+tid/128)*8+2*t+tid/32%2,sum);
}

// Four lanes per row collectively fetch all eight rows of a K128
// panel in one coalesced LDG.128. A is broadcast across each subgroup.
__global__ void packed_vec(Plan p){
    int block=blockIdx.x,wi=p.select(block);
    auto w=p.job.w[wi];
    int k=w.l.k,G=k/256;
    int l=threadIdx.x%32,tile=block*4+threadIdx.x/32;
    int part=blockIdx.y,parts=p.job.split;
    int low=p.job.quarters?part*(k/parts):split_begin(G,parts,part)*256;
    int high=p.job.quarters?low+k/parts:split_begin(G,parts,part+1)*256;
    float sum=0;
    for(int g=low/256;g<(high+255)/256;g++){
        auto meta=decode(w.meta[(tile*G+g)*8+l%8]);
        int v=0;
        #pragma unroll
        for(int h=0;h<2;h++){
            int col=g*256+128*h;
            if(col<low||col>=high)continue;
            auto x=(const int*)(p.job.a.a+col+l/8*32);
            auto b=(const uint4*)((const U*)w.codes+tile*k+col);
            uint4 code=b[l];
            U q[4]={code.x,code.y,code.z,code.w};
            #pragma unroll
            for(int u=0;u<4;u++)v=dp(lo(q[u]),x[u],dp(hi(q[u]),x[u+4],v));
        }
        v+=__shfl_xor_sync(mask,v,8);
        v+=__shfl_xor_sync(mask,v,16);
        sum=__fadd_rn(sum,term(v,quant_sum(p.job,0,g,G,k),meta));
    }
    if(l<8){
        int n=p.offset[wi]+tile*8+l;
        if(parts>1)partial(p,part,0,n,sum);
        else p.store(0,n,__fmul_rn(sum,float(p.job.a.scale[0])));
    }
}

// Each cooperative CTA holds four interleaved N32 tiles. Reuse the IMMA
// swizzle, hold four N32 results in registers and exchange only row peaks.
// The first grid barrier also orders the initialization of group sums.
constexpr int ffn_ctas=19968/128;
__global__ void __launch_bounds__(128,2) swiglu_quant(Job j,A8 dst,float *peaks){
    __shared__ union {Stage<true,64> pipe[4];unsigned top[16];} sm;
    int tid=threadIdx.x,l=tid%32,r=l/4,t=l%4,warp=tid/32;
    auto gate=j.w[0],up=j.w[1];
    bf held[4][4]={};
    if(blockIdx.x<16&&tid<78)dst.sums[blockIdx.x*78+tid]=0;
    #pragma unroll 1
    for(int step=0;step<4;step++){
        int base=(blockIdx.x+step*ffn_ctas)*4;
        int tile=base+warp;
        int dots[2][4]={};
        float acc[2][4]={};
        float2 unused[2]={};
        #pragma unroll
        for(int i=0;i<2;i++){
            fetch(sm.pipe[i],j,gate,up,base,128*i);
            asm volatile("cp.async.commit_group;":::"memory");
        }
        #pragma unroll 1
        for(int u=0;u<52;u++){
            if(u+2<52)fetch(sm.pipe[(u+2)%4],j,gate,up,base,128*(u+2));
            asm volatile("cp.async.commit_group; cp.async.wait_group 2;":::"memory");
            __syncthreads();
            accumulate(sm.pipe[u%4],dots,acc,unused);
            if(u%2){
                int g=u/2;
                int a=j.a.sums[r*26+g],b=j.a.sums[(r+8)*26+g];
                #pragma unroll
                for(int h=0;h<2;h++){
                    auto m=(h?up:gate).meta+(tile*26+g)*8+t*2;
                    auto scale0=decode(m[0]),scale1=decode(m[1]);
                    #pragma unroll
                    for(int z=0;z<4;z++){
                        acc[h][z]=__fadd_rn(acc[h][z],term(dots[h][z],z<2?a:b,z%2?scale1:scale0));
                        dots[h][z]=0;
                    }
                }
            }
        }
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        #pragma unroll
        for(int z=0;z<4;z++){
            float a=float(j.a.scale[r+z/2*8]);
            #pragma unroll
            for(int b=0;b<3;b++)held[b][z]=held[b+1][z];
            held[3][z]=bf(swish(acc[0][z]*a,acc[1][z]*a,j.single_silu));
        }
    }
    if(tid<16)sm.top[tid]=0;
    __syncthreads();
    #pragma unroll
    for(int h=0;h<2;h++){
        float a=0;
        #pragma unroll
        for(int i=0;i<4;i++){
            a=fmaxf(a,fabsf(float(held[i][2*h])));
            a=fmaxf(a,fabsf(float(held[i][2*h+1])));
        }
        a=fmaxf(a,__shfl_xor_sync(mask,a,1));
        a=fmaxf(a,__shfl_xor_sync(mask,a,2));
        if(!t)atomicMax(sm.top+r+8*h,__float_as_uint(a));
    }
    __syncthreads();
    if(tid<16)peaks[tid*ffn_ctas+blockIdx.x]=__uint_as_float(sm.top[tid]);
    cooperative_groups::this_grid().sync();
    #pragma unroll
    for(int h=0;h<4;h++){
        int row=warp+4*h;
        float mx=0;
        #pragma unroll
        for(int i=l;i<ffn_ctas;i+=32)mx=fmaxf(mx,peaks[row*ffn_ctas+i]);
        unsigned top=__reduce_max_sync(mask,__float_as_uint(mx));
        if(!l)sm.top[row]=top;
    }
    __syncthreads();
    #pragma unroll
    for(int h=0;h<2;h++){
        int row=r+8*h;
        half scale=__float2half_rn(fmaxf(__uint_as_float(sm.top[row])*(1.f/127),0x1p-24f));
        if(!blockIdx.x&&!warp&&!t)dst.scale[row]=scale;
        #pragma unroll
        for(int i=0;i<4;i++){
            int c=(blockIdx.x+i*ffn_ctas)*32+warp*8+2*t;
            int a=min(127,max(-127,__float2int_rn(__fdiv_rn(float(held[i][2*h]),float(scale)))));
            int b=min(127,max(-127,__float2int_rn(__fdiv_rn(float(held[i][2*h+1]),float(scale)))));
            *(char2*)(dst.a+row*19968+c)=make_char2(a,b);
            int sum=a+b;
            sum+=__shfl_xor_sync(mask,sum,1);
            sum+=__shfl_xor_sync(mask,sum,2);
            if(!t)atomicAdd(dst.sums+row*78+c/256,sum);
        }
    }
}

// Four warps, each with one entire canonical TP partition. The two
// half-groups on adjacent down shards must use different activation sums.
template<int K>
__global__ void panel_quarters(Plan p,const int4 *panel){
    constexpr int G=K/256;
    constexpr bool down=K==19968;
    int l=threadIdx.x%32,r=l/4,t=l%4,part=threadIdx.x/32;
    int block=blockIdx.x,wi=p.select(block);
    auto w=p.job.w[wi];
    auto codes=(const U*)w.codes+block*2*K+l;
    int first=part*G/4,last=((part+1)*G+(down?3:0))/4;
    int edge=19+part/2*39;
    float total[2][4]={};
    #pragma unroll 1
    for(int g=first;g<last;g++){
        int d[2][4]={};
        int a0=p.job.a.sums[r*G+g],a1=p.job.a.sums[(r+8)*G+g];
        if(down&&g==edge){
            int s0=0,s1=0;
            #pragma unroll
            for(int i=0;i<4;i++){
                int c=edge*256+(part%2)*128+i*32;
                int4 v=panel[c+l];
                mma8(d[0],v.x,v.y,v.z,v.w,codes[c]);
                mma8(d[1],v.x,v.y,v.z,v.w,codes[c+K]);
                s0=dp(v.x,0x01010101,dp(v.z,0x01010101,s0));
                s1=dp(v.y,0x01010101,dp(v.w,0x01010101,s1));
            }
            #pragma unroll
            for(int i=1;i<=2;i*=2){
                s0+=__shfl_xor_sync(mask,s0,i);
                s1+=__shfl_xor_sync(mask,s1,i);
            }
            a0=s0;a1=s1;
        }else{
            #pragma unroll
            for(int i=0;i<8;i++){
                int c=g*256+i*32;
                int4 v=panel[c+l];
                mma8(d[0],v.x,v.y,v.z,v.w,codes[c]);
                mma8(d[1],v.x,v.y,v.z,v.w,codes[c+K]);
            }
        }
        #pragma unroll
        for(int j=0;j<2;j++){
            auto m=w.meta+((block*2+j)*G+g)*8+2*t;
            auto u=decode(m[0]),v=decode(m[1]);
            #pragma unroll
            for(int z=0;z<4;z++){
                float f=term(d[j][z],z<2?a0:a1,z%2?v:u);
                total[j][z]=__fadd_rn(total[j][z],f);
            }
        }
    }
    __shared__ float sums[4][2][128];
    #pragma unroll
    for(int j=0;j<2;j++){
        #pragma unroll
        for(int z=0;z<4;z++)sums[part][j][l+z*32]=total[j][z];
    }
    __syncthreads();
    int m=r+part/2*8;
    float scale=float(p.job.a.scale[m]);
    #pragma unroll
    for(int j=0;j<2;j++){
        float a[4];
        #pragma unroll
        for(int i=0;i<4;i++){
            float v=sums[i][j][threadIdx.x];
            a[i]=K!=6656?__fmul_rn(scale,v):v;
        }
        float x=__fadd_rn(a[0],a[1]);
        float y=K!=6656?__fadd_rn(x,__fadd_rn(a[2],a[3])):
                     __fmul_rn(scale,__fadd_rn(__fadd_rn(x,a[2]),a[3]));
        int n=(block*2+j)*8+t*2+part%2;
        p.store(m,p.offset[wi]+n,y);
    }
}
