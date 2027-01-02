// Include in strata::kernels. All rows must be full 16-row tiles. The dispatcher checks the image,
// address spaces and geometry before capture. Each half of a pair owns a distinct staging plane.
namespace paired_q8 {
struct alignas(16) Stage {
    uint8_t w[16][272];
    uint8_t x[32][304];
};
static_assert(4*sizeof(Stage)==56320);
template<int K>
__global__ void __launch_bounds__(1024,1)
paired_w32(const uint8_t* w0,float* y0,int n0,const uint8_t* w1,float* y1,int n1,
           const uint8_t* w2,float* y2,int n2,const uint8_t* x,int cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(K==2048 || K==4096);
    extern __shared__ __align__(16) unsigned char space[];
    auto* buf=reinterpret_cast<Stage*>(space);
    const int tid=threadIdx.x, warp=tid>>5, kw=warp&7, tw=warp>>3;
    const int g=(tid>>2)&7, tig=tid&3, t0=tw*8+2*tig;
    int row0=16*int(blockIdx.x);
    const uint8_t* w=w0;
    float* y=y0;
    int rows=n0;
    if(row0>=n0+n1){row0-=n0+n1;w=w2;y=y2;rows=n2;}
    else if(row0>=n0){row0-=n0;w=w1;y=y1;rows=n1;}
    constexpr int count=K/2048;
    auto stage=[&](int step){
        const int sub=step/count+8*(step%count);
        const int plane=2*(step&1);
        if(tid<272){
            const int r=tid/17, off=16*(tid%17);
            const uint8_t* src=w+(row0+r)*(K/32*34)+off+sub*272;
            #pragma unroll
            for(int j=0;j<2;j++){
                unsigned dest=unsigned(__cvta_generic_to_shared(&buf[plane+j].w[r][off]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dest),"l"(src+j*1088):"memory");
            }
        }else if(tid>=448){
            const int col=(tid-448)/18,off=16*((tid-448)%18);
            const uint8_t* src=col<cols?x+col*(K/32*36)+off+sub*288:x;
            #pragma unroll
            for(int j=0;j<2;j++){
                unsigned dest=unsigned(__cvta_generic_to_shared(&buf[plane+j].x[col][off]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(dest),"l"(src+j*1152),"r"(col<cols?16:0):"memory");
            }
        }
        asm volatile("cp.async.commit_group;":::"memory");
    };
    pdl_wait();
    pdl_trigger();
    stage(0);
    float sum[4][4]={},part[4][4]={};
    auto consume=[&](int plane){
        const auto& s=buf[plane];
        auto scale=[](const uint8_t* p){return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));};
        const uint8_t *a=s.w[g]+34*kw,*b=s.w[g+8]+34*kw;
        float dx=scale(s.x[t0]+36*kw),dy=scale(s.x[t0+1]+36*kw);
        float scales[4]={scale(a)*dx,scale(a)*dy,scale(b)*dx,scale(b)*dy};
        #pragma unroll
        for(int half=0;half<2;half++){
            const int u=4*half+tig;
            auto load=[&](const uint8_t* p){
                if(kw&1)return *reinterpret_cast<const unsigned*>(p+2+4*u);
                auto q=reinterpret_cast<const unsigned*>(p);
                return __funnelshift_r(q[u],q[u+1],16);
            };
            unsigned top=load(a),bottom=load(b),in=*reinterpret_cast<const unsigned*>(s.x[tw*8+g]+36*kw+4+4*u);
            #pragma unroll
            for(int h=0;h<2;h++){
                int d[4];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                             "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                             :"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
                             :"r"((tig>>1)==h?top:0u),"r"((tig>>1)==h?bottom:0u),"r"(in),"r"(0));
                #pragma unroll
                for(int r=0;r<4;r++)part[half*2+h][r]+=scales[r]*(__int_as_float(d[r]+0x4b400000)-12582912.f);
            }
        }
    };
    #pragma unroll 1
    for(int step=0;step<4*count;step++){
        if(step+1<4*count){
            stage(step+1);
            asm volatile("cp.async.wait_group 1;":::"memory");
        }else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        consume(2*(step&1));
        consume(2*(step&1)+1);
        if((step+1)%count==0){
            #pragma unroll
            for(int t=0;t<4;t++){
                #pragma unroll
                for(int r=0;r<4;r++){
                    sum[t][r]=step<count?part[t][r]:sum[t][r]+part[t][r];
                    part[t][r]=0.f;
                }
            }
        }
        __syncthreads();
    }
    auto* red=reinterpret_cast<float (*)[4][512]>(space);
    const int addr=(16*t0+g)^(tig<<3);
    #pragma unroll
    for(int t=0;t<4;t++){
        red[kw][t][addr]=sum[t][0];
        red[kw][t][addr^16]=sum[t][1];
        red[kw][t][addr^8]=sum[t][2];
        red[kw][t][addr^24]=sum[t][3];
    }
    __syncthreads();
    if(tid<16*cols){
        int col=tid>>4,idx=tid^((col&6)<<2);
        float c[4];
        #pragma unroll
        for(int t=0;t<4;t++){
            c[t]=((red[0][t][idx]+red[4][t][idx])+(red[2][t][idx]+red[6][t][idx]))+
                 ((red[1][t][idx]+red[5][t][idx])+(red[3][t][idx]+red[7][t][idx]));
        }
        y[col*rows+row0+(tid&15)]=(c[0]+c[2])+(c[1]+c[3]);
    }
#endif
}
template<int K> bool prepare(){
    cudaFuncAttributes a{};
    if(cudaFuncGetAttributes(&a,paired_w32<K>)!=cudaSuccess || a.binaryVersion!=120 ||
       a.maxThreadsPerBlock<1024 || cudaFuncSetAttribute(paired_w32<K>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536)!=cudaSuccess){
        (void)cudaGetLastError();return false;
    }
    return true;
}
inline bool run(const void* x,int k,int t,const void* w0,float* y0,int n0,
                 const void* w1,float* y1,int n1,const void* w2,float* y2,int n2,void* stream){
    if(k!=2048 && k!=4096)return false;
    if(t<17 || t>32 || n0<=0 || n1<0 || n2<0 || ((n0|n1|n2)&15))return false;
    launch_pdl(k==2048?paired_w32<2048>:paired_w32<4096>,dim3((n0+n1+n2)/16),dim3(1024),65536,
           static_cast<cudaStream_t>(stream),static_cast<const uint8_t*>(w0),y0,n0,
           static_cast<const uint8_t*>(w1),y1,n1,static_cast<const uint8_t*>(w2),y2,n2,
           static_cast<const uint8_t*>(x),t);
    return true;
}
}
