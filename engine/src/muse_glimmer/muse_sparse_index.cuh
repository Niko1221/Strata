#pragma once
#include "muse_index.cuh"

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
namespace strata::muse_glimmer {

// Absolute position on a direct launch. During graph replay the base is
// read from the device, and offset is the row inside the captured batch.
struct MusePageWindow {
    int offset;
    const int* cursor = nullptr;
    __device__ int pos() const { return offset + (cursor ? *cursor : 0); }
    __device__ int pages() const { return (pos()+1)/4; }
};

// One CTA per 128-element vector. Keep the serial square-sum order and
// the key's four quarter-contributions identical to muse_index_update.
static __global__ void muse_active_update(float* qk, float* keys, const float* norms,
                                           MusePageWindow window, float eps, float* partial = nullptr) {
    int pos=window.pos();
    const int h=blockIdx.x, d=threadIdx.x;
    float* out;
    float v;
    if (h==4) {
        out=keys+(pos/4)*128;
        v=__fadd_rn(pos%4 ? out[d] : 0.f,__fmul_rn(qk[512+d],.25f));
        if (partial) partial[d]=v;
        if (pos%4!=3) { out[d]=v; return; }
        pos-=3;
        norms+=128;
    } else {
        if (pos<2051) return;
        out=qk+h*128;
        v=out[d];
    }
    __shared__ float tmp[128], scale;
    tmp[d]=__fmul_rn(v,v);
    __syncthreads();
    if (d==0) {
        float sq=0;
#pragma unroll 8
        for (int i=0;i<128;++i) sq=__fadd_rn(sq,tmp[i]);
        scale=1.f/sqrtf(sq/128.f+eps);
    }
    __syncthreads();
    v*=scale*(1.f+norms[d]);
    tmp[d]=v;
    __syncthreads();
    if (d<32) {
        const double angle=pos*pow(1e7,-d/32.);
        const float c=float(cos(angle)), s=float(sin(angle));
        out[d]=__fsub_rn(__fmul_rn(v,c),__fmul_rn(tmp[d+32],s));
        out[d+32]=__fadd_rn(__fmul_rn(v,s),__fmul_rn(tmp[d+32],c));
    } else if (d>=64) out[d]=v;
}

// Parallelize independent key norms and the four query heads. The
// conservative movement bound and its accumulation order are unchanged.
static __global__ void muse_active_cone(MuseCone* cone, const float* q,
                                         const float* keys, MusePageWindow window) {
    const int t=threadIdx.x, pages=window.pages();
    __shared__ double maxima[128], moved[4], sizes[4];
    if (pages>cone->pages) {
        double peak=0;
        for (int p=cone->pages+t;p<pages;p+=128) {
            double sq=0;
            for (int j=0;j<128;++j) {
                const double x=keys[p*128+j];
                sq+=x*x;
            }
            peak=isfinite(sq) ? fmax(peak,sqrt(sq)) : INFINITY;
        }
        maxima[t]=peak;
        __syncthreads();
        for (int delta=64;delta;delta/=2) {
            if (t<delta) maxima[t]=fmax(maxima[t],maxima[t+delta]);
            __syncthreads();
        }
        if (!t) cone->max_norm=fmax(cone->max_norm,maxima[0]);
    }
    if (t<4) {
        double sq=0,a=0,b=0;
        for (int j=128*t;j<128*(t+1);++j) {
            const double x=q[j],y=cone->previous[j];
            sq+=(x-y)*(x-y); a+=x*x; b+=y*y;
            cone->previous[j]=q[j];
        }
        moved[t]=sqrt(sq);
        sizes[t]=sqrt(a)+sqrt(b);
    }
    __syncthreads();
    if (!t) {
        double movement=0, magnitude=0;
        for (int i=0;i<4;++i) {
            movement+=moved[i];
            magnitude+=sizes[i];
        }
        const double radius=cone->max_norm*(movement+0.00004*magnitude)+1e-30;
        cone->cutoff=isfinite(radius) && isfinite(cone->tau) && magnitude*cone->max_norm<1e37
                    ? double(cone->tau)-2*radius : -1.;
    }
}

// Four warps share 32 contiguous keys. A lane evaluates one page for
// one head in original dot-product order. The extra column avoids a
// bank conflict when consecutive lanes read the same component.
static __global__ void muse_active_scores(const float* q, const float* keys, uint64_t* ranks,
                                           MusePageWindow window, MuseCone* cone, float* last) {
    const int pages=window.pages(), base=32*blockIdx.x;
    if (base>=pages) return;
    const int h=threadIdx.x/32, lane=threadIdx.x%32, i=base+lane;
    __shared__ int live[32];
    __shared__ float tile[32][129], sum[4][32];
    if (!h) {
        const bool skip=cone && i<pages && i<cone->pages && last[i]>=0 && last[i]<cone->cutoff;
        live[lane]=i<pages && !skip;
        if (skip) {
            last[i]=-1;
            ranks[i]=0;
            atomicAdd(&cone->skipped,1u);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k=h;k<32;k+=4) {
        if (!live[k]) continue;
        float4 v=reinterpret_cast<const float4*>(keys)[(base+k)*32+lane];
        tile[k][4*lane]=v.x;
        tile[k][4*lane+1]=v.y;
        tile[k][4*lane+2]=v.z;
        tile[k][4*lane+3]=v.w;
    }
    __syncthreads();
    if (live[lane]) {
        float dot=0;
#pragma unroll 8
        for (int j=0;j<128;++j)
            dot=__fadd_rn(dot,__fmul_rn(q[h*128+j],tile[lane][j]));
        sum[h][lane]=fmaxf(0.f,dot);
    }
    __syncthreads();
    if (!h && live[lane]) {
        float score=0;
        for (int j=0;j<4;++j) score=__fadd_rn(score,sum[j][lane]);
        if (cone) last[i]=score;
        ranks[i]=(uint64_t(__float_as_uint(score))<<32) | ~uint32_t(i);
    }
}

// Select 512 completed pages and always include the open page. Aggregate
// matching digits within a warp. Once all float bits are known, a whole
// final bin needs no more tie-breaking. Earlier pages still win ties.
static __global__ void muse_active_mask(const uint64_t* ranks, uint8_t* mask,
                                        MusePageWindow window, MuseCone* cone, int* ids = nullptr) {
    const int t=threadIdx.x,pages=window.pages();
    if (pages<=512) {
        for (int i=t;i<=pages;i+=blockDim.x) mask[i]=1;
        return;
    }
    __shared__ int bins[16],remaining,done;
    __shared__ uint64_t prefix;
    if (!t) { prefix=0; remaining=512; mask[pages]=1; }
    uint64_t known=0;
    for (int bit=60;bit>=0;bit-=4) {
        if (t<16) bins[t]=0;
        __syncthreads();
        for (int i=t;i<pages;i+=blockDim.x) {
            if ((ranks[i]&known)!=prefix) continue;
            const int digit=int((ranks[i]>>bit)&15);
#if __CUDA_ARCH__ >= 700
            const unsigned peers=__match_any_sync(__activemask(),digit);
            if ((t&31)==__ffs(peers)-1) atomicAdd(&bins[digit],__popc(peers));
#else
            atomicAdd(&bins[digit],1);
#endif
        }
        __syncthreads();
        if (!t) {
            int digit=15;
            while (remaining>bins[digit]) remaining-=bins[digit--];
            prefix |= uint64_t(digit)<<bit;
            done=bit<=32 && remaining==bins[digit];
        }
        known |= uint64_t(15)<<bit;
        __syncthreads();
        if (done) break;
    }
    if (!t && cone) {
        cone->pages=pages;
        cone->tau=__uint_as_float(unsigned(prefix>>32));
    }
    if (!ids) {
        for (int i=t;i<pages;i+=blockDim.x) mask[i]=ranks[i]>=prefix;
        return;
    }
    // Stable compaction in page order. Earlier positions must enter the
    // online softmax first, even when their selection score is lower.
    __shared__ int counts[8];
    const int warp=t/32, lane=t%32;
    int start=0;
    for (int base=0;base<pages;base+=256) {
        const int i=base+t;
        const bool take=i<pages && ranks[i]>=prefix;
        if (i<pages) mask[i]=take;
        const unsigned bits=__ballot_sync(0xffffffffu,take);
        if (!lane) counts[warp]=__popc(bits);
        __syncthreads();
        int before=__popc(bits&((1u<<lane)-1u));
#pragma unroll
        for (int w=0;w<8;++w) {
            if (w<warp) before+=counts[w];
        }
        if (take) ids[start+before]=i;
#pragma unroll
        for (int w=0;w<8;++w) start+=counts[w];
        __syncthreads();
    }
}

inline void active_select(const float* q, const float* keys, uint64_t* ranks, uint8_t* mask,
                          MusePageWindow window, size_t page_limit, MuseCone* cone, float* scores,
                          cudaStream_t stream, int* ids = nullptr) {
    if (cone) muse_active_cone<<<1,128,0,stream>>>(cone,q,keys,window);
    muse_active_scores<<<unsigned((page_limit+31)/32),128,0,stream>>>(q,keys,ranks,window,cone,scores);
    muse_active_mask<<<1,256,0,stream>>>(ranks,mask,window,cone,ids);
}

// Index state is causal. Each row keeps its own mask, so all attention
// heads and rows can consume the completed masks in one parallel launch.
// The caller admits batches entirely beyond the first 513 complete pages.
inline void active_select_rows(float* projected, float* keys, const float* norms, int pos, int rows,
                               float eps, const int* cursor, uint64_t* ranks, uint8_t* masks,
                               size_t stride, MuseCone* cone, float* scores, cudaStream_t stream, int* ids=nullptr,
                               float* partial=nullptr) {
    for (int j=0;j<rows;++j) {
        float* row=projected+640*j;
        const MusePageWindow w{cursor ? j : pos+j,cursor};
        muse_active_update<<<5,128,0,stream>>>(row,keys,norms,w,eps,partial ? partial+128*j : nullptr);
        active_select(row,keys,ranks,masks+size_t(j)*stride,w,stride,cone,scores,stream,ids ? ids+512*j : nullptr);
    }
}

}  // namespace strata::muse_glimmer
#endif
