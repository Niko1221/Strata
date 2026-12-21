#pragma once
#include "muse_draft.hpp"
#include <cuda_runtime.h>

namespace strata::muse_glimmer::draft {
struct Candidate {
    int id, count, length, lag, pairs, nearest;
    float prior;
};
struct Prediction {
    int32_t ids[rows];
    float margin;
    int offered;
};
struct Scratch {
    int32_t tokens[window+rows];
    Candidate c[slots];
    int lags[48];
    float x[slots][features], score[slots];
    int count, seen, longest;
    float support;
};

// Gather matches newest first. Overlaps are causal because each attention
// position points to a token already in this request's prefix or draft.
__device__ inline void gather(Scratch& s, const Network& net, int n, int vocabulary) {
    int lane = int(threadIdx.x) & 31;
    const int last = s.tokens[n-1];
    const int start = n > window ? n-window : 0;
    int m = 0;
    for (int base=1; base<n-start && m<48; base+=32) {
        int lag = base + lane;
        bool ok = lag<n-start && s.tokens[n-1-lag]==last;
        unsigned mask = __ballot_sync(0xffffffffu,ok);
        int rank = m + __popc(mask & ((1u<<lane)-1));
        if (ok && rank<48) s.lags[rank] = lag;
        m += __popc(mask);
    }
    __syncwarp();
    if (lane) return;
    s.c[0] = Candidate{-1,0,0,0,0,0,0.f};
    const auto& r = net.table[(uint32_t(last)*2654435761u)>>20];
    s.support = 0.f;
    int count=1, longest=0;
    if (vocabulary==vocab && r.key==last) {
        s.support = r.support;
        for (int j=0; j<3; ++j)
            if (r.id[j]>=0) s.c[count++] = Candidate{r.id[j],0,0,0,0,0,r.p[j]};
    }
    s.seen = m<48 ? m : 48;
    for (int i=0; i<s.seen; ++i) {
        const int lag=s.lags[i], j=n-1-lag, id=s.tokens[j+1];
        int length=1;
        while (length<16 && j-length>=start && s.tokens[j-length]==s.tokens[n-1-length]) ++length;
        int k=1;
        while (k<count && s.c[k].id!=id) ++k;
        if (k==count) {
            if (count==slots) {
                if (length<=longest) continue;
                k=slots-1;
            } else ++count;
            s.c[k] = Candidate{id,0,0,0,0,0,0.f};
        }
        if (length>longest) longest=length;
        Candidate& c=s.c[k];
        ++c.count;
        if (length>c.length) c.length=length;
        if (!c.lag) { c.lag=lag; c.nearest=(i==0); }
        if (length>=2) ++c.pairs;
    }
    s.count=count;
    s.longest=longest;
}

__device__ inline void describe(Scratch& s, int k, int last) {
    const Candidate& c=s.c[k];
    float* x=s.x[k];
    x[0]=1; x[1]=(k==0); x[2]=c.count/48.f; x[3]=c.length/16.f;
    x[4]=c.length>=2; x[5]=c.length>=3; x[6]=c.length>=4; x[7]=c.length>=6;
    x[8]=c.length>=10; x[9]=c.length==16;
    x[10]=c.lag>0 && c.lag<=16; x[11]=c.lag>0 && c.lag<=64; x[12]=c.lag>0 && c.lag<=256;
    x[13]=c.id==last; x[14]=c.prior; x[15]=s.support; x[16]=c.pairs/48.f;
    x[17]=c.length && c.length==s.longest; x[18]=c.lag==1;
    x[19]=float(c.count)/float(s.seen ? s.seen : 1); x[20]=float(c.nearest);
    x[21]=s.longest/16.f; x[22]=float(s.count-1)/15.f; x[23]=s.seen/48.f;
}

// One block per request, one warp per proposed ID. The MLP weights are
// shared by all slots. A single launch performs up to seven causal steps.
static __global__ void predict(const Network* net, const int32_t* input, int stride, const int* lengths,
                               int fixed_length, int vocabulary, Prediction* output, float floor) {
    __shared__ Scratch s;
    __shared__ bool stop;
    const int t=threadIdx.x, lane=t&31, k=t/32;
    const int n=lengths ? lengths[blockIdx.x] : fixed_length;
    Prediction& result=output[blockIdx.x];
    input += size_t(blockIdx.x)*stride;
    for (int i=t; i<n; i+=blockDim.x) s.tokens[i]=input[i];
    if (t==0) {
        result = Prediction{};
        result.ids[0]=input[n-1];
        stop=false;
    }
    __syncthreads();
    for (int step=1; step<rows; ++step) {
        const int end=n+step-1;
        if (!k) gather(s,*net,end,vocabulary);
        __syncthreads();
        if (t<s.count) describe(s,t,s.tokens[end-1]);
        __syncthreads();
        if (k<s.count) {
            float y=0.f;
#pragma unroll
            for (int j=0; j<features; ++j) y=fmaf(net->w[lane][j],s.x[k][j],y);
            y=fmaxf(y,0.f)*net->out[lane];
#pragma unroll
            for (int mask=16; mask; mask>>=1) y+=__shfl_down_sync(0xffffffffu,y,mask);
            if (!lane) s.score[k]=y;
        }
        __syncthreads();
        if (t==0) {
            int best=1;
            for (int j=2; j<s.count; ++j) if (s.score[j]>s.score[best]) best=j;
            if (step==1) {
                const float margin=s.count>1 ? s.score[best]-s.score[0] : -1e9f;
                result.margin=margin;
                result.offered=s.count>1 && margin>floor;
                stop=!result.offered;
            }
            // Beyond the first ID, the target has already paid for the
            // verification block. It checks every guessed continuation.
            const int next=s.count>1 ? s.c[best].id : s.tokens[end-1];
            s.tokens[end]=next;
            // A declined proposal has no valid suffix. Keep its unused slots zero.
            if (!stop) result.ids[step]=next;
        }
        __syncthreads();
        if (stop) return;
    }
}
inline cudaError_t run(const Network* net, const int32_t* input, int n, int vocabulary, Prediction* output,
                       float floor=0.f, cudaStream_t stream=nullptr) {
    if (n<1 || n>window || vocabulary<2 || !net || !input || !output || !std::isfinite(floor))
        return cudaErrorInvalidValue;
    predict<<<1,slots*32,0,stream>>>(net,input,n,nullptr,n,vocabulary,output,floor);
    return cudaGetLastError();
}
} // namespace strata::muse_glimmer::draft
