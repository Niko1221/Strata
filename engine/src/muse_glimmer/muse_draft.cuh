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
    int match_len[48];
    float x[slots][features], score[slots];
    int count, seen, longest;
    float support;
};

// Gather matches newest first. Overlaps are causal because each attention
// position points to a token already in this request's prefix or draft.
// Optional QSA semantic page keys (`qsa_keys`, 128 floats per 4-token page)
// inject semantically similar page continuations into Julietta's candidate slots.
__device__ inline void gather(Scratch& s, const Network& net, int n, int vocabulary,
                              const float* qsa_keys = nullptr, int qsa_pos = 0, int step = 1) {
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
    const int seen = m < 48 ? m : 48;
    __syncwarp();
    // Compute suffix match lengths across all 32 warp lanes in parallel
    // (at most 2 iterations for 48 lags instead of 48 sequential scans on lane 0).
    for (int i = lane; i < seen; i += 32) {
        const int j = n - 1 - s.lags[i];
        int length = 1;
        while (length < 16 && j - length >= start && s.tokens[j - length] == s.tokens[n - 1 - length])
            ++length;
        s.match_len[i] = length;
    }
    // Optional QSA Indexer semantic page retrieval (step 1 only, using 128-dim QSA page keys).
    int qsa_top_id[4] = {-1, -1, -1, -1};
    float qsa_top_sc[4] = {0.35f, 0.35f, 0.35f, 0.35f};
    if (qsa_keys != nullptr && step == 1 && qsa_pos >= 8) {
        const int cur_page = (qsa_pos - 1) >> 2;
        const int first_page = cur_page > 128 ? cur_page - 128 : 0;
        const float* cur_k = qsa_keys + size_t(cur_page) * 128;
        float ck[4];
#pragma unroll
        for (int d = 0; d < 4; ++d) ck[d] = cur_k[lane + d * 32];
        const int phase = (qsa_pos - 1) & 3;
        const int base_pos = qsa_pos - n;
        for (int p = cur_page - 1; p >= first_page; --p) {
            const float* pk = qsa_keys + size_t(p) * 128;
            float dot = 0.f;
#pragma unroll
            for (int d = 0; d < 4; ++d) dot = fmaf(ck[d], pk[lane + d * 32], dot);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (lane == 0 && dot > qsa_top_sc[3]) {
                const int global_tok = p * 4 + phase + 1;
                const int local_idx = global_tok - base_pos;
                if (local_idx >= 0 && local_idx < n) {
                    const int cand_id = s.tokens[local_idx];
                    if (cand_id >= 0 && cand_id < vocabulary) {
                        int ins = 3;
                        while (ins > 0 && dot > qsa_top_sc[ins - 1]) {
                            qsa_top_sc[ins] = qsa_top_sc[ins - 1];
                            qsa_top_id[ins] = qsa_top_id[ins - 1];
                            --ins;
                        }
                        qsa_top_sc[ins] = dot;
                        qsa_top_id[ins] = cand_id;
                    }
                }
            }
        }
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
    s.seen = seen;
    for (int i=0; i<seen; ++i) {
        const int lag=s.lags[i], j=n-1-lag, id=s.tokens[j+1];
        const int length = s.match_len[i];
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
    // Inject QSA semantic-page candidates into remaining/existing slots with semantic prior.
    for (int qi = 0; qi < 4; ++qi) {
        const int qid = qsa_top_id[qi];
        if (qid < 0) continue;
        int k = 1;
        while (k < count && s.c[k].id != qid) ++k;
        if (k == count) {
            if (count == slots) continue;
            s.c[count++] = Candidate{qid, 1, 1, 16, 0, 0, fminf(1.f, qsa_top_sc[qi] * 0.6f)};
        } else {
            s.c[k].prior = fmaxf(s.c[k].prior, fminf(1.f, qsa_top_sc[qi] * 0.6f));
        }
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
                               int fixed_length, int vocabulary, Prediction* output, float floor,
                               const float* qsa_keys = nullptr, int qsa_pos = 0) {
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
        if (!k) gather(s,*net,end,vocabulary,qsa_keys,qsa_pos,step);
        __syncthreads();
        if (k<s.count) {
            if (!lane) describe(s,k,s.tokens[end-1]);
            __syncwarp();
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
                       float floor=0.f, cudaStream_t stream=nullptr,
                       const float* qsa_keys=nullptr, int qsa_pos=0) {
    if (n<1 || n>window || vocabulary<2 || !net || !input || !output || !std::isfinite(floor))
        return cudaErrorInvalidValue;
    predict<<<1,slots*32,0,stream>>>(net,input,n,nullptr,n,vocabulary,output,floor,qsa_keys,qsa_pos);
    return cudaGetLastError();
}
} // namespace strata::muse_glimmer::draft
