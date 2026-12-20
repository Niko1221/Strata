#include "lane_head.hpp"
#include "lane_head.hpp"
// The draft vocabulary is not sorted. Compute only its selected rows on the
// owning cards; send compact columns back, then restore draft slot order locally.
#include "df2_bridge.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "strata/kernels/dflash2.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
namespace fnx::df2 {
namespace {
constexpr int blocks = kNEmbd / 32;
struct Entry { int row, slot; };
struct Q81 { __half2 ds; int qs[8]; };
static_assert(sizeof(Q81) == 36 && blocks == 80 && kDrafts == 7);

// Match native_mmvq's Q8_0 DP4A accumulation, including warp reduction order.
__global__ void __launch_bounds__(128) project(const int8_t* weights, const uint16_t* scales,
        const Entry* ids, float* y, int pitch, int cols, bool compact,const Q81* x,int base) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, t = tid % 4;
    const int block=int(blockIdx.x);
    const Entry key = ids[base+block];
    float v[kDrafts] = {};
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int b = tid / 4 + it * 32;
        if (b >= blocks) continue;
        const int offset = key.row * blocks + b;
        const int2 q = reinterpret_cast<const int2*>(weights)[offset * 4 + t];
        const float scale = __half2float(__ushort_as_half(scales[offset]));
#pragma unroll
        for (int j = 0; j < kDrafts; ++j) if (j < cols) {
            const Q81& u = x[j * blocks + b];
            int dp = __dp4a(q.x, u.qs[2*t], 0);
            dp = __dp4a(q.y, u.qs[2*t+1], dp);
            v[j] += scale * __low2float(u.ds) * float(dp);
        }
    }
    __shared__ float s[3][kDrafts][32];
    if (warp) {
#pragma unroll
        for (int j = 0; j < kDrafts; ++j) s[warp-1][j][lane] = v[j];
    }
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int j = 0; j < kDrafts; ++j) if (j < cols) {
#pragma unroll
        for (int i = 0; i < 3; ++i) v[j] += s[i][j][lane];
#pragma unroll
        for (int o = 16; o; o >>= 1) v[j] += __shfl_xor_sync(0xffffffff, v[j], o);
        if (!lane) y[j * pitch + (compact ? base+block : key.slot)] = v[j];
    }
}
__global__ void scatter(const float* x, float* out, const Entry* ids, int count, int pitch, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * cols) out[(i / count) * pitch + ids[i % count].slot] = x[i];
}
// Each shard's entries are in original draft-slot order, including ties.
// One warp per draft column. Select by logit then absolute draft slot, NOT token ID.
__global__ void finish32(const float* a, const float* b, const Entry* ia, const Entry* ib,
                         int cols, const int* vocab, float* values, int* tokens) {
    int t=threadIdx.x, j=blockIdx.x, at=j*16+(t&15);
    const float* p=t<16?a:b;
    int k=reinterpret_cast<const int*>(p+cols*16)[at];
    float v=p[at]; int slot=k<0?0x7fffffff:(t<16?ia:ib)[k].slot;
    int rank=0;
#pragma unroll
    for(int i=0;i<32;++i){
        float u=__shfl_sync(0xffffffff,v,i); int ix=__shfl_sync(0xffffffff,slot,i);
        rank+=int(u>v || (u==v && ix<slot));
    }
    if(rank<16){values[j*16+rank]=v;tokens[j*16+rank]=slot==0x7fffffff?0:(vocab?vocab[slot]:slot);}
}

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string("DFlash2 shared head: ") + cudaGetErrorString(rc));
}
struct Restore {
    int dev;
    Restore() { check(cudaGetDevice(&dev)); }
    ~Restore() { cudaSetDevice(dev); }
};
struct Memory {
    void* p = nullptr;
    int dev = -1;
    ~Memory() { if (p) { cudaSetDevice(dev); cudaFree(p); } }
    Memory() = default;
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
    size_t alloc(size_t bytes, const void* data = nullptr) {
        check(cudaGetDevice(&dev));
        const auto rc = cudaMalloc(&p, bytes);
        if (rc == cudaErrorMemoryAllocation) { cudaGetLastError(); throw std::bad_alloc(); }
        check(rc);
        if (data) check(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice));
        return bytes;
    }
};
struct Part {
    HeadShard shard{};
    int count = 0;
    Memory ids, slots, input, partial, landing, scratch, packet;
    void *host_input = nullptr, *host_result = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    ~Part() {
        if (host_input) cudaFreeHost(host_input);
        if (host_result) cudaFreeHost(host_result);
        if (stream) { cudaSetDevice(shard.device); cudaStreamDestroy(stream); }
        if (done) cudaEventDestroy(done);
    }
};
struct Projection {
    int rows, cards;
    bool prune = false;
    Part part[2];
    cudaEvent_t ready = nullptr;
    ~Projection() { if (ready) { cudaSetDevice(part[0].shard.device); cudaEventDestroy(ready); } }
    void run(const void* x,float* out,int cols,cudaStream_t s,lane_head::Outputs* outputs=nullptr) {
        if (cols < 1 || cols > kDrafts) throw std::runtime_error("unexpected split draft width");
        Restore restore;
        if (restore.dev != part[0].shard.device) throw std::runtime_error("wrong draft device");
        // Per-lane staging, two devices, capture on the home stream. Neither GPU
        // loads or stores the other device's memory. DMA endpoints are host pages.
        check(cudaMemcpyAsync(part[1].host_input, x, cols * blocks * sizeof(Q81), cudaMemcpyDeviceToHost, s));
        check(cudaEventRecord(ready, s));
        // Fork from the graph's capture stream, join before top-k. No peer
        // pointer is consumed by a copy engine or a different lane.
        for (int i = cards - 1; i >= 0; --i) {
            auto& p = part[i];
            check(cudaSetDevice(p.shard.device));
            cudaStream_t st = i ? p.stream : s;
            if (i) {
                check(cudaStreamWaitEvent(st, ready, 0));
                const int words = cols * blocks * sizeof(Q81) / 4;
                check(cudaMemcpyAsync(p.input.p, p.host_input, words * 4, cudaMemcpyHostToDevice, st));
                check(cudaGetLastError());
            }
            bool packed=i || prune;
            float* dest = i ? (float*)p.partial.p : out;
            const Q81* input = (const Q81*)(i ? p.input.p : x);
            int pitch=packed?p.count:rows;
            project<<<p.count,128,0,st>>>(p.shard.q,p.shard.d,(const Entry*)p.ids.p,dest,pitch,cols,packed,input,0);
            check(cudaGetLastError());
            if (prune) strata::kernels::df2_topk(dest,p.count,nullptr,cols,(uint32_t*)p.scratch.p,
                 (float*)p.packet.p,(int*)p.packet.p+cols*16,st);
            if (i) {
                int n = cols * (prune ? 32 : p.count);
                const void* source = prune ? p.packet.p : p.partial.p;
                check(cudaMemcpyAsync(p.host_result, source, n * 4, cudaMemcpyDeviceToHost, st));
                check(cudaGetLastError());
                check(cudaEventRecord(p.done, st));
            }
        }
        for (int i = 1; i < cards; ++i) {
            auto& p = part[i];
            check(cudaStreamWaitEvent(s, p.done, 0));
            check(cudaMemcpyAsync(p.landing.p, p.host_result, cols * (prune ? 32 : p.count) * 4, cudaMemcpyHostToDevice, s));
            if (prune) finish32<<<cols,32,0,s>>>((const float*)part[0].packet.p,(const float*)p.landing.p,(const Entry*)part[0].ids.p,(const Entry*)p.slots.p,cols,outputs->vocab,outputs->values,outputs->tokens);
            else scatter<<<(cols*p.count+255)/256,256,0,s>>>((const float*)p.landing.p, out, (const Entry*)p.slots.p, p.count, rows, cols);
            check(cudaGetLastError());
        }
    }
};
} // namespace

HeadFn make_head(const std::vector<HeadShard>& shards, const std::vector<int32_t>& vocab,
                 const void* packed, void* opaque, size_t& local_bytes) {
    auto stream = (cudaStream_t)opaque;
    Restore restore;
    if (shards.size() != 2 || !packed || vocab.empty()) return {};
    std::vector<Entry> groups[2];
    int end = 0;
    for (const auto& w : shards) {
        if (!w.q || !w.d || w.first != end || w.last <= w.first) return {};
        end = w.last;
    }
    for (int i = 0; i < int(vocab.size()); ++i) {
        int token = vocab[i];
        if (token < 0 || token >= end) return {};
        int c = 0;
        while (token >= shards[c].last) ++c;
        groups[c].push_back({token - shards[c].first, i});
    }
    auto order=shards;
    if(restore.dev==shards[1].device){std::swap(order[0],order[1]);std::swap(groups[0],groups[1]);}
    if(order[0].device!=restore.dev)throw std::runtime_error("split invalid head home");
    auto op = std::make_shared<Projection>();
    op->rows = int(vocab.size());
    op->cards = int(shards.size());
    const int home = order[0].device;
    check(cudaSetDevice(home));
    check(cudaEventCreateWithFlags(&op->ready, cudaEventDisableTiming));
    const size_t input_bytes = blocks * kDrafts * sizeof(Q81);
    local_bytes = 0;
    size_t traffic = 0;
    for (int i = 0; i < op->cards; ++i) {
        Part& p = op->part[i];
        p.shard = order[i];
        p.count = int(groups[i].size());
        if (p.count < 32) return {};
        size_t indices = p.count * sizeof(Entry), logits = p.count * kDrafts * sizeof(float);
        check(cudaSetDevice(p.shard.device));
        local_bytes += p.ids.alloc(indices, groups[i].data());
        if (!i) {
            local_bytes += p.packet.alloc(kDrafts*32*4);
            local_bytes += p.scratch.alloc(kDrafts*strata::kernels::kDf2TopBlocks*32*4);
            continue;
        }
        check(cudaHostAlloc(&p.host_input, input_bytes, cudaHostAllocPortable));
        check(cudaHostAlloc(&p.host_result, logits, cudaHostAllocPortable));
        local_bytes += p.input.alloc(input_bytes);
        local_bytes += p.partial.alloc(logits);
        local_bytes += p.packet.alloc(kDrafts*32*4);
        local_bytes += p.scratch.alloc(kDrafts*strata::kernels::kDf2TopBlocks*32*4);
        check(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&p.done, cudaEventDisableTiming));
        check(cudaSetDevice(home));
        local_bytes += p.slots.alloc(indices, groups[i].data());
        local_bytes += p.landing.alloc(logits);
        traffic += input_bytes + (kDrafts*32*4);
    }
    // Gate the handover on every logit, not just the selected token. The packed
    // reference and temporary buffers are released before KV arena sizing.
    using namespace strata::kernels;
    const size_t bytes = vocab.size() * kDrafts * sizeof(float);
    std::vector<float> input(kNEmbd*kDrafts), ref(vocab.size()*kDrafts), got(ref.size());
    for (size_t i = 0; i < input.size(); ++i) input[i] = (int((i * 137 + i/101) % 509) - 254) / 128.f;
    Memory f, q, y;
    f.alloc(input.size()*sizeof(float), input.data());
    q.alloc(input_bytes);
    y.alloc(bytes);
    native_quantize_q8_1((float*)f.p, q.p, kNEmbd, kDrafts, stream);
    native_mmvq(8, packed, q.p, (float*)y.p, kNEmbd, op->rows, kDrafts, stream);
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(ref.data(), y.p, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemsetAsync(y.p, 0xff, bytes, stream));
    op->run(q.p, (float*)y.p, kDrafts, stream);
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(got.data(), y.p, bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(got.data(), ref.data(), bytes)) return {};
    op->prune = true;
    if(op->prune){
        Memory vt, rr, scratch;
        vt.alloc(32*kDrafts*4);rr.alloc(32*kDrafts*4); scratch.alloc(kDrafts*strata::kernels::kDf2TopBlocks*32*4);
        for (int n=1;n<=kDrafts;++n){
            native_mmvq(8,packed,q.p,(float*)y.p,kNEmbd,op->rows,n,stream);
            df2_topk((float*)y.p,op->rows,nullptr,n,(uint32_t*)scratch.p,(float*)rr.p,(int*)rr.p+16*n,stream);
            lane_head::Outputs out{stream,(float*)vt.p,(int*)vt.p+16*n,nullptr};
            op->run(q.p,(float*)y.p,n,stream,&out);
            check(cudaStreamSynchronize(stream));
            std::vector<uint32_t> v(32*n), r(32*n);
            check(cudaMemcpy(v.data(),vt.p,n*32*4,cudaMemcpyDeviceToHost));
            check(cudaMemcpy(r.data(),rr.p,n*32*4,cudaMemcpyDeviceToHost));
            if (v!=r) {std::fprintf(stderr,"split merge mismatch width=%d\n",n);return {};}
        }
    }
    std::fprintf(stderr, "fnx: pinned-host DMA shared DFlash2 head: %d cards, %zu bitwise logits, %zu payload bytes per full block, no replicated head weights\n",
                 op->cards, ref.size(), traffic);
    return [op](const void* x,float* out,int n,void* st){auto a=(lane_head::Outputs*)st;op->run(x,out,n,(cudaStream_t)a->stream,a);};
}
} // namespace fnx::df2
