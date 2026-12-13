// One-step CUDA QSA regression. Run with STRATA_PHOTON_KV=1 and STRATA_PHOTON_ROUTER_EPS=0.
// The two selectors share production top-k, so also check its tie policy against a closed-form oracle.
#include "strata/kernels/hp_control.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace k = strata::kernels;

static void need(bool ok, const char* reason) {
    if (!ok) {
        std::fprintf(stderr,"selection_cuda: %s\n",reason);
        std::exit(1);
    }
}
static void ck(cudaError_t status) { need(status==cudaSuccess,cudaGetErrorString(status)); }

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t count) { ck(cudaMalloc(&p,count*sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void put(const std::vector<T>& v) { ck(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    std::vector<T> read(int n) const {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
        return v;
    }
};

int main(int argc, char** argv) {
    const char* arg = argc==2 ? argv[1] :
        (argc==3 && std::strcmp(argv[1],"--device")==0 ? argv[2] : nullptr);
    need(arg && *arg && std::strspn(arg,"0123456789")==std::strlen(arg), "expected --device N");
    const long index = std::strtol(arg,nullptr,10);
    const char* on=std::getenv("STRATA_PHOTON_KV");
    const char* eps=std::getenv("STRATA_PHOTON_ROUTER_EPS");
    need(on && !std::strcmp(on,"1") && eps && !std::strcmp(eps,"0") && k::qsa_photon_on(),
         "set STRATA_PHOTON_KV=1 and STRATA_PHOTON_ROUTER_EPS=0");
    int count=0;
    ck(cudaGetDeviceCount(&count));
    need(index>=0 && index<count,"device index");
    ck(cudaSetDevice(int(index)));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop,int(index)));

    constexpr int ctx=131072;
    const auto s=k::qsa_real_shapes();
    const int cap=int(k::qsa_selection_width(k::kTopkMaxCells,s));
    need(cap==2051 && s.idx_block==4 && s.idx_dim==128 && s.idx_n_head==4 &&
         s.n_head_kv==2 && s.head_dim==256, "Q4 selector geometry");
    const int blocks=int(ctx/s.idx_block)+2;
    const uint64_t half=uint64_t(cap)*s.n_head_kv*s.head_dim*sizeof(uint16_t);
    const uint64_t required=k::qsa_photon_scratch_bytes(1,blocks);
    Buffer<unsigned char> scratch(2*half);
    const uint64_t bytes=k::hp_gather_workspace(scratch.p,scratch.p+half,half);
    need(half<required && required<=bytes && bytes==2*half,"expected only combined K/V scratch to fit");
    need(k::hp_gather_workspace(scratch.p,scratch.p+half+1,half)==half,"nonadjacent workspace");
    Buffer<float> pooled(blocks*128), dead(128), query(512), dense(blocks), photon(blocks);
    Buffer<int32_t> step(k::kStepCount), reference(cap), selected(cap);
    std::vector<float> keys(blocks*128,0.f), q(512,0.f);
    for (int h=0; h<4; ++h) q[h*128]=1.f;
    query.put(q);
    dead.put(std::vector<float>(128,0.f));

    // Four identical heads read coordinate zero only. A band of 1024 full
    // blocks scores 64 vs 4 elsewhere, enough for the entire top-k. Moving
    // the band in place must replace the old winners even at the same n_kv.
    struct Case { int n, band; };
    const Case tests[]={{2051,-1},{2052,-1},{131069,256},{131070,256},
                        {131071,256},{ctx,256},{ctx,16384},{ctx,-1}};
    int calls=0, ids=0, total=0, omitted=0, sparse_rows=0;
    std::printf("{\"scope\":\"synthetic_step_qsa\",\"device\":%ld,\"cc\":\"%d.%d\","
                "\"max_cells\":%d,\"k_bytes\":%llu,\"workspace_bytes\":%llu,"
                "\"required_bytes\":%llu,\"router_eps\":0,\"cases\":[",
                index,prop.major,prop.minor,ctx,(unsigned long long)half,
                (unsigned long long)bytes,(unsigned long long)required);
    for (const auto& test : tests) {
        const int n=test.n, full=n/4, tail=n%4, width=int(k::qsa_selection_width(n,s));
        const auto high=[&](int b) { return test.band>=0 && b>=test.band && b<test.band+1024; };
        for (int b=0; b<full; ++b) keys[b*128]=high(b) ? 16.f : 1.f;
        pooled.put(keys);
        step.put({n-1,n,full,width});
        ck(cudaMemset(dense.p,0xff,blocks*sizeof(float)));
        ck(cudaMemset(photon.p,0xff,blocks*sizeof(float)));
        ck(cudaMemset(reference.p,0xff,cap*sizeof(int32_t)));
        ck(cudaMemset(selected.p,0xff,cap*sizeof(int32_t)));
        const auto run=[&](uint64_t size) {
            return k::qsa_block_scores_photon_steps(pooled.p,dead.p,query.p,step.p,1,blocks,cap,
                                                    s,photon.p,scratch.p,size,nullptr);
        };
        if (!calls) need(!run(half),"K-only scratch was accepted");
        need(run(bytes),"PHOTON declined the production workspace");
        k::qsa_block_topk(photon.p,step.p,1,blocks,cap,s,selected.p,nullptr);
        k::qsa_block_scores(pooled.p,dead.p,query.p,step.p,1,blocks,s,dense.p,nullptr);
        k::qsa_block_topk(dense.p,step.p,1,blocks,cap,s,reference.p,nullptr);
        ck(cudaDeviceSynchronize());
        const auto a=reference.read(width), b=selected.read(width);
        const auto d=dense.read(full+1), p=photon.read(full+1);
        for (int i=0; i<width; ++i) {
            const int offset=test.band<0 ? 0 : 4*test.band;
            const int want=i<width-tail ? offset+i : n-width+i;
            if (a[i]!=b[i] || b[i]!=want || b[i]<0 || b[i]>=n || (i && b[i]<=b[i-1])) {
                std::fprintf(stderr,"selection_cuda: case=%d n=%d index=%d dense=%d photon=%d expected=%d\n",
                             calls,n,i,a[i],b[i],want);
                return 1;
            }
        }
        // -1 after the clear + fine kernels means no final score was written.
        // Count only complete active blocks. This includes early exits and
        // cannot measure bytes transferred, work saved or the filter stage.
        int skipped=0;
        for (int i=0; i<full; ++i) {
            const float oracle=high(i) ? 64.f : 4.f;
            const bool absent=p[i]==-1.f;
            if (d[i]!=oracle || (absent ? (test.band<0 || high(i)) : p[i]!=oracle)) {
                std::fprintf(stderr,"selection_cuda: case=%d n=%d block=%d dense=%g photon=%g expected=%g\n",
                             calls,n,i,d[i],p[i],oracle);
                return 1;
            }
            skipped += absent;
        }
        need(d[full]==(tail ? 1e9f : 0.f) && p[full]==d[full],"dead/tail score mismatch");
        need(test.band<0 || skipped>0,"separated scores must demonstrate pruning");
        std::printf("%s{\"n_kv\":%d,\"band_start\":%d,\"tail\":%d,\"width\":%d,"
                    "\"full_blocks\":%d,\"minus_one\":%d}",calls ? "," : "",n,test.band,tail,width,full,skipped);
        ++calls;
        ids+=width;
        total+=full;
        omitted+=skipped;
        sparse_rows+=skipped>0;
    }
    std::printf("],\"status\":\"PASS\",\"k_only_declined\":true,\"strict_calls\":%d,"
                "\"rows_with_pruning\":%d,\"full_blocks\":%d,\"final_full_scores\":%d,"
                "\"minus_one_full_blocks\":%d,\"checked_ids\":%d,\"mismatches\":0}\n",
                calls,sparse_rows,total,total-omitted,omitted,ids);
}
