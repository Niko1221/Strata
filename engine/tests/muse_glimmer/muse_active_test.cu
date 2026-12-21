// Synthetic QSA selection, including the first sparse page and graph
// replay with a changing device position. No model or sidecar required.
#include "muse_index.hpp"
#include "muse_sparse_index.cuh"
#include "muse_attention.cuh"
#include "muse_qk.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace strata::muse_glimmer;
constexpr int capacity=4100, calls=32;
constexpr float eps=1.e-6f;

void ck(cudaError_t e) {
    if (e!=cudaSuccess) {
        std::fprintf(stderr,"CUDA failure: %s\n",cudaGetErrorString(e));
        std::exit(1);
    }
}
void require(bool ok,const char* what,int pos) {
    if (!ok) {
        std::fprintf(stderr,"%s at %d\n",what,pos);
        std::exit(2);
    }
}
template<class T> T* alloc(size_t n) {
    T* p=nullptr;
    ck(cudaMalloc(&p,n*sizeof(T)));
    return p;
}
template<class T> void put(T* dst,const T* src,size_t count,cudaStream_t stream) {
    ck(cudaMemcpyAsync(dst,src,count*sizeof(T),cudaMemcpyHostToDevice,stream));
}
template<class T> std::vector<T> read(const T* d,size_t n,cudaStream_t stream) {
    std::vector<T> v(n);
    ck(cudaMemcpyAsync(v.data(),d,n*sizeof(T),cudaMemcpyDeviceToHost,stream));
    ck(cudaStreamSynchronize(stream));
    return v;
}

struct State {
    float *q=alloc<float>(640*calls), *keys=alloc<float>(128*capacity);
    float *norm=alloc<float>(256), *scores=alloc<float>(capacity);
    uint64_t* ranks=alloc<uint64_t>(capacity);
    uint8_t* mask=alloc<uint8_t>(capacity*8+2);
    MuseCone* cone=alloc<MuseCone>(1);
    int* cursor=alloc<int>(1);
    ~State() {
        ck(cudaFree(q)); ck(cudaFree(keys)); ck(cudaFree(norm)); ck(cudaFree(scores));
        ck(cudaFree(ranks)); ck(cudaFree(mask)); ck(cudaFree(cone)); ck(cudaFree(cursor));
    }
    void start(const MuseIndex& ref,cudaStream_t s) {
        put(norm,ref.qnorm.data(),128,s);
        put(norm+128,ref.knorm.data(),128,s);
        ck(cudaMemcpyAsync(keys,ref.keys.data(),ref.keys.size()*128*sizeof(float),cudaMemcpyHostToDevice,s));
        put(keys+ref.keys.size()*128,ref.sum.data(),128,s);
        ck(cudaMemsetAsync(cone,0,sizeof(MuseCone),s));
        ck(cudaMemsetAsync(scores,0xff,capacity*sizeof(float),s));
    }
    void run(int pos,int slot,bool fast,bool bound,bool replay,bool update,cudaStream_t s) {
        auto* row=q+slot*640;
        auto* c=bound?cone:nullptr;
        const int pages=(pos+1)/4;
        if (fast) {
            MusePageWindow w{replay ? 3 : pos,replay ? cursor : nullptr};
            if (update) muse_active_update<<<5,128,0,s>>>(row,keys,norm,w,eps);
            active_select(row,keys,ranks,mask,w,replay?capacity:pages,c,scores,s);
        } else {
            if (update) muse_index_update<<<1,5,0,s>>>(row,keys,norm,pos,eps);
            if (bound) muse_cone_prepare<<<1,1,0,s>>>(cone,row,keys,pages);
            muse_index_scores<<<(pages+127)/128,128,0,s>>>(row,keys,ranks,pages,c,scores);
            muse_index_mask<<<1,256,0,s>>>(ranks,mask,pages,c);
        }
    }
};

std::mt19937 rng(132);
float random_value() { return float(int(rng()%20001)-10000)/13020.f; }
MuseIndex make_index(int pages,bool tie) {
    MuseIndex ref;
    ref.keys.resize(pages-1);
    for (auto& k:ref.keys) for (auto& v:k) v=tie?0.f:random_value();
    for (auto& v:ref.sum) v=tie?0.f:random_value();
    for (auto& v:ref.qnorm) v=random_value();
    for (auto& v:ref.knorm) v=random_value();
    return ref;
}

int verify(State& old,State& fast,int pages,bool tie,bool bound,cudaStream_t s) {
    auto ref=make_index(pages,tie);
    old.start(ref,s); fast.start(ref,s);
    ck(cudaStreamSynchronize(s));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    fast.run(0,0,true,bound,true,true,s);
    ck(cudaStreamEndCapture(s,&graph));
    ck(cudaGraphInstantiate(&exec,graph,0));
    ck(cudaGraphDestroy(graph));
    int checks=0;
    for (int pos=4*pages-1;pos<4*pages+11;++pos) {
        const int n=(pos+1)/4;
        float values[640];
        for (auto& v:values) v=tie?0.f:random_value();
        put(old.q,values,640,s); put(fast.q,values,640,s);
        const int cursor=pos-3;
        put(fast.cursor,&cursor,1,s);
        ck(cudaStreamSynchronize(s));
        require(ref.select(values,pos,eps),"CPU skipped selection",pos);
        for (int repeat=0;repeat<2;++repeat) {
            ck(cudaMemsetAsync(fast.mask,0xfe,n+2,s));
            old.run(pos,0,false,bound,false,!repeat,s);
            if (!repeat) ck(cudaGraphLaunch(exec,s));
            else fast.run(pos,0,true,bound,false,false,s);
            ck(cudaGetLastError());
            auto actual=read(fast.mask,n+2,s);
            require(actual.back()==0xfe,"guard",pos);
            actual.pop_back();
            require(actual==ref.mask,"CPU mask",pos);
            require(actual==read(old.mask,n+1,s),"scalar mask",pos);
            require(read(old.ranks,n,s)==read(fast.ranks,n,s),"ranks",pos);
            require(read(old.q,640,s)==read(fast.q,640,s),"query",pos);
            const int j=(pos/4)*128;
            require(read(old.keys+j,128,s)==read(fast.keys+j,128,s),"page",pos);
            ++checks;
        }
    }
    if (bound) {
        auto c=read(fast.cone,1,s)[0];
        auto ref_cone=read(old.cone,1,s)[0];
        require(ref_cone.skipped==c.skipped && ref_cone.pages==c.pages &&
                ref_cone.tau==c.tau && ref_cone.max_norm==c.max_norm &&
                ref_cone.cutoff==c.cutoff,"temporal bound",pages);
        // At 513 pages the 512th rectified score can itself be zero,
        // so there need not be a strictly lower bound to eliminate.
        if (tie) require(c.skipped==0,"skip on ties",pages);
        else if (pages>=1023) require(c.skipped>0,"no temporal exclusions",pages);
        std::printf("pages=%d tie=%d tau=%g excluded=%u\n",pages,int(tie),c.tau,c.skipped);
    }
    ck(cudaGraphExecDestroy(exec));
    return checks;
}


void verify_batched(State& old,State& fast,bool bound,bool tie,cudaStream_t s) {
    auto ref=make_index(513,tie);
    old.start(ref,s); fast.start(ref,s);
    ck(cudaStreamSynchronize(s));
    constexpr int n=8;
    float *packed=alloc<float>(128*n);
    int *ids=alloc<int>(512*n);
    cudaGraph_t g;
    cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    active_select_rows(fast.q,fast.keys,fast.norm,0,n,eps,fast.cursor,fast.ranks,fast.mask,capacity,
                       bound?fast.cone:nullptr,fast.scores,s,ids);
    ck(cudaStreamEndCapture(s,&g));
    ck(cudaGraphInstantiate(&exec,g,0));
    ck(cudaGraphDestroy(g));
    // Position 2051 closes the first sparse page in the original path.
    // Then advance 8 rows at a time. Skip one bank of queries as in
    // final-layer prefill, but retain all of the keys for later queries.
    std::vector<float> data(n*640),keys(n*128);
    for (int batch=0;batch<6;++batch) {
        const int count=batch?n:1;
        const int start=batch ? 2052+(batch-1)*n : 2051;
        for (auto& v:data) v=tie?0.f:random_value();
        put(old.q,data.data(),data.size(),s); put(fast.q,data.data(),data.size(),s);
        put(fast.cursor,&start,1,s);
        ck(cudaStreamSynchronize(s));
        std::vector<std::vector<uint8_t>> masks;
        for (int j=0;j<count;++j) {
            auto* row=data.data()+640*j;
            std::copy_n(row+512,128,keys.data()+128*j);
            const int p=start+j;
            require(ref.select(row,p,eps),"CPU batch",p);
            masks.push_back(ref.mask);
            old.run(p,j,false,bound,false,true,s);
            require(read(old.mask,ref.mask.size(),s)==ref.mask,"scalar batch",p);
        }
        const bool key_only=batch==2;
        if (!batch) fast.run(start,0,false,bound,false,true,s);
        else if (key_only) {
            put(packed,keys.data(),keys.size(),s);
            muse_index_append_keys<<<3,128,0,s>>>(packed,fast.keys,fast.norm,0,n,eps,fast.cursor);
        } else {
            ck(cudaMemsetAsync(ids,0xff,n*512*sizeof(int),s));
            ck(cudaMemsetAsync(fast.mask,0xff,n*capacity,s));
            ck(cudaGraphLaunch(exec,s));
        }
        ck(cudaGetLastError());
        const size_t prefix=size_t((start+count+3)/4)*128;
        require(read(old.keys,prefix,s)==read(fast.keys,prefix,s),"batched keys",start);
        if (!key_only && batch) {
            const auto list=read(ids,512*n,s);
            for (int j=0;j<n;++j) {
                const auto& m=masks[j];
                require(read(fast.mask+j*capacity,m.size(),s)==m,"batched masks",start+j);
                int k=0;
                for (size_t i=0;i+1<m.size();++i) if (m[i]) {
                    require(k<512 && list[512*j+k]==int(i),"ordered pages",start+j);
                    ++k;
                }
                require(k==512,"sparse count",start+j);
            }
        }
    }
    ck(cudaFree(ids)); ck(cudaFree(packed)); ck(cudaGraphExecDestroy(exec));
}

// Every possible truncation of an eight-token verification at all four
// page offsets. Compare against a scalar reference that never saw rejected
// rows. Then append four different keys to close any open page.
void verify_rollback(State& old, State& fast, cudaStream_t s) {
    float* partial=alloc<float>(8*128);
    float* keys=alloc<float>(8*128);
    for (const bool active : {false,true})
        for (int offset=0;offset<4;++offset) for (int keep=1;keep<8;++keep) {
            const int start=(active ? 2052 : 4)+offset;
            auto ref=make_index(start/4+1,false);
            old.start(ref,s); fast.start(ref,s);
            std::vector<float> data(12*640),packed(8*128);
            for (auto& v:data) v=random_value();
            for (int j=0;j<8;++j) std::copy_n(data.data()+640*j+512,128,packed.data()+128*j);
            put(old.q,data.data(),data.size(),s); put(fast.q,data.data(),data.size(),s);
            put(fast.cursor,&start,1,s);
            if (active) {
                active_select_rows(fast.q,fast.keys,fast.norm,0,8,eps,fast.cursor,fast.ranks,fast.mask,
                                   capacity,fast.cone,fast.scores,s,nullptr,partial);
            } else {
                put(keys,packed.data(),packed.size(),s);
                muse_index_append_keys<<<3,128,0,s>>>(keys,fast.keys,fast.norm,0,8,eps,fast.cursor,partial);
            }
            for (int j=0;j<keep;++j)
                muse_index_update<<<1,5,0,s>>>(old.q+640*j,old.keys,old.norm,start+j,eps);
            const int end=start+keep;
            ck(muse_index_restore(fast.keys,partial,active ? fast.cone : nullptr,end,keep,s));
            size_t words=size_t((end+3)/4)*128;
            require(read(old.keys,words,s)==read(fast.keys,words,s),"restore partial page",end);
            for (int j=0;j<4;++j) {
                const int p=end+j;
                if (active) {
                    old.run(p,8+j,false,false,false,true,s);
                    fast.run(p,8+j,true,true,false,true,s);
                    const size_t pages=size_t((p+1)/4)+1;
                    require(read(old.mask,pages,s)==read(fast.mask,pages,s),"restore active mask",p);
                } else {
                    muse_index_update<<<1,5,0,s>>>(old.q+640*(8+j),old.keys,old.norm,p,eps);
                    muse_index_update<<<1,5,0,s>>>(fast.q+640*(8+j),fast.keys,fast.norm,p,eps);
                }
                words=size_t(p/4+1)*128;
                require(read(old.keys,words,s)==read(fast.keys,words,s),"append after rollback",p);
            }
        }
    ck(cudaFree(keys)); ck(cudaFree(partial));
}

void compare_attention(int rows, int complete, cudaStream_t s, int position=-1) {
    const bool sparse=position<0;
    const int window=sparse?0:2048;
    constexpr int H=32, KVH=2, D=128, kv=KVH*D;
    const int start=sparse ? complete*4-1 : position;
    constexpr int stride=4101;
    const int count=rows*H*D;
    // Small synthetic KV buffer, under 33 MiB even at 4096 pages.
    const size_t cache_words=size_t(start+rows)*kv*2;
    std::vector<float> x(count),z(count),cache(cache_words);
    for (auto& v:x) v=random_value();
    for (auto& v:z) v=random_value();
    for (auto& v:cache) v=random_value();
    float *q=alloc<float>(count),*gate=alloc<float>(count),*kvbuf=alloc<float>(cache_words);
    float *out[2]={alloc<float>(count),alloc<float>(count)};
    int *cursor=alloc<int>(1),*ids=alloc<int>(512*rows);
    uint8_t* mask=alloc<uint8_t>(stride*rows);
    put(q,x.data(),count,s); put(gate,z.data(),count,s);
    put(kvbuf,cache.data(),cache_words,s); put(cursor,&start,1,s);
    std::vector<uint8_t> m(stride*rows);
    std::vector<int> ordered(512*rows);
    for (int j=0;sparse && j<rows;++j) {
        const int pages=(start+j+1)/4;
        std::vector<int> list(pages);
        for (int i=0;i<pages;++i) list[i]=i;
        std::shuffle(list.begin(),list.end(),rng);
        list.resize(512);
        std::sort(list.begin(),list.end());
        for (int i=0;i<512;++i) {
            ordered[512*j+i]=list[i];
            m[stride*j+list[i]]=1;
        }
        m[stride*j+pages]=1;
    }
    put(mask,m.data(),m.size(),s); put(ids,ordered.data(),ordered.size(),s);
    ck(cudaStreamSynchronize(s));
    float* scores=alloc<float>(H*rows*muse_attn_stride);
    auto launch=[&](int mode) {
        const dim3 grid(H,rows);
        if (mode)
            muse_attention_parallel(q,kvbuf,gate,out[1],scores,H,rows,
                                      sparse ? muse_attn_stride : std::min(2048,start+rows),
                                      {sparse?ids:nullptr,cursor,0,window,KVH},s);
        else
            k_attention<<<grid,32,0,s>>>(q,kvbuf,out[0],H,KVH,D,0,0,kv,sparse?mask:nullptr,gate,window,cursor,stride);
    };
    cudaEvent_t a,b;
    ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    float times[2][9];
    for (int rep=0;rep<12;++rep) for (int alt=0;alt<2;++alt) {
        int i=(alt+rep)&1;
        ck(cudaEventRecord(a,s));
        launch(i);
        ck(cudaEventRecord(b,s));
        ck(cudaEventSynchronize(b));
        float ms=0;
        ck(cudaEventElapsedTime(&ms,a,b));
        if (rep>=3) times[i][rep-3]=1000*ms;
    }
    auto ref=read(out[0],count,s),got=read(out[1],count,s);
    require(!std::memcmp(ref.data(),got.data(),count*sizeof(float)),"ordered attention",start);
    for (int j=0;j<rows;++j)
        k_attention<<<H,32,0,s>>>(q+j*H*D,kvbuf,out[1]+j*H*D,H,KVH,D,start+j,0,kv,
                                        sparse?mask+j*stride:nullptr,gate+j*H*D,window);
    got=read(out[1],count,s);
    require(!std::memcmp(ref.data(),got.data(),count*sizeof(float)),"attention row stride",start);
    for (auto& v:times) std::sort(v,v+9);
    std::printf("attention %s=%d rows=%d original=%.3f us split=%.3f us %.2fx\n",
                sparse?"pages":"position",sparse?complete:start,rows,times[0][4],times[1][4],times[0][4]/times[1][4]);
    ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    ck(cudaFree(scores)); ck(cudaFree(q)); ck(cudaFree(gate)); ck(cudaFree(kvbuf)); ck(cudaFree(cursor)); ck(cudaFree(ids));
    ck(cudaFree(out[0])); ck(cudaFree(out[1])); ck(cudaFree(mask));
}


// Time the complete QSA projection, normalization, Lightcone bound,
// page selection and attention over synthetic FP32 inputs. The two
// implementations start with identical completed pages and cone state.
void bench_qsa(State& old,State& fast,int rows,int pages,cudaStream_t s) {
    constexpr int N=6656, H=32, KVH=2, D=128, kv=KVH*D;
    const int count=rows*H*D, start=pages*4;
    auto ref=make_index(pages+1,false);
    old.start(ref,s); fast.start(ref,s);
    auto random_data=[&](size_t words) {
        std::vector<float> host(words);
        for (auto& v:host) v=random_value();
        float* dev=alloc<float>(words);
        put(dev,host.data(),words,s);
        ck(cudaStreamSynchronize(s));
        return dev;
    };
    auto* W=random_data(640*N);
    auto* X=random_data(rows*N);
    auto* q=random_data(count);
    auto* z=random_data(count);
    auto* kvbuf=random_data(size_t(start+rows)*2*kv);
    auto* work=alloc<float>(rows*H*muse_attn_stride);
    auto* ids=alloc<int>(rows*512);
    float* out[2]={alloc<float>(count),alloc<float>(count)};
    put(fast.cursor,&start,1,s);
    ck(cudaMemcpyAsync(old.q,q,640*sizeof(float),cudaMemcpyDeviceToDevice,s));
    old.run(start,0,false,true,false,false,s);
    auto seed=read(old.cone,1,s);
    auto prev=read(old.scores,pages,s);

    cudaGraphExec_t graph[2]{};
    for (int mode=0;mode<2;++mode) {
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        if (mode) {
            k_gemv<<<dim3(640,rows),256,1024,s>>>(W,X,fast.q,N);
            active_select_rows(fast.q,fast.keys,fast.norm,0,rows,eps,fast.cursor,fast.ranks,fast.mask,
                               capacity,fast.cone,fast.scores,s,ids);
            muse_attention_parallel(q,kvbuf,z,out[1],work,H,rows,muse_attn_stride,
                                    {ids,fast.cursor,0,0,KVH},s);
        } else {
            for (int j=0;j<rows;++j) {
                k_gemv<<<640,256,1024,s>>>(W,X+j*N,old.q,N);
                old.run(start+j,0,false,true,false,true,s);
                k_attention<<<H,32,0,s>>>(q+j*H*D,kvbuf,out[0]+j*H*D,H,KVH,D,start+j,0,kv,
                                         old.mask,z+j*H*D,0);
            }
        }
        ck(cudaStreamEndCapture(s,&g));
        ck(cudaGraphInstantiate(&graph[mode],g,0));
        ck(cudaGraphDestroy(g));
    }
    cudaEvent_t a,b;
    ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    float times[2][9];
    for (int rep=0;rep<12;++rep) {
        for (int alt=0;alt<2;++alt) {
            int mode=(rep+alt)&1;
            auto& st=mode?fast:old;
            put(st.cone,seed.data(),1,s);
            put(st.scores,prev.data(),pages,s);
            ck(cudaEventRecord(a,s));
            ck(cudaGraphLaunch(graph[mode],s));
            ck(cudaEventRecord(b,s));
            ck(cudaEventSynchronize(b));
            float ms=0;
            ck(cudaEventElapsedTime(&ms,a,b));
            if (rep>=3) times[mode][rep-3]=1000*ms;
        }
        auto a0=read(out[0],count,s),a1=read(out[1],count,s);
        require(!std::memcmp(a0.data(),a1.data(),count*sizeof(float)),"full QSA output",start);
    }
    for (auto& arr:times) std::sort(arr,arr+9);
    std::printf("QSA pages=%d rows=%d old=%.3f us combined=%.3f us %.2fx\n",
                pages,rows,times[0][4],times[1][4],times[0][4]/times[1][4]);
    for (auto g:graph) ck(cudaGraphExecDestroy(g));
    ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    for (float* p:{W,X,q,z,kvbuf,work,out[0],out[1]}) ck(cudaFree(p));
    ck(cudaFree(ids));
}

void bench(State& old,State& fast,int pages,cudaStream_t s) {
    auto ref=make_index(pages+1,false);
    old.start(ref,s); fast.start(ref,s);
    std::vector<float> q(calls*640);
    for (auto& v:q) v=random_value();
    cudaGraphExec_t exec[2];
    State* cases[2]={&old,&fast};
    const int pos=4*pages;
    for (int i=0;i<2;++i) {
        State& state=*cases[i];
        put(state.q,q.data(),640,s);
        state.run(pos,0,i,true,false,true,s);
        ck(cudaStreamSynchronize(s));
        cudaGraph_t g;
        ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for (int j=0;j<calls;++j) state.run(pos,j,i,true,false,true,s);
        ck(cudaStreamEndCapture(s,&g));
        ck(cudaGraphInstantiate(&exec[i],g,0));
        ck(cudaGraphDestroy(g));
    }
    cudaEvent_t a,b;
    ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    float times[2][9];
    for (int rep=0;rep<12;++rep) for (int alt=0;alt<2;++alt) {
        const int i=(alt+rep)&1;
        put(cases[i]->q,q.data(),q.size(),s);
        ck(cudaEventRecord(a,s));
        ck(cudaGraphLaunch(exec[i],s));
        ck(cudaEventRecord(b,s));
        ck(cudaEventSynchronize(b));
        float ms=0;
        ck(cudaEventElapsedTime(&ms,a,b));
        if (rep>=3) times[i][rep-3]=ms*1000/calls;
    }
    require(read(old.mask,pages+1,s)==read(fast.mask,pages+1,s),"timed output",pos);
    for (auto& a:times) std::sort(a,a+9);
    std::printf("pages=%d scalar=%.3f us parallel=%.3f us %.2fx\n",
                pages,times[0][4],times[1][4],times[0][4]/times[1][4]);
    ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    for (auto e:exec) ck(cudaGraphExecDestroy(e));
}
}  // namespace

int main() {
    int devices=0;
    ck(cudaGetDeviceCount(&devices));
    if (!devices) return 77;
    for (int i=0;i<devices;++i) {
        ck(cudaSetDevice(i));
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop,i));
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
        State old,fast;
        int checks=0;
        rng.seed(132);
        for (int count:{513,1023,1025,4091})
            for (bool tie:{false,true})
                for (bool cone:{false,true}) checks+=verify(old,fast,count,tie,cone,s);
        std::printf("%s PASS %d masks, ranks, queries and keys\n",prop.name,checks);
        for (int count:{513,1024,4096}) bench(old,fast,count,s);
        for (bool tie:{false,true}) for (bool c:{false,true}) verify_batched(old,fast,c,tie,s);
        std::puts("PASS 128 batched CPU masks, ordered lists, key-only gap");
        for (int n:{1,8}) for (int pages:{513,1024,4096}) compare_attention(n,pages,s);
        for (int n:{1,8}) for (int pos:{0,7,15,31,63,127,255,511,1023,2047,3074})
            compare_attention(n,0,s,pos);
        for (int n:{1,8}) for (int pages:{513,1024,4096}) bench_qsa(old,fast,n,pages,s);
        verify_rollback(old,fast,s);
        std::puts("PASS 56 QSA early and active rollback cases, four continuations each");
        ck(cudaStreamDestroy(s));
    }
}
