#include "glimmer/tp/tp.hpp"
#include <nlohmann/json.hpp>
#include <cstdio>
#include <chrono>
#include <fstream>
#include <cstring>
#include <vector>
#include <algorithm>
#include <thread>
using namespace glimmer::draft;
namespace tp=glimmer::comm;
using std::vector;
using std::string;
#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);exit(1);}}while(0)
#define CU(x) do{auto err=(x);if(err){fprintf(stderr,"CUDA line %d: %s\n",__LINE__,cudaGetErrorString(err));exit(2);}}while(0)
template<class T> struct Device {
    T* p;
    size_t n;
    explicit Device(size_t size=1):n(size){CU(cudaMalloc(&p,n*sizeof(T)));}
    explicit Device(const vector<T>& v):Device(v.size()){put(v);}
    Device(const Device&)=delete;
    ~Device(){cudaFree(p);}
    void put(const vector<T>& v){CHECK(n==v.size());CU(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
    vector<T> get()const{vector<T> v(n);CU(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
struct File {
    std::ifstream in;
    uint64_t start{};
    nlohmann::json index;
    File(string path):in(path,std::ios::binary){
        CHECK(in.read((char*)&start,8)&&start<16777216);
        string h(start,' ');CHECK(in.read(h.data(),start));index=nlohmann::json::parse(h);start+=8;
    }
    template<class T> vector<T> read(string key){
        auto offsets=index.at(key).at("data_offsets").get<vector<size_t>>();
        size_t size=offsets.at(1)-offsets.at(0);
        CHECK(size%sizeof(T)==0);
        vector<T> v(size/sizeof(T));in.seekg(start+offsets[0]);CHECK(in.read((char*)v.data(),size));return v;
    }
};
int failures=0;
template<class T> void exact(string label,const vector<T>& a,const vector<T>& b){
    CHECK(a.size()==b.size());size_t bad=0;
    for(size_t i=0;i<a.size();i++)if(memcmp(&a[i],&b[i],sizeof(T))){
        if(!bad){unsigned u=0,v=0;memcpy(&u,&a[i],sizeof(T));memcpy(&v,&b[i],sizeof(T));
            fprintf(stderr,"%s first=%zu got=%08x expected=%08x\n",label.c_str(),i,u,v);}
        ++bad;
    }
    printf("%s mismatches=%zu/%zu\n",label.c_str(),bad,a.size());failures+=bad!=0;
}
void fixtures(string path,string model){
    File weights(model);
    for(string name:{"attention_conv","mlp_conv"}){
        File f(path+"/"+name+".safetensors");
        Device<B> base(weights.read<B>("layers.0."+name+".base_kernel")),delta(f.read<B>("delta")),out(M*H);
        for(int side:{0,1}){
            Device<B> x(f.read<B>(side?"branch":"x"));
            convolve(x.p,delta.p,base.p,out.p,side,0);
            exact(name+(side?" finish":" prepare"),out.get(),f.read<B>(side?"finish":"prepare"));
        }
    }
    File f(path+"/selector.safetensors");
    auto ids=f.read<int64_t>("ids");auto unary=f.read<float>("unary");
    vector<Candidate> pool(240);for(int i=0;i<240;i++)pool[i]={unary[i],int(ids[i])};
    Device<Candidate> candidates(pool);
    Device<B> x(f.read<B>("hidden")),g(15*256),proj(weights.read<B>("candidate_selector.hidden_projection.weight")),
        pred(weights.read<B>("candidate_selector.predecessor_codebook")),succ(weights.read<B>("candidate_selector.successor_codebook"));
    Device<State> state;state.put({State{int(f.read<int64_t>("anchor")[0])}});
    Device<float> lattice(3840);Device<int> chosen(16);
    select({proj.p,pred.p,succ.p},state.p,candidates.p,x.p,g.p,lattice.p,chosen.p,0);
    exact("lattice",lattice.get(),f.read<float>("lattice"));
    auto got=chosen.get();auto want=f.read<int64_t>("chosen");
    exact("chosen",vector<int>(got.begin()+1,got.end()),vector<int>(want.begin(),want.end()));
    CU(cudaMemset(g.p,0,15*256*2));CU(cudaMemset(x.p,0,15*H*2));
    for(int i=0;i<240;i++)pool[i]={1.f,240-i};
    candidates.put(pool);
    select({proj.p,pred.p,succ.p},state.p,candidates.p,x.p,g.p,lattice.p,chosen.p,0);
    got=chosen.get();for(int i=1;i<=15;i++)CHECK(got[i]==241-16*i);
}
void accept_test(){
    Device<State> state;Device<int> ids(M),target(M);Device<RoundOutput> out;
    cudaStream_t st;CU(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    glimmer::Graph graph;
    CU(graph.capture(st,[&](cudaStream_t stream){commit(state.p,ids.p,target.p,out.p,stream);return cudaGetLastError();}));
    for(int k=0;k<M;k++)for(int mode=0;mode<4;mode++){
        vector<int> d(M),t(M);
        for(int i=0;i<M;i++){d[i]=100+i;t[i]=i<k?101+i:500+i;}
        if(mode==1||mode==2){t[k]=mode==1?200001:200008;if(k<15)d[k+1]=t[k];}
        int limit=mode==3?k+1:100;
        state.put({State{100,2047,1,limit,0}});ids.put(d);target.put(t);
        CU(cudaDeviceSynchronize());CU(graph.replay(st));CU(cudaStreamSynchronize(st));
        auto s=state.get()[0];auto r=out.get()[0];
        CHECK(s.pos==2048+k&&s.committed_count==k+1&&s.commit_k==k&&s.anchor==t[k]&&s.remaining==limit-k-1);
        CHECK(r.count==k+1&&r.stop_flag==(mode!=0)&&r.pos==s.pos);
        for(int i=0;i<16;i++)CHECK(r.emitted_ids[i]==(i<=k?t[i]:0));
    }
    CU(cudaStreamDestroy(st));puts("accept graph k=0..15, both EOS, limits OK");
}
void boundary(){
    Device<State> s;Device<Cache> c;Device<B> q(M*Q),k(M*K),v(M*K),y(M*Q);
    CU(cudaMemset(q.p,0,M*Q*2));CU(cudaMemset(k.p,0,M*K*2));
    vector<B> noise(M*K,B(0.f));
    for(int j=0;j<K;j++)noise[15*K+j]=B(16.f);
    v.put(noise);
    for(int pos:{0,1,15,16,17,2047,2048,2049,4096,8192,32768,131072}){
        s.put({State{0,pos}});
        CU(cudaMemset(c.p,0,sizeof(Cache)));
        // Single marker exactly on the oldest visible row for query zero.
        int oldest=std::max(0,pos-2047);
        if(pos){vector<B> marker(K,B(128.f));CU(cudaMemcpy(c.p->value+(oldest%W)*K,marker.data(),2*K,cudaMemcpyHostToDevice));}
        attention(s.p,c.p,q.p,k.p,v.p,y.p,0);
        auto got=y.get();
        for(int i=0;i<M*Q;i++){
            int lo=std::max(0,pos+i/Q-2047);
            float expected=(16.f+(pos&&lo==oldest?128.f:0.f))/(pos-lo+16);
            CHECK(float(got[i])==float(B(expected)));
        }
    }
    puts("SWA wrap and noncausal block OK");
}
// Exercise the entire static graph without assuming a Block B or C binary.
// Synthetic projections isolate position updates, padding and ring writes.
__global__ void fake_top(Candidate* pool){
    int i=threadIdx.x;
    if(i<240)pool[i]={0.f,16-i%16};
}
__global__ void fake_target(const State* s,const int* ids,int* target,B* taps){
    int i=threadIdx.x;
    if(i<16)target[i]=i==2?s->anchor+1:ids[(i+1)%16];
    for(;i<M*5*H;i+=blockDim.x)taps[i]=B(float(1+i/(M*H)));
}
void round_test(){
    Device<B> zero(1664*H),taps(5*M*H);
    Device<Scratch> w;Device<Cache> cache(5);Device<State> state;
    Device<RoundOutput> output;
    RoundOutput* host;
    CU(cudaMallocHost(&host,sizeof(*host)));
    CU(cudaMemset(zero.p,0,zero.n*2));CU(cudaMemset(taps.p,0,taps.n*2));
    CU(cudaMemset(cache.p,0,5*sizeof(Cache)));
    state.put({State{11,2047,0,100,0}});
    Model model{};
    model.norm=model.hidden_norm=zero.p;
    for(auto& layer:model.layers){
        layer.input_norm=layer.post_attn_norm=layer.q_norm=layer.k_norm=zero.p;
        layer.attention=layer.mlp={zero.p,zero.p};
    }
    model.selector={zero.p,zero.p,zero.p};
    Ops ops{};
    ops.linear=[](void*,const void*,const B*,B* y,int m,int n,int,cudaStream_t st){
        return cudaMemsetAsync(y,0,m*n*2,st);
    };
    ops.conv_projection=[](const B*,const B*,B* y,int n,int,cudaStream_t st){
        return cudaMemsetAsync(y,0,M*n*2,st);
    };
    ops.embed=[](void*,const int*,B* y,cudaStream_t st){return cudaMemsetAsync(y,0,M*H*2,st);};
    ops.head=[](void*,const B*,Candidate* pool,cudaStream_t st){
        fake_top<<<1,256,0,st>>>(pool);return cudaGetLastError();
    };
    ops.verify=[](void*,const State* s,const int* ids,int* t,B* x,cudaStream_t st){
        fake_target<<<1,256,0,st>>>(s,ids,t,x);return cudaGetLastError();
    };
    ops.publish=[](void*,const State*,cudaStream_t){return cudaSuccess;};
    cudaStream_t st;CU(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    CU(cudaDeviceSynchronize());
    Round round;
    CU(round.capture(model,ops,state.p,taps.p,cache.p,w.p,output.p,host,st));
    for(int j=0;j<3;j++){
        CU(round.replay(st));CU(cudaStreamSynchronize(st));
        CHECK(host->count==3&&host->pos==2050+3*j&&host->emitted_ids[0]==1&&host->emitted_ids[1]==1&&host->emitted_ids[2]==12+j);
    }
    vector<B> packed(5*M*H);
    CU(cudaMemcpy(packed.data(),w.p->taps,packed.size()*2,cudaMemcpyDeviceToHost));
    for(int i=0;i<5*M*H;i++)CHECK(float(packed[i])==(i<15*H?1+(i/H)%5:0));
    CU(cudaStreamDestroy(st));CU(cudaFreeHost(host));
    puts("synthetic five-layer graph three replays and tap padding OK");
}
#include <pthread.h>
using Clock=std::chrono::steady_clock;
struct Lane {
    Device<float> src{M*H},dst{M*H},a{16},b{16},paired{M*H},pb{16};
    Device<Candidate> pool{240},merged{240};
    cudaStream_t st;cudaEvent_t start,stop;
    Lane(int r){
        CU(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        CU(cudaEventCreate(&start));CU(cudaEventCreate(&stop));
        vector<float> v(M*H);
        for(int i=0;i<M*H;i++)v[i]=float((i*13%43)-21)+(r%2?0.375f:-0.125f)+(r>=2?(r%2?1.f:-1.f):0.f);
        src.put(v);
        v.resize(16);for(int i=0;i<16;i++)v[i]=float(10+(r%2==i%2));
        a.put(v);CU(cudaDeviceSynchronize());
    }
    ~Lane(){cudaEventDestroy(start);cudaEventDestroy(stop);cudaStreamDestroy(st);}
};
struct Bench {
    int p;
    tp::Group all,pairs[2];
    Lane* lane[4]{};
    Bench(int count,bool direct):p(count){
        vector<int> devices{0,1};if(p==4)devices={0,1,2,3};
        CHECK(all.init(devices,direct));
        if(p==4)for(int i=0;i<2;i++)CHECK(pairs[i].init({2*i,2*i+1},direct));
        for(int r=0;r<p;r++){CU(cudaSetDevice(r));lane[r]=new Lane(r);}
        printf("TP%d transport=%s\n",p,all.direct()?"posted":"mapped");
    }
    ~Bench(){for(int r=0;r<p;r++){CU(cudaSetDevice(r));delete lane[r];}}
    template<class F> void measure(string label,int repeats,F enqueue){
        constexpr int samples=35;
        float times[4][samples]{},wall[samples]{};
        Clock::time_point starts[4],ends[4];
        pthread_barrier_t barrier;
        CHECK(!pthread_barrier_init(&barrier,nullptr,p));
        vector<std::thread> workers;
        for(int r=0;r<p;r++)workers.emplace_back([&,r]{
            CU(cudaSetDevice(r));
            auto& a=*lane[r];
            glimmer::Graph graph;
            CU(graph.capture(a.st,[&](cudaStream_t st){
                for(int j=0;j<repeats;j++)enqueue(r,a,st);
                return cudaGetLastError();
            }));
            for(int i=-6;i<samples;i++){
                pthread_barrier_wait(&barrier);
                if(i==-5&&r==p-1)std::this_thread::sleep_for(std::chrono::microseconds(1500));
                starts[r]=Clock::now();
                CU(cudaEventRecord(a.start,a.st));CU(graph.replay(a.st));CU(cudaEventRecord(a.stop,a.st));
                CU(cudaStreamSynchronize(a.st));ends[r]=Clock::now();
                if(i>=0){
                    float ms;CU(cudaEventElapsedTime(&ms,a.start,a.stop));times[r][i]=ms*1000/repeats;
                }
                pthread_barrier_wait(&barrier);
                if(!r&&i>=0)wall[i]=std::chrono::duration<float,std::micro>(*std::max_element(ends,ends+p)-*std::min_element(starts,starts+p)).count()/repeats;
            }
        });
        for(auto& t:workers)t.join();
        pthread_barrier_destroy(&barrier);
        CHECK(all.healthy());
        if(p==4)CHECK(pairs[0].healthy()&&pairs[1].healthy());
        for(int r=1;r<p;r++)for(int i=0;i<samples;i++)times[0][i]=std::max(times[0][i],times[r][i]);
        std::sort(times[0],times[0]+samples);std::sort(wall,wall+samples);
        printf("TP%d %s gpu_us=%.3f/%.3f wall_us=%.3f/%.3f\n",p,label.c_str(),times[0][17],times[0][33],wall[17],wall[33]);
    }
    void verify(int n,bool hybrid,bool maxcheck){
        for(int r=0;r<p;r++){
            CU(cudaSetDevice(r));auto& a=*lane[r];
            if(n){
                auto z=a.dst.get();auto pair=hybrid?a.paired.get():vector<float>{};
                for(int i=0;i<n;i++){
                    float expected=((i*13%43)-21)*2.f+0.25f;
                    CHECK(z[i]==expected*(p/2));
                    if(hybrid)CHECK(pair[i]==expected);
                }
            }
            if(maxcheck){for(auto v:a.b.get())CHECK(v==11);if(hybrid)for(auto v:a.pb.get())CHECK(v==11);}
        }
    }
    // CPU wire model. INT8 uses one half scale per 128 floats, rounded
    // before division. Apply QDQ to both operands at each butterfly step.
    static void round_wire(vector<float>& v,tp::Wire wire){
        if(wire==tp::Wire::BF16){for(auto& x:v)x=float(B(x));return;}
        for(size_t i=0;i<v.size();i+=128){
            float mx=0;
            for(int j=0;j<128;j++)mx=fmaxf(mx,fabsf(v[i+j]));
            float scale=float(half(fmaxf(mx*(1.f/127),0x1p-24f)));
            for(int j=0;j<128;j++)v[i+j]=fminf(127,fmaxf(-127,nearbyintf(v[i+j]/scale)))*scale;
        }
    }
    void waves(string fixtures){
        measure("amax64",16,[&](int r,Lane& a,cudaStream_t st){tp::amax(all[r],a.a.p,a.b.p,st);});
        verify(0,false,true);
        File file(fixtures+"/down_tp4.safetensors");
        auto real=file.read<float>("partial");
        CHECK(real.size()==1024||real.size()==4*M*H);
        int width=real.size()/4;
        // A dependent in-place chain changes every message and exposes
        // stale epoch reads even if a constant-input replay would pass.
        for(int r=0;r<p;r++){
            CU(cudaSetDevice(r));
            lane[r]->src.put(vector<float>(M*H,float(r+1)));
        }
        measure("dependent16",1,[&](int r,Lane& a,cudaStream_t st){
            for(int i=0;i<16;i++)
                CU(tp::sum(all[r],i?a.dst.p:a.src.p,a.dst.p,M*H,
                           i%2?tp::Wire::BF16:tp::Wire::FP32,false,8,256,st));
        });
        for(int r=0;r<p;r++){
            CU(cudaSetDevice(r));
            float expected=p*(p+1)/2;
            for(int i=1;i<16;i++)expected*=p;
            for(float v:lane[r]->dst.get())CHECK(v==expected);
        }
        vector<vector<float>> input(p,vector<float>(M*H));
        for(int r=0;r<p;r++){
            CU(cudaSetDevice(r));
            for(int i=0;i<M*H;i++){
                int j=width*r*(4/p)+i%width;
                input[r][i]=real[j]+(p==2?real[j+width]:0.f);
            }
            lane[r]->src.put(input[r]);
        }
        for(auto wire:{tp::Wire::BF16,tp::Wire::INT8}){
            string name=wire==tp::Wire::BF16?"bf16":"int8";
            auto cpu=input;
            for(int d=1;d<p;d*=2){
                for(int r=0;r<p;r+=d)round_wire(cpu[r],wire);
                for(int r=0;r<p;r+=2*d)for(int i=0;i<M*H;i++)cpu[r][i]+=cpu[r+d][i];
            }
            for(int blocks:{4,8,12,16})for(int threads:{128,256}){
                measure(name+" CTA"+std::to_string(blocks)+" T"+std::to_string(threads),16,
                    [&](int r,Lane& a,cudaStream_t st){
                        CU(tp::sum(all[r],a.src.p,a.dst.p,M*H,wire,false,blocks,threads,st));
                    });
                for(int r=0;r<p;r++){
                    CU(cudaSetDevice(r));
                    CHECK(lane[r]->dst.get()==cpu[0]);
                }
            }
            double err=0,ref=0;float worst=0,rel=0;
            for(int i=0;i<width;i++){
                float x=(real[i]+real[i+width])+(real[i+2*width]+real[i+3*width]);
                float e=fabsf(x-cpu[0][i]);
                worst=fmaxf(worst,e);rel=fmaxf(rel,e/fmaxf(1e-8f,fabsf(x)));
                err+=double(e)*e;ref+=double(x)*x;
            }
            printf("TP%d %s real%d max_abs=%g max_rel=%g rel_L2=%g\n",p,name.c_str(),width,worst,rel,sqrt(err/ref));
            for(int hybrid=0;hybrid<p/2;hybrid++)for(int count:{10,104}){
                if(hybrid&&count==10)continue;
                for(int withmax=0;withmax<=(count==104);withmax++){
                    measure(name+(hybrid?" hybrid ":" full ")+std::to_string(count)+"SUM"+(withmax?"+MAX":""),
                        1,[&](int r,Lane& a,cudaStream_t st){
                            for(int j=0;j<count;j++){
                                bool pair=hybrid&&!(j%2);
                                auto group=pair?pairs[r/2][r%2]:all[r];
                                if(withmax)tp::amax(group,a.a.p,pair?a.pb.p:a.b.p,st);
                                CU(tp::sum(group,a.src.p,pair?a.paired.p:a.dst.p,M*H,wire,false,8,256,st));
                            }
                        });
                    for(int r=0;r<p;r++){
                        CU(cudaSetDevice(r));CHECK(lane[r]->dst.get()==cpu[0]);
                        if(hybrid){
                            auto u=input[r&~1],v=input[r|1];round_wire(u,wire);round_wire(v,wire);
                            for(int i=0;i<M*H;i++)u[i]+=v[i];
                            CHECK(lane[r]->paired.get()==u);
                        }
                    }
                    if(withmax)verify(0,hybrid,true);
                }
            }
        }
    }
    void run(){
        for(int n:{H/2,H,M*H/2,M*H})for(auto wire:{tp::Wire::FP32,tp::Wire::BF16,tp::Wire::FP16})
        for(int alg=0;alg<p/2;alg++)for(int blocks:{1,4,8,16})for(int threads:{128,256}){
            if((n==H/2 || n==M*H/2) && wire!=tp::Wire::FP32)continue;
            string name=wire==tp::Wire::FP32?"fp32":wire==tp::Wire::BF16?"bf16":"fp16";
            name+=(p==2?" direct":alg?" rsag":" butterfly");
            name+=" bytes="+std::to_string(n*(wire==tp::Wire::FP32?4:2))+" CTA"+std::to_string(blocks)+" T"+std::to_string(threads);
            measure(name,16,[&](int r,Lane& a,cudaStream_t st){
                CU(tp::sum(all[r],a.src.p,a.dst.p,n,wire,alg,blocks,threads,st));
            });
            verify(n,false,false);
        }
        measure("amax64",16,[&](int r,Lane& a,cudaStream_t st){tp::amax(all[r],a.a.p,a.b.p,st);});
        verify(0,false,true);
        for(int top:{1,16}){
            for(int r=0;r<p;r++){
                CU(cudaSetDevice(r));vector<Candidate> input(240);
                for(int i=0;i<240;i++)input[i]={float(16-i%top),r*50512+i};
                lane[r]->pool.put(input);CU(cudaDeviceSynchronize());
            }
            measure("top"+std::to_string(top),16,[&](int r,Lane& a,cudaStream_t st){
                tp::merge(all[r],a.pool.p,a.merged.p,top==16,st);
            });
            for(int r=0;r<p;r++){
                CU(cudaSetDevice(r));auto out=lane[r]->merged.get();
                for(int i=0;i<(top==16?240:16);i++){
                    int j=i%top;
                    CHECK(out[i].score==16-j/p&&out[i].id==i-j+j/p+(j%p)*50512);
                }
            }
        }
        for(int hybrid=0;hybrid<p/2;hybrid++)for(auto wire:{tp::Wire::FP32,tp::Wire::BF16}){
            string name=hybrid?"hybrid":"full";
            name+=wire==tp::Wire::FP32?" fp32":" bf16";
            measure(name+" 104SUM+104MAX",1,[&](int r,Lane& a,cudaStream_t st){
                for(int j=0;j<104;j++){
                    bool pair=hybrid&&!(j%2);
                    auto group=pair?pairs[r/2][r%2]:all[r];
                    tp::amax(group,a.a.p,pair?a.pb.p:a.b.p,st);
                    CU(tp::sum(group,a.src.p,pair?a.paired.p:a.dst.p,M*H,wire,false,8,256,st));
                }
            });
            verify(M*H,hybrid,true);
        }
    }
};
int main(int argc,char** argv){
    setbuf(stdout,nullptr);
    CHECK(argc>=3);
    string mode=argc>3?argv[3]:"all";
    if(mode=="wave2"||mode=="wave4"){
        int count=mode=="wave2"?2:4;
        vector<int> ids{0,1};if(count==4)ids={0,1,2,3};
        CHECK(tp::probe(ids));
        Bench(count,true).waves(argv[1]);
        return failures?1:0;
    }
    if(mode=="tp2"||mode=="tp4"){
        int count=mode=="tp2"?2:4;
        vector<int> ids{0,1};if(count==4)ids={0,1,2,3};
        CHECK(tp::probe(ids));
        Bench(count,true).run();
        return failures?1:0;
    }
    CHECK(mode=="unit"||mode=="tp"||mode=="all");
    bool direct=mode!="unit"&&tp::probe({0,1,2,3});
    CU(cudaSetDevice(0));
    if(mode!="tp"){fixtures(argv[1],argv[2]);accept_test();boundary();round_test();}
    if(mode!="unit"){Bench(2,direct).run();Bench(4,direct).run();}
    printf("failures=%d\n",failures);
    return failures?1:0;
}
