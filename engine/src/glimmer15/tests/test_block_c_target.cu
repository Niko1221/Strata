#include "glimmer/target/target_engine.hpp"
#include "glimmer/runtime/graph.cuh"
#include <nlohmann/json.hpp>
#include <fstream>
#include <vector>
#include <iostream>
#include <cstring>
#include <cmath>
#include <mma.h>
#include <algorithm>
using namespace glimmer::target;
using namespace std;
using json=nlohmann::json;

static int failed=0;
void require(bool ok,string msg) {
    if(!ok) throw runtime_error(msg);
}
void ck(cudaError_t e) {
    require(e==cudaSuccess,cudaGetErrorString(e));
}
struct Arena {
    vector<void*> allocations;
    template<class T> T *alloc(size_t n) {
        T *p;
        ck(cudaMalloc(&p,n*sizeof(T)));
        allocations.push_back(p);
        return p;
    }
    template<class T> T *put(const vector<T> &v) {
        auto p=alloc<T>(v.size());
        ck(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena(){ for(auto p:allocations) cudaFree(p); }
};
template<class T> vector<T> readback(T *p,int n) {
    vector<T> v(n);
    ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
    return v;
}
struct File {
    ifstream f;
    uint64_t off;
    json hdr;
    File(string path):f(path,ios::binary) {
        f.exceptions(ios::badbit|ios::failbit);
        f.read((char*)&off,8);
        require(off<1000000,"header");
        string data(off,0);
        f.read(data.data(),off);
        hdr=json::parse(data);
        off+=8;
    }
    template<class T=B> vector<T> get(string key) {
        auto a=hdr.at(key).at("data_offsets");
        size_t begin=a[0],bytes=size_t(a[1])-begin;
        require(bytes%sizeof(T)==0 && bytes<=4000000,"size");
        vector<T> v(bytes/sizeof(T));
        f.seekg(off+begin);
        f.read((char*)v.data(),bytes);
        return v;
    }
};
template<class T> void exact(string label,const vector<T> &x,const vector<T> &y,int width) {
    require(x.size()==y.size(),label+" shape");
    int first=-1,count=0;
    float worst=0;
    for(int i=0;i<int(x.size());i++) {
        if(memcmp(&x[i],&y[i],sizeof(T))) {
            if(first<0) first=i;
            count++;
            worst=max(worst,abs(float(x[i])-float(y[i])));
        }
    }
    cout<<label<<" diff="<<count<<"/"<<x.size();
    if(count) {
        unsigned a=0,b=0;
        memcpy(&a,&x[first],sizeof(T));
        memcpy(&b,&y[first],sizeof(T));
        cout<<" first="<<first/width<<","<<first%width<<" actual/expected=0x"
            <<hex<<a<<"/0x"<<b<<dec<<" max_abs="<<worst;
        failed++;
    }
    cout<<endl;
}
vector<KV32> reference(File &f,string name) {
    auto a=f.get<unsigned char>(name+"_packed");
    auto s=f.get<half>(name+"_scale"),o=f.get<half>(name+"_offset");
    vector<KV32> v(s.size());
    for(size_t i=0;i<s.size();i++) {
        memcpy(v[i].bits,&a[16*i],16);
        v[i].scale=s[i];
        v[i].offset=o[i];
    }
    return v;
}
void packed(string label,const vector<KV32> &v,const vector<KV32> &ref) {
    require(v.size()==ref.size(),"kv size");
    vector<unsigned char> x(v.size()*20),y(x.size());
    memcpy(x.data(),v.data(),x.size());
    memcpy(y.data(),ref.data(),x.size());
    exact(label,x,y,160);
}
void host(File &f) {
    for(string name:{"k","v"}) {
        auto raw=f.get(name+"_raw");
        auto v=reference(f,name);
        vector<B> restored;
        for(int i=0;i<int(v.size());i++) {
            auto p=&raw[i*32];
            auto mm=minmax_element(p,p+32,[](B a,B b){return float(a)<float(b);});
            float lo=float(*mm.first),hi=float(*mm.second);
            half s=half(max(0x1p-24f,(hi>lo?hi-lo:abs(hi))*(1.f/15)));
            half o=half(lo/float(s));
            v[i].scale=s;
            v[i].offset=o;
            for(int j=0;j<32;j++) {
                int q=clamp(int(nearbyintf(float(p[j])/float(s)-float(o))),0,15);
                if(j%2) v[i].bits[j/2]|=q<<4;
                else v[i].bits[j/2]=q;
                restored.push_back(B((q+float(o))*float(s)));
            }
        }
        packed("CPU "+name,v,reference(f,name));
        exact("CPU restore "+name,restored,f.get(name),256);
    }
    for(bool g:{false,true}) for(int L:{2047,2048,2049,4129}) for(int k=-1;k<16;k++) {
        Cache c{nullptr,nullptr,nullptr,5000,16,g};
        vector<int> a(5000,-1);
        for(int t=0;t<L+16;t++) a[c.index(t,0)]=t;
        int end=L+k+1;
        for(int t=g?0:max(0,end-2048);t<end;t++)
            require(a[c.index(t,0)]==t,"shadow alias");
    }
    cout<<"CPU shadow mapping PASS"<<endl;
}
__global__ void unpack4(KV32 *p,B *out) {
    int i=blockIdx.x*128+threadIdx.x;
    out[i]=p[i/32].get(i%32);
}
#include "parity/fast_control.cuh"
void fixtures(File &f,File &a,bool global) {
    Arena b;
    auto src=[&](string key){return b.put(a.get(key));};
    auto dev=[&](string key){return b.put(f.get(key));};
    bool replay=std::getenv("GLIMMER_PROVE_FAST")!=nullptr;
    require(!replay||!std::getenv("GLIMMER_STRICT_FP32"),"choose one C arithmetic contract");
    vector<B> fast_gate;
    if(replay){
        B* dense=b.alloc<B>(16*4096);
        proof::direct<<<32,32>>>(dev("q"),dev("k"),dev("v"),dev("gate"),dense);
        ck(cudaGetLastError());
        fast_gate=readback(dense,16*4096);
    }
    auto check=[&](B *p,string key) {
        auto ref=f.get(key);
        if(replay){
            vector<B> dense;
            if(key=="ffn_input")dense=proof::norm_rows(f.get("x"),f.get("attn_out"),a.get("post_attention"),a.get("pre_feedforward"));
            if(key=="output")dense=proof::norm_rows(f.get("residual"),f.get("down"),a.get("post_feedforward"),{});
            if(key=="gated")dense=fast_gate;
            if(!dense.empty()){
                proof::report(key,ref,dense);
                ref.swap(dense);
            }
        }
        exact(key,readback(p,ref.size()),ref,ref.size()/16);
    };
    Quant z{b.alloc<signed char>(16*19968),b.alloc<half>(16),b.alloc<int>(16*78),b.alloc<float>(16)};
    auto codes=[&](string key,int w) {
        exact(key+" codes",readback(z.a,16*w),a.get<signed char>(key+"8"),w);
        exact(key+" scale",readback(z.scale,16),a.get<half>(key+"s"),1);
        exact(key+" sums",readback(z.sum,16*w/256),a.get<int>(key+"g"),w/256);
    };
    B *out=b.alloc<B>(16*19968),*x=dev("x");
    norm(16,x,nullptr,nullptr,src("input"),out,z,false,0);
    check(out,"attn_input");
    norm(16,x,dev("attn_out"),src("post_attention"),src("pre_feedforward"),out,z,false,0);
    check(x,"residual");
    check(out,"ffn_input");
    x=dev("residual");
    norm(16,x,dev("down"),src("post_feedforward"),nullptr,out,{},false,0);
    check(x,"output");
    // CPU fixtures use two roundings. Keep this contract explicit and
    // test production single-round SwiGLU on the same real operands.
    auto g=a.get("gate"),u=a.get("up");
    vector<B> single(g.size());
    for(size_t j=0;j<single.size();j++){
        float x=g[j];
        single[j]=B((x*(1.f/(1.f+expf(-x))))*float(u[j]));
    }
    swiglu(16,19968,b.put(g),b.put(u),out,z,0);
    exact("single-round SwiGLU",readback(out,single.size()),single,19968);
    swiglu(16,19968,src("gate"),src("up"),out,z,0,true);
    check(out,"swiglu");
    codes("down",19968);
    // Isolate the integer contract from any upstream BF16 rounding differences.
    B *sw=dev("swiglu");
    auto swHost=f.get("swiglu");
    vector<float> maxima(16);
    for(int i=0;i<16*19968;i++) maxima[i/19968]=max(maxima[i/19968],abs(float(swHost[i])));
    z.amax=b.put(maxima);
    quantize(16,19968,sw,z,0);
    codes("down",19968);
    // Second TP4 shard starts halfway through a group. MAX is full-row.
    vector<B> shard;
    auto all=a.get<signed char>("down8");
    vector<int> sums(16*20);
    vector<signed char> code;
    for(int r=0;r<16;r++) for(int j=0;j<4992;j++) {
        int idx=r*19968+4992+j;
        shard.push_back(swHost[idx]);
        code.push_back(all[idx]);
        sums[r*20+(128+j)/256]+=all[idx];
    }
    z.phase=128;
    quantize(16,4992,b.put(shard),z,0);
    exact("TP4 phase codes",readback(z.a,16*4992),code,4992);
    exact("TP4 phase sums",readback(z.sum,16*20),sums,20);
    z.phase=0;
    int *pos=b.put(vector<int>{0});
    Cache c{b.alloc<B>(4096),b.alloc<B>(4096),pos,16,32,global};
    B *q=src("q");
    prepare(c,16,q,src("k"),src("v"),0);
    check(q,"q");
    if(global) packed("v fused",readback((KV32*)c.v,128),reference(f,"v"));
    for(string name:{"k","v"}) {
        void *ptr=name=="k"?c.k:c.v;
        if(global) {
            auto ref=reference(f,name);
            if(name=="k") packed(name+" fused",(readback((KV32*)ptr,128)),ref);
            // Test pack on raw CPU data independently of RMS.
            auto raw=dev(name+"_raw");
            prepare(c,16,src("q"),src("k"),raw,0);
            packed(name+" independent",readback((KV32*)c.v,128),ref);
            unpack4<<<32,128>>>((KV32*)c.v,out);
            check(out,name);
        } else check((B*)ptr,name);
    }
    c.k=global?(void*)b.put(reference(f,"k")):dev("k");
    c.v=global?(void*)b.put(reference(f,"v")):dev("v");
    B *gate=dev("gate");
    q=dev("q");
    auto p=b.alloc<Partial>(16*32*splits(c,256));
    attention(c,16,256,q,gate,out,p,z,0);
    check(out,"gated");
    codes("o",4096);
    for(int r=0;r<16;r++) {
        ck(cudaMemcpy(pos,&r,4,cudaMemcpyHostToDevice));
        attention(c,1,256,q+r*4096,gate+r*4096,out+r*4096,p,{},0);
    }
    check(out,"gated");
    for(int h:{8,16}) {
        c.heads=h;
        if(global) {
            auto v=reference(f,"v"),k=reference(f,"k");
            for(int i=0;i<64;i++) {v[i]=v[8*(i/4)+i%4]; k[i]=k[8*(i/4)+i%4];}
            c.k=b.put(k);c.v=b.put(v);
        } else {
            auto k=f.get("k"),v=f.get("v");
            for(int i=0;i<2048;i++) {k[i]=k[256*(i/128)+i%128];v[i]=v[256*(i/128)+i%128];}
            c.k=b.put(k);c.v=b.put(v);
        }
        auto slice=[&](string name) {
            auto v=(replay&&name=="gated")?fast_gate:f.get(name);
            int w=h*128;
            for(int i=0;i<16*w;i++) v[i]=v[4096*(i/w)+i%w];
            v.resize(16*w);
            return v;
        };
        ck(cudaMemset(pos,0,4));
        attention(c,16,512,b.put(slice("q")),b.put(slice("gate")),out,p,{},0);
        exact("TP gated "+to_string(h),readback(out,16*h*128),slice("gated"),h*128);
    }
}
// Old V is zero, shadow V is 128, replacement is zero. Uniform scores make
// every accepted row visible, including across split and ring boundaries.
void transactions(bool global) {
    Arena b;
    cudaStream_t s;
    ck(cudaStreamCreate(&s));
    auto state=b.alloc<State>(1);
    auto accepted=b.alloc<int>(1);
    int cap=4200;
    Cache c{b.alloc<B>(cap*128),b.alloc<B>(cap*128),&state->pos,cap,8,global};
    B *zero=b.put(vector<B>(16*1024,B(0.f))),*v=b.put(vector<B>(16*128,B(128.f)));
    B *out=b.alloc<B>(1024);
    auto p=b.alloc<Partial>(8*splits(c,256));
    glimmer::Graph graph;
    ck(graph.capture(s,[&](cudaStream_t stream) {
        begin(state,16,cap,stream);
        prepare(c,16,zero,zero,v,stream);
        finish(state,0,accepted,false,stream);
        return cudaGetLastError();
    }));
    for(int L:{2047,2048,2049,4129}) for(int k=-1;k<16;k++) {
        State st{L};
        ck(cudaMemcpyAsync(state,&st,sizeof(st),cudaMemcpyHostToDevice,s));
        ck(cudaMemsetAsync(c.k,0,cap*128*sizeof(B),s));
        ck(cudaMemsetAsync(c.v,0,cap*128*sizeof(B),s));
        if(k<0) {
            begin(state,16,cap,s);
            prepare(c,16,zero,zero,v,s);
            finish(state,0,nullptr,true,s);
        } else {
            ck(cudaMemcpyAsync(accepted,&k,4,cudaMemcpyHostToDevice,s));
            ck(graph.replay(s));
        }
        ck(cudaStreamSynchronize(s));
        st=readback(state,1)[0];
        require(!st.error && !st.pending && st.pos==L+k+1 && st.accepted==k+1,"commit");
        begin(state,1,cap,s);
        prepare(c,1,zero,zero,zero,s);
        attention(c,1,256,zero,zero,out,p,{},s);
        finish(state,0,nullptr,true,s);
        ck(cudaStreamSynchronize(s));
        auto y=readback(out,1024);
        float expected=float(B(64.f*(k+1)/(global?st.pos+1:2048)));
        for(auto a:y) require(float(a)==expected,"visible KV after rollback");
    }
    ck(cudaStreamDestroy(s));
    cout<<"GPU commit/replay global="<<global<<" PASS"<<endl;
}
// Synthetic adapter checks routing, capture, tap indices and cache lifetimes.
// Every branch adds one. No model-quality inference is implied.
struct Synthetic final:Linear {
    B *ones;
    int projects=0,maxima=0;
    void project(Op op,int layer,int m,int width,Workspace &w,cudaStream_t s) override {
        projects++;
        auto clear=[&](B *p,int n){ck(cudaMemsetAsync(p,0,m*n*sizeof(B),s));};
        if(op==Op::qkvg) {
            clear(w.q,1024);clear(w.gate,1024);clear(w.k,128);clear(w.v,128);
        } else if(op==Op::gate_up) {
            clear(w.g,4992);clear(w.up,4992);
        } else if(op!=Op::head) {
            require(width==(op==Op::down?4992:1024),"linear width");
            ck(cudaMemcpyAsync(w.branch,ones,m*hidden*sizeof(B),cudaMemcpyDeviceToDevice,s));
        } else require(layer==52 && width==hidden,"head");
    }
    void maximum(Op,int,float*,cudaStream_t) override {maxima++;}
};
void engine_test() {
    Arena b;
    Synthetic lin;
    lin.ones=b.put(vector<B>(16*hidden,B(1.f)));
    Config c{8,4992,128,64,1024};
    Workspace w{};
    auto alloc=[&](int n){return b.alloc<B>(16*n);};
    w.res=alloc(hidden);w.x=alloc(hidden);w.branch=alloc(hidden);
    w.q=alloc(1024);w.gate=alloc(1024);w.k=alloc(128);w.v=alloc(128);
    w.g=alloc(4992);w.up=alloc(4992);w.taps=alloc(5*hidden);
    w.z={b.alloc<signed char>(16*hidden),b.alloc<half>(16),b.alloc<int>(16*26),b.alloc<float>(16)};
    w.state=b.put(vector<State>(1));
    w.partial=b.alloc<Partial>(16*8*splits(Cache{},1024));
    auto zero=b.put(vector<B>(17*hidden,B(0.f)));
    for(int i=0;i<52;i++) {
        c.layers[i]={zero,zero,zero,zero};
        int bytes=i%4==3?64*80:ring*256;
        w.keys[i]=b.alloc<unsigned char>(bytes);
        w.values[i]=b.alloc<unsigned char>(bytes);
    }
    c.final=lin.ones;
    Engine e(c,w,lin);
    cudaStream_t s;
    ck(cudaStreamCreate(&s));
    glimmer::Graph graph;
    ck(graph.capture(s,[&](cudaStream_t stream){
        ck(cudaMemsetAsync(w.res,0,16*hidden*sizeof(B),stream));
        e.shadow(16,stream);
        e.commit(4,stream);
        return cudaGetLastError();
    }));
    require(lin.projects==209 && lin.maxima==104,"routing");
    for(int i=0;i<2;i++) ck(graph.replay(s));
    ck(cudaStreamSynchronize(s));
    auto taps=readback(w.taps,5*16*hidden);
    for(int j=0;j<5;j++) for(int r=0;r<5*hidden;r++)
        require(float(taps[j*16*hidden+r])==4+24*j,"tap index");
    e.prefill(zero,17,[](int,int,B*,cudaStream_t){},s);
    ck(cudaStreamSynchronize(s));
    auto st=readback(w.state,1)[0];
    require(st.pos==27 && !st.pending && !st.error,"prefill after replay");
    // Independent coordinate projections at both ends of the layer range.
    // Each branch adds one, so the first tap is four and the final value
    // is 104 before removing the two selected components.
    vector<float> v(51*hidden);
    v[0]=1;
    v[50*hidden+1]=1;
    c.directions=b.put(v);
    Engine projected(c,w,lin);
    for(int m:{1,16}){
        glimmer::Graph test;
        ck(test.capture(s,[&](cudaStream_t stream){
            ck(cudaMemsetAsync(w.res,0,m*hidden*sizeof(B),stream));
            projected.shadow(m,stream);
            projected.commit(m-1,stream);
            return cudaGetLastError();
        }));
        ck(test.replay(s));
        ck(cudaStreamSynchronize(s));
        auto first=readback(w.taps,m*hidden);
        auto final=readback(w.res,m*hidden);
        auto normed=readback(w.x,m*hidden);
        auto quant=readback(w.z.a,m*hidden);
        for(int j=0;j<m*hidden;j+=hidden){
            require(float(first[j])==0 && float(first[j+1])==4,"direction.1 tap");
            require(float(final[j])==100 && float(final[j+1])==0 && float(final[j+2])==104,
                    "direction.51 residual");
            require(float(normed[j+1])==0 && quant[j+1]==0 && quant[j+2]==127,
                    "projected head input");
        }
    }
    ck(cudaStreamDestroy(s));
    cout<<"GPU synthetic 52 layers PASS"<<endl;
}
// Non-aligned causal tail and SWA wrap. Compare every output against
// independent double-precision attention on the actual stored BF16/Q4 KV.
void attention_oracle(bool g,int heads,int m,int chunk,int pos=2301){
    Arena b;
    int L=pos+m,slots=g?L:ring,w=heads*128;
    Cache c{nullptr,nullptr,b.put(vector<int>{pos}),L,heads,g};
    unsigned seed=127;
    auto random=[&](){seed=seed*1664525u+1013904223u;return float(seed>>8)*0x1p-23f-1.f;};
    vector<B> q(m*w),gate(m*w);
    for(auto& x:q)x=B(random()*3);
    for(auto& x:gate)x=B(random());
    vector<float> kv[2];
    for(int j=0;j<2;j++){
        int count=slots*c.kv()*128;
        auto& v=kv[j];v.resize(count);
        auto& dst=j?c.v:c.k;
        if(g){
            vector<KV32> a(count/32);
            for(auto& x:a){
                x.offset=half(-7.f+random());x.scale=half(.125f+random()*.04f);
                for(auto& u:x.bits)u=int((random()+1)*128);
            }
            dst=b.put(a);
            for(int i=0;i<count;i++){
                auto& x=a[i/32];
                int u=(x.bits[i%32/2]>>(4*(i%2)))&15;
                v[i]=float(B((u+float(x.offset))*float(x.scale)));
            }
        }else{
            vector<B> a(count);
            for(int i=0;i<count;i++)v[i]=float(a[i]=B(random()));
            dst=b.put(a);
        }
    }
    auto dq=b.put(q),dg=b.put(gate),out=b.alloc<B>(m*w);
    auto p=b.alloc<Partial>(m*heads*splits(c,chunk));
    attention(c,m,chunk,dq,dg,out,p,{},0);ck(cudaGetLastError());
    auto got=readback(out,m*w);
    // A non-null maximum selects the fused gate in the TP W4A8 graph.
    // Its output must also be identical to serial, with no tolerance.
    if(m>=8&&splits(c,chunk)<=32){
        Quant tp{};
        tp.amax=b.alloc<float>(m);
        attention(c,m,chunk,dq,dg,out,p,tp,0);ck(cudaGetLastError());
        exact("fused gate",readback(out,m*w),got,w);
    }
    for(int r=0;r<m;r++){
        int t=pos+r;ck(cudaMemcpy(c.pos,&t,4,cudaMemcpyHostToDevice));
        attention(c,1,chunk,dq+r*w,dg+r*w,out+r*w,p,{},0);ck(cudaGetLastError());
    }
    exact("serial",readback(out,m*w),got,w);
    double worst=0;int mismatch=0;
    for(int r=0;r<m;r++)for(int h=0;h<heads;h++){
        int off=r*w+h*128;
        double y[128]={},den=0,query[128];
        for(int d=0;d<128;d++)query[d]=float(q[off+d]);
        for(int t=g?0:max(0,pos+r-2047);t<=pos+r;t++){
            int base=c.index(t,h/16)*128;
            double z=0;
            for(int d=0;d<128;d++)z+=query[d]*kv[0][base+d];
            double weight=exp(z/sqrt(128.));den+=weight;
            for(int d=0;d<128;d++)y[d]+=weight*kv[1][base+d];
        }
        for(int d=0;d<128;d++){
            int i=off+d;
            B sig=B(1.f/(1.f+expf(-float(gate[i]))));
            float ref=float(B(float(B(float(y[d]/den)))*float(sig)));
            require(isfinite(float(got[i])),"nonfinite");
            mismatch+=ref!=float(got[i]);
            worst=max(worst,double(abs(ref-float(got[i]))));
        }
    }
    cout<<"CPU global="<<g<<" H="<<heads<<" M="<<m<<" chunk="<<chunk
        <<" diff="<<mismatch<<"/"<<m*w<<" max_abs="<<worst<<endl;
    require(worst<=0.00390625,"attention BF16 tolerance");
}
void bench(bool g,int L,int m,int chunk) {
    Arena b;
    int slots=g?L:ring;
    Cache c{b.alloc<B>(slots*256),b.alloc<B>(slots*256),b.put(vector<int>{L-m}),L,32,g};
    // Repeat nonzero projections throughout the cache, outside event timing.
    vector<B> vals(max(16,m)*4096);
    for(int i=0;i<int(vals.size());i++) vals[i]=B((i%31-15)/16.f);
    auto x=b.put(vals),q=b.alloc<B>(vals.size()),out=b.alloc<B>(vals.size());
    for(int t=max(0,L-slots);t<L;t+=16) {
        ck(cudaMemcpy(c.pos,&t,4,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(q,x,vals.size()*2,cudaMemcpyDeviceToDevice));
        prepare(c,16,q,x,x,0);
    }
    int pos=L-m;
    ck(cudaMemcpy(c.pos,&pos,4,cudaMemcpyHostToDevice));
    if(m>16){
        ck(cudaMemcpy(q,x,vals.size()*2,cudaMemcpyDeviceToDevice));
        prepare(c,m,q,x,x,0);
    }
    auto p=b.alloc<Partial>(m*32*splits(c,chunk));
    cudaEvent_t start,end;
    ck(cudaEventCreate(&start));ck(cudaEventCreate(&end));
    auto run=[&]{attention(c,m,chunk,q,x,out,p,{},0);ck(cudaGetLastError());};
    for(int i=0;i<3;i++) run();
    vector<float> samples;
    for(int j=0;j<31;j++) {
        ck(cudaEventRecord(start));
        run();
        ck(cudaEventRecord(end));ck(cudaEventSynchronize(end));
        float ms;
        ck(cudaEventElapsedTime(&ms,start,end));
        samples.push_back(ms*1000);
    }
    sort(samples.begin(),samples.end());
    ck(cudaEventDestroy(start));ck(cudaEventDestroy(end));
    cout<<"attention global="<<g<<" L="<<L<<" M="<<m<<" chunk="<<chunk<<" p50_us="
        <<samples[15]<<" p95_us="<<samples[29]<<endl;
}
int main(int argc,char **argv) try {
    if(argc==2 && string(argv[1])=="--synthetic"){
        init_attention();
        engine_test();
        return failed?1:0;
    }
    require(argc==4,"test_block_c_target FIXTURES RAW_INPUT_DIR --host|--gpu|--bench|--attention");
    string mode=argv[3];
    if(mode=="--attention"){
        init_attention();
        for(bool g:{false,true})for(int h:{8,16,32}){
            for(int chunk:{128,256,512})attention_oracle(g,h,16,chunk);
            attention_oracle(g,h,64,256);
            attention_oracle(g,h,128,512);
        }
        attention_oracle(true,32,16,128,32752);
        attention_oracle(true,32,16,256,8176);
        attention_oracle(true,32,16,512,32752);
        return failed?1:0;
    }
    if(mode=="--bench") {
        init_attention();
        for(int L:{2048,8192,32768}) for(bool g:{false,true})
            for(int m:{1,16,64,128}) for(int chunk:{128,256,512}){
                if(m>16 && L==32768)continue;
                bench(g,L,m,chunk);
            }
        return 0;
    }
    File ref(string(argv[1])+"/layer3_bf16_qad.safetensors");
    host(ref);
    if(mode=="--gpu") {
        init_attention();
        for(int i:{0,3}) {
            cout<<"layer="<<i<<endl;
            File f(string(argv[1])+"/layer"+to_string(i)+"_bf16_qad.safetensors");
            File a(string(argv[2])+"/inputs"+to_string(i)+".safetensors");
            fixtures(f,a,i==3);
            transactions(i==3);
        }
        engine_test();
        ck(cudaDeviceSynchronize());
    } else require(mode=="--host","mode");
    cout<<"failed exact comparisons="<<failed<<endl;
    return failed?1:0;
} catch(const exception &e) {
    cerr<<e.what()<<endl;
    return 2;
}
