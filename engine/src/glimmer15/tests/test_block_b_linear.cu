#include "glimmer/kernels/linear.cuh"
#ifdef GLIMMER_W4_NORM
#include "glimmer/kernels/attn_prep.cuh"
#endif
#include "glimmer/weights/weights.hpp"
#include <nlohmann/json.hpp>
#include <cmath>
#include <iostream>
#include <fstream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <stdexcept>
#include <memory>

namespace {
using namespace glimmer;
using namespace glimmer::linear;
using namespace std;
using json_t=nlohmann::json;
constexpr int H=6656,I=19968,V=202048;
const string prefix="model.language_model.layers.";
string fixtures;
void require(bool v,string s){if(!v)throw runtime_error(s);}
void check(cudaError_t rc,const char* file,int line){
    require(rc==cudaSuccess,string(file)+":"+to_string(line)+" "+cudaGetErrorString(rc));
}
#define CUDA(expr) check((expr),__FILE__,__LINE__)
template<class T> struct Gpu {
    T *p=nullptr;
    size_t n;
    explicit Gpu(size_t n,const T *src=nullptr):n(n){
        if(n)CUDA(cudaMalloc(&p,n*sizeof(T)));
        if(src)CUDA(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));
    }
    Gpu(const Gpu&)=delete;
    ~Gpu(){if(p)cudaFree(p);}
    vector<T> read()const{
        vector<T> h(n);
        CUDA(cudaMemcpy(h.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
        return h;
    }
};
struct Data {
    vector<uint8_t> raw;
    json_t header;
    explicit Data(string name,const string& dir=fixtures){
        ifstream f(dir+"/"+name+".safetensors",ios::binary|ios::ate);
        require(bool(f),"missing "+name);
        auto n=size_t(f.tellg()); f.seekg(0);
        uint64_t z=0;f.read((char*)&z,8);
        require(n>8&&z<n-8&&z<(1<<20),name+" header size");
        string s(z,' ');f.read(s.data(),z);
        header=json_t::parse(s);
        raw.resize(n-z-8);f.read((char*)raw.data(),raw.size());
        require(bool(f),name+" short fixture");
    }
    template<class T> const T *get(const string& key,size_t n)const{
        auto& v=header.at(key);auto& r=v.at("data_offsets");
        size_t a=r[0].get<size_t>(),b=r[1].get<size_t>();
        require(b<=raw.size()&&b==a+n*sizeof(T)&&a%alignof(T)==0,key+" bounds");
        return (const T*)(raw.data()+a);
    }
};
struct Pack {
    Layout l;
    Gpu<uint8_t> c;
    Gpu<Params> meta;
    explicit Pack(Packed p):l(p.layout),c(l.bytes(),p.codes.get()),meta(l.entries(),p.params.get()){}
    explicit Pack(Matrix m):Pack(pack(m,{0,m.n,0,m.k})){}
    Weight view()const{return {l,c.p,meta.p};}
    size_t bytes()const{return c.n+meta.n*4;}
};
struct Input {
    Gpu<bf> x,qdq;
    Gpu<int8_t> a;
    Gpu<half> scale;
    Gpu<int> sums;
    A8 data;
    Input(const bf *host,int k,int phase=0,const half *fixed=nullptr,int m=16):
        x(m*k,host),qdq(m*k),a(m*k),scale(m),sums(m*((k+phase+255)/256)),data{a.p,scale.p,sums.p}{
        CUDA(quantize(x.p,m,k,phase,data,qdq.p,fixed));
    }
};
template<class T> void exact(string tag,const vector<T>& v,const T *ref){
    if(!memcmp(v.data(),ref,v.size()*sizeof(T)))return;
    size_t diff=0,first=v.size();
    for(size_t i=0;i<v.size();++i)
        if(memcmp(&v[i],ref+i,sizeof(T))){++diff;first=min(i,first);}
    cerr<<tag<<" DIFFERENT "<<diff<<" / "<<v.size()<<" first index "<<first
        <<" got "<<float(v[first])<<" expected "<<float(ref[first])<<"\n";
    throw runtime_error(tag+" expected bit equality");
}
int bound_failures=0,proven_reductions=0;
void approx(string tag,const vector<bf>& v,const bf *ref,float atol=0.00025f){
    int diff=0,bad=0;float mx=0;
    for(size_t i=0;i<v.size();++i){
        float a=float(v[i]),b=float(ref[i]),e=fabsf(a-b);
        mx=max(mx,e);diff+=a!=b;
        bad+=!isfinite(a)||e>atol+0.008f*fabsf(b);
    }
    cout<<"compare "<<tag<<" bf16_different="<<diff<<"/"<<v.size()<<" max_abs="<<mx<<" outside_bound="<<bad<<"\n";
    bound_failures+=bad; // Preserve strict exit status, finish independent checks.
}
void invoke(const Job& j){
    Gpu<uint8_t> scratch(workspace(j));
    CUDA(launch(j,scratch.p,scratch.n));
    CUDA(cudaDeviceSynchronize());
}
#include "parity/dense_replay.cuh"
void quant_edges(){
    vector<bf> x(128*3);
    float cases[]={127,-127,.5,1.5,2.5,-.5,-1.5,-2.5};
    for(int i=0;i<128;++i){
        x[i]=bf(cases[i%8]);x[128+i]=bf(0.f);x[256+i]=bf(0x1p-24f);
    }
    Input z(x.data(),128,128,nullptr,3);
    int expected[]={127,-127,0,2,2,0,-2,-2};
    auto q=z.a.read();auto s=z.scale.read();auto a=z.sums.read();
    for(int i=0;i<128;++i)
        require(q[i]==expected[i%8]&&!q[128+i]&&q[256+i]==1,"quant tie");
    require(float(s[0])==1&&float(s[1])==0x1p-24f&&float(s[2])==0x1p-24f&&
            a[0]==0&&a[1]==0&&a[2]==128,"quant sums");
    require(launch(Job{},nullptr,0)==cudaErrorInvalidValue,"invalid job accepted");
    cout<<"PASS scale floor, RNE ties, signed values, phase and bad job\n";
}
void down_checks(){
    Data d("down_tp4");
    auto x=d.get<bf>("x",16*I);
    Input full(x,I);
    exact("a",full.a.read(),d.get<int8_t>("a",16*I));
    exact("scale",full.scale.read(),d.get<half>("a_scale",16));
    exact("A",full.sums.read(),d.get<int>("A",16*78));
    Matrix w{16,I,d.get<uint8_t>("codes",16*I/2),d.get<uint8_t>("scale",2*16*78),
             d.get<uint8_t>("offset",2*16*78)};
    for(int rank=-1;rank<4;++rank){
        int col=max(0,rank)*4992,k=rank<0?I:4992;
        vector<bf> local(k*16);
        for(int m=0;m<16;++m)copy_n(x+m*I+col,k,local.data()+m*k);
        Input a(local.data(),k,col%256,full.scale.p);
        Pack p(pack(w,{0,16,col,k}));
        auto ref=rank<0?d.get<float>("result",256):d.get<float>("partial",1024)+256*rank;
        auto qa=a.a.read();auto sums=a.sums.read();int G=p.l.groups();
        for(int m=0;m<16;++m)for(int g=0;g<G;++g){
            int start=max(0,g*256-p.l.phase),end=min(k,(g+1)*256-p.l.phase);
            int ag=accumulate(qa.data()+m*k+start,qa.data()+m*k+end,0);
            require(ag==sums[m*G+g],"partial A");
        }
        for(int m:{1,2,16})for(int sg:{8,16,32})for(int split:{1,4,8}){
            if(m==16&&sg==8&&split>1)continue;
            Job j;j.a=a.data;j.m=m;j.w[0]=p.view();j.split=split;j.subgroup=sg;
            j.tile=sg==8?(getenv("GLIMMER_PANEL")?16:8):sg==16?32:64;
            Gpu<float> y(m*16);j.out=y.p;
            if(workspace(j))require(launch(j,nullptr,0)==cudaErrorInvalidValue,"missing scratch accepted");
            invoke(j);
            exact("down rank="+to_string(rank)+" M="+to_string(m)+" sg="+to_string(sg)+" split="+to_string(split),y.read(),ref);
        }
    }
    cout<<"PASS W4A8 J + o*A, 4 TP partials, phases 0/128, all SG, tile32/64, split1/4/8 bitwise\n";
}
void bf16_checks(const Weights& draft){
    Data d("draft_q");
    Input a(d.get<bf>("x",16*H),H);
    Pack p(draft.matrices().at("layers.0.self_attn.q_proj"));
    auto ref=d.get<bf>("q",16*4096);
    for(int m:{1,2,16})for(int sg:{8,16,32})for(int split:{1,4,8}){
        if(m==16&&sg==8&&split>1)continue;
        Job j;j.x=a.x.p;j.m=m;j.w[0]=p.view();j.split=split;j.subgroup=sg;
        j.tile=sg==8?(getenv("GLIMMER_PANEL")?16:8):sg==16?32:64;
        Gpu<bf> y(m*4096);j.rounded=y.p;invoke(j);
        approx("draft_q m"+to_string(m)+" sg"+to_string(sg)+" split"+to_string(split),y.read(),ref);
    }
    for(string op:{"attention_conv","mlp_conv"}){
        Data c(op);
        auto& wt=draft.at("layers.0."+op+".kernel_projection.weight");
        Gpu<bf> w(wt.bytes/2,(const bf*)wt.data),y(16*1664);
        CUDA(conv_projection(a.x.p,w.p,y.p));
        approx(op,y.read(),c.get<bf>("delta",16*1664));
    }
}
void projection_checks(const Weights& target){
    for(int layer:{0,3}){
        string root=prefix+to_string(layer)+".";
        for(bool q8:{true,false}){
            Data d("layer"+to_string(layer)+(q8?"_integer":"_bf16_qad"));
            for(string tag:{"gate","attn_out","down","swiglu"}){
                bool mlp=tag=="down"||tag=="swiglu";
                int k=tag=="down"?I:tag=="attn_out"?4096:H;
                string input=tag=="gate"?"attn_input":tag=="down"?"swiglu":mlp?"ffn_input":"gated";
                Input a(d.get<bf>(input,16*k),k);
                Job j;
                if(q8)j.a=a.data;else j.x=a.qdq.p;
                vector<unique_ptr<Pack>> ws;
                vector<string> parts;
                if(tag=="gate")parts={"q","k","v","gate"};
                if(tag=="attn_out")parts={"o"};
                if(tag=="down")parts={"down"};
                if(tag=="swiglu"){parts={"gate","up"};j.swiglu=true;}
                int n=0;j.count=int(parts.size());
                for(int i=0;i<j.count;++i){
                    auto key=root+(mlp?"mlp.":"self_attn.")+parts[i]+"_proj";
                    ws.emplace_back(make_unique<Pack>(target.matrices().at(key)));
                    j.w[i]=ws.back()->view();if(!j.swiglu||!i)n+=j.w[i].l.n;
                }
                Gpu<bf> y(n*16);j.rounded=y.p;
                for(int split:{1,4}){
                    j.split=split;invoke(j);
                    auto out=y.read();
                    string label=tag+" layer"+to_string(layer)+(q8?" int":" qad")+" split"+to_string(split);
                    int width=ws.back()->l.n;
                    vector<bf> last(16*width);
                    for(int m=0;m<16;++m)copy_n(out.data()+m*n+n-width,width,last.data()+m*width);
                    auto ref=d.get<bf>(tag,16*width);
                    if(q8&&tag!="swiglu")exact(label,last,ref);
                    else approx(label,last,ref,tag=="swiglu"?0.002f:0.00025f);
                    if(!q8&&j.swiglu&&getenv("GLIMMER_PROOF_DIR"))
                        proven_reductions+=replay_qad(j,out,ref,layer);
                    if(j.count>1){
                        vector<vector<bf>> individual;
                        for(int part=0;part<j.count;++part){
                            Job z;z.x=j.x;z.a=j.a;z.w[0]=j.w[part];z.split=split;
                            int cols=z.w[0].l.n;
                            Gpu<bf> single(cols*16);z.rounded=single.p;invoke(z);
                            individual.push_back(single.read());
                            if(!j.swiglu){
                                int start=0;for(int h=0;h<part;++h)start+=j.w[h].l.n;
                                for(int m=0;m<16;++m)
                                    require(!memcmp(out.data()+m*n+start,individual.back().data()+m*cols,2*cols),"fused QKVG mismatch");
                            }
                        }
                        if(j.swiglu){
                            vector<bf> ref_silu(n*16);
                            for(int i=0;i<16*n;++i){
                                float g=float(individual[0][i]);
                                ref_silu[i]=bf(float(bf(g/(1.f+expf(-g))))*float(individual[1][i]));
                            }
                            approx(label+" vs separate",out,ref_silu.data(),0.000001f);
                        }
                    }
                }
            }
        }
    }
    cout<<"Checked layers 0/3 gate, O, down, SwiGLU, fused QKVG and paired MLP\n";
}

void corners(){
    constexpr int k=4992,n=77,k0=5120;
    vector<uint8_t> codes(n*k0/2);
    vector<half> sc(n*k0/256),off(sc.size());
    vector<bf> x(16*k);
    for(size_t i=0;i<codes.size();i++)codes[i]=uint8_t(i*37+i/7);
    for(size_t i=0;i<sc.size();i++){sc[i]=ldexpf(1,-4-int(i%3));off[i]=-2.25f-int(i%6);}
    for(int i=0;i<16*k;i++)x[i]=float((17*i+i/11)%7-3);
    Matrix mat{n,k0,codes.data(),(const uint8_t*)sc.data(),(const uint8_t*)off.data()};
    Pack p(pack(mat,{0,n,128,k}));
    Input a(x.data(),k,128);
    vector<float> ref(16*n);
    for(int i=0;i<16;++i)for(int j=0;j<n;++j){
        double sum=0;
        for(int h=0;h<k;++h){
            int idx=j*k0+128+h;
            int q=(codes[idx/2]>>((idx%2)*4))&15;
            sum+=float(x[i*k+h])*float(bf((q+float(off[idx/256]))*float(sc[idx/256])));
        }
        ref[i*n+j]=float(sum);
    }
    for(int m:{1,2,15,16})for(int s:{1,4,8})for(int sg:{8,16,32}){
        Gpu<float> y(m*n);
        Job j;j.m=m;j.w[0]=p.view();j.x=a.x.p;j.split=s;j.subgroup=sg;j.tile=sg==32?64:32;
        j.out=y.p;invoke(j);
        exact("synthetic binary fractions phase128",y.read(),ref.data());
    }
    CUDA(cudaMemset(a.x.p,0,a.x.n*sizeof(bf)));
    for(Head mode:{Head::draft16,Head::greedy}){
        int l=mode==Head::greedy?1:16;
        Gpu<Hit> hits(15*l);
        Job j;j.head=mode;j.top=hits.p;j.m=15;j.x=a.x.p;j.w[0]=p.view();j.base_id=1234;
        invoke(j);auto v=hits.read();
        for(int i=0;i<15*l;++i)require(!v[i].score&&v[i].id==1234+i%l,"head tie");
    }
    cout<<"PASS exact BF16 binary fractions N77 K4992 phase128, zero-logit ties across tiles\n";
}
bool better(Hit a,Hit b){return a.score>b.score||(a.score==b.score&&a.id<b.id);}
void head_checks(const Weights& target){
    Data d("selector"),q("draft_q");
    auto mat=target.matrices().at("lm_head");
    Input src(q.get<bf>("x",16*H),H);
    const auto hidden=d.get<bf>("hidden",15*H);
    require(!memcmp(hidden,q.get<bf>("x",16*H)+H,15*H*2),"selector input");
    auto ref=d.get<float>("unary",15*16);
    auto ids=d.get<int64_t>("ids",15*16);
    vector<Hit> all;
    for(int tp:{1,2,4}){
        vector<vector<Hit>> ranks(15);
        for(int rank=0;rank<tp;++rank){
            int n=V/tp,base=rank*n;
            Pack p(pack(mat,{base,n,0,H}));
            for(Head mode:{Head::draft16,Head::greedy}){
                int l=mode==Head::draft16?16:1,m=mode==Head::draft16?15:16;
                Job j;j.m=m;j.head=mode;j.w[0]=p.view();j.base_id=base;
                if(l==16)j.x=src.x.p+H;else j.a=src.data;
                Gpu<Hit> top(m*l);
                Gpu<float> out(m*n);
                j.top=top.p;j.out=out.p;invoke(j);
                auto got=top.read();auto full=out.read();
                j.out=nullptr;invoke(j);auto only=top.read();
                require(!memcmp(got.data(),only.data(),got.size()*sizeof(Hit)),"head with/without full logits");
                for(int i=0;i<m;++i){
                    vector<Hit> h(n);
                    for(int z=0;z<n;++z)h[z]={full[i*n+z],base+z};
                    partial_sort(h.begin(),h.begin()+l,h.end(),better);
                    require(!memcmp(h.data(),got.data()+i*l,l*sizeof(Hit)),"head tile merge");
                    if(l==16)ranks[i].insert(ranks[i].end(),h.begin(),h.begin()+l);
                }
                if(l==1){
                    Job raw;raw.m=m;raw.a=src.data;raw.w[0]=p.view();raw.out=out.p;invoke(raw);
                    auto u=out.read();
                    for(int i=0;i<n*m;++i){
                        float ref_y=20.f*tanhf(float(bf(u[i]))*0.19611613513818404f/20.f);
                        require(fabsf(full[i]-ref_y)<=5e-6f,"greedy softcap");
                    }
                }
            }
        }
        int bad=0;float mx=0;
        for(int i=0;i<15;++i){
            auto& h=ranks[i];sort(h.begin(),h.end(),better);
            for(int z=0;z<16;++z){
                int v=i*16+z;
                if(tp==1)all.push_back(h[z]);
                require(h[z].score==all[v].score&&h[z].id==all[v].id,"TP head merge");
                bad+=h[z].id!=ids[v];mx=max(mx,fabsf(h[z].score-ref[v]));
            }
        }
        cout<<"head TP"<<tp<<" draft fixture id_diff="<<bad<<"/240 score_max_abs="<<mx<<"\n";
        require(!bad&&!mx,"selector fixture top16");
    }
    cout<<"PASS 1/2/4 rank head vs full logits, selector, greedy softcap and V tails\n";
}

template<class F> double measure(F run,int reps){
    cudaEvent_t a,b;
    CUDA(cudaEventCreate(&a));CUDA(cudaEventCreate(&b));
    for(int i=0;i<3;++i)run();
    float times[5];
    for(float& ms:times){
        CUDA(cudaEventRecord(a));
        for(int i=0;i<reps;++i)run();
        CUDA(cudaEventRecord(b));CUDA(cudaEventSynchronize(b));CUDA(cudaEventElapsedTime(&ms,a,b));
    }
    CUDA(cudaEventDestroy(a));CUDA(cudaEventDestroy(b));
    sort(times,times+5);return double(times[2])*1000/reps;
}
void bench(const Weights& t,const Weights& d){
    Data q("draft_q"),u("down_tp4");
    Input full_down(u.get<bf>("x",16*I),I);
    cout<<"BENCH format path K N M phase SG tile split us useful_GBps\n"<<fixed<<setprecision(3);
    for(int ranks:{1,2,4}){
        for(string key:{"self_attn.q_proj","mlp.gate_proj","mlp.down_proj","lm_head"}){
            auto mat=t.matrices().at(key=="lm_head"?key:prefix+"0."+key);
            bool down=key=="mlp.down_proj",head=key=="lm_head";
            int k=down?I/ranks:H,n=down?H:mat.n/ranks,col=down&&ranks==4?k:0;
            Pack p(pack(mat,{0,n,col,k}));
            vector<bf> x(16*k);
            auto src=down?u.get<bf>("x",16*I):q.get<bf>("x",16*H);
            for(int r=0;r<16;++r)copy_n(src+r*mat.k+col,k,x.data()+r*k);
            Input a(x.data(),k,col%256,down?full_down.scale.p:nullptr);
            Gpu<bf> y(16*n);Gpu<Hit> hits(16*16);
            for(bool i8:{true,false})for(int m:{1,2,16}){
                if(head&&m<16)continue;
                Job j;j.w[0]=p.view();j.m=m;
                if(i8)j.a=a.data;else j.x=a.x.p;
                if(head){
                    j.head=i8?Head::greedy:Head::draft16;j.m=i8?16:15;j.top=hits.p;
                }else j.rounded=y.p;
                for(int s:{1,4,8})for(int variant:{8,16,32}){
                    if(head&&(s>1||variant!=8))continue;
                    if(m==16&&variant==16&&(!i8||(s>1&&!getenv("GLIMMER_PANEL"))))continue;
                    j.compact=getenv("GLIMMER_COMPACT")&&i8&&m==16&&s>1;j.split=s;j.tile=m==16&&variant==16?(getenv("GLIMMER_PANEL")?16:8):m==16&&variant==32?32:64;j.subgroup=variant;
                    Gpu<uint8_t> scratch(workspace(j));
                    double us=measure([&]{CUDA(launch(j,scratch.p,scratch.n));},head?3:10);
                    cout<<"BENCH "<<(i8?"W4A8":"W4A16")<<(head?(i8?"_top1":"_top16"):"")
                        <<" "<<k<<" "<<n<<" "<<j.m<<" "<<p.l.phase<<" "<<(m<3?variant:0)<<" "
                        <<(m<3?0:j.tile)<<" "<<s<<" "<<us<<" "<<p.bytes()/us/1000<<"\n";
                }
            }
        }
    }
    auto& w=d.at("layers.0.attention_conv.kernel_projection.weight");
    Gpu<bf> ww(w.bytes/2,(const bf*)w.data),x(16*H,q.get<bf>("x",16*H)),y(16*1664);
    double us=measure([&]{CUDA(conv_projection(x.p,ww.p,y.p));},10);
    cout<<"BENCH conv 6656 1664 16 0 0 8 4 "<<us<<" "<<w.bytes/us/1000<<"\n";
}
// Test an entire large job against the same rows processed independently.
// Use FP32 before the BF16 cast so cancellation cannot hide a bad tile.
void verify_rows(Job j,int n){
    int k=j.w[0].l.k,G=j.w[0].l.groups();
    Gpu<float> y(j.m*n),ref(j.m*n);
    j.out=y.p;j.rounded=nullptr;
    invoke(j);
    for(int h=0;h<j.m;h+=16){
        Job v=j;v.m=16;v.out=ref.p+h*n;v.tile=32;
        if(v.x)v.x+=h*k;
        if(v.a.a){v.a.a+=h*k;v.a.scale+=h;v.a.sums+=h*G;}
        invoke(v);
    }
    exact("M16 slices K"+to_string(k)+" N"+to_string(n)+" M"+to_string(j.m),y.read(),ref.read().data());
}
// Match the draft engine's second BF16 rounding after SiLU.
__global__ void draft_silu(bf *g,const bf *u){
    int i=blockIdx.x*256+threadIdx.x;
    float a=float(g[i]);
    g[i]=bf(a/(1.f+expf(-a)))*u[i];
}
void fusions(const Weights& target,const Weights& draft){
    Data q("draft_q");
    Input a(q.get<bf>("x",16*H),H);
    for(int tp:{1,2})for(bool mlp:{false,true}){
        int width=mlp?I/tp:6144/tp;
        Gpu<bf> ref(16*(mlp?width*2:width)),y(16*width);
        Job j;j.count=mlp?2:3;j.x=a.x.p;j.swiglu=mlp;
        j.split=mlp?tp:8;j.q_split=mlp?0:4*tp;
        if(mlp)j.rounded=y.p;
        vector<unique_ptr<Pack>> packs;
        Job separate[3];size_t mem=0,bytes=0;
        int off=0;
        for(int i=0;i<j.count;i++){
            string key=mlp?(i?"mlp.up":"mlp.gate"):(i?(i==1?"self_attn.k":"self_attn.v"):"self_attn.q");
            auto mat=draft.matrices().at("layers.0."+key+"_proj");
            packs.emplace_back(make_unique<Pack>(pack(mat,{0,mat.n/tp,0,H})));
            bytes+=packs.back()->bytes();
            Job &v=separate[i];
            v.w[0]=j.w[i]=packs.back()->view();v.x=j.x;
            v.split=i||mlp?j.split:j.q_split;
            v.rounded=ref.p+off;
            if(!mlp)j.direct[i]=y.p+off;
            mem=max(mem,workspace(v));
            off+=16*mat.n/tp;
        }
        Gpu<uint8_t> tmp(max(mem,workspace(j)));
        auto single=[&]{
            for(int i=0;i<j.count;i++)CUDA(launch(separate[i],tmp.p,tmp.n));
            if(mlp)draft_silu<<<16*width/256,256>>>(ref.p,ref.p+16*width);
        };
        auto fused=[&]{CUDA(launch(j,tmp.p,tmp.n));};
        single();fused();
        exact("draft fusion",y.read(),ref.read().data());
        double before=measure(single,20),after=measure(fused,20);
        cout<<"DRAFT "<<(mlp?"MLP":"QKV")<<" "<<tp<<" "<<before<<" "<<after<<" "
            <<bytes/before/1000<<" "<<bytes/after/1000<<" exact\n";
    }
    Pack g(target.matrices().at(prefix+"0.mlp.gate_proj"));
    Pack u(target.matrices().at(prefix+"0.mlp.up_proj"));
    Gpu<bf> out(16*I);
    Gpu<int8_t> data(16*I);Gpu<half> scale(16);Gpu<int> sums(16*78);
    Gpu<float> peaks(16*(I/128));
    A8 dst{data.p,scale.p,sums.p};
    Job j;j.w[0]=g.view();j.w[1]=u.view();j.count=2;j.a=a.data;
    j.swiglu=true;j.rounded=out.p;
    for(bool single:{true,false}){
        j.single_silu=single;
        invoke(j);
        Input ref(out.read().data(),I);
        Job direct=j;direct.rounded=nullptr;
        auto fused=[&]{CUDA(swiglu_a8(direct,dst,peaks.p));};
        fused();
        exact("direct INT8",data.read(),ref.a.read().data());
        exact("direct scale",scale.read(),ref.scale.read().data());
        exact("direct sums",sums.read(),ref.sums.read().data());
#ifdef GLIMMER_W4_NORM
        target::Quant z{data.p,scale.p,sums.p,peaks.p};
        double chain=measure([&]{
            CUDA(launch(j,nullptr,0));
            target::quantize_local(16,I,out.p,z,nullptr);
        },20);
        cout<<"CHAIN "<<single<<" "<<chain<<"\n";
#endif
        double us=measure(fused,20);
        cout<<"DIRECT "<<single<<" "<<us<<" "<<(g.bytes()+u.bytes())/us/1000<<" exact\n";
    }
    cout<<"PASS M16 draft Q/K/V, draft MLP, direct A8 scales, int8 and A_g\n";
}
#ifdef GLIMMER_W4_NORM
// Link norm_quant_sm86.o for a separate before/after measurement.
// Row 17 forces the general path for an exact device reference.
void norm_checks(){
    Data q("draft_q"),d("down_tp4");
    for(bool ffn:{false,true}){
        int k=ffn?I:H;
        auto ptr=ffn?d.get<bf>("x",16*I):q.get<bf>("x",16*H);
        vector<bf> input(17*k);
        copy_n(ptr,16*k,input.data());
        copy_n(ptr,k,input.data()+16*k);
        Gpu<bf> x(input.size(),input.data()),res(input.size(),input.data()),ref(input.size(),input.data());
        Gpu<bf> out(input.size()),expected(input.size());
        Gpu<int8_t> a(16*k),a0(17*k);
        Gpu<half> scale(16),scale0(17);
        Gpu<float> peak(16),peak0(17);
        Gpu<int> sums(16*k/256),sums0(17*k/256);
        auto run=[&](bool generic){
            int m=generic?17:16;
            target::Quant z=generic?target::Quant{a0.p,scale0.p,sums0.p,peak0.p}:
                                    target::Quant{a.p,scale.p,sums.p,peak.p};
            if(ffn)target::quantize_local(m,k,x.p,z,nullptr);
            else target::norm(m,generic?ref.p:res.p,x.p,x.p,x.p+k,generic?expected.p:out.p,z,false,nullptr);
        };
        run(true);run(false);
        exact("norm INT8",a.read(),a0.read().data());
        exact("norm peak",peak.read(),peak0.read().data());
        exact("norm scale",scale.read(),scale0.read().data());
        exact("norm sums",sums.read(),sums0.read().data());
        if(!ffn){
            auto h=out.read(),v=res.read();h.resize(16*k);v.resize(16*k);
            exact("norm output",h,expected.read().data());
            exact("norm residual",v,ref.read().data());
        }
        double cost=measure([&]{run(false);},200);
        cout<<"NORM "<<k<<" "<<cost<<" exact\n";
    }
}
#endif
void wave3(const Weights& target,const Weights& draft,bool sweep,bool decode){
    Data q("draft_q"),d("down_tp4");
    cout<<"W3 op TP type K N M phase tile split sg us GBps TOPS\n"<<fixed<<setprecision(4);
    for(int tp:{4,2,1})for(string op:{"q","gate","down","o","qkvg","qspec","swiglu","head","down0"}){
        if(op=="down0"&&(tp!=4||sweep))continue;
        bool down=op=="down"||op=="down0",o=op=="o",head=op=="head";
        if(sweep&&(head||op=="qkvg"||op=="qspec"||op=="swiglu"))continue;
        int k=down?I/tp:o?4096/tp:H,col=op=="down"&&tp==4?k:0;
        int n=0;size_t bytes=0;
        vector<unique_ptr<Pack>> packed;
        Job j;j.count=0;
        auto add=[&](string name,int width){
            auto mat=target.matrices().at(head?"lm_head":prefix+"0."+name+"_proj");
            packed.push_back(make_unique<Pack>(pack(mat,{0,width,col,k})));
            bytes+=packed.back()->bytes();n+=width;
            j.w[j.count++]=packed.back()->view();
        };
        if(head)add("",V/tp);
        else if(down)add("mlp.down",H);
        else if(o)add("self_attn.o",H);
        else if(op=="q"||op=="qkvg"||op=="qspec"){
            add("self_attn.q",4096/tp);
            if(op!="q"){
                // qspec exercises the requested widths separately. The real
                // runner shards whole K/V heads, replicating them at TP4.
                int kv=op=="qspec"?(tp==1?128:64):(tp==1?256:128);
                add("self_attn.k",kv);add("self_attn.v",kv);
                add("self_attn.gate",4096/tp);
            }
        }else{
            add("mlp.gate",I/tp);
            if(op=="swiglu"){j.swiglu=true;add("mlp.up",I/tp);}
        }
        int width=j.swiglu?n/2:n;
        int rows=head||sweep||decode?16:128;
        vector<bf> x(rows*k);
        auto src=down?d.get<bf>("x",16*I):q.get<bf>("x",16*H);
        for(int r=0;r<rows;++r)
            copy_n(src+((r+r/16)%16)*(down?I:H)+col,k,x.data()+r*k);
        Input a(x.data(),k,col%256,nullptr,rows);
        Gpu<bf> y(head?0:rows*width);Gpu<Hit> hits(16*16);
        for(bool i8:{true,false}){
            j.a=i8?a.data:A8{};j.x=i8?nullptr:a.x.p;
            j.rounded=y.p;
            if(head){j.head=i8?Head::greedy:Head::draft16;j.top=hits.p;}
            auto bench_job=[&]{
                Gpu<uint8_t> scratch(workspace(j));
                double us=measure([&]{CUDA(launch(j,scratch.p,scratch.n));},head?5:sweep?10:20);
                cout<<"W3 "<<op<<" "<<tp<<" "<<(i8?"A8":"A16")<<" "<<k<<" "<<n<<" "<<j.m<<" "
                    <<col%256<<" "<<j.tile<<" "<<j.split<<" "<<j.subgroup<<" "<<us<<" "
                    <<bytes/us/1000<<" "<<2.*n*k*j.m/us/1e6<<"\n";
            };
            if(decode){
                if(!i8&&j.count>1)continue;
                Gpu<int> halves(16*4);
                Gpu<float> fp(16*width);
                j.m=head&&!i8?15:16;
                j.split=head?1:min(j.w[0].l.groups(),n>=16000?1:n>=8000?4:n>=3600&&k==H?4:8);
                if(!i8&&down)j.split=2;
                if(i8&&(o||down)){
                    j.split=4/tp;
                    j.quarters=tp<4;j.half_sums=halves.p;
                    if(k==I)j.tile=16;
                }
                if(j.count==4)j.split=4;
                if(j.swiglu){j.single_silu=true;j.split=1;}
                j.compact=i8&&j.split>1;
                if(!head)verify_rows(j,width);
                if(j.count==4){
                    int off=0;
                    for(int h=0;h<4;h++){
                        j.direct[h]=y.p+off;off+=16*j.w[h].l.n;
                    }
                    j.rounded=nullptr;
                }
                if(tp>1&&(o||down)){j.rounded=nullptr;j.out=fp.p;}
                bench_job();
                if(i8&&!head){
                    // The serial path returns the two separate gate/up arrays.
                    Job v=j;v.swiglu=false;v.m=1;v.rounded=nullptr;
                    for(auto &dest:v.direct)dest=nullptr;
                    Gpu<float> one(n),ref(16*n);
                    v.out=one.p;invoke(v);
                    v.m=16;v.tile=32;v.out=ref.p;invoke(v);
                    exact("serial vs tensor row 0 "+op,one.read(),ref.read().data());
                }
                j.out=nullptr;j.tile=0;j.quarters=false;j.half_sums=nullptr;
                for(auto &v:j.direct)v=nullptr;
            }else if(sweep){
                for(int tile:{8,16,32,64})for(int sg:{8,16})for(int split:{1,2,4,8,16}){
                    if(split>j.w[0].l.groups()||(tile>=32&&sg==16))continue;
                    j.tile=tile;j.subgroup=sg;j.split=split;j.compact=i8;
                    verify_rows(j,width);
                    bench_job();
                }
            }else for(int m:{16,64,128}){
                if(head&&m!=16)continue;
                j.m=head&&!i8?15:m;
                if(!head){
                    verify_rows(j,width);
                    if(op=="qkvg"&&i8){
                        j.split=4;j.compact=true;verify_rows(j,width);bench_job();
                        j.split=1;j.compact=false;
                    }
                    if(i8&&(o||down)&&tp<4){
                        Gpu<int> halves(m*4);
                        j.split=4/tp;j.compact=true;j.quarters=true;j.half_sums=halves.p;
                        verify_rows(j,width);
                        j.split=1;j.compact=false;j.quarters=false;j.half_sums=nullptr;
                    }
                    if(m==64&&tp==4){
                        j.split=4;verify_rows(j,width);
                        if(i8){j.compact=true;verify_rows(j,width);}
                        j.split=1;j.compact=false;
                    }
                }
                bench_job();
                if(m!=16&&getenv("GLIMMER_STAGES")){
                    j.tile=32;verify_rows(j,width);bench_job();j.tile=0;
                    if(i8)for(int sg:{16,32}){j.subgroup=sg;verify_rows(j,width);bench_job();}
                    j.subgroup=8;
                }
            }
        }
    }
    if(sweep)return;
    auto& w=draft.at("layers.0.attention_conv.kernel_projection.weight");
    vector<bf> host(128*H);
    for(int r=0;r<128;++r)copy_n(q.get<bf>("x",16*H)+((r+r/16)%16)*H,H,host.data()+r*H);
    Gpu<bf> ww(w.bytes/2,(const bf*)w.data),x(host.size(),host.data()),ref(128*1664);
    for(int h=0;h<128;h+=16)CUDA(conv_projection(x.p+h*H,ww.p,ref.p+h*1664));
    for(int m:{16,64,128}){
        Gpu<bf> y(m*1664);
        double us=measure([&]{CUDA(conv_prefill(x.p,ww.p,y.p,m));},20);
        exact("conv chunks",y.read(),ref.read().data());
        cout<<"W3 conv 1 BF16 6656 1664 "<<m<<" 0 8 4 4 "<<us<<" "<<w.bytes/us/1000<<" "
            <<2.*1664*H*m/us/1e6<<"\n";
    }
    if(decode)cout<<"PASS M1 W4A8, M16 FP32 vs tile32 and BF16 conv, real packed weights\n";
    else cout<<"PASS M64/M128 vs M16 FP32 and BF16 conv, real packed weights\n";
}
} // namespace
int main(int argc,char **argv){
    try{
#ifdef GLIMMER_W4_NORM
        if(argc==4&&string(argv[3])=="--norm"){
            fixtures=argv[2];norm_checks();return 0;
        }
#endif
        if(argc!=4||!(string(argv[3])=="--fusions"||string(argv[3])=="--test"||string(argv[3])=="--bench"||string(argv[3])=="--both"||string(argv[3])=="--decode"||string(argv[3])=="--wave3"||string(argv[3])=="--sweep")){
            cerr<<"Usage: test_block_b_linear MODEL_ROOT FIXTURE_DIR --test|--bench|--both|--wave3|--sweep|--decode|--fusions\n";
            return 2;
        }
        cout<<unitbuf;
        fixtures=argv[2];
        cudaDeviceProp prop{};
        CUDA(cudaGetDeviceProperties(&prop,0));
        require(prop.major==8&&(prop.minor==6||prop.minor==9),"requires sm_86 or sm_89");
        cout<<"device "<<prop.name<<" SM "<<prop.multiProcessorCount<<"\n";
        bool test=string(argv[3])=="--test"||string(argv[3])=="--both";
        if(test){quant_edges();corners();down_checks();}
        Weights draft(string(argv[1])+"/packed-int4-assistant",true);
        if(test)bf16_checks(draft);
        Weights target(string(argv[1])+"/packed-int4",false);
        if(test){projection_checks(target);head_checks(target);require(bound_failures==proven_reductions,to_string(bound_failures)+" elements beyond BF16 tolerance, proven="+to_string(proven_reductions));
            cout<<"PASS Block B linear tests, CPU outliers proven by dense FP32 bit replay="<<proven_reductions<<"\n";}
        if(string(argv[3])=="--fusions")fusions(target,draft);
        else if(string(argv[3])=="--decode"||string(argv[3])=="--wave3"||string(argv[3])=="--sweep")wave3(target,draft,string(argv[3])=="--sweep",string(argv[3])=="--decode");
        else if(string(argv[3])!="--test")bench(target,draft);
        CUDA(cudaDeviceSynchronize());
        return 0;
    }catch(const exception& e){cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
