#include "weights.hpp"
#include <nlohmann/json.hpp>
#include <openssl/sha.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <bit>
#include <cstring>
#include <future>
#include <set>
#include <stdexcept>
using J=nlohmann::json;
using namespace std;
namespace glimmer {
static_assert(endian::native==endian::little && sizeof(size_t)==8);
static void check(bool ok,const string& why){if(!ok)throw runtime_error(why);}
struct Pin {const char* name; size_t bytes; const char* digest;};
#include "pins.inc"
static string hexstr(const unsigned char* bytes,int len){
    const char* hex="0123456789abcdef";
    string out;
    for(int i=0;i<len;++i){out+=hex[bytes[i]>>4];out+=hex[bytes[i]&15];}
    return out;
}
static shared_ptr<const uint8_t> checked_map(const filesystem::path& dir,Pin f){
    auto path=dir/f.name;
    // Snapshot entries in the Hugging Face cache point to content blobs.
    // Validate the opened file, not the name. Do not block on a FIFO.
    int fd=open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NONBLOCK);
    check(fd>=0,"open "+path.string());
    struct stat st{};
    if(fstat(fd,&st)||!S_ISREG(st.st_mode)||size_t(st.st_size)!=f.bytes){
        close(fd); throw runtime_error("bad file size/type "+path.string());
    }
    auto p=mmap(nullptr,f.bytes,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    check(p!=MAP_FAILED,"mmap "+path.string());
    shared_ptr<const uint8_t> ptr(static_cast<uint8_t*>(p),[n=f.bytes](auto q){munmap(const_cast<uint8_t*>(q),n);});
    unsigned char digest[32];
    if(strlen(f.digest)==64){
        check(SHA256(ptr.get(),f.bytes,digest)&&hexstr(digest,32)==f.digest,"SHA256 "+path.string());
    }else{
        string blob="blob "+to_string(f.bytes);
        blob.push_back(0);blob.append(reinterpret_cast<const char*>(p),f.bytes);
        check(SHA1(reinterpret_cast<const uint8_t*>(blob.data()),blob.size(),digest)&&hexstr(digest,20)==f.digest,"git blob "+path.string());
    }
    return ptr;
}
static J parse(const uint8_t* p,size_t len){
    vector<set<string>> keys;
    return J::parse(p,p+len,[&](int,J::parse_event_t e,J& v){
        using E=J::parse_event_t;
        if(e==E::object_start)keys.emplace_back();
        if(e==E::key)check(keys.back().insert(v.get<string>()).second,"duplicate JSON key");
        if(e==E::object_end)keys.pop_back();
        return true;
    });
}
using Shape=vector<size_t>;
using Schema=map<string,pair<string,Shape>>;
static Schema schema(bool draft,map<string,pair<int,int>>& dims){
    Schema out;
    auto bf=[&](string s,Shape shape){out.emplace(s,make_pair("BF16",shape));};
    auto mat=[&](string s,size_t n,size_t k){
        dims.emplace(s,make_pair(n,k));
        out[s+".weight_packed"]={"U8",{n,k/2}};
        for(auto suffix:{".weight_scale",".weight_offset"})out[s+suffix]={"F16",{n,k/256}};
    };
    constexpr int H=6656,I=19968,V=202048;
    string prefix=draft?"":"model.language_model.";
    bf(prefix+"norm.weight",{H});
    if(draft){
        mat("fc",H,5*H);
        bf("hidden_norm.weight",{H});
        bf("candidate_selector.hidden_projection.weight",{256,H});
        for(auto s:{"candidate_selector.predecessor_codebook","candidate_selector.successor_codebook"})bf(s,{V,256});
    }else{
        mat(prefix+"embed_tokens",V,H);mat("lm_head",V,H);
    }
    for(int l=0;l<(draft?5:52);l++){
        string a=prefix+"layers."+to_string(l)+".";
        mat(a+"self_attn.q_proj",4096,H);
        mat(a+"self_attn.o_proj",H,4096);
        for(auto s:{"k_proj","v_proj"})mat(a+"self_attn."+s,draft?1024:256,H);
        for(auto s:{"gate_proj","up_proj"})mat(a+"mlp."+s,I,H);
        mat(a+"mlp.down_proj",H,I);
        for(auto s:{"input_layernorm","post_attention_layernorm"})bf(a+s+".weight",{H});
        if(draft){
            for(auto s:{"q_norm","k_norm"})bf(a+"self_attn."+s+".weight",{128});
            for(auto s:{"attention_conv","mlp_conv"}){
                bf(a+s+".base_kernel",{2,2,H});bf(a+s+".kernel_projection.weight",{1664,H});
            }
        }else{
            mat(a+"self_attn.gate_proj",4096,H);
            for(auto s:{"pre_feedforward_layernorm","post_feedforward_layernorm"})bf(a+s+".weight",{H});
        }
    }
    return out;
}
Weights::Weights(const filesystem::path& dir,bool draft){
    map<string,pair<int,int>> dims;
    auto expected=schema(draft,dims);
    J idx;
    const auto& files=draft?assistant_pins:target_pins;
    for(auto f:files)if(string(f.name).ends_with(".json")){
        auto p=checked_map(dir,f);
        auto j=parse(p.get(),f.bytes);
        if(string(f.name)=="model.safetensors.index.json")idx=move(j);
    }
    auto& wm=idx.at("weight_map");
    size_t total=0;
    set<string> seen;
    // Hash independent shards concurrently. No view is exposed before all pins pass.
    map<string,future<shared_ptr<const uint8_t>>> verified;
    for(auto f:files)if(string(f.name).ends_with(".safetensors"))
        verified.emplace(f.name,async(launch::async,[dir,f]{return checked_map(dir,f);}));
    for(auto f:files)if(string(f.name).ends_with(".safetensors")){
        auto p=verified.at(f.name).get();
        uint64_t h;
        memcpy(&h,p.get(),8);
        check(h>0 && h<=16*1024*1024 && h<f.bytes-8 && h%8==0 && p.get()[8]=='{',"header length");
        auto header=parse(p.get()+8,h);
        size_t bytes=f.bytes-8-h;
        vector<pair<size_t,size_t>> ranges;
        for(auto& [name,d]:header.items()){
            if(name=="__metadata__"){check(d.is_object(),"metadata");continue;}
            check(seen.insert(name).second && wm.at(name)==f.name,"index "+name);
            auto dt=d.at("dtype").get<string>();
            check(dt=="U8"||dt=="I8"||dt=="F16"||dt=="BF16","dtype "+name);
            size_t count=dt.size()==2?1:2;
            Shape shape;
            check(d.size()==3 && d.at("shape").is_array(),"schema "+name);
            for(auto& v:d.at("shape")){
                check(v.is_number_unsigned()&&v!=0&&v.get<size_t>()<=bytes/count,"shape "+name);
                shape.push_back(v.get<size_t>());count*=shape.back();
            }
            auto& os=d.at("data_offsets");
            check(os.is_array()&&os.size()==2&&os[0].is_number_unsigned()&&os[1].is_number_unsigned(),"offsets "+name);
            auto begin=os[0].get<size_t>(),end=os[1].get<size_t>();
            check(begin<=end&&end<=bytes&&end-begin==count,"bounds "+name);
            ranges.emplace_back(begin,end);
            if(!draft && string(f.name)=="model-00004-of-00004.safetensors"){
                check(name.starts_with("model.vision_"),"vision "+name);continue;
            }
            auto spec=expected.at(name);
            check(spec.first==dt&&spec.second==shape,"whitelist "+name);
            tensors.emplace(name,Tensor{p.get()+8+h+begin,count,shape,dt});
        }
        sort(ranges.begin(),ranges.end());
        size_t cur=0;
        for(auto [a,b]:ranges){check(a==cur,"hole/overlap");cur=b;}
        check(cur==bytes,"trailing data");total+=cur;
        maps.push_back(p);
    }
    check(total==idx.at("metadata").at("total_size")&&seen.size()==wm.size()&&tensors.size()==expected.size(),"incomplete set");
    for(auto& [key,nk]:dims)linear.emplace(key,Matrix{nk.first,nk.second,at(key+".weight_packed").data,
        at(key+".weight_scale").data,at(key+".weight_offset").data});
}
}
