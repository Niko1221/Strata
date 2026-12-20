#include "control.hpp"
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string_view>

namespace glimmer {
namespace {
constexpr int width=6656, layers=51;
void check(bool ok,const char* what) {
    if(!ok) throw std::runtime_error(std::string("control vector: ")+what);
}
template<typename T> T number(std::string_view text) {
    T n{};
    auto end=text.data()+text.size();
    auto r=std::from_chars(text.data(),end,n);
    check(r.ec==std::errc{} && r.ptr==end,"invalid number");
    return n;
}
struct Reader {
    std::ifstream f;
    void read(void* dst,size_t n) {
        check(bool(f.read(static_cast<char*>(dst),n)),"truncated GGUF");
    }
    template<typename T> T get() {
        T x;
        read(&x,sizeof x);
        return x;
    }
    std::string str() {
        auto size=get<uint64_t>();
        check(size<=4096,"oversized string");
        std::string s(size,' ');
        read(s.data(),size);
        return s;
    }
};
}
void Control::load(const std::string& path,const std::string& strength,const std::string& range) {
    auto colon=range.find(':');
    check(colon!=std::string::npos,"expected first:last");
    first=number<int>(range.substr(0,colon));
    last=number<int>(range.substr(colon+1));
    scale=number<float>(strength);
    check(first>=1 && first<=last && last<=layers && std::isfinite(scale),"invalid range or scale");
    directions.clear();
    if(path.empty()) return;

    Reader r{std::ifstream(path,std::ios::binary)};
    check(r.f.is_open(),"cannot open GGUF");
    check(r.get<uint32_t>()==0x46554747 && r.get<uint32_t>()==3,"expected GGUF v3");
    check(r.get<uint64_t>()==layers,"expected 51 tensors");
    auto count=r.get<uint64_t>();
    check(count<=128,"too many fields");
    std::set<std::string> keys;
    for(uint64_t i=0;i<count;i++){
        auto key=r.str();
        check(keys.insert(key).second,"duplicate field");
        auto type=r.get<uint32_t>();
        if(key=="general.architecture") check(type==8 && r.str()=="controlvector","wrong architecture");
        else if(key=="controlvector.model_hint") check(type==8 && r.str()=="muse-glimmer","wrong model");
        else if(key=="controlvector.layer_count") check(type==4 && r.get<uint32_t>()==layers,"wrong layer count");
        else if(key=="general.alignment") check(type==4 && r.get<uint32_t>()==32,"unsupported alignment");
        else if(type==8) r.str();
        else if(type==4) r.get<uint32_t>();
        else check(false,"unsupported metadata");
    }
    check(keys.count("general.architecture") && keys.count("controlvector.layer_count"),"missing metadata");
    std::array<int,layers> slot{};
    std::set<uint64_t> offsets;
    constexpr size_t bytes=width*sizeof(float);
    for(int i=0;i<layers;i++){
        auto name=r.str();
        check(name.compare(0,10,"direction.")==0,"expected direction.N");
        int layer=number<int>(name.substr(10));
        check(layer>=1 && layer<=layers && name=="direction."+std::to_string(layer),"invalid layer");
        check(r.get<uint32_t>()==1 && r.get<uint64_t>()==width && r.get<uint32_t>()==0,"expected F32[6656]");
        auto offset=r.get<uint64_t>();
        check(offset<layers*bytes && offset%bytes==0 && offsets.insert(offset).second,"invalid tensor offset");
        slot[offset/bytes]=layer;
    }
    auto base=(uint64_t(r.f.tellg())+31)&~uint64_t(31);
    r.f.seekg(0,std::ios::end);
    check(uint64_t(r.f.tellg())==base+layers*bytes,"wrong file length");
    r.f.seekg(base);
    directions.resize(layers*width);
    std::set<int> seen;
    for(int layer:slot){
        check(seen.insert(layer).second,"duplicate direction");
        float* v=directions.data()+(layer-1)*width;
        r.read(v,bytes);
        double sum=0;
        for(int i=0;i<width;i++) sum+=double(v[i])*v[i];
        check(sum>0 && std::isfinite(sum),"invalid norm");
        double inv=1/std::sqrt(sum);
        for(int i=0;i<width;i++) v[i]=float(v[i]*inv);
    }
    if(scale==0) directions.clear();
}
}
