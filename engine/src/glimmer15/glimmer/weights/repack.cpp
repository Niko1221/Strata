#include "weights.hpp"
#include <cstring>
#include <cstdlib>
#include <stdexcept>
namespace glimmer {
void AlignedFree::operator()(void* ptr)const noexcept {std::free(ptr);}
template<class T> static T* aligned(size_t n){
    void* p=nullptr;
    if(posix_memalign(&p,128,n*sizeof(T)))throw std::bad_alloc();
    return static_cast<T*>(p);
}
Packed pack(Matrix m,Slice s){
    if(m.n<=0||m.n>202048||m.k<=0||m.k>33280||m.k%256||
       s.row<0||s.n<=0||s.row>m.n-s.n||s.col<0||s.k<=0||s.col>m.k-s.k||
       s.col%32||s.k%32||!m.codes||!m.scale||!m.offset)throw std::invalid_argument("invalid N8/K32 slice");
    Layout l{s.n,s.k,s.col%256};
    Packed out{l,{},{}};
    out.codes.reset(aligned<uint8_t>(l.bytes()));
    out.params.reset(aligned<Params>(l.entries()));
    #pragma omp parallel for schedule(static)
    for(int t=0;t<l.tiles();++t){
        auto c=out.codes.get()+size_t(t)*4*s.k;
        auto meta=out.params.get()+size_t(t)*8*l.groups();
        for(int r=0;r<8;r++){
            int row=t*8+r;
            if(row>=s.n){
                for(int u=0;u<s.k/32;u++)std::memset(c+128*u+16*r,0,16);
                for(int g=0;g<l.groups();g++)meta[8*g+r]={};
                continue;
            }
            auto src=m.codes+(size_t(s.row+row)*m.k+s.col)/2;
            size_t start=(size_t(s.row+row)*m.k+s.col)/256;
            for(int g=0;g<l.groups();g++){
                auto& entry=meta[8*g+r];
                std::memcpy(&entry.scale,m.scale+2*(start+g),2);
                std::memcpy(&entry.offset,m.offset+2*(start+g),2);
            }
            for(int u=0;u<s.k/32;++u){
                auto dst=c+128*u+16*r;
                for(int lane=0;lane<4;lane++){
                    std::memcpy(dst+lane*4,src+16*u+2*lane,2);
                    std::memcpy(dst+lane*4+2,src+16*u+8+2*lane,2);
                }
            }
        }
    }
    return out;
}
Raw inverse(const Packed& p){
    auto l=p.layout;
    Raw r;
    r.codes.resize(size_t(l.n)*l.k/2);
    r.scale.resize(size_t(l.n)*l.groups()*2);
    r.offset.resize(r.scale.size());
    #pragma omp parallel for schedule(static)
    for(int row=0;row<l.n;row++){
        auto dst=r.codes.data()+size_t(row)*l.k/2;
        for(int k=0;k<l.k;k+=32)
            for(int i=0;i<16;++i)dst[k/2+i]=p.codes.get()[l.code(row,k+i*2)];
        for(int g=0;g<l.groups();g++){
            auto entry=p.params.get()[l.param(row,g==0?0:g*256-l.phase)];
            size_t i=2*(size_t(row)*l.groups()+g);
            std::memcpy(r.scale.data()+i,&entry.scale,2);
            std::memcpy(r.offset.data()+i,&entry.offset,2);
        }
    }
    return r;
}
}
