#include "glimmer/weights/weights.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
using namespace glimmer;
static void check(bool condition){if(!condition)throw std::runtime_error("layout contract");}
int main(){
    std::array<uint8_t,8*256> bytes{};
    std::array<uint8_t,32> scales{},offsets{};
    for(size_t i=0;i<bytes.size();++i)bytes[i]=uint8_t(i*73+i/256*7);
    for(size_t i=0;i<32;++i){scales[i]=uint8_t(i*3);offsets[i]=uint8_t(i*5);}
    Matrix m{8,512,bytes.data(),scales.data(),offsets.data()};
    for(int start:{0,128,256}){
        auto packed=pack(m,{0,8,start,256});
        for(int k32=0;k32<8;++k32)for(int lane=0;lane<32;lane++){
            int r=lane/4, t=lane%4;
            for(int reg=0;reg<2;reg++)for(int i=0;i<4;++i){
                int k=k32*32+t*4+reg*16+i;
                int expected=(bytes[r*256+(start+k)/2]>>(4*(i%2)))&15;
                int actual=(packed.codes.get()[128*k32+lane*4+reg*2+i/2]>>(4*(i%2)))&15;
                check(expected==actual);
                auto entry=packed.params.get()[packed.layout.param(r,k)];
                auto idx=2*(r*2+(start+k)/256);
                check(entry.scale==scales[idx]+256*scales[idx+1]);
                check(entry.offset==offsets[idx]+256*offsets[idx+1]);
            }
        }
    }
    for(auto s:std::array<Slice,6>{{{-1,8,0,256},{0,9,0,256},{0,8,1,256},
                                    {0,8,0,31},{0,8,256,288},{0,8,0,0}}}){
        try{(void)pack(m,s);}catch(const std::invalid_argument&){continue;}
        throw std::runtime_error("invalid slice accepted");
    }
    std::cout<<"PASS N8/K32 s8 B lane mapping, partial groups, 6 invalid slices\n";
}
