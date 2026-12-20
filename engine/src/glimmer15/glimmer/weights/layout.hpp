#pragma once
#include <cstdint>
#include <cstddef>
#ifdef __CUDACC__
#define GLIM_HD __host__ __device__
#else
#define GLIM_HD
#endif
namespace glimmer {
struct alignas(4) Params {uint16_t scale,offset;};
static_assert(sizeof(Params)==4);
struct Layout {
    int n,k,phase; // local logical rows, columns, global k0 mod 256
    GLIM_HD int tiles()const{return (n+7)/8;}
    GLIM_HD int groups()const{return (phase+k+255)/256;}
    GLIM_HD size_t bytes()const{return size_t(tiles())*8*k/2;}
    GLIM_HD size_t entries()const{return size_t(tiles())*8*groups();}
    // Tile [N8,K32]. Each lane gets four bytes; lane=4*n8+t owns
    // K offsets 4*t+[0..3] and 16+4*t+[0..3] (s8 MMA B registers).
    GLIM_HD size_t code(int row,int col)const{
        size_t tile=size_t(row/8)*(k/32)+col/32;
        return tile*128+(row%8)*16+((col/4)%4)*4+((col%32)/16)*2+(col%4)/2;
    }
    GLIM_HD size_t param(int row,int col)const{
        return (size_t(row/8)*groups()+(phase+col)/256)*8+row%8;
    }
};
}
#undef GLIM_HD
