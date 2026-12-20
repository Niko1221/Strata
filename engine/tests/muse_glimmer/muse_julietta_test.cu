#include "../../src/muse_glimmer/muse_julietta.cuh"
#include <fstream>
#include <vector>
#include <cstdio>
#include <stdexcept>
#include <cmath>

using namespace strata::muse_glimmer;
static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
static void load(std::ifstream& f, void* dst, size_t bytes) {
    std::vector<char> buf(1<<20);
    while (bytes) {
        size_t n = std::min(bytes, buf.size());
        if (!f.read(buf.data(), n)) throw std::runtime_error("short fixture");
        check(cudaMemcpy(dst, buf.data(), n, cudaMemcpyHostToDevice));
        dst = (char*)dst+n;
        bytes -= n;
    }
}
template<class T> static T* alloc_gpu(size_t n) {
    T* p;
    check(cudaMalloc(&p, sizeof(T)*n));
    return p;
}
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    constexpr int N = 6656, row = 26*144;
    int count = 0;
    check(cudaGetDeviceCount(&count));
    if (!count) return 1;
    for (int dev=0; dev<count; ++dev) {
        check(cudaSetDevice(dev));
        std::ifstream layer(argv[1], std::ios::binary), weights(argv[2], std::ios::binary);
        const std::string path = std::string(argv[3]) + "/";
        std::ifstream input(path+"input.f32", std::ios::binary), ref(path+"reference.f32", std::ios::binary),
                      gates(path+"gates.f32", std::ios::binary);
        auto* router = alloc_gpu<float>(4*N);
        auto* down = alloc_gpu<float>(N*19968);
        auto* gate = alloc_gpu<unsigned char>(20480*row);
        auto* up = alloc_gpu<unsigned char>(20480*row);
        auto* route = alloc_gpu<JuliettaRoute>(1);
        auto* h = alloc_gpu<float>(N);
        auto* act = alloc_gpu<float>(3*5120);
        auto* out = alloc_gpu<float>(N);
        load(weights, router, 4*N*4);
        load(weights, down, N*19968*4);
        layer.seekg(1574009248-1542379936);
        for (auto* matrix : {gate,up}) {
            check(cudaMemset(matrix, 0, 20480*row));
            load(layer,matrix,15104*row);
            load(layer,matrix+15360*row,4864*row);
        }
        double diff=0, energy=0;
        int usage[4]={};
        for(int i=0;i<8;++i) {
            load(input,h,N*4);
            jt_forward(h,router,route,gate,up,down,act,out,true);
            check(cudaGetLastError());
            JuliettaRoute selected;
            float actual[N], expected[N], coeff[4];
            check(cudaMemcpy(actual,out,sizeof(actual),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&selected,route,sizeof(selected),cudaMemcpyDeviceToHost));
            if (!ref.read((char*)expected,sizeof(expected)) || !gates.read((char*)coeff,sizeof(coeff))) return 3;
            for(int k=0;k<3;++k) {
                int e=selected.id[k];
                if (e<0 || e>=4 || !(std::abs(coeff[e]-selected.coefficient[k]) < 1e-4f)) return 4;
                coeff[e]=0;
                usage[e]++;
            }
            for(float v:coeff) if(v!=0) return 5;
            for(int j=0;j<N;++j) {
                double d=actual[j]-expected[j];
                diff+=d*d;
                energy+=expected[j]*expected[j];
            }
        }
        std::printf("GPU %d active %d %d %d %d relative L2 %.9g\n", dev,usage[0],usage[1],usage[2],usage[3],std::sqrt(diff/energy));
        if (!(energy>0 && diff/energy<1e-8)) return 6;
        check(cudaDeviceReset());
    }
}
