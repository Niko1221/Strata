// CUDA-only, model-free. Compile with CUDA 12.8+.
#include "strata/kernels/greedy_top1.cuh"
#include "strata/kernels/q38_readout.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {
using Packet = strata::greedy::Q38Readout;
constexpr int V = Packet::vocab;
constexpr size_t N = size_t(Packet::max_rows) * V;

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr,"CUDA failure: %s\n",cudaGetErrorString(e));
        std::exit(1);
    }
}
void require(bool ok, const char* why) {
    if (!ok) {
        std::fprintf(stderr,"FAIL: %s\n",why);
        std::exit(2);
    }
}

// Same one-float-per-thread finite check as Q38 ops.cu::fin.
__global__ void check_finite(const float* x, size_t n, int* bad) {
    const size_t i=size_t(blockIdx.x)*256+threadIdx.x;
    if (i<n && !isfinite(x[i])) atomicExch(bad,1);
}

struct Fixture {
    float* d;
    Packet* out;
    int *scratch, *host;
    cudaStream_t s;
    int sm, blocks;
    Fixture(int device) {
        ck(cudaSetDevice(device));
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop,device));
        sm=10*prop.major+prop.minor;
        blocks=strata_greedy_blocks(sm,V,256);
        std::printf("%s sm=%d\n",prop.name,sm);
        ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
        ck(cudaMalloc(&d,N*sizeof(float)));
        ck(cudaMalloc(&out,sizeof(Packet)));
        ck(cudaMalloc(&scratch,256*sizeof(int)));
        ck(cudaHostAlloc(&host,sizeof(Packet::words),cudaHostAllocDefault));
    }
    ~Fixture() {
        ck(cudaStreamSynchronize(s));
        ck(cudaFreeHost(host)); ck(cudaFree(scratch)); ck(cudaFree(out)); ck(cudaFree(d));
        ck(cudaStreamDestroy(s));
    }
    void read(int rows) {
        ck(cudaMemcpyAsync(host,out->words,(1+rows)*sizeof(int),cudaMemcpyDeviceToHost,s));
        ck(cudaStreamSynchronize(s));
    }
    void check(int rows) {
        std::vector<float> input(size_t(rows)*V);
        std::mt19937 rng(431+rows);
        cudaGraph_t g;
        cudaGraphExec_t exec;
        ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        Packet::launch(d,rows,out,s);
        ck(cudaStreamEndCapture(s,&g));
        ck(cudaGraphInstantiate(&exec,g,0));
        ck(cudaGraphDestroy(g));
        const auto inf=std::numeric_limits<float>::infinity();
        const auto nan=std::numeric_limits<float>::quiet_NaN();
        const auto max=std::numeric_limits<float>::max();
        for (int test=0; test<14; ++test) {
            for (float& x:input) x=-1.f-float(rng()%50000);
            std::vector<int> reference(rows);
            for (int r=0; r<rows; ++r) {
                auto* p=input.data()+size_t(r)*V;
                switch(test) {
                    case 0: p[V-1-r]=max; break;
                    case 1: p[4*r+3]=p[V-r-1]=42; break;
                    case 2: p[1023]=-0.f; p[1024]=+0.f; break;
                    case 3: std::fill(p,p+V,-max); break;
                    case 4: std::fill(p,p+V,0.f); break;
                    case 5: p[r*256]=max; break;
                    case 6: p[0]=nan; break;
                    case 7: p[3]=nan; break;
                    case 8: p[V-1]=inf; break;
                    case 9: p[17]=-inf; break;
                    case 10: if (r==rows-1) p[V-3]=nan; break;
                    case 11: if (r==0) p[1111]=nan; break;
                    case 12: p[r]=42.f; break; // clean logits, earlier activation failed
                    default: break; // clean again
                }
                reference[r]=int(std::max_element(p,p+V)-p);
            }
            ck(cudaMemcpyAsync(d,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice,s));
            for (int pass=0; pass<4; ++pass) {
                ck(cudaMemsetAsync(out,0,sizeof(Packet),s));
                if (test==12) ck(cudaMemsetAsync(out->words,1,1,s));
                if (pass&1) ck(cudaGraphLaunch(exec,s));
                else Packet::launch(d,rows,out,s);
                ck(cudaGetLastError());
                read(rows);
                require(host[0]==int(test>=6 && test<=12),"wrong non-finite/sticky error");
                if (!host[0])
                    require(std::equal(reference.begin(),reference.end(),host+1),"wrong ID");
            }
        }
        ck(cudaGraphExecDestroy(exec));
    }
    void measure(int rows) {
        // Wall-clock from error reset to ID availability, without model,
        // KV or other work. Same pinned destination on both sides.
        using Clock=std::chrono::steady_clock;
        std::vector<float> x(size_t(rows)*V,-3);
        for (int r=0;r<rows;++r) x[size_t(r)*V+101+r]=99;
        ck(cudaMemcpyAsync(d,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice,s));
        ck(cudaStreamSynchronize(s));
        constexpr int calls=30, samples=9;
        double results[2][samples]{};
        for (int rep=0; rep<samples+3; ++rep) for (int j=0; j<2; ++j) {
            int fused=(rep+j)&1;
            auto start=Clock::now();
            for (int k=0; k<calls; ++k) {
                ck(cudaMemsetAsync(out,0,fused?sizeof(Packet):sizeof(int),s));
                if (fused) {
                    Packet::launch(d,rows,out,s);
                    ck(cudaGetLastError());
                    read(rows);
                } else {
                    check_finite<<<(x.size()+255)/256,256,0,s>>>(d,x.size(),out->words);
                    ck(cudaGetLastError());
                    read(0);
                    for (int r=0;r<rows;++r) {
                        strata::greedy::launch_top1(d+size_t(r)*V,V,scratch,blocks,s);
                        ck(cudaGetLastError());
                        ck(cudaMemcpyAsync(host+1+r,scratch,sizeof(int),cudaMemcpyDeviceToHost,s));
                        ck(cudaStreamSynchronize(s));
                    }
                }
                require(!host[0],"spurious error");
                for (int r=0;r<rows;++r) require(host[r+1]==101+r,"wrong timed ID");
            }
            auto elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            if (rep>=3) results[fused][rep-3]=elapsed/calls;
        }
        for (auto& v:results) std::sort(v,v+samples);
        const auto separate=results[0][samples/2], packed=results[1][samples/2];
        std::printf("%d rows separate=%.3f us packet=%.3f us %.2fx\n",rows,separate,packed,separate/packed);
    }
};
}  // namespace

int main() {
    int n=0;
    ck(cudaGetDeviceCount(&n));
    if (!n) return 77;
    require(Packet::supports(86,V) && Packet::supports(120,V),"supported architecture");
    require(!Packet::supports(89,V) && !Packet::supports(86,V-1),"fallback");
    for (int dev=0; dev<n; ++dev) {
        Fixture f(dev);
        for (int rows=1;rows<=Packet::max_rows;++rows) f.check(rows);
        std::puts("PASS 224 direct/graph packets, sticky errors and fresh resets");
        for (int rows : {1,4}) f.measure(rows);
    }
}
