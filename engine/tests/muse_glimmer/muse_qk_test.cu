// No model or files. Check scalar, fused, graph and cross-device agreement.
#include "../../src/muse_glimmer/muse_qk.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace strata::muse_glimmer;
constexpr int max_d=256, H=32, KVH=2, max_rows=8;
constexpr float eps=1.e-6f, base=1000000.f;

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e));
        std::exit(1);
    }
}

template<class T> T* alloc(size_t n) {
    T* ptr=nullptr;
    ck(cudaMalloc(&ptr,n*sizeof(T)));
    return ptr;
}

struct Heads {
    cudaStream_t stream;
    float *q,*k,*qn,*kn;
    int* pos;
    float2* phase;
    std::vector<float> data;
    Heads(): data(max_rows*(H+KVH)*max_d + 2*max_d) {
        std::mt19937 rng(9786);
        for (float& x:data) x=float(int(rng()%100001)-50000)/3081.f;
        ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        q=alloc<float>(max_rows*H*max_d); k=alloc<float>(max_rows*KVH*max_d);
        qn=alloc<float>(max_d); kn=alloc<float>(max_d);
        pos=alloc<int>(1); phase=alloc<float2>(max_rows*max_d/2);
    }
    ~Heads() {
        ck(cudaStreamSynchronize(stream));
        ck(cudaFree(q)); ck(cudaFree(k)); ck(cudaFree(qn)); ck(cudaFree(kn)); ck(cudaFree(pos)); ck(cudaFree(phase));
        ck(cudaStreamDestroy(stream));
    }
    void reset(int d,int n,int p) {
        auto copy=[&](float* dst,size_t index,int count) {
            ck(cudaMemcpyAsync(dst,data.data()+index,count*sizeof(float),cudaMemcpyHostToDevice,stream));
        };
        copy(q,0,n*H*d); copy(k,n*H*d,n*KVH*d);
        copy(qn,n*(H+KVH)*d,d); copy(kn,n*(H+KVH)*d+d,d);
        ck(cudaMemcpyAsync(pos,&p,sizeof(int),cudaMemcpyHostToDevice,stream));
        ck(cudaStreamSynchronize(stream));
    }
    void run(int d,int n,int p,int heads,bool rotate,bool fused,bool cursor) {
        auto* position=cursor ? pos : nullptr;
        const int arg=cursor ? -1 : p;
        if (fused) {
            if (rotate) k_rope_table<<<n,128,0,stream>>>(phase,d,arg,base,position);
            norm_qk(q,k,qn,kn,heads,KVH,d,n,eps,rotate?phase:nullptr,stream);
        } else {
            if (heads) k_rms_norm<<<n*heads,256,1024,stream>>>(q,qn,q,d,eps);
            k_rms_norm<<<n*KVH,256,1024,stream>>>(k,kn,k,d,eps);
            if (rotate) {
                if (heads) k_rope<<<dim3(heads,n),64,0,stream>>>(q,d,arg,base,position);
                k_rope<<<dim3(KVH,n),64,0,stream>>>(k,d,arg,base,position);
            }
        }
    }
    std::vector<float> read(int d,int n) {
        ck(cudaGetLastError());
        std::vector<float> v(n*(H+KVH)*d);
        ck(cudaMemcpyAsync(v.data(),q,n*H*d*sizeof(float),cudaMemcpyDeviceToHost,stream));
        ck(cudaMemcpyAsync(v.data()+n*H*d,k,n*KVH*d*sizeof(float),cudaMemcpyDeviceToHost,stream));
        ck(cudaStreamSynchronize(stream));
        return v;
    }
    void verify(int d,int n,int heads,bool rotate,int dev,std::vector<float>& baseline) {
        cudaGraph_t g;
        cudaGraphExec_t exec;
        ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        run(d,n,0,heads,rotate,true,true);
        ck(cudaStreamEndCapture(stream,&g));
        ck(cudaGraphInstantiate(&exec,g,0));
        ck(cudaGraphDestroy(g));
        for (int p:{0,1,2047,65535}) {
            reset(d,n,p);
            run(d,n,p,heads,rotate,false,false);
            auto expected=read(d,n);
            for (int mode:{0,1,2}) {
                reset(d,n,p);
                if (mode==0) run(d,n,p,heads,rotate,true,false);
                if (mode==1) ck(cudaGraphLaunch(exec,stream));
                if (mode==2) run(d,n,p,heads,rotate,false,true);
                auto out=read(d,n);
                if (std::memcmp(out.data(),expected.data(),out.size()*sizeof(float))) {
                    std::fprintf(stderr,"mismatch d=%d rows=%d heads=%d rotate=%d pos=%d mode=%d\n",
                                 d,n,heads,int(rotate),p,mode);
                    std::exit(2);
                }
            }
            // Retain only one representative result per geometry for the
            // cross-device test. Compare all results locally above.
            if (p==2047) {
                if (!dev) baseline=expected;
                else if (std::memcmp(baseline.data(),expected.data(),expected.size()*sizeof(float))) {
                    std::fprintf(stderr,"cross-device mismatch d=%d rows=%d\n",d,n);
                    std::exit(3);
                }
            }
        }
        ck(cudaGraphExecDestroy(exec));
    }

    void bench(int n) {
        // One repeat covers normalization and sliding rotation of Q+K.
        // Charge the entire phase computation on each fused repeat.
        constexpr int calls=64, d=128, samples=9;
        cudaGraphExec_t exec[2];
        cudaEvent_t a,b;
        ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
        for (int j=0;j<2;++j) {
            cudaGraph_t g;
            ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            for (int i=0;i<calls;++i) run(d,n,2047,H,true,j!=0,true);
            ck(cudaStreamEndCapture(stream,&g));
            ck(cudaGraphInstantiate(&exec[j],g,0));
            ck(cudaGraphDestroy(g));
        }
        float results[2][samples];
        for (int rep=0;rep<samples+3;++rep) for (int i=0;i<2;++i) {
            const int j=(rep+i)&1;
            reset(d,n,2047);
            ck(cudaEventRecord(a,stream));
            ck(cudaGraphLaunch(exec[j],stream));
            ck(cudaEventRecord(b,stream));
            ck(cudaEventSynchronize(b));
            float ms=0;
            ck(cudaEventElapsedTime(&ms,a,b));
            if (rep>=3) results[j][rep-3]=1000*ms/calls;
        }
        for (auto& v:results) std::sort(v,v+samples);
        const float ref=results[0][samples/2], fused=results[1][samples/2];
        std::printf("rows=%d 32Q/2K D=128 separate=%.3f us fused=%.3f us %.2fx\n",n,ref,fused,ref/fused);
        for (auto e:exec) ck(cudaGraphExecDestroy(e));
        ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    }
};
}  // namespace

int main() {
    int devices=0;
    ck(cudaGetDeviceCount(&devices));
    if (!devices) return 77;
    std::vector<std::vector<float>> reference(5*3*2*2);
    for (int dev=0;dev<devices;++dev) {
        ck(cudaSetDevice(dev));
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop,dev));
        Heads t;
        int i=0;
        for (int d:{4,32,64,128,256})
            for (int n:{1,3,8})
                for (int heads:{0,H})
                    for (bool rotate:{false,true})
                        t.verify(d,n,heads,rotate,dev,reference[i++]);
        std::printf("%s PASS %d bitwise scalar comparisons, %d cross-device\n",prop.name,i*12,dev?i:0);
        for (int n:{1,8}) t.bench(n);
    }
}
