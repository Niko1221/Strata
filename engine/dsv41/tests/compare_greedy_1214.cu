// Optional local comparison. See docs/GREEDY_READBACK.md for the external
// sources and expected Git object IDs. Do not link this test into Strata.
#include <cstdio>
#include <algorithm>
#include <limits>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include "sampler_greedy.cuh"
#include "maya_sampler.cu"
#include "vendor/sampler.cu"
#include "strata/kernels/greedy_plan.h"
#define CHECK(e) do { cudaError_t status = (e); if (status != cudaSuccess) {\
    fprintf(stderr,"%s line %d: %s\n", #e, __LINE__, cudaGetErrorString(status)); std::exit(1); } } while (0)

struct Basalt {
    cudaLaunchAttribute attr{};
    cudaLaunchConfig_t launch{};
    bool cluster=false;
    Basalt(int device,cudaStream_t stream) {
        using namespace basalt::kernels;
        attr.id=cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim={kAmCtas,1,1};
        launch.attrs=&attr;
        launch.numAttrs=1;
        launch.gridDim=dim3(kAmCtas,1,1);
        launch.blockDim=dim3(kAmThreads,1,1);
        launch.stream=stream;
        int count=0,major=0;
        CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
        if (major>=9) {
            cudaFuncAttributes attrs{};
            CHECK(cudaFuncGetAttributes(&attrs,sampler_greedy_cluster_kernel));
            CHECK(cudaOccupancyMaxActiveClusters(&count,sampler_greedy_cluster_kernel,&launch));
            cluster=attrs.ptxVersion>=90 && attrs.binaryVersion>=90 && count>=1;
        }
    }
    void run(float* data,int n,int v,int* out) {
        using namespace basalt::kernels;
        if(cluster) {
            launch.gridDim.y=n;
            CHECK(cudaLaunchKernelEx(&launch,sampler_greedy_cluster_kernel,data,v,out));
        } else {
            SamplerParams p{};
            p.greedy=true; p.temperature=0;
            sampler_greedy_kernel<<<n,1024,0,launch.stream>>>(data,v,nullptr,0,p,0,0,out);
        }
    }
};

int main(int argc,char**) {
    int devices=0; CHECK(cudaGetDeviceCount(&devices));
    if(!devices) return 77;
    for(int d=0;d<devices;d++) {
        CHECK(cudaSetDevice(d));
        cudaDeviceProp prop{}; CHECK(cudaGetDeviceProperties(&prop,d));
        cudaStream_t stream;
        CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        Basalt basalt(d,stream);
        constexpr int V=129280,T=6,M=3;
        std::vector<float> row(T*V);
        float* data=nullptr;
        int *out=nullptr;
        strata_greedy_row* scratch=nullptr;
        CHECK(cudaMalloc(&data,row.size()*4));
        CHECK(cudaMalloc(&out,M*T*4));
        CHECK(cudaMalloc(&scratch,T*sizeof(*scratch)));
        CHECK(cudaMemsetAsync(scratch,0,T*sizeof(*scratch),stream));
        std::mt19937 gen(1214);
        maya::kernels::SamplerParams mp{};
        mp.greedy=true;mp.temperature=0;
        strata::dsv41k::SamplerParams sp{};
        sp.greedy=true;sp.temperature=0;
        const char* names[]={"basalt","maya","strata"};
        auto run=[&](int w,int n) {
            int *y=out+w*T;
            if(w==0) basalt.run(data,n,V,y);
            if(w==1) maya::kernels::sample_tokens(data,n,V,nullptr,0,mp,y,stream);
            if(w==2) strata::dsv41k::sample_tokens(data,n,V,nullptr,0,sp,y,stream,scratch,T);
        };
        for(int trial=0;trial<16;trial++){
            for (auto& x:row) x=float(gen()%65536)/256.f-128.f;
            if (trial==0) {
                std::fill_n(row.begin(),V,-std::numeric_limits<float>::infinity());
                std::fill_n(row.begin()+V,V,std::numeric_limits<float>::quiet_NaN());
                row[2*V]=std::numeric_limits<float>::quiet_NaN();
                row[3*V+5121]=row[4*V-1]=std::numeric_limits<float>::infinity();
                row[5*V-1]=10000;
                std::fill_n(row.begin()+5*V,V,-0.f);
            }
            CHECK(cudaMemcpyAsync(data,row.data(),row.size()*4,cudaMemcpyHostToDevice,stream));
            for(int w=0;w<M;w++)run(w,T);
            int got[M*T]; CHECK(cudaMemcpyAsync(got,out,sizeof got,cudaMemcpyDeviceToHost,stream));
            CHECK(cudaStreamSynchronize(stream));
            for(int t=0;t<T;t++){
                int ix=0;
                float hi=-std::numeric_limits<float>::infinity();
                for(int i=0;i<V;i++) if(row[t*V+i]>hi){ix=i;hi=row[t*V+i];}
                for(int w=0;w<M;w++) if(got[w*T+t]!=ix){
                    fprintf(stderr,"wrong pick %s trial=%d t=%d got=%d expected=%d\n",names[w],trial,t,got[w*T+t],ix);
                    return 2;
                }
            }
        }
        cudaEvent_t a,b;
        CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&b));
        for(int n:{1,T}){
            std::vector<float> times[M];
            constexpr int K=100;
            cudaGraphExec_t compiled[M]{};
            if(argc>1) for(int w=0;w<M;w++){
                cudaGraph_t g{};
                CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
                for(int k=0;k<K;k++)run(w,n);
                CHECK(cudaStreamEndCapture(stream,&g));
                CHECK(cudaGraphInstantiate(&compiled[w],g,0));
                CHECK(cudaGraphDestroy(g));
                CHECK(cudaGraphLaunch(compiled[w],stream));
                CHECK(cudaStreamSynchronize(stream));
            }
            for(int trial=0;trial<12;trial++) {
                for(int j=0;j<M;j++) {
                    int w=(trial+j)%M;
                    CHECK(cudaEventRecord(a,stream));
                    if(argc>1) { for(int k=0;k<200/K;k++)CHECK(cudaGraphLaunch(compiled[w],stream)); } else for(int k=0;k<200;k++)run(w,n);
                    CHECK(cudaEventRecord(b,stream));
                    CHECK(cudaEventSynchronize(b));
                    float ms; CHECK(cudaEventElapsedTime(&ms,a,b));
                    if(trial>=3) times[w].push_back(ms*5.f);
                }
            }
            if(argc>1) for(auto& graph:compiled) CHECK(cudaGraphExecDestroy(graph));
            printf("%s cluster=%d graph=%d n=%d",prop.name,int(basalt.cluster),int(argc>1),n);
            for(int w=0;w<M;w++) {std::sort(times[w].begin(),times[w].end());printf(" %s=%.3f",names[w],times[w][4]);}
            printf("\n");fflush(stdout);
        }
        CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
        CHECK(cudaFree(scratch)); CHECK(cudaFree(data)); CHECK(cudaFree(out));CHECK(cudaStreamDestroy(stream));
    }
}
