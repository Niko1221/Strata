// Compile this test as a single translation unit. It exercises the production
// sampler including the original greedy implementation, without a model.
#include "strata/kernels/greedy_plan.h"
#include "../src/vendor/sampler.cu"

#include <limits>
#include <random>
#include <vector>

#define CHECK(e) do { auto rc = (e); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(rc)); return 1; } } while (0)

int main() {
    using namespace strata::dsv41k;
    constexpr int V = 129280, T = 6;
    int devices = 0;
    CHECK(cudaGetDeviceCount(&devices));
    if (!devices) return 77;
    SamplerParams p;
    p.greedy = true;
    p.temperature = 0;
    for (int d = 0; d < devices; ++d) {
        CHECK(cudaSetDevice(d));
        cudaDeviceProp prop{};
        CHECK(cudaGetDeviceProperties(&prop,d));
        cudaStream_t stream;
        CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        float* logits = nullptr;
        int* picks = nullptr;
        CHECK(cudaMalloc(&logits,T*V*sizeof(float)));
        CHECK(cudaMalloc(&picks,4*T*sizeof(int)));
        strata_greedy_row* work = nullptr;
        CHECK(cudaMalloc(&work,(T+1)*sizeof(*work)));
        CHECK(cudaMemsetAsync(work,0,(T+1)*sizeof(*work),stream));
        std::mt19937 gen(1214);
        std::vector<float> row(T*V);
        auto launch = [&](int which, int n) {
            if (!which) sampler_greedy_kernel<<<n,1024,0,stream>>>(logits,V,nullptr,0,p,0,0,picks);
            if (which==1) greedy_vec4_kernel<1024><<<n,1024,0,stream>>>(logits,V,picks+T);
            if (which==2) greedy_vec4_kernel<512><<<n,512,0,stream>>>(logits,V,picks+2*T);
            if (which==3) sample_tokens(logits,n,V,nullptr,0,p,picks+3*T,stream,work,T);
        };
        for (int trial=0;trial<16;++trial) {
            for (auto& x : row) x = float(gen()%16384)-8192.f;
            if (!trial) {
                std::fill_n(row.begin(),V,-std::numeric_limits<float>::infinity());
                std::fill_n(row.begin()+V,V,std::numeric_limits<float>::quiet_NaN());
                row[2*V] = std::numeric_limits<float>::quiet_NaN();
                row[3*V+1027] = row[4*V-1] = std::numeric_limits<float>::infinity();
                row[5*V-1] = 10000.f;
                std::fill_n(row.begin()+5*V,V,-0.f);
            }
            if (trial == 1) {
                std::fill(row.begin(), row.end(), -1000.f);
                for (int t=0;t<T;t++) {
                    row[t*V+32900+t] = -0.f;
                    row[t*V+V-1] = +0.f;
                }
            }
            CHECK(cudaMemcpyAsync(logits,row.data(),T*V*4,cudaMemcpyHostToDevice,stream));
            for(int which=0;which<4;++which) launch(which,T);
            int got[4*T];
            CHECK(cudaMemcpyAsync(got,picks,sizeof got,cudaMemcpyDeviceToHost,stream));
            CHECK(cudaStreamSynchronize(stream));
            for(int i=0;i<T;i++) {
                int target=0;
                float high=-std::numeric_limits<float>::infinity();
                for (int v=0;v<V;++v) if (row[i*V+v]>high) { target=v; high=row[i*V+v]; }
                for(int which=0;which<4;++which) if(got[which*T+i]!=target) return 2;
            }
        }
        // The narrow dispatch must preserve the history and logit-bias paths.
        // Reuse row one for bias and row two for one history ID.
        std::vector<float> special(2*V+1,0.f);
        special[3] = 3.f;
        special[5] = 2.f;
        special[V+3] = -4.f;
        CHECK(cudaMemcpyAsync(logits,special.data(),special.size()*sizeof(float),cudaMemcpyHostToDevice,stream));
        int token = 3;
        CHECK(cudaMemcpyAsync(picks+8,&token,sizeof(int),cudaMemcpyHostToDevice,stream));
        auto bias = p;
        bias.logit_bias = logits + V;
        sample_tokens(logits,1,V,nullptr,0,bias,picks,stream,work,T);
        auto penalty = p;
        penalty.penalty_last_n = 1;
        penalty.penalty_repeat = 2.f;
        sample_tokens(logits,1,V,picks+8,1,penalty,picks+1,stream,work,T);
        sample_tokens(logits+1,1,V,nullptr,0,p,picks+2,stream,work,T);
        sample_tokens(logits,1,V-1,nullptr,0,p,picks+3,stream,work,T);
        // Neither an absent nor an undersized workspace may be touched.
        sample_tokens(logits,1,V,nullptr,0,p,picks+4,stream,work,0);
        sample_tokens(logits,1,V,nullptr,0,p,picks+5,stream);
        int fallback[6];
        CHECK(cudaMemcpyAsync(fallback,picks,sizeof fallback,cudaMemcpyDeviceToHost,stream));
        CHECK(cudaStreamSynchronize(stream));
        if (fallback[0]!=5 || fallback[1]!=5 || fallback[2]!=2 || fallback[3]!=3 || fallback[4]!=3 || fallback[5]!=3) return 3;
        CHECK(cudaMemcpyAsync(logits,row.data(),T*V*4,cudaMemcpyHostToDevice,stream));
        cudaEvent_t a,b;
        CHECK(cudaEventCreate(&a));
        CHECK(cudaEventCreate(&b));
        for (int n : {1,T}) {
            std::vector<float> times[4];
            for(int round=0;round<12;round++) {
                for(int j=0;j<4;j++) {
                    int which=(round+j)%4;
                    CHECK(cudaEventRecord(a,stream));
                    for(int i=0;i<200;i++) launch(which,n);
                    CHECK(cudaEventRecord(b,stream));
                    CHECK(cudaEventSynchronize(b));
                    float ms;
                    CHECK(cudaEventElapsedTime(&ms,a,b));
                    if (round>=3) times[which].push_back(1000.f*ms/200);
                }
            }
            for(auto& t:times) std::sort(t.begin(),t.end());
            printf("%s rows=%d legacy_us=%.3f vec1024_us=%.3f vec512_us=%.3f dispatch_us=%.3f\n",
                   prop.name,n,times[0][4],times[1][4],times[2][4],times[3][4]);
        }
        strata_greedy_row after[T+1];
        CHECK(cudaMemcpyAsync(after,work,sizeof after,cudaMemcpyDeviceToHost,stream));
        CHECK(cudaStreamSynchronize(stream));
        for (auto& item:after) if (item.best || item.done || item.reserved) return 4;
        CHECK(cudaFree(work));
        CHECK(cudaEventDestroy(a));
        CHECK(cudaEventDestroy(b));
        CHECK(cudaStreamDestroy(stream));
        CHECK(cudaFree(logits));
        CHECK(cudaFree(picks));
    }
}
