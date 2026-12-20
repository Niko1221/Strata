// Standalone, optional readout comparison. See docs/GREEDY_READBACK.md.
// The pinned external source belongs in a separate include directory.
#include "strata/kernels/parallel_top1.cuh"
#include "misc_kernels.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace yskn {
static bool use_pdl;
bool pdl_enabled() { return use_pdl; }
}

namespace {
constexpr int V = 248320;
constexpr int calls = 100;
constexpr int samples = 9;

void ck(cudaError_t s) {
    if (s != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(s));
        std::exit(1);
    }
}
template<class T> T* alloc(size_t n) {
    T* ptr = nullptr;
    ck(cudaMalloc(&ptr, sizeof(T)*n));
    return ptr;
}

// This comparison intentionally includes the multiply and write of every
// vocabulary score, even though a normal greedy Strata head needs neither.
struct ScaleAndStore {
    const float4* scale;
    float4* output;
    __device__ __forceinline__ float4 operator()(float4 v, int i, int r) const {
        const float4 s = scale[i];
        const float4 y = make_float4(__fmul_rn(v.x, s.x), __fmul_rn(v.y, s.y),
                                     __fmul_rn(v.z, s.z), __fmul_rn(v.w, s.w));
        output[r * (V / 4) + i] = y;
        return y;
    }
};

template<int Blocks>
void launch(const yskn::ArgmaxArgs& a, strata_greedy_row* work, cudaStream_t stream) {
    const ScaleAndStore read{reinterpret_cast<const float4*>(a.tau), reinterpret_cast<float4*>(a.logits)};
    strata::greedy::parallel_top1<V, false, Blocks><<<dim3(Blocks, a.rows), 256, 0, stream>>>(
        a.part, a.d_tok_out, work, nullptr, read);
}

struct Case {
    const char* name;
    int blocks;  // zero for external kernel
    bool single, pdl;
    float us[samples] = {};
    cudaGraphExec_t graph = nullptr;
};

void run(int device, int rows, bool capture) {
    ck(cudaSetDevice(device));
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, device));
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t start, stop;
    ck(cudaEventCreate(&start));
    ck(cudaEventCreate(&stop));
    const int n = rows * V;
    std::vector<float> input(n), tau(V), expected(n), actual(n);
    std::vector<int> ids(rows), got(rows);
    std::mt19937 rng(1929);
    for (float& x : input) x = float(int(rng() % 100000) - 50000) / 3997.f;
    for (float& x : tau) x = float(2 + rng() % 31) / 27.f;
    // The first row has equal maxima across distant CTAs. Other rows
    // contain different winning IDs, including the very last token.
    tau[5] = tau[V-1] = 1.f;
    input[5] = input[V-1] = 50.f;
    if (rows > 1) input[2*V-1] = 50.f;
    for (int i=0; i<n; ++i) expected[i] = input[i] * tau[i % V];
    for (int i=0; i<rows; ++i) {
        const auto first = expected.begin() + i * V;
        ids[i] = int(std::max_element(first, first + V) - first);
    }

    float* part = alloc<float>(n);
    float* scale = alloc<float>(V);
    unsigned* cnt = alloc<unsigned>(rows);
    auto* work = alloc<strata_greedy_row>(rows);
    yskn::ArgmaxArgs a{};
    a.part=part; a.tau=scale; a.V=V; a.logits=alloc<float>(n); a.d_tok_out=alloc<int>(rows);
    a.blk_val=alloc<float>(256*rows); a.blk_idx=alloc<int>(256*rows);
    a.M=a.rows=rows;
    ck(cudaMemcpyAsync(part,input.data(),n*sizeof(float),cudaMemcpyHostToDevice,stream));
    ck(cudaMemcpyAsync(scale,tau.data(),V*sizeof(float),cudaMemcpyHostToDevice,stream));
    ck(cudaMemsetAsync(cnt,0,rows*sizeof(unsigned),stream));
    ck(cudaMemsetAsync(work,0,rows*sizeof(*work),stream));
    ck(cudaStreamSynchronize(stream));

    std::vector<Case> cases{{"yasakani-one",0,true,false},{"yasakani-two",0,false,false}};
    if (prop.major >= 9) {
        cases.push_back({"yasakani-one-pdl",0,true,true});
        cases.push_back({"yasakani-two-pdl",0,false,true});
    }
    for (int b : {32,64,96,128,256}) cases.push_back({"strata",b,true,false});
    auto issue = [&](const Case& c) {
        yskn::use_pdl=c.pdl;
        a.cnt = c.single ? cnt : nullptr;
        switch (c.blocks) {
            case 0: yskn::launch_argmax(a,stream); break;
            case 32: launch<32>(a,work,stream); break;
            case 64: launch<64>(a,work,stream); break;
            case 96: launch<96>(a,work,stream); break;
            case 128: launch<128>(a,work,stream); break;
            case 256: launch<256>(a,work,stream); break;
            default: std::exit(3);
        }
    };
    auto poison = [&] {
        ck(cudaMemsetAsync(a.logits,0xff,n*sizeof(float),stream));
        ck(cudaMemsetAsync(a.d_tok_out,0xff,rows*sizeof(int),stream));
    };
    auto verify = [&](const Case& c) {
        ck(cudaGetLastError());
        ck(cudaMemcpyAsync(actual.data(),a.logits,n*sizeof(float),cudaMemcpyDeviceToHost,stream));
        ck(cudaMemcpyAsync(got.data(),a.d_tok_out,rows*sizeof(int),cudaMemcpyDeviceToHost,stream));
        ck(cudaStreamSynchronize(stream));
        if (got != ids || std::memcmp(expected.data(),actual.data(),n*sizeof(float))) {
            std::fprintf(stderr,"%s %d rows=%d graph=%d output mismatch\n",c.name,c.blocks,rows,int(capture));
            std::exit(2);
        }
    };
    for (auto& c : cases) {
        poison();
        issue(c);
        verify(c);
        if (capture) {
            cudaGraph_t g = nullptr;
            ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            for (int k=0; k<calls; ++k) issue(c);
            ck(cudaStreamEndCapture(stream,&g));
            ck(cudaGraphInstantiate(&c.graph,g,0));
            ck(cudaGraphDestroy(g));
        }
    }
    for (int rep=0; rep<samples+3; ++rep) {
        for (size_t j=0; j<cases.size(); ++j) {
            auto& c = cases[(j+rep) % cases.size()];
            poison();
            ck(cudaEventRecord(start,stream));
            if (capture) ck(cudaGraphLaunch(c.graph,stream));
            else for (int k=0; k<calls; ++k) issue(c);
            ck(cudaEventRecord(stop,stream));
            ck(cudaEventSynchronize(stop));
            float ms=0;
            ck(cudaEventElapsedTime(&ms,start,stop));
            if (rep>=3) c.us[rep-3]=1000*ms/calls;
            verify(c);
        }
    }
    std::printf("%s rows=%d graph=%d verified=%d ids=%d\n",prop.name,rows,int(capture),n,rows);
    for (auto& c : cases) {
        std::sort(c.us,c.us+samples);
        std::printf("%-16s %3d median=%.3f us range=%.3f..%.3f\n",c.name,c.blocks,c.us[samples/2],c.us[0],c.us[samples-1]);
        if (c.graph) ck(cudaGraphExecDestroy(c.graph));
    }
    ck(cudaFree(work)); ck(cudaFree(cnt)); ck(cudaFree(part)); ck(cudaFree(scale));
    ck(cudaFree(a.logits)); ck(cudaFree(a.d_tok_out)); ck(cudaFree(a.blk_val)); ck(cudaFree(a.blk_idx));
    ck(cudaEventDestroy(start)); ck(cudaEventDestroy(stop)); ck(cudaStreamDestroy(stream));
}
}  // namespace

int main() {
    int n=0;
    ck(cudaGetDeviceCount(&n));
    if (!n) return 77;
    for (int device=0; device<n; ++device)
        for (int rows : {1,4})
            for (bool capture : {false,true}) run(device,rows,capture);
}
