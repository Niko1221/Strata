// Exact multi-row BF16/F32 GEMV checks against independent single-row calls.
// Run with STRATA_MMVF_ROWS=1; synthetic data, no model or private prompts.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/window_limits.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); }
}
template<class T> static T* alloc(size_t n) {
    T* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T))); return p;
}
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
static int test_cublas(cudaStream_t s, bool bench) {
    if (k::kWindowMaxT < 16) { std::puts("SKIP: build window < 16"); return 77; }
    int device = 0; ck(cudaGetDevice(&device));
    auto* ctx = k::bf16_gemm_cublas_init(device, s, k::kWindowMaxT, 8192);
    if (!ctx) { std::puts("SKIP: BF16 cuBLAS unavailable"); return 77; }
    cudaGraph_t rejected = nullptr;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    auto* invalid = k::bf16_gemm_cublas_init(device, s, k::kWindowMaxT, 8192);
    ck(cudaStreamEndCapture(s, &rejected));
    if (invalid) { std::fprintf(stderr, "cuBLAS context accepted during capture\n"); return 1; }
    ck(cudaGraphDestroy(rejected));
    int failures = 0;
    constexpr int K = 2048;
    const int LDX = bench ? K : K + 2;
    for (int T : {16, 32, 64}) {
        if (T > k::kWindowMaxT || (bench && T != std::min(64, k::kWindowMaxT)) || (!bench && T == 32)) continue;
    std::mt19937 rng(50124); std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> hx((size_t)T * LDX);
    for (float& v : hx) v = dist(rng);
    float* x = alloc<float>(hx.size()); ck(cudaMemcpy(x, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
    for (int N : {8192, 2048, 256}) {
        const int LDY = bench ? N : N + 3;
        std::vector<uint16_t> hw((size_t)N * K);
        for (auto& v : hw) { float f = dist(rng); uint32_t bits; std::memcpy(&bits, &f, 4); v = uint16_t(bits >> 16); }
        uint16_t* w = alloc<uint16_t>(hw.size()); ck(cudaMemcpy(w, hw.data(), hw.size()*2, cudaMemcpyHostToDevice));
        float* ref = alloc<float>((size_t)T*LDY); float* got = alloc<float>((size_t)T*LDY);
        float* got2 = N == 8192 && !bench ? alloc<float>((size_t)T*LDY) : nullptr;
        for (int t=0; t<T; ++t) k::bf16_gemv_fp32_mmvf(x+(size_t)t*LDX, w, ref+(size_t)t*LDY, K, N, s);
        k::bf16_gemm_cublas_stage(ctx, x, LDX, K, T);
        k::bf16_gemm_cublas_f32in(ctx, w, got, LDY, K, N, T);
        ck(cudaStreamSynchronize(s));
        std::vector<float> a((size_t)T*LDY), b(a.size()), replay(a.size());
        ck(cudaMemcpy(a.data(), ref, a.size()*4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(b.data(), got, b.size()*4, cudaMemcpyDeviceToHost));
        double err = 0, norm = 0;
        for (int t=0; t<T; ++t) for (int r=0; r<N; ++r) {
            const size_t i=(size_t)t*LDY+r; const double d=double(a[i])-b[i]; err+=d*d; norm+=double(a[i])*a[i];
        }
        const double rel = std::sqrt(err/norm);
        std::printf("cuBLAS BF16 T=%d K=%d N=%d rel_rms=%g\n", T, K, N, rel);
        if (N == 256) {
            int changed = 0;
            for (int t=0;t<T;++t) {
                std::vector<int> left(N), right(N);
                for (int r=0;r<N;++r) left[r]=right[r]=r;
                const size_t off=(size_t)t*LDY;
                std::stable_sort(left.begin(),left.end(),[&](int p,int q){ return a[off+p]>a[off+q]; });
                std::stable_sort(right.begin(),right.end(),[&](int p,int q){ return b[off+p]>b[off+q]; });
                if (!std::equal(left.begin(),left.begin()+8,right.begin())) ++changed;
            }
            std::printf("cuBLAS router top8 order differences: %d/%d\n",changed,T);
        }
        if (!std::isfinite(rel) || rel > 0.01) ++failures;
        if (N == 256) {
            // Odd stride and a four-byte offset exercise the scalar conversion fallback.
            const int odd_stride = LDX + 1;
            float* odd = alloc<float>(1u + (size_t)T * odd_stride);
            ck(cudaMemcpy2DAsync(odd + 1, (size_t)odd_stride * 4, x, (size_t)LDX * 4,
                                 (size_t)K * 4, T, cudaMemcpyDeviceToDevice, s));
            k::bf16_gemm_cublas_stage(ctx, odd + 1, odd_stride, K, T);
            k::bf16_gemm_cublas_f32in(ctx, w, got, LDY, K, N, T);
            ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(replay.data(), got, replay.size()*4, cudaMemcpyDeviceToHost));
            for (int t=0;t<T;++t) if (std::memcmp(&b[(size_t)t*LDY],&replay[(size_t)t*LDY],N*sizeof(float))) { ++failures; break; }
            ck(cudaFree(odd));
        }
        cudaGraph_t graph; cudaGraphExec_t exec;
        ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        k::bf16_gemm_cublas_stage(ctx, x, LDX, K, T);
        k::bf16_gemm_cublas_f32in(ctx, w, got, LDY, K, N, T);
        if (got2) k::bf16_gemm_cublas_f32in(ctx, w, got2, LDY, K, N, T);
        ck(cudaStreamEndCapture(s,&graph));
        size_t count=0; ck(cudaGraphGetNodes(graph,nullptr,&count)); std::vector<cudaGraphNode_t> nodes(count);
        ck(cudaGraphGetNodes(graph,nodes.data(),&count));
        for (auto node : nodes) { cudaGraphNodeType type; ck(cudaGraphNodeGetType(node,&type));
            if (type == cudaGraphNodeTypeMemAlloc || type == cudaGraphNodeTypeMemFree) ++failures; }
        ck(cudaGraphInstantiate(&exec,graph,0));
        for (int rep=0; rep<2; ++rep) {
            ck(cudaGraphLaunch(exec,s)); ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(replay.data(),got,replay.size()*4,cudaMemcpyDeviceToHost));
            for (int t=0;t<T;++t) if (std::memcmp(&b[(size_t)t*LDY],&replay[(size_t)t*LDY],N*sizeof(float))) { ++failures; break; }
            if (got2) {
                ck(cudaMemcpy(replay.data(),got2,replay.size()*4,cudaMemcpyDeviceToHost));
                for (int t=0;t<T;++t) if (std::memcmp(&b[(size_t)t*LDY],&replay[(size_t)t*LDY],N*sizeof(float))) { ++failures; break; }
            }
        }
        if (N == 256 && !bench) {
            // Distinct verifier contexts, streams and graph executables must not share scratch/workspace.
            cudaStream_t s2; ck(cudaStreamCreate(&s2));
            auto* ctx2 = k::bf16_gemm_cublas_init(device, s2, k::kWindowMaxT, 8192);
            if (!ctx2) { std::fprintf(stderr, "second cuBLAS context failed\n"); ++failures; }
            else {
                float* other = alloc<float>((size_t)T*LDY);
                cudaGraph_t graph2; cudaGraphExec_t exec2;
                ck(cudaStreamBeginCapture(s2,cudaStreamCaptureModeThreadLocal));
                k::bf16_gemm_cublas_stage(ctx2,x,LDX,K,T);
                k::bf16_gemm_cublas_f32in(ctx2,w,other,LDY,K,N,T);
                ck(cudaStreamEndCapture(s2,&graph2)); ck(cudaGraphInstantiate(&exec2,graph2,0));
                ck(cudaGraphLaunch(exec,s)); ck(cudaGraphLaunch(exec2,s2));
                ck(cudaStreamSynchronize(s)); ck(cudaStreamSynchronize(s2));
                ck(cudaMemcpy(replay.data(),other,replay.size()*4,cudaMemcpyDeviceToHost));
                for (int t=0;t<T;++t) if (std::memcmp(&b[(size_t)t*LDY],&replay[(size_t)t*LDY],N*sizeof(float))) { ++failures; break; }
                ck(cudaGraphExecDestroy(exec2)); ck(cudaGraphDestroy(graph2)); ck(cudaFree(other));
                k::bf16_gemm_cublas_destroy(ctx2);
            }
            ck(cudaStreamDestroy(s2));
        }
        if (bench) {
            cudaEvent_t start, end; ck(cudaEventCreate(&start)); ck(cudaEventCreate(&end));
            for (int i=0;i<5;++i) ck(cudaGraphLaunch(exec,s));
            ck(cudaEventRecord(start,s));
            for (int i=0;i<100;++i) ck(cudaGraphLaunch(exec,s));
            ck(cudaEventRecord(end,s)); ck(cudaEventSynchronize(end));
            float ms=0; ck(cudaEventElapsedTime(&ms,start,end));
            std::printf("cuBLAS BF16 T=%d K=%d N=%d: %.4f ms/step\n",T,K,N,ms/100.0f);
            ck(cudaEventDestroy(start)); ck(cudaEventDestroy(end));
        }
        ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph)); ck(cudaFree(w)); ck(cudaFree(ref)); ck(cudaFree(got));
        if (got2) ck(cudaFree(got2));
    }
    ck(cudaFree(x));
    }
    k::bf16_gemm_cublas_destroy(ctx);
    return failures ? 1 : 0;
}
#endif

int main(int argc, char** argv) {
    cudaStream_t s; ck(cudaStreamCreate(&s));
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    if (argc == 2 && (!std::strcmp(argv[1], "--cublas") || !std::strcmp(argv[1], "--cublas-bench"))) {
        const int result = test_cublas(s, !std::strcmp(argv[1], "--cublas-bench"));
        ck(cudaStreamDestroy(s)); return result;
    }
#else
    (void)argc; (void)argv;
#endif
    const char* flag = std::getenv("STRATA_MMVF_ROWS");
    if (!flag || flag[0] != '1') { std::fprintf(stderr, "set STRATA_MMVF_ROWS=1\n"); return 2; }
    const int shapes[][2] = {{64,64},{192,67},{512,65},{640,128},{2560,48},
                             {2560,128},{2560,512},{2560,2560},{10240,320}};
    size_t cases = 0, values = 0, mismatches = 0;
    for (const auto& shape : shapes) for (int nt = 1; nt <= 8; ++nt)
    for (int pad : {0,2}) for (int range : {0,1,2}) {
        const int ni = shape[0], no = shape[1], ldx = ni + pad, ldy = no + pad + 1;
        std::mt19937 rng(1234 + nt * 17 + pad * 31 + range * 53 + ni + no);
        std::uniform_real_distribution<float> d(-1.f, 1.f);
        const float xs = range == 0 ? 1.f : range == 1 ? 1.e-12f : 1.e12f;
        const float ws = range == 0 ? 1.f : range == 1 ? 1.e-8f : 1.e8f;
        std::vector<float> x((size_t) nt * ldx);
        std::vector<uint16_t> w((size_t) (no + 1) * ni);
        for (auto& v : x) v = d(rng) * xs;
        for (auto& v : w) { const float f = d(rng) * ws; uint32_t b; std::memcpy(&b,&f,4); v = uint16_t(b >> 16); }
        float* dx = alloc<float>(x.size()); uint16_t* dw = alloc<uint16_t>(w.size());
        const size_t count = (size_t) nt * ldy;
        float* ref = alloc<float>(count); float* got = alloc<float>(count);
        float* aux = alloc<float>((size_t)nt * 3); float* aref = alloc<float>((size_t)nt * 3);
        ck(cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dw,w.data(),w.size()*2,cudaMemcpyHostToDevice));
        ck(cudaMemset(ref,0xff,count*4)); ck(cudaMemset(got,0xff,count*4));
        ck(cudaMemset(aux,0xff,(size_t)nt*12)); ck(cudaMemset(aref,0xff,(size_t)nt*12));
        for (int t = 0; t < nt; ++t) {
            k::bf16_gemv_fp32_mmvf(dx+(size_t)t*ldx,dw,ref+(size_t)t*ldy,ni,no,s);
            k::bf16_gemv_fp32_mmvf(dx+(size_t)t*ldx,dw+(size_t)no*ni,aref+t*3,ni,1,s);
        }
        ck(cudaStreamSynchronize(s));
        cudaGraph_t graph; cudaGraphExec_t exec;
        ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        k::bf16_gemv_fp32_mmvf_multi(dx,ldx,dw,got,ldy,ni,no,nt,s);
        ck(cudaStreamEndCapture(s,&graph)); ck(cudaGraphInstantiate(&exec,graph,0));
        ck(cudaGraphLaunch(exec,s)); ck(cudaStreamSynchronize(s));
        auto compare = [&](float* a, float* b, size_t n) {
            std::vector<uint32_t> aa(n),bb(n);
            ck(cudaMemcpy(aa.data(),a,n*4,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(bb.data(),b,n*4,cudaMemcpyDeviceToHost));
            size_t bad = 0; for (size_t i=0;i<n;++i) bad += aa[i]!=bb[i];
            values += n; mismatches += bad;
            if (bad) std::printf("FAIL ni=%d no=%d nt=%d pad=%d range=%d different=%zu\n",ni,no,nt,pad,range,bad);
        };
        compare(ref,got,count);
        ck(cudaMemset(got,0xff,count*4));
        const bool fused = k::bf16_gemv_fp32_mmvf_multi_aux(dx,ldx,dw,got,ldy,ni,no,nt,
                                                          dw+(size_t)no*ni,aux,3,s);
        if (fused) { ck(cudaStreamSynchronize(s)); compare(ref,got,count); compare(aref,aux,(size_t)nt*3); }
        if (fused != (nt >= 2 && no >= 64)) { std::printf("FAIL eligibility\n"); ++mismatches; }
        ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph));
        ck(cudaFree(dx)); ck(cudaFree(dw)); ck(cudaFree(ref)); ck(cudaFree(got)); ck(cudaFree(aux)); ck(cudaFree(aref));
        ++cases;
    }
    ck(cudaStreamDestroy(s));
    std::printf("mmvf_rows_parity: %zu cases, %zu values, %zu mismatches\n",cases,values,mismatches);
    return mismatches ? 1 : 0;
}
