// Exact multi-row BF16/F32 GEMV checks against independent single-row calls.
// Run with STRATA_MMVF_ROWS=1 or (CUDA) 2, synthetic data, no model or private prompts.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/window_limits.hpp"
#include <utility>
#include <cuda_runtime.h>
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
// Wide groups (T=17..64) with STRATA_ROUTER_WIDE=1 must match independent single-row FP32 MMVF bit-for-bit,
// including tails and non-contiguous strides. (When STRATA_ROUTER_WIDE is off on sm_80+, #8211 defaults to
// BF16 TC at T>=9 unless STRATA_BF16_TC=0 is set, so only run exact bitwise wide check when ROUTER_WIDE=1
// or STRATA_BF16_TC=0.)
static int test_wide(cudaStream_t s) {
    if (k::kWindowMaxT <= 16) return 0;
    const char* env = std::getenv("STRATA_ROUTER_WIDE");
    const bool wide = env && std::strcmp(env, "1") == 0;
    const char* tc_env = std::getenv("STRATA_BF16_TC");
    const bool tc_off = tc_env && tc_env[0] == '0' && tc_env[1] == '\0';
    if (!wide && !tc_off) return 0;
    int failures = 0;
    size_t cases = 0, values = 0, mismatches = 0;
    for (int nt : {17, 24, 32, 33, 48, 64}) {
        if (nt > k::kWindowMaxT) continue;
        for (const auto& shape : {std::pair<int,int>{2048, 65}, {2048, 256}, {2560, 256}, {192, 63}}) {
            const int ni = shape.first, no = shape.second, ldx = ni + 2, ldy = no + 3;
            std::mt19937 rng(1000 + nt + no + ni);
            std::uniform_real_distribution<float> dist(-1.f, 1.f);
            std::vector<float> hx((size_t)nt * ldx);
            std::vector<uint16_t> hw((size_t)no * ni);
            for (float& v : hx) v = dist(rng);
            for (auto& v : hw) { float f = dist(rng); uint32_t bits; std::memcpy(&bits, &f, 4); v = uint16_t(bits >> 16); }
            float* x = alloc<float>(hx.size()); uint16_t* w = alloc<uint16_t>(hw.size());
            float* ref = alloc<float>((size_t)nt * ldy); float* got = alloc<float>((size_t)nt * ldy);
            ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
            ck(cudaMemset(ref, 0xff, (size_t)nt * ldy * 4)); ck(cudaMemset(got, 0xff, (size_t)nt * ldy * 4));
            for (int t = 0; t < nt; ++t) k::bf16_gemv_fp32_mmvf(x + (size_t)t * ldx, w, ref + (size_t)t * ldy, ni, no, s);
            cudaGraph_t graph; cudaGraphExec_t exec;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            k::bf16_gemv_fp32_mmvf_multi(x, ldx, w, got, ldy, ni, no, nt, s);
            ck(cudaStreamEndCapture(s, &graph));
            size_t nodes = 0; ck(cudaGraphGetNodes(graph, nullptr, &nodes));
            const bool elig = ni >= 256 && no >= 64;
            if (wide && elig && nodes != 1) {
                std::fprintf(stderr, "wide graph nodes=%zu expected=1 T=%d ni=%d no=%d\n", nodes, nt, ni, no);
                ++failures;
            }
            ck(cudaGraphInstantiate(&exec, graph, 0)); ck(cudaGraphLaunch(exec, s)); ck(cudaStreamSynchronize(s));
            std::vector<uint32_t> a((size_t)nt * ldy), b(a.size());
            ck(cudaMemcpy(a.data(), ref, a.size() * 4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(b.data(), got, b.size() * 4, cudaMemcpyDeviceToHost));
            size_t diff = 0; for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
            values += a.size(); mismatches += diff; ++cases;
            if (diff) { std::fprintf(stderr, "wide mismatch ni=%d no=%d T=%d different=%zu\n", ni, no, nt, diff); ++failures; }
            ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph));
            ck(cudaFree(x)); ck(cudaFree(w)); ck(cudaFree(ref)); ck(cudaFree(got));
        }
    }
    std::printf("wide projection: %zu cases, %zu values, %zu mismatches\n", cases, values, mismatches);
    return failures;
}

int main() {
    const char* flag = std::getenv("STRATA_MMVF_ROWS");
    const bool pairs = flag && std::strcmp(flag, "2") == 0;
    if (!flag || (flag[0] != '1' && !pairs)) { std::fprintf(stderr, "set STRATA_MMVF_ROWS=1 or 2\n"); return 2; }
    cudaStream_t s; ck(cudaStreamCreate(&s));
    const int shapes[][2] = {{64,64},{192,67},{512,65},{640,128},{2048,128},{2048,256},{2048,257},{2048,512},{2048,2048},
                             {2560,48},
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
        // Half-size calls keep the reference on the original single-row kernel.
        const int ref_rows = ni == 2048 && (no == 128 || no == 512) ? no / 2 : no;
        for (int t = 0; t < nt; ++t) {
            for (int row = 0; row < no; row += ref_rows)
                k::bf16_gemv_fp32_mmvf(dx+(size_t)t*ldx,dw+(size_t)row*ni,ref+(size_t)t*ldy+row,ni,ref_rows,s);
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
        if (pairs && !fused) {
            // Check the two calls the caller makes when the auxiliary projection declines.
            k::bf16_gemv_fp32_mmvf_multi(dx,ldx,dw,got,ldy,ni,no,nt,s);
            k::bf16_gemv_fp32_mmvf_multi(dx,ldx,dw+(size_t)no*ni,aux,3,ni,1,nt,s);
        }
        if (fused || pairs) { ck(cudaStreamSynchronize(s)); compare(ref,got,count); compare(aref,aux,(size_t)nt*3); }
        bool expect_fused = (nt >= 2 || strata::core::q4_opt_enabled()) && no >= 64;
#if defined(STRATA_Q4_LITE) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (pairs && nt >= 2) {
            // Equal output alone cannot catch mode 2 accidentally choosing the mode 1 rows kernel.
            cudaGraphNode_t node{};
            size_t nodes = 0;
            ck(cudaGraphGetNodes(graph, nullptr, &nodes));
            if (nodes != 1) { std::printf("FAIL graph size %zu\n", nodes); return 1; }
            ck(cudaGraphGetNodes(graph, &node, &nodes));
            cudaKernelNodeParams params{};
            ck(cudaGraphKernelNodeGetParams(node, &params));
            const char* check = std::getenv("STRATA_MMVF_CHECK");
            const bool paired = strata::core::q4_opt_enabled() && ni == 2048 && no >= 128 &&
                                no % 2 == 0 && !(check && check[0] == '1');
            if (params.gridDim.x != unsigned(paired ? no / 2 : no)) {
                std::printf("FAIL dispatch ni=%d no=%d nt=%d blocks=%u\n", ni, no, nt, params.gridDim.x);
                ++mismatches;
            }
            // For this short window the stock fused auxiliary CTA requires a 256-thread dot.
            expect_fused = strata::core::q4_opt_enabled() && no >= 64 && params.blockDim.x == 256;
        }
#endif
        if (fused != expect_fused) { std::printf("FAIL eligibility ni=%d no=%d nt=%d\n",ni,no,nt); ++mismatches; }
        ck(cudaGraphExecDestroy(exec)); ck(cudaGraphDestroy(graph));
        ck(cudaFree(dx)); ck(cudaFree(dw)); ck(cudaFree(ref)); ck(cudaFree(got)); ck(cudaFree(aux)); ck(cudaFree(aref));
        ++cases;
    }
    const int wide_failures = test_wide(s);
    ck(cudaStreamDestroy(s));
    std::printf("mmvf_rows_parity: %zu cases, %zu values, %zu mismatches\n",cases,values,mismatches);
    return (mismatches || wide_failures) ? 1 : 0;
}
