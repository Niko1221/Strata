// tests/cuda/q8_unroll_parity.cu - the unrolled Q8_0 GEMV (q8_v70_kernel, 2-4 columns) gives the default kernel's bits.
//
// native_mmvq (Q8_0) and native_mmvq_pair at 1-5 columns on the Qwen4-35B-A3B UD-IQ4_XS Q8_0 shapes and a few others,
// with the unrolled kernel forced off and on (native_mmvq_set_q8_unroll), compared bit for bit.  The kernel is built
// for sm_70, sm_75, and in Q4 builds for sm_86 and sm_89. Check the selected kernels on 66-SM Ada.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "q8_unroll_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Q8_0 rows: 34-byte blocks, an fp16 scale then 32 int8
void* q8_weights(int n_in, int n_out, std::mt19937& rng) {
    std::vector<uint8_t> w((size_t) n_out * (n_in / 32) * 34);
    for (auto& b : w) b = (uint8_t) (rng() & 0xffu);
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    for (size_t k = 0; k < w.size() / 34; ++k) {
        const uint16_t d = __half_as_ushort(__float2half_rn(ud(rng)));
        std::memcpy(w.data() + k * 34, &d, 2);
    }
    void* dw = nullptr;
    ck(cudaMalloc(&dw, w.size()), "w");
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w copy");
    return dw;
}

}  // namespace

int main() {
    int dev = 0, mj = 0, mn = 0;
    ck(cudaGetDevice(&dev), "device");
    ck(cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev), "cc");
    ck(cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev), "cc minor");
    int sms = 0;
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "SM count");
    const bool ada = mj == 8 && mn == 9 && sms == 66;
    if (!((mj == 7 && (mn == 0 || mn == 5)) || (mj == 8 && mn == 6) || ada)) {
        std::printf("q8_unroll_parity: no unrolled path for this device, skipped\n");
        return 77;
    }
    if (!K::native_mmvq_set_q8_unroll(1)) {
        std::printf("q8_unroll_parity: this binary has no code of the kernel for the card (or STRATA_TSUM is set), skipped\n");
        return 77;
    }
    struct S { int in, out; } shapes[] = {{2048, 8192}, {4096, 2048}, {2048, 512}, {2048, 1024}, {3072, 256}, {8192, 130}, {512, 2048}};
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(17);
    int bad = 0, runs = 0;
    for (const S& c : shapes) {
        void* w1 = q8_weights(c.in, c.out, rng);
        void* w2 = q8_weights(c.in, c.out, rng);
        std::vector<float> x((size_t) 5 * c.in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        float *xf = nullptr, *y = nullptr;
        void* xq = nullptr;
        ck(cudaMalloc(&xf, x.size() * 4), "x");
        ck(cudaMemcpy(xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x copy");
        ck(cudaMalloc(&xq, K::native_q8_1_bytes(c.in, 5)), "xq");
        K::quantize_q8_1_rows(xf, 5, c.in, xq, s);
        const size_t ny = (size_t) 5 * c.out;
        ck(cudaMalloc(&y, 2 * ny * 4), "y");
        for (int T = 1; T <= 5; ++T)
            for (int pair = 0; pair < 2; ++pair) {
                if (pair && T < 2) continue;   // native_mmvq_pair: 2-8 columns
                std::vector<float> ref(2 * ny), got(2 * ny);
                bool launched[2] = {true, true};
                void* kernel[2] = {};
                for (int v = 0; v < 2; ++v) {
                    K::native_mmvq_set_q8_unroll(v);
                    ck(cudaMemsetAsync(y, 0xff, 2 * ny * 4, s), "memset");
                    if (pair) {   // the pair call declines some shapes (fewer blocks a row than one pass): it must decline both ways
                        launched[v] = K::native_mmvq_pair(8, w1, w2, xq, y, y + ny, c.in, c.out, T, s);
                    } else {
                        const bool inspect = ada && T >= 2 && T <= 4;
                        if (inspect) ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
                        K::native_mmvq(8, w1, xq, y, c.in, c.out, T, s);
                        if (inspect) {
                            cudaGraph_t graph = nullptr;
                            ck(cudaStreamEndCapture(s, &graph), "end capture");
                            size_t count = 0;
                            ck(cudaGraphGetNodes(graph, nullptr, &count), "count nodes");
                            if (count != 1) {
                                std::fprintf(stderr, "Expected one MMVQ kernel, got %zu nodes\n", count);
                                return 1;
                            }
                            cudaGraphNode_t node = nullptr;
                            ck(cudaGraphGetNodes(graph, &node, &count), "kernel node");
                            cudaKernelNodeParams params{};
                            ck(cudaGraphKernelNodeGetParams(node, &params), "kernel parameters");
                            kernel[v] = params.func;
                            cudaGraphExec_t exec = nullptr;
                            ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
                            ck(cudaGraphLaunch(exec, s), "replay");
                            ck(cudaGraphExecDestroy(exec), "destroy exec");
                            ck(cudaGraphDestroy(graph), "destroy graph");
                        }
                    }
                    ck(cudaStreamSynchronize(s), "run");
                    ck(cudaMemcpy(v == 0 ? ref.data() : got.data(), y, 2 * ny * 4, cudaMemcpyDeviceToHost), "y copy");
                }
                if (ada && !pair && T >= 2 && T <= 4) {
                    const bool eligible = (c.in == 2048 && c.out == 512) || (c.in == 4096 && c.out == 2048);
                    if ((kernel[0] != kernel[1]) != eligible) {
                        std::fprintf(stderr, "FAIL Ada dispatch %d->%d T%d\n", c.in, c.out, T);
                        ++bad;
                    }
                }
                if (launched[0] != launched[1]) {
                    std::fprintf(stderr, "FAIL pair %d->%d T%d: launched %d forced off, %d forced on\n", c.in, c.out, T, launched[0], launched[1]);
                    ++bad;
                    continue;
                }
                if (!launched[0]) continue;
                ++runs;
                const size_t n = pair ? 2 * ny : ny;
                size_t diff = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (pair && i >= (size_t) T * c.out && i < ny) continue;   // the unused tail of y1
                    if (pair && i >= ny + (size_t) T * c.out) continue;
                    if (!pair && i >= (size_t) T * c.out) continue;
                    diff += std::memcmp(&ref[i], &got[i], 4) != 0;
                }
                if (diff) {
                    std::fprintf(stderr, "FAIL Q8_0 %d->%d T%d%s: %zu outputs differ\n", c.in, c.out, T, pair ? " pair" : "", diff);
                    ++bad;
                }
            }
        cudaFree(w1); cudaFree(w2); cudaFree(xf); cudaFree(xq); cudaFree(y);
    }
    K::native_mmvq_set_q8_unroll(-1);
    std::printf("q8_unroll_parity: %d cases, %d differ\n", runs, bad);
    return bad ? 1 : 0;
}
