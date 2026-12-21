// Replay both CUDA top-k graphs with changing steps and scores, including a return to a short conversation.
#include "strata/core/qsa_topk_policy.hpp"
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_topk_graph_test: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool replay(int width, int threshold) {
    constexpr int64_t capacity = 1003520;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t blocks = capacity / s.idx_block + 2;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<float> scores(width * blocks);
    std::vector<int32_t> steps(width * k::kStepCount), want(width * cap), got(width * cap);
    const size_t bytes = got.size() * sizeof(int32_t);
    float* ds = nullptr;
    int32_t *st = nullptr, *ref = nullptr, *ids = nullptr;
    check(cudaMalloc(&ds, scores.size() * sizeof(float)));
    check(cudaMalloc(&st, steps.size() * sizeof(int32_t)));
    check(cudaMalloc(&ref, bytes));
    check(cudaMalloc(&ids, bytes));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraphExec_t exec[2] = {};
    std::mt19937 rng(123);
    bool ok = true;
    for (int end : {threshold - 1, threshold, 1000000, 8192}) {
        const bool split = strata::core::qsa_use_split_graph(threshold, end - width, width);
        if (split != (end >= threshold && width <= 16)) ok = false;
        if (!exec[split]) {
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            if (split) {
                if (!k::qsa_try_split_topk(ds, st, width, blocks, cap, s, ids, stream)) {
                    std::fprintf(stderr, "split capture refused at width %d\n", width);
                    std::exit(1);
                }
            } else {
                k::qsa_block_topk(ds, st, width, blocks, cap, s, ids, stream);
            }
            cudaGraph_t graph;
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&exec[split], graph, 0));
            check(cudaGraphDestroy(graph));
        }
        for (int row = 0; row < width; ++row) {
            const int pos = end - width + row;
            int32_t* p = steps.data() + row * k::kStepCount;
            p[k::kStepPos] = pos;
            p[k::kStepNKv] = pos + 1;
            p[k::kStepNBid] = (pos + 1) / s.idx_block;
            p[k::kStepWidth] = (int) k::qsa_selection_width(pos + 1, s);
        }
        check(cudaMemcpyAsync(st, steps.data(), steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        for (int levels : {0, 64, 1}) {
            std::uniform_real_distribution<float> uniform(-1, 1);
            for (float& v : scores) v = levels ? float(rng() % levels) : uniform(rng);
            for (int row = 0; row < width && levels != 1; ++row) {
                const int32_t* p = steps.data() + row * k::kStepCount;
                if (p[k::kStepNKv] % s.idx_block) scores[row * blocks + p[k::kStepNBid]] = 1e9f;
            }
            check(cudaMemcpyAsync(ds, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            check(cudaMemsetAsync(ids, 0xff, bytes, stream));
            check(cudaMemsetAsync(ref, 0xfe, bytes, stream));
            k::qsa_block_topk_ref(ds, st, width, blocks, cap, s, ref, stream);
            check(cudaGraphLaunch(exec[split], stream));
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(want.data(), ref, bytes, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(got.data(), ids, bytes, cudaMemcpyDeviceToHost));
            if (got != want) {
                std::fprintf(stderr, "top-k mismatch: end=%d width=%d levels=%d split=%d\n", end, width, levels, split);
                ok = false;
            }
        }
        std::printf("end=%d width=%d split=%d cumulative=%s\n", end, width, split, ok ? "pass" : "fail");
    }
    for (auto e : exec) if (e) check(cudaGraphExecDestroy(e));
    check(cudaStreamDestroy(stream));
    check(cudaFree(ds));
    check(cudaFree(st));
    check(cudaFree(ref));
    check(cudaFree(ids));
    return ok;
}
}  // namespace

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
        !strata::core::qsa_split_device(prop.major, prop.minor, prop.multiProcessorCount)) return 77;
    const int threshold = prop.minor == 6 ? 65536 : 49152;
    for (int width : {1, 8, 16, 17}) if (!replay(width, threshold)) return 1;
    return 0;
}
