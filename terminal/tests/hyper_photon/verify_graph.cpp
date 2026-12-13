// Link against the CUDA QSA selector. Run with STRATA_PHOTON_KV=1 and
// STRATA_PHOTON_ROUTER_EPS=0. No model, tokenizer or disk cache is needed.
#include "strata/kernels/qsa_select.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace strata::kernels;
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, sizeof(T) * n)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void put(const std::vector<T>& x) { check(cudaMemcpy(p, x.data(), x.size()*sizeof(T), cudaMemcpyHostToDevice)); }
};

void replay(int rows) {
    const auto s = qsa_real_shapes();
    const int blocks = 32770;
    const int cap = int(s.idx_top_k + s.idx_block - 1);
    const size_t bytes = qsa_photon_scratch_bytes(rows, blocks);
    std::mt19937 rng(91 + rows);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<float> keys(blocks * s.idx_dim), queries(rows * s.idx_dim * s.idx_n_head);
    Buffer<float> pooled(keys.size()), dead(s.idx_dim), q(queries.size()), dense(rows * blocks), sparse(rows * blocks);
    Buffer<int32_t> steps(rows * kStepCount), expected(rows * cap), actual(rows * cap);
    Buffer<uint8_t> scratch(bytes);
    dead.put(std::vector<float>(s.idx_dim, 0));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto score = [&](size_t space) {
        return qsa_block_scores_photon_steps(pooled.p, dead.p, q.p, steps.p, rows, blocks, cap, s,
                                             sparse.p, scratch.p, space, stream);
    };
    if (score(bytes - 1)) std::exit(3);
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    if (!score(bytes)) std::exit(4);
    qsa_block_topk(sparse.p, steps.p, rows, blocks, cap, s, actual.p, stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (int cells : {43, 4099, 32771, 131060, 89}) {
        // Change both the keys and step records between replays, including a
        // short context after a long one. Stale group bounds must not survive.
        for (auto& v : keys) v = sample(rng);
        for (auto& v : queries) v = sample(rng);
        std::vector<int32_t> state(rows * kStepCount);
        for (int i = 0; i < rows; ++i) {
            auto* row = state.data() + i * kStepCount;
            row[kStepPos] = cells + i - 1;
            row[kStepNKv] = cells + i;
            row[kStepNBid] = (cells + i) / s.idx_block;
            row[kStepWidth] = std::min(cells + i, cap);
        }
        pooled.put(keys);
        q.put(queries);
        steps.put(state);
        check(cudaDeviceSynchronize());
        qsa_block_scores(pooled.p, dead.p, q.p, steps.p, rows, blocks, s, dense.p, stream);
        qsa_block_topk(dense.p, steps.p, rows, blocks, cap, s, expected.p, stream);
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        std::vector<int32_t> a(rows * cap), b(rows * cap);
        check(cudaMemcpy(a.data(), expected.p, a.size()*sizeof(int32_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), actual.p, b.size()*sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < std::min(cap, cells + i); ++j) {
                const int k = i * cap + j;
                if (a[k] != b[k]) {
                    std::fprintf(stderr, "Mismatch at %d cells, row %d, id %d: %d vs %d\n", cells, i, j, a[k], b[k]);
                    std::exit(5);
                }
            }
        std::printf("Matched rows=%d cells=%d\n", rows, cells);
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
}
}  // namespace

int main() {
    replay(1);
    replay(4);
}
