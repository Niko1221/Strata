// Standalone CUDA runtime test, compiled as host C++ with the Q4 Lite include
// paths. Link qsa_select.cu's object and cudart. No model or GPU kernels here.
#include "strata/kernels/qsa_select.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels;
constexpr int dim = 128, heads = 4, block = 4, cap = 2051;
constexpr int max_blocks = 16384 / block + 2;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t count) { check(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)), "cudaMalloc"); }
    ~Device() { if (p) cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const std::vector<T>& host) {
        check(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    std::vector<T> read(size_t count) const {
        std::vector<T> host(count);
        check(cudaMemcpy(host.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost), "readback");
        return host;
    }
};

struct Output {
    std::vector<float> scores;
    std::vector<int32_t> ids;
};

// Four identical unit queries and a single positive coordinate per pooled key.
// Integer-valued dot products permit a full independent host ranking. Give
// four complete L2 groups large keys so the later, weak groups face pruning.
void compare_cpu(const Output& out, int row, int kv, const std::vector<float>& pooled) {
    const int n = kv / block;
    const auto score = [&](int b) { return b == n ? 1.0e9f : heads * pooled[b * dim]; };
    std::vector<int32_t> ids(kv);
    std::iota(ids.begin(), ids.end(), 0);
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        const float x = score(a / block), y = score(b / block);
        return x == y ? a < b : x > y;
    });
    ids.resize(cap);
    std::sort(ids.begin(), ids.end());
    if (!std::equal(ids.begin(), ids.end(), out.ids.begin() + row * cap))
        throw std::runtime_error("top-k differs from exhaustive host selection, n_kv=" + std::to_string(kv));
    // Assert direct evaluation even for weak keys which could never reach top-k.
    // This catches pruning of completed L1 children inside the partial L2.
    for (int b = (n / 256) * 256; b < n; ++b) {
        if (out.scores[row * max_blocks + b] != score(b))
            throw std::runtime_error("tail block was not scored exactly, n_kv=" + std::to_string(kv) +
                                     " b=" + std::to_string(b));
    }
}

struct Fixture {
    QsaShapes shape = qsa_real_shapes();
    size_t bytes = static_cast<size_t>(qsa_photon_scratch_bytes(2, max_blocks));
    Device<float> pooled{max_blocks * dim}, dead{dim}, queries{2 * heads * dim}, scores{2 * max_blocks};
    Device<int32_t> steps{2 * kStepCount}, ids{2 * cap};
    Device<uint8_t> scratch{bytes};

    Fixture() {
        if (!qsa_photon_on() || shape.idx_dim != dim || shape.idx_n_head != heads ||
            shape.idx_block != block || qsa_selection_width(16384, shape) != cap)
            throw std::runtime_error("requires CUDA PHOTON with Q4 Lite indexer geometry");
        std::vector<float> q(2 * heads * dim, 0.0f);
        for (int h = 0; h < 2 * heads; ++h) q[h * dim] = 1.0f;
        queries.upload(q);
        dead.upload(std::vector<float>(dim, 0.0f));
    }

    Output run(int first, int rows, float suffix) {
        std::vector<float> keys(max_blocks * dim, 0.0f);
        for (int b = 0; b < first / block; ++b)
            keys[b * dim] = static_cast<float>(b < 1024 ? 4096 - b : 1 + b % 1024);
        // At row 0 this is the spare block, which must still use dead. At row
        // 1 its fourth cell arrives and the pooled key becomes visible.
        keys[(first / block) * dim] = suffix;
        pooled.upload(keys);
        std::vector<int32_t> records(rows * kStepCount);
        for (int r = 0; r < rows; ++r) {
            const int kv = first + r;
            records[r * kStepCount + kStepPos] = kv - 1;
            records[r * kStepCount + kStepNKv] = kv;
            records[r * kStepCount + kStepNBid] = kv / block;
            records[r * kStepCount + kStepWidth] = static_cast<int32_t>(qsa_selection_width(kv, shape));
        }
        steps.upload(records);
        check(cudaMemset(scores.p, 0xff, rows * max_blocks * sizeof(float)), "poison scores");
        check(cudaMemset(ids.p, 0xff, rows * cap * sizeof(int32_t)), "poison ids");
        check(cudaMemset(scratch.p, 0xff, bytes), "poison scratch");
        if (!qsa_block_scores_photon_steps(pooled.p, dead.p, queries.p, steps.p, rows, max_blocks, cap,
                                           shape, scores.p, scratch.p, bytes, nullptr))
            throw std::runtime_error("PHOTON declined the test configuration or launch failed");
        qsa_block_topk(scores.p, steps.p, rows, max_blocks, cap, shape, ids.p, nullptr);
        check(cudaDeviceSynchronize(), "PHOTON and top-k");
        Output out{scores.read(rows * max_blocks), ids.read(rows * cap)};
        for (int r = 0; r < rows; ++r) compare_cpu(out, r, first + r, keys);
        return out;
    }

    void boundary(int first) {
        const auto one = run(first, 1, 0.0f);
        const auto low = run(first, 2, 0.0f);
        const auto high = run(first, 2, 8192.0f);
        for (const auto* pair : {&low, &high}) {
            if (std::memcmp(one.scores.data(), pair->scores.data(), (first / block + 1) * sizeof(float)) ||
                !std::equal(one.ids.begin(), one.ids.end(), pair->ids.begin()))
                throw std::runtime_error("row 0 changed, n_kv=" + std::to_string(first));
        }
        // Positive control. Row 1 must select the new last cell only for the
        // strong key. The CPU oracle above also checks every returned index.
        if (std::binary_search(low.ids.begin() + cap, low.ids.end(), first) ||
            !std::binary_search(high.ids.begin() + cap, high.ids.end(), first))
            throw std::runtime_error("row 1 failed to react, n_kv=" + std::to_string(first + 1));
        std::printf("n_kv %d -> %d: row 0 scores and IDs bitwise equal, row 1 changed, CPU reference matched\n",
                    first, first + 1);
    }
};
}  // namespace

int main() {
    try {
#ifdef _WIN32
        if (_putenv_s("STRATA_PHOTON_KV", "1") || _putenv_s("STRATA_PHOTON_ROUTER_EPS", "0"))
#else
        if (setenv("STRATA_PHOTON_KV", "1", 1) || setenv("STRATA_PHOTON_ROUTER_EPS", "0", 1))
#endif
            throw std::runtime_error("could not set exact PHOTON mode");
        int n = 0;
        const cudaError_t status = cudaGetDeviceCount(&n);
        if (status == cudaErrorNoDevice || (status == cudaSuccess && n == 0)) return 77;
        check(status, "device count");
        check(cudaSetDevice(0), "select visible device 0");
        Fixture test;
        for (const int first : {4095, 4159, 5119, 5123, 6143, 8191}) test.boundary(first);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "PHOTON causal prefix test failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
