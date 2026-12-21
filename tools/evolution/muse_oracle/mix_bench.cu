// Model-free comparison. Build with build_mix.py against unmodified local sources.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <basalt/kernels/pdl.hpp>
#include <basalt/models/museglimmer/kernels.hpp>
#include <muse_qk.cuh>
#include <strata_head.cuh>

namespace {
namespace bm = basalt::models::museglimmer;
namespace sm = strata::muse_glimmer;
constexpr int width = 6656, vocab = 202048;
constexpr float eps = 1e-8f, cap = 20.f, mult = 0.19611613f;
constexpr int warmups = 3, rounds = 10;
using Floats = std::vector<float>;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
#define CUDA_OK(call) check((call), #call)

struct Buffer {
    float* p = nullptr;
    explicit Buffer(size_t n) { CUDA_OK(cudaMalloc(&p, n * sizeof(float))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// Deterministic, finite FP32 inputs. Each row has its own distribution.
struct Inputs {
    Floats x, y, w;
    std::vector<double> ref;
    Inputs(bool head, int rows, int n) : x(n), y(head ? 0 : n), w(head ? 0 : width), ref(n) {
        uint32_t state = 90210;
        auto draw = [&]() {
            state = state * 1664525u + 1013904223u;
            return float(int(state >> 8) - 8388608) / 8388608.f;
        };
        if (head) {
            for (int i = 0; i < n; ++i) x[i] = 180.f * draw();
            for (int j = 0; j < rows; ++j) {
                x[j * vocab] = 0;
                x[j * vocab + 1] = -10000.f;
                x[j * vocab + 2] = 10000.f;
            }
            for (int i = 0; i < n; ++i)
                ref[i] = double(cap) * std::tanh(double(x[i]) * mult / cap);
        } else {
            for (float& v : w) v = 1.f + 1.25f * draw();
            for (int j = 0; j < rows; ++j) {
                const float gain = j == 1 ? 0.f : j == 2 ? 1e-5f : 1.f;
                double ss = 0;
                for (int i = j * width; i < (j + 1) * width; ++i) {
                    x[i] = 2.f * draw();
                    y[i] = gain * draw();
                    ss += double(y[i]) * y[i];
                }
                const double norm = std::sqrt(ss / width + eps);
                for (int i = j * width; i < (j + 1) * width; ++i)
                    ref[i] = x[i] + double(y[i]) / norm * w[i % width];
            }
        }
    }
};

double verify(const Floats& output, const std::vector<double>& ref) {
    double maximum = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = std::abs(output[i] - ref[i]);
        if (!std::isfinite(err) || err > 1e-5 + 1e-6 * std::abs(ref[i]))
            throw std::runtime_error("CPU reference mismatch at element " + std::to_string(i));
        maximum = std::max(maximum, err);
    }
    return maximum;
}

void compare(cudaStream_t stream, bool head, int rows, bool replay) {
    const int n = rows * (head ? vocab : width);
    const size_t bytes = size_t(n) * sizeof(float);
    // Every timed invocation gets a fresh input slice, including in a graph.
    const int calls = head ? std::min(32, 64 / rows) : 32;
    const Inputs input(head, rows, n);
    Buffer seed(n), x(size_t(n) * calls), other(head ? size_t(n) * calls : size_t(n)), w(width);
    CUDA_OK(cudaMemcpyAsync(seed.p, input.x.data(), bytes, cudaMemcpyHostToDevice, stream));
    if (!head) {
        CUDA_OK(cudaMemcpyAsync(other.p, input.y.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(w.p, input.w.data(), width * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    auto launch = [&](int arm) {
        for (int j = 0; j < calls; ++j) {
            float* slot = x.p + size_t(j) * n;
            if (arm == 0) {
                if (head)
                    bm::softcap_rows(slot, vocab, rows, vocab, mult, cap, other.p + size_t(j) * n, stream);
                else
                    bm::add_norm(slot, other.p, w.p, eps, rows, width, stream);
            } else {
                if (head)
                    sm::k_head_finalize<<<sm::blocks_of(n), sm::kThreads, 0, stream>>>(slot, n, cap, mult);
                else
                    sm::k_rms_norm<<<rows, sm::kThreads, sm::kThreads * sizeof(float), stream>>>(
                        other.p, w.p, slot, width, eps, true);
                CUDA_OK(cudaGetLastError());
            }
        }
    };

    cudaEvent_t before{}, after{};
    CUDA_OK(cudaEventCreate(&before));
    CUDA_OK(cudaEventCreate(&after));
    cudaGraphExec_t graphs[2]{};
    if (replay) {
        for (int arm : {0, 1}) {
            cudaGraph_t graph{};
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch(arm);
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiateWithFlags(&graphs[arm], graph, 0));
            CUDA_OK(cudaGraphDestroy(graph));
        }
    }
    auto batch = [&](int arm) {
        for (int j = 0; j < calls; ++j)
            CUDA_OK(cudaMemcpyAsync(x.p + size_t(j) * n, seed.p, bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_OK(cudaEventRecord(before, stream));
        if (replay) {
            CUDA_OK(cudaGraphLaunch(graphs[arm], stream));
        } else {
            launch(arm);
        }
        CUDA_OK(cudaEventRecord(after, stream));
        CUDA_OK(cudaEventSynchronize(after));
        float ms = 0;
        CUDA_OK(cudaEventElapsedTime(&ms, before, after));
        if (!(ms > 0) || !std::isfinite(ms)) throw std::runtime_error("invalid CUDA interval");
        return 1000.0 * ms / calls;
    };

    Floats output[2] = {Floats(n), Floats(n)};
    double errors[2]{};
    for (int arm : {0, 1}) {
        batch(arm);
        const float* dst = (arm == 0 && head) ? other.p : x.p;
        CUDA_OK(cudaMemcpy(output[arm].data(), dst, bytes, cudaMemcpyDeviceToHost));
        errors[arm] = verify(output[arm], input.ref);
        Floats check_slot(n);
        for (int j = 1; j < calls; ++j) {
            CUDA_OK(cudaMemcpy(check_slot.data(), dst + size_t(j) * n, bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(check_slot.data(), output[arm].data(), bytes) != 0)
                throw std::runtime_error("slot differs from first invocation");
        }
    }
    size_t changed = 0;
    double max_delta = 0;
    for (int i = 0; i < n; ++i) {
        if (std::memcmp(&output[0][i], &output[1][i], sizeof(float))) ++changed;
        max_delta = std::max(max_delta, std::abs(double(output[0][i]) - output[1][i]));
    }
    std::array<double, rounds> times[2]{};
    for (int i = 0; i < warmups + rounds; ++i) {
        for (int turn : {0, 1}) {
            const int arm = (turn + i) % 2;
            const double us = batch(arm);
            if (i >= warmups) times[arm][i - warmups] = us;
        }
    }
    if (replay)
        for (auto graph : graphs) CUDA_OK(cudaGraphExecDestroy(graph));
    CUDA_OK(cudaEventDestroy(before));
    CUDA_OK(cudaEventDestroy(after));
    const char* operation = head ? "softcap_rows" : "add_norm";
    double med[2]{};
    for (int arm : {0, 1}) {
        auto& data = times[arm];
        std::printf("sample_us op=%s rows=%d arm=%s", operation, rows, arm ? "strata" : "basalt");
        for (double us : data) std::printf(" %.6f", us);
        std::printf("\n");
        std::sort(data.begin(), data.end());
        med[arm] = 0.5 * (data[rounds / 2 - 1] + data[rounds / 2]);
    }
    std::printf("scope=kernel op=%s rows=%d elements=%d calls=%d basalt_max_abs=%.9g strata_max_abs=%.9g "
                "different_f32_words=%zu pair_max_abs=%.9g basalt_us=%.6f strata_us=%.6f basalt_over_strata=%.6f\n",
                operation, rows, n, calls, errors[0], errors[1], changed, max_delta, med[0], med[1], med[0] / med[1]);
    std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--graph") != 0)) {
        std::fprintf(stderr, "usage: mix_bench.exe PCI_BUS_ID [--graph]\n");
        return 2;
    }
    int device = -1, runtime = 0, driver = 0;
    CUDA_OK(cudaDeviceGetByPCIBusId(&device, argv[1]));
    CUDA_OK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    char pci[32]{};
    CUDA_OK(cudaDeviceGetPCIBusId(pci, sizeof(pci), device));
    CUDA_OK(cudaGetDeviceProperties(&prop, device));
    CUDA_OK(cudaRuntimeGetVersion(&runtime));
    CUDA_OK(cudaDriverGetVersion(&driver));
    std::printf("scope=kernel gpu=%s PCI=%s CUDA=%d SM=%d%d runtime=%d driver_api=%d mode=%s "
                "pdl=off warmups=%d samples=%d eps=%.9g cap=%.9g scale=%.9g\n",
                prop.name, pci, device, prop.major, prop.minor, runtime, driver, argc == 3 ? "graph" : "direct",
                warmups, rounds, eps, cap, mult);
    cudaStream_t stream{};
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    basalt::kernels::PdlScope plain(false);
    for (int rows : {1, 4, 8})
        for (bool head : {false, true}) compare(stream, head, rows, argc == 3);
    CUDA_OK(cudaStreamDestroy(stream));
    std::puts("complete kernel_cases=6");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "incomplete: %s\n", e.what());
    return 1;
}
