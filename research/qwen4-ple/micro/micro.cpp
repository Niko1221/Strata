// Build as host C++17 with the exact Q4 Lite headers and link line of ple_iq4nl_dequant_test.
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/elementwise.hpp"
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels;
static_assert(PLE_HEAD_DIM == 128 && PLE_N_HEADS == 16 && PLE_ROW_BYTES == 72 && sizeof(float) == 4);
constexpr int widths[] = {1, 3, 8, 16};
constexpr int pairs = 30, repeats = 512, warmup = 256;
constexpr int fp_bytes = PLE_N_HEADS * PLE_HEAD_DIM * sizeof(float);
constexpr int iq_bytes = PLE_N_HEADS * PLE_ROW_BYTES;
constexpr uint32_t input_seed = 20261214;

void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
}
#define CU(call) check((call), #call)

// SplitMix64. One high bit per pair. The Python reader replays the assignments.
bool ba_next(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return ((z ^ (z >> 31)) >> 63) != 0;
}

struct Bench {
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    cudaGraphExec_t graphs[4][2] = {};
    void *fp_host = nullptr, *fp_alias = nullptr, *iq_host = nullptr, *iq_alias = nullptr;
    float *out = nullptr, *scratch = nullptr;

    ~Bench() {
        if (stream) cudaStreamSynchronize(stream);
        for (auto& both : graphs) for (auto graph : both) if (graph) cudaGraphExecDestroy(graph);
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        if (stream) cudaStreamDestroy(stream);
        if (out) cudaFree(out);
        if (scratch) cudaFree(scratch);
        if (fp_host) cudaFreeHost(fp_host);
        if (iq_host) cudaFreeHost(iq_host);
    }

    void init() {
        constexpr int max_t = widths[3];
        CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CU(cudaEventCreate(&start));
        CU(cudaEventCreate(&stop));
        CU(cudaHostAlloc(&fp_host, max_t * fp_bytes, cudaHostAllocMapped));
        CU(cudaHostAlloc(&iq_host, max_t * iq_bytes, cudaHostAllocMapped));
        CU(cudaHostGetDevicePointer(&fp_alias, fp_host, 0));
        CU(cudaHostGetDevicePointer(&iq_alias, iq_host, 0));
        CU(cudaMalloc(reinterpret_cast<void**>(&out), max_t * fp_bytes));
        CU(cudaMalloc(reinterpret_cast<void**>(&scratch), max_t * fp_bytes));

        std::mt19937 rng(input_seed);
        for (int r = 0; r < max_t * PLE_N_HEADS; ++r) {
            uint8_t* row = static_cast<uint8_t*>(iq_host) + r * PLE_ROW_BYTES;
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                uint8_t* block = row + b * 18;
                const unsigned exponent = 6u + rng() % 3u;
                const uint16_t scale = static_cast<uint16_t>((exponent << 10) | (rng() & 0x83ffu));
                std::memcpy(block, &scale, 2);
                for (int j = 2; j < 18; ++j) block[j] = static_cast<uint8_t>(rng());
                if (r % PLE_N_HEADS == PLE_N_HEADS - 1) {
                    std::memset(block, 0, 2);
                    std::memset(block + 2, 0x88, 16);  // +0 sentinel
                }
            }
            iq4nl_dequant_row(row, static_cast<float*>(fp_host) + r * PLE_HEAD_DIM);
        }

        // Verify both graphs for every width before recording any timings.
        for (int i = 0; i < 4; ++i) {
            const int t = widths[i];
            for (int b = 0; b < 2; ++b) {
                cudaGraph_t graph = nullptr;
                CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                if (!b) {
                    copy_from_mapped(out, static_cast<const float*>(fp_alias), t * fp_bytes / sizeof(float), stream);
                } else {
                    copy_from_mapped(scratch, static_cast<const float*>(iq_alias), t * iq_bytes / sizeof(float), stream);
                    ple_iq4nl_dequant(reinterpret_cast<const uint8_t*>(scratch), t * PLE_N_HEADS, out, stream);
                }
                CU(cudaStreamEndCapture(stream, &graph));
                const auto rc = cudaGraphInstantiate(&graphs[i][b], graph, 0ULL);
                CU(cudaGraphDestroy(graph));
                CU(rc);
                CU(cudaMemsetAsync(out, 0xff, t * fp_bytes, stream));
                CU(cudaMemsetAsync(scratch, 0xff, t * iq_bytes, stream));
                CU(cudaGraphLaunch(graphs[i][b], stream));
                CU(cudaStreamSynchronize(stream));
                std::vector<float> got(t * fp_bytes / sizeof(float));
                CU(cudaMemcpy(got.data(), out, t * fp_bytes, cudaMemcpyDeviceToHost));
                if (std::memcmp(got.data(), fp_host, t * fp_bytes) != 0) {
                    throw std::runtime_error("bitwise mismatch, T=" + std::to_string(t) + (b ? ", B" : ", A"));
                }
            }
        }
        std::fprintf(stderr, "All 8 graphs bitwise equal to CPU reference.\n");
    }

    float measure(cudaGraphExec_t graph) {
        CU(cudaEventRecord(start, stream));
        for (int i = 0; i < repeats; ++i) CU(cudaGraphLaunch(graph, stream));
        CU(cudaEventRecord(stop, stream));
        CU(cudaEventSynchronize(stop));
        float ms = 0;
        CU(cudaEventElapsedTime(&ms, start, stop));
        if (!(ms > 0) || !std::isfinite(ms)) throw std::runtime_error("invalid CUDA event time");
        return ms;
    }
};

void run(const std::string& gpu, const char* path) {
    const bool second = gpu == "3080";
    if (!second && gpu != "5060ti") throw std::runtime_error("expected GPU label 5060ti or 3080");
    if (std::filesystem::exists(path)) throw std::runtime_error("output already exists");
    int count = 0, driver = 0, runtime = 0;
    CU(cudaGetDeviceCount(&count));
    if (count != 1) throw std::runtime_error("set CUDA_VISIBLE_DEVICES for exactly one GPU");
    CU(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CU(cudaGetDeviceProperties(&prop, 0));
    const char* expected = second ? "NVIDIA GeForce RTX 3080" : "NVIDIA GeForce RTX 5060 Ti";
    if (std::strcmp(prop.name, expected) != 0) throw std::runtime_error(std::string("unexpected device: ") + prop.name);
    char pci[32] = {};
    CU(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
    CU(cudaDriverGetVersion(&driver));
    CU(cudaRuntimeGetVersion(&runtime));
    std::fprintf(stderr, "%s, PCI %s, CUDA driver %d runtime %d\n", prop.name, pci, driver, runtime);

    Bench bench;
    bench.init();
    std::ofstream csv;
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(path);
    csv << std::setprecision(std::numeric_limits<float>::max_digits10)
        << "gpu,name,pci,driver,runtime,width,fp_bytes,iq_bytes,bitwise,input_seed,order_seed,warmup,repeats,pair,order,A_ms,B_ms\n";
    for (int i = 0; i < 4; ++i) {
        const int t = widths[i];
        auto* graph = bench.graphs[i];
        const uint64_t seed = 202612140000ULL + (second ? 100 : 0) + t;
        uint64_t state = seed;
        for (int j = 0; j < warmup; ++j) {
            CU(cudaGraphLaunch(graph[0], bench.stream));
            CU(cudaGraphLaunch(graph[1], bench.stream));
        }
        CU(cudaStreamSynchronize(bench.stream));
        for (int j = 1; j <= pairs; ++j) {
            const int first = ba_next(state) ? 1 : 0;
            float ms[2];
            ms[first] = bench.measure(graph[first]);
            ms[1 - first] = bench.measure(graph[1 - first]);
            csv << gpu << ',' << prop.name << ',' << pci << ',' << driver << ',' << runtime << ','
                << t << ',' << t * fp_bytes << ',' << t * iq_bytes << ",1," << input_seed << ',' << seed
                << ',' << warmup << ',' << repeats << ',' << j << ',' << (first ? "BA" : "AB")
                << ',' << ms[0] << ',' << ms[1] << '\n' << std::flush;
        }
        std::fprintf(stderr, "T=%d: %d pairs saved\n", t, pairs);
    }
    csv.close();
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: micro.exe 5060ti|3080 NEW.csv");
        run(argv[1], argv[2]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "micro: %s\n", e.what());
        return 1;
    }
}
