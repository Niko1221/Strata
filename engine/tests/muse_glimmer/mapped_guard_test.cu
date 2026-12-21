// Standalone Windows CUDA check. No GGUF is opened. The tiny byte table
// tests allocation, lifetime and graph replay, not GGUF model equivalence.
#include "muse_host_embedding.cuh"
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace mg = strata::muse_glimmer;
namespace he = mg::host_embedding;
constexpr int width = 144;
constexpr int rows = 8;

static __global__ void selected_rows(const uint8_t* table, const int32_t* ids, uint8_t* out) {
    out[blockIdx.x * width + threadIdx.x] = table[ids[blockIdx.x] * width + threadIdx.x];
}

static void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

struct Replay {
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    int32_t* ids{};
    uint8_t* out{};
    ~Replay() {
        if (stream) cudaStreamSynchronize(stream);
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        if (out) cudaFree(out);
        if (ids) cudaFree(ids);
    }
};

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: mapped_guard_test.exe 0000:04:00.0\n");
        return 2;
    }
    try {
        int dev = -1;
        he::checked(cudaDeviceGetByPCIBusId(&dev, argv[1]), "resolve PCI");
        he::checked(cudaSetDevice(dev), "select PCI");
        const auto bus = he::device_bus(dev);
        std::printf("CUDA %d PCI %s\n", dev, bus.c_str());

        constexpr uint64_t p = 3ull << 30, c = 4ull << 30, need = width * rows;
        require(he::enough_memory(p + need, c + need, need, need), "inclusive floors");
        require(!he::enough_memory(p + need - 1, c + need, need, need), "physical floor");
        require(!he::enough_memory(p + need, c + need - 1, need, need), "commit floor");
        require(!he::enough_memory(p + need, c + need, need - 1, need), "virtual address limit");
        require(!he::enough_memory(p - 1, c, need, 0), "physical subtraction underflow");
        require(!he::enough_memory(p, c - 1, need, 0), "commit subtraction underflow");

        std::array<uint8_t, need> raw{}, direct{};
        for (size_t i = 0; i < direct.size(); ++i)
            direct[i] = uint8_t(7 * i + i / width + 1);
        mg::Mat m;
        m.rows = rows;
        m.cols = 256;
        m.raw = raw.data();  // deliberately different from the direct reader
        m.raw_type = 12;
        m.raw_row_bytes = width;
        m.row = [](int64_t) -> const float* { throw std::runtime_error("unexpected dequantization"); };
        m.stream_raw = [&](size_t at, size_t n, const mg::Mat::Consume& emit) {
            require(!at && n == need, "input range");
            emit(direct.data(), 31);
            emit(direct.data() + 31, n - 31);
        };

        he::Storage mapped;
        const auto* alias = static_cast<const uint8_t*>(he::load(mapped, dev, m, rows, 256, need));
        require(alias && mapped && !std::memcmp(mapped.get(), direct.data(), need), "host bytes");
        // Neither a wrong GPU nor a duplicate load may change ownership.
        bool wrong_device = false;
        try { (void)he::device_bus(dev + 1); }
        catch (const std::runtime_error&) { wrong_device = true; }
        require(wrong_device, "wrong current GPU accepted");
        bool duplicate = false;
        void* owner = mapped.get();
        try { (void)he::load(mapped, dev, m, rows, 256, need); }
        catch (const std::runtime_error&) { duplicate = true; }
        require(duplicate && owner == mapped.get(), "duplicate load displaced the host allocation");
        // All owner objects below this line are destroyed before mapped.
        Replay run;
        he::checked(cudaStreamCreateWithFlags(&run.stream, cudaStreamNonBlocking), "stream");
        he::checked(cudaMalloc(&run.ids, 2 * sizeof(int32_t)), "IDs");
        he::checked(cudaMalloc(&run.out, 2 * width), "result");
        he::checked(cudaStreamBeginCapture(run.stream, cudaStreamCaptureModeThreadLocal), "capture");
        selected_rows<<<2, width, 0, run.stream>>>(alias, run.ids, run.out);
        he::checked(cudaGetLastError(), "lookup");
        he::checked(cudaStreamEndCapture(run.stream, &run.graph), "end capture");
        he::checked(cudaGraphInstantiateWithFlags(&run.exec, run.graph, 0), "instantiate");
        const int32_t choices[][2] = {{0, 7}, {7, 1}, {4, 4}};
        for (const auto& ids : choices) {
            std::array<uint8_t, width * 2> result{};
            he::checked(cudaMemcpyAsync(run.ids, ids, sizeof ids, cudaMemcpyHostToDevice, run.stream), "update");
            he::checked(cudaGraphLaunch(run.exec, run.stream), "replay");
            he::checked(cudaMemcpyAsync(result.data(), run.out, result.size(), cudaMemcpyDeviceToHost,
                                         run.stream), "readback");
            he::checked(cudaStreamSynchronize(run.stream), "finish");
            for (int j = 0; j < 2; ++j)
                require(!std::memcmp(result.data() + j * width, direct.data() + ids[j] * width, width),
                        "graph row mismatch");
        }

        const auto rejected = [&](mg::Mat bad) {
            he::Storage storage;
            bool refused = false;
            try { (void)he::load(storage, dev, bad, rows, 256, need); }
            catch (const std::runtime_error&) { refused = true; }
            require(refused && !storage, "invalid fixture accepted or retained");
        };
        auto bad = m;
        bad.stream_raw = {};
        rejected(bad);
        bad = m;
        bad.raw_type = 14;
        rejected(bad);
        bad = m;
        ++bad.raw_row_bytes;
        rejected(bad);
        bad = m;
        bad.stream_raw = [&](size_t, size_t n, const mg::Mat::Consume& sink) { sink(direct.data(), n - 1); };
        rejected(bad);
        bad.stream_raw = [&](size_t, size_t n, const mg::Mat::Consume& sink) { sink(direct.data(), n + 1); };
        rejected(bad);
        bad.stream_raw = [&](size_t, size_t, const mg::Mat::Consume& sink) {
            sink(direct.data(), width);
            throw std::runtime_error("simulated interrupted read");
        };
        rejected(bad);
        bad.stream_raw = [&](size_t, size_t, const mg::Mat::Consume& sink) { sink(direct.data(), 0); };
        rejected(bad);
        bad.stream_raw = [&](size_t, size_t n, const mg::Mat::Consume& sink) { sink(nullptr, n); };
        rejected(bad);
        require(owner == mapped.get() && !std::memcmp(owner, direct.data(), need), "existing table changed");
        std::puts("PASS floors, mapped Q4_K byte rows, changing graph IDs and read rejection");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
