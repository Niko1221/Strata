// Compare the grouped short-window down projection to the original kernel on one GPU.
#include "ds4_iq.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace iq = strata::ds4::gguf::iq;

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void test_down(int type, int ff, cudaStream_t stream) {
    constexpr int D = 5120, picks = 6, max_rows = 7, entries = 8 * max_rows, guard = 16;
    constexpr size_t count = entries * D + 2 * guard, bytes = count * sizeof(float);
    std::vector<void*> allocations;
    auto upload = [&](const auto& data) {
        void* p = nullptr;
        const size_t size = data.size() * sizeof(data[0]);
        check(cudaMalloc(&p, size));
        // Keep uploads ordered with the nonblocking stream that consumes them.
        check(cudaMemcpyAsync(p, data.data(), size, cudaMemcpyHostToDevice, stream));
        allocations.push_back(p);
        return static_cast<decltype(data.data())>(p);
    };

    iq::Args a{};
    a.n_embd = D;
    a.n_ff = ff;
    a.td = type;
    a.tr[2] = 256;
    std::mt19937 rng(1481);
    const int block = iq::block_bytes(type);
    const size_t stride = a.tr[2] + iq::row_bytes(type, ff) * D;
    std::vector<uint8_t> weights(2 * picks * stride);
    for (auto& v : weights) v = uint8_t(rng());
    for (int g = 0; g < 2 * picks; ++g) {
        // Both formats start each block with an FP16 scale. Keep it finite.
        for (size_t i = a.tr[2] + 1; i < stride; i += block)
            weights[g * stride + i] = 0x20;
    }
    const auto* base = upload(weights);
    std::vector<int8_t> h(entries * ff);
    std::vector<float> scales(h.size() / 32);
    for (auto& v : h) v = int(rng() % 255) - 127;
    for (auto& v : scales) v = (1 + rng() % 8192) / 65536.0f;
    a.hq = upload(h);
    a.hd = upload(scales);
    float* output = nullptr;
    check(cudaMalloc(&output, bytes));
    a.part = output + guard;

    // Rows 1 and 7 also check the boundaries outside the short window.
    for (int rows = 1; rows <= max_rows; ++rows) {
        std::vector<unsigned long long> pointers;
        std::vector<int> starts{0}, ids;
        // Each pick changes experts after a different number of rows.
        // This exercises tails of 1, 2 and 3 plus full and repeated passes.
        for (int g = 0; g < 2 * picks; ++g) {
            const int pick = g % picks;
            for (int r = 0; r < rows; ++r) {
                if ((r <= pick) == (g < picks)) ids.push_back(8 * r + (pick + r) % picks);
            }
            if (int(ids.size()) == starts.back()) continue;
            starts.push_back(int(ids.size()));
            pointers.push_back(reinterpret_cast<unsigned long long>(base + g * stride));
        }
        a.grp_ptr = upload(pointers);
        a.grp_start = upload(starts);
        a.grp_ent = upload(ids);
        const int groups = int(pointers.size());
        const std::vector<int> group_count_host{groups};
        a.n_groups = upload(group_count_host);
        auto launch = [&] {
            if (!iq::down(a, picks * rows, rows, stream)) {
                std::fprintf(stderr, "down rejected type=%d ff=%d rows=%d\n", type, ff, rows);
                std::exit(1);
            }
            check(cudaGetLastError());
        };
        std::vector<float> expected(count), actual(count);
        auto read = [&](std::vector<float>& dst) {
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(dst.data(), output, bytes, cudaMemcpyDeviceToHost));
        };
        auto compare = [&](const char* stage) {
            read(actual);
            if (std::memcmp(expected.data(), actual.data(), bytes) != 0) {
                std::fprintf(stderr, "short down mismatch type=%d ff=%d rows=%d %s\n", type, ff, rows, stage);
                std::exit(1);
            }
        };
        a.short_down = false;
        check(cudaMemsetAsync(output, 0xff, bytes, stream));
        launch();
        read(expected);
        // A missing write leaves the NaN sentinel, even if both kernels skipped the same entry.
        for (int e : ids) for (int j = 0; j < D; ++j) {
            if (!std::isfinite(expected[guard + e * D + j])) {
                std::fprintf(stderr, "invalid reference type=%d ff=%d rows=%d entry=%d row=%d\n", type, ff, rows, e, j);
                std::exit(1);
            }
        }

        a.short_down = true;
        check(cudaMemsetAsync(output, 0xff, bytes, stream));
        launch();
        compare("eager");
        // A fallback that always dispatches the reference would also pass memcmp.
        auto capture = [&](bool enabled, cudaGraph_t& graph) {
            a.short_down = enabled;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch();
            check(cudaStreamEndCapture(stream, &graph));
            size_t n = 0;
            check(cudaGraphGetNodes(graph, nullptr, &n));
            if (n != 1) std::exit(1);
            cudaGraphNode_t node = nullptr;
            check(cudaGraphGetNodes(graph, &node, &n));
            cudaKernelNodeParams params{};
            check(cudaGraphKernelNodeGetParams(node, &params));
            return params.func;
        };
        cudaGraph_t graph = nullptr, reference = nullptr;
        void* original = capture(false, reference);
        void* candidate = capture(true, graph);
        const bool specialized = rows >= 2 && rows <= 6 && !(rows == 4 && ff > 1536);
        if ((original != candidate) != specialized) {
            std::fprintf(stderr, "wrong dispatch type=%d ff=%d rows=%d\n", type, ff, rows);
            std::exit(1);
        }
        check(cudaGraphDestroy(reference));
        cudaGraphExec_t exec = nullptr;
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(cudaMemsetAsync(output, 0xff, bytes, stream));
        check(cudaGraphLaunch(exec, stream));
        compare("graph");
        // A replay can have no GPU experts even though capture used a populated group list.
        if (rows == 6) {
            auto* group_count = const_cast<int*>(a.n_groups);
            check(cudaMemsetAsync(group_count, 0, sizeof(int), stream));
            check(cudaMemsetAsync(output, 0xff, bytes, stream));
            check(cudaGraphLaunch(exec, stream));
            read(actual);
            const auto* raw = reinterpret_cast<const unsigned char*>(actual.data());
            for (size_t i = 0; i < bytes; ++i) if (raw[i] != 0xff) {
                std::fprintf(stderr, "empty group wrote output at byte %zu\n", i);
                std::exit(1);
            }
            check(cudaMemcpyAsync(group_count, &groups, sizeof(int), cudaMemcpyHostToDevice, stream));
            check(cudaGraphLaunch(exec, stream));
            compare("restored groups");
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    check(cudaFree(output));
    for (void* p : allocations) check(cudaFree(p));
}
}  // namespace

int main() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && !devices))
        return 77;
    check(status);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int type : {iq::kIQ1_S, iq::kQ1_0})
        for (int ff = 256; ff <= 2304; ff += 256) test_down(type, ff, stream);
    check(cudaStreamDestroy(stream));
    std::puts("PASS grouped down: two formats, nine widths, 1-7 rows, eager and graph");
    return 0;
}
