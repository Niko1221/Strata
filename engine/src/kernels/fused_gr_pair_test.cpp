// Compare paired KVarN reads with the same per-slot Q8_0 reads used at isolation.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/kv_ext.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace strata::kernels;
constexpr int N = 2048, HC = 4, D = N * HC, LR = 256, Rows = 8;
constexpr int Bytes = N / 32 * 36;
struct alignas(16) Row {
    float residual[D], previous[N], injection[HC], lo[LR], rs[HC], out[HC], mixed[N];
    uint8_t q8[Bytes], guard[64];
};
struct Buffers {
    Row row[Rows + 2];
    unsigned counters[N / 32];
    uint8_t guard[64];
    float scratch[(Rows + 2) * D];
};
struct Weights {
    float norm[D];
    uint8_t down[D * LR / 32 * 34], up[D * LR / 32 * 34], inject[D * HC / 32 * 34];
};

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_pair_test: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}
void require(bool valid, const char* what) {
    if (!valid) {
        std::fprintf(stderr, "fused_gr_pair_test: %s\n", what);
        std::exit(1);
    }
}
void compare(const Buffers& expected, const Buffers& actual, int left, int right) {
    const auto* x = reinterpret_cast<const uint8_t*>(&expected);
    const auto* y = reinterpret_cast<const uint8_t*>(&actual);
    for (size_t i = 0; i < sizeof(Buffers); ++i) if (x[i] != y[i]) {
        std::fprintf(stderr, "%d+%d: byte %zu expected %02x got %02x\n", left, right, i, x[i], y[i]);
        std::exit(1);
    }
}
} // namespace

int main() {
    int major = 0;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    if (major < 8) return 77;
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Weights* w = nullptr;
    Buffers* b = nullptr;
    check(cudaMalloc(&w, sizeof(Weights)));
    check(cudaMalloc(&b, sizeof(Buffers)));
    std::mt19937 gen(923);
    auto fill = [&](auto& values) {
        for (auto& x : values) x = float(int(gen() % 2001) - 1000) / 1024.0f;
    };
    auto weights = [&](auto& bytes) {
        for (size_t i = 0; i < sizeof(bytes); i += 34) {
            bytes[i] = uint8_t(gen());
            bytes[i + 1] = 0x18;
            for (int j = 2; j < 34; ++j) bytes[i + j] = uint8_t(gen());
        }
    };
    static Weights host;
    fill(host.norm);
    weights(host.down);
    weights(host.up);
    weights(host.inject);
    check(cudaMemcpy(w, &host, sizeof(host), cudaMemcpyHostToDevice));
    KvExtPolicy policy{};
    policy.format = KvExtFormat::Kvarn4;
    const auto read_kv = fused_gr_reader_for_kv(policy);
    KvExtPolicy overlay{};
    overlay.format = KvExtFormat::Int8;
    overlay.has_tail = true;
    overlay.tail_tokens = 128;
    require(fused_gr_reader_for_kv(overlay) == fused_gr_read_multi, "standard tail changed the read");
    require(read_kv != fused_gr_read_multi, "KVarN requires stable RMS");
    static Buffers input, expected, actual;
    for (int left = 1; left <= 4; ++left) for (int right = 1; right <= 4; ++right) {
        for (int apply = 0; apply <= 1; ++apply) {
            FusedGrArgs a[Rows]{};
            const int count = left + right;
            std::memset(&input, 0xff, sizeof(input));
            std::memset(input.counters, 0, sizeof(input.counters));
            for (int i = 0; i < count; ++i) {
                auto& src = input.row[1 + i];
                fill(src.residual);
                fill(src.previous);
                fill(src.injection);
                auto& row = b->row[1 + i];
                auto& x = a[i];
                x.R = x.R_out = row.residual;
                x.apply = apply != 0;
                x.bo_prev = row.previous;
                x.inj_prev = row.injection;
                x.w_norm = w->norm;
                x.q8_down = w->down;
                x.q8_up = w->up;
                x.q8_inject = w->inject;
                x.inject_out = row.out;
                x.lo = row.lo;
                x.rs = row.rs;
                x.mixed = row.mixed;
                x.q8_mixed = row.q8;
                x.q8_cnt = b->counters;
            }
            auto* scratch = b->scratch + D;
            auto reset = [&] { check(cudaMemcpyAsync(b, &input, sizeof(input), cudaMemcpyHostToDevice, stream)); };
            auto read = [&](Buffers& dst) {
                check(cudaMemcpyAsync(&dst, b, sizeof(dst), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
            };
            auto isolated = [&] {
                require(read_kv(a, left, scratch, stream, nullptr, 0), "first read missing q8");
                require(read_kv(a + left, right, scratch + left * D, stream, nullptr, 0), "second read missing q8");
            };
            reset();
            isolated();
            read(expected);
            reset();
            // The same input row must reproduce its isolated T=1 RMS and output
            // at any speculative width, even when the two runs cannot pair.
            for (int i = 0; i < count; ++i)
                require(read_kv(a + i, 1, scratch + i * D, stream, nullptr, 0), "single read missing q8");
            read(actual);
            constexpr int chunks = D / 1024;
            constexpr int partials = chunks * (LR + HC);
            for (int i = 0; i < count; ++i) {
                const int start = i < left ? 0 : left;
                const int width = i < left ? left : right;
                const float* single = actual.scratch + (i + 1) * D;
                const float* multi = expected.scratch + (start + 1) * D;
                require(!std::memcmp(single, multi + (i - start) * partials, partials * sizeof(float)), "down partials changed with width");
                require(!std::memcmp(single + partials, multi + width * partials + (i - start) * chunks,
                                     chunks * sizeof(float)), "squares changed with width");
                require(!std::memcmp(&actual.row[i + 1], &expected.row[i + 1], sizeof(Row)), "HC output changed with width");
            }
            reset();
            const bool paired = fused_gr_read_pair(policy, a, left, right, scratch, stream);
            require(paired == (left == right), "unexpected dispatch");
            if (!paired) {
                read(actual);
                compare(input, actual, left, right);
                isolated();
            }
            read(actual);
            compare(expected, actual, left, right);
            for (unsigned v : actual.counters) require(v == 0, "counter leak");
            for (const auto& row : actual.row)
                for (uint8_t v : row.guard) require(v == 0xff, "row guard");
            for (uint8_t v : actual.guard) require(v == 0xff, "counter guard");
            require(!std::memcmp(actual.scratch, input.scratch, D * sizeof(float)), "scratch underflow");
            require(!std::memcmp(actual.scratch + (count + 1) * D, input.scratch + (count + 1) * D,
                                 (Rows + 1 - count) * D * sizeof(float)), "scratch overflow");
            if (!paired) continue;
            // A nonzero standard tail uses the same paired math as before.
            reset();
            require(fused_gr_read_multi(a, left, scratch, stream), "standard first read");
            require(fused_gr_read_multi(a + left, right, scratch + left * D, stream), "standard second read");
            read(expected);
            reset();
            require(fused_gr_read_pair(overlay, a, left, right, scratch, stream), "standard pair declined");
            read(actual);
            compare(expected, actual, left, right);
            // Reuse the same captured nodes and counters. Each in-place update feeds the next replay.
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            require(fused_gr_read_pair(policy, a, left, right, scratch, stream), "capture declined");
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&exec, graph, 0ULL));
            reset();
            for (int rep = 0; rep < 8; ++rep) isolated();
            read(expected);
            reset();
            for (int rep = 0; rep < 8; ++rep) check(cudaGraphLaunch(exec, stream));
            read(actual);
            compare(expected, actual, left, right);
            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(graph));
        }
    }
    check(cudaFree(b));
    check(cudaFree(w));
    check(cudaStreamDestroy(stream));
    std::puts("fused_gr_pair_test: 32 layouts passed including unequal fallback and repeated graph replay");
}
