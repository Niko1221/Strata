// Weight-free CUDA link probe for the Muse 6656-wide hidden state.
// Each reported time includes switching devices and waiting for completion.
#include <cuda_runtime.h>
#define STRATA_ENABLE_CUDA_PSEUDO_P2P 1
#include "strata/comm/win_pseudo_p2p_si.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <vector>

#define CHECK(call) do { const auto status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", #call, __LINE__, cudaGetErrorString(status)); \
    std::exit(1); } } while (0)

namespace {
using Clock = std::chrono::steady_clock;
constexpr int hidden = 6656, rows = 8;
constexpr size_t maximum = hidden * rows * sizeof(float);

void bench(int a, int b) {
    int peer = 0, native_atomics = 0;
    CHECK(cudaDeviceCanAccessPeer(&peer, a, b));
    CHECK(cudaDeviceGetP2PAttribute(&native_atomics, cudaDevP2PAttrNativeAtomicSupported, a, b));
    CHECK(cudaSetDevice(a));
    bool owned = false;
    if (peer) {
        const auto result = cudaDeviceEnablePeerAccess(b, 0);
        if (result == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else { CHECK(result); owned = true; }
    }
    std::printf("CUDA %d -> %d peer=%d native_atomics=%d\n", a, b, peer, native_atomics);

    float *src = nullptr, *dst = nullptr, *pinned = nullptr;
    cudaStream_t sa, sb;
    cudaEvent_t ready;
    CHECK(cudaMalloc(&src, maximum));
    CHECK(cudaHostAlloc(&pinned, maximum, cudaHostAllocPortable));
    CHECK(cudaStreamCreateWithFlags(&sa, cudaStreamNonBlocking));
    CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CHECK(cudaSetDevice(b));
    CHECK(cudaMalloc(&dst, maximum));
    CHECK(cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking));
    strata::comm::win_p2p_si::CudaPseudoP2PChannel channel(a,b,maximum,2);
    if (!channel.init()) std::exit(3);
    std::vector<float> input(hidden * rows), output(hidden * rows), pageable(hidden * rows);
    for (int count : {1, rows}) {
        const std::span<float> payload(input.data(), hidden * count);
        const auto bytes = payload.size_bytes();
        std::array<std::vector<double>, 5> times;
        for (int round = 0; round < 11; ++round) {
            for (int j = 0; j < 5; ++j) {
                int which = (round + j) % 5;
                for (size_t i = 0; i < payload.size(); ++i)
                    payload[i] = float(i * 17 + a * 33 + round * 41 + j + 1);
                CHECK(cudaSetDevice(a));
                CHECK(cudaMemcpy(src, payload.data(), bytes, cudaMemcpyHostToDevice));
                CHECK(cudaDeviceSynchronize());
                CHECK(cudaSetDevice(b));
                CHECK(cudaMemset(dst, 0, bytes));
                CHECK(cudaDeviceSynchronize());
                const auto start = Clock::now();
                for (int repeat = 0; repeat < 5; ++repeat) {
                    CHECK(cudaSetDevice(a));
                    if (which == 0 || which == 1) {
                        float* mid = which ? pinned : pageable.data();
                        CHECK(cudaMemcpy(mid, src, bytes, cudaMemcpyDeviceToHost));
                        CHECK(cudaSetDevice(b));
                        CHECK(cudaMemcpy(dst, mid, bytes, cudaMemcpyHostToDevice));
                        CHECK(cudaStreamSynchronize(nullptr));
                    } else if (which == 2) {
                        CHECK(cudaMemcpyAsync(pinned, src, bytes, cudaMemcpyDeviceToHost, sa));
                        CHECK(cudaEventRecord(ready, sa));
                        CHECK(cudaSetDevice(b));
                        CHECK(cudaStreamWaitEvent(sb, ready, 0));
                        CHECK(cudaMemcpyAsync(dst, pinned, bytes, cudaMemcpyHostToDevice, sb));
                        CHECK(cudaStreamSynchronize(sb));
                    } else if (which == 3) {
                        // A successful driver copy need not be a direct PCIe access.
                        CHECK(cudaMemcpyPeerAsync(dst, b, src, a, bytes, sa));
                        CHECK(cudaStreamSynchronize(sa));
                        CHECK(cudaSetDevice(b));
                    } else {
                        CHECK(channel.relay_async(dst,src,bytes,sa,sb));
                        CHECK(cudaSetDevice(b));
                        CHECK(cudaStreamSynchronize(sb));
                    }
                }
                const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 5.;
                CHECK(cudaMemcpy(output.data(), dst, bytes, cudaMemcpyDeviceToHost));
                if (!std::equal(payload.begin(), payload.end(), output.begin())) {
                    std::fprintf(stderr, "mismatch %d -> %d method %d\n", a, b, which);
                    std::exit(2);
                }
                if (round >= 2) times[which].push_back(us);
            }
        }
        for (auto& t : times) std::sort(t.begin(), t.end());
        std::printf("bytes=%zu pageable_us=%.3f pinned_us=%.3f event_us=%.3f runtime_copy_us=%.3f pseudo_us=%.3f\n",
                    bytes, times[0][4], times[1][4], times[2][4], times[3][4], times[4][4]);
    }
    // Cycle the two slots before waiting. Every destination must retain its own pattern.
    constexpr int k = 16;
    for (int i = 0; i < k; ++i) {
        CHECK(cudaSetDevice(a));
        CHECK(cudaMemsetAsync(src, i + 17, maximum / k, sa));
        CHECK(channel.relay_async(dst + i * hidden * rows / k, src, maximum / k, sa, sb));
        int current = -1;
        CHECK(cudaGetDevice(&current));
        if (current != a) std::exit(4);
    }
    CHECK(cudaSetDevice(b));
    CHECK(cudaStreamSynchronize(sb));
    CHECK(cudaMemcpy(output.data(), dst, maximum, cudaMemcpyDeviceToHost));
    const auto* raw = reinterpret_cast<const unsigned char*>(output.data());
    for (size_t i = 0; i < maximum; ++i)
        if (raw[i] != 17 + i / (maximum / k)) std::exit(5);
    if (channel.relay_async(dst,src,maximum + 1,sa,sb) != cudaErrorInvalidValue) std::exit(6);
    CHECK(cudaFree(dst));
    CHECK(cudaStreamDestroy(sb));
    CHECK(cudaSetDevice(a));
    CHECK(cudaEventDestroy(ready));
    CHECK(cudaStreamDestroy(sa));
    CHECK(cudaFreeHost(pinned));
    CHECK(cudaFree(src));
    if (owned) CHECK(cudaDeviceDisablePeerAccess(b));
}
}  // namespace

int main() {
    int n = 0, driver = 0, runtime = 0;
    CHECK(cudaGetDeviceCount(&n));
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    std::printf("build=%d driver_api=%d runtime=%d\n", CUDART_VERSION, driver, runtime);
    if (n < 2) return 77;
    for (int i : {0, 1}) {
        cudaDeviceProp p{};
        char id[32]{};
        CHECK(cudaGetDeviceProperties(&p, i));
        CHECK(cudaDeviceGetPCIBusId(id, sizeof id, i));
        std::printf("CUDA %d PCI %s %s sm_%d%d\n", i, id, p.name, p.major, p.minor);
    }
    bench(0, 1);
    bench(1, 0);
    std::puts("PASS");
}
