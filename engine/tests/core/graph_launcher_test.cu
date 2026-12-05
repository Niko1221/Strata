// #5042: GraphLauncher (include/strata/core/host_graph_launch.hpp), the verifier's window launcher.  A graph that waits
// on a CPU doorbell, followed by more nodes than the hardware queue holds, must launch without blocking the thread
// that serves the doorbell; follow-up stream work (then) must run behind the whole graph; the persistent worker is
// reused across launches; a launcher destroyed with a launch pending releases the GPU's wait first.
// --inline: the negative control - the same launches inline, which (on HIP with the small queue below) block behind
// the doorbell until the watchdog raises it, and the test fails.
#include "strata/core/host_graph_launch.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#if defined(__HIP_PLATFORM_AMD__)   // (names the engine's hip_compat header does not map)
#ifndef cudaStreamCaptureModeGlobal
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#endif
#endif

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
static void gpu(cudaError_t e) { check(e == cudaSuccess, cudaGetErrorString(e)); }
__global__ void wait_for_cpu(volatile unsigned* flag, unsigned want) {
    while (*flag < want) { }
}
__global__ void tick(unsigned* value) { ++*value; }
__global__ void snapshot(const unsigned* value, unsigned* out) { *out = *value; }

int main(int argc, char** argv) {
    const bool threaded = !(argc > 1 && std::strcmp(argv[1], "--inline") == 0);
#if defined(__HIP_PLATFORM_AMD__)
    // a hardware queue smaller than the graph, as on Windows (verify windows of ~2,000 nodes blocked hipGraphLaunch)
    setenv("ROC_AQL_QUEUE_SIZE", "1024", 0);
#endif
    constexpr int kTicks = 4096;
    cudaStream_t stream;
    gpu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned *host, *flag, *value, *snap;
    gpu(cudaHostAlloc(&host, sizeof(unsigned), cudaHostAllocMapped));
    gpu(cudaHostGetDevicePointer((void**) &flag, host, 0));
    gpu(cudaMalloc(&value, sizeof(unsigned)));
    gpu(cudaMalloc(&snap, sizeof(unsigned)));
    gpu(cudaMemset(value, 0, sizeof(unsigned)));
    *(volatile unsigned*) host = 0;
    // one graph per doorbell value, so each launch waits for its own ring
    constexpr int kLaunches = 3;
    cudaGraph_t graph[kLaunches + 1];
    cudaGraphExec_t exec[kLaunches + 1];
    for (int k = 0; k <= kLaunches; ++k) {
        gpu(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        wait_for_cpu<<<1, 1, 0, stream>>>(flag, (unsigned) k + 1);
        for (int i = 0; i < kTicks; ++i) tick<<<1, 1, 0, stream>>>(value);
        gpu(cudaStreamEndCapture(stream, &graph[k]));
        gpu(cudaGraphInstantiate(&exec[k], graph[k], nullptr, nullptr, 0));
    }
    std::atomic<bool> done{false}, timed_out{false};
    std::thread watchdog([&] {
        const auto start = std::chrono::steady_clock::now();
        while (!done && std::chrono::steady_clock::now() - start < std::chrono::seconds(8))
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!done) { timed_out = true; *(volatile unsigned*) host = 1000; }
    });
    {
        strata::core::GraphLauncher launcher([&] { *(volatile unsigned*) host = 1000; });
        for (int k = 0; k < kLaunches; ++k) {   // the same worker serves every launch
            gpu(launcher.launch(exec[k], nullptr, stream, 0, threaded));
            check(launcher.status() == cudaSuccess, "launch status");
            // the doorbell is not rung yet: the graph cannot have finished
            check(launcher.query() == cudaErrorNotReady || (launcher.query() == cudaSuccess &&
                  cudaStreamQuery(stream) == cudaErrorNotReady), "graph waits for CPU service");
            // a stream operation issued while the launch may be pending runs behind the graph, not ahead of it
            gpu(launcher.then([&] { snapshot<<<1, 1, 0, stream>>>(value, snap); return cudaGetLastError(); }));
            if (*(volatile unsigned*) host < (unsigned) k + 1) *(volatile unsigned*) host = (unsigned) k + 1;   // serve the doorbell (never lower a watchdog release)
            gpu(launcher.finish());
            gpu(cudaStreamSynchronize(stream));
            unsigned count = 0, seen = 0;
            gpu(cudaMemcpy(&count, value, sizeof(unsigned), cudaMemcpyDeviceToHost));
            gpu(cudaMemcpy(&seen, snap, sizeof(unsigned), cudaMemcpyDeviceToHost));
            check(count == (unsigned) (k + 1) * kTicks, "all graph nodes executed");
            check(seen == count, "then() ran behind the whole graph");
        }
        if (threaded) {
            // destroyed with a launch pending (an early service failure): the wait is released, the graph drains
            gpu(launcher.launch(exec[kLaunches], nullptr, stream, 0, true));
        }
    }
    done = true;
    watchdog.join();
    check(!timed_out, "CPU service proceeds without launch deadlock");
    if (threaded) {
        gpu(cudaStreamSynchronize(stream));
        unsigned count = 0;
        gpu(cudaMemcpy(&count, value, sizeof(unsigned), cudaMemcpyDeviceToHost));
        check(count == (unsigned) (kLaunches + 1) * kTicks, "a pending launch is released and drains on destruction");
        // a launch error on the worker (an invalid device) comes back from finish()
        strata::core::GraphLauncher bad([] {});
        gpu(bad.launch(exec[0], nullptr, stream, -1, true));
        check(bad.finish() != cudaSuccess, "launch-thread device error propagated");
        (void) cudaGetLastError();
    }
    for (int k = 0; k <= kLaunches; ++k) {
        gpu(cudaGraphExecDestroy(exec[k]));
        gpu(cudaGraphDestroy(graph[k]));
    }
    gpu(cudaFree(value));
    gpu(cudaFree(snap));
    gpu(cudaFreeHost(host));
    gpu(cudaStreamDestroy(stream));
    std::puts("PASS: GraphLauncher launches, CPU doorbell service, follow-ups and cleanup");
}
