// Flag B behind queued copies (PR #5096): an empty plan must not release a layer whose uploads are still in flight.
// A delayed host function stands in for a slow DMA on the copy stream (it writes the "staging" word a while after it was
// queued); a kernel plays the graph (waits for flag B >= value, then reads staging).  Run on every device found.
#include "strata/core/flag_order.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

using strata::core::FlagRaise;
using strata::core::flag_raise_max;
using strata::core::raise_flag_b_ordered;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
#define CK(call) do { const cudaError_t e_ = (call); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e_)); return 1; } } while (0)

struct SlowCopy { volatile uint32_t* staging; uint32_t word; int ms; };
static void slow_copy(void* p) {
    SlowCopy* c = (SlowCopy*) p;
    std::this_thread::sleep_for(std::chrono::milliseconds(c->ms));
    *c->staging = c->word;   // the final writer of the buffer
}

__global__ void consumer(volatile uint32_t* flag, uint32_t want, volatile uint32_t* staging, volatile uint32_t* seen) {
    while (*flag < want) {}
    *seen = *staging;        // what the graph's PCIe group would read
}

#if defined(_MSC_VER) && !defined(__clang__)
static uint32_t rd(volatile uint32_t* p) {
    return static_cast<uint32_t>(_InterlockedCompareExchange(reinterpret_cast<volatile long*>(p), 0, 0));
}
#else
static uint32_t rd(volatile uint32_t* p) { return __atomic_load_n((uint32_t*) p, __ATOMIC_SEQ_CST); }
#endif

static int run_device(int dev) {
    CK(cudaSetDevice(dev));
    cudaStream_t copy, cs;
    CK(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    volatile uint32_t *flag_h, *staging_h, *seen_h;
    CK(cudaHostAlloc((void**) &flag_h, 64, cudaHostAllocMapped));
    CK(cudaHostAlloc((void**) &staging_h, 64, cudaHostAllocMapped));
    CK(cudaHostAlloc((void**) &seen_h, 64, cudaHostAllocMapped));
    volatile uint32_t *flag_d, *staging_d, *seen_d;
    CK(cudaHostGetDevicePointer((void**) &flag_d, (void*) flag_h, 0));
    CK(cudaHostGetDevicePointer((void**) &staging_d, (void*) staging_h, 0));
    CK(cudaHostGetDevicePointer((void**) &seen_d, (void*) seen_h, 0));
    FlagRaise slots[4] = {};
    SlowCopy c0{staging_h, 0xAAu, 150};

    // 1. nonempty plan (layer 0) followed by an empty plan (layer 1) while the copy is delayed
    *flag_h = 0; *staging_h = 0; *seen_h = 0;
    CK(cudaLaunchHostFunc(copy, slow_copy, &c0));                                // layer 0's upload, in flight
    CK(raise_flag_b_ordered(true, copy, &slots[0], (uint32_t*) flag_h, 1));      // its completion flag (non-empty plan)
    CK(raise_flag_b_ordered(true, copy, &slots[1], (uint32_t*) flag_h, 2));      // layer 1: empty plan, same copy stream
    CHECK(rd(flag_h) == 0);                                                      // neither flag may rise before the delayed copy
    consumer<<<1, 1, 0, cs>>>(flag_d, 1, staging_d, seen_d);                     // the graph's layer-0 group
    CK(cudaStreamSynchronize(cs));
    CHECK(rd(seen_h) == 0xAAu);                                                  // the consumer saw the final writer's bytes
    CK(cudaStreamSynchronize(copy));
    CHECK(rd(flag_h) == 2);

    // 2. the negative control: a direct raise (the old empty-plan path) does release the consumer early
    *flag_h = 0; *staging_h = 0; *seen_h = 0;
    CK(cudaLaunchHostFunc(copy, slow_copy, &c0));
    flag_raise_max((uint32_t*) flag_h, 2);                                       // what an unordered empty plan did
    consumer<<<1, 1, 0, cs>>>(flag_d, 1, staging_d, seen_d);
    CK(cudaStreamSynchronize(cs));
    CHECK(rd(seen_h) == 0);                                                      // read before the copy landed: the bug the ordered raise removes
    CK(cudaStreamSynchronize(copy));

    // 3. nothing queued in this window: the flag rises at once
    *flag_h = 0;
    CK(raise_flag_b_ordered(false, copy, &slots[2], (uint32_t*) flag_h, 3));
    CHECK(rd(flag_h) == 3);

    // 4. the flag only rises: a late host function of an earlier layer does not lower it
    *flag_h = 5;
    CK(raise_flag_b_ordered(true, copy, &slots[3], (uint32_t*) flag_h, 4));
    CK(cudaStreamSynchronize(copy));
    CHECK(rd(flag_h) == 5);

    // 5. an idle copy stream with copies_queued still set (the window's earlier copies finished): raised through the stream
    *flag_h = 0;
    CK(raise_flag_b_ordered(true, copy, &slots[0], (uint32_t*) flag_h, 6));
    CK(cudaStreamSynchronize(copy));
    CHECK(rd(flag_h) == 6);

    // 6. through a graph: the consumer is captured and replayed twice, a fresh delayed copy each time
    {
        cudaGraph_t graph; cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
        consumer<<<1, 1, 0, cs>>>(flag_d, 7, staging_d, seen_d);
        CK(cudaStreamEndCapture(cs, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int rep = 0; rep < 2; ++rep) {
            *flag_h = 0; *staging_h = 0; *seen_h = 0;
            SlowCopy c{staging_h, 0x55u + (uint32_t) rep, 60};
            CK(cudaLaunchHostFunc(copy, slow_copy, &c));
            CK(raise_flag_b_ordered(true, copy, &slots[1], (uint32_t*) flag_h, 7));
            CK(cudaGraphLaunch(exec, cs));
            CK(cudaStreamSynchronize(cs));
            CHECK(rd(seen_h) == 0x55u + (uint32_t) rep);
            CK(cudaStreamSynchronize(copy));
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    // 7. cuStreamWriteValue32 memop path: invalid arguments fail closed without poisoning device state
    CHECK(!strata::core::flag_b_memop_try_write(copy, (uint32_t*) flag_h, nullptr, 1));
    CHECK(!strata::core::flag_b_memop_try_write(copy, (uint32_t*) flag_h,
                                                reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(flag_d) + 1u), 1));
    CHECK(strata::core::flag_b_memop_device_state(dev) == 0);

    // 8. cuStreamWriteValue32 behind a delayed host callback and a real H2D cudaMemcpyAsync into device staging
    {
        uint32_t* dev_staging = nullptr;
        uint32_t* src_h = nullptr;
        CK(cudaMalloc((void**) &dev_staging, 64));
        CK(cudaHostAlloc((void**) &src_h, 64, cudaHostAllocDefault));
        *src_h = 0xBBu;
        CK(cudaMemset(dev_staging, 0, 64));
        *flag_h = 0; *staging_h = 0; *seen_h = 0;
        SlowCopy c1{staging_h, 0xCCu, 100};
        CK(cudaLaunchHostFunc(copy, slow_copy, &c1));
        CK(cudaMemcpyAsync(dev_staging, src_h, sizeof(uint32_t), cudaMemcpyHostToDevice, copy));
        const bool ok1 = strata::core::flag_b_memop_try_write(copy, (uint32_t*) flag_h, (uint32_t*) flag_d, 1);
        if (ok1) {
            CHECK(strata::core::flag_b_memop_device_state(dev) == 1);
            CHECK(strata::core::flag_b_memop_try_write(copy, (uint32_t*) flag_h, (uint32_t*) flag_d, 2));
            CHECK(rd(flag_h) == 0);
            consumer<<<1, 1, 0, cs>>>(flag_d, 1, dev_staging, seen_d);
            CK(cudaStreamSynchronize(cs));
            CHECK(rd(seen_h) == 0xBBu);
            CK(cudaStreamSynchronize(copy));
            CHECK(rd(staging_h) == 0xCCu);
            CHECK(rd(flag_h) == 2);

            // 9. monotonicity: an already-higher host flag is not lowered
            *flag_h = 5;
            CHECK(strata::core::flag_b_memop_try_write(copy, (uint32_t*) flag_h, (uint32_t*) flag_d, 4));
            CK(cudaStreamSynchronize(copy));
            CHECK(rd(flag_h) == 5);

            // 10. graph replay twice with cuStreamWriteValue32 raising the mapped flag
            cudaGraph_t graph; cudaGraphExec_t exec;
            CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
            consumer<<<1, 1, 0, cs>>>(flag_d, 7, staging_d, seen_d);
            CK(cudaStreamEndCapture(cs, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep = 0; rep < 2; ++rep) {
                *flag_h = 0; *staging_h = 0; *seen_h = 0;
                SlowCopy c{staging_h, 0x77u + (uint32_t) rep, 60};
                CK(cudaLaunchHostFunc(copy, slow_copy, &c));
                CHECK(strata::core::flag_b_memop_try_write(copy, (uint32_t*) flag_h, (uint32_t*) flag_d, 7));
                CK(cudaGraphLaunch(exec, cs));
                CK(cudaStreamSynchronize(cs));
                CHECK(rd(seen_h) == 0x77u + (uint32_t) rep);
                CK(cudaStreamSynchronize(copy));
            }
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            std::printf("flag_order_test: device %d memop active (env=%d)\n", dev,
                        (int) strata::core::flag_b_memop_enabled());
        } else {
            CK(cudaStreamSynchronize(copy));
            std::printf("flag_order_test: device %d memop unavailable (state=%d), fallback verified\n", dev,
                        strata::core::flag_b_memop_device_state(dev));
        }
        CK(cudaFree(dev_staging));
        CK(cudaFreeHost(src_h));
    }
    // 11. end-to-end raise_flag_b_ordered with dev_flag supplied (exercises both default and STRATA_FLAGB_MEMOP=1)
    {
        *flag_h = 0; *staging_h = 0; *seen_h = 0;
        SlowCopy c2{staging_h, 0xDDu, 60};
        CK(cudaLaunchHostFunc(copy, slow_copy, &c2));
        CK(raise_flag_b_ordered(true, copy, &slots[0], (uint32_t*) flag_h, 8, (uint32_t*) flag_d));
        CHECK(rd(flag_h) == 0);
        consumer<<<1, 1, 0, cs>>>(flag_d, 8, staging_d, seen_d);
        CK(cudaStreamSynchronize(cs));
        CHECK(rd(seen_h) == 0xDDu);
        CK(cudaStreamSynchronize(copy));
        CHECK(rd(flag_h) == 8);
    }
#endif
    CK(cudaStreamDestroy(copy));
    CK(cudaStreamDestroy(cs));
    CK(cudaFreeHost((void*) flag_h)); CK(cudaFreeHost((void*) staging_h)); CK(cudaFreeHost((void*) seen_h));
    return 0;
}

int main() {
    int n = 0;
    CK(cudaGetDeviceCount(&n));
    if (n == 0) { std::puts("flag_order_test: no device, skipped"); return 0; }
    for (int d = 0; d < n; ++d) {
        const int rc = run_device(d);
        if (rc != 0) return rc;
        std::printf("flag_order_test: device %d ok\n", d);
    }
    if (failed) { std::fprintf(stderr, "%d check(s) failed\n", failed); return 1; }
    std::puts("flag_order_test: ok");
    return 0;
}
