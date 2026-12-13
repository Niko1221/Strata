// The device seam of the Hy4-Flash GGUF engine (own/device.hpp, own/host_alloc.hpp): DeviceGuard, DeviceBudget, Portable host memory,
// per-device side streams and per-device attribute caches. Needs two GPUs; with fewer it exits 77 (ctest: skipped).
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "own/device.hpp"
#include "own/host_alloc.hpp"

namespace own = strata::hy4_flash::own;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__);           \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

static int current() {
    int d = -1;
    cudaGetDevice(&d);
    return d;
}

__global__ void write_k(volatile unsigned* p, unsigned n, unsigned tag) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = tag + i;
}
__global__ void copy_k(const volatile unsigned* p, unsigned* out, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = p[i];
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) {
        std::printf("device_guard_test: needs two GPUs (found %d), skipping\n", n);
        return 77;
    }
    std::printf("device_guard_test: %d devices\n", n);
    CK(cudaSetDevice(0));

    std::printf("[1] DeviceGuard\n");
    {
        check(current() == 0, "starts on device 0");
        {
            own::DeviceGuard g(1);
            check(current() == 1 && g.switched(), "guard(1) makes device 1 current");
            {
                own::DeviceGuard inner(1);
                check(current() == 1 && !inner.switched(), "a nested guard on the same device changes nothing");
            }
            check(current() == 1, "the inner guard leaves device 1 current");
            own::DeviceGuard none(-1);
            check(current() == 1 && !none.switched(), "guard(-1) leaves the device alone");
        }
        check(current() == 0, "the outer guard puts device 0 back");
        {
            own::DeviceGuard same(0);
            check(!same.switched(), "guard on the current device does not switch");
        }
        check(own::engine_device() == 0, "engine_device() is the current device when none was selected");
        own::set_selected_device(1);
        check(own::engine_device() == 1 && current() == 0, "engine_device() is the selected device (and nothing was switched)");
        std::size_t f = 0, t = 0;
        check(own::mem_info(&f, &t) == cudaSuccess && current() == 0, "mem_info answers for the selected device and restores the current one");
        own::set_selected_device(-1);
        check(own::device_sync() == cudaSuccess && current() == 0, "device_sync() on the engine's device restores the current device");
    }

    std::printf("[2] DeviceBudget per device\n");
    {
        const std::size_t reserve = own::peer_reserve_bytes(64);
        check(reserve == (std::size_t(128) << 20) && own::peer_reserve_bytes(600) == (std::size_t(600) << 20), "peer reserve = max(reserve_mib, 128) MiB");
        own::DeviceBudget b0 = own::device_budget(0, std::size_t(600) << 20), b1 = own::device_budget(1, reserve);
        check(current() == 0, "device_budget restores the current device");
        cudaDeviceProp p0{}, p1{};
        cudaGetDeviceProperties(&p0, 0);
        cudaGetDeviceProperties(&p1, 1);
        std::printf("    dev0 %s free %zu / total %zu MiB, dev1 %s free %zu / total %zu MiB\n", p0.name, b0.free_b >> 20, b0.total_b >> 20, p1.name, b1.free_b >> 20,
                    b1.total_b >> 20);
        check(b0.device == 0 && b1.device == 1 && b0.total_b > 0 && b1.total_b > 0 && b0.free_b > 0 && b1.free_b > 0, "both devices report free and total");
        check(b0.total_b <= p0.totalGlobalMem + (1 << 20) && b1.total_b <= p1.totalGlobalMem + (1 << 20), "totals match each device's own memory");
        check(b0.usable() == b0.free_b - b0.reserve_b && b1.usable() == b1.free_b - b1.reserve_b, "usable() = free - reserve");
        own::DeviceBudget tiny;
        tiny.free_b = 10;
        tiny.reserve_b = 20;
        check(tiny.usable() == 0, "usable() never underflows");
        // an allocation on device 1 moves device 1's free memory, not device 0's
        void* big = nullptr;
        {
            own::DeviceGuard g(1);
            CK(cudaMalloc(&big, std::size_t(256) << 20));
            CK(cudaMemset(big, 1, std::size_t(256) << 20));
        }
        own::DeviceBudget a0 = own::device_budget(0, 0), a1 = own::device_budget(1, 0);
        const long d1 = (long) (b1.free_b >> 20) - (long) (a1.free_b >> 20), d0 = (long) (b0.free_b >> 20) - (long) (a0.free_b >> 20);
        std::printf("    after 256 MiB on device 1: device 1 free changed by %ld MiB, device 0 by %ld MiB\n", d1, d0);
        check(d1 >= 200 && d0 < 64 && d0 > -64, "a 256 MiB allocation on device 1 shows up in device 1's numbers only");
        {
            own::DeviceGuard g(1);
            cudaFree(big);
        }
    }

    std::printf("[3] host_alloc_flags and Portable pinned memory\n");
    {
        check(!own::peer_portable() && own::host_alloc_flags(cudaHostAllocMapped) == cudaHostAllocMapped &&
                  own::host_alloc_flags(cudaHostAllocDefault) == cudaHostAllocDefault && own::host_register_flags(cudaHostRegisterMapped) == cudaHostRegisterMapped,
              "default: the flags are exactly the engine's old ones");
        own::set_peer_portable(true);
        check((own::host_alloc_flags(cudaHostAllocMapped) & cudaHostAllocPortable) && (own::host_alloc_flags(cudaHostAllocMapped) & cudaHostAllocMapped) &&
                  (own::host_register_flags(cudaHostRegisterMapped) & cudaHostRegisterPortable),
              "with the peer flag on: Portable is added, the base flags stay");
        const unsigned count = 4096;
        unsigned* host = nullptr;
        CK(cudaHostAlloc(reinterpret_cast<void**>(&host), count * 4, own::host_alloc_flags(cudaHostAllocMapped)));
        unsigned* dp[2] = {nullptr, nullptr};
        bool mapped = true;
        for (int d = 0; d < 2; ++d) {
            own::DeviceGuard g(d);
            mapped = mapped && cudaHostGetDevicePointer(reinterpret_cast<void**>(&dp[d]), host, 0) == cudaSuccess;
        }
        check(mapped && dp[0] != nullptr && dp[1] != nullptr, "cudaHostGetDevicePointer works on both devices");
        {
            own::DeviceGuard g(0);
            write_k<<<8, 256>>>(dp[0], count, 5000);
            CK(cudaDeviceSynchronize());
        }
        std::vector<unsigned> back(count, 0);
        {
            own::DeviceGuard g(1);
            unsigned* out = nullptr;
            CK(cudaMalloc(reinterpret_cast<void**>(&out), count * 4));
            copy_k<<<8, 256>>>(dp[1], out, count);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(back.data(), out, count * 4, cudaMemcpyDeviceToHost));
            cudaFree(out);
        }
        bool same = true;
        for (unsigned i = 0; i < count; ++i) same = same && back[i] == 5000 + i;
        check(same, "written by a kernel on device 0, read by a kernel on device 1");
        {
            own::DeviceGuard g(1);
            write_k<<<8, 256>>>(dp[1], count, 9000);
            CK(cudaDeviceSynchronize());
        }
        bool host_sees = true;
        for (unsigned i = 0; i < count; ++i) host_sees = host_sees && host[i] == 9000 + i;
        check(host_sees, "written by device 1, seen by the host");
        cudaFreeHost(host);
        // a pinned (non mapped) Portable buffer is a legal source for async copies on both devices
        void* pin = nullptr;
        CK(cudaHostAlloc(&pin, 1 << 20, own::host_alloc_flags(cudaHostAllocDefault)));
        bool copies = true;
        for (int d = 0; d < 2; ++d) {
            own::DeviceGuard g(d);
            void* dev = nullptr;
            CK(cudaMalloc(&dev, 1 << 20));
            cudaStream_t s;
            CK(cudaStreamCreate(&s));
            copies = copies && cudaMemcpyAsync(dev, pin, 1 << 20, cudaMemcpyHostToDevice, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
            cudaStreamDestroy(s);
            cudaFree(dev);
        }
        check(copies, "a Portable pinned buffer is the source of an async H2D copy on each device");
        cudaFreeHost(pin);
        own::set_peer_portable(false);
        check(!own::peer_portable(), "the flag switches off again");
    }

    std::printf("[4] per-device side streams and attribute caches\n");
    {
        cudaStream_t s0 = nullptr, s1 = nullptr, s0b = nullptr;
        s0 = own::device_side_stream();
        {
            own::DeviceGuard g(1);
            s1 = own::device_side_stream();
        }
        s0b = own::device_side_stream();
        check(s0 != nullptr && s1 != nullptr && s0 != s1, "the side stream of device 1 is not the one of device 0");
        check(s0 == s0b && current() == 0, "asking again on device 0 gives device 0's stream, and the current device is back");
        bool launches = true;
        for (int d = 0; d < 2; ++d) {
            own::DeviceGuard g(d);
            cudaStream_t s = own::device_side_stream();
            unsigned* buf = nullptr;
            CK(cudaMalloc(reinterpret_cast<void**>(&buf), 1024 * 4));
            write_k<<<4, 256, 0, s>>>(buf, 1024, 1);
            launches = launches && cudaStreamSynchronize(s) == cudaSuccess && cudaGetLastError() == cudaSuccess;
            cudaFree(buf);
        }
        check(launches, "a kernel launches on each device's side stream while that device is current");
        for (int d = 0; d < 2; ++d) {
            own::DeviceGuard g(d);
            int sms = 0, major = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d);
            check(own::sm_count() == sms && own::compute_major() == major, std::string("sm_count() / compute_major() answer for device ") + std::to_string(d));
        }
        check(current() == 0, "still on device 0");
    }

    std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "all ok", g_fail);
    return g_fail ? 1 : 0;
}
