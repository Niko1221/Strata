// engine/tests/comm/win_pseudo_p2p_si_test.cpp
//
// Unit tests + optional live CUDA 2-GPU hardware test (--cuda) for
// strata/comm/win_pseudo_p2p_si.hpp.

#include "strata/comm/win_pseudo_p2p_si.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace strata::comm::win_p2p_si;

struct MockP2PBackend {
    std::vector<std::vector<uint8_t>> staging;
    size_t d2h_count = 0;
    size_t h2d_count = 0;
    size_t waits_on_src = 0;
    size_t waits_on_dst = 0;
    bool finalized = false;

    explicit MockP2PBackend(size_t ring_depth, size_t chunk_bytes)
        : staging(ring_depth, std::vector<uint8_t>(chunk_bytes, 0)) {}

    bool copy_same_device(int, void* dst, const void* src, size_t bytes) {
        std::memcpy(dst, src, bytes);
        return true;
    }
    bool copy_native_p2p(int, void* dst, int, const void* src, size_t bytes) {
        std::memcpy(dst, src, bytes);
        return true;
    }
    bool wait_h2d_on_src(int, size_t) {
        ++waits_on_src;
        return true;
    }
    bool enqueue_d2h(int, size_t slot, const uint8_t* src, size_t len) {
        std::memcpy(staging[slot].data(), src, len);
        ++d2h_count;
        return true;
    }
    bool record_d2h_done(int, size_t) { return true; }
    bool wait_d2h_on_dst(int, size_t) {
        ++waits_on_dst;
        return true;
    }
    bool enqueue_h2d(int, size_t slot, uint8_t* dst, size_t len) {
        std::memcpy(dst, staging[slot].data(), len);
        ++h2d_count;
        return true;
    }
    bool record_h2d_done(int, size_t) { return true; }
    bool finalize_dst(int) {
        finalized = true;
        return true;
    }
};

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

int test_transfer_planning() {
    const auto same = plan_transfer(0, 0, 4096, false);
    CHECK(same.mode == TransferMode::SameDevice);

    const auto small = plan_transfer(0, 1, 32768, false);
    CHECK(small.mode == TransferMode::SingleShotPinned);
    CHECK(small.num_chunks == 1);

    const auto big = plan_transfer(0, 1, 9u << 20, false, 2u << 20, 2);
    CHECK(big.mode == TransferMode::PipelinedHostRing);
    CHECK(big.num_chunks == 5);
    CHECK(big.ring_depth == 2);

    const auto hw = plan_transfer(0, 1, 9u << 20, true);
    CHECK(hw.mode == TransferMode::NativeHardwareP2P);
    return 0;
}

int test_pipelined_roundtrip_bit_exact() {
    const size_t total = (5u << 20) + 12345u;
    const size_t chunk = 1u << 20;
    std::vector<uint8_t> src(total);
    std::vector<uint8_t> dst(total, 0);
    for (size_t i = 0; i < total; ++i) {
        src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    MockP2PBackend mock(2, chunk);
    CHECK(execute_pseudo_p2p(mock, 0, src.data(), 1, dst.data(), total, false, chunk, 2));
    CHECK(mock.finalized);
    CHECK(mock.d2h_count == 6);
    CHECK(mock.h2d_count == 6);
    CHECK(mock.waits_on_src == 4);  // ring depth 2: chunks 2,3,4,5 wait on previous H2D
    CHECK(mock.waits_on_dst == 6);
    CHECK(std::memcmp(src.data(), dst.data(), total) == 0);
    return 0;
}

int test_pseudo_si_heterogeneous_2gpu_fabric() {
    // Model the exact RTX 5060 Ti 16GB + RTX 3080 10GB rig (free VRAM after dense/KV)
    DeviceDescriptor g0{};
    g0.device_id = 0;
    g0.cc_major = 12;
    g0.cc_minor = 0;
    g0.total_vram_bytes = 16ull << 30;
    g0.free_vram_bytes = 10500ull << 20;
    g0.display_attached = true;
    g0.wddm_reserve_bytes = kDisplayWddmReserveBytes;
    g0.name = "RTX 5060 Ti";

    DeviceDescriptor g1{};
    g1.device_id = 1;
    g1.cc_major = 8;
    g1.cc_minor = 6;
    g1.total_vram_bytes = 10ull << 30;
    g1.free_vram_bytes = 7200ull << 20;
    g1.display_attached = false;
    g1.wddm_reserve_bytes = kSecondaryWddmReserveBytes;
    g1.name = "RTX 3080";

    PseudoSIFabric si;
    constexpr uint64_t kTotalExperts = 10240;
    constexpr uint64_t kExpertBytes = 1260ull << 10;  // ~1.23 MiB average Qwen4 IQ3_S expert
    const uint64_t resident = si.init({g0, g1}, kTotalExperts, kExpertBytes);
    CHECK(si.fully_resident());
    CHECK(resident == kTotalExperts);

    const auto loc0 = si.locate(0);
    CHECK(loc0.device_id == 0 && loc0.local_slot == 0);

    const auto loc_last = si.locate(kTotalExperts - 1);
    CHECK(loc_last.device_id == 1);

    const auto oob = si.locate(kTotalExperts);
    CHECK(oob.device_id == -1);

    const auto split = si.plan_layer_split(40);
    CHECK(split.size() == 2);
    CHECK(split[0] + split[1] == 40);
    CHECK(split[0] >= 22 && split[0] <= 26);  // ~58-60% of layers on 16GB card
    return 0;
}

int test_win32_env_and_mem() {
    CHECK(apply_win32_pci_bus_order("0,1"));
#if defined(_WIN32)
    char buf[64]{};
    DWORD n = GetEnvironmentVariableA("CUDA_DEVICE_ORDER", buf, sizeof(buf));
    CHECK(n > 0 && std::strcmp(buf, "PCI_BUS_ID") == 0);
    n = GetEnvironmentVariableA("CUDA_VISIBLE_DEVICES", buf, sizeof(buf));
    CHECK(n > 0 && std::strcmp(buf, "0,1") == 0);
#endif
    const auto mem = query_host_memory();
    CHECK(mem.avail_phys_bytes > 0);
    return 0;
}

#if defined(STRATA_ENABLE_CUDA_PSEUDO_P2P)
int run_cuda_live_test() {
    apply_win32_pci_bus_order("0,1");
    int before = -1, after = -1;
    CHECK(cudaGetDevice(&before) == cudaSuccess);
    const auto devs = discover_cuda_devices();
    CHECK(cudaGetDevice(&after) == cudaSuccess && before == after);
    for (const auto& d : devs) {
        char pci[32]{};
        CHECK(cudaDeviceGetPCIBusId(pci, sizeof pci, d.device_id) == cudaSuccess);
        CHECK(d.pci_bus_id == pci);
#if defined(_WIN32)
        if (!d.tcc_driver) {
            const auto expected = !d.display_known || d.display_attached
                ? kDisplayWddmReserveBytes : kSecondaryWddmReserveBytes;
            CHECK(d.wddm_reserve_bytes == expected);
        }
#endif
    }
    std::fprintf(stderr, "Discovered %zu CUDA devices:\n", devs.size());
    for (const auto& d : devs) {
        std::fprintf(stderr, "  GPU %d: %s (sm_%d%d, free %.1f MiB, usable %.1f MiB)\n",
                     d.device_id, d.name.c_str(), d.cc_major, d.cc_minor,
                     static_cast<double>(d.free_vram_bytes) / 1048576.0,
                     static_cast<double>(d.usable_vram_bytes()) / 1048576.0);
    }
    if (devs.size() < 2) {
        std::fprintf(stderr, "Skipping live 2-GPU transfer test (< 2 GPUs visible)\n");
        return 0;
    }

    CudaPseudoP2PChannel ch(0, 1, 2u << 20, 2);
    CHECK(ch.init());

    // Test 1: 32 KiB layer-split hand-off latency & bit-exactness
    // Test 2: 16 MiB bulk pipelined transfer throughput & bit-exactness
    for (const size_t sz : {size_t(32u << 10), size_t(16u << 20)}) {
        std::vector<uint8_t> h_src(sz), h_dst(sz, 0);
        for (size_t i = 0; i < sz; ++i) h_src[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);

        void* d_src = nullptr;
        void* d_dst = nullptr;
        CHECK(cudaSetDevice(0) == cudaSuccess && cudaMalloc(&d_src, sz) == cudaSuccess);
        CHECK(cudaMemcpy(d_src, h_src.data(), sz, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaSetDevice(1) == cudaSuccess && cudaMalloc(&d_dst, sz) == cudaSuccess);
        CHECK(cudaMemset(d_dst, 0, sz) == cudaSuccess);

        // Warmup + timed run
        CHECK(ch.copy_sync(d_dst, d_src, sz));
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kIters = 10;
        for (int i = 0; i < kIters; ++i) CHECK(ch.copy_sync(d_dst, d_src, sz));
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;

        CHECK(cudaSetDevice(1) == cudaSuccess && cudaMemcpy(h_dst.data(), d_dst, sz, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(h_src.data(), h_dst.data(), sz) == 0);
        const double gbps = (static_cast<double>(sz) / 1e9) / (ms / 1e3);
        std::fprintf(stderr, "  CUDA Pseudo-P2P GPU0->GPU1 (%zu bytes): %.3f ms (%.2f GB/s), bit-exact OK\n",
                     sz, ms, gbps);

        cudaSetDevice(0);
        cudaFree(d_src);
        cudaSetDevice(1);
        cudaFree(d_dst);
    }
    return 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    if (test_transfer_planning() != 0) return 1;
    if (test_pipelined_roundtrip_bit_exact() != 0) return 2;
    if (test_pseudo_si_heterogeneous_2gpu_fabric() != 0) return 3;
    if (test_win32_env_and_mem() != 0) return 4;
    std::fprintf(stderr, "CPU unit tests: 4/4 PASS\n");

#if defined(STRATA_ENABLE_CUDA_PSEUDO_P2P)
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cuda") == 0) {
            if (run_cuda_live_test() != 0) return 5;
        }
    }
#else
    (void) argc;
    (void) argv;
#endif
    return 0;
}
