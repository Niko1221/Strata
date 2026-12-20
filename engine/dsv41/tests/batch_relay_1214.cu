#include <cuda_runtime.h>
#include "ds4_batch_relay.cuh"
// Model-free, two-card test. The 4 buffers have the layout of a serial DS4 handoff.
// No specific pack is required. Mode 2 measures a separate pack/unpack kernel.
#if !defined(STRATA_DSV41_BATCH_RELAY)
int main() { return 77; }
#else
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <cstring>
#define CK(a)                                                                                                  \
    do {                                                                                                       \
        cudaError_t st = (a);                                                                                  \
        if (st != cudaSuccess) {                                                                               \
            std::fprintf(stderr, "line %d: %s %s\n", __LINE__, #a, cudaGetErrorString(st));                    \
            std::exit(2);                                                                                      \
        }                                                                                                      \
    } while (0)
struct Pieces {
    unsigned* p[4];
    unsigned ends[4];
};
template <bool put> __global__ void gather(unsigned* mem, Pieces bundle) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bundle.ends[3])
        return;
    int j = i < bundle.ends[0] ? 0 : (i < bundle.ends[1] ? 1 : (i < bundle.ends[2] ? 2 : 3));
    auto& elem = bundle.p[j][i - (j ? bundle.ends[j - 1] : 0)];
    if constexpr (put)
        mem[i] = elem;
    else
        elem = mem[i];
}
struct Card {
    int dev;
    cudaStream_t stream;
    Pieces parts;
    unsigned* tmp;
    cudaEvent_t done;
    void init(int id, const size_t* lengths) {
        dev = id;
        CK(cudaSetDevice(dev));
        unsigned end = 0;
        for (int j = 0; j < 4; j++) {
            CK(cudaMalloc(&parts.p[j], lengths[j]));
            end += lengths[j] / 4;
            parts.ends[j] = end;
        }
        CK(cudaMalloc(&tmp, end * 4));
        CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }
    void destroy() {
        CK(cudaSetDevice(dev));
        CK(cudaStreamSynchronize(stream));
        CK(cudaStreamDestroy(stream));
        CK(cudaEventDestroy(done));
        for (auto p : parts.p)
            CK(cudaFree(p));
        CK(cudaFree(tmp));
    }
    template <bool put> void copy(unsigned* mem, int mode, const size_t* lengths) {
        if (mode == 2) {
            const unsigned n = parts.ends[3];
            if (put)
                gather<true><<<(n + 255) / 256, 256, 0, stream>>>(tmp, parts);
            CK(cudaMemcpyAsync(put ? mem : tmp, put ? tmp : mem, n * 4,
                               put ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, stream));
            if (!put)
                gather<false><<<(n + 255) / 256, 256, 0, stream>>>(tmp, parts);
            return;
        }
        const void* src[4];
        void* dst[4];
        for (int j = 0; j < 4; j++) {
            auto h = mem + (j ? parts.ends[j - 1] : 0);
            auto d = parts.p[j];
            src[j] = put ? d : h;
            dst[j] = put ? h : d;
        }
        CK(strata::ds4::relay_four(dst, src, lengths, put ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice,
                                   stream, mode == 1));
    }
};
int main() {
    int n = 0;
    CK(cudaGetDeviceCount(&n));
    if (n < 2)
        return 77;
    for (int dev = 0; dev < 2; ++dev) {
        char bus[32]{};
        CK(cudaDeviceGetPCIBusId(bus, sizeof(bus), dev));
        std::printf("CUDA %d PCI %s\n", dev, bus);
    }
    for (int dir = 0; dir < 2; ++dir)
        for (unsigned t : {1u, 8u, 32u}) {
            const size_t len[4] = {65536u * t, 32u * t, 2048u * t, 128u * t};
            Card a{}, b{};
            a.init(dir, len);
            b.init(1 - dir, len);
            const unsigned size = a.parts.ends[3];
            unsigned* mem;
            CK(cudaHostAlloc(&mem, size * 4, cudaHostAllocPortable));
            std::vector<unsigned> ref(size), dst(size);
            for (unsigned i = 0; i < size; ++i)
                ref[i] = i * 131071u + 41917u;
            CK(cudaSetDevice(a.dev));
            for (int j = 0; j < 4; ++j)
                CK(cudaMemcpy(a.parts.p[j], ref.data() + (j ? a.parts.ends[j - 1] : 0), len[j],
                              cudaMemcpyHostToDevice));
            auto once = [&](int mode) {
                CK(cudaSetDevice(a.dev));
                a.copy<true>(mem, mode, len);
                CK(cudaEventRecord(a.done, a.stream));
                CK(cudaSetDevice(b.dev));
                CK(cudaStreamWaitEvent(b.stream, a.done, 0));
                b.copy<false>(mem, mode, len);
                CK(cudaStreamSynchronize(b.stream));
            };
            std::vector<double> stats[3];
            for (int round = -3; round < 13; ++round)
                for (int r = 0; r < 3; ++r) {
                    const int mode = (r + round + 3) % 3;
                    CK(cudaSetDevice(b.dev));
                    for (int j = 0; j < 4; j++)
                        CK(cudaMemsetAsync(b.parts.p[j], 0, len[j], b.stream));
                    std::memset(mem, 0, size * 4);
                    once(mode);
                    for (int j = 0; j < 4; j++)
                        CK(cudaMemcpy(dst.data() + (j ? b.parts.ends[j - 1] : 0), b.parts.p[j], len[j],
                                      cudaMemcpyDeviceToHost));
                    if (dst != ref)
                        return 3;
                    auto start = std::chrono::steady_clock::now();
                    for (int k = 0; k < 6; ++k)
                        once(mode);
                    auto elapsed =
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                            .count();
                    if (round >= 0)
                        stats[mode].push_back(elapsed / 6.0);
                }
            for (auto& s : stats)
                std::sort(s.begin(), s.end());
            std::printf("%d->%d %uB serial=%.2f us batch=%.2f us pack=%.2f us batch ratio %.3fx, pack ratio "
                        "%.3fx, bytes PASS\n",
                        a.dev, b.dev, size * 4, stats[0][6], stats[1][6], stats[2][6],
                        stats[0][6] / stats[1][6], stats[0][6] / stats[2][6]);
            std::fflush(stdout);
            CK(cudaFreeHost(mem));
            a.destroy();
            b.destroy();
        }
}
#endif
