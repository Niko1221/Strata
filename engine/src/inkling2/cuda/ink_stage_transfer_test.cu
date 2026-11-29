// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Compile for both host GPUs with CUDA 13.5. Checks joined graph replay,
// host-bounce transfer and Tensor Core output on both visible GPUs.
#include "ink_stage_transfer.cuh"

#include <cuda_fp16.h>
#include <mma.h>
#include <array>
#include <chrono>
#include <cstdio>

using strata::ink::InkStageCopy;
using strata::ink::InkStageEndpoint;
using strata::ink::ink_copy_stage_ranges;
using strata::core::InkStageCandidate;
namespace wmma = nvcuda::wmma;

__global__ void identity_multiply(const half* a, const half* b, float* c) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> aa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cc;
    wmma::load_matrix_sync(aa, a, 16);
    wmma::load_matrix_sync(bb, b, 16);
    wmma::fill_fragment(cc, 0.0f);
    wmma::mma_sync(cc, aa, bb, cc);
    wmma::store_matrix_sync(c, cc, 16, wmma::mem_row_major);
}

int main() {
    int devices = 0;
    INK_CK(cudaGetDeviceCount(&devices));
    if (devices < 2) {
        std::fprintf(stderr, "Test requires two visible CUDA GPUs\n");
        return 77;
    }
    using Clock = std::chrono::steady_clock;
    constexpr int count = 256;
    constexpr int copy_count = 5;
    constexpr size_t tile_bytes = count * sizeof(float);
    std::array<InkStageEndpoint, 2> endpoints;
    std::array<half*, 2> a{}, b{};
    std::array<float*, 2> c{}, seen{};
    std::array<half, count> host_a{}, host_b{};
    std::array<float, count> correct{}, check{};
    uint8_t* bounce = nullptr;
    INK_CK(cudaHostAlloc(&bounce, 32768, cudaHostAllocPortable));
    host_a.fill(__float2half(0.f));
    for (int i = 0; i < count; ++i) {
        if (i / 16 == i % 16) host_a[i] = __float2half(1.f);
        correct[i] = static_cast<float>((i % 19) - 9);
        host_b[i] = __float2half(correct[i]);
    }
    for (int device = 0; device < 2; ++device) {
        const auto gpu = device;
        endpoints[device].gpu = gpu;
        INK_CK(cudaSetDevice(gpu));
        INK_CK(cudaStreamCreateWithFlags(&endpoints[device].stream, cudaStreamNonBlocking));
        INK_CK(cudaEventCreateWithFlags(&endpoints[device].event, cudaEventDisableTiming));
        INK_CK(cudaMalloc(&a[device], count * sizeof(half)));
        INK_CK(cudaMalloc(&b[device], count * sizeof(half)));
        INK_CK(cudaMalloc(&c[device], tile_bytes));
        INK_CK(cudaMalloc(&seen[device], copy_count * tile_bytes));
        INK_CK(cudaMemcpy(a[device], host_a.data(), count * sizeof(half), cudaMemcpyHostToDevice));
        INK_CK(cudaMemcpy(b[device], host_b.data(), count * sizeof(half), cudaMemcpyHostToDevice));
    }
    const auto step = [&](InkStageCandidate candidate = {}) {
        for (int i = 0; i < 2; ++i) {
            const auto src = endpoints[i], dst = endpoints[1-i];
            INK_CK(cudaSetDevice(src.gpu));
            identity_multiply<<<1, 32, 0, src.stream>>>(a[i], b[i], c[i]);
            std::array<InkStageCopy, copy_count + 1> copies{};
            for (int cidx = 0; cidx < copy_count; ++cidx) {
                copies[cidx] = {c[i], seen[1-i] + cidx * count, tile_bytes};
            }
            copies.back() = {a[i], a[1-i], count * sizeof(half)};
            ink_copy_stage_ranges(src, dst, false, copies.data(), copies.size(), bounce, 32768, candidate);
        }
    };
    const auto original = endpoints[0].stream;
    const auto checked = [&]() {
        for (int i = 0; i < 2; ++i) {
            INK_CK(cudaSetDevice(i));
            INK_CK(cudaStreamSynchronize(endpoints[i].stream));
            for (int copy = 0; copy < copy_count; ++copy) {
                INK_CK(cudaMemcpy(check.data(), seen[i] + copy * count, tile_bytes, cudaMemcpyDeviceToHost));
                if (check != correct) return false;
            }
        }
        INK_CK(cudaSetDevice(0));
        return true;
    };
    const auto measure = [&](auto run) {
        const auto begin = Clock::now();
        for (int n = 0; n < 80; ++n) run();
        INK_CK(cudaSetDevice(0));
        INK_CK(cudaStreamSynchronize(original));
        return std::chrono::duration<double, std::micro>(Clock::now() - begin).count() / 80.0;
    };
    step();
    INK_CK(cudaStreamSynchronize(original));
    for (const auto candidate : {InkStageCandidate{4, true}, InkStageCandidate{16, false}, InkStageCandidate{4, false}}) {
        step(candidate);
        if (!checked()) { std::fprintf(stderr, "Tuned transfers changed the expected result\n"); return 1; }
    }
    const double eager = measure(step);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    INK_CK(cudaStreamBeginCapture(original, cudaStreamCaptureModeThreadLocal));
    step();
    INK_CK(cudaStreamEndCapture(original, &graph));
    INK_CK(cudaGraphInstantiate(&exec, graph, 0));
    size_t nodes = 0;
    INK_CK(cudaGraphGetNodes(graph, nullptr, &nodes));
    const double replay = measure([&]() { INK_CK(cudaGraphLaunch(exec, original)); });
    if (!checked()) { std::fprintf(stderr, "Graph replay changed the expected result\n"); return 1; }
    std::printf("gpus=2 cuda_graph_nodes=%zu wmma_results_match=1 eager_us=%.3f graph_us=%.3f\n", nodes, eager, replay);
    INK_CK(cudaSetDevice(0));
    INK_CK(cudaGraphExecDestroy(exec));
    INK_CK(cudaGraphDestroy(graph));
    for (int i = 0; i < 2; ++i) {
        INK_CK(cudaSetDevice(i));
        INK_CK(cudaFree(seen[i]));
        INK_CK(cudaFree(c[i]));
        INK_CK(cudaFree(b[i]));
        INK_CK(cudaFree(a[i]));
        INK_CK(cudaEventDestroy(endpoints[i].event));
        INK_CK(cudaStreamDestroy(endpoints[i].stream));
    }
    INK_CK(cudaFreeHost(bounce));
}
