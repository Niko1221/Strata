// Standalone K16 host test. Link the actual q4_lite strata_kernels library.
#include <cuda_runtime.h>
#include "strata/core/geometry.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace k = strata::kernels;
constexpr int K = 16, T = 8, N = 2048, guard = 512;
constexpr float sentinel = -4096.0f;
static_assert(strata::core::kCompiledGeometry.n_expert_used == K);
static_assert(strata::core::kCompiledGeometry.n_embd == N);
static_assert(k::kWindowMaxT == T);

void need(bool yes, const char* what) {
    if (!yes) throw std::runtime_error(what);
}
void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

template<class A> struct Device {
    A* p = nullptr;
    explicit Device(const std::vector<A>& src) {
        const auto bytes = src.size() * sizeof(A);
        check(cudaMalloc(reinterpret_cast<void**>(&p), bytes));
        check(cudaMemcpy(p, src.data(), bytes, cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(p); }
};

enum Path { Single, Multi, Hits, Gated, Added };
enum Mask { Empty, Sparse, Full };
constexpr const char* names[] = {"single", "multi", "hits", "gated", "added"};

bool active(int token, int rank, Mask mask) {
    if (mask != Sparse) return mask == Full;
    // Adjacent rows deliberately disagree on bit 15. Exercise bit zero as well.
    if (token == 0) return rank == 15;
    if (token == 1) return rank == 0;
    return rank == (3 * token) % 15 || (rank == 15 && token % 2 == 0);
}

void run_case(cudaStream_t stream, Path path, int width, bool shared, bool last_only,
              Mask mask = Empty, int ranks = K) {
    const int tokens = path == Single ? 1 : T;
    const int rows = tokens * ranks, cells = tokens * width;
    std::vector<float> part(rows * width), hit(rows * width), weight(rows), sh(cells), gate(tokens);
    std::vector<float> output(cells + 2 * guard, sentinel);
    std::vector<int32_t> dst;
    for (int t = 0; t < tokens; ++t) {
        gate[t] = float((t % 3 - 1) * 32);
        for (int j = 0; j < width; ++j) sh[t * width + j] = float(8 + (t + j) % 17) / 16;
        for (int r = 0; r < ranks; ++r) {
            const int row = t * ranks + r;
            weight[row] = last_only ? float(r == 15) : float(ranks - r + t % 3) / 128;
            for (int j = 0; j < width; ++j) {
                // Even inactive hits have nonzero data, so a leaking mask changes the result.
                part[row * width + j] = float(1 + (row * 5 + j) % 31 + (r == 15 ? 128 : 0)) / 16;
                hit[row * width + j] = float(3 + (row * 7 + 3 * j) % 29 + (r == 15 ? 64 : 0)) / 16;
            }
            if (active(t, r, mask)) dst.push_back(row);
        }
    }
    std::reverse(dst.begin(), dst.end());
    const std::vector<int32_t> count{static_cast<int32_t>(dst.size())};
    dst.push_back(1 * ranks + 15);  // ignored, outside count
    Device<int32_t> d_dst(dst), d_count(count);
    Device<float> p(part), h(hit), w(weight), s(sh), g(gate), y(output);
    float* const out = y.p + guard;
    const float* const base = shared ? s.p : nullptr;

    if (path == Added) {
        need(k::native_moe_combine_hits_supported(p.p, base, out, width, ranks, tokens)
             == (ranks == K && width % 4 == 0), "unexpected mask support");
        need(!k::native_moe_combine_hits_supported(p.p, base, out, width - 1, ranks, tokens),
             "mask accepted a partial vector");
    }
    bool rejected = false;
    try {
        switch (path) {
        case Single: k::native_moe_combine(p.p, w.p, base, out, width, ranks, stream); break;
        case Multi: k::native_moe_combine_multi(p.p, w.p, base, out, width, ranks, tokens, stream); break;
        case Hits: k::native_moe_combine_multi_hits(h.p, w.p, base, out, width, ranks, tokens, stream); break;
        case Gated:
            k::native_moe_combine_multi_hits_gated(h.p, w.p, base, g.p, out, width, ranks, tokens, stream);
            break;
        case Added:
            k::native_moe_combine_multi_hits_added(p.p, h.p, d_dst.p, d_count.p, w.p, base, out,
                                                   width, ranks, tokens, stream);
            break;
        }
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(output.data(), y.p, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
    need(rejected == (ranks == 17), "expected K16 accepted and K17 rejected");
    for (int i = 0; i < static_cast<int>(output.size()); ++i) {
        if (rejected || i < guard || i >= cells + guard)
            need(output[i] == sentinel, "output guard or rejected buffer modified");
    }
    if (rejected) return;

    // Exact dyadic products and sums here stay representable in binary32.
    // The three gate logits give 1/2 or a saturated value after final rounding.
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < width; ++j) {
            double total = 0;
            for (int r = 0; r < K; ++r) {
                const int row = t * K + r, q = row * width + j;
                double value = (path == Hits || path == Gated) ? hit[q] : part[q];
                if (path == Added && active(t, r, mask)) value += hit[q];
                total += value * weight[row];
            }
            const int cell = t * width + j;
            if (shared) {
                const double scale = path == Gated ? 1.0 / (1.0 + std::exp(-double(gate[t]))) : 1.0;
                total += sh[cell] * scale;
            }
            const float actual = output[guard + cell], expected = static_cast<float>(total);
            if (!std::isfinite(actual) || actual != expected) {
                std::fprintf(stderr, "%s width=%d shared=%d last=%d mask=%d t=%d col=%d got=%.9g want=%.9g\n",
                             names[path], width, int(shared), int(last_only), int(mask), t, j, actual, expected);
                throw std::runtime_error("CPU comparison failed");
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    cudaStream_t stream{};
    try {
        need(argc == 3, "usage: combine_check <86|120> <0|1 for STRATA_NV8211>");
        const std::string arch = argv[1], mode = argv[2];
        need((arch == "86" || arch == "120") && (mode == "0" || mode == "1"), "unexpected arguments");
        int count = 0;
        check(cudaGetDeviceCount(&count));
        need(count == 1, "expose one GPU by UUID");
        check(cudaSetDevice(0));
        cudaDeviceProp card{};
        check(cudaGetDeviceProperties(&card, 0));
        need(std::to_string(10 * card.major + card.minor) == arch, "unexpected compute capability");
        need(strata::nv8211_current() == (mode == "1"), "unexpected STRATA_NV8211 dispatch");
        check(cudaStreamCreate(&stream));
        for (bool last : {false, true}) {
            for (int width : {N, 259}) {
                for (Path path : {Single, Multi, Hits})
                    for (bool shared : {false, true}) run_case(stream, path, width, shared, last);
                run_case(stream, Gated, width, true, last);
            }
            for (Mask mask : {Empty, Sparse, Full}) run_case(stream, Added, N, true, last, mask);
        }
        for (Path path : {Single, Multi, Hits, Gated, Added})
            run_case(stream, path, N, true, false, Empty, 17);
        check(cudaStreamDestroy(stream));
        std::printf("PASS %s cc=%s NV8211=%s K=16 cases=34 rejected_K17=5 guards=ok\n",
                    card.name, arch.c_str(), mode.c_str());
        return 0;
    } catch (const std::exception& e) {
        if (stream) cudaStreamDestroy(stream);
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
