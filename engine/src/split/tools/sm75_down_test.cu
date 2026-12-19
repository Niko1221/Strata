// Exercise the actual MMA launch with exactly representable SwiGLU outputs.
// A scalar integer dot over the original codes supplies every expected output.
#include "kernels.hpp"
#include <cuda_fp16.h>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace fnx;
constexpr int width = 320, rows = 131, experts = 3;
constexpr int grid[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Allocations {
    std::vector<void*> ptrs;
    template<class T> T* make(size_t n) {
        T* p;
        check(cudaMallocManaged(&p, sizeof(T) * n));
        ptrs.push_back(p);
        return p;
    }
    ~Allocations() { for (void* p : ptrs) cudaFree(p); }
};

int activation(int token, int k) {
    if ((token + k / 32) % 5 == 0) return 0;  // all-zero Q8 block
    if (k % 32 == 0) return 127;
    return (token * 31 + k * 17) % 255 - 127;
}

bool run(GgmlType type, bool indirect) {
    Allocations mem;
    DW w{};
    w.n_in = width;
    w.n_out = rows;
    w.type = type;
    const int block = type == T_Q2_0 ? 64 : 32;
    w.row_bytes = width / block * 18;
    const size_t stride = rows * w.row_bytes;
    auto* weights = mem.make<uint8_t>(experts * stride);
    auto* ep = mem.make<const char*>(experts);
    for (int e = 0; e < experts; ++e) ep[e] = (const char*) weights + (experts - 1 - e) * stride;
    if (indirect) w.ep = ep;
    else w.p = weights;
    for (size_t b = 0; b < experts * stride / 18; ++b) {
        const __half scale = __float2half(float(1 + b % 4) / 256);
        std::memcpy(weights + b * 18, &scale, 2);
        for (int i = 2; i < 18; ++i) weights[b * 18 + i] = (uint8_t) (b * 37 + i * 71);
    }
    const std::array<int, experts> group = {1, 7, MAXT};
    const int tokens = group[0] + group[1] + group[2];
    auto* gu = mem.make<float>(tokens * 2 * width);
    auto* jobs = mem.make<Job>(experts);
    auto* count = mem.make<int>(1);
    *count = experts;
    auto* got = mem.make<float>(tokens * rows);
    check(cudaMemset(got, 0xff, tokens * rows * sizeof(float)));
    int t = 0;
    for (int j = 0; j < experts; ++j) {
        jobs[j].w = j;
        jobs[j].n = group[j];
        for (int i = 0; i < group[j]; ++i, ++t) {
            jobs[j].y[i] = t;
            jobs[j].out[i] = tokens - 1 - t;
            for (int k = 0; k < width; ++k) {
                gu[t * 2 * width + k] = 64.f;
                gu[(t * 2 + 1) * width + k] = activation(t, k) / 64.f;
            }
        }
    }
    moe_down_tc_sm75(w, stride, jobs, count, experts + 1, gu, got, nullptr);
    check(cudaDeviceSynchronize());
    for (int j = 0; j < experts; ++j) {
        const auto* base = indirect ? (const uint8_t*) ep[j] : weights + j * stride;
        for (int i = 0; i < jobs[j].n; ++i) {
            for (int r = 0; r < rows; ++r) {
                double want = 0;
                for (int k = 0; k < width; ++k) {
                    const uint8_t* b = base + r * w.row_bytes + (k / block) * 18;
                    const int u = k % block;
                    int q;
                    if (type == T_Q2_0) q = int((b[2 + u / 4] >> (2 * (u % 4))) & 3) - 1;
                    else q = grid[(b[2 + u % 16] >> (4 * (u / 16))) & 15];
                    __half d;
                    std::memcpy(&d, b, 2);
                    want += q * __half2float(d) * activation(jobs[j].y[i], k);
                }
                if (got[jobs[j].out[i] * rows + r] != want) {
                    std::fprintf(stderr, "down type %d job %d token %d row %d: got %g, expected %g\n",
                                 int(type), j, i, r, got[jobs[j].out[i] * rows + r], want);
                    return false;
                }
            }
        }
    }
    return true;
}
}  // namespace

int main() try {
    int n = 0;
    const auto err = cudaGetDeviceCount(&n);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver || (err == cudaSuccess && !n)) return 77;
    check(err);
    for (int card = 0; card < n; ++card) {
        check(cudaSetDevice(card));
        for (auto type : {T_Q2_0, T_IQ4_NL})
            for (bool indirect : {false, true})
                if (!run(type, indirect)) return 1;
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
