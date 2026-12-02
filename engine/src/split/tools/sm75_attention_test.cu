#include "kernels.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
using namespace fnx;
constexpr int splits = 16, pages = 8;

void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

struct Buffers {
    std::vector<void*> allocations;
    template<class T> T* allocate(size_t count) {
        T* p;
        check(cudaMallocManaged(&p, count * sizeof(T)));
        allocations.push_back(p);
        return p;
    }
    ~Buffers() { for (void* p : allocations) cudaFree(p); }
};

int sample(int pos, int col, bool value) {
    return ((pos * (value ? 11 : 17) + col * (value ? 7 : 3) + pos * (col % 11)) % 61) - 30;
}
float scale(int pos, int col, bool value) {
    return (1 + ((pos + col / KV8_GROUP + int(value)) % 3)) / 64.f;
}

bool run(int card, bool q8, int rows, int start) {
    Buffers mem;
    const int pr = kvp_rows(card), width = NKVH * HD;
    const size_t page = kvp_rows_halves(card, q8) + 16;
    auto* pt = mem.allocate<int>(pages);
    for (int i = 0; i < pages; ++i) pt[i] = pages - 1 - i;
    auto* k = mem.allocate<__half>(pages * page);
    auto* v = mem.allocate<__half>(pages * page);
    for (int r = 0; r < pages * pr; ++r) {
        const size_t base = pt[r / pr] * page;
        for (int d = 0; d < width; ++d) {
            const size_t offset = (r % pr) * width + d;
            for (bool value : {false, true}) {
                auto* dst = (value ? v : k) + base;
                if (q8) {
                    reinterpret_cast<int8_t*>(dst)[offset] = (int8_t) sample(r, d, value);
                    dst[pr * width / 2 + offset / KV8_GROUP] = __float2half(scale(r, d, value));
                } else dst[offset] = __float2half(sample(r, d, value) * scale(r, d, value));
            }
        }
    }
    auto* pos = mem.allocate<int>(1);
    *pos = start;
    auto* q = mem.allocate<float>(rows * NQH * 2 * HD);
    auto* counts = mem.allocate<int>(rows);
    auto* cells = mem.allocate<int>(rows * (QSA_TOP_K + 3));
    std::vector<int> owned(rows);
    for (int t = 0; t < rows; ++t) {
        for (int i = 0; i <= start + t; ++i) owned[t] += (i / 4) % NCARD == card;
        counts[t] = t % 2 ? std::min(67, owned[t]) : -1;
        for (int j = 0; j < counts[t]; ++j) cells[t * (QSA_TOP_K + 3) + j] = owned[t] - 1 - j;
    }
    for (int i = 0; i < rows * NQH * 2 * HD; ++i) q[i] = ((i % 89) - 44) / 64.f;
    const size_t mz = (size_t) 64 * NQH * splits * HD;
    auto* scratch = mem.allocate<float>(mz + rows * NQH * splits * 2);
    check(cudaMemset(scratch, 0xff, (mz + rows * NQH * splits * 2) * sizeof(float)));
    attn_warps_single(q, reinterpret_cast<uint16_t*>(k), reinterpret_cast<uint16_t*>(v), {pt, page, pr, q8},
                      pos, rows, scratch, nullptr, cells, counts, card);
    check(cudaDeviceSynchronize());
    // A double-precision softmax per split, including its unnormalized value vector.
    auto near = [](float got, double want) { return std::abs(got - want) <= 5e-5 * (1 + std::abs(want)); };
    for (int t = 0; t < rows; ++t) {
        const int n = counts[t] < 0 ? owned[t] : counts[t];
        const int len = ((n + splits - 1) / splits + 31) / 32 * 32;
        for (int h = 0; h < NQH; ++h) {
            const int head = (h / (NQH / NKVH)) * HD;
            for (int s = 0; s < splits; ++s) {
                const size_t at = (t * NQH + h) * splits + s;
                double max_score = -std::numeric_limits<double>::infinity(), sum = 0;
                std::vector<double> scores;
                for (int j = s * len; j < std::min(n, (s + 1) * len); ++j) {
                    const int r = counts[t] < 0 ? j : cells[t * (QSA_TOP_K + 3) + j];
                    double dot = 0;
                    for (int d = 0; d < HD; ++d) dot += (double) q[((t * NQH + h) * 2) * HD + d] *
                        sample(r, head + d, false) * scale(r, head + d, false);
                    scores.push_back(dot / std::sqrt(double(HD)));
                    max_score = std::max(max_score, scores.back());
                }
                double acc[HD] = {};
                for (size_t i = 0; i < scores.size(); ++i) {
                    const int j = s * len + (int) i, r = counts[t] < 0 ? j : cells[t * (QSA_TOP_K + 3) + j];
                    const double w = std::exp(scores[i] - max_score);
                    sum += w;
                    for (int d = 0; d < HD; ++d) acc[d] += w * sample(r, head + d, true) * scale(r, head + d, true);
                }
                const float m = scratch[mz + at * 2];
                if ((scores.empty() ? m != max_score : !near(m, max_score)) || !near(scratch[mz + at * 2 + 1], sum)) return false;
                for (int d = 0; d < HD; ++d) if (!near(scratch[at * HD + d], acc[d])) return false;
            }
        }
    }
    return true;
}
}  // namespace

int main() try {
    int n = 0;
    auto err = cudaGetDeviceCount(&n);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver || (err == cudaSuccess && !n)) return 77;
    check(err);
    for (int c = 0; c < NCARD; ++c) {
        check(cudaSetDevice(c % n));
        for (bool q8 : {false, true}) {
            if (!run(c, q8, 1, 0) || !run(c, q8, MAXT, 1100)) {
                std::fprintf(stderr, "partial attention mismatch: card %d, KV8 %d\n", c, int(q8));
                return 1;
            }
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
