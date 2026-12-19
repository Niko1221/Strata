// Check both products of the fused kernel against scalar host arithmetic.
#include "kernels.hpp"
#include "strata/quant/dequant.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace fnx;
constexpr int width = 512, rows = 35, experts = 3, shared_width = 64;
struct Q8Activation {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q8Activation) == strata::quant::kBlockQ8_1);

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Buffers {
    std::vector<void*> owned;
    template<class T> T* make(size_t count) {
        T* p;
        check(cudaMallocManaged(&p, count * sizeof(T)));
        owned.push_back(p);
        return p;
    }
    ~Buffers() { for (void* p : owned) cudaFree(p); }
};

int shared_activation(int token, int k) {
    if ((token + k / 32) % 3 == 0) return 0;
    return k % 32 == 0 ? 127 : (token * 19 + k * 7) % 127 - 63;
}

void run(GgmlType type, int tokens, bool indirect) {
    Buffers mem;
    DW w{};
    w.type = type;
    w.n_in = width;
    w.n_out = rows;
    w.row_bytes = strata::quant::row_bytes(type, width);
    const size_t stride = rows * w.row_bytes;
    auto* weights = mem.make<uint8_t>(experts * stride);
    auto* ep = mem.make<const char*>(experts);
    for (int e = 0; e < experts; ++e) ep[e] = (const char*) weights + (experts - 1 - e) * stride;
    if (indirect) w.ep = ep;
    else w.p = weights;
    std::mt19937 rng(37 + type);
    for (size_t i = 0; i < experts * stride; ++i) weights[i] = uint8_t(rng());
    const size_t bytes = strata::quant::type_info(type)->bytes;
    for (size_t off = 0; off < experts * stride; off += bytes) {
        const half d = __float2half((off / bytes % 2 ? -1.f : 1.f) / 256);
        std::memcpy(weights + off, &d, sizeof(d));
    }

    auto* x = mem.make<Q8Activation>(tokens * width / 32);
    for (int i = 0; i < tokens * width / 32; ++i) {
        x[i].ds = __floats2half2_rn(1.f / 128, 0);
        // Multiples of eight make all IQ dot divisions exact. This lets the
        // independent floating-point dequantizer supply an exact oracle.
        for (auto& q : x[i].qs) q = 8 * (int(rng() % 9) - 4);
    }
    auto* jobs = mem.make<Job>(experts);
    auto* count = mem.make<int>(1);
    *count = experts;
    const std::array<int, experts> sizes = {1, std::min(2, tokens), tokens};
    const int pairs = sizes[0] + sizes[1] + sizes[2];
    int pair = 0;
    for (int j = 0; j < experts; ++j) {
        jobs[j].w = j;
        jobs[j].n = sizes[j];
        for (int i = 0; i < sizes[j]; ++i, ++pair) {
            jobs[j].y[i] = (i + j) % tokens;
            jobs[j].out[i] = pairs - 1 - pair;
        }
    }
    auto* out = mem.make<float>(pairs * rows);
    auto* shared_out = mem.make<float>(tokens * N);
    check(cudaMemset(out, 0xff, pairs * rows * sizeof(float)));
    check(cudaMemset(shared_out, 0xff, tokens * N * sizeof(float)));
    check(cudaDeviceSynchronize());

    auto* gu = mem.make<float>(tokens * 2 * shared_width);
    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < shared_width; ++k) {
            gu[2 * t * shared_width + k] = 64.f;
            gu[(2 * t + 1) * shared_width + k] = shared_activation(t, k) / 64.f;
        }
    }
    Q8S shared{mem.make<int8_t>(N * shared_width), mem.make<uint16_t>(N * shared_width / 32)};
    for (int i = 0; i < N * shared_width; ++i) shared.q[i] = int(rng() % 127) - 63;
    for (int i = 0; i < N * shared_width / 32; ++i) shared.d[i] = __half_as_ushort(__float2half(1.f / 64));
    moe_gu_sm75(w, stride, jobs, count, tokens * TOPK, x, out, nullptr, shared, shared_width, gu, shared_out);
    check(cudaDeviceSynchronize());
    std::array<float, width> row;
    for (int j = 0; j < experts; ++j) {
        const uint8_t* base = indirect ? (const uint8_t*) ep[j] : weights + j * stride;
        for (int r = 0; r < rows; ++r) {
            if (!strata::quant::dequant_row(static_cast<strata::quant::Type>(type), base + r * w.row_bytes,
                                             row.data(), width)) throw std::runtime_error("missing CPU dequantizer");
            for (int i = 0; i < sizes[j]; ++i) {
                const auto* act = x + jobs[j].y[i] * (width / 32);
                double want = 0;
                for (int k = 0; k < width; ++k) want += row[k] * act[k / 32].qs[k % 32] / 128;
                const float got = out[jobs[j].out[i] * rows + r];
                if (got != want) {
                    std::fprintf(stderr, "type %d job %d token %d row %d: got %g expected %g\n", type, j, i, r, got, want);
                    throw std::runtime_error("routed gate/up mismatch");
                }
            }
        }
    }
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < N; ++r) {
            int sum = 0;
            for (int k = 0; k < shared_width; ++k) sum += shared.q[r * shared_width + k] * shared_activation(t, k);
            if (shared_out[t * N + r] != sum / 64.f) throw std::runtime_error("shared down mismatch");
        }
    }
}
}  // namespace

int main() try {
    int n = 0;
    const auto err = cudaGetDeviceCount(&n);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver || (err == cudaSuccess && !n)) return 77;
    check(err);
    for (int card = 0; card < n; ++card) {
        check(cudaSetDevice(card));
        for (auto type : {T_IQ2_XXS, T_IQ2_XS, T_IQ3_XXS, T_IQ3_S, T_IQ2_S})
            for (int tokens : {1, 2, 3, 7, 9, MAXT})
                for (bool indirect : {false, true}) run(type, tokens, indirect);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
