// CUDA comparison for the Q8_0 MoE-4 down projection. No model file required.
// Build with the engine CUDA headers and the same strata_kernels library.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/kernels/iq_kernels.hpp"
#include "muse_julietta.cuh"

namespace {
using namespace strata::muse_glimmer;

void ck(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Device {
    void* p = nullptr;
    explicit Device(size_t bytes) { ck(cudaMalloc(&p, bytes)); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const void* x, size_t bytes) { ck(cudaMemcpy(p, x, bytes, cudaMemcpyHostToDevice)); }
    void read(void* x, size_t bytes) { ck(cudaMemcpy(x, p, bytes, cudaMemcpyDeviceToHost)); }
    template<class T> T* as() { return static_cast<T*>(p); }
};

void compare(int dev, int width) {
    constexpr int rows = 271, n = 6656;
    const int blocks = width / 32;
    const int bytes = blocks * 34;
    std::vector<uint16_t> data(size_t(4) * rows * bytes / 2);
    uint32_t seed = 0x26a45u;
    auto random = [&] { return seed = seed * 1664525u + 1013904223u; };
    for (size_t b = 0; b < data.size(); b += 17) {
        const auto scale = __float2half_rn((int(random() % 61) - 30) * 0.00072f);
        std::memcpy(&data[b], &scale, 2);
        for (int k = 1; k < 17; ++k) data[b+k] = uint16_t(random() >> 16);
    }
    std::vector<float> x(4 * width);
    for (auto& v : x) v = (int(random() >> 16) - 32768) / 65536.f;
    std::vector<float> hidden(n, 1.f), coeff(4*n, 0.f);
    coeff[0] = 2.f;
    coeff[n] = -1.f;
    coeff[2*n] = 5.f;
    coeff[3*n] = 2.f;
    Device w(data.size() * 2), a(x.size()*4), q(4 * blocks * 36), y(4 * rows * 4);
    Device out(rows * 4), h(n*4), r(4*n*4), order(4*4);
    w.upload(data.data(), data.size()*2);
    a.upload(x.data(), x.size()*4);
    h.upload(hidden.data(), n*4);
    r.upload(coeff.data(), 4*n*4);
    for (int e = 0; e < 4; ++e) {
        auto* cur = q.as<uint32_t>() + e*blocks*9;
        strata::kernels::quantize_q8_1_rows(a.as<float>() + e*width, 1, width, cur, nullptr);
        strata::kernels::iq_mmvq(8, w.as<uint8_t>() + e*rows*bytes, cur, y.as<float>() + e*rows,
                                 width, rows, 1, nullptr);
    }
    std::vector<float> ref(4*rows), result(rows);
    y.read(ref.data(), ref.size()*4);
    strata::kernels::quantize_q8_1_rows(a.as<float>(), 4, width, q.p, nullptr);
    for (int mode = 0; mode < 3; ++mode) {
        int* idx = mode ? order.as<int>() : nullptr;
        if (idx) {
            jt_q8_rank<<<1, 256>>>(h.as<float>(), r.as<float>(), idx, mode == 2);
            std::array<int,4> ids;
            order.read(ids.data(), 16);
            if (mode == 1 && ids != std::array<int,4>{2, 0, 3, 1})
                throw std::runtime_error("stable router ranking");
            std::sort(ids.begin(),ids.end());
            if (ids != std::array<int,4>{0, 1, 2, 3}) throw std::runtime_error("incomplete permutation");
        }
        jt_q8_down<<<rows, dim3(32,4)>>>(w.as<uint16_t>(), q.as<uint32_t>(), idx, out.as<float>(), blocks, rows);
        ck(cudaGetLastError());
        out.read(result.data(), result.size()*4);
        int mismatch = 0;
        float max_error = 0.f;
        for (int i = 0; i < rows; ++i) {
            double total = 0.;
            for (int e = 0; e < 4; ++e) total += 0.25 * double(ref[e*rows+i]);
            float expected = float(total);
            if (!std::isfinite(expected) || !std::isfinite(result[i])) throw std::runtime_error("nonfinite result");
            mismatch += std::memcmp(&expected, &result[i], 4) != 0;
            max_error = std::max(max_error, std::abs(expected - result[i]));
        }
        std::printf("device %d width %d mode %d rows %d mismatches %d max_abs %.9g\n",
                    dev, width, mode, rows, mismatch, max_error);
        if (mismatch) throw std::runtime_error("down result differs from separate matvecs");
    }
}
} // namespace

int main() {
    try {
        int count = 0, tested = 0;
        ck(cudaGetDeviceCount(&count));
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp prop{};
            ck(cudaGetDeviceProperties(&prop, i));
            const int sm = prop.major*10+prop.minor;
            if (sm != 86 && sm != 120) continue;
            ck(cudaSetDevice(i));
            std::printf("device %d %s SM%d\n",i,prop.name,sm);
            for (int width : {128, 4992}) compare(i,width);
            ++tested;
        }
        return tested ? 0 : 77;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
