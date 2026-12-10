#include "kernels.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <random>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> static T* upload(const std::vector<T>& host) {
    T* dev;
    check(cudaMalloc(&dev, host.size() * sizeof(T)));
    check(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

struct Activation {
    half2 ds;
    int8_t q[32];
};
static_assert(sizeof(Activation) == 36);

static void matrix(int rows, int cols, bool twin) {
    constexpr int period = 101, max_tokens = 7;
    const int blocks = cols / 32, stride = rows + 9;
    std::mt19937 random(3141 + cols);
    std::vector<int8_t> weights(rows * cols), x(max_tokens * cols);
    std::vector<uint16_t> scales(rows * blocks);
    std::vector<float> dx(max_tokens * blocks);
    std::vector<Activation> interleaved(max_tokens * blocks);
    for (int r = 0; r < period; ++r) {
        for (int c = 0; c < cols; ++c) weights[r * cols + c] = int(random() % 31) - 15;
        for (int b = 0; b < blocks; ++b) scales[r * blocks + b] = __half_as_ushort(__float2half((1 + random() % 4) / 16.f));
    }
    for (int r = period; r < rows; ++r) {
        std::copy_n(weights.data() + (r % period) * cols, cols, weights.data() + r * cols);
        std::copy_n(scales.data() + (r % period) * blocks, blocks, scales.data() + r * blocks);
    }
    for (int i = 0; i < max_tokens * blocks; ++i) {
        dx[i] = (1 + random() % 4) / 16.f;
        interleaved[i].ds = __floats2half2_rn(dx[i], 0.f);
        for (int k = 0; k < 32; ++k) interleaved[i].q[k] = x[i * 32 + k] = int(random() % 31) - 15;
    }
    // Dyadic scales and small integers keep every intermediate sum exact in FP32.
    std::vector<float> oracle(max_tokens * period);
    for (int t = 0; t < max_tokens; ++t)
        for (int r = 0; r < period; ++r)
            for (int b = 0; b < blocks; ++b) {
                int dot = 0;
                for (int k = 0; k < 32; ++k) dot += weights[r * cols + b * 32 + k] * x[t * cols + b * 32 + k];
                oracle[t * period + r] += dot * dx[t * blocks + b] * __half2float(__ushort_as_half(scales[r * blocks + b]));
            }
    fnx::Q8S w{upload(weights), upload(scales)};
    auto* y = upload(interleaved);
    auto* tq = upload(x);
    auto* td = upload(dx);
    if (twin) fnx::q8_twin(y, sizeof(Activation) * interleaved.size(), tq, td);
    const std::vector<float> blank(max_tokens * stride, 123456.f);
    auto* out = upload(blank);
    for (int tokens : {1, 2, 3, 4, 7}) {
        check(cudaMemcpy(out, blank.data(), blank.size() * sizeof(float), cudaMemcpyHostToDevice));
        fnx::q8s_gemv(w, rows, cols, y, out, stride, tokens, nullptr);
        std::vector<float> result(blank.size());
        check(cudaMemcpy(result.data(), out, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < max_tokens; ++t)
            for (int r = 0; r < stride; ++r) {
                float expect = t < tokens && r < rows ? oracle[t * period + r % period] : blank[t * stride + r];
                if (result[t * stride + r] != expect) {
                    std::fprintf(stderr, "%dx%d T=%d twin=%d token=%d row=%d: got %g, expected %g\n",
                                 rows, cols, tokens, twin, t, r, result[t * stride + r], expect);
                    throw std::runtime_error("mismatched Q8 output or padding");
                }
            }
    }
    if (twin) fnx::q8_untwin(y);
    for (void* p : std::vector<void*>{w.q, w.d, y, tq, td, out}) check(cudaFree(p));
}

int main() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return 77;
    bool ran = false;
    try {
        check(status);
        for (int device = 0; device < count; ++device) {
            cudaDeviceProp props{};
            check(cudaGetDeviceProperties(&props, device));
            if (props.major != 7 || props.minor != 5) continue;
            check(cudaSetDevice(device));
            for (int cols : {2560, 3072})
                for (int rows : {2560, 8192, 8203}) matrix(rows, cols, true);
            matrix(2560, 3072, false);
            matrix(2560, 2048, true);
            std::printf("SM75 dense Q8 oracle passed on CUDA device %d\n", device);
            ran = true;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return ran ? 0 : 77;
}
