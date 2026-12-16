#include <cuda_runtime.h>
#include <math_constants.h>
#include "backend.hpp"
#include <vector>

namespace dense {
namespace {
constexpr int threads = 128;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
// Restore the calling application's active device even when an API call fails.
struct Device {
    int previous;
    bool changed;
    explicit Device(int id) {
        check(cudaGetDevice(&previous));
        changed = id != previous;
        if (changed) check(cudaSetDevice(id));
    }
    ~Device() { if (changed) cudaSetDevice(previous); }
};

template<bool Max = false>
__device__ float reduce(float value) {
    __shared__ float scratch[threads / 32];
    const int lane = threadIdx.x % 32;
    for (int d = 16; d; d /= 2) {
        const float peer = __shfl_down_sync(0xffffffff, value, d);
        value = Max ? fmaxf(value, peer) : value + peer;
    }
    if (!lane) scratch[threadIdx.x / 32] = value;
    __syncthreads();
    value = scratch[0];
#pragma unroll
    for (int i = 1; i < threads / 32; ++i) value = Max ? fmaxf(value, scratch[i]) : value + scratch[i];
    __syncthreads();
    return value;
}

__global__ void orthogonalize(float *x, const float *u, int n, float alpha) {
    float dot = 0;
    for (int i = threadIdx.x; i < n; i += threads) dot += u[i] * x[i];
    const float scale = alpha * reduce(dot);
    for (int i = threadIdx.x; i < n; i += threads) x[i] -= scale * u[i];
}

template<int Type>
__global__ void gather(Matrix w, int row, float *y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.cols) y[i] = unpack<Type>(w.data + w.stride * row, i);
}

template<int Type>
__global__ void matvec(Matrix w, const float *x, float *y, bool residual) {
    const int row = blockIdx.x * (threads / 32) + threadIdx.x / 32;
    if (row >= w.rows) return;
    const uint8_t *bytes = w.data + size_t(row) * w.stride;
    const int lane = threadIdx.x % 32;
    float dot = 0;
    for (int i = lane; i < w.cols; i += 32) dot = fmaf(x[i], unpack<Type>(bytes, i), dot);
    for (int d = 16; d; d /= 2) dot += __shfl_down_sync(0xffffffff, dot, d);
    if (!lane) y[row] = dot + (residual ? y[row] : 0.0f);
}

template<int Type>
__global__ void normalize(Matrix w, const float *x, float *y, float eps) {
    const int offset = blockIdx.x * w.cols;
    float ss = 0;
    for (int i = threadIdx.x; i < w.cols; i += threads) ss = fmaf(x[offset+i], x[offset+i], ss);
    const float scale = rsqrtf(reduce(ss) / w.cols + eps);
    for (int i = threadIdx.x; i < w.cols; i += threads)
        y[offset+i] = x[offset+i] * scale * unpack<Type>(w.data, i);
}

__global__ void rotate(float *x, int width, int pos, float base) {
    x += blockIdx.x * width;
    const int pairs = width / 2;
    for (int j = threadIdx.x; j < pairs; j += threads) {
        float cos_theta, sin_theta;
        sincosf(pos * powf(base, -float(j) / pairs), &sin_theta, &cos_theta);
        const float a = x[j], b = x[j + pairs];
        x[j] = a * cos_theta - b * sin_theta;
        x[j + pairs] = a * sin_theta + b * cos_theta;
    }
}

__global__ void query_keys(sd_config c, const float *q, const float *k, int length, float *scores) {
    const int h = blockIdx.y;
    const int j = blockIdx.x * (threads / 32) + threadIdx.x / 32;
    if (j >= length) return;
    const int lane = threadIdx.x % 32;
    q += h * c.head_dim;
    k += (size_t(j) * c.kv_heads + h / (c.heads / c.kv_heads)) * c.head_dim;
    float value = 0;
    for (int i = lane; i < c.head_dim; i += 32) value = fmaf(q[i], k[i], value);
    for (int d = 16; d; d /= 2) value += __shfl_down_sync(0xffffffff, value, d);
    if (!lane) scores[h * length + j] = value * rsqrtf(float(c.head_dim));
}

__global__ void mix_values(sd_config c, const float *v, int length, float *scores, float *y) {
    const int h = blockIdx.x;
    const int stride = c.kv_heads * c.head_dim;
    scores += h * length;
    v += h / (c.heads / c.kv_heads) * c.head_dim;
    float best = -CUDART_INF_F;
    for (int j = threadIdx.x; j < length; j += threads) best = fmaxf(best, scores[j]);
    best = reduce<true>(best);
    float total = 0;
    for (int j = threadIdx.x; j < length; j += threads) total += (scores[j] = expf(scores[j] - best));
    total = reduce(total);
    for (int i = threadIdx.x; i < c.head_dim; i += threads) {
        float accum = 0;
        for (int j = 0; j < length; ++j) accum = fmaf(scores[j], v[size_t(j) * stride + i], accum);
        y[h * c.head_dim + i] = accum / total;
    }
}

__global__ void activate(float *gate, const float *up, int n) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n) gate[i] = gate[i] * up[i] / (1.0f + expf(-gate[i]));
}

class Gpu final : public Backend {
    int id;
    cudaStream_t stream{};
    std::vector<void *> allocations;
public:
    Gpu(int device, size_t required) : id(device) {
        Device current(id);
        size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        // Keep room for CUDA bookkeeping and allocation granularity. Another
        // process can still allocate concurrently, so also check every malloc.
        constexpr size_t reserve = 128u * 1024u * 1024u;
        if (free_bytes <= reserve || required > free_bytes - reserve)
            throw std::runtime_error("insufficient device memory for weights, history and scratch");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~Gpu() override {
        int prev = -1;
        cudaGetDevice(&prev);
        if (cudaSetDevice(id) == cudaSuccess) {
            cudaStreamSynchronize(stream);
            for (void *ptr : allocations) cudaFree(ptr);
            cudaStreamDestroy(stream);
        }
        if (prev >= 0) cudaSetDevice(prev);
    }
private:
    void *allocate(size_t n) override {
        Device current(id);
        allocations.push_back(nullptr);
        check(cudaMalloc(&allocations.back(), n));
        return allocations.back();
    }
    void upload(void *to, const void *from, size_t n) override {
        Device current(id);
        check(cudaMemcpyAsync(to, from, n, cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }
    void download(float *to, const float *from, int count) override {
        Device current(id);
        check(cudaMemcpyAsync(to, from, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    }
    void row(Matrix m, int index, float *y) override {
        Device current(id);
        dispatch(m.type, [&](auto t) {
            gather<decltype(t)::value><<<(m.cols + threads - 1) / threads, threads, 0, stream>>>(m, index, y);
        });
        check(cudaGetLastError());
    }
    void project(Matrix m, const float *x, float *y, bool residual) override {
        Device current(id);
        dispatch(m.type, [&](auto t) {
            matvec<decltype(t)::value><<<(m.rows + 3) / 4, threads, 0, stream>>>(m, x, y, residual);
        });
        check(cudaGetLastError());
    }
    void norm(Matrix weight, const float *x, float *y, float eps, int heads) override {
        Device current(id);
        dispatch(weight.type, [&](auto t) {
            normalize<decltype(t)::value><<<heads, threads, 0, stream>>>(weight, x, y, eps);
        });
        check(cudaGetLastError());
    }
    void rope(float *x, int heads, int width, int pos, float base) override {
        Device current(id);
        rotate<<<heads, threads, 0, stream>>>(x, width, pos, base);
        check(cudaGetLastError());
    }
    void attend(sd_config c, const float *q, const float *k, const float *v,
                int length, float *scores, float *out) override {
        Device current(id);
        query_keys<<<dim3((length + 3) / 4, c.heads), threads, 0, stream>>>(c, q, k, length, scores);
        check(cudaGetLastError());
        mix_values<<<c.heads, threads, 0, stream>>>(c, v, length, scores, out);
        check(cudaGetLastError());
    }
    void remove_component(float *x, const float *u, int n, float alpha) override {
        Device current(id);
        orthogonalize<<<1, threads, 0, stream>>>(x, u, n, alpha);
        check(cudaGetLastError());
    }
    void swiglu(float *gate, const float *up, int n) override {
        Device current(id);
        activate<<<(n + threads - 1) / threads, threads, 0, stream>>>(gate, up, n);
        check(cudaGetLastError());
    }
};
} // namespace
std::unique_ptr<Backend> cuda(int device, size_t required) { return std::make_unique<Gpu>(device, required); }
} // namespace dense
