// The CUDA side of the opt-in Xing4 device sampler (see include/strata/xing4_gguf/gpu_sampler.hpp).
// Clean-room after src/hy4flash_gguf/gpu_sampler.cu: prepare (penalty + temperature + excluded), a
// CUB descending radix sort, an exp/sum/cut/draw chain, all on one private stream. The RNG is the
// host Sampler's splitmix64 sequence, so a fixed seed picks the same tokens on either path up to
// the last bits of the reduced sums.
#include "../../src/hy4flash_gguf/cub_msvc12.h"   // first: before any header that can include CUB
#include "strata/xing4_gguf/gpu_sampler.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace strata::xing4_0 {
namespace {

void checked(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("xing4 GPU sampler: ") + cudaGetErrorString(e));
}

struct Buf {
    void* p = nullptr;
    std::size_t bytes = 0;
    ~Buf() {
        if (p) cudaFree(p);
    }
    void reserve(std::size_t n) {
        if (n <= bytes) return;
        if (p) checked(cudaFree(p));
        p = nullptr;
        bytes = 0;
        checked(cudaMalloc(&p, n));
        bytes = n;
    }
    template <class T>
    T* as() {
        return static_cast<T*>(p);
    }
};

// Penalty, temperature and the excluded token in one pass; the sort's input.
__global__ void prepare_k(const float* __restrict__ logits, float* __restrict__ keys, int* __restrict__ ids,
                          int n, const int* __restrict__ history, int hn, SamplerConfig c, int* bad) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float x = logits[i];
        if (!isfinite(x)) atomicExch(bad, 1);
        if (c.repeat_penalty != 1.f)
            for (int j = 0; j < hn; ++j)
                if (history[j] == i) {
                    // llama.cpp's rule: divide a positive logit, multiply a negative one.
                    x = x > 0.f ? __fdiv_rn(x, c.repeat_penalty) : __fmul_rn(x, c.repeat_penalty);
                    break;
                }
        if (c.temperature > 0.f && c.temperature != 1.f) x = __fdiv_rn(x, c.temperature);
        keys[i] = (i == c.excluded_token) ? -CUDART_INF_F : x;
        ids[i] = i;
    }
}

__global__ void exp_k(const float* __restrict__ sorted, float* __restrict__ probs,
                      double* __restrict__ scan_in, int k) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += blockDim.x * gridDim.x)
        scan_in[i] = (double) (probs[i] = expf(__fsub_rn(sorted[i], sorted[0])));
}

__global__ void normalize_k(float* __restrict__ probs, double* __restrict__ input,
                            const double* __restrict__ prefix, int k, const int* keep) {
    const int n = keep ? *keep : k;
    const double sum = prefix[n - 1];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += blockDim.x * gridDim.x)
        input[i] = i < n ? (double) (probs[i] = (float) ((double) probs[i] / sum)) : 0.;
}

__global__ void cutoff_k(const double* __restrict__ prefix, int k, float top_p, int* keep) {
    if (threadIdx.x || blockIdx.x) return;
    int lo = 0, hi = k;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (prefix[mid] < (double) top_p) lo = mid + 1;
        else hi = mid;
    }
    *keep = min(k, lo + 1);
}

// One thread: the same splitmix64 draw as the host, then a binary search on the inclusive sums.
__global__ void draw_k(const double* __restrict__ prefix, const int* __restrict__ ids, int k,
                       const int* keep, unsigned long long* rng, const int* bad, int* out) {
    if (threadIdx.x || blockIdx.x) return;
    if (*bad) { *out = -1; return; }
    if (keep) k = *keep;
    *rng += 0x9e3779b97f4a7c15ull;
    unsigned long long z = *rng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    const float u = (float) ((double) (z >> 11) * (1.0 / 9007199254740992.0));
    int lo = 0, hi = k;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (prefix[mid] <= (double) u) lo = mid + 1;
        else hi = mid;
    }
    *out = ids[min(lo, k - 1)];
}

}  // namespace

struct GpuSampler::Impl {
    cudaStream_t stream = nullptr;
    SamplerConfig config;
    Buf keys[2], ids[2], probs, sort_tmp, scan_tmp, scan_in, prefix, keep, history, rng, result, bad;

    Impl() {
        checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        rng.reserve(8);
        result.reserve(4);
        bad.reserve(4);
    }
    ~Impl() {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }

    void reserve(int n) {
        for (int i = 0; i < 2; ++i) {
            keys[i].reserve((std::size_t) n * 4);
            ids[i].reserve((std::size_t) n * 4);
        }
        probs.reserve((std::size_t) n * 4);
        std::size_t bytes = 0;
        checked(cub::DeviceRadixSort::SortPairsDescending(nullptr, bytes, keys[0].as<float>(),
                                                          keys[1].as<float>(), ids[0].as<int>(),
                                                          ids[1].as<int>(), n, 0, 32, stream));
        sort_tmp.reserve(bytes);
        checked(cub::DeviceScan::InclusiveSum(nullptr, bytes, scan_in.as<double>(), prefix.as<double>(),
                                              n, stream));
        scan_tmp.reserve(bytes);
    }

    void enqueue(const float* logits, int n, const std::int32_t* hist, int hn);
};

GpuSampler::GpuSampler() : impl_(new Impl) {}
GpuSampler::~GpuSampler() = default;

void GpuSampler::configure(const SamplerConfig& c) {
    impl_->config = c;
    std::uint64_t seed = c.seed;
    if (!seed)
        seed = (std::uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * 0x2545f491ull;
    checked(cudaMemcpyAsync(impl_->rng.p, &seed, 8, cudaMemcpyHostToDevice, impl_->stream));
    checked(cudaStreamSynchronize(impl_->stream));
}

std::int32_t GpuSampler::pick(const float* logits, std::int32_t n, const std::vector<std::int32_t>& h) {
    Impl& s = *impl_;
    if (!logits || n <= 0) return -1;
    const int hn = s.config.repeat_penalty != 1.f
                       ? std::min<int>(std::max(0, s.config.repeat_last), (int) h.size())
                       : 0;
    if (hn) {
        s.history.reserve((std::size_t) hn * 4);
        checked(cudaMemcpyAsync(s.history.p, h.data() + (h.size() - hn), (std::size_t) hn * 4,
                                cudaMemcpyHostToDevice, s.stream));
    }
    s.enqueue(logits, n, s.history.as<int>(), hn);
    checked(cudaGetLastError());
    std::int32_t out = -1;
    checked(cudaMemcpyAsync(&out, s.result.p, 4, cudaMemcpyDeviceToHost, s.stream));
    checked(cudaStreamSynchronize(s.stream));
    return out;
}

void* GpuSampler::stream() const { return impl_->stream; }

void GpuSampler::Impl::enqueue(const float* logits, int n, const std::int32_t* hist, int hn) {
    reserve(n);
    scan_in.reserve((std::size_t) n * 8);
    prefix.reserve((std::size_t) n * 8);
    keep.reserve(4);
    checked(cudaMemsetAsync(bad.p, 0, 4, stream));
    prepare_k<<<(n + 255) / 256, 256, 0, stream>>>(logits, keys[0].as<float>(), ids[0].as<int>(), n, hist,
                                                   hn, config, bad.as<int>());
    std::size_t bytes = 0;
    checked(cub::DeviceRadixSort::SortPairsDescending(nullptr, bytes, keys[0].as<float>(),
                                                      keys[1].as<float>(), ids[0].as<int>(),
                                                      ids[1].as<int>(), n, 0, 32, stream));
    sort_tmp.reserve(bytes);
    // CUB's stable sort keeps the ascending token id among equal keys: the host comparator's tie order.
    checked(cub::DeviceRadixSort::SortPairsDescending(sort_tmp.p, bytes, keys[0].as<float>(),
                                                      keys[1].as<float>(), ids[0].as<int>(),
                                                      ids[1].as<int>(), n, 0, 32, stream));
    const int k = config.top_k > 0 ? std::min(n, config.top_k) : n;
    scan_in.reserve((std::size_t) k * 8);
    prefix.reserve((std::size_t) k * 8);
    std::size_t scan_bytes = 0;
    checked(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, scan_in.as<double>(), prefix.as<double>(), k,
                                          stream));
    scan_tmp.reserve(scan_bytes);
    const auto scan = [&] {
        checked(cub::DeviceScan::InclusiveSum(scan_tmp.p, scan_bytes, scan_in.as<double>(),
                                              prefix.as<double>(), k, stream));
    };
    exp_k<<<(k + 255) / 256, 256, 0, stream>>>(keys[1].as<float>(), probs.as<float>(), scan_in.as<double>(), k);
    scan();
    normalize_k<<<(k + 255) / 256, 256, 0, stream>>>(probs.as<float>(), scan_in.as<double>(),
                                                     prefix.as<double>(), k, nullptr);
    scan();
    if (config.top_p < 1.f) {
        cutoff_k<<<1, 1, 0, stream>>>(prefix.as<double>(), k, config.top_p, keep.as<int>());
        normalize_k<<<(k + 255) / 256, 256, 0, stream>>>(probs.as<float>(), scan_in.as<double>(),
                                                         prefix.as<double>(), k, keep.as<int>());
        scan();
    }
    draw_k<<<1, 1, 0, stream>>>(prefix.as<double>(), ids[1].as<int>(), k,
                                config.top_p < 1.f ? keep.as<int>() : nullptr, rng.as<unsigned long long>(),
                                bad.as<int>(), result.as<int>());
    checked(cudaGetLastError());
}

}  // namespace strata::xing4_0
