#include "strata/xing4_gguf/head_gpu.hpp"

#include "strata/xing4_gguf/own.hpp"
#include "strata/xing4_gguf/own_decode.hpp"

#include <stdexcept>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strata::xing4_0 {
namespace {

constexpr int kBlock = 256;

__global__ __launch_bounds__(kBlock) void mean_streams_k(const float* __restrict__ x, float* __restrict__ out,
                                                         int n_embd, int hc, int n_tok) {
    const long long n = (long long) n_embd * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % n_embd);
        const long long t = i / n_embd;
        const float* row = x + t * (long long) hc * n_embd;
        float acc = 0.0f;
        for (int k = 0; k < hc; ++k) acc += row[(long long) k * n_embd + d];
        out[i] = acc / (float) hc;
    }
}

unsigned grid_for(long long n) {
    const long long g = (n + kBlock - 1) / kBlock;
    return (unsigned) (g < 1 ? 1 : (g > 65535 ? 65535 : g));
}

}  // namespace

std::size_t output_head_mean_scratch_bytes(int n_embd, int n_tok) {
    if (n_embd <= 0 || n_tok <= 0) return 0;
    return (std::size_t) n_embd * n_tok * sizeof(float) + xing4_0::own::act_size(n_embd, n_tok) + 64;
}

void output_head_mean(const float* streams, const float* output_norm, const void* output, int output_type,
                      int n_embd, int hc, int vocab, int n_tok, float rms_eps, float* logits, int logits_rows,
                      float* hidden_out, void* scratch, void* stream) {
    if (streams == nullptr || output_norm == nullptr || output == nullptr || scratch == nullptr || stream == nullptr ||
        (logits == nullptr && logits_rows != 0))
        throw std::invalid_argument("xing4 output_head_mean: a stream and every weight");
    if (n_embd <= 0 || hc <= 0 || vocab <= 0 || n_tok <= 0) throw std::invalid_argument("xing4 output_head_mean: extents");
    if (logits_rows < 0) logits_rows = n_tok;
    if (logits_rows > n_tok) throw std::invalid_argument("xing4 output_head_mean: too many logit rows");
    if (logits_rows != 0 && !xing4_0::own::mmvq_supported(output_type))
        throw std::invalid_argument("xing4 output_head_mean: unsupported output weight type");

    char* p = static_cast<char*>(scratch);
    float* reduced = reinterpret_cast<float*>(p);
    p += ((std::size_t) n_embd * n_tok * sizeof(float) + 15) & ~(std::size_t) 15;
    void* q8 = p;

    mean_streams_k<<<grid_for((long long) n_embd * n_tok), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        streams, reduced, n_embd, hc, n_tok);
    xing4_0::own::rms_norm_weighted_wide(reduced, output_norm, n_tok, n_embd, rms_eps, stream);
    if (hidden_out != nullptr &&
        cudaMemcpyAsync(hidden_out, reduced, (std::size_t) n_embd * n_tok * sizeof(float),
                        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)) != cudaSuccess)
        throw std::runtime_error("xing4 output_head_mean: the hidden copy failed");
    if (logits_rows != 0) {
        const float* tail = reduced + (std::size_t) (n_tok - logits_rows) * n_embd;
        xing4_0::own::quantize_act(tail, q8, n_embd, logits_rows, stream);
        xing4_0::own::mmvq(output_type, output, q8, logits, n_embd, vocab, logits_rows, stream);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("xing4 output_head_mean: ") + cudaGetErrorString(e));
}

}  // namespace strata::xing4_0
