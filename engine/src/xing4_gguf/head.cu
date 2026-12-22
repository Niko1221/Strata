// src/xing4_gguf/head.cu - the token embedding into the Hyper-Connection streams.
#include "strata/xing4_gguf/attention.hpp"

#include "strata/xing4_gguf/own.hpp"
#include "strata/xing4_gguf/own_decode.hpp"

#include <stdexcept>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(__STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strata::xing4_0 {
namespace {

constexpr int kBlock = 256;

/// out[d, h, t] = row[d, t] for every stream h: the reference's hc_init is a BROADCAST of one embedding into
/// all hc streams, not a per-stream projection.
__global__ __launch_bounds__(kBlock) void broadcast_streams_k(const float* __restrict__ rows,
                                                              float* __restrict__ out, int n_embd, int hc,
                                                              int n_tok) {
    const long long n = (long long) n_embd * hc * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % n_embd);
        const long long rest = i / n_embd;
        const long long t = rest / hc;
        out[i] = rows[t * n_embd + d];
    }
}

unsigned grid_for(long long n) {
    const long long g = (n + kBlock - 1) / kBlock;
    return (unsigned) (g < 1 ? 1 : (g > 65535 ? 65535 : g));
}

}  // namespace

std::size_t embed_tokens_scratch_bytes(int n_embd, int n_tok) {
    return n_tok > 0 ? (std::size_t) n_embd * n_tok * sizeof(float) + 64 : 0;
}

void embed_tokens(const void* token_embd, int type, const int32_t* tokens, int n_embd, int hc, int n_tok,
                  float* out, void* scratch, void* stream) {
    if (token_embd == nullptr || tokens == nullptr || out == nullptr || scratch == nullptr ||
        stream == nullptr)
        throw std::invalid_argument("embed_tokens: a stream and non-null buffers");
    if (n_embd <= 0 || hc <= 0 || n_tok <= 0) throw std::invalid_argument("embed_tokens: positive extents");

    // One dequantise per token into the scratch: a row of a 120,832-row quantised table, so a gather kernel
    // would have to know the quantisation, while dequant_f32's row0 slice already does.
    float* rows = static_cast<float*>(scratch);
    for (int t = 0; t < n_tok; ++t) {
        if (tokens[t] < 0) throw std::invalid_argument("embed_tokens: a negative token id");
        own::dequant_f32(type, token_embd, tokens[t], 1, n_embd, rows + (std::size_t) t * n_embd, stream);
    }
    // Then the broadcast into all hc streams, reading the scratch and writing `out` - so no element is read
    // after being overwritten, which an in-place version would have had to reason about.
    broadcast_streams_k<<<grid_for((long long) n_embd * hc * n_tok), kBlock, 0,
                          static_cast<cudaStream_t>(stream)>>>(rows, out, n_embd, hc, n_tok);

    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("embed_tokens: ") + cudaGetErrorString(e));
}

}  // namespace strata::xing4_0
