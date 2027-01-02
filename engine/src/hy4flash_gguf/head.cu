// src/hy4flash_gguf/head.cu - the graph's two ends: the token embedding into the 4 streams, and the output head.
//
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/ihc.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/peer_tier.hpp"

#include "strata/kernels/elementwise.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/hy4flash_gguf/wide_verify_w32.hpp"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include "strata/hy4flash_gguf/vhead_bitplane.hpp"
#endif

#include <stdexcept>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace strata::hy4_flash {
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

    // Under STRATA_HY4_FLASH_FUSED_LAUNCH=1, collapse n_tok dequant_f32 launches + broadcast_streams_k into 1 launch.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (n_tok > 1) &&
                           (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cap_status) == cudaSuccess) &&
                           (cap_status != cudaStreamCaptureStatusNone);
    if (own::fused_launch_enabled() && !capturing) {
        for (int t = 0; t < n_tok; ++t) {
            if (tokens[t] < 0) throw std::invalid_argument("embed_tokens: a negative token id");
        }
        const int32_t* d_ids = nullptr;
        if (n_tok > 1) {
            if (cudaMemcpyAsync(scratch, tokens, (std::size_t) n_tok * sizeof(int32_t),
                                cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)) != cudaSuccess)
                throw std::runtime_error("embed_tokens: token id upload failed");
            d_ids = static_cast<const int32_t*>(scratch);
        }
        if (!own::dequant_f32_gather_broadcast(type, token_embd, d_ids, tokens[0], n_tok, n_embd, hc, out, stream))
            throw std::invalid_argument("embed_tokens: unsupported embedding weight type " + std::to_string(type));
    } else {
        // One dequantise per token into the scratch: a row of a 120,832-row quantised table, so a gather kernel
        // would have to know the quantisation, while dequant_f32's row0 slice already does.
        float* rows = static_cast<float*>(scratch);
        for (int t = 0; t < n_tok; ++t) {
            if (tokens[t] < 0) throw std::invalid_argument("embed_tokens: a negative token id");
            if (!own::dequant_f32(type, token_embd, tokens[t], 1, n_embd, rows + (std::size_t) t * n_embd, stream))
                throw std::invalid_argument("embed_tokens: unsupported embedding weight type " + std::to_string(type));
        }
        // Then the broadcast into all hc streams, reading the scratch and writing `out` - so no element is read
        // after being overwritten, which an in-place version would have had to reason about.
        broadcast_streams_k<<<grid_for((long long) n_embd * hc * n_tok), kBlock, 0,
                              static_cast<cudaStream_t>(stream)>>>(rows, out, n_embd, hc, n_tok);
    }

    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("embed_tokens: ") + cudaGetErrorString(e));
}

std::size_t output_head_scratch_bytes(int n_embd, int hc, int vocab, int n_tok) {
    if (n_tok <= 0) return 0;
    const std::size_t f = sizeof(float);
    std::size_t b = hc_scratch_bytes(n_embd * hc, n_tok);        // the reduce's own norm + Q8_1
    b += (std::size_t) hc * n_tok * f;                            // the mixes
    b += (std::size_t) hc * n_tok * f;                            // the pre gate
    b += (std::size_t) n_embd * n_tok * f;                        // the reduced hidden
    b += own::act_size(n_embd, n_tok);               // for the LM head
    return b + 256;
}

void output_head(const float* x, const void* hc_fn, int hc_fn_type, const float* hc_scale,
                 const float* hc_base, const float* output_norm, const void* output, int output_type,
                 int n_embd, int hc, int vocab, int n_tok, float rms_eps, float hc_eps, float* logits,
                 void* scratch, void* stream, MatCtx* mc, float* hidden_out, int logits_rows,
                 float* export_hidden, int export_rows,
                 const PeerExpertTier* peer_lm, bool peer_lm_decode,
                 own::VheadBitplaneHandle* vhead, std::int32_t* vhead_tokens_out, float* vhead_scores_out) {
    const bool use_peer_lm = (peer_lm != nullptr && peer_lm->has_lm_head_tp());
    const bool use_vhead_fast = (vhead != nullptr && vhead_tokens_out != nullptr && !use_peer_lm &&
                                 logits_rows != 0 && (logits_rows < 0 ? n_tok : logits_rows) >= 1 &&
                                 (logits_rows < 0 ? n_tok : logits_rows) <= 16);
    if (x == nullptr || hc_fn == nullptr || hc_scale == nullptr || hc_base == nullptr ||
        output_norm == nullptr || (!use_peer_lm && output == nullptr) ||
        (!use_vhead_fast && logits == nullptr && logits_rows != 0) || scratch == nullptr ||
        stream == nullptr)
        throw std::invalid_argument("output_head: a stream and every weight");
    if (n_embd <= 0 || hc <= 0 || vocab <= 0 || n_tok <= 0)
        throw std::invalid_argument("output_head: positive extents");

    char* p = static_cast<char*>(scratch);
    auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += (bytes + 15) & ~(std::size_t) 15;
        return at;
    };
    const std::size_t f = sizeof(float);
    void* hc_sc = take(hc_scratch_bytes(n_embd * hc, n_tok));
    float* mixes = (float*) take((std::size_t) hc * n_tok * f);
    float* pre = (float*) take((std::size_t) hc * n_tok * f);
    float* reduced = (float*) take((std::size_t) n_embd * n_tok * f);
    void* q8 = take(own::act_size(n_embd, n_tok));

    // The final residual reduction uses only the pre-mix coefficients.
    hc_pre(x, hc_fn, hc_scale, hc_base, n_embd, hc, n_tok, /*n_out=*/hc, rms_eps, hc_eps,
           /*magnitude=*/0.f, hc_sc, mixes, pre, /*post=*/nullptr, reduced, stream, mc, hc_fn_type);

    if (export_hidden != nullptr && (export_rows < 1 || export_rows > n_tok))
        throw std::invalid_argument("output_head: export_rows outside the rows computed");
    const bool need_logits = logits_rows != 0;
    const int lrows = logits_rows < 0 ? n_tok : logits_rows;
    if (need_logits && lrows > n_tok) throw std::invalid_argument("output_head: too many logit rows");

    const bool fuse_nq = own::fused_norm_quant_enabled() && need_logits && !use_peer_lm && !use_vhead_fast && output_type != 30;
    if (fuse_nq) {
        const int prefix = n_tok - lrows;
        const bool need_f32 = hidden_out != nullptr || export_hidden != nullptr;
        if (need_f32 && prefix > 0 && (hidden_out != nullptr || export_rows > lrows))
            own::rms_norm_weighted_wide(reduced, output_norm, prefix, n_embd, rms_eps, stream);
        float* tail = reduced + (std::size_t) prefix * n_embd;
        own::rms_norm_quantize_act(tail, output_norm, need_f32 ? tail : nullptr, q8, lrows, n_embd, rms_eps, stream);
    } else {
        own::rms_norm_weighted_wide(reduced, output_norm, n_tok, n_embd, rms_eps, stream);
    }
    if (hidden_out)
        cudaMemcpyAsync(hidden_out, reduced, (std::size_t) n_embd * n_tok * sizeof(float),
                        cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream));
    if (export_hidden != nullptr) {
        if (cudaMemcpyAsync(export_hidden, reduced + (std::size_t) (n_tok - export_rows) * n_embd,
                            (std::size_t) export_rows * n_embd * f, cudaMemcpyDeviceToDevice,
                            static_cast<cudaStream_t>(stream)) != cudaSuccess)
            throw std::runtime_error("output_head: the hidden export copy failed");
    }
    if (!need_logits) return;
    reduced += (std::size_t) (n_tok - lrows) * n_embd;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (use_vhead_fast &&
        own::vhead_bitplane_argmax_f32(vhead, reduced, lrows, vhead_tokens_out, stream, vhead_scores_out)) {
        const auto e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("output_head(vhead): ") + cudaGetErrorString(e));
        return;
    }
#endif
    if (use_peer_lm) {
        if (peer_lm_decode && lrows == 1) {
            peer_lm->lm_head_decode(reduced, logits, stream);
        } else {
            if (!peer_lm->lm_head_prefill(reduced, logits, lrows, stream))
                throw std::runtime_error("output_head: peer lm_head_prefill failed");
        }
    } else {
        if (!fuse_nq && output_type != 30) own::quantize_act(reduced, q8, n_embd, lrows, stream);
        // Keep the output head on the matvec path to bound workspace use.
        if (output_type == 30) {
            // C11: Single-read BF16 LM-head over W=9..32 wide verify rows (4x less output.weight HBM traffic!).
            if (lrows >= 9 && lrows <= own::kWideMaxTokens &&
                own::wide_verify_logits_bf16(reduced, static_cast<const uint16_t*>(output), logits,
                                             n_embd, vocab, lrows, stream)) {
                // handled by C11 wide_verify_logits_bf16
            } else {
                own::bf16_gemv_cols(reduced, static_cast<const uint16_t*>(output), logits,
                                                n_embd, vocab, lrows, stream);
            }
        } else
            own::mmvq(output_type, output, q8, logits, n_embd, vocab, lrows, stream);
    }

    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("output_head: ") + cudaGetErrorString(e));
}

}  // namespace strata::hy4_flash
