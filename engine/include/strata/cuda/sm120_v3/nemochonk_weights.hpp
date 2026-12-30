#pragma once
// nemochonk_weights.hpp — where the weights of NemoChonk-Nano-95B-A7B lie on the GPU: one plain struct per block, filled by load_nemochonk() in nemochonk_load.cuh.
// The counterpart of qwen4_weights.hpp. Plain C++, only pointers and numbers.
//
// Every pointer is device memory; the factors of the residual streams are plain numbers on the host, because the kernels take them as launch parameters. The
// bytes are those of the GGUF file; `type` is the file's type number. A matrix starts at a multiple of 256 bytes and memory behind it is readable. Matrices that
// the file has in pieces, of the same type and with the same x, lie directly behind each other as one matrix: the comment says which rows are which.
#include <cstddef>
#include <cstdint>

namespace strata::nemochonk {

constexpr int kBlocks = 40, kHidden = 3072, kStreams = 3, kVocab = 262144;
constexpr int kExperts = 512, kTopK = 10, kLatent = 768, kExpertDim = 4096, kDenseDim = 12288;
constexpr int kQueryRows = 3072, kKeyRows = 9216, kValueRows = 4608, kGateRows = 1536;  // linear attention: 24 x 128, 3 x 24 x 128, 3 x 24 x 64, 24 x 64
constexpr int kLinearBlocks = 32, kSparseBlocks = 8, kExpertBlocks = 28;

// Type numbers in the file that occur in the public IQ builds.
constexpr std::uint32_t kF32 = 0, kQ8_0 = 8, kQ4_K = 12, kIQ2_XXS = 16, kIQ2_XS = 17, kIQ3_XXS = 18, kIQ1_S = 19, kIQ3_S = 21, kIQ2_S = 22, kIQ4_XS = 23, kIQ1_M = 29, kBF16 = 30;
inline const char* type_name(std::uint32_t t) {
    return t == kF32 ? "F32" : t == kQ8_0 ? "Q8_0" : t == kQ4_K ? "Q4_K" : t == kIQ2_XXS ? "IQ2_XXS" : t == kIQ2_XS ? "IQ2_XS" : t == kIQ3_XXS ? "IQ3_XXS" : t == kIQ1_S ? "IQ1_S" : t == kIQ3_S ? "IQ3_S"
         : t == kIQ2_S ? "IQ2_S" : t == kIQ4_XS ? "IQ4_XS" : t == kIQ1_M ? "IQ1_M" : t == kBF16 ? "BF16" : "?";
}

struct Matrix {
    const std::uint8_t* data;  // N rows of K weights
    std::uint32_t type;
    int N, K;
};
struct Experts {
    const std::uint8_t* const* ptr;  // [512] in device memory: the matrix of every expert
    std::uint32_t type;
    int N, K, count;
};
// H_s = mix_s * H_s + write_s * y, final factors as in the file
struct Write { float mix[kStreams], write[kStreams]; };

enum class FeedForward : unsigned char { kNone, kDense, kExperts };

struct Block {
    bool linear;                      // true: gated delta product (32 blocks), false: sparse attention (blocks 3, 7, 12, 17, 22, 27, 32, 36)
    FeedForward ffn;                  // dense: 0, 1, 38, 39; none: 2, 6, 11, 16, 21, 26, 31, 35; experts: the other 28

    // Residual streams. x = rms(sum_s read_s * H_s) * norm
    float attn_read[kStreams], ffn_read[kStreams], moe_read[kStreams];  // moe_read: at the START of the block, in front of the write of the attention
    Write attn_write, ffn_write;
    const float *attn_norm, *ffn_norm, *moe_norm;      // [3072]

    // Attention: y = output * mixer(x_att). Linear blocks
    Matrix q, k, v, gate;             // 3072, 9216, 4608, 1536 x 3072; k, v: update (0..2) first, then head. In sparse blocks q is 4096 x 3072 and the others are null
    Matrix beta_alpha;                // 96 x 3072, BF16: rows 0..71 beta (update first, then head), 72..95 alpha
    Matrix output;                    // 3072 x 1536 (linear), 3072 x 4096 (sparse)
    const float *conv, *a, *dt, *ssm_norm;             // [16896][4] oldest token first, channels q, k, v; [24] already -exp(A_log); [24]; [1536]
    // Sparse blocks
    Matrix kv_index;                  // 640 x 3072, BF16: rows 0..255 k, 256..511 v, 512..639 indexer k. They read x_att
    Matrix index_q;                   // 512 x 3072, BF16: 4 heads x 128. Reads LayerNorm(x_att; index_q_norm, index_q_bias)
    Matrix index_weight;              // 4 x 3072, F32: weight of each index head, any sign. Reads x_att
    const float *index_q_norm, *index_q_bias, *index_k_norm, *index_k_bias;  // [3072], [3072], [128], [128]

    // Feed-forward part. Dense block: down(act(up x_ffn)). With experts: shared expert down(act(up x_ffn)) + routed
    Matrix up, down;                  // 12288 x 3072 and 3072 x 12288 (dense), 4096 x 3072 and 3072 x 4096 (shared expert)
    Matrix router;                    // 512 x 3072, F32. Reads x_moe
    const float* router_bias;         // [512]: added to the score for the choice only
    Matrix latent_down, latent_up;    // 768 x 3072 (reads x_moe) and 3072 x 768 (reads rms(R) * routed_norm)
    const float* routed_norm;         // [768]
    Experts experts_up, experts_down; // 4096 x 768 and 768 x 4096 per expert
};

struct Weights {
    Block block[kBlocks];
    Matrix embedding;                 // 262144 x 3072, BF16
    float head_read[kStreams];
    const float* out_norm;            // [3072]
    Matrix output;                    // 262144 x 3072
    std::size_t bytes;                // device memory of all weights
};

constexpr float kNormEps = 1e-5f, kIndexEps = 1e-6f, kUnitEps = 1e-6f;
constexpr float kRoutedScale = 3.16f, kActivationLimit = 16.0f;

}  // namespace strata::nemochonk
