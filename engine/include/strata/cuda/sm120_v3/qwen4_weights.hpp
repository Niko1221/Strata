#pragma once
// qwen4_weights.hpp — where the weights of Qwen4-35B-A3B lie on the GPU: one plain struct per layer, filled by load_qwen4() in qwen4_load.cuh.
// Shared by the simple decoder of Task 23 and the fast one of Task 26b. Plain C++, only pointers and numbers.
//
// Every pointer is device memory. The bytes are those of the GGUF file; `type` is the file's type number. A matrix starts at a multiple of 256 bytes and
// memory behind it is readable. Matrices that the file has in pieces but that read the same x lie directly behind each other as one matrix: `rows` says which.
// Norms are in the form of the file (1 + w for q, k, indexer, residual streams and n-gram; the plain factor for ssm_norm): multiply, never add 1.
#include <cstddef>
#include <cstdint>

namespace strata::qwen4 {

constexpr int kLayers = 40, kHidden = 2048, kStreams = 4, kVocab = 248320;
constexpr int kExperts = 256, kTopK = 8, kExpertDim = 512;

// Type numbers in the file that occur in the public IQ builds.
constexpr std::uint32_t kF32 = 0, kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kIQ2_XXS = 16, kIQ2_XS = 17, kIQ3_XXS = 18, kIQ1_S = 19, kIQ3_S = 21, kIQ2_S = 22, kIQ4_XS = 23, kIQ1_M = 29, kBF16 = 30;

struct Matrix {
    const std::uint8_t* data;  // N rows of K weights
    std::uint32_t type;
    int N, K;
};
struct Experts {
    const std::uint8_t* const* ptr;  // [256] in device memory: the matrix of every expert
    std::uint32_t type;
    int N, K, count;
};

struct Layer {
    bool linear;                      // true: linear attention (30 layers), false: sparse attention (layers 3, 7, ..., 39)

    // Residual streams, in front of the attention and in front of the feed-forward part
    Matrix attn_down, ffn_down_read;  // 260 x 8192, Q8_0: rows 0..255 down, 256..259 inject
    Matrix attn_up, ffn_up_read;      // 8192 x 256, Q8_0
    const float *attn_norm, *ffn_norm;                 // [4][2048]

    // Linear attention (null in sparse layers). Value heads in the order of the file: head h uses key head h mod 16
    Matrix qkv_gate;                  // 12288 x 2048: rows 0..2047 q, 2048..4095 k, 4096..8191 v, 8192..12287 gate z
    Matrix beta_alpha;                // 64 x 2048, BF16: rows 0..31 beta, 32..63 alpha
    Matrix ssm_out;                   // 2048 x 4096
    const float *conv, *a, *dt, *ssm_norm;             // [8192][4] oldest token first, [32] already -exp(A_log), [32], [128]

    // Sparse attention (null in linear layers)
    Matrix q_gate;                    // 8192 x 2048: per head 256 rows of q, then 256 rows of its output gate
    Matrix kv_index;                  // 1664 x 2048, BF16: k, v, indexer q and indexer k in one matrix. The next two are views of its rows:
    Matrix kv;                        //   1024 x 2048: rows 0..511 k (2 heads x 256), 512..1023 v
    Matrix index_qk;                  //   640 x 2048, rows 1024..1663 of kv_index: 0..511 indexer q (4 heads x 128), 512..639 indexer k
    Matrix attn_output;               // 2048 x 4096
    const float *q_norm, *k_norm, *index_q_norm, *index_k_norm;      // [256], [256], [128], [128], the same for every head

    // Feed-forward part. Every matrix but the two "down" reads the same x
    Matrix router;                    // 257 x 2048, F32: rows 0..255 the experts, row 256 the gate of the shared expert
    Experts gate_up;                  // 1024 x 2048 per expert: rows 0..511 gate, 512..1023 up
    Experts down;                     // 2048 x 512 per expert
    Matrix shared_gate_up, shared_down;                // 1024 x 2048 and 2048 x 512, Q8_0
};

// The n-gram layer: added to the residual streams in front of layer 1.
struct Ngram {
    int layer;                        // 1
    Matrix key_value;                 // 10240 x 2048, BF16: rows 0..8191 key, 8192..10239 value
    const float *norm_key, *norm_query, *norm_conv;    // [4][2048]
    const float* conv;                // [8192][4] FP32 (BF16 in the file), taps for t-9, t-6, t-3, t
    std::uint64_t multipliers[3];
    std::uint64_t offsets[16];
    std::uint32_t primes[16];
    std::int32_t eos;                 // 248044: hides itself and everything in front of it, and stands for tokens before the start
};

struct Weights {
    Layer layer[kLayers];
    Ngram ngram;
    Matrix embedding;                 // 248320 x 2048, BF16
    Matrix out_down, out_up;          // 256 x 8192 and 8192 x 256, BF16: the last read of the streams, without inject
    const float* out_norm;            // [4][2048]
    Matrix output;                    // 248320 x 2048
    std::size_t bytes;                // device memory of all weights
};

constexpr float kNormEps = 1e-6f;
constexpr double kRotaryBase = 1e7;   // 64 of 256 (attention) or 128 (indexer) values; value i is paired with value i + 32

}  // namespace strata::qwen4
