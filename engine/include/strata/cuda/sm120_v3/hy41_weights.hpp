#pragma once
// hy41_weights.hpp — where the weights of Hy4.1-Flash lie on the GPU: one plain struct per layer, filled by load_hy41() in hy41_load.cuh.
// Plain C++, only pointers and numbers. Every pointer is a device address; experts may also lie in pinned host memory that the GPU can read.
// The bytes are those of the GGUF file, `type` is the file's type number. Every matrix starts at a multiple of 256 bytes and memory behind it is readable.
#include <cstddef>
#include <cstdint>

namespace strata::hy41 {

constexpr int kBlocks = 42, kHidden = 3072, kStreams = 4, kVocab = 120832;
constexpr int kExperts = 512, kTopK = 16, kLatent = 1536, kExpertDim = 1536, kSharedDim = 1536, kDenseDim = 13824;
constexpr int kQueryDim = 1024, kHeadDim = 256, kNope = 192, kRope = 64, kCacheLatent = 512, kCacheRow = kCacheLatent + kRope;
constexpr int kIndexHeads = 16, kIndexDim = 128;
constexpr int kWindow = 512, kMostHeads = 64;
constexpr int kEngramLayers = 4, kEngramRow = 1536, kEngramProduct = 15360, kEngramHeads = 16, kEngramDim = 96;
constexpr float kNormEps = 1e-5f, kRoutedScale = 3.998f, kClamp = 10.0f;
constexpr double kRopeBaseSparse = 1.0e7, kRopeBaseWindow = 1.0e4;
constexpr std::int32_t kPadToken = 120002;

// Type numbers in the file that occur in the public builds.
constexpr std::uint32_t kF32 = 0, kQ8_0 = 8, kQ3_K = 11, kQ4_K = 12, kQ6_K = 14, kIQ2_XXS = 16, kIQ3_XXS = 18, kBF16 = 30;

constexpr bool is_sparse(int l) { return l == 0 || l % 4 == 1; }  // 0, 1, 5, 9, ..., 41
constexpr int heads_of(int l) { return is_sparse(l) ? 32 : 64; }
constexpr int engram_slot(int l) { return l % 10 == 1 && l < 40 ? l / 10 : -1; }  // layers 1, 11, 21, 31

struct Matrix {
    const std::uint8_t* data;  // N rows of K weights
    std::uint32_t type;
    int N, K;
};
struct Experts {
    const std::uint8_t* const* ptr;  // [512] in device memory: where the matrix of every expert is now. No kernel may assume an order
    std::uint32_t type;
    int N, K, count;
};
// Mixing weights in front of a part: fn [8][12288] (at the end [4][12288]), base [8] ([4]), scale [2] ([1])
struct Mixing { const float *fn, *base, *scale; };

struct Block {
    bool sparse;              // sparse attention with an index search (32 heads) or a window of 512 tokens (64 heads)
    int heads;
    int engram;               // 0 .. 3: number of the engram layer that runs in front of this layer, -1: none

    Mixing mix_attn, mix_ffn;
    const float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm;  // [3072]

    // Attention
    Matrix q_a, kv_a, gate;   // 1024, 576, heads * 256 x 3072
    Matrix q_b;               // heads * 256 x 1024
    Matrix output;            // 3072 x heads * 256
    const std::uint8_t *k_b, *v_b;             // BF16 [heads][512][192] and [heads][256][512]
    const float *q_norm, *c_norm, *sinks;      // [1024], [512], [heads]
    // Index of the sparse layers
    Matrix index_k, index_proj, index_q;       // 128 x 3072, 16 x 3072 (F32), 2048 x 1024
    const std::uint8_t *pool_gate, *pool_value;                          // BF16 [128][128]
    const float *pool_ape, *pool_norm, *index_k_norm;                    // [4][128], [128], [128]

    // Engram layer
    Matrix engram_kv;         // 15360 x 1536
    const float *engram_bias, *engram_gate, *engram_scale, *engram_gamma;  // [5][3072], [4][3072], [4][3072], [3072]

    // Feed-forward part. Layer 0: gate_up (rows of the gate first) 27648 x 3072, down 3072 x 13824.
    // The others: gate_up of the shared expert 3072 x 3072, and `merge`: routed_up (columns 0 .. 1535) and shared_down (1536 .. 3071) side by side, 3072 x 3072.
    Matrix gate_up, down, merge;
    Matrix router;            // 512 x 3072, F32
    const float* router_bias; // [512], added to the score for the choice only
    Matrix routed_down;       // 1536 x 3072
    Experts experts_gate_up, experts_down;     // 3072 x 1536 (gate rows first) and 1536 x 1536 per expert
};

struct Engram {               // the lookup that all four layers share
    const float* row_norm;    // [4][16][96]
    const std::int32_t* token_map;  // [120832], device memory
    std::uint64_t multiplier[kEngramLayers * 3];
    std::uint32_t prime[kEngramLayers * kEngramHeads];
    std::uint64_t offset[kEngramLayers * kEngramHeads];
};

struct Weights {
    Block block[kBlocks];
    Matrix embedding;         // 120832 x 3072, BF16
    Mixing mix_out;
    const float* out_norm;    // [3072]
    Matrix output;            // 120832 x 3072, BF16
    Engram engram;
    std::size_t bytes;        // device memory of all weights
    std::size_t host_bytes;   // pinned host memory of experts
    int experts_on_card;      // of 41 * 512
};

}  // namespace strata::hy41
