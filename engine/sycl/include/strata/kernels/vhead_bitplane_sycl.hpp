// engine/sycl/include/strata/kernels/vhead_bitplane_sycl.hpp
// Clean-room MIT exact 2-stage Cauchy-Schwarz 4-bit bit-plane LM head for Intel Xe2 (Arc Pro B70).
// Streams 254 MiB coalesced 4-bit hi_tiled via Xe2 ESIMD INT8 DPAS (8x16x32) across T=1..16 tokens
// simultaneously, then refines only surviving 16-row tiles with exact Q8_0 / Q6_K dot products.
// 100.000% exact greedy argmax, zero host syncs, SYCL command-graph capturable, Linux + Windows portable.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace strata::kernels {

class SyclBitplaneHead {
public:
    static constexpr int kMaxT = 16;
    static constexpr int kRhoGroups = 8;

    SyclBitplaneHead() = default;
    ~SyclBitplaneHead();
    SyclBitplaneHead(const SyclBitplaneHead&) = delete;
    SyclBitplaneHead& operator=(const SyclBitplaneHead&) = delete;

    static size_t bytes_required(int n_in, int n_out);

    // Build tiled 4-bit bit-plane representation from resident device weights (Q8_0 = 8, Q6_K = 14 raw or planar).
    bool create(int weight_type, const void* weights, bool q6_planar, int n_in, int n_out, void* stream);

    bool ready() const noexcept { return ready_; }
    int weight_type() const noexcept { return type_; }
    size_t vram_bytes() const noexcept { return total_bytes_; }

    // Exact greedy argmax across T in [1..kMaxT] (or larger T chunked in slices of kMaxT).
    // Fully graph-capturable on an in-order SYCL queue (zero host synchronization).
    void argmax(const void* x_q8_1, int T, int32_t* out_tokens, void* stream) const;

private:
    bool ready_ = false;
    bool q6_planar_ = false;
    int type_ = 0;
    int n_in_ = 0;
    int n_out_ = 0;
    int n_tiles_ = 0;
    int nb32_ = 0;
    const void* raw_w_ = nullptr;
    void* q_owner_ = nullptr;  // sycl::queue* used for allocation/free

    uint32_t* hi_tiled_ = nullptr;     // [n_tiles][nb32][64] (4 chunks x 16 lanes, packed signed 4-bit nibbles)
    uint16_t* d_tiled_ = nullptr;      // [n_tiles][nb32][16] (fp16 per-block scales)
    uint16_t* rho_sb_ = nullptr;       // [n_tiles][kRhoGroups][16] (fp16 rounded-up per-group residual L2 norm)

    // Scratch for up to kMaxT tokens per pass
    float* d_x_norm_sb_ = nullptr;     // [kMaxT][kRhoGroups]
    float* d_x_sum_ = nullptr;         // [kMaxT][nb32]
    int32_t* d_x_finite_ = nullptr;    // [kMaxT]
    int32_t* d_max_lo_ = nullptr;      // [kMaxT] ordered int32
    uint64_t* d_best_ = nullptr;       // [kMaxT]
    float* d_tile_hi_ = nullptr;       // [kMaxT][n_tiles]
    float* d_tile_lo_ = nullptr;       // [kMaxT][n_tiles]
    float* d_tile_val_ = nullptr;      // [kMaxT][n_tiles]
    uint32_t* d_tile_row_ = nullptr;   // [kMaxT][n_tiles]

    size_t total_bytes_ = 0;
};

// Pure-ESIMD Stage 1 launcher (implemented in vhead_bitplane_esimd.dp.cpp).
void vhead_bitplane_stage1_esimd(bool is_q8,
                                 const uint32_t* hi_tiled,
                                 const uint16_t* d_tiled,
                                 const uint16_t* rho_sb,
                                 const void* x_q8_1,
                                 const float* x_norm_sb,
                                 const float* x_sum,
                                 int n_tiles,
                                 int nb32,
                                 int n_out,
                                 int T,
                                 float* d_tile_hi,
                                 float* d_tile_lo,
                                 float* d_tile_val,
                                 uint32_t* d_tile_row,
                                 void* stream);

}  // namespace strata::kernels
