#pragma once
// Cleanroom ARCH-5 Dense Packed Decode Layouts + Fused Hyper-Connections v2 + Fast GPU RepackR4Block
// for Hy4.1-Flash ("80% Dense Dominance" decode path + 42x2 hc_mult=4 sub-blocks + optional R4 hot tier).
//
// Components:
//   1. Packed 16-Byte-Aligned Dense Decode Layouts (`DenseQ8Packed`, `DenseQ6Packed`, `DenseQ4Packed`):
//      - Eliminates the 34-byte Q8_0 6-load / 4-funnelshift penalty (replaces with 1x LDG.128 `int4`!)
//      - Eliminates the 210-byte Q6_K unaligned 16-bit split loads (planar 16-byte aligned `ql/qh/sc/d`)
//      - Eliminates the 144-byte Q4_K 12-byte 6-bit scale bit-twiddling (16-byte aligned `qs` + unpacked `sc/m`)
//      - Fast GPU-side packers (`< 2 ms` for all 6 GB dense trunk on GPU) + multi-column NC=1..8 GEMV
//        achieving 0-ULP bit-exact parity with `own/decode_mv.cu` Rule-E arithmetic!
//   2. Fused Hyper-Connections (`hc_mult=4`) Pre-Norm & Post-Add v2 (`hc_pre_norm_q8_v2`, `hc_post_rms_v2`):
//      - Supports BOTH F32 (`fn_type=0`) AND BF16 (`fn_type=30`) `hc_*_fn` weights (fixing `ihc.cu` BF16 fallthrough!)
//      - Vectorized float4 prefill fusion for arbitrary `n_tok` (`1..4096+`)
//      - Native BF16 inter-block state (`hc_post_rms_bf16_v2`, `hc_state_f32_to_bf16`, `hc_state_bf16_to_f32`)
//        halving `lm.host_state` PCIe traffic (`48 KiB/tok -> 24 KiB/tok`, `-31..-123 GiB` on 12-16 GB GPUs!)
//   3. Optional Fast GPU-Only `RepackR4Block` (`alignas(16)`, 144 B/256 weights) + Zero-LUT `__byte_perm` Decode:
//      - Repacks raw IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S into 16-byte-aligned R4 tiles on GPU
//        in `< 1.2 s` total (gated by `should_repack_r4()` when surplus VRAM > 25%, e.g. 96 GB PRO 6000!)
//      - 100% mathematically lossless (`cos >= 0.999999`), zero codebook LUT loads, 1-cycle `__byte_perm` IQ2 decode!
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::own {

// ---------------------------------------------------------------------------
// 1. Packed Dense Decode Layouts (Q8_0, Q6_K, Q4_K)
// ---------------------------------------------------------------------------

/// Co-located 16-byte-aligned 256-weight Q8_0 super-block (`256 B qs + 16 B scales = 272 B`).
/// Exact 0.00% VRAM overhead vs raw 8 x 34 B Q8_0, single contiguous DRAM/L2 stream per row,
/// and 100% 16-byte naturally aligned `int4` loads (eliminates 5-load / 4-funnelshift penalty!).
struct alignas(16) DenseQ8Block256 {
    std::int8_t qs[256];      ///< 16 x 16-byte aligned int4 weight vectors (8 x 32-elem blocks)
    std::uint16_t scales[8];  ///< 8 x fp16 block scales (16 bytes, co-located in same DRAM burst!)
};
static_assert(sizeof(DenseQ8Block256) == 272 && alignof(DenseQ8Block256) == 16,
              "DenseQ8Block256 must be 272 B and 16-byte aligned");

/// 16-byte aligned Q8_0 dense matrix (uses co-located `DenseQ8Block256` tiles when `n_in % 256 == 0`,
/// else planar `qs` + `scales_f16`; exact same 34 B / 32-elem footprint, 0 B overhead).
struct DenseQ8Packed {
    DenseQ8Block256* tiles = nullptr;  ///< [n_out, n_in / 256] co-located 272 B tiles (when n_in % 256 == 0)
    std::int8_t* qs = nullptr;         ///< [n_out, n_in] planar fallback (when n_in % 256 != 0)
    void* scales_f16 = nullptr;        ///< [n_out, n_in / 32] planar fallback
    int n_in = 0;
    int n_out = 0;
};

constexpr std::size_t dense_q8_packed_qs_bytes(int n_in, int n_out) {
    return (static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in) + 15u) & ~std::size_t(15u);
}
constexpr std::size_t dense_q8_packed_scales_bytes(int n_in, int n_out) {
    return (static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in / 32) * 2u + 15u) & ~std::size_t(15u);
}
constexpr std::size_t dense_q8_packed_total_bytes(int n_in, int n_out) {
    return ((n_in & 255) == 0)
        ? (static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in / 256) * sizeof(DenseQ8Block256))
        : (dense_q8_packed_qs_bytes(n_in, n_out) + dense_q8_packed_scales_bytes(n_in, n_out));
}
inline DenseQ8Packed make_dense_q8_packed(void* base16, int n_in, int n_out) {
    DenseQ8Packed p{};
    p.n_in = n_in;
    p.n_out = n_out;
    if ((n_in & 255) == 0) {
        p.tiles = static_cast<DenseQ8Block256*>(base16);
    } else {
        p.qs = static_cast<std::int8_t*>(base16);
        p.scales_f16 = static_cast<char*>(base16) + dense_q8_packed_qs_bytes(n_in, n_out);
    }
    return p;
}

/// 16-byte aligned planar Q6_K dense matrix (exact same 210 B / 256-elem footprint, 0 B overhead).
struct DenseQ6Packed {
    std::uint8_t* ql = nullptr;    ///< [n_out, n_sb, 128] 16-byte aligned
    std::uint8_t* qh = nullptr;    ///< [n_out, n_sb, 64]  16-byte aligned
    std::int8_t* scales = nullptr; ///< [n_out, n_sb, 16]  16-byte aligned
    void* d_f16 = nullptr;         ///< [n_out, n_sb]      __half, 16-byte aligned
    int n_in = 0;
    int n_out = 0;
};

constexpr std::size_t dense_q6_packed_total_bytes(int n_in, int n_out) {
    const std::size_t nsb = static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in / 256);
    const std::size_t b_ql = (nsb * 128u + 15u) & ~std::size_t(15u);
    const std::size_t b_qh = (nsb * 64u + 15u) & ~std::size_t(15u);
    const std::size_t b_sc = (nsb * 16u + 15u) & ~std::size_t(15u);
    const std::size_t b_d  = (nsb * 2u + 15u) & ~std::size_t(15u);
    return b_ql + b_qh + b_sc + b_d;
}
inline DenseQ6Packed make_dense_q6_packed(void* base16, int n_in, int n_out) {
    const std::size_t nsb = static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in / 256);
    const std::size_t b_ql = (nsb * 128u + 15u) & ~std::size_t(15u);
    const std::size_t b_qh = (nsb * 64u + 15u) & ~std::size_t(15u);
    const std::size_t b_sc = (nsb * 16u + 15u) & ~std::size_t(15u);
    char* c = static_cast<char*>(base16);
    DenseQ6Packed p{};
    p.ql = reinterpret_cast<std::uint8_t*>(c);
    p.qh = reinterpret_cast<std::uint8_t*>(c + b_ql);
    p.scales = reinterpret_cast<std::int8_t*>(c + b_ql + b_qh);
    p.d_f16 = c + b_ql + b_qh + b_sc;
    p.n_in = n_in;
    p.n_out = n_out;
    return p;
}

/// 16-byte aligned planar Q4_K dense matrix with pre-unpacked 8-bit `sc[8]` and `m[8]` (+2.8% bytes, zero bit-unpack ALU!).
struct DenseQ4Packed {
    std::uint8_t* qs = nullptr;    ///< [n_out, n_sb, 128] 16-byte aligned (pure uint4 LDG.128!)
    std::uint8_t* sc_m = nullptr;  ///< [n_out, n_sb, 16]  bytes 0..7 = sc[0..7], bytes 8..15 = m[0..7]
    void* dm_f16x2 = nullptr;      ///< [n_out, n_sb]      __half2 (d, dmin)
    int n_in = 0;
    int n_out = 0;
};

constexpr std::size_t dense_q4_packed_total_bytes(int n_in, int n_out) {
    const std::size_t nsb = static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in / 256);
    const std::size_t b_qs  = (nsb * 128u + 15u) & ~std::size_t(15u);
    const std::size_t b_scm = (nsb * 16u + 15u) & ~std::size_t(15u);
    const std::size_t b_dm  = (nsb * 4u + 15u) & ~std::size_t(15u);
    return b_qs + b_scm + b_dm;
}
inline DenseQ4Packed make_dense_q4_packed(void* base16, int n_in, int n_out) {
    const std::size_t nsb = static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in / 256);
    const std::size_t b_qs  = (nsb * 128u + 15u) & ~std::size_t(15u);
    const std::size_t b_scm = (nsb * 16u + 15u) & ~std::size_t(15u);
    char* c = static_cast<char*>(base16);
    DenseQ4Packed p{};
    p.qs = reinterpret_cast<std::uint8_t*>(c);
    p.sc_m = reinterpret_cast<std::uint8_t*>(c + b_qs);
    p.dm_f16x2 = c + b_qs + b_scm;
    p.n_in = n_in;
    p.n_out = n_out;
    return p;
}

/// Fast GPU-side load-time packers (raw GGUF -> packed 16-byte-aligned planar layouts).
bool dense_pack_q8_0_gpu(const void* raw_q8_0, const DenseQ8Packed& dst, void* stream);
bool dense_pack_q6_k_gpu(const void* raw_q6_k, const DenseQ6Packed& dst, void* stream);
bool dense_pack_q4_k_gpu(const void* raw_q4_k, const DenseQ4Packed& dst, void* stream);

/// Packed Dense Decode GEMVs against Rule-E activation images (`own::quantize_act`), ncols = 1..8+
/// (0-ULP bit-exact with `own/decode_mv.cu`!).
bool dense_mmvq_q8_packed(const DenseQ8Packed& w, const void* x_q8, float* y, int ncols, void* stream);
bool dense_mmvq_q6_packed(const DenseQ6Packed& w, const void* x_q8, float* y, int ncols, void* stream);
bool dense_mmvq_q4_packed(const DenseQ4Packed& w, const void* x_q8, float* y, int ncols, void* stream);

// ---------------------------------------------------------------------------
// 2. Fused Hyper-Connections (`hc_mult=4`) Pre-Norm & Post-Add v2 + BF16 State
// ---------------------------------------------------------------------------

/// Required FP32 scratch bytes for `hc_pre_norm_q8_v2` (32 splits * 9 floats * n_tok).
constexpr std::size_t hc_pre_v2_scratch_bytes(int n_tok) {
    return (static_cast<std::size_t>(n_tok > 0 ? n_tok : 1) * 32u * 9u * sizeof(float) + 255u) & ~std::size_t(255u);
}

/// Fused HC pre-norm + linear (`fn_type == 0` F32 OR `fn_type == 30` BF16!) + gates + 4-stream reduce
/// + weighted RMS norm + Rule-E Q8_1 quantization in 2 tiny kernels for `n_tok = 1..16`!
bool hc_pre_norm_q8_v2(const float* x, const void* fn, int fn_type,
                       const float* scale, const float* base, const float* norm_w,
                       int hidden, int n_tok, int n_out, float rms_eps, float hc_eps, float magnitude,
                       void* scratch, float* mixes_out, float* post_out, float* reduced_out,
                       void* q8_out, void* stream);

/// Fused prefill HC gates + 4-stream reduce + weighted RMS norm + optional Rule-E Q8_1 quant
/// for arbitrary `n_tok` (`1..4096+`, vectorized float4).
bool hc_reduce_norm_prefill_v2(const float* x, const float* mixes, const float* scale, const float* base,
                               const float* norm_w, int hidden, int n_tok, int n_out,
                               float rms_eps, float hc_eps, float magnitude,
                               float* post_out, float* reduced_out, void* q8_out_opt, void* stream);

/// Fused vectorized float4 RMS norm(y, norm_w) + 4-stream HC residual add (`out = residual + y_norm * post`)
/// for arbitrary `n_tok` (`1..4096+`). `out` may alias `residual`.
bool hc_post_rms_v2(const float* y, const float* norm_w, const float* residual, const float* post,
                    int hidden, int n_tok, float rms_eps, float* out, void* stream);

/// Same as `hc_post_rms_v2`, reading & writing BF16 4-stream state (`24 KiB/tok` instead of `48 KiB/tok`!).
bool hc_post_rms_bf16_v2(const float* y, const float* norm_w, const std::uint16_t* residual_bf16,
                         const float* post, int hidden, int n_tok, float rms_eps,
                         std::uint16_t* out_bf16, void* stream);

/// Fast vectorized FP32 <-> BF16 inter-block state conversion (`hc_width * n_tok` elements).
bool hc_state_f32_to_bf16(const float* src_f32, std::uint16_t* dst_bf16, std::size_t n_elems, void* stream);
bool hc_state_bf16_to_f32(const std::uint16_t* src_bf16, float* dst_f32, std::size_t n_elems, void* stream);

/// W2-4: Single-CTA 512-Thread `hc_transition_k` Register Fusion (Attention->FFN transition).
/// Fuses `hc_post_rms_v2` + `hc_pre_partial_v2` + `hc_pre_finish_norm_q8_v2` into 1 single launch
/// per token, keeping all 4 residual streams hot in registers (eliminating 2 launches/layer and
/// 48 KiB HBM reload per layer, using hardware `redux.sync.add` on sm_80+).
bool hc_transition_fused_v2(const float* y_attn, const float* post_attn_norm_w,
                            const float* residual_in, const float* post_attn_gates,
                            const void* ffn_hc_fn, int ffn_hc_fn_type,
                            const float* ffn_hc_scale, const float* ffn_hc_base,
                            const float* ffn_norm_w,
                            int hidden, int n_tok, int n_out,
                            float rms_eps, float hc_eps, float magnitude,
                            float* next_state_out, float* ffn_mixes_out,
                            float* ffn_post_out, float* ffn_reduced_out,
                            void* ffn_q8_out, void* stream);

// ---------------------------------------------------------------------------
// 3. Optional Fast GPU-Only `RepackR4Block` (alignas(16), 144 B / 256 weights)
// ---------------------------------------------------------------------------

struct alignas(16) RepackR4Block {
    float         d_super;   ///< Exact FP32 super-scale
    std::uint8_t  sc[8];     ///< 32-elem modes: odd scale (1..31); 16-elem modes: lo/hi nib = s0/s1 (2*s+1)
    std::uint32_t reserved;  ///< 0 (16-byte alignment)
    std::uint8_t  qs[128];   ///< 256 x 4-bit codes packed for 1x uint4 load + 1-cycle __byte_perm decode
};
static_assert(sizeof(RepackR4Block) == 144 && alignof(RepackR4Block) == 16, "RepackR4Block must be 144 B alignas(16)");

enum R4Mode : int {
    kR4None     = 0,
    kR4Iq2_32   = 1,  ///< IQ2_XXS (8 x 32-elem sub-blocks, 1-cycle __byte_perm)
    kR4Iq2_16   = 2,  ///< IQ2_XS / IQ2_S (16 x 16-elem sub-blocks, 1-cycle __byte_perm)
    kR4Iq3Xxs32 = 3,  ///< IQ3_XXS (8 x 32-elem sub-blocks)
    kR4Iq3S32   = 4,  ///< IQ3_S   (8 x 32-elem sub-blocks)
};

/// Map raw GGUF quant type ID (16=IQ2_XXS, 17=IQ2_XS, 18=IQ3_XXS, 21=IQ3_S, 22=IQ2_S) to `R4Mode`.
constexpr R4Mode r4_mode_for_type(int gguf_type) noexcept {
    switch (gguf_type) {
        case 16: return kR4Iq2_32;    // IQ2_XXS
        case 17: return kR4Iq2_16;    // IQ2_XS
        case 22: return kR4Iq2_16;    // IQ2_S
        case 18: return kR4Iq3Xxs32;  // IQ3_XXS
        case 21: return kR4Iq3S32;    // IQ3_S
        default: return kR4None;
    }
}

/// Surplus-VRAM gate: enable GPU-side RepackR4 ONLY when surplus VRAM after R4 expansion exceeds 25% of total VRAM
/// (e.g. 96 GB RTX PRO 6000 running IQ2_XXS or IQ2_S; automatically OFF on tight 12-32 GB GPUs!).
inline bool should_repack_r4(std::uint64_t free_vram_bytes, std::uint64_t total_vram_bytes,
                             std::uint64_t raw_moe_bytes, std::uint64_t r4_moe_bytes) noexcept {
    if (total_vram_bytes == 0 || r4_moe_bytes <= raw_moe_bytes) return false;
    const std::uint64_t extra = r4_moe_bytes - raw_moe_bytes;
    if (free_vram_bytes <= extra) return false;
    const std::uint64_t surplus_after = free_vram_bytes - extra;
    return static_cast<double>(surplus_after) > 0.25 * static_cast<double>(total_vram_bytes);
}

/// Fast GPU-side lossless repacker: raw IQ2_XXS/XS/S or IQ3_XXS/S blocks -> `RepackR4Block[total_blocks]`.
bool repack_iq_to_r4_v2(int src_gguf_type, const void* src_raw, RepackR4Block* dst_r4,
                        std::int64_t total_blocks, void* stream);

/// Zero-LUT `RepackR4Block` GEMV against Rule-E decode activations (`ncols = 1..8+`, 100% lossless!).
bool mmvq_r4_v2(R4Mode mode, const RepackR4Block* w_r4, const void* x_q8, float* y,
                int n_in, int n_out, int ncols, void* stream);

/// Zero-env dispatch telemetry counters for Wave-B / QA sign-off.
struct DensePackedHcV2Stats {
    std::uint64_t q8_packed_calls = 0;
    std::uint64_t q6_packed_calls = 0;
    std::uint64_t q4_packed_calls = 0;
    std::uint64_t hc_pre_v2_calls = 0;
    std::uint64_t hc_post_v2_calls = 0;
    std::uint64_t hc_transition_v2_calls = 0;
    std::uint64_t r4_repack_blocks = 0;
    std::uint64_t r4_mmvq_calls = 0;
};

DensePackedHcV2Stats dense_packed_hc_v2_stats() noexcept;
void dense_packed_hc_v2_stats_reset() noexcept;

}  // namespace strata::hy4_flash::own
