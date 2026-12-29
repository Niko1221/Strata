#pragma once
// engine/src/glimmer/glimmer_tiles70.hpp - low-bit GGUF weights in 16-row tiles for Volta (sm_70)
//
// Ported from merbanan/project-maya (feat/glimmer-volta, MIT License)
// via cobra91/Strata-DualGPU#100.
// Credit: @merbanan (Benjamin Larsson), @cobra91.
//
// The formats of mixed low-bit files (IQ2_XXS, IQ2_XS, IQ2_S, Q2_K, IQ3_XXS, IQ3_S, Q3_K, IQ4_XS, Q8_0;
// heavily expanding formats IQ1_S/IQ1_M/Q2_0 are guarded out by the expansion cap), repacked at load
// without loss. A tile holds one 256-element superblock of 16 consecutive rows as 256-byte lines, 16 bytes
// a row: one or two header lines (scales, high index bits), then the payload of elements 0..127 and of 128..255.
// Signs, bit planes and pairs are ordered so that a shift and a mask give two weights as f16 subnormals.
// (Q4_K: glimmer_v70.hpp.)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::tiles70 {

constexpr int kDefaultTargetBlocks = 240;
constexpr int kDefaultWarps = 8;

enum Kind : int { kNone = 0, kIQ3S, kIQ3XXS, kIQ2S, kIQ2XS, kIQ2XXS, kQ3K, kQ2K, kIQ4XS, kIQ1, kQ8, kKindCount };

// True only when device `dev` is sm_70 AND the loaded CUDA module contains compiled sm_70 device code.
bool has_sm70_device_code(int dev);

// Worst-case deterministic split-K partial scratch float count for T <= max_T (splits > 1).
size_t split_scratch_floats_needed(int max_T, int target_blocks = kDefaultTargetBlocks,
                                   int warps_in = kDefaultWarps) noexcept;

// Pre-initialize and ref-count lookup tables and deterministic split-K scratch on device `dev`
// before CUDA graph capture. Safe no-op on non-Volta devices or builds without compiled sm_70 code.
void init_device_tables(int dev, size_t min_split_floats = 0);

// Decrement ref-count and free lookup tables and split-K scratch on device `dev` once no engine uses them.
void release_device_tables(int dev);

// The tile format of a GGUF type, kNone when it has none, the shape does not fit (n_in % 256, n_out % 16),
// the expansion exceeds the safety cap, or the GPU is not sm_70 with compiled sm_70 device code.
Kind kind_of(int dev, int ggml_type, int n_in, int n_out, bool enabled = true);
size_t packed_bytes(Kind k, int n_in, int n_out);

// Host-side repack. False (dst undefined) when a scale is outside the f16 range of the kernels.
bool pack(Kind k, int ggml_type, const uint8_t* src, uint8_t* dst, int n_in, int n_out);

// y_i[c * n_i + row] = W_i x_c for 1..4 matrices of one kind that share x (v70::to_f16_perm order, [T][n_in]), T = 1..16.
void block(Kind k, int nseg, const void* const* w, float* const* y, const int* n_out, const __half* x, int n_in, int T,
           cudaStream_t s, int target_blocks = kDefaultTargetBlocks, int warps = kDefaultWarps, int dev = -1);

// Row-major f16 [n_rows][n_in] of W[row0..row0+n_rows] * kDequantScale (prompt chunks, before cuBLAS GEMM).
// row0 and n_rows must be multiples of 16; n_rows <= 0 dequantizes all n_out rows.
constexpr float kDequantScale = 1.0f / 64.0f;
void dequant_f16(Kind k, const void* w, __half* dst, int n_in, int n_out, cudaStream_t s,
                 int row0 = 0, int n_rows = 0, int dev = -1);

}  // namespace strata::glimmer::tiles70
