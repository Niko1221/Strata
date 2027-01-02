#pragma once
// engine/src/glimmer/glimmer_v70.hpp - Q4_K weights in 16-row tiles for Volta (sm_70)
//
// Ported from merbanan/project-maya (feat/glimmer-volta, MIT License)
// via cobra91/Strata-DualGPU#100.
// Credit: @merbanan (Benjamin Larsson), @cobra91.
//
// A tile holds one 256-element superblock of 16 consecutive rows in 2304 bytes, the size of 16 GGUF blocks:
//   [0, 256)                 the 16 block headers (d, dmin, scales), 16 bytes a row
//   [256 + 256 u, +256)      qs bytes [16 u, 16 u + 16) of each of the 16 rows, u = 0..7
// Tiles follow in (row tile, superblock) order. A warp that works on 16 rows then reads whole 256-byte lines, where the
// GGUF row order gave it 16 bytes from each of 16 rows 144 * n_sb bytes apart.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::v70 {

constexpr int kDefaultTargetBlocks = 240;

// True only when device `dev` is sm_70 AND the loaded CUDA module contains compiled sm_70 device code
// (prevents forward-compat PTX builds from launching empty no-op WMMA bodies).
bool has_sm70_device_code(int dev);

// Worst-case deterministic split-K partial scratch float count for T <= max_T (splits > 1).
size_t split_scratch_floats_needed(int max_T, int target_blocks = kDefaultTargetBlocks) noexcept;

// Pre-initialize and ref-count deterministic split-K scratch on device `dev` before CUDA graph capture.
// Safe no-op on non-Volta devices or builds without compiled sm_70 device code.
void init_device_scratch(int dev, size_t min_floats = 0);

// Decrement ref-count and free deterministic split-K scratch on device `dev` once no engine uses it.
void release_device_scratch(int dev);

// Shape and device check (sm_70 with compiled sm_70 code, n_in % 256 == 0, n_out % 16 == 0).
bool pack_supported(int dev, int ggml_type, int n_in, int n_out, bool enabled = true);

// Host-side repack. False (dst undefined) when d or dmin exceeds the f16 range of the block kernel.
bool pack_q4k(const uint8_t* src, uint8_t* dst, int n_in, int n_out);

// f32 -> f16 with every group of four k stored as 0, 2, 1, 3: the order in which q4k_block unpacks nibbles.
void to_f16_perm(const float* x, __half* dst, int total, cudaStream_t s);

// y_i[c * n_i + row] = W_i x_c for 1..4 packed matrices that share x (x: to_f16_perm, [T][n_in]), T = 1..16.
void q4k_block(int nseg, const void* const* w, float* const* y, const int* n_out, const __half* x, int n_in, int T,
               cudaStream_t s, int target_blocks = kDefaultTargetBlocks, int dev = -1);

// The same for T >= 17, up to 128 columns a pass over the weights. Beats q4k_dequant_f16 + cuBLAS for short prompts.
void q4k_wide(int nseg, const void* const* w, float* const* y, const int* n_out, const __half* x, int n_in, int T,
              cudaStream_t s, int target_blocks = kDefaultTargetBlocks, int dev = -1);

// y_i = W_i x for 1..4 packed matrices that share one q8_1 input.
void q4k_vec(int nseg, const void* const* w, float* const* y, const int* n_out, const void* x_q8_1, int n_in,
             cudaStream_t s);

// Packed weights [row0, row0 + n_rows) to a row-major f16 matrix [n_rows][n_in] (prompt chunks, before cuBLAS GEMM).
// row0 and n_rows must be multiples of 16; n_rows <= 0 dequantizes all n_out rows.
void q4k_dequant_f16(const void* w, __half* dst, int n_in, int n_out, cudaStream_t s,
                     int row0 = 0, int n_rows = 0);

}  // namespace strata::glimmer::v70
