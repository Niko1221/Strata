// ncx_df2_kernels.hpp - device-only adapters used by the linear NCX DFlash2 path.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ncx::df2 {

// Gather rows of a compressed target embedding table using device token ids.
void launch_gather_raw_rows(const uint8_t* table, const int32_t* ids, int rows, size_t row_bytes,
                            uint8_t* out, cudaStream_t stream);
// Replace rows whose id is mask_token with the learned BF16 mask in the original
// (unrotated) embedding coordinates, converted to FP32 without another FWHT.
void launch_mask_rows(const uint16_t* mask, const int32_t* ids, int mask_token, int rows, int cols,
                      float* out, cudaStream_t stream);
// Convert a BF16 [rows][cols] source into a strided FP32 destination row array.
void launch_bf16_to_f32_strided(const uint16_t* src, float* dst, int rows, int cols,
                                int64_t dst_stride, cudaStream_t stream);
// Round FP32 values through BF16 and widen them back, matching the target's BF16 boundary.
void launch_bf16_round_f32_inplace(float* x, int64_t n, cudaStream_t stream);
// Copy mapped-host metadata to its device alias without a host API call in the captured path.
void copy_i32_from_mapped_ncx(int32_t* dst, const int32_t* src, int64_t n, cudaStream_t stream);

}  // namespace ncx::df2
