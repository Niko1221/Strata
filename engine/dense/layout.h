#pragma once
#include <stdint.h>

enum sd_type { SD_F32 = 0, SD_F16 = 1, SD_Q8 = 8, SD_BF16 = 30, SD_PQ2 = 142, SD_PTQ1 = 143 };

#ifdef __cplusplus
extern "C" {
#endif
uint64_t sd_stride(int32_t type, int32_t columns);
int sd_valid_span(int32_t type, int32_t columns, int32_t rows, uint64_t offset,
                  uint64_t bytes, uint64_t file_size);
#ifdef __cplusplus
}
#endif
