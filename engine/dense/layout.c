#include "layout.h"

uint64_t sd_stride(int32_t type, int32_t columns) {
    if (columns <= 0) return 0;
    const uint64_t n = (uint64_t)columns;
    switch (type) {
        case SD_F32: return 4 * n;
        case SD_F16:
        case SD_BF16: return 2 * n;
        case SD_Q8: return n % 32 ? 0 : n / 32 * 34;
        case SD_PQ2: return n % 128 ? 0 : n / 128 * 34;
        case SD_PTQ1: return n % 128 ? 0 : n / 128 * 28;
        default: return 0;
    }
}

int sd_valid_span(int32_t type, int32_t columns, int32_t rows, uint64_t offset,
                  uint64_t bytes, uint64_t file_size) {
    const uint64_t stride = sd_stride(type, columns);
    return stride != 0 && rows > 0 && offset <= file_size &&
           bytes <= file_size - offset && bytes <= SIZE_MAX &&
           bytes % stride == 0 && bytes / stride == (uint64_t)rows;
}
