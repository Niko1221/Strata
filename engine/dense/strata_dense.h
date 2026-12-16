#pragma once
#include <stdint.h>

#ifdef _WIN32
#if defined(SD_BUILD)
#define SD_API __declspec(dllexport)
#else
#define SD_API __declspec(dllimport)
#endif
#else
#define SD_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* One sequence per handle. Call from one thread at a time. Dimensions are
   counts, not bytes. Use device -1 for CPU or a non-negative CUDA ordinal. */
typedef struct sd_config {
    int32_t vocab, dim, layers, ff, heads, kv_heads, head_dim, context, device;
    float rms_eps, rope_base;
} sd_config;

SD_API uint32_t sd_abi_version(void);
SD_API int sd_has_cuda(void);
/* Valid on this thread up to the next call. */
SD_API const char *sd_last_error(void);
SD_API void *sd_create(const sd_config *cfg, const char *filename_utf8);
/* Register file spans before calling sd_ready. The caller checks the GGUF
   dialect and model metadata. The engine checks tensor names, layout, bounds,
   disjointness and completeness. Flags must be zero. */
SD_API int sd_tensor(void *handle, const char *name, int32_t type,
                     int32_t columns, int32_t rows, uint64_t absolute_offset,
                     uint64_t nbytes, uint32_t flags);
/* Optional before first valid step only (reset does not unlock). Copies one
   finite unit vector per layer [first,last], 1-based, contiguous row-major.
   count is in floats. alpha in [0,1]; zero disables. Default disabled. */
SD_API int sd_set_projection(void *handle, int32_t first, int32_t last,
                             const float *directions, uint64_t count, float alpha);
SD_API int sd_ready(void *handle);
/* Consume one token at the current position. On success, write vocab logits
   in token order, then advance the position. All status calls return 0 or -1. */
SD_API int sd_step(void *handle, int32_t token, float *logits, int32_t count);
SD_API int sd_reset(void *handle);
SD_API void sd_destroy(void *handle);

#ifdef __cplusplus
}
#endif
