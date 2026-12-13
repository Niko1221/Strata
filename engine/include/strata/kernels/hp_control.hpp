// Qwen4 Lite inference controls. No changes to serialized tensors.
#pragma once
#include <cstdint>
#include <cstdlib>

namespace strata::kernels {
#if defined(__CUDACC__)
#define STRATA_HP_HD __host__ __device__
#else
#define STRATA_HP_HD
#endif

// D = (255/256) I + (1/256) J/4. Compute the common sum before any write.
// Binary64 intermediates avoid spurious overflow for finite binary32 streams.
STRATA_HP_HD inline void hp_mix_four(float (&x)[4]) {
    const double sum = (double(x[0]) + x[1]) + (double(x[2]) + x[3]);
    for (int i = 0; i < 4; ++i)
        x[i] = float((1020.0 * double(x[i]) + sum) / 1024.0);
}

STRATA_HP_HD inline int hp_old_page(int id, int n_kv, int full_pages, int page_size) {
    if (id < 0 || id >= n_kv || page_size <= 0) return -1;
    const int b = id / page_size;
    return b < full_pages ? b : -1;
}

inline bool hp_legacy_width_fits(int64_t cap, int max_blocks) {
    return cap > 0 && cap <= int64_t(max_blocks) * 4;
}

// qsa_buffers_init carves both regions from the same device allocation.
// Only borrow the second half if it immediately follows the first.
inline uint64_t hp_gather_workspace(const void* k, const void* v, uint64_t bytes) {
    const auto a = reinterpret_cast<uintptr_t>(k), b = reinterpret_cast<uintptr_t>(v);
    return k && b > a && b - a == bytes ? 2 * bytes : (k ? bytes : 0);
}
#undef STRATA_HP_HD

// Read once, before CUDA graph capture. Opting in changes the inference map.
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#define STRATA_HP_Q4_CUDA 1
inline bool hp_selected_pages() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_HP_LIGHTCONE");
        return !v || !*v || v[0] == '1';
    }();
    return enabled;
}
inline bool hp_residual_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_HP_RESIDUAL");
        return v && v[0] == '1' && !v[1];
    }();
    return enabled;
}
struct QsaAttnPools;
struct KvHostPools;
struct QsaShapes;
void hp_stage_boundary(const QsaAttnPools&, const KvHostPools&, int fmt,
                       int64_t prefix, const QsaShapes&, void* stream);
void hp_stage_selected(const QsaAttnPools&, const KvHostPools&, int fmt,
                       int64_t prefix, const QsaShapes&, const int32_t* ids, const int32_t* steps,
                       int64_t rows, int64_t cap, float* scratch, int64_t scratch_words, void* stream);
void hp_residual_mix(float* residual, int64_t dim, int64_t streams, int64_t tokens, void* stream);
#endif
}  // namespace strata::kernels
