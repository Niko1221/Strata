// SPDX-License-Identifier: MIT
// engine/src/glimmer/glimmer_vision.cpp - Native CPU/RAM & optional GPU vision encoder for Muse-Glimmer 1.5 mmproj GGUF
// Cleanroom cache-blocked register-tiled SGEMM + FlashAttention-style CPU ViT attention +
// precomputed 2D RoPE + runtime SIMD dispatch (AVX-512 / AVX2+FMA / ARM64 NEON / Scalar)
// with zero baseline TU SIMD tainting.

#include "glimmer_runtime_flags.hpp"
#include "glimmer_vision.hpp"
#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"
#include "glimmer_vision_kernels.hpp"
#if defined(STRATA_VISION_CUDA)
#include "glimmer_vision_cuda.hpp"
#elif defined(STRATA_GLIMMER_METAL)
#include "metal/glimmer_vision_metal.h"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#include "stb_image.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define GLIMMER_VISION_NEON 1
#endif

namespace strata::glimmer {

namespace {

using vision_cpu::SimdLevel;

// ---- Runtime x86-64 CPUID + OS XGETBV detection (pure baseline, no wide instructions) ----
#if defined(__x86_64__) || defined(_M_X64)
inline void vision_cpuid(int leaf, int subleaf, uint32_t out[4]) noexcept {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, leaf, subleaf);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<uint32_t>(regs[i]);
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t a = 0, b = 0, c = 0, d = 0;
    __asm__ __volatile__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(leaf), "c"(subleaf));
    out[0] = a; out[1] = b; out[2] = c; out[3] = d;
#else
    out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

inline uint64_t vision_xgetbv0() noexcept {
#if defined(_MSC_VER)
    return _xgetbv(0);
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t a = 0, d = 0;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(a), "=d"(d) : "c"(0));
    return (static_cast<uint64_t>(d) << 32) | a;
#else
    return 0;
#endif
}

SimdLevel detect_x86_simd() noexcept {
    uint32_t r[4] = {0, 0, 0, 0};
    vision_cpuid(0, 0, r);
    if (r[0] < 7) return SimdLevel::Scalar;

    vision_cpuid(1, 0, r);
    const bool has_osxsave = (r[2] & (1u << 27)) != 0;
    const bool has_avx     = (r[2] & (1u << 28)) != 0;
    const bool has_fma     = (r[2] & (1u << 12)) != 0;
    const bool has_f16c    = (r[2] & (1u << 29)) != 0;
    if (!has_osxsave || !has_avx || !has_fma || !has_f16c) return SimdLevel::Scalar;

    const uint64_t xcr0 = vision_xgetbv0();
    const bool os_ymm = (xcr0 & 0x6u) == 0x6u;
    if (!os_ymm) return SimdLevel::Scalar;

    vision_cpuid(7, 0, r);
    const bool has_avx2 = (r[1] & (1u << 5)) != 0;
    if (!has_avx2) return SimdLevel::Scalar;

    const bool os_zmm       = (xcr0 & 0xE6u) == 0xE6u;
    const bool has_avx512f  = (r[1] & (1u << 16)) != 0;
    const bool has_avx512dq = (r[1] & (1u << 17)) != 0;
    const bool has_avx512bw = (r[1] & (1u << 30)) != 0;
    const bool has_avx512vl = (r[1] & (1u << 31)) != 0;
    if (os_zmm && has_avx512f && has_avx512dq && has_avx512bw && has_avx512vl) {
        return SimdLevel::Avx512;
    }
    return SimdLevel::Avx2;
}
#endif

SimdLevel active_simd_level() noexcept {
    static const SimdLevel detected = []() {
#if defined(__x86_64__) || defined(_M_X64)
        return detect_x86_simd();
#else
        return SimdLevel::Scalar;
#endif
    }();
    if (const char* env = std::getenv("STRATA_VISION_SIMD"); env && *env) {
        if (std::strcmp(env, "scalar") == 0) return SimdLevel::Scalar;
#if defined(__x86_64__) || defined(_M_X64)
        if (std::strcmp(env, "avx2") == 0 && detected >= SimdLevel::Avx2) return SimdLevel::Avx2;
        if (std::strcmp(env, "avx512") == 0 && detected >= SimdLevel::Avx512) return SimdLevel::Avx512;
#endif
    }
    return detected;
}

const char* simd_level_name(SimdLevel lvl) noexcept {
#if defined(GLIMMER_VISION_NEON)
    (void)lvl;
    return "neon";
#else
    switch (lvl) {
        case SimdLevel::Avx512: return "avx512";
        case SimdLevel::Avx2:   return "avx2";
        default:                return "scalar";
    }
#endif
}

// ---- Self-contained GGUF block geometry lookup (zero external TU dependency for Metal builds) ----
inline bool vision_qtype_block_geom(int qtype, int& blk_elems, int& blk_bytes) noexcept {
    switch (qtype) {
        case 0:  blk_elems = 1;   blk_bytes = 4;   return true; // F32
        case 1:  blk_elems = 1;   blk_bytes = 2;   return true; // F16
        case 30: blk_elems = 1;   blk_bytes = 2;   return true; // BF16
        case 2:  blk_elems = 32;  blk_bytes = 18;  return true; // Q4_0
        case 3:  blk_elems = 32;  blk_bytes = 20;  return true; // Q4_1
        case 6:  blk_elems = 32;  blk_bytes = 22;  return true; // Q5_0
        case 7:  blk_elems = 32;  blk_bytes = 24;  return true; // Q5_1
        case 8:  blk_elems = 32;  blk_bytes = 34;  return true; // Q8_0
        case 20: blk_elems = 32;  blk_bytes = 18;  return true; // IQ4_NL
        case 39: blk_elems = 32;  blk_bytes = 17;  return true; // MXFP4
        case 40: blk_elems = 32;  blk_bytes = 18;  return true; // NVFP4
        case 42: blk_elems = 32;  blk_bytes = 10;  return true; // Q2_0
        case 10: blk_elems = 256; blk_bytes = 84;  return true; // Q2_K
        case 11: blk_elems = 256; blk_bytes = 110; return true; // Q3_K
        case 12: blk_elems = 256; blk_bytes = 144; return true; // Q4_K
        case 13: blk_elems = 256; blk_bytes = 176; return true; // Q5_K
        case 14: blk_elems = 256; blk_bytes = 210; return true; // Q6_K
        case 16: blk_elems = 256; blk_bytes = 66;  return true; // IQ2_XXS
        case 17: blk_elems = 256; blk_bytes = 74;  return true; // IQ2_XS
        case 18: blk_elems = 256; blk_bytes = 98;  return true; // IQ3_XXS
        case 19: blk_elems = 256; blk_bytes = 50;  return true; // IQ1_S
        case 21: blk_elems = 256; blk_bytes = 110; return true; // IQ3_S
        case 22: blk_elems = 256; blk_bytes = 82;  return true; // IQ2_S
        case 23: blk_elems = 256; blk_bytes = 136; return true; // IQ4_XS
        case 29: blk_elems = 256; blk_bytes = 56;  return true; // IQ1_M
        default: return false;
    }
}

// ---- Reusable dynamic work-stealing thread pool (scoped per encode_image_file call) ----
class VisionThreadPool {
public:
    explicit VisionThreadPool(int n_threads)
        : n_threads_(std::max(1, n_threads)) {
        if (n_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(n_threads_ - 1));
            for (int w = 1; w < n_threads_; ++w) {
                workers_.emplace_back([this, w]() { worker_loop(w); });
            }
        }
    }

    ~VisionThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    VisionThreadPool(const VisionThreadPool&) = delete;
    VisionThreadPool& operator=(const VisionThreadPool&) = delete;

    int num_threads() const noexcept { return n_threads_; }

    // Runs `fn(worker_id, task_idx)` for task_idx in [0, n_tasks) with dynamic work-stealing.
    template <typename Fn>
    void parallel_for(int n_tasks, Fn&& fn) {
        if (n_tasks <= 0) return;
        if (n_threads_ <= 1 || n_tasks == 1) {
            for (int t = 0; t < n_tasks; ++t) fn(0, t);
            return;
        }
        std::function<void(int, int)> task_fn = [&](int wid, int tid) { fn(wid, tid); };
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &task_fn;
            cur_total_ = n_tasks;
            first_exc_ = nullptr;
            next_task_.store(0, std::memory_order_relaxed);
            active_workers_ = n_threads_ - 1;
            ++gen_;
        }
        cv_start_.notify_all();

        // Main thread participates as worker 0.
        run_tasks(0);

        std::exception_ptr rethrow_exc = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return active_workers_ == 0; });
            cur_fn_ = nullptr;
            rethrow_exc = first_exc_;
            first_exc_ = nullptr;
        }
        if (rethrow_exc) std::rethrow_exception(rethrow_exc);
    }

private:
    void run_tasks(int wid) {
        auto* fn = cur_fn_;
        const int total = cur_total_;
        for (;;) {
            const int tid = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (tid >= total) break;
            try {
                (*fn)(wid, tid);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!first_exc_) first_exc_ = std::current_exception();
                next_task_.store(total, std::memory_order_relaxed);
                break;
            }
        }
    }

    void worker_loop(int wid) {
        uint64_t seen_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
            }
            run_tasks(wid);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--active_workers_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    int active_workers_ = 0;
    std::function<void(int, int)>* cur_fn_ = nullptr;
    int cur_total_ = 0;
    std::exception_ptr first_exc_ = nullptr;
    std::atomic<int> next_task_{0};
};

// ---- Baseline scalar & ARM64 NEON microkernels ----
inline float gelu_f32_scalar_val(float x) noexcept {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

void gelu_f32_scalar(float* data, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        data[i] = gelu_f32_scalar_val(data[i]);
    }
}

void softmax_tile_scalar(float* scores, float* o_acc, float* m_row, float* l_row,
                         int bq, int bk, int bk_stride, int d_pad, float scale) noexcept {
    for (int i = 0; i < bq; ++i) {
        float* sr = scores + static_cast<size_t>(i) * bk_stride;
        float row_max = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < bk; ++j) {
            const float s = sr[j] * scale;
            sr[j] = s;
            if (s > row_max) row_max = s;
        }
        const float m_old = m_row[i];
        const float m_new = (row_max > m_old) ? row_max : m_old;
        if (m_old > -1e30f && m_new > m_old) {
            const float alpha = std::exp(m_old - m_new);
            l_row[i] *= alpha;
            float* orow = o_acc + static_cast<size_t>(i) * d_pad;
            for (int d = 0; d < d_pad; ++d) orow[d] *= alpha;
        }
        m_row[i] = m_new;
        float row_sum = 0.0f;
        for (int j = 0; j < bk; ++j) {
            const float p = std::exp(sr[j] - m_new);
            sr[j] = p;
            row_sum += p;
        }
        for (int pad = bk; pad < bk_stride; ++pad) sr[pad] = 0.0f;
        l_row[i] += row_sum;
    }
}

void gemm_ukernel_4x8_scalar(int kb, const float* ap, const float* bp,
                             float* c, int ldc, int mr_valid, int nr_valid,
                             const float* bias, bool accum) noexcept {
    float acc[4][8] = {};
    for (int k = 0; k < kb; ++k) {
        const float* a = ap + k * 4;
        const float* b = bp + k * 8;
        for (int i = 0; i < 4; ++i) {
            const float ai = a[i];
            for (int j = 0; j < 8; ++j) {
                acc[i][j] += ai * b[j];
            }
        }
    }
    if (accum) {
        for (int i = 0; i < mr_valid; ++i) {
            float* row = c + static_cast<size_t>(i) * ldc;
            for (int j = 0; j < nr_valid; ++j) row[j] += acc[i][j];
        }
    } else if (bias != nullptr) {
        for (int i = 0; i < mr_valid; ++i) {
            float* row = c + static_cast<size_t>(i) * ldc;
            for (int j = 0; j < nr_valid; ++j) row[j] = acc[i][j] + bias[j];
        }
    } else {
        for (int i = 0; i < mr_valid; ++i) {
            float* row = c + static_cast<size_t>(i) * ldc;
            for (int j = 0; j < nr_valid; ++j) row[j] = acc[i][j];
        }
    }
}

#if defined(GLIMMER_VISION_NEON)
inline float32x4_t exp_neon_f32(float32x4_t x) noexcept {
    const float32x4_t x_lo = vdupq_n_f32(-87.33654475f);
    const float32x4_t x_hi = vdupq_n_f32(88.0f);
    const float32x4_t xc = vminq_f32(vmaxq_f32(x, x_lo), x_hi);

    const float32x4_t log2e  = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);

    const float32x4_t kf = vrndnq_f32(vmulq_f32(xc, log2e));
    float32x4_t r = vfmsq_f32(xc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);

    const int32x4_t ki = vcvtnq_s32_f32(kf);
    const int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    const float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));
    const uint32x4_t keep = vcgeq_f32(x, x_lo);
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(res), keep));
}

void gemm_ukernel_8x8_neon(int kb, const float* ap, const float* bp,
                           float* c, int ldc, int mr_valid, int nr_valid,
                           const float* bias, bool accum) noexcept {
    float32x4_t c00, c01, c10, c11, c20, c21, c30, c31;
    float32x4_t c40, c41, c50, c51, c60, c61, c70, c71;
    const bool full_tile = (mr_valid == 8 && nr_valid == 8);

    if (full_tile && accum) {
        c00 = vld1q_f32(c + 0 * ldc + 0); c01 = vld1q_f32(c + 0 * ldc + 4);
        c10 = vld1q_f32(c + 1 * ldc + 0); c11 = vld1q_f32(c + 1 * ldc + 4);
        c20 = vld1q_f32(c + 2 * ldc + 0); c21 = vld1q_f32(c + 2 * ldc + 4);
        c30 = vld1q_f32(c + 3 * ldc + 0); c31 = vld1q_f32(c + 3 * ldc + 4);
        c40 = vld1q_f32(c + 4 * ldc + 0); c41 = vld1q_f32(c + 4 * ldc + 4);
        c50 = vld1q_f32(c + 5 * ldc + 0); c51 = vld1q_f32(c + 5 * ldc + 4);
        c60 = vld1q_f32(c + 6 * ldc + 0); c61 = vld1q_f32(c + 6 * ldc + 4);
        c70 = vld1q_f32(c + 7 * ldc + 0); c71 = vld1q_f32(c + 7 * ldc + 4);
    } else if (full_tile && bias != nullptr) {
        const float32x4_t b0 = vld1q_f32(bias + 0);
        const float32x4_t b1 = vld1q_f32(bias + 4);
        c00 = b0; c01 = b1; c10 = b0; c11 = b1;
        c20 = b0; c21 = b1; c30 = b0; c31 = b1;
        c40 = b0; c41 = b1; c50 = b0; c51 = b1;
        c60 = b0; c61 = b1; c70 = b0; c71 = b1;
    } else {
        const float32x4_t z = vdupq_n_f32(0.0f);
        c00 = z; c01 = z; c10 = z; c11 = z;
        c20 = z; c21 = z; c30 = z; c31 = z;
        c40 = z; c41 = z; c50 = z; c51 = z;
        c60 = z; c61 = z; c70 = z; c71 = z;
    }

    for (int k = 0; k < kb; ++k) {
        const float32x4_t b0 = vld1q_f32(bp + 0);
        const float32x4_t b1 = vld1q_f32(bp + 4);
        const float32x4_t a03 = vld1q_f32(ap + 0);
        const float32x4_t a47 = vld1q_f32(ap + 4);
        c00 = vfmaq_laneq_f32(c00, b0, a03, 0); c01 = vfmaq_laneq_f32(c01, b1, a03, 0);
        c10 = vfmaq_laneq_f32(c10, b0, a03, 1); c11 = vfmaq_laneq_f32(c11, b1, a03, 1);
        c20 = vfmaq_laneq_f32(c20, b0, a03, 2); c21 = vfmaq_laneq_f32(c21, b1, a03, 2);
        c30 = vfmaq_laneq_f32(c30, b0, a03, 3); c31 = vfmaq_laneq_f32(c31, b1, a03, 3);
        c40 = vfmaq_laneq_f32(c40, b0, a47, 0); c41 = vfmaq_laneq_f32(c41, b1, a47, 0);
        c50 = vfmaq_laneq_f32(c50, b0, a47, 1); c51 = vfmaq_laneq_f32(c51, b1, a47, 1);
        c60 = vfmaq_laneq_f32(c60, b0, a47, 2); c61 = vfmaq_laneq_f32(c61, b1, a47, 2);
        c70 = vfmaq_laneq_f32(c70, b0, a47, 3); c71 = vfmaq_laneq_f32(c71, b1, a47, 3);
        ap += 8;
        bp += 8;
    }

    if (full_tile) {
        vst1q_f32(c + 0 * ldc + 0, c00); vst1q_f32(c + 0 * ldc + 4, c01);
        vst1q_f32(c + 1 * ldc + 0, c10); vst1q_f32(c + 1 * ldc + 4, c11);
        vst1q_f32(c + 2 * ldc + 0, c20); vst1q_f32(c + 2 * ldc + 4, c21);
        vst1q_f32(c + 3 * ldc + 0, c30); vst1q_f32(c + 3 * ldc + 4, c31);
        vst1q_f32(c + 4 * ldc + 0, c40); vst1q_f32(c + 4 * ldc + 4, c41);
        vst1q_f32(c + 5 * ldc + 0, c50); vst1q_f32(c + 5 * ldc + 4, c51);
        vst1q_f32(c + 6 * ldc + 0, c60); vst1q_f32(c + 6 * ldc + 4, c61);
        vst1q_f32(c + 7 * ldc + 0, c70); vst1q_f32(c + 7 * ldc + 4, c71);
    } else {
        alignas(16) float tmp[8][8];
        vst1q_f32(tmp[0] + 0, c00); vst1q_f32(tmp[0] + 4, c01);
        vst1q_f32(tmp[1] + 0, c10); vst1q_f32(tmp[1] + 4, c11);
        vst1q_f32(tmp[2] + 0, c20); vst1q_f32(tmp[2] + 4, c21);
        vst1q_f32(tmp[3] + 0, c30); vst1q_f32(tmp[3] + 4, c31);
        vst1q_f32(tmp[4] + 0, c40); vst1q_f32(tmp[4] + 4, c41);
        vst1q_f32(tmp[5] + 0, c50); vst1q_f32(tmp[5] + 4, c51);
        vst1q_f32(tmp[6] + 0, c60); vst1q_f32(tmp[6] + 4, c61);
        vst1q_f32(tmp[7] + 0, c70); vst1q_f32(tmp[7] + 4, c71);
        if (accum) {
            for (int i = 0; i < mr_valid; ++i) {
                float* row = c + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < nr_valid; ++j) row[j] += tmp[i][j];
            }
        } else if (bias != nullptr) {
            for (int i = 0; i < mr_valid; ++i) {
                float* row = c + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < nr_valid; ++j) row[j] = tmp[i][j] + bias[j];
            }
        } else {
            for (int i = 0; i < mr_valid; ++i) {
                float* row = c + static_cast<size_t>(i) * ldc;
                for (int j = 0; j < nr_valid; ++j) row[j] = tmp[i][j];
            }
        }
    }
}

void gelu_f32_neon(float* data, size_t n) noexcept {
    const float32x4_t inv_sqrt2 = vdupq_n_f32(0.70710678118654752440f);
    const uint32x4_t sign_mask  = vdupq_n_u32(0x80000000u);
    const float32x4_t one       = vdupq_n_f32(1.0f);
    const float32x4_t half      = vdupq_n_f32(0.5f);
    const float32x4_t p_c       = vdupq_n_f32(0.3275911f);
    const float32x4_t a1        = vdupq_n_f32(0.254829592f);
    const float32x4_t a2        = vdupq_n_f32(-0.284496736f);
    const float32x4_t a3        = vdupq_n_f32(1.421413741f);
    const float32x4_t a4        = vdupq_n_f32(-1.453152027f);
    const float32x4_t a5        = vdupq_n_f32(1.061405429f);
    size_t i = 0;
    for (; i + 3 < n; i += 4) {
        const float32x4_t x = vld1q_f32(data + i);
        const float32x4_t z = vmulq_f32(x, inv_sqrt2);
        const uint32x4_t sgn = vandq_u32(vreinterpretq_u32_f32(z), sign_mask);
        const float32x4_t az = vabsq_f32(z);
        const float32x4_t t = vdivq_f32(one, vfmaq_f32(one, p_c, az));
        float32x4_t poly = vfmaq_f32(a4, a5, t);
        poly = vfmaq_f32(a3, poly, t);
        poly = vfmaq_f32(a2, poly, t);
        poly = vfmaq_f32(a1, poly, t);
        poly = vmulq_f32(poly, t);
        const float32x4_t erf_abs = vfmsq_f32(one, poly, exp_neon_f32(vnegq_f32(vmulq_f32(az, az))));
        const float32x4_t erf_z = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(erf_abs), sgn));
        const float32x4_t out = vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, erf_z));
        vst1q_f32(data + i, out);
    }
    for (; i < n; ++i) data[i] = gelu_f32_scalar_val(data[i]);
}

void softmax_tile_neon(float* scores, float* o_acc, float* m_row, float* l_row,
                       int bq, int bk, int bk_stride, int d_pad, float scale) noexcept {
    const float32x4_t vscale = vdupq_n_f32(scale);
    for (int i = 0; i < bq; ++i) {
        float* sr = scores + static_cast<size_t>(i) * bk_stride;
        float32x4_t vmax = vdupq_n_f32(-3.402823466e+38f);
        int j = 0;
        for (; j + 3 < bk; j += 4) {
            const float32x4_t s = vmulq_f32(vld1q_f32(sr + j), vscale);
            vst1q_f32(sr + j, s);
            vmax = vmaxq_f32(vmax, s);
        }
        float row_max = vmaxvq_f32(vmax);
        for (; j < bk; ++j) {
            const float s = sr[j] * scale;
            sr[j] = s;
            if (s > row_max) row_max = s;
        }
        const float m_old = m_row[i];
        const float m_new = (row_max > m_old) ? row_max : m_old;
        if (m_old > -1e30f && m_new > m_old) {
            const float alpha = std::exp(m_old - m_new);
            l_row[i] *= alpha;
            const float32x4_t va = vdupq_n_f32(alpha);
            float* orow = o_acc + static_cast<size_t>(i) * d_pad;
            int d = 0;
            for (; d + 3 < d_pad; d += 4) {
                vst1q_f32(orow + d, vmulq_f32(vld1q_f32(orow + d), va));
            }
            for (; d < d_pad; ++d) orow[d] *= alpha;
        }
        m_row[i] = m_new;
        const float32x4_t vm = vdupq_n_f32(m_new);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        j = 0;
        for (; j + 3 < bk; j += 4) {
            const float32x4_t p = exp_neon_f32(vsubq_f32(vld1q_f32(sr + j), vm));
            vst1q_f32(sr + j, p);
            vsum = vaddq_f32(vsum, p);
        }
        float row_sum = vaddvq_f32(vsum);
        for (; j < bk; ++j) {
            const float p = std::exp(sr[j] - m_new);
            sr[j] = p;
            row_sum += p;
        }
        for (int pad = bk; pad < bk_stride; ++pad) sr[pad] = 0.0f;
        l_row[i] += row_sum;
    }
}
#endif // GLIMMER_VISION_NEON

// ---- Unified runtime SIMD dispatch table ----
struct VisionSimdOps {
    int mr = 4;
    int nr = 8;
    void (*ukernel)(int, const float*, const float*, float*, int, int, int, const float*, bool) noexcept = nullptr;
    void (*gelu)(float*, size_t) noexcept = nullptr;
    void (*softmax_tile)(float*, float*, float*, float*, int, int, int, int, float) noexcept = nullptr;
    void (*pack_bf16)(const uint16_t*, size_t, int, int, float*) noexcept = nullptr;
    void (*pack_f16)(const uint16_t*, size_t, int, int, float*) noexcept = nullptr;
};

VisionSimdOps select_simd_ops(SimdLevel lvl) noexcept {
    VisionSimdOps ops;
#if defined(GLIMMER_VISION_NEON)
    (void)lvl;
    ops.mr = 8;
    ops.nr = 8;
    ops.ukernel = &gemm_ukernel_8x8_neon;
    ops.gelu = &gelu_f32_neon;
    ops.softmax_tile = &softmax_tile_neon;
#elif defined(__x86_64__) || defined(_M_X64)
    if (lvl == SimdLevel::Avx512) {
        ops.mr = 8;
        ops.nr = 32;
        ops.ukernel = &vision_cpu::gemm_ukernel_8x32_avx512;
        ops.gelu = &vision_cpu::gelu_f32_avx512;
        ops.softmax_tile = &vision_cpu::softmax_tile_avx512;
        ops.pack_bf16 = &vision_cpu::pack_bf16_panel_32_avx512;
        ops.pack_f16 = &vision_cpu::pack_f16_panel_32_avx512;
    } else if (lvl == SimdLevel::Avx2) {
        ops.mr = 6;
        ops.nr = 16;
        ops.ukernel = &vision_cpu::gemm_ukernel_6x16_avx2;
        ops.gelu = &vision_cpu::gelu_f32_avx2;
        ops.softmax_tile = &vision_cpu::softmax_tile_avx2;
        ops.pack_bf16 = &vision_cpu::pack_bf16_panel_16_avx2;
        ops.pack_f16 = &vision_cpu::pack_f16_panel_16_avx2;
    } else {
        ops.mr = 4;
        ops.nr = 8;
        ops.ukernel = &gemm_ukernel_4x8_scalar;
        ops.gelu = &gelu_f32_scalar;
        ops.softmax_tile = &softmax_tile_scalar;
    }
#else
    (void)lvl;
    ops.mr = 4;
    ops.nr = 8;
    ops.ukernel = &gemm_ukernel_4x8_scalar;
    ops.gelu = &gelu_f32_scalar;
    ops.softmax_tile = &softmax_tile_scalar;
#endif
    return ops;
}

struct RawTensor {
    const uint8_t* data = nullptr;
    int qtype = 0;
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
};

struct LayerWeights {
    RawTensor ln1_w, ln1_b, ln2_w, ln2_b;
    RawTensor q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b;
    RawTensor ffn_up_w, ffn_up_b, ffn_down_w, ffn_down_b;
};

// Aligned buffer helper (64-byte aligned for AVX-512/AVX2/NEON cache-line safety).
struct AlignedF32Buf {
    std::vector<uint8_t> raw;
    float* ptr = nullptr;
    size_t cap = 0;

    void ensure(size_t count) {
        if (count <= cap && ptr != nullptr) return;
        raw.resize(count * sizeof(float) + 64u);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(raw.data());
        const uintptr_t aligned = (addr + 63u) & ~static_cast<uintptr_t>(63u);
        ptr = reinterpret_cast<float*>(aligned);
        cap = count;
    }
};

// Pack A[m0..m0+mc, k0..k0+kb) into MR-row micro-panels: ap[panel][k * MR + i]
inline void pack_a_tile(const float* A, int lda, int m0, int mc, int k0, int kb,
                        int MR, float* ap) noexcept {
    for (int i0 = 0; i0 < mc; i0 += MR) {
        const int mr_v = std::min(MR, mc - i0);
        float* dst = ap + static_cast<size_t>(i0) * static_cast<size_t>(kb);
        for (int k = 0; k < kb; ++k) {
            float* dk = dst + static_cast<size_t>(k) * static_cast<size_t>(MR);
            for (int i = 0; i < mr_v; ++i) {
                dk[i] = A[static_cast<size_t>(m0 + i0 + i) * static_cast<size_t>(lda) + k0 + k];
            }
            for (int i = mr_v; i < MR; ++i) dk[i] = 0.0f;
        }
    }
}

// Dequantize & pack a single NR-wide weight panel W[n0..n0+nr_v, k0..k0+kb) -> bp[k * NR + j]
void pack_w_panel(const RawTensor& w, int n0, int nr_v, int k0, int kb,
                  int NR, const VisionSimdOps& ops, float* bp, float* tmp_row) {
    if (w.qtype == 0) {
        const float* wf = reinterpret_cast<const float*>(w.data);
        const size_t stride = w.row_bytes / sizeof(float);
        for (int j = 0; j < nr_v; ++j) {
            const float* row = wf + static_cast<size_t>(n0 + j) * stride + k0;
            for (int k = 0; k < kb; ++k) bp[static_cast<size_t>(k) * NR + j] = row[k];
        }
        if (nr_v < NR) {
            for (int k = 0; k < kb; ++k) {
                for (int j = nr_v; j < NR; ++j) bp[static_cast<size_t>(k) * NR + j] = 0.0f;
            }
        }
        return;
    }
    if (w.qtype == 30 && ops.pack_bf16 != nullptr) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(w.data);
        const size_t stride = w.row_bytes / sizeof(uint16_t);
        ops.pack_bf16(wb + static_cast<size_t>(n0) * stride + k0, stride, nr_v, kb, bp);
        return;
    }
    if (w.qtype == 1 && ops.pack_f16 != nullptr) {
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(w.data);
        const size_t stride = w.row_bytes / sizeof(uint16_t);
        ops.pack_f16(wh + static_cast<size_t>(n0) * stride + k0, stride, nr_v, kb, bp);
        return;
    }
    int blk_elems = 1, blk_bytes = 4;
    if (!vision_qtype_block_geom(w.qtype, blk_elems, blk_bytes) ||
        (k0 % blk_elems) != 0 || (kb % blk_elems) != 0) {
        throw std::runtime_error("Unsupported vision weight qtype or unaligned block: " +
                                 std::to_string(w.qtype));
    }
    const size_t byte_off = static_cast<size_t>(k0 / blk_elems) * static_cast<size_t>(blk_bytes);
    for (int j = 0; j < nr_v; ++j) {
        const uint8_t* wrow = w.data + static_cast<size_t>(n0 + j) * w.row_bytes + byte_off;
        if (!dequant_row(w.qtype, wrow, tmp_row, kb)) {
            throw std::runtime_error("Failed to dequantize vision weight qtype: " +
                                     std::to_string(w.qtype));
        }
        for (int k = 0; k < kb; ++k) bp[static_cast<size_t>(k) * NR + j] = tmp_row[k];
    }
    if (nr_v < NR) {
        for (int k = 0; k < kb; ++k) {
            for (int j = nr_v; j < NR; ++j) bp[static_cast<size_t>(k) * NR + j] = 0.0f;
        }
    }
}

#if defined(STRATA_VISION_CUDA)
inline bool vision_cuda_env_allowed() noexcept {
    static const bool ok = []() {
        const char* e = std::getenv("MUSE_VISION_CPU");
        return !(e && *e && *e != '0');
    }();
    return ok;
}

inline uint16_t f32_to_bf16_rne_host(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(float));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}
#endif

struct LinearContext {
    VisionThreadPool& pool;
    VisionSimdOps ops;
    std::vector<AlignedF32Buf> ap_bufs;
    std::vector<AlignedF32Buf> bp_bufs;
    std::vector<AlignedF32Buf> tmp_bufs;
    std::vector<uint16_t> w_bf16_scratch;
    std::atomic<bool> cancelled{false};
    const std::function<bool()>* should_cancel = nullptr;
    int gpu_ops = 0;
    int total_ops = 0;
    bool logged_gpu_fallback = false;

    LinearContext(VisionThreadPool& p, VisionSimdOps o, const std::function<bool()>* cancel_cb)
        : pool(p), ops(o),
          ap_bufs(static_cast<size_t>(p.num_threads())),
          bp_bufs(static_cast<size_t>(p.num_threads())),
          tmp_bufs(static_cast<size_t>(p.num_threads())),
          should_cancel(cancel_cb) {}

    bool check_cancel() {
        if (cancelled.load(std::memory_order_relaxed)) return true;
        if (should_cancel && *should_cancel && (*should_cancel)()) {
            cancelled.store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
};

// Cache-blocked, register-tiled CPU GEMM: y[T, N] = x[T, K] @ w[N, K]^T + bias (or += if accum_init)
void linear_batch_cpu(LinearContext& ctx, const RawTensor& w, const float* bias,
                      const float* x, float* y, int T, bool accum_init = false) {
    const int N = w.n_out;
    const int K = w.n_in;
    if (T <= 0 || N <= 0 || K <= 0) return;

    const int MR = ctx.ops.mr;
    const int NR = ctx.ops.nr;
    constexpr int KC = 256;
    constexpr int MC = 96; // Exact multiple of MR=8, 6, 4
    const int NC = std::max(NR, (64 / NR) * NR); // 64 for AVX512/AVX2/NEON/Scalar

    const int n_tiles_n = (N + NC - 1) / NC;
    const int n_tiles_m = (T + MC - 1) / MC;

    // Shard across N when enough N-tiles exist (true for all ViT layers: N >= 1536 -> >= 24 tiles),
    // otherwise shard across (m_tile, n_tile) for small-N test matrices.
    if (n_tiles_n >= ctx.pool.num_threads() || n_tiles_m == 1) {
        ctx.pool.parallel_for(n_tiles_n, [&](int wid, int nt) {
            if (ctx.cancelled.load(std::memory_order_relaxed)) return;
            const int n0 = nt * NC;
            const int nb = std::min(NC, N - n0);
            const int n_panels = (nb + NR - 1) / NR;

            auto& ap_buf = ctx.ap_bufs[static_cast<size_t>(wid)];
            auto& bp_buf = ctx.bp_bufs[static_cast<size_t>(wid)];
            auto& tmp_buf = ctx.tmp_bufs[static_cast<size_t>(wid)];
            ap_buf.ensure(static_cast<size_t>(MC) * KC);
            bp_buf.ensure(static_cast<size_t>(n_panels) * static_cast<size_t>(NR) * KC);
            tmp_buf.ensure(KC);

            for (int k0 = 0; k0 < K; k0 += KC) {
                if (wid == 0 && ctx.check_cancel()) return;
                if (ctx.cancelled.load(std::memory_order_relaxed)) return;
                const int kb = std::min(KC, K - k0);
                const bool do_accum = (k0 > 0) || accum_init;

                // Dequantize and pack W[n0..n0+nb, k0..k0+kb) once for all T tokens.
                for (int p = 0; p < n_panels; ++p) {
                    const int j0 = p * NR;
                    const int nr_v = std::min(NR, nb - j0);
                    float* bp_panel = bp_buf.ptr + static_cast<size_t>(p) * static_cast<size_t>(NR) * kb;
                    pack_w_panel(w, n0 + j0, nr_v, k0, kb, NR, ctx.ops, bp_panel, tmp_buf.ptr);
                }

                for (int m0 = 0; m0 < T; m0 += MC) {
                    const int mc = std::min(MC, T - m0);
                    pack_a_tile(x, K, m0, mc, k0, kb, MR, ap_buf.ptr);
                    for (int i0 = 0; i0 < mc; i0 += MR) {
                        const int mr_v = std::min(MR, mc - i0);
                        const float* ap_panel = ap_buf.ptr + static_cast<size_t>(i0) * static_cast<size_t>(kb);
                        float* c_row = y + static_cast<size_t>(m0 + i0) * static_cast<size_t>(N) + n0;
                        for (int p = 0; p < n_panels; ++p) {
                            const int j0 = p * NR;
                            const int nr_v = std::min(NR, nb - j0);
                            const float* bp_panel = bp_buf.ptr + static_cast<size_t>(p) * static_cast<size_t>(NR) * kb;
                            const float* b_ptr = (!do_accum && bias) ? (bias + n0 + j0) : nullptr;
                            ctx.ops.ukernel(kb, ap_panel, bp_panel, c_row + j0, N, mr_v, nr_v, b_ptr, do_accum);
                        }
                    }
                }
            }
        });
    } else {
        const int total_tiles = n_tiles_m * n_tiles_n;
        ctx.pool.parallel_for(total_tiles, [&](int wid, int task) {
            if (ctx.cancelled.load(std::memory_order_relaxed)) return;
            const int mt = task / n_tiles_n;
            const int nt = task % n_tiles_n;
            const int m0 = mt * MC;
            const int mc = std::min(MC, T - m0);
            const int n0 = nt * NC;
            const int nb = std::min(NC, N - n0);
            const int n_panels = (nb + NR - 1) / NR;

            auto& ap_buf = ctx.ap_bufs[static_cast<size_t>(wid)];
            auto& bp_buf = ctx.bp_bufs[static_cast<size_t>(wid)];
            auto& tmp_buf = ctx.tmp_bufs[static_cast<size_t>(wid)];
            ap_buf.ensure(static_cast<size_t>(MC) * KC);
            bp_buf.ensure(static_cast<size_t>(n_panels) * static_cast<size_t>(NR) * KC);
            tmp_buf.ensure(KC);

            for (int k0 = 0; k0 < K; k0 += KC) {
                if (wid == 0 && ctx.check_cancel()) return;
                if (ctx.cancelled.load(std::memory_order_relaxed)) return;
                const int kb = std::min(KC, K - k0);
                const bool do_accum = (k0 > 0) || accum_init;

                for (int p = 0; p < n_panels; ++p) {
                    const int j0 = p * NR;
                    const int nr_v = std::min(NR, nb - j0);
                    float* bp_panel = bp_buf.ptr + static_cast<size_t>(p) * static_cast<size_t>(NR) * kb;
                    pack_w_panel(w, n0 + j0, nr_v, k0, kb, NR, ctx.ops, bp_panel, tmp_buf.ptr);
                }
                pack_a_tile(x, K, m0, mc, k0, kb, MR, ap_buf.ptr);
                for (int i0 = 0; i0 < mc; i0 += MR) {
                    const int mr_v = std::min(MR, mc - i0);
                    const float* ap_panel = ap_buf.ptr + static_cast<size_t>(i0) * static_cast<size_t>(kb);
                    float* c_row = y + static_cast<size_t>(m0 + i0) * static_cast<size_t>(N) + n0;
                    for (int p = 0; p < n_panels; ++p) {
                        const int j0 = p * NR;
                        const int nr_v = std::min(NR, nb - j0);
                        const float* bp_panel = bp_buf.ptr + static_cast<size_t>(p) * static_cast<size_t>(NR) * kb;
                        const float* b_ptr = (!do_accum && bias) ? (bias + n0 + j0) : nullptr;
                        ctx.ops.ukernel(kb, ap_panel, bp_panel, c_row + j0, N, mr_v, nr_v, b_ptr, do_accum);
                    }
                }
            }
        });
    }
}

#if defined(STRATA_VISION_CUDA)
// The matrix as BF16 rows on the host: the file's own rows, else converted in parallel into the one reused buffer.
const uint16_t* host_bf16_rows(LinearContext& ctx, const RawTensor& w) {
    const size_t K = static_cast<size_t>(w.n_in);
    if (w.qtype == 30 && w.row_bytes == K * 2u) return reinterpret_cast<const uint16_t*>(w.data);
    if (ctx.w_bf16_scratch.size() < K * static_cast<size_t>(w.n_out)) ctx.w_bf16_scratch.resize(K * static_cast<size_t>(w.n_out));
    std::atomic<bool> ok{true};
    ctx.pool.parallel_for((w.n_out + 63) / 64, [&](int wid, int cidx) {
        auto& tmp = ctx.tmp_bufs[static_cast<size_t>(wid)];
        tmp.ensure(K);
        for (int n = cidx * 64; n < std::min(w.n_out, cidx * 64 + 64) && ok.load(std::memory_order_relaxed); ++n) {
            if (!dequant_row(w.qtype, w.data + static_cast<size_t>(n) * w.row_bytes, tmp.ptr, w.n_in)) ok.store(false, std::memory_order_relaxed);
            else for (size_t k = 0; k < K; ++k) ctx.w_bf16_scratch[static_cast<size_t>(n) * K + k] = f32_to_bf16_rne_host(tmp.ptr[k]);
        }
    });
    return ok.load(std::memory_order_relaxed) ? ctx.w_bf16_scratch.data() : nullptr;
}
#endif

void linear_batch(LinearContext& ctx, const RawTensor& w, const float* bias,
                  const float* x, float* y, int T,
                  bool use_gpu = false, bool x_staged = false, bool accum_init = false) {
    const int N = w.n_out;
    const int K = w.n_in;
    if (T <= 0 || N <= 0) return;
    ++ctx.total_ops;
    (void)use_gpu;
    (void)x_staged;
#if defined(STRATA_VISION_CUDA)
    if (use_gpu && !accum_init && vision_cuda_env_allowed() && w.data != nullptr) {
        bool gpu_ok = false;
        if (vision_cuda::has_cached_weight(w.data)) {
#if defined(STRATA_GLIMMER_HIP)
            if (w.qtype == 8 && (K & 31) == 0) {
                gpu_ok = vision_cuda::linear_q8_0(w.data, nullptr, K, N, x, y, T, x_staged);
            } else {
                gpu_ok = vision_cuda::linear_bf16(w.data, nullptr, K, N, x, y, T, x_staged);
            }
#else
            gpu_ok = vision_cuda::linear_bf16(w.data, nullptr, K, N, x, y, T, x_staged);
#endif
#if defined(STRATA_GLIMMER_HIP)
        } else if (w.qtype == 8 && (K & 31) == 0) {
            gpu_ok = vision_cuda::linear_q8_0(w.data, w.data, K, N, x, y, T, x_staged);
#endif
        } else {
            const uint16_t* rows = host_bf16_rows(ctx, w);
            gpu_ok = vision_cuda::linear_bf16(w.data, rows, K, N, x, y, T, x_staged);
        }
        if (gpu_ok) {
            ++ctx.gpu_ops;
            if (bias) {
                constexpr int kTChunk = 64;
                const int n_chunks = (T + kTChunk - 1) / kTChunk;
                ctx.pool.parallel_for(n_chunks, [&](int /*wid*/, int cidx) {
                    const int t0 = cidx * kTChunk;
                    const int t1 = std::min(T, t0 + kTChunk);
                    for (int t = t0; t < t1; ++t) {
                        float* yt = y + static_cast<size_t>(t) * static_cast<size_t>(N);
                        for (int n = 0; n < N; ++n) yt[n] += bias[n];
                    }
                });
            }
            return;
        }
        if (!ctx.logged_gpu_fallback) {
            ctx.logged_gpu_fallback = true;
            std::fprintf(stderr,
                         "[glimmer] vision GPU linear fallback to fast CPU (%s) for %dx%d (T=%d)\n",
                         simd_level_name(active_simd_level()), N, K, T);
        }
    }
#endif
    linear_batch_cpu(ctx, w, bias, x, y, T, accum_init);
}

// FlashAttention-style tiled CPU multi-head bidirectional self-attention:
// Packs K and V into NR-aligned tile panels once per layer, then executes Q@K^T and P@V
// through the exact same register-tiled SIMD GEMM microkernel with online softmax.
void attention_heads_cpu(LinearContext& ctx,
                         const float* q, const float* k, const float* v, float* attn_out,
                         int P, int H, int head_dim, int n_head, float attn_scale,
                         AlignedF32Buf& k_packed_buf, AlignedF32Buf& v_packed_buf) {
    const int MR = ctx.ops.mr;
    const int NR = ctx.ops.nr;
    constexpr int Bq = 48; // Exact multiple of MR=8, 6, 4
    constexpr int Bk = 64; // Exact multiple of NR=32, 16, 8
    const int n_kblocks = (P + Bk - 1) / Bk;
    const int n_qblocks = (P + Bq - 1) / Bq;
    const int k_panels_per_blk = Bk / NR;
    const int d_panels = (head_dim + NR - 1) / NR;
    const int d_pad = d_panels * NR;

    const size_t k_blk_stride = static_cast<size_t>(k_panels_per_blk) * static_cast<size_t>(head_dim) * NR;
    const size_t k_head_stride = static_cast<size_t>(n_kblocks) * k_blk_stride;
    const size_t v_blk_stride = static_cast<size_t>(d_panels) * static_cast<size_t>(Bk) * NR;
    const size_t v_head_stride = static_cast<size_t>(n_kblocks) * v_blk_stride;

    k_packed_buf.ensure(static_cast<size_t>(n_head) * k_head_stride);
    v_packed_buf.ensure(static_cast<size_t>(n_head) * v_head_stride);

    // Phase 1: Parallel pack K and V panels across (head, kblock) tasks.
    const int pack_tasks = n_head * n_kblocks;
    ctx.pool.parallel_for(pack_tasks, [&](int /*wid*/, int tid) {
        if (ctx.cancelled.load(std::memory_order_relaxed)) return;
        const int hd = tid / n_kblocks;
        const int kb_idx = tid % n_kblocks;
        const int k0 = kb_idx * Bk;
        const int bk = std::min(Bk, P - k0);
        const int d0 = hd * head_dim;

        // Pack K^T: for each NR-wide key panel p, dst[d * NR + j] = k[(k0 + p*NR + j) * H + d0 + d]
        float* k_blk_dst = k_packed_buf.ptr + static_cast<size_t>(hd) * k_head_stride +
                           static_cast<size_t>(kb_idx) * k_blk_stride;
        for (int p = 0; p < k_panels_per_blk; ++p) {
            float* dst = k_blk_dst + static_cast<size_t>(p) * static_cast<size_t>(head_dim) * NR;
            const int j_base = p * NR;
            const int j_valid = std::max(0, std::min(NR, bk - j_base));
            for (int d = 0; d < head_dim; ++d) {
                float* dd = dst + static_cast<size_t>(d) * NR;
                for (int j = 0; j < j_valid; ++j) {
                    dd[j] = k[static_cast<size_t>(k0 + j_base + j) * static_cast<size_t>(H) + d0 + d];
                }
                for (int j = j_valid; j < NR; ++j) dd[j] = 0.0f;
            }
        }

        // Pack V: for each NR-wide head_dim panel p, dst[kk * NR + j] = v[(k0 + kk) * H + d0 + p*NR + j]
        float* v_blk_dst = v_packed_buf.ptr + static_cast<size_t>(hd) * v_head_stride +
                           static_cast<size_t>(kb_idx) * v_blk_stride;
        for (int p = 0; p < d_panels; ++p) {
            float* dst = v_blk_dst + static_cast<size_t>(p) * static_cast<size_t>(Bk) * NR;
            const int d_base = p * NR;
            const int d_valid = std::min(NR, head_dim - d_base);
            for (int kk = 0; kk < bk; ++kk) {
                const float* src = v + static_cast<size_t>(k0 + kk) * static_cast<size_t>(H) + d0 + d_base;
                float* dk = dst + static_cast<size_t>(kk) * NR;
                for (int j = 0; j < d_valid; ++j) dk[j] = src[j];
                for (int j = d_valid; j < NR; ++j) dk[j] = 0.0f;
            }
            for (int kk = bk; kk < Bk; ++kk) {
                float* dk = dst + static_cast<size_t>(kk) * NR;
                for (int j = 0; j < NR; ++j) dk[j] = 0.0f;
            }
        }
    });

    if (ctx.check_cancel()) return;

    // Phase 2: Dynamic work-stealing across (head, qblock) tasks (e.g. 16 * 86 = 1376 tasks).
    const int attn_tasks = n_head * n_qblocks;
    ctx.pool.parallel_for(attn_tasks, [&](int wid, int tid) {
        if (wid == 0 && (tid & 7) == 0 && ctx.check_cancel()) return;
        if (ctx.cancelled.load(std::memory_order_relaxed)) return;

        const int hd = tid / n_qblocks;
        const int qb_idx = tid % n_qblocks;
        const int q0 = qb_idx * Bq;
        const int bq = std::min(Bq, P - q0);
        const int d0 = hd * head_dim;

        // Per-worker L1/L2 scratch carved out of aligned worker buffers.
        const size_t ap_q_sz  = static_cast<size_t>(Bq) * static_cast<size_t>(head_dim);
        const size_t ap_p_sz  = static_cast<size_t>(Bq) * static_cast<size_t>(Bk);
        const size_t s_sz     = static_cast<size_t>(Bq) * static_cast<size_t>(Bk);
        const size_t o_sz     = static_cast<size_t>(Bq) * static_cast<size_t>(d_pad);
        auto& scratch = ctx.ap_bufs[static_cast<size_t>(wid)];
        scratch.ensure(ap_q_sz + ap_p_sz + s_sz + o_sz + 2u * Bq + 64u);

        float* ap_q   = scratch.ptr;
        float* ap_p   = ap_q + ((ap_q_sz + 15u) & ~15u);
        float* s_tile = ap_p + ((ap_p_sz + 15u) & ~15u);
        float* o_acc  = s_tile + ((s_sz + 15u) & ~15u);
        float* m_row  = o_acc + ((o_sz + 15u) & ~15u);
        float* l_row  = m_row + Bq;

        // Pack Q[q0..q0+bq, d0..d0+head_dim) into MR-row micro-panels once for all K-blocks.
        for (int i0 = 0; i0 < bq; i0 += MR) {
            const int mr_v = std::min(MR, bq - i0);
            float* dst = ap_q + static_cast<size_t>(i0) * static_cast<size_t>(head_dim);
            for (int d = 0; d < head_dim; ++d) {
                float* dd = dst + static_cast<size_t>(d) * MR;
                for (int i = 0; i < mr_v; ++i) {
                    dd[i] = q[static_cast<size_t>(q0 + i0 + i) * static_cast<size_t>(H) + d0 + d];
                }
                for (int i = mr_v; i < MR; ++i) dd[i] = 0.0f;
            }
        }

        std::memset(o_acc, 0, o_sz * sizeof(float));
        for (int i = 0; i < bq; ++i) {
            m_row[i] = -std::numeric_limits<float>::infinity();
            l_row[i] = 0.0f;
        }

        const float* k_head = k_packed_buf.ptr + static_cast<size_t>(hd) * k_head_stride;
        const float* v_head = v_packed_buf.ptr + static_cast<size_t>(hd) * v_head_stride;

        for (int kb_idx = 0; kb_idx < n_kblocks; ++kb_idx) {
            const int k0 = kb_idx * Bk;
            const int bk = std::min(Bk, P - k0);
            const float* k_blk = k_head + static_cast<size_t>(kb_idx) * k_blk_stride;
            const float* v_blk = v_head + static_cast<size_t>(kb_idx) * v_blk_stride;

            // 1. S_tile[bq, bk] = Q_tile[bq, head_dim] @ K_blk[bk, head_dim]^T
            for (int i0 = 0; i0 < bq; i0 += MR) {
                const int mr_v = std::min(MR, bq - i0);
                const float* q_panel = ap_q + static_cast<size_t>(i0) * static_cast<size_t>(head_dim);
                float* s_row = s_tile + static_cast<size_t>(i0) * Bk;
                for (int p = 0; p < k_panels_per_blk; ++p) {
                    const int j0 = p * NR;
                    if (j0 >= bk) break;
                    const int nr_v = std::min(NR, bk - j0);
                    const float* k_panel = k_blk + static_cast<size_t>(p) * static_cast<size_t>(head_dim) * NR;
                    ctx.ops.ukernel(head_dim, q_panel, k_panel, s_row + j0, Bk, mr_v, nr_v, nullptr, false);
                }
            }

            // 2. Vectorized online softmax: scales S_tile, rescales O_acc & l_row, computes exp -> P_tile.
            ctx.ops.softmax_tile(s_tile, o_acc, m_row, l_row, bq, bk, Bk, d_pad, attn_scale);

            // 3. Pack P_tile[bq, bk] into MR-row micro-panels.
            for (int i0 = 0; i0 < bq; i0 += MR) {
                const int mr_v = std::min(MR, bq - i0);
                float* dst = ap_p + static_cast<size_t>(i0) * static_cast<size_t>(bk);
                for (int kk = 0; kk < bk; ++kk) {
                    float* dk = dst + static_cast<size_t>(kk) * MR;
                    for (int i = 0; i < mr_v; ++i) {
                        dk[i] = s_tile[static_cast<size_t>(i0 + i) * Bk + kk];
                    }
                    for (int i = mr_v; i < MR; ++i) dk[i] = 0.0f;
                }
            }

            // 4. O_acc[bq, d_pad] += P_tile[bq, bk] @ V_blk[bk, d_pad]
            for (int i0 = 0; i0 < bq; i0 += MR) {
                const int mr_v = std::min(MR, bq - i0);
                const float* p_panel = ap_p + static_cast<size_t>(i0) * static_cast<size_t>(bk);
                float* o_row = o_acc + static_cast<size_t>(i0) * static_cast<size_t>(d_pad);
                for (int p = 0; p < d_panels; ++p) {
                    const int d_base = p * NR;
                    const int nr_v = std::min(NR, d_pad - d_base);
                    const float* v_panel = v_blk + static_cast<size_t>(p) * static_cast<size_t>(Bk) * NR;
                    ctx.ops.ukernel(bk, p_panel, v_panel, o_row + d_base, d_pad, mr_v, nr_v, nullptr, true);
                }
            }
        }

        // Normalize and write out to attn_out[q0..q0+bq, d0..d0+head_dim].
        for (int i = 0; i < bq; ++i) {
            const float inv = (l_row[i] > 0.0f) ? (1.0f / l_row[i]) : 0.0f;
            const float* src = o_acc + static_cast<size_t>(i) * static_cast<size_t>(d_pad);
            float* dst = attn_out + static_cast<size_t>(q0 + i) * static_cast<size_t>(H) + d0;
            for (int d = 0; d < head_dim; ++d) dst[d] = src[d] * inv;
        }
    });
}

void layer_norm_batch_mt(VisionThreadPool& pool, const float* x, const float* w, const float* b,
                         float* y, int T, int H, float eps) {
    constexpr int kChunk = 64;
    const int n_chunks = (T + kChunk - 1) / kChunk;
    pool.parallel_for(n_chunks, [&](int /*wid*/, int cidx) {
        const int t0 = cidx * kChunk;
        const int t1 = std::min(T, t0 + kChunk);
        for (int t = t0; t < t1; ++t) {
            const float* xr = x + static_cast<size_t>(t) * H;
            float* yr = y + static_cast<size_t>(t) * H;
            double mean = 0.0;
            for (int i = 0; i < H; ++i) mean += xr[i];
            mean /= static_cast<double>(H);
            double var = 0.0;
            for (int i = 0; i < H; ++i) {
                const double d = xr[i] - mean;
                var += d * d;
            }
            const float mean_f = static_cast<float>(mean);
            const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(H)) + eps);
            if (b) {
                for (int i = 0; i < H; ++i) yr[i] = (xr[i] - mean_f) * inv * w[i] + b[i];
            } else {
                for (int i = 0; i < H; ++i) yr[i] = (xr[i] - mean_f) * inv * w[i];
            }
        }
    });
}

void rms_norm_inplace_no_weight_mt(VisionThreadPool& pool, float* x, int T, int H, float eps) {
    constexpr int kChunk = 64;
    const int n_chunks = (T + kChunk - 1) / kChunk;
    pool.parallel_for(n_chunks, [&](int /*wid*/, int cidx) {
        const int t0 = cidx * kChunk;
        const int t1 = std::min(T, t0 + kChunk);
        for (int t = t0; t < t1; ++t) {
            float* row = x + static_cast<size_t>(t) * H;
            double sum_sq = 0.0;
            for (int i = 0; i < H; ++i) {
                const double v = static_cast<double>(row[i]);
                sum_sq += v * v;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(H)) + eps);
            for (int i = 0; i < H; ++i) row[i] *= inv;
        }
    });
}

void gelu_batch_mt(VisionThreadPool& pool, const VisionSimdOps& ops, float* data, size_t n) {
    constexpr size_t kChunk = 65536;
    const int n_chunks = static_cast<int>((n + kChunk - 1) / kChunk);
    pool.parallel_for(n_chunks, [&](int /*wid*/, int cidx) {
        const size_t i0 = static_cast<size_t>(cidx) * kChunk;
        const size_t len = std::min(kChunk, n - i0);
        ops.gelu(data + i0, len);
    });
}

void add_inplace_mt(VisionThreadPool& pool, float* dst, const float* src, size_t n) {
    constexpr size_t kChunk = 65536;
    const int n_chunks = static_cast<int>((n + kChunk - 1) / kChunk);
    pool.parallel_for(n_chunks, [&](int /*wid*/, int cidx) {
        const size_t i0 = static_cast<size_t>(cidx) * kChunk;
        const size_t i1 = std::min(n, i0 + kChunk);
        for (size_t i = i0; i < i1; ++i) dst[i] += src[i];
    });
}

inline bool env_flag_enabled(const char* name) noexcept {
    return parse_env_bool(std::getenv(name), false);
}

} // namespace

struct GlimmerVision::Impl {
    GgufReader reader;
    mutable std::vector<std::vector<uint8_t>> owned_bufs;
    mutable std::mutex gpu_mu;
    mutable vision_detail::CudaVisionStatePtr gpu_state;

    int image_size = 896;
    int patch_size = 14;
    int merge_size = 2;
    int n_embd = 1536;
    int n_ff = 8960;
    int n_layers = 50;
    int n_head = 16;
    int proj_dim = 6656;
    float eps = 1e-5f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std_v[3] = {0.5f, 0.5f, 0.5f};

    RawTensor patch_w0, patch_w1, pos_embd;
    RawTensor pre_ln_w, pre_ln_b, post_ln_w, post_ln_b;
    RawTensor mm0, mm1, mm2;
    std::vector<LayerWeights> layers;

    RawTensor get_tensor(const std::string& name, bool required = true) {
        size_t sidx = 0;
        const GgufTensorInfo* ti = reader.find_tensor(name, &sidx);
        if (!ti) {
            if (required) throw std::runtime_error("mmproj missing tensor: " + name);
            return RawTensor{};
        }
        if (!reader.tensor_in_bounds(*ti, sidx)) {
            throw std::runtime_error("mmproj tensor out of bounds: " + name);
        }
        RawTensor r;
        r.qtype = ti->qtype;
        constexpr uint64_t kMaxInt = static_cast<uint64_t>(std::numeric_limits<int>::max());
        if (ti->dims.size() == 1) {
            if (ti->dims[0] == 0 || ti->dims[0] > kMaxInt) {
                throw std::runtime_error("mmproj tensor has invalid shape: " + name);
            }
            r.n_in = static_cast<int>(ti->dims[0]);
            r.n_out = 1;
        } else if (ti->dims.size() >= 2) {
            if (ti->dims[0] == 0 || ti->dims[0] > kMaxInt ||
                ti->dims[1] == 0 || ti->dims[1] > kMaxInt) {
                throw std::runtime_error("mmproj tensor has invalid shape: " + name);
            }
            r.n_in = static_cast<int>(ti->dims[0]);
            r.n_out = static_cast<int>(ti->dims[1]);
        }
        r.row_bytes = qtype_row_bytes(r.qtype, r.n_in);
        if (r.n_in <= 0 || r.n_out <= 0 || r.row_bytes == 0) {
            throw std::runtime_error("mmproj tensor has invalid shape or qtype: " + name);
        }
        if (ti->dims.size() > 2) {
            const uint64_t max_rows = std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(r.row_bytes);
            uint64_t n_rows = 1;
            for (size_t d = 1; d < ti->dims.size(); ++d) {
                if (ti->dims[d] == 0 || ti->dims[d] > max_rows / n_rows) {
                    throw std::runtime_error("mmproj tensor exceeds bounds: " + name);
                }
                n_rows *= ti->dims[d];
            }
        }
        const uint8_t* ptr = reader.shard(sidx).tensor_ptr(*ti);
        if (!ptr) {
            std::vector<uint8_t> buf;
            reader.read_tensor_bytes(name, buf);
            owned_bufs.push_back(std::move(buf));
            ptr = owned_bufs.back().data();
        }
        r.data = ptr;
        return r;
    }

    // #11568: The patch convolution is evaluated as a dense [H, 3*P*P] matrix.
    // Keep the original F32/F16 storage; CPU packing widens F16 to F32 cleanly.
    RawTensor get_patch_tensor(const std::string& name, bool required = true) {
        RawTensor r = get_tensor(name, required);
        if (!r.data) return r;
        if (r.qtype != 0 && r.qtype != 1) {
            throw std::runtime_error("mmproj expected F32 or F16 patch tensor for " + name +
                                     " (got qtype " + std::to_string(r.qtype) + ")");
        }
        const uint64_t patch_area = static_cast<uint64_t>(patch_size) * static_cast<uint64_t>(patch_size);
        if (patch_size <= 0 || n_embd <= 0 ||
            patch_area > static_cast<uint64_t>(std::numeric_limits<int>::max()) / 3u) {
            throw std::runtime_error("mmproj invalid patch dimensions: " + name);
        }
        r.n_in = static_cast<int>(3u * patch_area);
        r.n_out = n_embd;
        r.row_bytes = qtype_row_bytes(r.qtype, r.n_in);
        const auto* ti = reader.find_tensor(name);
        if (r.row_bytes == 0 ||
            r.row_bytes > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(r.n_out) ||
            tensor_payload_bytes(r.qtype, ti->dims) != static_cast<uint64_t>(r.row_bytes) * r.n_out) {
            throw std::runtime_error("mmproj invalid patch tensor shape: " + name);
        }
        return r;
    }

    static const float* as_f32(const RawTensor& t, const std::string& label) {
        if (!t.data || t.qtype != 0) {
            throw std::runtime_error("mmproj expected F32 tensor for " + label +
                                     " (got qtype " + std::to_string(t.qtype) + ")");
        }
        return reinterpret_cast<const float*>(t.data);
    }
};

GlimmerVision::GlimmerVision() : impl_(std::make_unique<Impl>()) {}
GlimmerVision::~GlimmerVision() {
    release_gpu_cache();
}

void GlimmerVision::set_use_gpu(bool enable) {
    if (use_gpu_ && !enable) {
        release_gpu_cache();
    }
    use_gpu_ = enable;
}

void GlimmerVision::set_gpu_mode(VisionGpuMode mode) {
    gpu_opt_explicit_ = true;
    gpu_mode_ = mode;
    if (mode != VisionGpuMode::Resident && impl_) {
        std::lock_guard<std::mutex> lk(impl_->gpu_mu);
        impl_->gpu_state.reset();
    }
}

void GlimmerVision::set_gpu_options(bool enabled, bool resident) {
    if (!enabled) {
        set_gpu_mode(VisionGpuMode::Off);
    } else {
        set_gpu_mode(resident ? VisionGpuMode::Resident : VisionGpuMode::Stream2Slot);
    }
}

size_t GlimmerVision::estimated_resident_bytes() const noexcept {
    if (!loaded_ || !impl_) return 0u;
    const size_t H = static_cast<size_t>(impl_->n_embd);
    const size_t I = static_cast<size_t>(impl_->n_ff);
    const size_t L = static_cast<size_t>(impl_->n_layers);
    const size_t layer_elems = 4u * H * H + 2u * I * H;
    const size_t mm_elems = static_cast<size_t>(impl_->mm0.n_in) * static_cast<size_t>(impl_->mm0.n_out) +
                            static_cast<size_t>(impl_->mm1.n_in) * static_cast<size_t>(impl_->mm1.n_out) +
                            static_cast<size_t>(impl_->mm2.n_in) * static_cast<size_t>(impl_->mm2.n_out);
    return (L * layer_elems + mm_elems) * sizeof(uint16_t) +
           (L * (9u * H + I) + 4u * H) * sizeof(float);
}

void GlimmerVision::release_gpu_cache() {
    if (impl_) {
        std::lock_guard<std::mutex> lk(impl_->gpu_mu);
        impl_->gpu_state.reset();
    }
#if defined(STRATA_VISION_CUDA)
    vision_cuda::clear_cache();
#endif
}

bool GlimmerVision::load(const std::string& mmproj_gguf, std::string& err) {
    release_gpu_cache();
    try {
        impl_->owned_bufs.clear();
        impl_->reader = GgufReader::open(mmproj_gguf, /*use_mmap=*/true);

        impl_->proj_dim   = impl_->reader.get_i32("clip.vision.projection_dim", impl_->proj_dim);
        impl_->image_size = impl_->reader.get_i32("clip.vision.image_size", impl_->image_size);
        impl_->patch_size = impl_->reader.get_i32("clip.vision.patch_size", impl_->patch_size);
        impl_->n_embd     = impl_->reader.get_i32("clip.vision.embedding_length", impl_->n_embd);
        impl_->n_ff       = impl_->reader.get_i32("clip.vision.feed_forward_length", impl_->n_ff);
        impl_->n_layers   = impl_->reader.get_i32("clip.vision.block_count", impl_->n_layers);
        impl_->n_head     = impl_->reader.get_i32("clip.vision.attention.head_count", impl_->n_head);
        impl_->merge_size = impl_->reader.get_i32("clip.vision.spatial_merge_size", impl_->merge_size);
        impl_->eps        = impl_->reader.get_f32("clip.vision.attention.layer_norm_epsilon", impl_->eps);

        const auto mean_arr = impl_->reader.get_f32_array("clip.vision.image_mean");
        if (mean_arr.size() == 3) std::memcpy(impl_->mean, mean_arr.data(), 12);
        const auto std_arr = impl_->reader.get_f32_array("clip.vision.image_std");
        if (std_arr.size() == 3) std::memcpy(impl_->std_v, std_arr.data(), 12);

        impl_->patch_w0 = impl_->get_patch_tensor("v.patch_embd.weight");
        impl_->patch_w1 = impl_->get_patch_tensor("v.patch_embd.weight.1", false);
        impl_->pos_embd = impl_->get_tensor("v.position_embd.weight");
        impl_->pre_ln_w = impl_->get_tensor("v.pre_ln.weight");
        impl_->pre_ln_b = impl_->get_tensor("v.pre_ln.bias");
        impl_->post_ln_w = impl_->get_tensor("v.post_ln.weight");
        impl_->post_ln_b = impl_->get_tensor("v.post_ln.bias");
        impl_->mm0 = impl_->get_tensor("mm.0.weight");
        impl_->mm1 = impl_->get_tensor("mm.1.weight");
        impl_->mm2 = impl_->get_tensor("mm.2.weight");
        impl_->layers.resize(static_cast<size_t>(impl_->n_layers));
        for (int l = 0; l < impl_->n_layers; ++l) {
            const std::string pfx = "v.blk." + std::to_string(l) + ".";
            auto& lw = impl_->layers[l];
            lw.ln1_w = impl_->get_tensor(pfx + "ln1.weight");
            lw.ln1_b = impl_->get_tensor(pfx + "ln1.bias");
            lw.ln2_w = impl_->get_tensor(pfx + "ln2.weight");
            lw.ln2_b = impl_->get_tensor(pfx + "ln2.bias");
            lw.q_w = impl_->get_tensor(pfx + "attn_q.weight");
            lw.q_b = impl_->get_tensor(pfx + "attn_q.bias");
            lw.k_w = impl_->get_tensor(pfx + "attn_k.weight");
            lw.k_b = impl_->get_tensor(pfx + "attn_k.bias");
            lw.v_w = impl_->get_tensor(pfx + "attn_v.weight");
            lw.v_b = impl_->get_tensor(pfx + "attn_v.bias");
            lw.out_w = impl_->get_tensor(pfx + "attn_out.weight");
            lw.out_b = impl_->get_tensor(pfx + "attn_out.bias");
            lw.ffn_up_w = impl_->get_tensor(pfx + "ffn_up.weight");
            lw.ffn_up_b = impl_->get_tensor(pfx + "ffn_up.bias");
            lw.ffn_down_w = impl_->get_tensor(pfx + "ffn_down.weight");
            lw.ffn_down_b = impl_->get_tensor(pfx + "ffn_down.bias");
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    proj_dim_ = impl_->proj_dim;
    image_size_ = impl_->image_size;
    patch_size_ = impl_->patch_size;
    merge_size_ = impl_->merge_size;
    loaded_ = true;
    return true;
}

bool GlimmerVision::encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err,
                                      const std::function<bool()>& should_cancel) const {
    return encode_image_file_traced(image_path, out, nullptr, err, should_cancel);
}

bool GlimmerVision::encode_image_bytes(const uint8_t* bytes, size_t n_bytes, VisionImageResult& out,
                                       std::string& err,
                                       const std::function<bool()>& should_cancel) const {
    return encode_image_bytes_traced(bytes, n_bytes, out, nullptr, err, should_cancel);
}

bool GlimmerVision::encode_image_file_traced(const std::string& image_path, VisionImageResult& out,
                                             VisionTrace* trace, std::string& err,
                                             const std::function<bool()>& should_cancel) const {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }
    FILE* f = std::fopen(image_path.c_str(), "rb");
    if (!f) { err = "failed to open image: " + image_path; return false; }
    std::vector<uint8_t> bytes;
    uint8_t buf[65536];
    while (true) {
        const size_t got = std::fread(buf, 1, sizeof(buf), f);
        if (got > 0) bytes.insert(bytes.end(), buf, buf + got);
        if (got < sizeof(buf)) {
            if (std::ferror(f)) {
                std::fclose(f);
                err = "failed to read image: " + image_path;
                return false;
            }
            break;
        }
    }
    std::fclose(f);
    if (bytes.empty()) { err = "failed to decode image: " + image_path; return false; }
    if (!encode_image_bytes_traced(bytes.data(), bytes.size(), out, trace, err, should_cancel)) {
        if (err == "failed to decode image bytes") err = "failed to decode image: " + image_path;
        return false;
    }
    return true;
}

bool GlimmerVision::encode_image_bytes_traced(const uint8_t* bytes, size_t n_bytes, VisionImageResult& out,
                                              VisionTrace* trace, std::string& err,
                                              const std::function<bool()>& should_cancel) const {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }
    if (!bytes || n_bytes == 0 || n_bytes > static_cast<size_t>(std::numeric_limits<int>::max())) {
        err = "failed to decode image bytes";
        return false;
    }

    const auto t_start = std::chrono::steady_clock::now();
    VisionGpuMode mode = gpu_mode_;
    bool auto_fast_attempt = false;
    if (!gpu_opt_explicit_) {
        const char* fast_env = std::getenv("GLIMMER_VISION_GPU_FAST");
        const bool fast_explicit_off = (fast_env != nullptr && parse_env_bool(fast_env, true) == false);
        if (fast_env != nullptr && parse_env_bool(fast_env, false)) {
            mode = env_flag_enabled("GLIMMER_VISION_GPU_RESIDENT")
                       ? VisionGpuMode::Resident
                       : VisionGpuMode::Stream2Slot;
        } else if (use_gpu_ && !fast_explicit_off && vision_detail::cuda_vision_available()) {
            // Default-ON zero-env Universal ALL-GPU Dynamic Elastic Vision (sm_80+ Stream2Slot BF16 TC,
            // 0 MiB idle VRAM; auto Warm-Keep Resident only when engine confirms >= ViT + 1 GiB spare).
            mode = (env_flag_enabled("GLIMMER_VISION_GPU_RESIDENT") || auto_resident_)
                       ? VisionGpuMode::Resident
                       : VisionGpuMode::Stream2Slot;
            auto_fast_attempt = true;
        } else {
            mode = VisionGpuMode::Off;
        }
    }
    const bool use_gpu_fast = (mode != VisionGpuMode::Off);
    int img_w = 0, img_h = 0, img_c = 0;
    unsigned char* raw = stbi_load_from_memory(bytes, static_cast<int>(n_bytes), &img_w, &img_h, &img_c, 3);
    if (!raw) { err = "failed to decode image bytes"; return false; }

    struct RawFreeGuard {
        unsigned char* p = nullptr;
        ~RawFreeGuard() { if (p) stbi_image_free(p); }
    } raw_guard{raw};

#if defined(STRATA_VISION_CUDA)
    struct GpuEncodeScope {
        bool enabled = false;
        ~GpuEncodeScope() {
            if (enabled) vision_cuda::end_image_encode();
        }
    } gpu_scope{use_gpu_};
#endif

    const int P = impl_->patch_size;
    const int H = impl_->n_embd;
    const int I = impl_->n_ff;
    const int n_head = impl_->n_head;
    const int head_dim = H / n_head;
    const int M = impl_->merge_size;
    const int align = P * M;

    // Aspect-ratio-preserving rectangular grid up to (image_size / align)^2 merged tokens
    // (= 4096 patches / 1024 merged tokens for Muse-Glimmer image_size=896, P=14, M=2).
    // Square inputs produce the exact same S x S dimensions as before.
    int out_w = 0;
    int out_h = 0;
    {
        const int max_side_tok = std::max(1, impl_->image_size / align);
        const int max_tok = max_side_tok * max_side_tok;
        const int min_side_tok = std::min(max_side_tok, 8);
        const int min_tok = min_side_tok * min_side_tok;
        if (img_w == img_h) {
            const int S = std::max(std::min(impl_->image_size, align * 8),
                                   std::min(impl_->image_size, ((img_w + align - 1) / align) * align));
            out_w = S;
            out_h = S;
        } else {
            double fw = static_cast<double>(img_w) / static_cast<double>(align);
            double fh = static_cast<double>(img_h) / static_cast<double>(align);
            const double area = fw * fh;
            if (area > static_cast<double>(max_tok)) {
                const double sc = std::sqrt(static_cast<double>(max_tok) / area);
                fw *= sc;
                fh *= sc;
            } else if (area < static_cast<double>(min_tok)) {
                const double sc = std::sqrt(static_cast<double>(min_tok) / area);
                fw *= sc;
                fh *= sc;
            }
            const double target_ar = static_cast<double>(img_w) / static_cast<double>(img_h);
            const int w_cands[2] = {
                std::max(1, static_cast<int>(std::floor(fw))),
                std::max(1, static_cast<int>(std::ceil(fw)))
            };
            const int h_cands[2] = {
                std::max(1, static_cast<int>(std::floor(fh))),
                std::max(1, static_cast<int>(std::ceil(fh)))
            };
            int best_nx = 0;
            int best_ny = 0;
            double best_err = std::numeric_limits<double>::infinity();
            for (int cx : w_cands) {
                for (int cy : h_cands) {
                    if (cx * cy > max_tok) continue;
                    const double ar = static_cast<double>(cx) / static_cast<double>(cy);
                    const double ar_err = std::abs(std::log(ar / target_ar));
                    const bool better = (ar_err < best_err - 1e-12) ||
                                        (std::abs(ar_err - best_err) <= 1e-12 &&
                                         cx * cy > best_nx * best_ny);
                    if (better) {
                        best_err = ar_err;
                        best_nx = cx;
                        best_ny = cy;
                    }
                }
            }
            if (best_nx == 0 || best_ny == 0) {
                best_nx = std::max(1, static_cast<int>(std::floor(fw)));
                best_ny = std::max(1, static_cast<int>(std::floor(fh)));
                while (best_nx * best_ny > max_tok) {
                    if (best_nx >= best_ny && best_nx > 1) {
                        --best_nx;
                    } else if (best_ny > 1) {
                        --best_ny;
                    } else {
                        break;
                    }
                }
            }
            out_w = best_nx * align;
            out_h = best_ny * align;
        }
    }
    const int grid_w = out_w / P;
    const int grid_h = out_h / P;
    const int max_grid = std::max(grid_w, grid_h);
    const int n_patches = grid_w * grid_h;
    const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    int n_threads = hw_threads;
    if (const char* lim = std::getenv("NCXV_THREADS")) {
        char* end = nullptr;
        const long v = std::strtol(lim, &end, 10);
        if (end == lim || *end != '\0' || v <= 0) {
            err = "NCXV_THREADS must be a positive integer";
            return false;
        }
        const long max_i = static_cast<long>(std::numeric_limits<int>::max());
        n_threads = std::min(n_threads, static_cast<int>(std::min(v, max_i)));
    } else if (!use_gpu_ && cpu_thread_cap_pct_ > 0 && cpu_thread_cap_pct_ < 100) {
        n_threads = std::max(1, (hw_threads * cpu_thread_cap_pct_) / 100);
    }

    const SimdLevel simd_lvl = active_simd_level();
    const VisionSimdOps simd_ops = select_simd_ops(simd_lvl);
    VisionThreadPool pool(n_threads);
    LinearContext ctx(pool, simd_ops, should_cancel ? &should_cancel : nullptr);

    if (ctx.check_cancel()) { err = "cancelled"; return false; }

    // 1. Parallel aspect-ratio-preserving separable Lanczos-3 resize to out_w x out_h and normalize with (x/255 - mean) / std (#11287)
    std::vector<float> pix(static_cast<size_t>(3) * static_cast<size_t>(out_h) * static_cast<size_t>(out_w));
    {
        if (out_w == img_w && out_h == img_h) {
            constexpr int kRowChunk = 16;
            const int n_chunks = (out_h + kRowChunk - 1) / kRowChunk;
            pool.parallel_for(n_chunks, [&](int /*wid*/, int cidx) {
                const int y0 = cidx * kRowChunk;
                const int y1 = std::min(out_h, y0 + kRowChunk);
                for (int y = y0; y < y1; ++y) {
                    for (int x = 0; x < out_w; ++x) {
                        const unsigned char* sp = raw + (static_cast<size_t>(y) * img_w + x) * 3u;
                        for (int c = 0; c < 3; ++c) {
                            const float v = static_cast<float>(sp[c]) / 255.0f;
                            pix[(static_cast<size_t>(c) * out_h + y) * out_w + x] = (v - impl_->mean[c]) / impl_->std_v[c];
                        }
                    }
                }
            });
        } else {
            auto lanczos3 = [](double x) noexcept -> double {
                const double ax = std::abs(x);
                if (ax >= 3.0) return 0.0;
                if (ax < 1e-9) return 1.0;
                constexpr double kPi = 3.14159265358979323846;
                const double px = kPi * ax;
                return (std::sin(px) / px) * (std::sin(px / 3.0) / (px / 3.0));
            };
            struct FilterTap {
                int start = 0;
                int count = 0;
                int w_off = 0;
            };
            auto build_taps = [&](int src_n, int dst_n, std::vector<FilterTap>& taps, std::vector<float>& weights) {
                taps.resize(static_cast<size_t>(dst_n));
                weights.clear();
                const double ratio = static_cast<double>(src_n) / static_cast<double>(dst_n);
                const double scale = std::max(1.0, ratio);
                const double support = 3.0 * scale;
                for (int d = 0; d < dst_n; ++d) {
                    const double center = (static_cast<double>(d) + 0.5) * ratio - 0.5;
                    const int left = std::max(0, static_cast<int>(std::ceil(center - support)));
                    const int right = std::min(src_n - 1, static_cast<int>(std::floor(center + support)));
                    const int w_off = static_cast<int>(weights.size());
                    double wsum = 0.0;
                    for (int s = left; s <= right; ++s) {
                        const double w = lanczos3((static_cast<double>(s) - center) / scale);
                        weights.push_back(static_cast<float>(w));
                        wsum += w;
                    }
                    if (wsum > 0.0) {
                        const float inv = static_cast<float>(1.0 / wsum);
                        for (int i = w_off; i < static_cast<int>(weights.size()); ++i) weights[static_cast<size_t>(i)] *= inv;
                    } else if (left <= right) {
                        weights[static_cast<size_t>(w_off)] = 1.0f;
                    }
                    taps[static_cast<size_t>(d)] = {left, right - left + 1, w_off};
                }
            };
            std::vector<FilterTap> x_taps, y_taps;
            std::vector<float> x_w, y_w;
            build_taps(img_w, out_w, x_taps, x_w);
            build_taps(img_h, out_h, y_taps, y_w);

            // Pass 1: horizontal resample [img_h, img_w, 3] -> tmp [img_h, out_w, 3]
            std::vector<float> tmp(static_cast<size_t>(img_h) * static_cast<size_t>(out_w) * 3u);
            {
                constexpr int kRowChunk = 16;
                const int n_chunks = (img_h + kRowChunk - 1) / kRowChunk;
                pool.parallel_for(n_chunks, [&](int /*wid*/, int cidx) {
                    const int y0 = cidx * kRowChunk;
                    const int y1 = std::min(img_h, y0 + kRowChunk);
                    for (int y = y0; y < y1; ++y) {
                        const unsigned char* srow = raw + static_cast<size_t>(y) * static_cast<size_t>(img_w) * 3u;
                        float* drow = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(out_w) * 3u;
                        for (int x = 0; x < out_w; ++x) {
                            const auto& tp = x_taps[static_cast<size_t>(x)];
                            float r = 0.0f, g = 0.0f, b = 0.0f;
                            for (int i = 0; i < tp.count; ++i) {
                                const float w = x_w[static_cast<size_t>(tp.w_off + i)];
                                const unsigned char* sp = srow + static_cast<size_t>(tp.start + i) * 3u;
                                r += w * static_cast<float>(sp[0]);
                                g += w * static_cast<float>(sp[1]);
                                b += w * static_cast<float>(sp[2]);
                            }
                            drow[x * 3 + 0] = r;
                            drow[x * 3 + 1] = g;
                            drow[x * 3 + 2] = b;
                        }
                    }
                });
            }
            // Pass 2: vertical resample tmp [img_h, out_w, 3] -> pix [3, out_h, out_w]
            {
                constexpr int kRowChunk = 16;
                const int n_chunks = (out_h + kRowChunk - 1) / kRowChunk;
                pool.parallel_for(n_chunks, [&](int /*wid*/, int cidx) {
                    const int y0 = cidx * kRowChunk;
                    const int y1 = std::min(out_h, y0 + kRowChunk);
                    for (int y = y0; y < y1; ++y) {
                        const auto& tp = y_taps[static_cast<size_t>(y)];
                        for (int x = 0; x < out_w; ++x) {
                            float rgb[3] = {0.0f, 0.0f, 0.0f};
                            for (int i = 0; i < tp.count; ++i) {
                                const float w = y_w[static_cast<size_t>(tp.w_off + i)];
                                const float* sp = tmp.data() + (static_cast<size_t>(tp.start + i) * out_w + x) * 3u;
                                rgb[0] += w * sp[0];
                                rgb[1] += w * sp[1];
                                rgb[2] += w * sp[2];
                            }
                            for (int c = 0; c < 3; ++c) {
                                const float clamped = std::max(0.0f, std::min(255.0f, rgb[c])) / 255.0f;
                                pix[(static_cast<size_t>(c) * out_h + y) * out_w + x] = (clamped - impl_->mean[c]) / impl_->std_v[c];
                            }
                        }
                    }
                });
            }
        }
    }
    stbi_image_free(raw);
    raw_guard.p = nullptr;

    // 2. Patch embedding: extract [n_patches, patch_k] in parallel, then tiled GEMM with patch_w0 (+ patch_w1).
    const int patch_k = 3 * P * P;
    std::vector<float> patches(static_cast<size_t>(n_patches) * patch_k);
    pool.parallel_for(grid_h, [&](int /*wid*/, int py) {
        for (int px = 0; px < grid_w; ++px) {
            const int pid = py * grid_w + px;
            float* dst_p = patches.data() + static_cast<size_t>(pid) * patch_k;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < P; ++dy) {
                    const size_t src = (static_cast<size_t>(c) * out_h + (py * P + dy)) * out_w + (px * P);
                    std::memcpy(dst_p + (c * P + dy) * P, pix.data() + src, static_cast<size_t>(P) * sizeof(float));
                }
            }
        }
    });
    pix.clear();
    pix.shrink_to_fit();

    std::vector<float> x(static_cast<size_t>(n_patches) * H, 0.0f);
    linear_batch_cpu(ctx, impl_->patch_w0, nullptr, patches.data(), x.data(), n_patches, /*accum_init=*/false);
    if (impl_->patch_w1.data) {
        linear_batch_cpu(ctx, impl_->patch_w1, nullptr, patches.data(), x.data(), n_patches, /*accum_init=*/true);
    }
    patches.clear();
    patches.shrink_to_fit();

    // 3. Parallel learned position embeddings (bilinearly interpolated from pos_g x pos_g to grid_h x grid_w)
    const int pos_n = impl_->pos_embd.n_out;
    const int pos_g = static_cast<int>(std::round(std::sqrt(static_cast<double>(pos_n))));
    const float* pe = Impl::as_f32(impl_->pos_embd, "pos_embd");
    pool.parallel_for(grid_h, [&](int /*wid*/, int py) {
        const float sy = (static_cast<float>(py) + 0.5f) * static_cast<float>(pos_g) / static_cast<float>(grid_h) - 0.5f;
        const int y0 = std::max(0, std::min(pos_g - 1, static_cast<int>(std::floor(sy))));
        const int y1 = std::min(pos_g - 1, y0 + 1);
        const float fy = std::max(0.0f, std::min(1.0f, sy - static_cast<float>(y0)));
        for (int px = 0; px < grid_w; ++px) {
            const float sx = (static_cast<float>(px) + 0.5f) * static_cast<float>(pos_g) / static_cast<float>(grid_w) - 0.5f;
            const int x0 = std::max(0, std::min(pos_g - 1, static_cast<int>(std::floor(sx))));
            const int x1 = std::min(pos_g - 1, x0 + 1);
            const float fx = std::max(0.0f, std::min(1.0f, sx - static_cast<float>(x0)));
            const float* p00 = pe + static_cast<size_t>(y0 * pos_g + x0) * H;
            const float* p01 = pe + static_cast<size_t>(y0 * pos_g + x1) * H;
            const float* p10 = pe + static_cast<size_t>(y1 * pos_g + x0) * H;
            const float* p11 = pe + static_cast<size_t>(y1 * pos_g + x1) * H;
            float* dst = x.data() + static_cast<size_t>(py * grid_w + px) * H;
            for (int h = 0; h < H; ++h) {
                const float v0 = p00[h] + (p01[h] - p00[h]) * fx;
                const float v1 = p10[h] + (p11[h] - p10[h]) * fx;
                dst[h] += v0 + (v1 - v0) * fy;
            }
        }
    });

    // 4. Precompute 2D RoPE cos/sin tables ONCE per image (replaces 157M std::pow/sin/cos calls!)
    const int half_d = head_dim >> 1;
    const int qtr_d = half_d >> 1;
    std::vector<float> rope_cos(static_cast<size_t>(max_grid) * static_cast<size_t>(qtr_d));
    std::vector<float> rope_sin(static_cast<size_t>(max_grid) * static_cast<size_t>(qtr_d));
    {
        std::vector<float> freqs(static_cast<size_t>(qtr_d));
        for (int i = 0; i < qtr_d; ++i) {
            freqs[static_cast<size_t>(i)] =
                std::pow(10000.0f, -static_cast<float>(2 * i) / static_cast<float>(half_d));
        }
        for (int p = 0; p < max_grid; ++p) {
            const float pos = static_cast<float>(p + 1);
            float* cp = rope_cos.data() + static_cast<size_t>(p) * qtr_d;
            float* sp = rope_sin.data() + static_cast<size_t>(p) * qtr_d;
            for (int i = 0; i < qtr_d; ++i) {
                const float a = pos * freqs[static_cast<size_t>(i)];
                cp[i] = std::cos(a);
                sp[i] = std::sin(a);
            }
        }
    }

    // Opt-in two-mode cuBLAS BF16 ViT path (strictly OFF by default; activated only via
    // GLIMMER_VISION_GPU_FAST=1 or explicit set_gpu_mode/set_gpu_options).
    if (use_gpu_fast) {
        auto to_view = [](const RawTensor& t) -> vision_detail::TensorView {
            vision_detail::TensorView v;
            v.data = t.data;
            v.type = t.qtype;
            v.n_in = t.n_in;
            v.n_out = t.n_out;
            v.row_bytes = t.row_bytes;
            return v;
        };
        std::vector<vision_detail::LayerView> lviews(static_cast<size_t>(impl_->n_layers));
        for (int l = 0; l < impl_->n_layers; ++l) {
            const auto& lw = impl_->layers[static_cast<size_t>(l)];
            auto& lv = lviews[static_cast<size_t>(l)];
            lv.ln1_w = Impl::as_f32(lw.ln1_w, "ln1_w");
            lv.ln1_b = Impl::as_f32(lw.ln1_b, "ln1_b");
            lv.ln2_w = Impl::as_f32(lw.ln2_w, "ln2_w");
            lv.ln2_b = Impl::as_f32(lw.ln2_b, "ln2_b");
            lv.q_w = to_view(lw.q_w);
            lv.q_b = Impl::as_f32(lw.q_b, "q_b");
            lv.k_w = to_view(lw.k_w);
            lv.k_b = Impl::as_f32(lw.k_b, "k_b");
            lv.v_w = to_view(lw.v_w);
            lv.v_b = Impl::as_f32(lw.v_b, "v_b");
            lv.out_w = to_view(lw.out_w);
            lv.out_b = Impl::as_f32(lw.out_b, "out_b");
            lv.ffn_up_w = to_view(lw.ffn_up_w);
            lv.ffn_up_b = Impl::as_f32(lw.ffn_up_b, "ffn_up_b");
            lv.ffn_down_w = to_view(lw.ffn_down_w);
            lv.ffn_down_b = Impl::as_f32(lw.ffn_down_b, "ffn_down_b");
        }
        vision_detail::ModelView mv;
        mv.n_embd = H;
        mv.n_ff = I;
        mv.n_layers = impl_->n_layers;
        mv.n_head = n_head;
        mv.merge_size = M;
        mv.proj_dim = impl_->mm2.n_out;
        mv.eps = impl_->eps;
        mv.pre_ln_w = Impl::as_f32(impl_->pre_ln_w, "pre_ln_w");
        mv.pre_ln_b = Impl::as_f32(impl_->pre_ln_b, "pre_ln_b");
        mv.post_ln_w = Impl::as_f32(impl_->post_ln_w, "post_ln_w");
        mv.post_ln_b = Impl::as_f32(impl_->post_ln_b, "post_ln_b");
        mv.mm0 = to_view(impl_->mm0);
        mv.mm1 = to_view(impl_->mm1);
        mv.mm2 = to_view(impl_->mm2);
        mv.layers = lviews.data();

        vision_detail::GpuResult gres;
        std::string fast_err;
        bool fast_ok = false;
        {
            std::lock_guard<std::mutex> lk(impl_->gpu_mu);
            fast_ok = vision_detail::cuda_vision_encode(mv, x.data(), grid_w, grid_h, mode,
                                                        trace != nullptr, impl_->gpu_state, gres, fast_err,
                                                        gpu_device_, should_cancel ? &should_cancel : nullptr);
            if (!fast_ok && mode == VisionGpuMode::Resident && fast_err != "cancelled") {
                // Retry once in low-VRAM Stream2Slot mode if Resident ran out of VRAM.
                impl_->gpu_state.reset();
                fast_err.clear();
                fast_ok = vision_detail::cuda_vision_encode(mv, x.data(), grid_w, grid_h, VisionGpuMode::Stream2Slot,
                                                            trace != nullptr, impl_->gpu_state, gres, fast_err,
                                                            gpu_device_, should_cancel ? &should_cancel : nullptr);
            }
        }
        if (fast_ok) {
            const int nx = grid_w / M;
            const int ny = grid_h / M;
            out.n_tokens = nx * ny;
            out.nx = nx;
            out.ny = ny;
            out.proj_dim = impl_->mm2.n_out;
            out.emb = std::move(gres.proj_out);
            if (trace) {
                trace->grid = max_grid;
                trace->grid_w = grid_w;
                trace->grid_h = grid_h;
                trace->n_patches = n_patches;
                trace->n_embd = H;
                trace->n_layers = impl_->n_layers;
                trace->mid_layer = impl_->n_layers / 2;
                trace->final_layer = impl_->n_layers - 1;
                trace->patch_out.resize(static_cast<size_t>(n_patches) * H);
                layer_norm_batch_mt(pool, x.data(), mv.pre_ln_w, mv.pre_ln_b,
                                    trace->patch_out.data(), n_patches, H, impl_->eps);
                trace->layer0_out = std::move(gres.layer0_out);
                trace->mid_out = std::move(gres.mid_out);
                trace->final_out = std::move(gres.final_out);
                trace->merged_out = std::move(gres.merged_out);
                trace->proj_out = out.emb;
            }
            return true;
        }
        if (fast_err == "cancelled" || !auto_fast_attempt) {
            err = fast_err;
            return false;
        }
        std::fprintf(stderr, "[glimmer] vision_gpu (stream-2slot) fallback to tower/CPU: %s\n", fast_err.c_str());
    }

    // #11287: 32x32 patch window attention grouping (every layer except every 4th and the last uses 32x32 windows).
    constexpr int kVisionWindow = 32;
    const bool use_windows = (grid_w > kVisionWindow || grid_h > kVisionWindow);
    std::vector<int> win_to_raster;
    std::vector<std::pair<int, int>> windows;
    if (use_windows) {
        win_to_raster.reserve(static_cast<size_t>(n_patches));
        for (int wy = 0; wy < grid_h; wy += kVisionWindow) {
            const int wh = std::min(kVisionWindow, grid_h - wy);
            for (int wx = 0; wx < grid_w; wx += kVisionWindow) {
                const int ww = std::min(kVisionWindow, grid_w - wx);
                const int woff = static_cast<int>(win_to_raster.size());
                for (int dy = 0; dy < wh; ++dy) {
                    for (int dx = 0; dx < ww; ++dx) {
                        win_to_raster.push_back((wy + dy) * grid_w + (wx + dx));
                    }
                }
                windows.push_back({woff, wh * ww});
            }
        }
    }

    auto apply_rope_2d = [&](float* buf) {
        constexpr int kChunk = 64;
        const int n_chunks = (n_patches + kChunk - 1) / kChunk;
        pool.parallel_for(n_chunks, [&](int /*wid*/, int cidx) {
            const int t0 = cidx * kChunk;
            const int t1 = std::min(n_patches, t0 + kChunk);
            for (int t = t0; t < t1; ++t) {
                const int r = use_windows ? win_to_raster[static_cast<size_t>(t)] : t;
                const float* cw_row = rope_cos.data() + static_cast<size_t>(r % grid_w) * qtr_d;
                const float* sw_row = rope_sin.data() + static_cast<size_t>(r % grid_w) * qtr_d;
                const float* ch_row = rope_cos.data() + static_cast<size_t>(r / grid_w) * qtr_d;
                const float* sh_row = rope_sin.data() + static_cast<size_t>(r / grid_w) * qtr_d;
                float* tptr = buf + static_cast<size_t>(t) * H;
                for (int hd = 0; hd < n_head; ++hd) {
                    float* vptr = tptr + hd * head_dim;
                    for (int i = 0; i < qtr_d; ++i) {
                        const float cw = cw_row[i], sw = sw_row[i];
                        const float x0 = vptr[2 * i], x1 = vptr[2 * i + 1];
                        vptr[2 * i]     = x0 * cw - x1 * sw;
                        vptr[2 * i + 1] = x0 * sw + x1 * cw;

                        const float ch = ch_row[i], sh = sh_row[i];
                        const float y0 = vptr[half_d + 2 * i], y1 = vptr[half_d + 2 * i + 1];
                        vptr[half_d + 2 * i]     = y0 * ch - y1 * sh;
                        vptr[half_d + 2 * i + 1] = y0 * sh + y1 * ch;
                    }
                }
            }
        });
    };

    layer_norm_batch_mt(pool, x.data(), Impl::as_f32(impl_->pre_ln_w, "pre_ln_w"),
                        Impl::as_f32(impl_->pre_ln_b, "pre_ln_b"),
                        x.data(), n_patches, H, impl_->eps);

    const auto log_done = [&] {
        const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::fprintf(stderr,
                     "[glimmer] vision encode: %dx%d -> %dx%d (%dx%d=%d patches, %dx%d=%d tokens) in %.2fs (backend=%s, gpu_ops=%d/%d, threads=%d)\n",
                     img_w, img_h, out_w, out_h, grid_w, grid_h, n_patches, grid_w / M, grid_h / M, n_patches / (M * M), elapsed_s,
                     (ctx.gpu_ops == ctx.total_ops && ctx.total_ops > 0) ? "gpu" : simd_level_name(simd_lvl),
                     ctx.gpu_ops, ctx.total_ops, n_threads);
    };

#if defined(STRATA_VISION_CUDA)
    // All layers and the projector on the card in one go; when that does not fit, the loop below does it one operation at a time.
    if (use_gpu_ && !trace && vision_cuda_env_allowed()) {
        std::unordered_map<const void*, const RawTensor*> tensors;
        const auto mat = [&](const RawTensor& w, const float* bias) {
            tensors[w.data] = &w;
            return vision_cuda::TowerMatrix{w.data, w.n_in, w.n_out, bias};
        };
        std::vector<vision_cuda::TowerLayer> layers;
        for (const auto& lw : impl_->layers) {
            layers.push_back({Impl::as_f32(lw.ln1_w, "ln1_w"), Impl::as_f32(lw.ln1_b, "ln1_b"),
                              Impl::as_f32(lw.ln2_w, "ln2_w"), Impl::as_f32(lw.ln2_b, "ln2_b"),
                              mat(lw.q_w, Impl::as_f32(lw.q_b, "q_b")), mat(lw.k_w, Impl::as_f32(lw.k_b, "k_b")),
                              mat(lw.v_w, Impl::as_f32(lw.v_b, "v_b")), mat(lw.out_w, Impl::as_f32(lw.out_b, "out_b")),
                              mat(lw.ffn_up_w, Impl::as_f32(lw.ffn_up_b, "ffn_up_b")),
                              mat(lw.ffn_down_w, Impl::as_f32(lw.ffn_down_b, "ffn_down_b"))});
        }
        const vision_cuda::TowerView tower{
            grid_w, grid_h, H, I, n_head, impl_->n_layers, M, impl_->eps, rope_cos.data(), rope_sin.data(),
            Impl::as_f32(impl_->post_ln_w, "post_ln_w"), Impl::as_f32(impl_->post_ln_b, "post_ln_b"), layers.data(),
            {mat(impl_->mm0, nullptr), mat(impl_->mm1, nullptr), mat(impl_->mm2, nullptr)}, gpu_device_};
        out.nx = grid_w / M;
        out.ny = grid_h / M;
        out.n_tokens = out.nx * out.ny;
        out.proj_dim = impl_->mm2.n_out;
        out.emb.resize(static_cast<size_t>(out.n_tokens) * static_cast<size_t>(out.proj_dim));
        if (vision_cuda::encode_tower(tower, x.data(), out.emb.data(),
                                      [&](const vision_cuda::TowerMatrix& m) { return host_bf16_rows(ctx, *tensors.at(m.key)); },
                                      [&] { return ctx.check_cancel(); })) {
            ctx.gpu_ops = ctx.total_ops = 7 * impl_->n_layers + 3;
            log_done();
            return true;
        }
        if (ctx.check_cancel()) { err = "cancelled"; return false; }
    }
#elif defined(STRATA_GLIMMER_METAL)
    // Universal ALL-GPU Dynamic Elastic Metal Vision (MPS FP16 GEMM + Metal shaders + GL-05 32x32 windows).
    // Layer-streamed (~64 MiB transient UMA peak) and immediately released via ARC @autoreleasepool (0 idle UMA).
    if (use_gpu_ && !trace) {
        const auto mat = [&](const RawTensor& w, const float* bias) {
            return vision_metal::TowerMatrix{w.data, w.qtype, w.n_in, w.n_out, w.row_bytes, bias};
        };
        std::vector<vision_metal::TowerLayer> layers;
        layers.reserve(impl_->layers.size());
        for (const auto& lw : impl_->layers) {
            layers.push_back({Impl::as_f32(lw.ln1_w, "ln1_w"), Impl::as_f32(lw.ln1_b, "ln1_b"),
                              Impl::as_f32(lw.ln2_w, "ln2_w"), Impl::as_f32(lw.ln2_b, "ln2_b"),
                              mat(lw.q_w, Impl::as_f32(lw.q_b, "q_b")), mat(lw.k_w, Impl::as_f32(lw.k_b, "k_b")),
                              mat(lw.v_w, Impl::as_f32(lw.v_b, "v_b")), mat(lw.out_w, Impl::as_f32(lw.out_b, "out_b")),
                              mat(lw.ffn_up_w, Impl::as_f32(lw.ffn_up_b, "ffn_up_b")),
                              mat(lw.ffn_down_w, Impl::as_f32(lw.ffn_down_b, "ffn_down_b"))});
        }
        const vision_metal::TowerView tower{
            grid_w, grid_h, H, I, n_head, impl_->n_layers, M, impl_->eps, rope_cos.data(), rope_sin.data(),
            Impl::as_f32(impl_->post_ln_w, "post_ln_w"), Impl::as_f32(impl_->post_ln_b, "post_ln_b"), layers.data(),
            {mat(impl_->mm0, nullptr), mat(impl_->mm1, nullptr), mat(impl_->mm2, nullptr)}};
        out.nx = grid_w / M;
        out.ny = grid_h / M;
        out.n_tokens = out.nx * out.ny;
        out.proj_dim = impl_->mm2.n_out;
        out.emb.resize(static_cast<size_t>(out.n_tokens) * static_cast<size_t>(out.proj_dim));
        if (vision_metal::encode_tower(tower, x.data(), out.emb.data(),
                                       [&] { return ctx.check_cancel(); })) {
            ctx.gpu_ops = ctx.total_ops = 7 * impl_->n_layers + 3;
            log_done();
            return true;
        }
        if (ctx.check_cancel()) { err = "cancelled"; return false; }
    }
#endif

    // 5. Transformer working buffers (reused across all layers)
    std::vector<float> norm(static_cast<size_t>(n_patches) * H);
    std::vector<float> q(static_cast<size_t>(n_patches) * H);
    std::vector<float> k(static_cast<size_t>(n_patches) * H);
    std::vector<float> v(static_cast<size_t>(n_patches) * H);
    std::vector<float> attn_out(static_cast<size_t>(n_patches) * H);
    std::vector<float> branch(static_cast<size_t>(n_patches) * H);
    std::vector<float> ffn(static_cast<size_t>(n_patches) * I);
    AlignedF32Buf attn_k_packed, attn_v_packed;

    const int mid_layer = impl_->n_layers / 2;
    if (trace) {
        trace->grid = max_grid;
        trace->grid_w = grid_w;
        trace->grid_h = grid_h;
        trace->n_patches = n_patches;
        trace->n_embd = H;
        trace->n_layers = impl_->n_layers;
        trace->mid_layer = mid_layer;
        trace->final_layer = impl_->n_layers - 1;
        trace->patch_out = x;
    }

    auto unpermute_to_raster = [&](const std::vector<float>& src, std::vector<float>& dst) {
        dst.resize(src.size());
        for (int i = 0; i < n_patches; ++i) {
            const int r = win_to_raster[static_cast<size_t>(i)];
            std::memcpy(dst.data() + static_cast<size_t>(r) * H,
                        src.data() + static_cast<size_t>(i) * H,
                        static_cast<size_t>(H) * sizeof(float));
        }
    };
    if (use_windows) {
        std::vector<float> x_win(x.size());
        for (int i = 0; i < n_patches; ++i) {
            const int r = win_to_raster[static_cast<size_t>(i)];
            std::memcpy(x_win.data() + static_cast<size_t>(i) * H,
                        x.data() + static_cast<size_t>(r) * H,
                        static_cast<size_t>(H) * sizeof(float));
        }
        x.swap(x_win);
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool gpu_on = use_gpu_;
    for (int l = 0; l < impl_->n_layers; ++l) {
        if (ctx.check_cancel()) { err = "cancelled"; return false; }
        const auto& lw = impl_->layers[l];
        layer_norm_batch_mt(pool, x.data(), Impl::as_f32(lw.ln1_w, "ln1_w"),
                            Impl::as_f32(lw.ln1_b, "ln1_b"),
                            norm.data(), n_patches, H, impl_->eps);
        linear_batch(ctx, lw.q_w, Impl::as_f32(lw.q_b, "q_b"), norm.data(), q.data(), n_patches, gpu_on, false);
        if (ctx.check_cancel()) { err = "cancelled"; return false; }
        linear_batch(ctx, lw.k_w, Impl::as_f32(lw.k_b, "k_b"), norm.data(), k.data(), n_patches, gpu_on, true);
        if (ctx.check_cancel()) { err = "cancelled"; return false; }
        linear_batch(ctx, lw.v_w, Impl::as_f32(lw.v_b, "v_b"), norm.data(), v.data(), n_patches, gpu_on, true);
        if (ctx.check_cancel()) { err = "cancelled"; return false; }

        apply_rope_2d(q.data());
        apply_rope_2d(k.data());

        const bool is_global = !use_windows || (((l + 1) % 4) == 0) || (l == impl_->n_layers - 1);
        ++ctx.total_ops;
        if (is_global) {
            bool attn_done = false;
#if defined(STRATA_VISION_CUDA)
            if (gpu_on && vision_cuda_env_allowed()) {
                attn_done = vision_cuda::attention_heads(
                    q.data(), k.data(), v.data(), attn_out.data(),
                    n_patches, H, head_dim, n_head, attn_scale);
                if (attn_done) ++ctx.gpu_ops;
            }
#endif
            if (!attn_done) {
                attention_heads_cpu(ctx, q.data(), k.data(), v.data(), attn_out.data(),
                                    n_patches, H, head_dim, n_head, attn_scale,
                                    attn_k_packed, attn_v_packed);
            }
        } else {
            bool all_gpu = gpu_on;
            for (const auto& win : windows) {
                const size_t woff_f = static_cast<size_t>(win.first) * H;
                bool win_done = false;
#if defined(STRATA_VISION_CUDA)
                if (gpu_on && vision_cuda_env_allowed()) {
                    win_done = vision_cuda::attention_heads(
                        q.data() + woff_f, k.data() + woff_f, v.data() + woff_f, attn_out.data() + woff_f,
                        win.second, H, head_dim, n_head, attn_scale);
                }
#endif
                if (!win_done) {
                    all_gpu = false;
                    attention_heads_cpu(ctx, q.data() + woff_f, k.data() + woff_f, v.data() + woff_f,
                                        attn_out.data() + woff_f, win.second, H, head_dim, n_head, attn_scale,
                                        attn_k_packed, attn_v_packed);
                }
            }
            if (all_gpu) ++ctx.gpu_ops;
        }
        if (ctx.check_cancel()) { err = "cancelled"; return false; }

        linear_batch(ctx, lw.out_w, Impl::as_f32(lw.out_b, "out_b"), attn_out.data(), branch.data(), n_patches, gpu_on);
        if (ctx.check_cancel()) { err = "cancelled"; return false; }
        add_inplace_mt(pool, x.data(), branch.data(), x.size());

        layer_norm_batch_mt(pool, x.data(), Impl::as_f32(lw.ln2_w, "ln2_w"),
                            Impl::as_f32(lw.ln2_b, "ln2_b"),
                            norm.data(), n_patches, H, impl_->eps);
        bool ffn_fused = false;
#if defined(STRATA_VISION_CUDA) && defined(STRATA_GLIMMER_HIP)
        if (gpu_on && vision_cuda_env_allowed() && lw.ffn_up_w.data != nullptr &&
            lw.ffn_up_w.qtype == 8 && (lw.ffn_up_w.n_in & 31) == 0 &&
            lw.ffn_down_w.qtype == 8 && (lw.ffn_down_w.n_in & 31) == 0) {
            ffn_fused = vision_cuda::linear_q8_0_gelu_stage(
                lw.ffn_up_w.data, lw.ffn_up_w.data, Impl::as_f32(lw.ffn_up_b, "ffn_up_b"),
                lw.ffn_up_w.n_in, lw.ffn_up_w.n_out, norm.data(), n_patches);
            if (ffn_fused) { ++ctx.total_ops; ++ctx.gpu_ops; }
        }
#endif
        if (ffn_fused) {
            if (ctx.check_cancel()) { err = "cancelled"; return false; }
            linear_batch(ctx, lw.ffn_down_w, Impl::as_f32(lw.ffn_down_b, "ffn_down_b"), nullptr, branch.data(), n_patches, gpu_on, true);
            if (ctx.check_cancel()) { err = "cancelled"; return false; }
        } else {
            linear_batch(ctx, lw.ffn_up_w, Impl::as_f32(lw.ffn_up_b, "ffn_up_b"), norm.data(), ffn.data(), n_patches, gpu_on);
            if (ctx.check_cancel()) { err = "cancelled"; return false; }
            gelu_batch_mt(pool, simd_ops, ffn.data(), ffn.size());
            linear_batch(ctx, lw.ffn_down_w, Impl::as_f32(lw.ffn_down_b, "ffn_down_b"), ffn.data(), branch.data(), n_patches, gpu_on);
            if (ctx.check_cancel()) { err = "cancelled"; return false; }
        }
        add_inplace_mt(pool, x.data(), branch.data(), x.size());

        if (trace) {
            if (l == 0) {
                if (use_windows) unpermute_to_raster(x, trace->layer0_out);
                else trace->layer0_out = x;
            }
            if (l == mid_layer) {
                if (use_windows) unpermute_to_raster(x, trace->mid_out);
                else trace->mid_out = x;
            }
        }
    }

    // 6. Post-LN and restore raster order before 2x2 pixel-shuffle merge
    layer_norm_batch_mt(pool, x.data(), Impl::as_f32(impl_->post_ln_w, "post_ln_w"),
                        Impl::as_f32(impl_->post_ln_b, "post_ln_b"),
                        x.data(), n_patches, H, impl_->eps);
    if (use_windows) {
        std::vector<float> x_raster;
        unpermute_to_raster(x, x_raster);
        x.swap(x_raster);
    }
    if (trace) {
        trace->final_out = x;
    }

    // 7. 2x2 pixel-shuffle downsample -> [nx * ny, H * 4] channel-outer: out[c*(ds*ds)+s]
    const int nx = grid_w / M;
    const int ny = grid_h / M;
    const int n_tok = nx * ny;
    const int mm = M * M;
    const int merged_dim = mm * H;
    std::vector<float> merged(static_cast<size_t>(n_tok) * merged_dim);
    pool.parallel_for(ny, [&](int /*wid*/, int my) {
        for (int mx = 0; mx < nx; ++mx) {
            float* dst = merged.data() + static_cast<size_t>(my * nx + mx) * merged_dim;
            int s = 0;
            for (int dy = 0; dy < M; ++dy) {
                for (int dx = 0; dx < M; ++dx) {
                    const float* src = x.data() + static_cast<size_t>((my * M + dy) * grid_w + (mx * M + dx)) * H;
                    for (int c = 0; c < H; ++c) {
                        dst[c * mm + s] = src[c];
                    }
                    ++s;
                }
            }
        }
    });

    // 8. Projector: mm.0 (GELU) -> mm.1 (GELU) -> mm.2 -> perception_emb_norm (weight-less RMSNorm, eps=1e-5)
    if (trace) {
        trace->merged_out = merged;
    }
    std::vector<float> h0(static_cast<size_t>(n_tok) * impl_->mm0.n_out);
    std::vector<float> h1(static_cast<size_t>(n_tok) * impl_->mm1.n_out);
    out.n_tokens = n_tok;
    out.nx = nx;
    out.ny = ny;
    out.proj_dim = impl_->mm2.n_out;
    out.emb.resize(static_cast<size_t>(n_tok) * out.proj_dim);

    linear_batch(ctx, impl_->mm0, nullptr, merged.data(), h0.data(), n_tok, gpu_on);
    if (ctx.check_cancel()) { err = "cancelled"; return false; }
    gelu_batch_mt(pool, simd_ops, h0.data(), h0.size());
    linear_batch(ctx, impl_->mm1, nullptr, h0.data(), h1.data(), n_tok, gpu_on);
    if (ctx.check_cancel()) { err = "cancelled"; return false; }
    gelu_batch_mt(pool, simd_ops, h1.data(), h1.size());
    linear_batch(ctx, impl_->mm2, nullptr, h1.data(), out.emb.data(), n_tok, gpu_on);
    if (ctx.check_cancel()) { err = "cancelled"; return false; }

    constexpr float kPerceptionEmbNormEps = 1e-5f;
    rms_norm_inplace_no_weight_mt(pool, out.emb.data(), n_tok, out.proj_dim, kPerceptionEmbNormEps);
    if (trace) {
        trace->proj_out = out.emb;
    }

    log_done();
    return true;
}

#if !defined(STRATA_VISION_CUDA) || defined(STRATA_GLIMMER_HIP) || defined(STRATA_GLIMMER_METAL) || defined(STRATA_GLIMMER_SYCL)
namespace vision_detail {

struct CudaVisionState {};

void CudaVisionStateDeleter::operator()(CudaVisionState*) const noexcept {}

bool cuda_vision_available() noexcept {
    return false;
}

bool cuda_vision_encode(const ModelView&, const float*, int, int, VisionGpuMode, bool,
                        CudaVisionStatePtr&, GpuResult&, std::string& err,
                        int, const std::function<bool()>*) {
    err = "GLIMMER_VISION_GPU_FAST requested but CUDA BF16 vision backend is not compiled in this build";
    return false;
}

} // namespace vision_detail
#endif

} // namespace strata::glimmer
