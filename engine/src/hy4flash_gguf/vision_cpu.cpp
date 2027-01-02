// Cleanroom multi-threaded CPU SigLIP2 vision encoder for hy4-flash mmproj GGUF.
// Runs with 0 VRAM on discrete GPUs < 22 GiB (or whenever --vision-mode cpu is requested).
// Matches vision_gguf.cu / vision_kernels.cuh layer-for-layer on mmproj-Hy4.1-flash-bf16.gguf.
#include "strata/hy4flash_gguf/vision.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#include <immintrin.h>
#define HY4V_HAVE_AVX2 1
#define HY4V_AVX2 __attribute__((target("avx2,fma")))
#define HY4V_AVX2_F16C __attribute__((target("avx2,fma,f16c")))
#elif defined(_MSC_VER) && defined(__AVX2__)
#include <immintrin.h>
#include <intrin.h>
#define HY4V_HAVE_AVX2 1
#define HY4V_AVX2
#define HY4V_AVX2_F16C
#endif
#endif

namespace strata::hy4_flash {
namespace {

// D15: Runtime CPUID guard so AVX2/FMA/F16C intrinsics never SIGILL on pre-AVX2 x86 CPUs.
inline bool vision_cpu_has_avx2_fma() noexcept {
#ifdef HY4V_HAVE_AVX2
    static const bool ok = [] {
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_MSC_VER)
        int info[4] = {};
        __cpuid(info, 1);
        ecx = static_cast<unsigned>(info[2]);
        const bool osxsave = (ecx & (1u << 27)) != 0;
        const bool avx = (ecx & (1u << 28)) != 0;
        const bool fma = (ecx & (1u << 12)) != 0;
        if (!osxsave || !avx || !fma) return false;
        const unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6ull) != 0x6ull) return false;
        __cpuidex(info, 7, 0);
        return (static_cast<unsigned>(info[1]) & (1u << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
        const bool osxsave = (ecx & (1u << 27)) != 0;
        const bool avx = (ecx & (1u << 28)) != 0;
        const bool fma = (ecx & (1u << 12)) != 0;
        if (!osxsave || !avx || !fma) return false;
        unsigned xlo = 0, xhi = 0;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        if ((xlo & 0x6u) != 0x6u) return false;
        if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
        return (ebx & (1u << 5)) != 0;
#else
        return false;
#endif
    }();
    return ok;
#else
    return false;
#endif
}

inline bool vision_cpu_has_f16c() noexcept {
#ifdef HY4V_HAVE_AVX2
    static const bool ok = [] {
        if (!vision_cpu_has_avx2_fma()) return false;
#if defined(_MSC_VER)
        int info[4] = {};
        __cpuid(info, 1);
        return (static_cast<unsigned>(info[2]) & (1u << 29)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
        return (ecx & (1u << 29)) != 0;
#else
        return false;
#endif
    }();
    return ok;
#else
    return false;
#endif
}

constexpr int kHidden = 1152;
constexpr int kHeads  = 16;
constexpr int kHeadD  = kHidden / kHeads;   // 72
constexpr int kFfn    = 4304;
constexpr int kOutput = 3072;
constexpr int kLayers = 27;
constexpr int kEdge   = 128;

enum class CpuAct : int { Linear = 0, GeluTanh = 1, GeluErf = 2 };

inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

struct MatrixView {
    const uint8_t* data = nullptr;
    uint32_t type = 0;   // 0=F32, 1=F16, 8=Q8_0, 30=BF16
    int in_dim = 0;
    int out_dim = 0;
};

struct CpuWeights {
    GgufFile file;
    float epsilon = 1e-6f;
    std::map<std::string, const float*> vectors;
    std::map<std::string, MatrixView> matrices;

    explicit CpuWeights(const std::string& path) : file(path) {
        auto meta = [&](const std::string& key) -> const MetaValue& {
            auto v = file.get(key);
            if (!v) throw std::runtime_error("mmproj missing metadata: " + key);
            return *v;
        };
        if (meta("general.architecture").s != "clip" || meta("clip.projector_type").s != "hy_v4_flash")
            throw std::runtime_error("hy4-flash requires a hy_v4_flash mmproj GGUF");
        for (auto [key, value] : std::map<std::string, int>{{"patch_size", 16},
                                                            {"image_size", 2048},
                                                            {"embedding_length", kHidden},
                                                            {"block_count", kLayers},
                                                            {"attention.head_count", kHeads},
                                                            {"feed_forward_length", kFfn},
                                                            {"projection_dim", kOutput},
                                                            {"spatial_merge_size", 2},
                                                            {"image_min_pixels", 4096},
                                                            {"image_max_pixels", 4194304}}) {
            if (meta("clip.vision." + key).num() != value)
                throw std::runtime_error("unsupported hy4-flash mmproj " + key);
        }
        epsilon = static_cast<float>(meta("clip.vision.attention.layer_norm_epsilon").num());
        if (!(epsilon > 0.0f && std::isfinite(epsilon)) || !meta("clip.use_gelu").u)
            throw std::runtime_error("unsupported hy4-flash mmproj normalization or activation");

        auto tensor = [&](const std::string& name, std::vector<uint64_t> dims, bool matrix = false,
                          int in_d = 0, int out_d = 0) {
            auto t = file.find(name);
            const size_t n = t ? static_cast<size_t>(t->elements()) : 0u;
            const bool type_ok = t && (t->type == 0 || (matrix && (t->type == 1 || t->type == 30 ||
                                                                   (t->type == 8 && (n % 32u == 0u)))));
            if (!t || t->shape != dims || !type_ok)
                throw std::runtime_error("missing or incompatible mmproj tensor: " + name);
            const size_t bytes = (t->type == 8) ? ((n / 32u) * 34u) : (n * (t->type == 0 ? 4u : 2u));
            const auto start = file.data_start(), size = file.file_size();
            if (start > size || t->offset > size - start || bytes > size - start - t->offset)
                throw std::runtime_error("truncated mmproj tensor: " + name);
            const uint8_t* src = file.tensor_data(*t);
            if (!matrix) {
                vectors.emplace(name, reinterpret_cast<const float*>(src));
            } else {
                matrices.emplace(name, MatrixView{src, t->type, in_d, out_d});
            }
        };

        tensor("v.patch_embd.weight", {16, 16, 3, kHidden}, true, 768, kHidden);
        tensor("v.patch_embd.bias", {kHidden});
        tensor("v.position_embd.weight", {kHidden, kEdge * kEdge});
        for (int i = 0; i < kLayers; ++i) {
            const std::string prefix = "v.blk." + std::to_string(i) + ".";
            for (const char* name : {"ln1", "ln2"}) {
                tensor(prefix + name + ".weight", {kHidden});
                tensor(prefix + name + ".bias", {kHidden});
            }
            for (const char* name : {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"}) {
                const int in  = std::strcmp(name, "ffn_down") == 0 ? kFfn : kHidden;
                const int out = std::strcmp(name, "ffn_up")   == 0 ? kFfn : kHidden;
                tensor(prefix + name + ".weight", {static_cast<uint64_t>(in), static_cast<uint64_t>(out)}, true, in, out);
                tensor(prefix + name + ".bias", {static_cast<uint64_t>(out)});
            }
        }
        tensor("mm.pre_norm.weight", {kHidden});
        tensor("mm.0.weight", {2, 2, kHidden, 4 * kHidden}, true, 4 * kHidden, 4 * kHidden);
        tensor("mm.0.bias", {4 * kHidden});
        tensor("mm.2.weight", {1, 1, 4 * kHidden, kOutput}, true, 4 * kHidden, kOutput);
        tensor("mm.2.bias", {kOutput});
        tensor("v.image_newline", {kOutput});
    }

    const float* vec(const std::string& name) const { return vectors.at(name); }
    const MatrixView& mat(const std::string& name) const { return matrices.at(name); }
};

inline float dot_f32_bf16(const float* x, const uint16_t* w, int k) {
    int i = 0;
    float sum = 0.0f;
#if defined(__AVX2__)
    if (vision_cpu_has_avx2_fma()) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i + 16 <= k; i += 16) {
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8));
            const __m256 wf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            const __m256 wf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
            const __m256 xf0 = _mm256_loadu_ps(x + i);
            const __m256 xf1 = _mm256_loadu_ps(x + i + 8);
#if defined(__FMA__) || defined(_MSC_VER)
            acc0 = _mm256_fmadd_ps(xf0, wf0, acc0);
            acc1 = _mm256_fmadd_ps(xf1, wf1, acc1);
#else
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(xf0, wf0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(xf1, wf1));
#endif
        }
        const __m256 acc = _mm256_add_ps(acc0, acc1);
        const __m128 lo = _mm256_castps256_ps128(acc);
        const __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 sum4 = _mm_add_ps(lo, hi);
        sum4 = _mm_hadd_ps(sum4, sum4);
        sum4 = _mm_hadd_ps(sum4, sum4);
        sum = _mm_cvtss_f32(sum4);
    }
#endif
    for (; i < k; ++i) sum += x[i] * bf16_to_f32(w[i]);
    return sum;
}

inline float dot_f32_f32(const float* x, const float* w, int k) {
    int i = 0;
    float sum = 0.0f;
#if defined(__AVX2__)
    if (vision_cpu_has_avx2_fma()) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i + 16 <= k; i += 16) {
            const __m256 xf0 = _mm256_loadu_ps(x + i);
            const __m256 xf1 = _mm256_loadu_ps(x + i + 8);
            const __m256 wf0 = _mm256_loadu_ps(w + i);
            const __m256 wf1 = _mm256_loadu_ps(w + i + 8);
#if defined(__FMA__) || defined(_MSC_VER)
            acc0 = _mm256_fmadd_ps(xf0, wf0, acc0);
            acc1 = _mm256_fmadd_ps(xf1, wf1, acc1);
#else
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(xf0, wf0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(xf1, wf1));
#endif
        }
        const __m256 acc = _mm256_add_ps(acc0, acc1);
        const __m128 lo = _mm256_castps256_ps128(acc);
        const __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 sum4 = _mm_add_ps(lo, hi);
        sum4 = _mm_hadd_ps(sum4, sum4);
        sum4 = _mm_hadd_ps(sum4, sum4);
        sum = _mm_cvtss_f32(sum4);
    }
#endif
    for (; i < k; ++i) sum += x[i] * w[i];
    return sum;
}

inline float dot_f32_f16(const float* x, const uint16_t* w, int k) {
    int i = 0;
    float sum = 0.0f;
#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    if (vision_cpu_has_f16c()) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; i + 16 <= k; i += 16) {
            const __m256 wf0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
            const __m256 wf1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8)));
            const __m256 xf0 = _mm256_loadu_ps(x + i);
            const __m256 xf1 = _mm256_loadu_ps(x + i + 8);
            acc0 = _mm256_fmadd_ps(xf0, wf0, acc0);
            acc1 = _mm256_fmadd_ps(xf1, wf1, acc1);
        }
        const __m256 acc = _mm256_add_ps(acc0, acc1);
        const __m128 lo = _mm256_castps256_ps128(acc);
        const __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 sum4 = _mm_add_ps(lo, hi);
        sum4 = _mm_hadd_ps(sum4, sum4);
        sum4 = _mm_hadd_ps(sum4, sum4);
        sum = _mm_cvtss_f32(sum4);
    }
#endif
    for (; i < k; ++i) sum += x[i] * fp16_to_f32(w[i]);
    return sum;
}

inline float dot_f32_q8_0(const float* x, const uint8_t* w, int k) {
    // Cleanroom Q8_0 dot product: 32 elements per 34-byte block (2-byte LE FP16 scale d + 32 int8 quants).
    const int nblocks = k / 32;
    float total = 0.0f;
#if defined(__AVX2__)
    if (vision_cpu_has_avx2_fma()) {
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* bp = w + static_cast<size_t>(b) * 34u;
            const uint16_t dh = static_cast<uint16_t>(bp[0] | (static_cast<uint16_t>(bp[1]) << 8));
            const float d = fp16_to_f32(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            const float* xb = x + static_cast<size_t>(b) * 32u;
            const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs))));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8))));
            const __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
            const __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));
            __m256 acc0 = _mm256_mul_ps(_mm256_loadu_ps(xb), q0);
            __m256 acc1 = _mm256_mul_ps(_mm256_loadu_ps(xb + 8), q1);
#if defined(__FMA__) || defined(_MSC_VER)
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 16), q2, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(xb + 24), q3, acc1);
#else
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(xb + 16), q2));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(xb + 24), q3));
#endif
            const __m256 acc = _mm256_add_ps(acc0, acc1);
            const __m128 lo = _mm256_castps256_ps128(acc);
            const __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            total += d * _mm_cvtss_f32(s4);
        }
        return total;
    }
#endif
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* bp = w + static_cast<size_t>(b) * 34u;
        const uint16_t dh = static_cast<uint16_t>(bp[0] | (static_cast<uint16_t>(bp[1]) << 8));
        const float d = fp16_to_f32(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        const float* xb = x + static_cast<size_t>(b) * 32u;
        float bsum = 0.0f;
        for (int j = 0; j < 32; ++j) bsum += xb[j] * static_cast<float>(qs[j]);
        total += d * bsum;
    }
    return total;
}

// Scoped persistent worker pool created once per encode_one_image_cpu() call (zero global threads retained).
struct VisionPool {
    explicit VisionPool(int nthreads) : nth_(std::max(1, nthreads)) {
        for (int t = 1; t < nth_; ++t) th_.emplace_back([this, t] { worker(t); });
    }
    ~VisionPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    template <class Fn>
    void run(int count, Fn&& fn) {
        if (count <= 0) return;
        const int nt = std::min(nth_, count);
        if (nt <= 1) {
            fn(0, count);
            return;
        }
        std::function<void(int)> body = [&](int tid) {
            const int base = count / nt, rem = count % nt;
            const int begin = tid * base + std::min(tid, rem);
            const int end = begin + base + (tid < rem ? 1 : 0);
            if (begin < end) fn(begin, end);
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &body;
            active_ = nt;
            done_.store(0, std::memory_order_relaxed);
            ++gen_;
        }
        cv_.notify_all();
        body(0);
        if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 < nt) {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [&] { return done_.load(std::memory_order_acquire) >= nt; });
        }
    }
    int size() const { return nth_; }

private:
    void worker(int tid) {
        uint64_t seen = 0;
        for (;;) {
            std::function<void(int)>* f = nullptr;
            int act = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                f = fn_;
                act = active_;
            }
            if (tid < act) (*f)(tid);
            if (tid < act && done_.fetch_add(1, std::memory_order_acq_rel) + 1 == act) {
                std::lock_guard<std::mutex> lk(mu_);
                done_cv_.notify_one();
            }
        }
    }
    int nth_ = 1;
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    int active_ = 0;
    std::function<void(int)>* fn_ = nullptr;
    std::atomic<int> done_{0};
};

inline float apply_act(float v, CpuAct act) {
    if (act == CpuAct::GeluTanh) {
        return v * 0.5f * (1.0f + std::tanh(0.79788456f * v * (1.0f + 0.044715f * v * v)));
    }
    if (act == CpuAct::GeluErf) {
        return v * 0.5f * (1.0f + std::erff(0.70710678f * v));
    }
    return v;
}

#ifdef HY4V_HAVE_AVX2
// Operand order (x second) preserves NaN through x86 vmaxps/vminps.
HY4V_AVX2 inline __m256 exp256_ps(__m256 x) noexcept {
    const __m256 x_lo = _mm256_set1_ps(-87.33654475f), x_hi = _mm256_set1_ps(88.0f);
    const __m256 xc = _mm256_min_ps(x_hi, _mm256_max_ps(x_lo, x));
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(xc, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), xc);
    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.3888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3333338e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666668e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000000e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i exp_bits = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
    return _mm256_andnot_ps(_mm256_cmp_ps(x, x_lo, _CMP_LT_OQ), _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits)));
}

HY4V_AVX2 inline __m256 gelu_tanh_avx2(__m256 x) noexcept {
    const __m256 c0 = _mm256_set1_ps(0.79788456f), c1 = _mm256_set1_ps(0.044715f);
    const __m256 half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.0f), two = _mm256_set1_ps(2.0f);
    const __m256 neg2 = _mm256_set1_ps(-2.0f), smask = _mm256_set1_ps(-0.0f);
    const __m256 z = _mm256_mul_ps(c0, _mm256_fmadd_ps(c1, _mm256_mul_ps(_mm256_mul_ps(x, x), x), x));
    const __m256 em2 = exp256_ps(_mm256_mul_ps(neg2, _mm256_andnot_ps(smask, z)));
    const __m256 th = _mm256_or_ps(_mm256_sub_ps(_mm256_div_ps(two, _mm256_add_ps(one, em2)), one), _mm256_and_ps(z, smask));
    return _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, th));
}

HY4V_AVX2 inline float hsum8_ps(__m256 v) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

HY4V_AVX2 inline void transpose_8x8_ps(__m256 r[8]) noexcept {
    const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
    const __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
    const __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
    const __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    r[0] = _mm256_permute2f128_ps(s0, s4, 0x20); r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
    r[2] = _mm256_permute2f128_ps(s2, s6, 0x20); r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
    r[4] = _mm256_permute2f128_ps(s0, s4, 0x31); r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
    r[6] = _mm256_permute2f128_ps(s2, s6, 0x31); r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

HY4V_AVX2 inline __m256 ld_bf16_8(const uint16_t* p) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
}

HY4V_AVX2_F16C inline __m256 ld_f16_8(const uint16_t* p) noexcept {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

HY4V_AVX2 void pack_panel_bf16_avx2(const uint16_t* w, int o0, int nc, int k0, int kc, int K, float* dst) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    int k = 0;
    for (; k + 7 < kc; k += 8) {
        __m256 lo[8];
        for (int r = 0; r < 8; ++r) lo[r] = (r < nc) ? ld_bf16_8(w + static_cast<size_t>(o0 + r) * K + k0 + k) : zero;
        transpose_8x8_ps(lo);
        for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16, lo[t]);
        if (nc > 8) {
            __m256 hi[8];
            for (int r = 0; r < 8; ++r) hi[r] = (8 + r < nc) ? ld_bf16_8(w + static_cast<size_t>(o0 + 8 + r) * K + k0 + k) : zero;
            transpose_8x8_ps(hi);
            for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16 + 8, hi[t]);
        } else {
            for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16 + 8, zero);
        }
    }
    for (; k < kc; ++k) {
        float* dk = dst + static_cast<size_t>(k) * 16;
        for (int r = 0; r < nc; ++r) dk[r] = bf16_to_f32(w[static_cast<size_t>(o0 + r) * K + k0 + k]);
        for (int r = nc; r < 16; ++r) dk[r] = 0.0f;
    }
}

HY4V_AVX2_F16C void pack_panel_f16_avx2(const uint16_t* w, int o0, int nc, int k0, int kc, int K, float* dst) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    int k = 0;
    for (; k + 7 < kc; k += 8) {
        __m256 lo[8];
        for (int r = 0; r < 8; ++r) lo[r] = (r < nc) ? ld_f16_8(w + static_cast<size_t>(o0 + r) * K + k0 + k) : zero;
        transpose_8x8_ps(lo);
        for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16, lo[t]);
        if (nc > 8) {
            __m256 hi[8];
            for (int r = 0; r < 8; ++r) hi[r] = (8 + r < nc) ? ld_f16_8(w + static_cast<size_t>(o0 + 8 + r) * K + k0 + k) : zero;
            transpose_8x8_ps(hi);
            for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16 + 8, hi[t]);
        } else {
            for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16 + 8, zero);
        }
    }
    for (; k < kc; ++k) {
        float* dk = dst + static_cast<size_t>(k) * 16;
        for (int r = 0; r < nc; ++r) dk[r] = fp16_to_f32(w[static_cast<size_t>(o0 + r) * K + k0 + k]);
        for (int r = nc; r < 16; ++r) dk[r] = 0.0f;
    }
}

HY4V_AVX2 void pack_panel_f32_avx2(const float* w, int o0, int nc, int k0, int kc, int K, float* dst) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    int k = 0;
    for (; k + 7 < kc; k += 8) {
        __m256 lo[8];
        for (int r = 0; r < 8; ++r) lo[r] = (r < nc) ? _mm256_loadu_ps(w + static_cast<size_t>(o0 + r) * K + k0 + k) : zero;
        transpose_8x8_ps(lo);
        for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16, lo[t]);
        if (nc > 8) {
            __m256 hi[8];
            for (int r = 0; r < 8; ++r) hi[r] = (8 + r < nc) ? _mm256_loadu_ps(w + static_cast<size_t>(o0 + 8 + r) * K + k0 + k) : zero;
            transpose_8x8_ps(hi);
            for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16 + 8, hi[t]);
        } else {
            for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + t) * 16 + 8, zero);
        }
    }
    for (; k < kc; ++k) {
        float* dk = dst + static_cast<size_t>(k) * 16;
        for (int r = 0; r < nc; ++r) dk[r] = w[static_cast<size_t>(o0 + r) * K + k0 + k];
        for (int r = nc; r < 16; ++r) dk[r] = 0.0f;
    }
}

HY4V_AVX2 void pack_panel_q8_0_avx2(const uint8_t* w, int o0, int nc, int k0, int kc, int K, float* dst) noexcept {
    const size_t row_bytes = static_cast<size_t>(K / 32) * 34u;
    const __m256 zero = _mm256_setzero_ps();
    for (int k = 0; k < kc; k += 32) {
        const int b = (k0 + k) / 32;
        float scales[16] = {};
        const int8_t* qptrs[16] = {};
        for (int r = 0; r < nc; ++r) {
            const uint8_t* bp = w + static_cast<size_t>(o0 + r) * row_bytes + static_cast<size_t>(b) * 34u;
            scales[r] = fp16_to_f32(static_cast<uint16_t>(bp[0] | (static_cast<uint16_t>(bp[1]) << 8)));
            qptrs[r] = reinterpret_cast<const int8_t*>(bp + 2);
        }
        for (int qoff = 0; qoff < 32; qoff += 8) {
            __m256 lo[8];
            for (int r = 0; r < 8; ++r) {
                if (r < nc) {
                    const __m256 qv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qptrs[r] + qoff))));
                    lo[r] = _mm256_mul_ps(qv, _mm256_set1_ps(scales[r]));
                } else {
                    lo[r] = zero;
                }
            }
            transpose_8x8_ps(lo);
            for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + qoff + t) * 16, lo[t]);
            if (nc > 8) {
                __m256 hi[8];
                for (int r = 0; r < 8; ++r) {
                    if (8 + r < nc) {
                        const __m256 qv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qptrs[8 + r] + qoff))));
                        hi[r] = _mm256_mul_ps(qv, _mm256_set1_ps(scales[8 + r]));
                    } else {
                        hi[r] = zero;
                    }
                }
                transpose_8x8_ps(hi);
                for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + qoff + t) * 16 + 8, hi[t]);
            } else {
                for (int t = 0; t < 8; ++t) _mm256_storeu_ps(dst + static_cast<size_t>(k + qoff + t) * 16 + 8, zero);
            }
        }
    }
}

template <int MR>
HY4V_AVX2 inline void micro_6x16_avx2(const float* A, int lda, const float* panel, int kc, float* C, int ldc, int nc,
                                      const float* bias, bool first_k, bool last_k, CpuAct act, bool residual) noexcept {
    __m256 c0[MR], c1[MR];
    if (first_k) {
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        if (bias) {
            if (nc == 16) {
                b0 = _mm256_loadu_ps(bias);
                b1 = _mm256_loadu_ps(bias + 8);
            } else {
                alignas(32) float bt[16] = {};
                for (int j = 0; j < nc; ++j) bt[j] = bias[j];
                b0 = _mm256_load_ps(bt);
                b1 = _mm256_load_ps(bt + 8);
            }
        }
        if (residual) {
            if (nc == 16) {
                for (int r = 0; r < MR; ++r) {
                    c0[r] = _mm256_add_ps(_mm256_loadu_ps(C + static_cast<size_t>(r) * ldc), b0);
                    c1[r] = _mm256_add_ps(_mm256_loadu_ps(C + static_cast<size_t>(r) * ldc + 8), b1);
                }
            } else {
                for (int r = 0; r < MR; ++r) {
                    alignas(32) float ct[16] = {};
                    for (int j = 0; j < nc; ++j) ct[j] = C[static_cast<size_t>(r) * ldc + j];
                    c0[r] = _mm256_add_ps(_mm256_load_ps(ct), b0);
                    c1[r] = _mm256_add_ps(_mm256_load_ps(ct + 8), b1);
                }
            }
        } else {
            for (int r = 0; r < MR; ++r) { c0[r] = b0; c1[r] = b1; }
        }
    } else if (nc == 16) {
        for (int r = 0; r < MR; ++r) {
            c0[r] = _mm256_loadu_ps(C + static_cast<size_t>(r) * ldc);
            c1[r] = _mm256_loadu_ps(C + static_cast<size_t>(r) * ldc + 8);
        }
    } else {
        for (int r = 0; r < MR; ++r) {
            alignas(32) float ct[16] = {};
            for (int j = 0; j < nc; ++j) ct[j] = C[static_cast<size_t>(r) * ldc + j];
            c0[r] = _mm256_load_ps(ct);
            c1[r] = _mm256_load_ps(ct + 8);
        }
    }
    for (int k = 0; k < kc; ++k) {
        const __m256 p0 = _mm256_loadu_ps(panel + static_cast<size_t>(k) * 16);
        const __m256 p1 = _mm256_loadu_ps(panel + static_cast<size_t>(k) * 16 + 8);
        for (int r = 0; r < MR; ++r) {
            const __m256 a = _mm256_broadcast_ss(A + static_cast<size_t>(r) * lda + k);
            c0[r] = _mm256_fmadd_ps(a, p0, c0[r]);
            c1[r] = _mm256_fmadd_ps(a, p1, c1[r]);
        }
    }
    if (last_k && act == CpuAct::GeluTanh) {
        for (int r = 0; r < MR; ++r) {
            c0[r] = gelu_tanh_avx2(c0[r]);
            c1[r] = gelu_tanh_avx2(c1[r]);
        }
    }
    if (nc == 16) {
        for (int r = 0; r < MR; ++r) {
            float* dst = C + static_cast<size_t>(r) * ldc;
            _mm256_storeu_ps(dst, c0[r]);
            _mm256_storeu_ps(dst + 8, c1[r]);
            if (last_k && act == CpuAct::GeluErf)
                for (int j = 0; j < 16; ++j) dst[j] = apply_act(dst[j], CpuAct::GeluErf);
        }
    } else {
        for (int r = 0; r < MR; ++r) {
            alignas(32) float ct[16];
            _mm256_store_ps(ct, c0[r]);
            _mm256_store_ps(ct + 8, c1[r]);
            float* dst = C + static_cast<size_t>(r) * ldc;
            if (last_k && act == CpuAct::GeluErf)
                for (int j = 0; j < nc; ++j) dst[j] = apply_act(ct[j], CpuAct::GeluErf);
            else
                for (int j = 0; j < nc; ++j) dst[j] = ct[j];
        }
    }
}

HY4V_AVX2 void linear_tile_avx2(const MatrixView& mv, const float* bias, const float* x, float* y,
                                int rows, int in_d, int out_d, int o0, CpuAct act, bool residual, bool has_f16c) noexcept {
    constexpr int KC = 256;
    const int nc = std::min(16, out_d - o0);
    alignas(32) float panel[KC * 16];
    const float* bo = bias + o0;
    for (int k0 = 0; k0 < in_d; k0 += KC) {
        const int kc = std::min(KC, in_d - k0);
        const bool first_k = (k0 == 0);
        const bool last_k = (k0 + kc >= in_d);
        if (mv.type == 30) {
            pack_panel_bf16_avx2(reinterpret_cast<const uint16_t*>(mv.data), o0, nc, k0, kc, in_d, panel);
        } else if (mv.type == 1) {
            if (has_f16c) {
                pack_panel_f16_avx2(reinterpret_cast<const uint16_t*>(mv.data), o0, nc, k0, kc, in_d, panel);
            } else {
                const auto* wt = reinterpret_cast<const uint16_t*>(mv.data);
                for (int k = 0; k < kc; ++k) {
                    float* dk = panel + static_cast<size_t>(k) * 16;
                    for (int r = 0; r < nc; ++r) dk[r] = fp16_to_f32(wt[static_cast<size_t>(o0 + r) * in_d + k0 + k]);
                    for (int r = nc; r < 16; ++r) dk[r] = 0.0f;
                }
            }
        } else if (mv.type == 8) {
            pack_panel_q8_0_avx2(mv.data, o0, nc, k0, kc, in_d, panel);
        } else {
            pack_panel_f32_avx2(reinterpret_cast<const float*>(mv.data), o0, nc, k0, kc, in_d, panel);
        }
        int r = 0;
        for (; r + 6 <= rows; r += 6)
            micro_6x16_avx2<6>(x + static_cast<size_t>(r) * in_d + k0, in_d, panel, kc, y + static_cast<size_t>(r) * out_d + o0, out_d, nc, bo, first_k, last_k, act, residual);
        switch (rows - r) {
            case 5: micro_6x16_avx2<5>(x + static_cast<size_t>(r) * in_d + k0, in_d, panel, kc, y + static_cast<size_t>(r) * out_d + o0, out_d, nc, bo, first_k, last_k, act, residual); break;
            case 4: micro_6x16_avx2<4>(x + static_cast<size_t>(r) * in_d + k0, in_d, panel, kc, y + static_cast<size_t>(r) * out_d + o0, out_d, nc, bo, first_k, last_k, act, residual); break;
            case 3: micro_6x16_avx2<3>(x + static_cast<size_t>(r) * in_d + k0, in_d, panel, kc, y + static_cast<size_t>(r) * out_d + o0, out_d, nc, bo, first_k, last_k, act, residual); break;
            case 2: micro_6x16_avx2<2>(x + static_cast<size_t>(r) * in_d + k0, in_d, panel, kc, y + static_cast<size_t>(r) * out_d + o0, out_d, nc, bo, first_k, last_k, act, residual); break;
            case 1: micro_6x16_avx2<1>(x + static_cast<size_t>(r) * in_d + k0, in_d, panel, kc, y + static_cast<size_t>(r) * out_d + o0, out_d, nc, bo, first_k, last_k, act, residual); break;
            default: break;
        }
    }
}

HY4V_AVX2 void layernorm_row_avx2(const float* xp, const float* weight, const float* bias, float* op, float eps) noexcept {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    for (int j = 0; j < kHidden; j += 8) {
        const __m256 v = _mm256_loadu_ps(xp + j);
        s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
        s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
    }
    s0 = _mm256_add_pd(s0, s1);
    __m128d sd = _mm_add_pd(_mm256_castpd256_pd128(s0), _mm256_extractf128_pd(s0, 1));
    const float mean = static_cast<float>(_mm_cvtsd_f64(_mm_add_sd(sd, _mm_unpackhi_pd(sd, sd))) / kHidden);
    const __m256 vmean = _mm256_set1_ps(mean);
    __m256d q0 = _mm256_setzero_pd(), q1 = _mm256_setzero_pd();
    for (int j = 0; j < kHidden; j += 8) {
        const __m256 z = _mm256_sub_ps(_mm256_loadu_ps(xp + j), vmean);
        const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(z));
        const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(z, 1));
        q0 = _mm256_fmadd_pd(d0, d0, q0);
        q1 = _mm256_fmadd_pd(d1, d1, q1);
    }
    q0 = _mm256_add_pd(q0, q1);
    __m128d qd = _mm_add_pd(_mm256_castpd256_pd128(q0), _mm256_extractf128_pd(q0, 1));
    const float scale = 1.0f / std::sqrt(static_cast<float>(_mm_cvtsd_f64(_mm_add_sd(qd, _mm_unpackhi_pd(qd, qd))) / kHidden) + eps);
    const __m256 vsc = _mm256_set1_ps(scale);
    for (int j = 0; j < kHidden; j += 8) {
        const __m256 u = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp + j), vmean), vsc);
        _mm256_storeu_ps(op + j, _mm256_fmadd_ps(u, _mm256_loadu_ps(weight + j), _mm256_loadu_ps(bias + j)));
    }
}

HY4V_AVX2 void attention_head72_avx2(const float* qh, const float* k_base, const float* v_base,
                                     int n, float scale, float* scores, float* oh) noexcept {
    const __m256 q0 = _mm256_loadu_ps(qh + 0),  q1 = _mm256_loadu_ps(qh + 8),  q2 = _mm256_loadu_ps(qh + 16);
    const __m256 q3 = _mm256_loadu_ps(qh + 24), q4 = _mm256_loadu_ps(qh + 32), q5 = _mm256_loadu_ps(qh + 40);
    const __m256 q6 = _mm256_loadu_ps(qh + 48), q7 = _mm256_loadu_ps(qh + 56), q8 = _mm256_loadu_ps(qh + 64);
    float peak = -INFINITY;
    for (int ki = 0; ki < n; ++ki) {
        const float* kh = k_base + static_cast<size_t>(ki) * kHidden;
        __m256 s0 = _mm256_mul_ps(q0, _mm256_loadu_ps(kh + 0));
        __m256 s1 = _mm256_mul_ps(q1, _mm256_loadu_ps(kh + 8));
        s0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kh + 16), s0);
        s1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(kh + 24), s1);
        s0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(kh + 32), s0);
        s1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(kh + 40), s1);
        s0 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(kh + 48), s0);
        s1 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(kh + 56), s1);
        s0 = _mm256_fmadd_ps(q8, _mm256_loadu_ps(kh + 64), s0);
        const float s = hsum8_ps(_mm256_add_ps(s0, s1)) * scale;
        scores[ki] = s;
        if (s > peak) peak = s;
    }
    const __m256 vpk = _mm256_set1_ps(peak);
    __m256 vden = _mm256_setzero_ps();
    int ki = 0;
    for (; ki + 7 < n; ki += 8) {
        const __m256 e = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + ki), vpk));
        _mm256_storeu_ps(scores + ki, e);
        vden = _mm256_add_ps(vden, e);
    }
    float denom = hsum8_ps(vden);
    for (; ki < n; ++ki) { const float e = std::exp(scores[ki] - peak); scores[ki] = e; denom += e; }
    const float inv = (denom > 0.0f || std::isnan(denom)) ? 1.0f / denom : 0.0f;
    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps(), o2 = _mm256_setzero_ps();
    __m256 o3 = _mm256_setzero_ps(), o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps();
    __m256 o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps(), o8 = _mm256_setzero_ps();
    for (int k2 = 0; k2 < n; ++k2) {
        const __m256 w = _mm256_set1_ps(scores[k2] * inv);
        const float* vh = v_base + static_cast<size_t>(k2) * kHidden;
        o0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vh + 0),  o0);
        o1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vh + 8),  o1);
        o2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vh + 16), o2);
        o3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vh + 24), o3);
        o4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vh + 32), o4);
        o5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vh + 40), o5);
        o6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vh + 48), o6);
        o7 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vh + 56), o7);
        o8 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vh + 64), o8);
    }
    _mm256_storeu_ps(oh + 0,  o0); _mm256_storeu_ps(oh + 8,  o1); _mm256_storeu_ps(oh + 16, o2);
    _mm256_storeu_ps(oh + 24, o3); _mm256_storeu_ps(oh + 32, o4); _mm256_storeu_ps(oh + 40, o5);
    _mm256_storeu_ps(oh + 48, o6); _mm256_storeu_ps(oh + 56, o7); _mm256_storeu_ps(oh + 64, o8);
}
#endif

void cpu_linear(VisionPool& pool, const CpuWeights& w, const std::string& name, const float* x, float* y,
                int rows, int in_d, int out_d, CpuAct act, bool residual) {
    const MatrixView& mv = w.mat(name + ".weight");
    const float* bias = w.vec(name + ".bias");
#ifdef HY4V_HAVE_AVX2
    if (vision_cpu_has_avx2_fma() && (mv.type != 8 || (in_d % 32) == 0)) {
        const bool has_f16c = vision_cpu_has_f16c();
        const int n_tiles = (out_d + 15) / 16;
        pool.run(n_tiles, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t)
                linear_tile_avx2(mv, bias, x, y, rows, in_d, out_d, t * 16, act, residual, has_f16c);
        });
        return;
    }
#endif
    // Parallelize across output rows when rows is small, or across tokens when rows >= n_threads.
    if (rows >= pool.size() * 2) {
        pool.run(rows, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float* xr = x + static_cast<size_t>(r) * in_d;
                float* yr = y + static_cast<size_t>(r) * out_d;
                if (mv.type == 30) {
                    const auto* wt = reinterpret_cast<const uint16_t*>(mv.data);
                    for (int o = 0; o < out_d; ++o) {
                        float v = dot_f32_bf16(xr, wt + static_cast<size_t>(o) * in_d, in_d) + bias[o];
                        if (residual) v += yr[o];
                        yr[o] = apply_act(v, act);
                    }
                } else if (mv.type == 1) {
                    const auto* wt = reinterpret_cast<const uint16_t*>(mv.data);
                    for (int o = 0; o < out_d; ++o) {
                        float v = dot_f32_f16(xr, wt + static_cast<size_t>(o) * in_d, in_d) + bias[o];
                        if (residual) v += yr[o];
                        yr[o] = apply_act(v, act);
                    }
                } else if (mv.type == 8) {
                    const size_t row_bytes = static_cast<size_t>(in_d / 32) * 34u;
                    for (int o = 0; o < out_d; ++o) {
                        float v = dot_f32_q8_0(xr, mv.data + static_cast<size_t>(o) * row_bytes, in_d) + bias[o];
                        if (residual) v += yr[o];
                        yr[o] = apply_act(v, act);
                    }
                } else {
                    const auto* wt = reinterpret_cast<const float*>(mv.data);
                    for (int o = 0; o < out_d; ++o) {
                        float v = dot_f32_f32(xr, wt + static_cast<size_t>(o) * in_d, in_d) + bias[o];
                        if (residual) v += yr[o];
                        yr[o] = apply_act(v, act);
                    }
                }
            }
        });
    } else {
        pool.run(out_d, [&](int o0, int o1) {
            for (int r = 0; r < rows; ++r) {
                const float* xr = x + static_cast<size_t>(r) * in_d;
                float* yr = y + static_cast<size_t>(r) * out_d;
                if (mv.type == 30) {
                    const auto* wt = reinterpret_cast<const uint16_t*>(mv.data);
                    for (int o = o0; o < o1; ++o) {
                        float v = dot_f32_bf16(xr, wt + static_cast<size_t>(o) * in_d, in_d) + bias[o];
                        if (residual) v += yr[o];
                        yr[o] = apply_act(v, act);
                    }
                } else if (mv.type == 1) {
                    const auto* wt = reinterpret_cast<const uint16_t*>(mv.data);
                    for (int o = o0; o < o1; ++o) {
                        float v = dot_f32_f16(xr, wt + static_cast<size_t>(o) * in_d, in_d) + bias[o];
                        if (residual) v += yr[o];
                        yr[o] = apply_act(v, act);
                    }
                } else if (mv.type == 8) {
                    const size_t row_bytes = static_cast<size_t>(in_d / 32) * 34u;
                    for (int o = o0; o < o1; ++o) {
                        float v = dot_f32_q8_0(xr, mv.data + static_cast<size_t>(o) * row_bytes, in_d) + bias[o];
                        if (residual) v += yr[o];
                        yr[o] = apply_act(v, act);
                    }
                } else {
                    const auto* wt = reinterpret_cast<const float*>(mv.data);
                    for (int o = o0; o < o1; ++o) {
                        float v = dot_f32_f32(xr, wt + static_cast<size_t>(o) * in_d, in_d) + bias[o];
                        if (residual) v += yr[o];
                        yr[o] = apply_act(v, act);
                    }
                }
            }
        });
    }
}

void cpu_layernorm(VisionPool& pool, const float* x, const float* weight, const float* bias, float* out,
                   int n, float eps) {
    const bool use_avx2 = vision_cpu_has_avx2_fma();
    pool.run(n, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const float* xp = x + static_cast<size_t>(p) * kHidden;
            float* op = out + static_cast<size_t>(p) * kHidden;
#ifdef HY4V_HAVE_AVX2
            if (use_avx2) { layernorm_row_avx2(xp, weight, bias, op, eps); continue; }
#else
            (void)use_avx2;
#endif
            double sum = 0.0;
            for (int j = 0; j < kHidden; ++j) sum += xp[j];
            const float mean = static_cast<float>(sum / kHidden);
            double sq = 0.0;
            for (int j = 0; j < kHidden; ++j) {
                const float z = xp[j] - mean;
                sq += static_cast<double>(z) * z;
            }
            const float scale = 1.0f / std::sqrt(static_cast<float>(sq / kHidden) + eps);
            for (int j = 0; j < kHidden; ++j) {
                op[j] = (xp[j] - mean) * scale * weight[j] + bias[j];
            }
        }
    });
}

void cpu_attention(VisionPool& pool, const float* q, const float* k, const float* v, float* out, int n) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadD));
    const int total = n * kHeads;
    const bool use_avx2 = vision_cpu_has_avx2_fma();
    pool.run(total, [&](int t0, int t1) {
        std::vector<float> scores(static_cast<size_t>(n));
        for (int idx = t0; idx < t1; ++idx) {
            const int qi = idx / kHeads;
            const int h  = idx % kHeads;
            const float* qh = q + static_cast<size_t>(qi) * kHidden + h * kHeadD;
            float* oh = out + static_cast<size_t>(qi) * kHidden + h * kHeadD;
#ifdef HY4V_HAVE_AVX2
            if (use_avx2) {
                attention_head72_avx2(qh, k + h * kHeadD, v + h * kHeadD, n, scale, scores.data(), oh);
                continue;
            }
#else
            (void)use_avx2;
#endif
            float peak = -INFINITY;
            for (int ki = 0; ki < n; ++ki) {
                const float* kh = k + static_cast<size_t>(ki) * kHidden + h * kHeadD;
                const float s = dot_f32_f32(qh, kh, kHeadD) * scale;
                scores[static_cast<size_t>(ki)] = s;
                if (s > peak) peak = s;
            }
            float denom = 0.0f;
            for (int ki = 0; ki < n; ++ki) {
                const float e = std::exp(scores[static_cast<size_t>(ki)] - peak);
                scores[static_cast<size_t>(ki)] = e;
                denom += e;
            }
            const float inv = (denom > 0.0f || std::isnan(denom)) ? 1.0f / denom : 0.0f;
            std::memset(oh, 0, sizeof(float) * kHeadD);
            for (int ki = 0; ki < n; ++ki) {
                const float w = scores[static_cast<size_t>(ki)] * inv;
                const float* vh = v + static_cast<size_t>(ki) * kHidden + h * kHeadD;
                for (int d = 0; d < kHeadD; ++d) oh[d] += w * vh[d];
            }
        }
    });
}

void encode_one_image_cpu(const CpuWeights& w, const CpuPictureInput& pic, float* result,
                          int n_threads, int img_idx, int img_total) {
    const auto t0 = std::chrono::steady_clock::now();
    const int width = pic.width, height = pic.height;
    const int gw = width / 16, gh = height / 16;
    const int n = gw * gh;
    const int rows = n / 4;
    // M8: Enforce a sane CPU pixel cap (default 2 MP, overridable via STRATA_HY4_FLASH_VISION_CPU_MAX_PIXELS)
    // so an accidental 4 MP 2048x2048 image fails fast with an actionable message instead of stalling for minutes.
    static const int64_t cpu_max_pixels = [] {
        if (const char* e = std::getenv("STRATA_HY4_FLASH_VISION_CPU_MAX_PIXELS")) {
            const long long v = std::atoll(e);
            if (v > 0) return static_cast<int64_t>(v);
        }
        return int64_t(2097152); // 2.0 MP default ceiling on CPU (~2048x1024 or ~1440x1440)
    }();
    if (static_cast<int64_t>(width) * height > cpu_max_pixels) {
        throw std::runtime_error(
            "CPU vision image " + std::to_string(width) + "x" + std::to_string(height) + " (" +
            std::to_string(static_cast<long long>(width) * height) + " px) exceeds CPU limit (" +
            std::to_string(static_cast<long long>(cpu_max_pixels)) +
            " px); resize image <= 2 MP or pass --vision-mode gpu / STRATA_HY4_FLASH_VISION_CPU_MAX_PIXELS");
    }
    std::fprintf(stderr, "HY4_FLASH_VISION_CPU start image=%d/%d size=%dx%d patches=%d threads=%d\n",
                 img_idx + 1, img_total, width, height, n, n_threads);
    std::fflush(stderr);

    VisionPool pool(n_threads);
    std::vector<float> patches(static_cast<size_t>(n) * 768);
    pool.run(n, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            float* dst = patches.data() + static_cast<size_t>(p) * 768;
            for (int j = 0; j < 768; ++j) {
                const int y = (p / gw) * 16 + (j / 16) % 16;
                const int x = (p % gw) * 16 + (j % 16);
                dst[j] = pic.rgb[(static_cast<size_t>(y) * width + x) * 3 + (j / 256)] / 127.5f - 1.0f;
            }
        }
    });

    std::vector<float> x(static_cast<size_t>(n) * kHidden);
    cpu_linear(pool, w, "v.patch_embd", patches.data(), x.data(), n, 768, kHidden, CpuAct::Linear, false);
    patches.clear();
    patches.shrink_to_fit();

    // Bilinear position embedding interpolation (exact match to vision_kernels.cuh::add_position).
    const float* grid = w.vec("v.position_embd.weight");
    pool.run(n, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            float y = std::min(static_cast<float>(kEdge - 1),
                               std::max(0.0f, (p / gw + 0.5f) * kEdge / (gh + 0.1f) - 0.5f));
            float u = std::min(static_cast<float>(kEdge - 1),
                               std::max(0.0f, (p % gw + 0.5f) * kEdge / (gw + 0.1f) - 0.5f));
            const int top = static_cast<int>(y), left = static_cast<int>(u);
            const int right = std::min(left + 1, kEdge - 1), bottom = std::min(top + 1, kEdge - 1);
            y -= static_cast<float>(top);
            u -= static_cast<float>(left);
            float* xp = x.data() + static_cast<size_t>(p) * kHidden;
            const float* tl = grid + (static_cast<size_t>(top) * kEdge + left) * kHidden;
            const float* tr = grid + (static_cast<size_t>(top) * kEdge + right) * kHidden;
            const float* bl = grid + (static_cast<size_t>(bottom) * kEdge + left) * kHidden;
            const float* br = grid + (static_cast<size_t>(bottom) * kEdge + right) * kHidden;
            for (int d = 0; d < kHidden; ++d) {
                const float a = (1.0f - u) * tl[d] + u * tr[d];
                const float b = (1.0f - u) * bl[d] + u * br[d];
                xp[d] += (1.0f - y) * a + y * b;
            }
        }
    });

    std::vector<float> norm_x(static_cast<size_t>(n) * kHidden);
    std::vector<float> q(static_cast<size_t>(n) * kHidden);
    std::vector<float> k(static_cast<size_t>(n) * kHidden);
    std::vector<float> v(static_cast<size_t>(n) * kHidden);
    std::vector<float> work(static_cast<size_t>(n) * kFfn);

    for (int i = 0; i < kLayers; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        cpu_layernorm(pool, x.data(), w.vec(p + "ln1.weight"), w.vec(p + "ln1.bias"), norm_x.data(), n, w.epsilon);
        cpu_linear(pool, w, p + "attn_q", norm_x.data(), q.data(), n, kHidden, kHidden, CpuAct::Linear, false);
        cpu_linear(pool, w, p + "attn_k", norm_x.data(), k.data(), n, kHidden, kHidden, CpuAct::Linear, false);
        cpu_linear(pool, w, p + "attn_v", norm_x.data(), v.data(), n, kHidden, kHidden, CpuAct::Linear, false);
        cpu_attention(pool, q.data(), k.data(), v.data(), work.data(), n);
        cpu_linear(pool, w, p + "attn_out", work.data(), x.data(), n, kHidden, kHidden, CpuAct::Linear, true);

        cpu_layernorm(pool, x.data(), w.vec(p + "ln2.weight"), w.vec(p + "ln2.bias"), norm_x.data(), n, w.epsilon);
        cpu_linear(pool, w, p + "ffn_up", norm_x.data(), work.data(), n, kHidden, kFfn, CpuAct::GeluTanh, false);
        cpu_linear(pool, w, p + "ffn_down", work.data(), x.data(), n, kFfn, kHidden, CpuAct::Linear, true);
        // M8: Emit live per-layer progress so server silence watchdogs & logs see active CPU vision encoding.
        if ((i + 1) % 3 == 0 || i + 1 == kLayers) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "HY4_FLASH_VISION_CPU image=%d/%d layer=%d/%d patches=%d elapsed_ms=%.0f\n",
                         img_idx + 1, img_total, i + 1, kLayers, n, ms);
            std::fflush(stderr);
        }
    }

    // RMSNorm + 2x2 spatial gather into merged [rows, 4 * hidden] (matches vision_kernels.cuh::normalize).
    std::vector<float> merged(static_cast<size_t>(rows) * 4 * kHidden, 0.0f);
    const float* pre_w = w.vec("mm.pre_norm.weight");
    pool.run(n, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const float* xp = x.data() + static_cast<size_t>(p) * kHidden;
            double sq = 0.0;
            for (int j = 0; j < kHidden; ++j) sq += static_cast<double>(xp[j]) * xp[j];
            const float scale = 1.0f / std::sqrt(static_cast<float>(sq / kHidden) + w.epsilon);
            const int py = p / gw, px = p % gw;
            const size_t base = (static_cast<size_t>(py / 2) * (gw / 2) + (px / 2)) * (kHidden * 4) +
                                static_cast<size_t>((py % 2) * 2 + (px % 2));
            for (int j = 0; j < kHidden; ++j) {
                merged[base + static_cast<size_t>(j) * 4] = xp[j] * scale * pre_w[j];
            }
        }
    });

    std::vector<float> intermediate(static_cast<size_t>(rows) * 4 * kHidden);
    std::vector<float> projected(static_cast<size_t>(rows) * kOutput);
    cpu_linear(pool, w, "mm.0", merged.data(), intermediate.data(), rows, 4 * kHidden, 4 * kHidden, CpuAct::GeluErf, false);
    cpu_linear(pool, w, "mm.2", intermediate.data(), projected.data(), rows, 4 * kHidden, kOutput, CpuAct::Linear, false);

    // Insert image_newline row at the end of every merged row (matches vision_kernels.cuh::add_newlines).
    const float* nl = w.vec("v.image_newline");
    const int merged_w = gw / 2;
    const int out_rows = rows + gh / 2;
    for (int r = 0; r < out_rows; ++r) {
        const int col = r % (merged_w + 1);
        const float* src = (col == merged_w) ? nl : projected.data() + static_cast<size_t>(r - r / (merged_w + 1)) * kOutput;
        std::memcpy(result + static_cast<size_t>(r) * kOutput, src, sizeof(float) * kOutput);
    }
}

}  // namespace

bool encode_pictures_cpu(const std::string& shard, const std::vector<CpuPictureInput>& images,
                         std::vector<float>& out_rows, std::string& error) {
    try {
        CpuWeights weights(shard);
        int total_rows = 0;
        for (const auto& img : images) total_rows += img.rows();
        out_rows.assign(static_cast<size_t>(total_rows) * kOutput, 0.0f);
        const unsigned hw = std::thread::hardware_concurrency();
        const int n_threads = static_cast<int>(std::max(1u, std::min(hw ? hw : 4u, 16u)));
        int row = 0;
        const int img_total = static_cast<int>(images.size());
        for (int idx = 0; idx < img_total; ++idx) {
            const auto& img = images[static_cast<std::size_t>(idx)];
            encode_one_image_cpu(weights, img, out_rows.data() + static_cast<size_t>(row) * kOutput,
                                 n_threads, idx, img_total);
            row += img.rows();
        }
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

}  // namespace strata::hy4_flash
