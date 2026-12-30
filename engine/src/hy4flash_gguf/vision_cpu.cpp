// Cleanroom multi-threaded CPU SigLIP2 vision encoder for hy4-flash mmproj GGUF.
// Runs with 0 VRAM on discrete GPUs < 22 GiB (or whenever --vision-mode cpu is requested).
// Matches vision_gguf.cu / vision_kernels.cuh layer-for-layer on mmproj-Hy4.1-flash-bf16.gguf.
#include "strata/hy4flash_gguf/vision.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

namespace strata::hy4_flash {
namespace {

// D15: Runtime CPUID guard so AVX2/FMA/F16C intrinsics never SIGILL on pre-AVX2 x86 CPUs.
inline bool vision_cpu_has_avx2_fma() noexcept {
#if defined(__AVX2__)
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
#if defined(__AVX2__)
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

template <class Fn>
void parallel_for(int count, int n_threads, Fn&& fn) {
    if (count <= 0) return;
    const int nt = std::max(1, std::min(n_threads, count));
    if (nt == 1) {
        fn(0, count);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt - 1));
    const int base = count / nt;
    const int rem  = count % nt;
    int begin = 0;
    for (int t = 0; t < nt; ++t) {
        const int len = base + (t < rem ? 1 : 0);
        const int end = begin + len;
        if (t + 1 == nt) {
            fn(begin, end);
        } else {
            workers.emplace_back([&, begin, end]() { fn(begin, end); });
        }
        begin = end;
    }
    for (auto& w : workers) w.join();
}

inline float apply_act(float v, CpuAct act) {
    if (act == CpuAct::GeluTanh) {
        return v * 0.5f * (1.0f + std::tanh(0.79788456f * v * (1.0f + 0.044715f * v * v)));
    }
    if (act == CpuAct::GeluErf) {
        return v * 0.5f * (1.0f + std::erff(0.70710678f * v));
    }
    return v;
}

void cpu_linear(const CpuWeights& w, const std::string& name, const float* x, float* y,
                int rows, int in_d, int out_d, CpuAct act, bool residual, int n_threads) {
    const MatrixView& mv = w.mat(name + ".weight");
    const float* bias = w.vec(name + ".bias");
    // Parallelize across output rows when rows is small, or across tokens when rows >= n_threads.
    if (rows >= n_threads * 2) {
        parallel_for(rows, n_threads, [&](int r0, int r1) {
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
        parallel_for(out_d, n_threads, [&](int o0, int o1) {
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

void cpu_layernorm(const float* x, const float* weight, const float* bias, float* out,
                   int n, float eps, int n_threads) {
    parallel_for(n, n_threads, [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const float* xp = x + static_cast<size_t>(p) * kHidden;
            float* op = out + static_cast<size_t>(p) * kHidden;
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

void cpu_attention(const float* q, const float* k, const float* v, float* out, int n, int n_threads) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadD));
    const int total = n * kHeads;
    parallel_for(total, n_threads, [&](int t0, int t1) {
        std::vector<float> scores(static_cast<size_t>(n));
        for (int idx = t0; idx < t1; ++idx) {
            const int qi = idx / kHeads;
            const int h  = idx % kHeads;
            const float* qh = q + static_cast<size_t>(qi) * kHidden + h * kHeadD;
            float peak = -1e30f;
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
            const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
            float* oh = out + static_cast<size_t>(qi) * kHidden + h * kHeadD;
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

    std::vector<float> patches(static_cast<size_t>(n) * 768);
    parallel_for(n, n_threads, [&](int p0, int p1) {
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
    cpu_linear(w, "v.patch_embd", patches.data(), x.data(), n, 768, kHidden, CpuAct::Linear, false, n_threads);
    patches.clear();
    patches.shrink_to_fit();

    // Bilinear position embedding interpolation (exact match to vision_kernels.cuh::add_position).
    const float* grid = w.vec("v.position_embd.weight");
    parallel_for(n, n_threads, [&](int p0, int p1) {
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
        cpu_layernorm(x.data(), w.vec(p + "ln1.weight"), w.vec(p + "ln1.bias"), norm_x.data(), n, w.epsilon, n_threads);
        cpu_linear(w, p + "attn_q", norm_x.data(), q.data(), n, kHidden, kHidden, CpuAct::Linear, false, n_threads);
        cpu_linear(w, p + "attn_k", norm_x.data(), k.data(), n, kHidden, kHidden, CpuAct::Linear, false, n_threads);
        cpu_linear(w, p + "attn_v", norm_x.data(), v.data(), n, kHidden, kHidden, CpuAct::Linear, false, n_threads);
        cpu_attention(q.data(), k.data(), v.data(), work.data(), n, n_threads);
        cpu_linear(w, p + "attn_out", work.data(), x.data(), n, kHidden, kHidden, CpuAct::Linear, true, n_threads);

        cpu_layernorm(x.data(), w.vec(p + "ln2.weight"), w.vec(p + "ln2.bias"), norm_x.data(), n, w.epsilon, n_threads);
        cpu_linear(w, p + "ffn_up", norm_x.data(), work.data(), n, kHidden, kFfn, CpuAct::GeluTanh, false, n_threads);
        cpu_linear(w, p + "ffn_down", work.data(), x.data(), n, kFfn, kHidden, CpuAct::Linear, true, n_threads);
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
    parallel_for(n, n_threads, [&](int p0, int p1) {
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
    cpu_linear(w, "mm.0", merged.data(), intermediate.data(), rows, 4 * kHidden, 4 * kHidden, CpuAct::GeluErf, false, n_threads);
    cpu_linear(w, "mm.2", intermediate.data(), projected.data(), rows, 4 * kHidden, kOutput, CpuAct::Linear, false, n_threads);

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
