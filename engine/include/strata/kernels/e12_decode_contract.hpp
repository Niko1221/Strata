// include/strata/kernels/e12_decode_contract.hpp - Track-A 0-ULP E12-DECODE v4 contract.
//
// Strictly opt-in (default OFF) split-plane INT8 / FP16 decode QSA shadow + 2-kernel
// parallel histogram-band & warp-ballot union-rescore contract, shared by CUDA kernels,
// host lifecycle code, and standalone CPU adversarial unit tests.
//
// Modes (STRATA_E12_DECODE):
//   0 / unset : OFF (stock FP32 path, D==M byte-identical)
//   1         : INT8 shadow (132 B/block = 128 B int8 codes + 4 B {f16_scale, bf16_reff}; 3.88x comp)
//   2         : FP16 shadow (260 B/block = 256 B f16 keys   + 4 B {0, bf16_reff}; 1.97x comp,
//               native half2 loads, ~30x-120x tighter eps -> <0.7% ambig, zero outlier blowup)
//
// Host FP32 backing (STRATA_E12_DECODE_HOST_FP32):
//   0 / unset : Keep FP32 idx_pooled in VRAM on all sessions
//   1         : Move FP32 idx_pooled to pinned mapped host RAM on all sessions (9/9 VRAM freed;
//               prefill uses 1-layer temporary VRAM staging for two-pass selection)
//   2         : Slots-only host FP32: keep main session's FP32 idx_pooled in VRAM (0.0 ms prefill
//               cost) and place all --batch slots' FP32 idx_pooled in pinned host RAM (8/9 VRAM freed)
//
// Mathematical 0-ULP Guarantee:
//   For every finite block b < n_bid and finite query q, Pass-1 computes per-head ReLU-selective
//   asymmetric bounds [lo_b, hi_b] (packed as bf16_rd(lo), bf16_ru(hi)) strictly enclosing the
//   stock FP32 warp-reduction score s_true(b):
//       lo_b <= s1(b) <= hi_b   and   lo_b <= s_true(b) <= hi_b.
//   Pass-1 accumulates 1,024-bin monotonic floating-point histograms of lo_b and hi_b (5-bit
//   mantissa across 32 exponents [2^-12, 2^20)) in shared memory and flushes once per CTA to L2.
//   The fused multi-CTA band+rescore kernel scans the 1,024-bin histograms in <0.2 us to obtain
//   exact conservative cutoff bounds [T_lo, T_hi] enclosing T_true, uses warp-ballot filtering
//   over bounds_bf16, and rescores each ambiguous block ONCE per slot-query union with stock FP32
//   4-FMA + warp-XOR arithmetic. Any NaN/Inf/overflow fails closed to full exact FP32 rescore
//   across all CTAs (zero kMaxAmbig overflow cliff, zero single-CTA bottleneck). Downstream
//   qsa_block_topk runs unchanged and emits bit-identical cell IDs (0-ULP).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_fp16.h>
#endif

#if defined(__CUDACC__) && !defined(__HIPCC__)
#define STRATA_E12_HD __host__ __device__ __forceinline__
#else
#define STRATA_E12_HD inline
#endif

namespace strata::kernels::e12_decode {

inline constexpr int kIdxDim = 128;
inline constexpr int kIdxHeads = 4;
inline constexpr int kIdxBlock = 4;

inline constexpr int kE12ModeOff = 0;
inline constexpr int kE12ModeInt8 = 1;
inline constexpr int kE12ModeFp16 = 2;

inline constexpr int kHostFp32Off = 0;
inline constexpr int kHostFp32All = 1;
inline constexpr int kHostFp32SlotsOnly = 2;

// 1,024-bin monotonic FP32 histogram: 32 exponents [115..146] ([2^-12, 2^20)) x 32 mantissa steps (5 bits).
// Fits 2 queries x 2 histograms = 16 KB SMEM (B=8+MTP) or 4 queries = 32 KB SMEM (B=1 MTP T=4).
inline constexpr int kHistBins = 1024;
inline constexpr uint32_t kHistExpBase = 115u;
inline constexpr int kHistManBits = 5;
inline constexpr int kHistShift = 23 - kHistManBits;  // 18
inline constexpr uint32_t kHistKeyBase = kHistExpBase << kHistManBits;              // 3680
inline constexpr uint32_t kHistKeyMax = kHistKeyBase + static_cast<uint32_t>(kHistBins) - 1u;  // 4703

inline constexpr int64_t kDefaultMinBlocksVram = 4096;
inline constexpr int64_t kDefaultMinBlocksHost = 0;

inline constexpr float kF16Max = 65504.0f;
inline constexpr float kMaxAbsKey = 65504.0f * 127.0f;
inline constexpr float kF16MinNormal = 6.103515625e-5f;    // 2^-14
inline constexpr uint16_t kBf16PosInf = 0x7f80u;
inline constexpr uint16_t kBf16MinNormal = 0x0080u;        // 2^-126 (immune to FTZ)
inline constexpr float kBf16Max = 3.3895313892515355e38f;  // 0x7f7f0000
inline constexpr uint32_t kMetaFailClosed = 0x7f800000u;   // scale_f16 = 0, r_eff_bf16 = +Inf
inline constexpr uint32_t kBoundsFailClosed = 0x7f800000u; // lo = 0, hi = +Inf

// Higham depth-10 dot + depth-3 head-sum bound is ~13*u (6.5 * 2^-23); 32 * 2^-23 gives ~5x margin.
inline constexpr double kGammaFp32 = 32.0 * (1.0 / 8388608.0);
// Strict positive additive floor (2^-100), far above FP32 subnormal range (2^-126).
inline constexpr float kEpsTinyFloor = 7.888609052210118e-31f;
// Intermediate-overflow guards:
//   INT8: 127.1 * sqrt(128) * 1e33 < 1.44e36 << FLT_MAX / 200
//   FP16: 65504 * sqrt(128) * 1e30 < 7.42e35 << FLT_MAX / 450
inline constexpr float kMaxSafeQNormScale = 1.0e33f;
inline constexpr float kMaxSafeQNormFp16 = 1.0e30f;

inline constexpr int32_t kModeTwoPass = 0;
inline constexpr int32_t kModeExactDone = 1;

// ---- Pure environment parsers (strictly default OFF; directly testable on host CPU) ----

inline bool parse_bool_env(const char* v) {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline int parse_e12_mode_env(const char* v) {
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return kE12ModeOff;
    if (v[0] == '1') return kE12ModeInt8;
    if (v[0] == '2') return kE12ModeFp16;
    return kE12ModeOff;
}

inline int parse_host_fp32_mode_env(const char* v) {
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return kHostFp32Off;
    if (v[0] == '1') return kHostFp32All;
    if (v[0] == '2') return kHostFp32SlotsOnly;
    return kHostFp32Off;
}

inline int64_t parse_min_blocks_env(const char* v, int host_fp32_mode) {
    const int64_t def = host_fp32_mode != kHostFp32Off ? kDefaultMinBlocksHost : kDefaultMinBlocksVram;
    if (v == nullptr || v[0] == '\0') return def;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || parsed < 0) return def;
    return static_cast<int64_t>(parsed);
}

inline int64_t parse_min_blocks_env(const char* v, bool host_fp32) {
    return parse_min_blocks_env(v, host_fp32 ? kHostFp32All : kHostFp32Off);
}

inline constexpr size_t e12_decode_shadow_row_bytes(int mode) {
    return mode == kE12ModeFp16 ? static_cast<size_t>(kIdxDim) * sizeof(uint16_t)
                                : static_cast<size_t>(kIdxDim);
}

inline constexpr bool e12_decode_host_fp32_for_mode(int host_mode, bool is_batch_slot) {
    return host_mode == kHostFp32All || (host_mode == kHostFp32SlotsOnly && is_batch_slot);
}

inline int e12_decode_mode() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    return kE12ModeOff;
#else
    static const int m = [] {
        return parse_e12_mode_env(std::getenv("STRATA_E12_DECODE"));
    }();
    return m;
#endif
}

inline bool e12_decode_enabled() {
    return e12_decode_mode() != kE12ModeOff;
}

inline bool e12_decode_fp16_enabled() {
    return e12_decode_mode() == kE12ModeFp16;
}

inline int e12_decode_host_fp32_mode() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    return kHostFp32Off;
#else
    static const int m = [] {
        return e12_decode_enabled() ? parse_host_fp32_mode_env(std::getenv("STRATA_E12_DECODE_HOST_FP32"))
                                    : kHostFp32Off;
    }();
    return m;
#endif
}

inline bool e12_decode_host_fp32_enabled() {
    return e12_decode_host_fp32_mode() != kHostFp32Off;
}

inline bool e12_decode_host_fp32_for_session(bool is_batch_slot) {
    return e12_decode_host_fp32_for_mode(e12_decode_host_fp32_mode(), is_batch_slot);
}

inline int64_t e12_decode_min_blocks() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    return kDefaultMinBlocksVram;
#else
    static const int64_t mb = [] {
        return parse_min_blocks_env(std::getenv("STRATA_E12_DECODE_MIN_BLOCKS"), e12_decode_host_fp32_mode());
    }();
    return mb;
#endif
}

// ---- Bitwise IEEE-754 primitives (zero UB, MSVC/GCC/Clang/NVCC clean) ----

STRATA_E12_HD uint32_t float_to_bits(float x) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    return __float_as_uint(x);
#else
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

STRATA_E12_HD float bits_to_float(uint32_t u) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    return __uint_as_float(u);
#else
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

STRATA_E12_HD bool is_finite_f32(float x) {
    return (float_to_bits(x) & 0x7f800000u) != 0x7f800000u;
}

STRATA_E12_HD bool is_finite_f64(double x) {
    return (x == x) && ((x - x) == 0.0);
}

// Matches qsa_select.cu order_key(float) bit-for-bit (-0.0f == +0.0f -> 0x80000000u, NaN -> 0u).
STRATA_E12_HD uint32_t order_key_f32(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = float_to_bits(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

STRATA_E12_HD uint16_t pack_f16_rn(float x) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    return static_cast<uint16_t>(__half_as_ushort(__float2half_rn(x)));
#else
    const uint32_t u = float_to_bits(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xffu) - 127;
    const uint32_t mant = u & 0x007fffffu;
    if (exp == 128) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp < -14) {
        if (exp < -25) return static_cast<uint16_t>(sign);
        const uint32_t sig = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp) + 13u;
        uint32_t hmant = sig >> shift;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = sig & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (hmant & 1u) != 0u)) ++hmant;
        return static_cast<uint16_t>(sign | hmant);
    }
    uint32_t hexp = static_cast<uint32_t>(exp + 15);
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u) != 0u)) {
        ++hmant;
        if (hmant == 0x400u) {
            hmant = 0u;
            ++hexp;
        }
    }
    if (hexp >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (hexp << 10) | hmant);
#endif
}

STRATA_E12_HD float unpack_f16(uint16_t h) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return bits_to_float(sign);
        int32_t e = -14;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            --e;
        }
        mant &= 0x03ffu;
        return bits_to_float(sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13));
    }
    if (exp == 31u) return bits_to_float(sign | 0x7f800000u | (mant << 13));
    return bits_to_float(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

// Non-negative round-DOWN conversion to bfloat16 (exact truncation for x >= 0; subnormals/neg -> 0).
// Any NaN or +Inf returns kBf16PosInf (0x7f80u) fail-closed.
STRATA_E12_HD uint16_t pack_bf16_rd_nonneg(float x) {
    const uint32_t u = float_to_bits(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return kBf16PosInf;
    if ((u & 0x80000000u) != 0u || u < 0x00800000u) return 0u;
    return static_cast<uint16_t>(u >> 16);
}

// Non-negative round-UP conversion to bfloat16 (toward +infinity).
// Any NaN, negative, or value > kBf16Max returns kBf16PosInf (0x7f80u) fail-closed.
// 100% bitwise so --use_fast_math (--ftz=true) cannot flush positive subnormals to 0;
// positive subnormals are bumped to kBf16MinNormal (2^-126) for FTZ safety.
STRATA_E12_HD uint16_t pack_bf16_ru_f32(float x) {
    const uint32_t u = float_to_bits(x);
    if ((u & 0x7fffffffu) == 0u) return 0u;
    if ((u & 0x80000000u) != 0u || u > 0x7f7f0000u) return kBf16PosInf;
    if (u < 0x00800000u) return kBf16MinNormal;
    const uint32_t ru = (u & 0x0000ffffu) != 0u ? ((u + 0x00010000u) & 0xffff0000u) : u;
    const uint16_t hi = static_cast<uint16_t>(ru >> 16);
    return hi >= kBf16PosInf ? kBf16PosInf : hi;
}

STRATA_E12_HD uint16_t pack_bf16_ru(double x) {
    if (!is_finite_f64(x) || x < 0.0 || x > static_cast<double>(kBf16Max)) return kBf16PosInf;
    if (x == 0.0) return 0u;
    if (x < static_cast<double>(bits_to_float(0x00800000u))) return kBf16MinNormal;
    float f = static_cast<float>(x);
    if (static_cast<double>(f) < x) {
        const uint32_t u = float_to_bits(f);
        if (u >= 0x7f800000u) return kBf16PosInf;
        f = bits_to_float(u + 1u);
    }
    return pack_bf16_ru_f32(f);
}

STRATA_E12_HD float unpack_bf16(uint16_t b) {
    return bits_to_float(static_cast<uint32_t>(b) << 16);
}

STRATA_E12_HD uint32_t pack_meta(uint16_t scale_f16, uint16_t r_eff_bf16) {
    return static_cast<uint32_t>(scale_f16) | (static_cast<uint32_t>(r_eff_bf16) << 16);
}

STRATA_E12_HD uint16_t meta_scale_f16(uint32_t meta) {
    return static_cast<uint16_t>(meta & 0xffffu);
}

STRATA_E12_HD uint16_t meta_reff_bf16(uint32_t meta) {
    return static_cast<uint16_t>(meta >> 16);
}

STRATA_E12_HD uint32_t pack_bounds_bf16(uint16_t lo_bf16, uint16_t hi_bf16) {
    return static_cast<uint32_t>(lo_bf16) | (static_cast<uint32_t>(hi_bf16) << 16);
}

STRATA_E12_HD uint16_t bounds_lo_bf16(uint32_t bounds) {
    return static_cast<uint16_t>(bounds & 0xffffu);
}

STRATA_E12_HD uint16_t bounds_hi_bf16(uint32_t bounds) {
    return static_cast<uint16_t>(bounds >> 16);
}

// Monotonic 1,024-bin mapping for finite non-negative floats x >= 0.
// Exact enclosure invariant: hist_bin_floor(hist_bin_of(x)) <= x <= hist_bin_ceil(hist_bin_of(x)).
STRATA_E12_HD int hist_bin_of(float x) {
    if (x <= 0.0f) return 0;
    const uint32_t k = float_to_bits(x) >> kHistShift;
    if (k <= kHistKeyBase) return 0;
    if (k >= kHistKeyMax) return kHistBins - 1;
    return static_cast<int>(k - kHistKeyBase);
}

STRATA_E12_HD float hist_bin_floor(int b) {
    if (b <= 0) return 0.0f;
    if (b >= kHistBins) b = kHistBins - 1;
    return bits_to_float((kHistKeyBase + static_cast<uint32_t>(b)) << kHistShift);
}

STRATA_E12_HD float hist_bin_ceil(int b) {
    if (b < 0) b = 0;
    if (b >= kHistBins - 1) return bits_to_float(0x7f7fffffu);  // FLT_MAX
    return bits_to_float(((kHistKeyBase + static_cast<uint32_t>(b)) << kHistShift) |
                         ((1u << kHistShift) - 1u));
}

STRATA_E12_HD float next_up_f32(float f) {
    if (!is_finite_f32(f)) return f;
    if (f == 0.0f) return bits_to_float(0x00000001u);
    const uint32_t u = float_to_bits(f);
    return bits_to_float(f > 0.0f ? (u + 1u) : (u - 1u));
}

STRATA_E12_HD float next_down_f32(float f) {
    if (!is_finite_f32(f)) return f;
    if (f == 0.0f) return bits_to_float(0x80000001u);
    const uint32_t u = float_to_bits(f);
    return bits_to_float(f < 0.0f ? (u + 1u) : (u - 1u));
}

// Directed-rounding float arithmetic: exact hardware instructions on CUDA device,
// exact Dekker/Knuth TwoSum + IEEE-754 bit step on host CPU (immune to compiler rounding assumptions).
STRATA_E12_HD float double_plus_err_to_float_ru(double sum, double err) {
    if (!is_finite_f64(sum)) return static_cast<float>(sum);
    float f = static_cast<float>(sum);
    if (!is_finite_f32(f)) return f;
    const double fd = static_cast<double>(f);
    if (fd < sum || (fd == sum && err > 0.0)) f = next_up_f32(f);
    return f;
}

STRATA_E12_HD float double_plus_err_to_float_rd(double sum, double err) {
    if (!is_finite_f64(sum)) return static_cast<float>(sum);
    float f = static_cast<float>(sum);
    if (!is_finite_f32(f)) return f;
    const double fd = static_cast<double>(f);
    if (fd > sum || (fd == sum && err < 0.0)) f = next_down_f32(f);
    return f;
}

STRATA_E12_HD float fadd_ru(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    return __fadd_ru(a, b);
#else
    if (!is_finite_f32(a) || !is_finite_f32(b)) return a + b;
    const double da = static_cast<double>(a);
    const double db = static_cast<double>(b);
    const double sum = da + db;
    const double bv = sum - da;
    const double err = (da - (sum - bv)) + (db - bv);
    return double_plus_err_to_float_ru(sum, err);
#endif
}

STRATA_E12_HD float fadd_rd(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    return __fadd_rd(a, b);
#else
    if (!is_finite_f32(a) || !is_finite_f32(b)) return a + b;
    const double da = static_cast<double>(a);
    const double db = static_cast<double>(b);
    const double sum = da + db;
    const double bv = sum - da;
    const double err = (da - (sum - bv)) + (db - bv);
    return double_plus_err_to_float_rd(sum, err);
#endif
}

STRATA_E12_HD float fsub_rd(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    return __fsub_rd(a, b);
#else
    if (!is_finite_f32(a) || !is_finite_f32(b)) return a - b;
    const double da = static_cast<double>(a);
    const double db = -static_cast<double>(b);
    const double sum = da + db;
    const double bv = sum - da;
    const double err = (da - (sum - bv)) + (db - bv);
    return double_plus_err_to_float_rd(sum, err);
#endif
}

STRATA_E12_HD float fmul_ru(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    return __fmul_ru(a, b);
#else
    if (!is_finite_f32(a) || !is_finite_f32(b)) return a * b;
    const double prod = static_cast<double>(a) * static_cast<double>(b);
    return double_plus_err_to_float_ru(prod, 0.0);
#endif
}

STRATA_E12_HD float fma_ru(float a, float b, float c) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    return __fmaf_ru(a, b, c);
#else
    if (!is_finite_f32(a) || !is_finite_f32(b) || !is_finite_f32(c)) return a * b + c;
    // Product of two binary32 floats has <= 48 mantissa bits, hence exact in binary64.
    const double prod = static_cast<double>(a) * static_cast<double>(b);
    const double dc = static_cast<double>(c);
    const double sum = prod + dc;
    const double bv = sum - prod;
    const double err = (prod - (sum - bv)) + (dc - bv);
    return double_plus_err_to_float_ru(sum, err);
#endif
}

STRATA_E12_HD float fsqrt_ru(float a) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    return __fsqrt_ru(a);
#else
    if (!is_finite_f32(a) || a <= 0.0f) return std::sqrt(a);
    const double r = std::sqrt(static_cast<double>(a));
    float f = static_cast<float>(r);
    if (!is_finite_f32(f)) return f;
    // Exact check: f*f <= a iff f <= sqrt(a), since f*f is exact in binary64.
    if (static_cast<double>(f) * static_cast<double>(f) < static_cast<double>(a)) f = next_up_f32(f);
    return f;
#endif
}

// ---- Scratch & VRAM layout math (single source of truth for device & tests) ----

inline constexpr uint64_t align_up_256(uint64_t x) {
    return (x + 255ull) & ~255ull;
}

inline constexpr uint64_t e12_shadow_codes_bytes(int64_t pooled_rows, int mode) {
    return pooled_rows > 0 ? static_cast<uint64_t>(pooled_rows) * static_cast<uint64_t>(e12_decode_shadow_row_bytes(mode))
                           : 0ull;
}

inline constexpr uint64_t e12_q8_codes_bytes(int64_t pooled_rows) {
    return e12_shadow_codes_bytes(pooled_rows, kE12ModeInt8);
}

inline constexpr uint64_t e12_q8_meta_bytes(int64_t pooled_rows) {
    return pooled_rows > 0 ? static_cast<uint64_t>(pooled_rows) * sizeof(uint32_t) : 0ull;
}

inline constexpr int64_t e12_vram_delta_bytes(int64_t pooled_rows, int mode, bool host_fp32) {
    if (mode == kE12ModeOff || pooled_rows <= 0) return 0;
    const int64_t row_b = static_cast<int64_t>(e12_decode_shadow_row_bytes(mode)) + static_cast<int64_t>(sizeof(uint32_t));
    const int64_t shadow = pooled_rows * row_b;
    const int64_t fp32 = pooled_rows * static_cast<int64_t>(kIdxDim * static_cast<int>(sizeof(float)));
    return host_fp32 ? (shadow - fp32) : shadow;
}

inline constexpr int64_t e12_vram_delta_bytes(int64_t pooled_rows, bool e12_on, bool host_fp32) {
    return e12_vram_delta_bytes(pooled_rows, e12_on ? kE12ModeInt8 : kE12ModeOff, host_fp32);
}

struct alignas(16) E12QueryHist {
    int32_t hist_lo[kHistBins];
    int32_t hist_hi[kHistBins];
    int32_t fail;
    int32_t pad[3];
};
static_assert(sizeof(E12QueryHist) == (2 * kHistBins + 4) * sizeof(int32_t), "E12QueryHist 16B packed");

struct E12ScratchLayout {
    uint64_t off_bounds = 0;
    uint64_t off_qmode = 0;
    uint64_t off_qhist = 0;
    uint64_t total_bytes = 0;
};

inline constexpr E12ScratchLayout e12_scratch_layout(int64_t nq_cap, int64_t max_blocks) {
    E12ScratchLayout l{};
    if (nq_cap <= 0 || max_blocks <= 0) return l;
    uint64_t cur = 0;
    l.off_bounds = cur;
    cur = align_up_256(cur + static_cast<uint64_t>(nq_cap) * static_cast<uint64_t>(max_blocks) * sizeof(uint32_t));
    l.off_qmode = cur;
    cur = align_up_256(cur + static_cast<uint64_t>(nq_cap) * sizeof(int32_t));
    l.off_qhist = cur;
    cur = align_up_256(cur + static_cast<uint64_t>(nq_cap) * sizeof(E12QueryHist));
    l.total_bytes = cur;
    return l;
}

inline constexpr uint64_t e12_decode_scratch_bytes(int64_t nq_cap, int64_t max_blocks) {
    return e12_scratch_layout(nq_cap, max_blocks).total_bytes;
}

struct E12ScratchView {
    uint32_t* bounds_bf16 = nullptr;
    int32_t* q_mode = nullptr;
    E12QueryHist* qhist = nullptr;
};

inline E12ScratchView e12_scratch_view(void* base, int64_t nq_cap, int64_t max_blocks) {
    E12ScratchView v{};
    if (base == nullptr || nq_cap <= 0 || max_blocks <= 0) return v;
    const E12ScratchLayout l = e12_scratch_layout(nq_cap, max_blocks);
    auto* p = static_cast<uint8_t*>(base);
    v.bounds_bf16 = reinterpret_cast<uint32_t*>(p + l.off_bounds);
    v.q_mode = reinterpret_cast<int32_t*>(p + l.off_qmode);
    v.qhist = reinterpret_cast<E12QueryHist*>(p + l.off_qhist);
    return v;
}

// ---- Host reference helpers matching device quantization & scoring math ----

inline uint32_t quantize_row_host(const float* k, int8_t* q8_out) {
    bool bad = false;
    uint32_t amax_bits = 0u;
    for (int d = 0; d < kIdxDim; ++d) {
        const float v = k[d];
        if (!is_finite_f32(v)) {
            bad = true;
        } else {
            const uint32_t abits = float_to_bits(v) & 0x7fffffffu;
            if (abits > amax_bits) amax_bits = abits;
        }
    }
    if (bad || amax_bits > float_to_bits(kMaxAbsKey)) {
        for (int d = 0; d < kIdxDim; ++d) q8_out[d] = 0;
        return kMetaFailClosed;
    }
    if (amax_bits == 0u) {
        for (int d = 0; d < kIdxDim; ++d) q8_out[d] = 0;
        return 0u;
    }
    if (amax_bits < 0x00800000u) {
        for (int d = 0; d < kIdxDim; ++d) q8_out[d] = 0;
        return kMetaFailClosed;
    }
    const float amax = bits_to_float(amax_bits);
    const uint16_t sf16 = pack_f16_rn(amax / 127.0f);
    if (sf16 < 0x0400u || sf16 >= 0x7c00u) {
        for (int d = 0; d < kIdxDim; ++d) q8_out[d] = 0;
        return kMetaFailClosed;
    }
    const float scale = unpack_f16(sf16);
    const float inv_scale = 1.0f / scale;
    double sum_res2 = 0.0, sum_k2 = 0.0, sum_kdeq2 = 0.0;
    for (int d = 0; d < kIdxDim; ++d) {
        const float scaled = k[d] * inv_scale;
        int qi = static_cast<int>(std::nearbyintf(scaled));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q8_out[d] = static_cast<int8_t>(qi);
        const double kd = static_cast<double>(k[d]);
        const double kdeq = static_cast<double>(scale) * static_cast<double>(qi);
        const double diff = kd - kdeq;
        sum_res2 += diff * diff;
        sum_k2 += kd * kd;
        sum_kdeq2 += kdeq * kdeq;
    }
    const double r_eff = (std::sqrt(sum_res2) + kGammaFp32 * (std::sqrt(sum_k2) + std::sqrt(sum_kdeq2))) * (1.0 + 1e-12);
    const uint16_t reff_bf16 = pack_bf16_ru(r_eff);
    return pack_meta(sf16, reff_bf16);
}

inline uint32_t quantize_row_fp16_host(const float* k, uint16_t* f16_out) {
    bool bad = false;
    double sum_res2 = 0.0, sum_k2 = 0.0, sum_kdeq2 = 0.0;
    for (int d = 0; d < kIdxDim; ++d) {
        const float v = k[d];
        const uint32_t abits = float_to_bits(v) & 0x7fffffffu;
        if (!is_finite_f32(v) || (abits != 0u && abits < 0x00800000u)) {
            bad = true;
            f16_out[d] = 0u;
            continue;
        }
        const uint16_t h16 = pack_f16_rn(v);
        if ((h16 & 0x7c00u) == 0x7c00u) {
            bad = true;
            f16_out[d] = 0u;
            continue;
        }
        f16_out[d] = h16;
        const double kd = static_cast<double>(v);
        const double kdeq = static_cast<double>(unpack_f16(h16));
        const double diff = kd - kdeq;
        sum_res2 += diff * diff;
        sum_k2 += kd * kd;
        sum_kdeq2 += kdeq * kdeq;
    }
    if (bad) {
        for (int d = 0; d < kIdxDim; ++d) f16_out[d] = 0u;
        return kMetaFailClosed;
    }
    if (sum_k2 == 0.0) return 0u;
    const double r_eff = (std::sqrt(sum_res2) + kGammaFp32 * (std::sqrt(sum_k2) + std::sqrt(sum_kdeq2))) * (1.0 + 1e-12);
    return pack_meta(0u, pack_bf16_ru(r_eff));
}

// Pure FP32 directed-rounding per-head query L2 norm upper bounds matching device pass1 (zero FP64).
inline bool q_head_norms_host(const float* q_idx, float max_safe_norm, float (&qh_out)[kIdxHeads]) {
    bool ok = true;
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_idx + h * kIdxDim;
        float lane_sq[32];
        bool bad = false;
        for (int lane = 0; lane < 32; ++lane) {
            const int o = lane * 4;
            const float x0 = qh[o + 0], x1 = qh[o + 1], x2 = qh[o + 2], x3 = qh[o + 3];
            if (!is_finite_f32(x0) || !is_finite_f32(x1) || !is_finite_f32(x2) || !is_finite_f32(x3)) {
                bad = true;
                lane_sq[lane] = 0.0f;
            } else {
                float sq = fmul_ru(x0, x0);
                sq = fma_ru(x1, x1, sq);
                sq = fma_ru(x2, x2, sq);
                sq = fma_ru(x3, x3, sq);
                lane_sq[lane] = sq;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float next[32];
            for (int lane = 0; lane < 32; ++lane) next[lane] = fadd_ru(lane_sq[lane], lane_sq[lane ^ off]);
            for (int lane = 0; lane < 32; ++lane) lane_sq[lane] = next[lane];
        }
        const float n = bad ? bits_to_float(0x7f800000u) : fsqrt_ru(lane_sq[0]);
        qh_out[h] = n;
        if (bad || !is_finite_f32(n) || !(n <= max_safe_norm)) ok = false;
    }
    return ok;
}

// Exact host model of stock block_scores_multi_body FP32 4-term lane + xor-16..1 butterfly.
inline float exact_fp32_score_host(const float* k, const float* q_idx) {
    float score = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_idx + h * kIdxDim;
        float lane_sum[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int o = lane * 4;
            lane_sum[lane] = k[o + 0] * qh[o + 0] + k[o + 1] * qh[o + 1] +
                             k[o + 2] * qh[o + 2] + k[o + 3] * qh[o + 3];
        }
        for (int off = 16; off > 0; off >>= 1) {
            float next[32];
            for (int lane = 0; lane < 32; ++lane) next[lane] = lane_sum[lane] + lane_sum[lane ^ off];
            for (int lane = 0; lane < 32; ++lane) lane_sum[lane] = next[lane];
        }
        const float d = lane_sum[0];
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

// ReLU-head-selective asymmetric bounds from 4 head dot products + per-head norm upper bounds.
STRATA_E12_HD bool compute_relu_bounds(const float (&dots)[kIdxHeads], const float (&qhn)[kIdxHeads],
                                       float r_eff, uint16_t reff_bf16, float k_scale, bool is_fp16,
                                       bool q_ok, float& s1_out, uint32_t& bounds_out) {
    bool fin = q_ok && (reff_bf16 != kBf16PosInf);
    float s1 = 0.0f;
    float lo_h[kIdxHeads];
    float hi_h[kIdxHeads];
    for (int h = 0; h < kIdxHeads; ++h) {
        const float d = dots[h];
        if (!is_finite_f32(d)) fin = false;
        if (!is_fp16) {
            const float qk = qhn[h] * k_scale;
            if (!is_finite_f32(qk) || !(qk <= kMaxSafeQNormScale)) fin = false;
        }
        s1 += d > 0.0f ? d : 0.0f;
        const float eh = fma_ru(qhn[h], r_eff, kEpsTinyFloor);
        if (!is_finite_f32(eh)) fin = false;
        float lh = fsub_rd(d, eh);
        float hh = fadd_ru(d, eh);
        if (lh < 0.0f) lh = 0.0f;
        if (hh < 0.0f) hh = 0.0f;
        lo_h[h] = lh;
        hi_h[h] = hh;
    }
    const float lo = fadd_rd(fadd_rd(fadd_rd(lo_h[0], lo_h[1]), lo_h[2]), lo_h[3]);
    const float hi = fadd_ru(fadd_ru(fadd_ru(hi_h[0], hi_h[1]), hi_h[2]), hi_h[3]);
    s1_out = s1;
    if (!fin || !is_finite_f32(s1) || !is_finite_f32(lo) || !is_finite_f32(hi)) {
        bounds_out = kBoundsFailClosed;
        return false;
    }
    const uint16_t lo16 = pack_bf16_rd_nonneg(lo);
    const uint16_t hi16 = pack_bf16_ru_f32(hi);
    if (lo16 == kBf16PosInf || hi16 == kBf16PosInf) {
        bounds_out = kBoundsFailClosed;
        return false;
    }
    bounds_out = pack_bounds_bf16(lo16, hi16);
    return true;
}

inline bool pass1_score_and_bounds_int8_host(const int8_t* q8, uint32_t meta, const float* q_idx,
                                             const float (&qhn)[kIdxHeads], bool q_ok,
                                             float& s1_out, uint32_t& bounds_out) {
    const float k_scale = unpack_f16(meta_scale_f16(meta));
    const uint16_t reff_bf16 = meta_reff_bf16(meta);
    const float r_eff = unpack_bf16(reff_bf16);
    float dots[kIdxHeads];
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_idx + h * kIdxDim;
        float lane_sum[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int o = lane * 4;
            lane_sum[lane] = static_cast<float>(q8[o + 0]) * qh[o + 0] +
                             static_cast<float>(q8[o + 1]) * qh[o + 1] +
                             static_cast<float>(q8[o + 2]) * qh[o + 2] +
                             static_cast<float>(q8[o + 3]) * qh[o + 3];
        }
        for (int off = 16; off > 0; off >>= 1) {
            float next[32];
            for (int lane = 0; lane < 32; ++lane) next[lane] = lane_sum[lane] + lane_sum[lane ^ off];
            for (int lane = 0; lane < 32; ++lane) lane_sum[lane] = next[lane];
        }
        dots[h] = lane_sum[0] * k_scale;
    }
    return compute_relu_bounds(dots, qhn, r_eff, reff_bf16, k_scale, false, q_ok, s1_out, bounds_out);
}

inline bool pass1_score_and_bounds_fp16_host(const uint16_t* f16, uint32_t meta, const float* q_idx,
                                             const float (&qhn)[kIdxHeads], bool q_ok,
                                             float& s1_out, uint32_t& bounds_out) {
    const uint16_t reff_bf16 = meta_reff_bf16(meta);
    const float r_eff = unpack_bf16(reff_bf16);
    float dots[kIdxHeads];
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_idx + h * kIdxDim;
        float lane_sum[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int o = lane * 4;
            lane_sum[lane] = unpack_f16(f16[o + 0]) * qh[o + 0] +
                             unpack_f16(f16[o + 1]) * qh[o + 1] +
                             unpack_f16(f16[o + 2]) * qh[o + 2] +
                             unpack_f16(f16[o + 3]) * qh[o + 3];
        }
        for (int off = 16; off > 0; off >>= 1) {
            float next[32];
            for (int lane = 0; lane < 32; ++lane) next[lane] = lane_sum[lane] + lane_sum[lane ^ off];
            for (int lane = 0; lane < 32; ++lane) lane_sum[lane] = next[lane];
        }
        dots[h] = lane_sum[0];
    }
    return compute_relu_bounds(dots, qhn, r_eff, reff_bf16, 1.0f, true, q_ok, s1_out, bounds_out);
}

// Host model of the parallel 1,024-bin descending scan in e12_decode_band_rescore_kernel.
inline bool histogram_band_host(const int32_t (&hist_lo)[kHistBins], const int32_t (&hist_hi)[kHistBins],
                                int width, float& t_lo_out, float& t_hi_out) {
    int c = 0, b_lo = -1;
    for (int b = kHistBins - 1; b >= 0; --b) {
        c += hist_lo[b];
        if (c >= width) { b_lo = b; break; }
    }
    c = 0;
    int b_hi = -1;
    for (int b = kHistBins - 1; b >= 0; --b) {
        c += hist_hi[b];
        if (c >= width) { b_hi = b; break; }
    }
    if (b_lo < 0 || b_hi < 0) return false;
    t_lo_out = hist_bin_floor(b_lo);
    t_hi_out = hist_bin_ceil(b_hi);
    return t_lo_out <= t_hi_out;
}

enum class BlockClass : uint8_t {
    kDefiniteOut = 0,
    kAmbiguous = 1,
    kDefiniteIn = 2,
    kFailClosed = 3,
};

inline BlockClass classify_bounds_host(uint32_t bounds, float t_lo, float t_hi) {
    const uint16_t lo16 = bounds_lo_bf16(bounds);
    const uint16_t hi16 = bounds_hi_bf16(bounds);
    if (lo16 == kBf16PosInf || hi16 == kBf16PosInf) return BlockClass::kFailClosed;
    const float lo = unpack_bf16(lo16);
    const float hi = unpack_bf16(hi16);
    if (lo > t_hi) return BlockClass::kDefiniteIn;
    if (hi < t_lo) return BlockClass::kDefiniteOut;
    return BlockClass::kAmbiguous;
}

}  // namespace strata::kernels::e12_decode

#undef STRATA_E12_HD
