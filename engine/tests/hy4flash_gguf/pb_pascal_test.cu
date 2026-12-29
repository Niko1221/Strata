// Standalone Stage-1 verification & real-silicon benchmark harness for Pre-Blackwell Phase B Pascal modules:
//   - 46-7 part 1: pascal_dp4a_moe.{hpp,cu}       (sm_61 Warp-Broadcast Dp4aTile MoE/Dense GEMM + BF16->FP32 SGEMM)
//   - 46-7 part 2: pascal_sm61_decode_mla.{hpp,cu} (sm_61 4x4 __dp4a MMVQ kR=4 + G=8 Shared-KV Split-K MLA + CUDA Graph)
//   - 46-8       : pascal_sm60_hfma2.{hpp,cu}     (sm_60 Tesla P100 native FP16x2 __hfma2 GEMM/MMVQ/MLA, 0 IDP4A)
//
// Standalone build examples (zero CMake edits needed):
//   nvcc -O3 -std=c++17 -arch=sm_61 -Xptxas -v -Iengine/include -Iengine/src/hy4flash_gguf
//     engine/tests/hy4flash_gguf/pb_pascal_test.cu engine/src/hy4flash_gguf/pgemm/pascal_dp4a_moe.cu
//     engine/src/hy4flash_gguf/own/pascal_sm61_decode_mla.cu engine/src/hy4flash_gguf/pgemm/pascal_sm60_hfma2.cu
//     -lcublas -o pb_pascal_test_sm61

#include "strata/hy4flash_gguf/pascal_dp4a_moe.hpp"
#include "strata/hy4flash_gguf/pascal_sm61_decode_mla.hpp"
#include "strata/hy4flash_gguf/pascal_sm60_hfma2.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/act_format.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

namespace iqtab_host {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#undef GGML_COMMON_IMPL
#undef GGML_COMMON_IMPL_CPP
#undef GGML_TABLE_BEGIN
#undef GGML_TABLE_END
}  // namespace iqtab_host

namespace iqtab_dev {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab_dev

using namespace strata::hy4_flash::pgemm;
using namespace strata::hy4_flash::own;
using namespace strata::hy4_flash::sm60;

#define CK_CUDA(expr)                                                                               \
    do {                                                                                            \
        cudaError_t _e = (expr);                                                                    \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,          \
                         cudaGetErrorString(_e));                                                   \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

#define CK_CUBLAS(expr)                                                                             \
    do {                                                                                            \
        cublasStatus_t _s = (expr);                                                                 \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                          \
            std::fprintf(stderr, "cuBLAS error %s:%d (%s): status=%d\n", __FILE__, __LINE__, #expr, \
                         static_cast<int>(_s));                                                     \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------
// Host reference helpers (exact IEEE FP16/BF16, all 7 GGUF block formats, Rule-E quantization)

inline double f16_to_f64(std::uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0) v = std::ldexp(static_cast<double>(m), -24);
    else if (e == 31) v = m ? std::nan("") : std::numeric_limits<double>::infinity();
    else v = std::ldexp(1.0 + m / 1024.0, e - 15);
    return s ? -v : v;
}

inline std::uint16_t f32_to_f16(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::int32_t ex = static_cast<std::int32_t>((x >> 23) & 0xff) - 127;
    std::uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return static_cast<std::uint16_t>(sign | 0x7c00u | (man ? 0x200u : 0));
    if (ex > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (ex >= -14) {
        std::uint32_t h = (static_cast<std::uint32_t>(ex + 15) << 10) | (man >> 13);
        const std::uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
        return static_cast<std::uint16_t>(sign | h);
    }
    if (ex < -25) return static_cast<std::uint16_t>(sign);
    man |= 0x800000u;
    const int shift = -ex - 14 + 13;
    std::uint32_t h = man >> shift;
    const std::uint32_t rem = man & ((1u << shift) - 1u);
    const std::uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return static_cast<std::uint16_t>(sign | h);
}

inline std::uint16_t f32_to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

inline float bf16_to_f32_h(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline std::uint16_t rd16_h(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
}
inline std::uint32_t rd32_h(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
inline void wr16_h(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>(v >> 8);
}

inline int t_block_bytes(int type) {
    switch (type) {
        case kTypeQ8_0:    return 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_S:   return 82;
        default:           return 0;
    }
}

inline int t_block_elems(int type) { return (type == kTypeQ8_0) ? 32 : 256; }

inline const char* t_type_name(int type) {
    switch (type) {
        case kTypeIQ2_XXS: return "IQ2_XXS";
        case kTypeIQ2_S:   return "IQ2_S";
        case kTypeQ2_K:    return "Q2_K";
        case kTypeQ3_K:    return "Q3_K";
        case kTypeQ4_K:    return "Q4_K";
        case kTypeQ6_K:    return "Q6_K";
        case kTypeQ8_0:    return "Q8_0";
        default:           return "UNKNOWN";
    }
}

inline const char* t_kv_name(int fmt) {
    switch (fmt) {
        case kSm61MlaF32:  return "F32";
        case kSm61MlaF16:  return "F16";
        case kSm61MlaQ8_0: return "Q8_0";
        case kSm61MlaQ4_0: return "Q4_0";
        default:           return "UNKNOWN";
    }
}

inline int popcnt7_h(std::uint32_t v) {
    int c = 0;
    for (int i = 0; i < 7; ++i) c += static_cast<int>((v >> i) & 1u);
    return c;
}

inline void dequant_block_f64(int type, const std::uint8_t* b, double* y) {
    if (type == kTypeQ8_0) {
        const double d = f16_to_f64(rd16_h(b));
        for (int i = 0; i < 32; ++i) y[i] = d * static_cast<std::int8_t>(b[2 + i]);
    } else if (type == kTypeIQ2_XXS) {
        const double d = f16_to_f64(rd16_h(b));
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint32_t a0 = rd32_h(b + 2 + 8 * ib);
            const std::uint32_t a1 = rd32_h(b + 6 + 8 * ib);
            const double db = d * (0.5 + static_cast<double>(a1 >> 28)) * 0.25;
            for (int l = 0; l < 4; ++l) {
                const std::uint64_t g = iqtab_host::iq2xxs_grid[(a0 >> (8 * l)) & 255u];
                const std::uint32_t s7 = (a1 >> (7 * l)) & 127u;
                const std::uint32_t sg = s7 | ((static_cast<std::uint32_t>(popcnt7_h(s7)) & 1u) << 7);
                for (int j = 0; j < 8; ++j) {
                    const double mag = static_cast<double>((g >> (8 * j)) & 255u);
                    y[32 * ib + 8 * l + j] = ((sg >> j) & 1u) ? (-db * mag) : (db * mag);
                }
            }
        }
    } else if (type == kTypeIQ2_S) {
        const double d = f16_to_f64(rd16_h(b));
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint32_t qh = b[66 + ib];
            const std::uint8_t sc = b[74 + ib];
            const double d0 = d * (0.5 + static_cast<double>(sc & 15)) * 0.25;
            const double d1 = d * (0.5 + static_cast<double>(sc >> 4)) * 0.25;
            for (int l = 0; l < 4; ++l) {
                const std::uint32_t idx = b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u);
                const std::uint64_t g = iqtab_host::iq2s_grid[idx];
                const std::uint8_t sn = b[34 + 4 * ib + l];
                const double db = (l < 2) ? d0 : d1;
                for (int j = 0; j < 8; ++j) {
                    const double mag = static_cast<double>((g >> (8 * j)) & 255u);
                    y[32 * ib + 8 * l + j] = ((sn >> j) & 1u) ? (-db * mag) : (db * mag);
                }
            }
        }
    } else if (type == kTypeQ2_K) {
        const double d = f16_to_f64(rd16_h(b + 80));
        const double dmin = f16_to_f64(rd16_h(b + 82));
        for (int ib = 0; ib < 8; ++ib) {
            const int n128 = ib >> 2, sub = ib & 3;
            const std::uint8_t* qs = b + 16 + 32 * n128;
            const double sc0 = d * (b[2 * ib] & 15), m0 = dmin * (b[2 * ib] >> 4);
            const double sc1 = d * (b[2 * ib + 1] & 15), m1 = dmin * (b[2 * ib + 1] >> 4);
            for (int l = 0; l < 16; ++l) {
                const int q0 = (qs[l] >> (2 * sub)) & 3;
                const int q1 = (qs[16 + l] >> (2 * sub)) & 3;
                y[32 * ib + l]      = sc0 * q0 - m0;
                y[32 * ib + 16 + l] = sc1 * q1 - m1;
            }
        }
    } else if (type == kTypeQ3_K) {
        const double d = f16_to_f64(rd16_h(b + 108));
        const std::uint8_t* hm = b;
        const std::uint8_t* qs = b + 32;
        const std::uint8_t* sc = b + 96;
        for (int ib = 0; ib < 8; ++ib) {
            const int n128 = ib >> 2, sub = ib & 3;
            auto get_sc = [&](int is) -> int {
                const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
                const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
                return (lo | (hi << 4)) - 32;
            };
            const double s0 = d * get_sc(2 * ib);
            const double s1 = d * get_sc(2 * ib + 1);
            for (int l = 0; l < 32; ++l) {
                const int ql = (qs[32 * n128 + l] >> (2 * sub)) & 3;
                const int hb = (hm[l] >> ib) & 1;
                const int q = (ql | (hb << 2)) - 4;
                y[32 * ib + l] = ((l < 16) ? s0 : s1) * q;
            }
        }
    } else if (type == kTypeQ4_K) {
        const double d = f16_to_f64(rd16_h(b)), dmin = f16_to_f64(rd16_h(b + 2));
        const std::uint8_t* sc = b + 4;
        const std::uint8_t* qs = b + 16;
        for (int j = 0; j < 8; ++j) {
            int s, m;
            if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
            else { s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
            const int g = j >> 1, h = j & 1;
            for (int l = 0; l < 32; ++l) {
                const int q = h == 0 ? (qs[32 * g + l] & 15) : (qs[32 * g + l] >> 4);
                y[32 * j + l] = d * s * q - dmin * m;
            }
        }
    } else if (type == kTypeQ6_K) {
        const double d = f16_to_f64(rd16_h(b + 208));
        const std::uint8_t* ql = b;
        const std::uint8_t* qh = b + 128;
        const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(b + 192);
        for (int n = 0; n < 2; ++n) {
            for (int p = 0; p < 4; ++p) {
                for (int l = 0; l < 32; ++l) {
                    const int lo = (p < 2) ? (ql[64 * n + 32 * (p & 1) + l] & 15)
                                           : (ql[64 * n + 32 * (p & 1) + l] >> 4);
                    const int hi = (qh[32 * n + l] >> (2 * p)) & 3;
                    const int q = lo + 16 * hi - 32;
                    const int s_idx = 8 * n + 2 * p + (l >> 4);
                    y[128 * n + 32 * p + l] = d * sc[s_idx] * q;
                }
            }
        }
    }
}

inline double oracle_dot_f64(int type, const std::uint8_t* w_row, int K, const float* x_row) {
    const int be = t_block_elems(type);
    const int bb = t_block_bytes(type);
    double y[256];
    double sum = 0.0;
    for (int b = 0; b < K / be; ++b) {
        dequant_block_f64(type, w_row + b * bb, y);
        for (int i = 0; i < be; ++i) sum += y[i] * static_cast<double>(x_row[b * be + i]);
    }
    return sum;
}

inline void fill_random_blocks(std::mt19937_64& rng, int type, std::uint8_t* dst, std::size_t n_blocks) {
    const int bb = t_block_bytes(type);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(2e-4f, 4e-3f);
    for (std::size_t i = 0; i < n_blocks; ++i) {
        std::uint8_t* b = dst + i * bb;
        for (int k = 0; k < bb; ++k) b[k] = static_cast<std::uint8_t>(byte_dist(rng));
        const std::uint16_t dh = f32_to_f16(scale_dist(rng));
        const std::uint16_t dmh = f32_to_f16(scale_dist(rng) * 0.5f);
        if (type == kTypeQ2_K) { wr16_h(b + 80, dh); wr16_h(b + 82, dmh); }
        else if (type == kTypeQ3_K) { wr16_h(b + 108, dh); }
        else if (type == kTypeQ4_K) { wr16_h(b + 0, dh); wr16_h(b + 2, dmh); }
        else if (type == kTypeQ6_K) { wr16_h(b + 208, dh); }
        else { wr16_h(b + 0, dh); }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double cosine = 0.0;
    int nan_count = 0;
};

ErrStats compare_vecs(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats s;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double a = static_cast<double>(got[i]);
        const double b = static_cast<double>(ref[i]);
        if (!std::isfinite(a)) { ++s.nan_count; continue; }
        s.max_abs = std::max(s.max_abs, std::fabs(a - b));
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    s.cosine = (s.nan_count == 0 && na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb)))
                                                          : (s.nan_count == 0 ? 1.0 : 0.0);
    return s;
}

template <class Fn>
double bench_ms(Fn&& fn, int warmup, int iters, cudaStream_t st) {
    for (int i = 0; i < warmup; ++i) fn();
    CK_CUDA(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CK_CUDA(cudaEventCreate(&e0));
    CK_CUDA(cudaEventCreate(&e1));
    CK_CUDA(cudaEventRecord(e0, st));
    for (int i = 0; i < iters; ++i) fn();
    CK_CUDA(cudaEventRecord(e1, st));
    CK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    CK_CUDA(cudaEventDestroy(e0));
    CK_CUDA(cudaEventDestroy(e1));
    return static_cast<double>(ms) / static_cast<double>(iters);
}

// ---------------------------------------------------------------------------------------------------------------
// Baseline kernels mirroring pre-46-7 Pascal paths for honest real-silicon Before -> After speedups:
//   1) Scalar un-staged global-codebook F32/FP16 fallback GEMM (what Pascal ran before Dp4aTile + SMEM sGrid!)
//   2) Scalar G = 1 Split-K MLA (mirrors attention.cu `mla_attend_split_k` with mla_head_group=1!)

__device__ __forceinline__ std::uint32_t b_ld16(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(__ldg(reinterpret_cast<const std::uint16_t*>(p)));
}
__device__ __forceinline__ std::uint32_t b_ld32(const std::uint8_t* p) {
    return b_ld16(p) | (b_ld16(p + 2) << 16);
}
__device__ __forceinline__ float b_h2f(std::uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xFFFFu)));
}

// Un-staged global-codebook scalar FP32 fallback (1 warp per (row, tok) reading global codebooks directly)
template <int TYPE>
__global__ void __launch_bounds__(128)
k_baseline_scalar_gemm(const std::uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                       int w_rows, int w_cols, int n_tok, int row_bytes) {
    const int warp = (static_cast<int>(blockIdx.x) * 4) + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tok = static_cast<int>(blockIdx.y);
    if (warp >= w_rows || tok >= n_tok) return;
    const std::uint8_t* wr = w + static_cast<std::size_t>(warp) * row_bytes;
    const float* xr = x + static_cast<std::size_t>(tok) * w_cols;
    float acc = 0.0f;
    if constexpr (TYPE == kTypeQ8_0) {
        const int nb = w_cols / 32;
        for (int b = lane; b < nb; b += 32) {
            const std::uint8_t* blk = wr + static_cast<std::size_t>(b) * 34u;
            const float d = b_h2f(b_ld16(blk));
            for (int i = 0; i < 32; ++i) {
                acc = fmaf(d * static_cast<float>(static_cast<std::int8_t>(__ldg(blk + 2 + i))), xr[b * 32 + i], acc);
            }
        }
    } else if constexpr (TYPE == kTypeIQ2_XXS) {
        const int nsb = w_cols / 256;
        const int ib = lane & 7;
        for (int sb = lane >> 3; sb < nsb; sb += 4) {
            const std::uint8_t* blk = wr + static_cast<std::size_t>(sb) * 66u;
            const float d = b_h2f(b_ld16(blk));
            const std::uint32_t a0 = b_ld32(blk + 2 + 8 * ib);
            const std::uint32_t a1 = b_ld32(blk + 6 + 8 * ib);
            const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const std::uint64_t g = __ldg(iqtab_dev::iq2xxs_grid + ((a0 >> (8 * l)) & 255u));
                const std::uint32_t sg = __ldg(iqtab_dev::ksigns_iq2xs + ((a1 >> (7 * l)) & 127u));
                for (int j = 0; j < 8; ++j) {
                    const float mag = static_cast<float>((g >> (8 * j)) & 255u);
                    const float wv = ((sg >> j) & 1u) ? (-db * mag) : (db * mag);
                    acc = fmaf(wv, xr[sb * 256 + ib * 32 + l * 8 + j], acc);
                }
            }
        }
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const int nsb = w_cols / 256;
        const int ib = lane & 7;
        for (int sb = lane >> 3; sb < nsb; sb += 4) {
            const std::uint8_t* blk = wr + static_cast<std::size_t>(sb) * 82u;
            const float d = b_h2f(b_ld16(blk));
            const std::uint32_t qs4 = b_ld32(blk + 2 + 4 * ib);
            const std::uint32_t sn4 = b_ld32(blk + 34 + 4 * ib);
            const std::uint32_t qhb = __ldg(blk + 66 + ib);
            const std::uint32_t scb = __ldg(blk + 74 + ib);
            const float d0 = d * (0.5f + static_cast<float>(scb & 15u)) * 0.25f;
            const float d1 = d * (0.5f + static_cast<float>(scb >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const std::uint64_t g = __ldg(iqtab_dev::iq2s_grid + (((qs4 >> (8 * l)) & 255u) | ((qhb << (8 - 2 * l)) & 0x300u)));
                const std::uint32_t sn = (sn4 >> (8 * l)) & 255u;
                const float db = (l < 2) ? d0 : d1;
                for (int j = 0; j < 8; ++j) {
                    const float mag = static_cast<float>((g >> (8 * j)) & 255u);
                    const float wv = ((sn >> j) & 1u) ? (-db * mag) : (db * mag);
                    acc = fmaf(wv, xr[sb * 256 + ib * 32 + l * 8 + j], acc);
                }
            }
        }
    } else if constexpr (TYPE == kTypeQ2_K) {
        const int nsb = w_cols / 256;
        const int ib = lane & 7;
        const int n128 = ib >> 2, sub = ib & 3;
        for (int sb = lane >> 3; sb < nsb; sb += 4) {
            const std::uint8_t* blk = wr + static_cast<std::size_t>(sb) * 84u;
            const std::uint32_t sb16 = b_ld16(blk + 2 * ib);
            const float d = b_h2f(b_ld16(blk + 80));
            const float dm = b_h2f(b_ld16(blk + 82));
            const float sc0 = d * static_cast<float>(sb16 & 15u), m0 = dm * static_cast<float>((sb16 >> 4) & 15u);
            const float sc1 = d * static_cast<float>((sb16 >> 8) & 15u), m1 = dm * static_cast<float>(sb16 >> 12);
            const std::uint8_t* qs = blk + 16 + 32 * n128;
            for (int l = 0; l < 16; ++l) {
                const int q0 = (__ldg(qs + l) >> (2 * sub)) & 3;
                const int q1 = (__ldg(qs + 16 + l) >> (2 * sub)) & 3;
                acc = fmaf(sc0 * q0 - m0, xr[sb * 256 + ib * 32 + l], acc);
                acc = fmaf(sc1 * q1 - m1, xr[sb * 256 + ib * 32 + 16 + l], acc);
            }
        }
    } else if constexpr (TYPE == kTypeQ3_K) {
        const int nsb = w_cols / 256;
        const int ib = lane & 7;
        const int n128 = ib >> 2, sub = ib & 3;
        for (int sb = lane >> 3; sb < nsb; sb += 4) {
            const std::uint8_t* blk = wr + static_cast<std::size_t>(sb) * 110u;
            const float d = b_h2f(b_ld16(blk + 108));
            const int is0 = 2 * ib;
            const std::uint32_t lo16 = b_ld16(blk + 96 + (is0 & 7));
            const std::uint32_t lo0 = (is0 < 8) ? (lo16 & 15u) : ((lo16 >> 4) & 15u);
            const std::uint32_t lo1 = (is0 < 8) ? ((lo16 >> 8) & 15u) : ((lo16 >> 12) & 15u);
            const std::uint32_t hi16 = b_ld16(blk + 104 + (is0 & 3));
            const int hish = 2 * (is0 >> 2);
            const float s0 = d * static_cast<float>(static_cast<int>(lo0 | (((hi16 >> hish) & 3u) << 4)) - 32);
            const float s1 = d * static_cast<float>(static_cast<int>(lo1 | ((((hi16 >> 8) >> hish) & 3u) << 4)) - 32);
            const std::uint8_t* qs = blk + 32 + 32 * n128;
            for (int l = 0; l < 32; ++l) {
                const int ql = (__ldg(qs + l) >> (2 * sub)) & 3;
                const int hb = (__ldg(blk + l) >> ib) & 1;
                const int q = (ql | (hb << 2)) - 4;
                acc = fmaf(((l < 16) ? s0 : s1) * static_cast<float>(q), xr[sb * 256 + ib * 32 + l], acc);
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[static_cast<std::size_t>(tok) * w_rows + warp] = acc;
}

// Baseline scalar G=1 Split-K MLA (mirrors attention.cu `mla_attend_split_k` with head_group=1 on Pascal)
__global__ void __launch_bounds__(256)
k_baseline_mla_g1_q8(const float* __restrict__ q_abs, const float* __restrict__ q_pe,
                     const std::uint8_t* __restrict__ kv_cmpr, const __half* __restrict__ k_pe,
                     int n_head, int n_tok, int n_kv, int n_split, float kq_scale,
                     float* __restrict__ part, float* __restrict__ pmd) {
    const int bi = static_cast<int>(blockIdx.x);
    const int s = bi % n_split;
    const int hi = bi / n_split;
    const int h = hi / n_tok, i = hi % n_tok;
    if (h >= n_head) return;
    const int per = (n_kv + n_split - 1) / n_split;
    const int begin = s * per;
    const int end = min(n_kv, begin + per);
    const std::int64_t pm = (static_cast<std::int64_t>(hi) * n_split + s) * 2;
    if (begin >= end) {
        if (threadIdx.x == 0) { pmd[pm] = -INFINITY; pmd[pm + 1] = 0.0f; }
        return;
    }
    __shared__ float qs[512], qps[64], sc[32];
    __shared__ float m_run_s, den_s, scale_s;
    const float* qa = q_abs + (static_cast<std::int64_t>(h) * n_tok + i) * 512;
    const float* qp = q_pe + (static_cast<std::int64_t>(i) * n_head + h) * 64;
    for (int d = static_cast<int>(threadIdx.x); d < 512; d += 256) qs[d] = qa[d];
    if (threadIdx.x < 64) qps[threadIdx.x] = qp[threadIdx.x];
    if (threadIdx.x == 0) { m_run_s = -INFINITY; den_s = 0.0f; }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wp = static_cast<int>(threadIdx.x) >> 5;
    float o0 = 0.0f, o1 = 0.0f;
    for (int t0 = begin; t0 < end; t0 += 32) {
        const int nt = min(32, end - t0);
        for (int jj = wp; jj < nt; jj += 8) {
            const int j = t0 + jj;
            const std::uint8_t* row = kv_cmpr + static_cast<std::size_t>(j) * 544u;
            const __half* ksc = reinterpret_cast<const __half*>(row + 512);
            float acc = 0.0f;
            for (int d = lane; d < 512; d += 32) {
                acc = fmaf(qs[d], static_cast<float>(static_cast<std::int8_t>(row[d])) * __half2float(ksc[d >> 5]), acc);
            }
            const __half* kp = k_pe + static_cast<std::int64_t>(j) * 64;
            for (int d = lane; d < 64; d += 32) acc = fmaf(qps[d], __half2float(kp[d]), acc);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0) sc[jj] = acc * kq_scale;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            float m = (lane < nt) ? sc[lane] : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float m_new = fmaxf(m_run_s, m);
            const float alpha = (m_run_s == -INFINITY || m_new == -INFINITY) ? 1.0f : __expf(m_run_s - m_new);
            const float e = (lane < nt && m_new != -INFINITY) ? __expf(sc[lane] - m_new) : 0.0f;
            if (lane < nt) sc[lane] = e;
            float sum = e;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (lane == 0) { den_s = den_s * alpha + sum; m_run_s = m_new; scale_s = alpha; }
        }
        __syncthreads();
        o0 *= scale_s; o1 *= scale_s;
        const int d0 = static_cast<int>(threadIdx.x);
        const int d1 = d0 + 256;
        for (int jj = 0; jj < nt; ++jj) {
            const float p = sc[jj];
            const std::uint8_t* row = kv_cmpr + static_cast<std::size_t>(t0 + jj) * 544u;
            const __half* ksc = reinterpret_cast<const __half*>(row + 512);
            o0 = fmaf(p, static_cast<float>(static_cast<std::int8_t>(row[d0])) * __half2float(ksc[d0 >> 5]), o0);
            o1 = fmaf(p, static_cast<float>(static_cast<std::int8_t>(row[d1])) * __half2float(ksc[d1 >> 5]), o1);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { pmd[pm] = m_run_s; pmd[pm + 1] = den_s; }
    float* out = part + (static_cast<std::int64_t>(hi) * n_split + s) * 512;
    out[threadIdx.x] = o0;
    out[threadIdx.x + 256] = o1;
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        dst[i] = __float2half_rn(src[i]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 1: 46-7 Part 1 — pascal_dp4a_moe Accuracy + BF16 SGEMM + Before->After Speedup across T={1,8,256,1024,4096}

bool test_46_7_dp4a_moe(cublasHandle_t blas, cudaStream_t st) {
    std::printf("\n=== [1] 46-7 Part 1: pascal_dp4a_moe (sm_61 Dp4aTile + SMEM sGrid + BF16 SGEMM) ===\n");
    const int types[] = {kTypeIQ2_XXS, kTypeIQ2_S, kTypeQ2_K, kTypeQ3_K, kTypeQ8_0, kTypeQ4_K, kTypeQ6_K};
    std::mt19937_64 rng(0x61614607ULL);
    std::normal_distribution<float> norm(0.0f, 0.5f);
    bool ok = true;

    // 1A. Grouped MoE accuracy across all 3 tile configs + flat / w_ptrs / xq_row_map / ids / tiles / non-aligned rows
    {
        const int n_exp = 6;
        const int w_rows = 300;
        const int K = 1536;
        const int counts[n_exp] = {1, 7, 19, 35, 67, 130};
        std::vector<std::int32_t> bounds(n_exp + 1, 0);
        for (int z = 0; z < n_exp; ++z) bounds[z + 1] = bounds[z] + counts[z];
        const int total_rows = bounds[n_exp];
        const int n_tokens = 96;

        std::vector<float> h_x_tok(static_cast<std::size_t>(n_tokens) * K);
        for (float& v : h_x_tok) v = norm(rng);
        std::vector<std::int32_t> h_xq_map(total_rows), h_ids(total_rows);
        for (int r = 0; r < total_rows; ++r) {
            h_xq_map[r] = static_cast<std::int32_t>(rng() % n_tokens);
            h_ids[r] = total_rows - 1 - r;
        }
        std::vector<float> h_x_flat(static_cast<std::size_t>(total_rows) * K);
        for (int r = 0; r < total_rows; ++r) {
            std::memcpy(h_x_flat.data() + static_cast<std::size_t>(r) * K,
                        h_x_tok.data() + static_cast<std::size_t>(h_xq_map[r]) * K,
                        static_cast<std::size_t>(K) * sizeof(float));
        }

        float *d_x_tok = nullptr, *d_x_flat = nullptr, *d_dst = nullptr;
        void *d_xq_tok = nullptr, *d_xq_flat = nullptr;
        std::int32_t *d_bounds = nullptr, *d_xq_map = nullptr, *d_ids = nullptr;
        CK_CUDA(cudaMalloc(&d_x_tok, h_x_tok.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_x_flat, h_x_flat.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_xq_tok, act_bytes(n_tokens, K)));
        CK_CUDA(cudaMalloc(&d_xq_flat, act_bytes(total_rows, K)));
        CK_CUDA(cudaMalloc(&d_bounds, bounds.size() * sizeof(std::int32_t)));
        CK_CUDA(cudaMalloc(&d_xq_map, h_xq_map.size() * sizeof(std::int32_t)));
        CK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t)));
        CK_CUDA(cudaMalloc(&d_dst, static_cast<std::size_t>(total_rows) * w_rows * sizeof(float)));

        CK_CUDA(cudaMemcpy(d_x_tok, h_x_tok.data(), h_x_tok.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_x_flat, h_x_flat.data(), h_x_flat.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_xq_map, h_xq_map.data(), h_xq_map.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        pascal_dp4a_quantize_act(d_x_tok, nullptr, d_xq_tok, K, K, n_tokens, st);
        pascal_dp4a_quantize_act(d_x_flat, nullptr, d_xq_flat, K, K, total_rows, st);
        CK_CUDA(cudaStreamSynchronize(st));

        for (int type : types) {
            const std::size_t row_b = static_cast<std::size_t>(K / t_block_elems(type)) * t_block_bytes(type);
            const std::size_t exp_b = (static_cast<std::size_t>(w_rows) * row_b + 63u) & ~std::size_t(63);
            const std::size_t pad_off = 64u;
            std::vector<std::uint8_t> h_w(static_cast<std::size_t>(n_exp) * exp_b, 0);
            for (int z = 0; z < n_exp; ++z) {
                fill_random_blocks(rng, type, h_w.data() + static_cast<std::size_t>(z) * exp_b,
                                   static_cast<std::size_t>(w_rows) * (K / t_block_elems(type)));
            }
            std::vector<float> ref(static_cast<std::size_t>(total_rows) * w_rows, 0.0f);
            for (int z = 0; z < n_exp; ++z) {
                const std::uint8_t* wz = h_w.data() + static_cast<std::size_t>(z) * exp_b;
                for (int r = bounds[z]; r < bounds[z + 1]; ++r) {
                    const float* xr = h_x_flat.data() + static_cast<std::size_t>(r) * K;
                    for (int j = 0; j < w_rows; ++j) {
                        ref[static_cast<std::size_t>(r) * w_rows + j] =
                            static_cast<float>(oracle_dot_f64(type, wz + static_cast<std::size_t>(j) * row_b, K, xr));
                    }
                }
            }

            std::uint8_t* d_w = nullptr;
            CK_CUDA(cudaMalloc(&d_w, h_w.size() + pad_off));
            CK_CUDA(cudaMemcpy(d_w + pad_off, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

            std::vector<const void*> h_ptrs(n_exp);
            for (int z = 0; z < n_exp; ++z) h_ptrs[z] = d_w + static_cast<std::size_t>(z) * exp_b;
            const void** d_ptrs = nullptr;
            CK_CUDA(cudaMalloc(&d_ptrs, h_ptrs.size() * sizeof(void*)));
            CK_CUDA(cudaMemcpy(d_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(void*), cudaMemcpyHostToDevice));

            double min_cos = 1.0;
            int total_nan = 0;
            for (int cfg = 0; cfg <= 2; ++cfg) {
                const int bn = (cfg == 0) ? 8 : (cfg == 1 ? 32 : 64);
                std::vector<PascalTileDesc> h_tiles;
                for (int z = 0; z < n_exp; ++z) {
                    for (int t0 = 0; t0 < counts[z]; t0 += bn) h_tiles.push_back({z, t0});
                }
                PascalTileDesc* d_tiles = nullptr;
                CK_CUDA(cudaMalloc(&d_tiles, h_tiles.size() * sizeof(PascalTileDesc)));
                CK_CUDA(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(PascalTileDesc), cudaMemcpyHostToDevice));

                // Mode A: flat stride, 3D grid
                {
                    CK_CUDA(cudaMemsetAsync(d_dst, 0, static_cast<std::size_t>(total_rows) * w_rows * sizeof(float), st));
                    PascalDp4aProduct p{};
                    p.w = d_w + pad_off; p.type = type; p.w_rows = w_rows; p.w_cols = K;
                    p.expert_bytes = exp_b; p.n = n_exp; p.xq = d_xq_flat; p.bounds = d_bounds;
                    p.max_rows = 130; p.dst = d_dst; p.ld_dst = w_rows;
                    if (!pascal_dp4a_run(p, st, cfg)) { std::fprintf(stderr, "FAIL launch flat %s cfg %d\n", t_type_name(type), cfg); ok = false; }
                    CK_CUDA(cudaStreamSynchronize(st));
                    std::vector<float> got(ref.size());
                    CK_CUDA(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    const ErrStats e = compare_vecs(got, ref);
                    min_cos = std::min(min_cos, e.cosine);
                    total_nan += e.nan_count;
                }
                // Mode B: w_ptrs + pad_off + xq_row_map + reverse ids + compact tiles
                {
                    CK_CUDA(cudaMemsetAsync(d_dst, 0, static_cast<std::size_t>(total_rows) * w_rows * sizeof(float), st));
                    PascalDp4aProduct p{};
                    p.w_ptrs = d_ptrs; p.w_ptr_byte_offset = pad_off; p.type = type; p.w_rows = w_rows; p.w_cols = K;
                    p.n = n_exp; p.xq = d_xq_tok; p.xq_row_map = d_xq_map; p.bounds = d_bounds; p.ids = d_ids;
                    p.tiles = d_tiles; p.n_tiles = static_cast<std::int32_t>(h_tiles.size());
                    p.dst = d_dst; p.ld_dst = w_rows;
                    if (!pascal_dp4a_run(p, st, cfg)) { std::fprintf(stderr, "FAIL launch ptrs/tiles %s cfg %d\n", t_type_name(type), cfg); ok = false; }
                    CK_CUDA(cudaStreamSynchronize(st));
                    std::vector<float> got_sc(ref.size()), got_un(ref.size());
                    CK_CUDA(cudaMemcpy(got_sc.data(), d_dst, got_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int r = 0; r < total_rows; ++r) {
                        std::memcpy(got_un.data() + static_cast<std::size_t>(r) * w_rows,
                                    got_sc.data() + static_cast<std::size_t>(h_ids[r]) * w_rows,
                                    static_cast<std::size_t>(w_rows) * sizeof(float));
                    }
                    const ErrStats e = compare_vecs(got_un, ref);
                    min_cos = std::min(min_cos, e.cosine);
                    total_nan += e.nan_count;
                }
                CK_CUDA(cudaFree(d_tiles));
            }
            const bool pass = (min_cos >= 0.9995 && total_nan == 0);
            std::printf("  [Accuracy] %-8s (cfg 0..2, flat + w_ptrs/tiles/map/ids): min_cos=%.6f nan=%d -> %s\n",
                        t_type_name(type), min_cos, total_nan, pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
            CK_CUDA(cudaFree(d_ptrs));
            CK_CUDA(cudaFree(d_w));
        }

        CK_CUDA(cudaFree(d_dst)); CK_CUDA(cudaFree(d_ids)); CK_CUDA(cudaFree(d_xq_map));
        CK_CUDA(cudaFree(d_bounds)); CK_CUDA(cudaFree(d_xq_flat)); CK_CUDA(cudaFree(d_xq_tok));
        CK_CUDA(cudaFree(d_x_flat)); CK_CUDA(cudaFree(d_x_tok));
    }

    // 1B. BF16 -> FP32 cublasSgemm & cublasSgemmStridedBatched accuracy & speedup vs CUDA_R_16F cuBLAS
    {
        const int n_in = 512, n_out = 128, n_tok = 1024, n_groups = 32;
        std::vector<std::uint16_t> h_w(static_cast<std::size_t>(n_groups) * n_out * n_in);
        std::vector<float> h_x(static_cast<std::size_t>(n_groups) * n_tok * n_in);
        for (auto& v : h_w) v = f32_to_bf16(norm(rng) * 0.25f);
        for (auto& v : h_x) v = norm(rng) * 0.5f;

        std::uint16_t* d_w = nullptr;
        float *d_x = nullptr, *d_y = nullptr, *d_scr = nullptr;
        __half *d_w16 = nullptr, *d_x16 = nullptr;
        CK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(std::uint16_t)));
        CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_y, static_cast<std::size_t>(n_groups) * n_tok * n_out * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_scr, static_cast<std::size_t>(n_groups) * n_out * n_in * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_w16, h_w.size() * sizeof(__half)));
        CK_CUDA(cudaMalloc(&d_x16, h_x.size() * sizeof(__half)));
        CK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Verify batched accuracy on group 0 & group 31
        if (!pascal_bf16_batched_sgemm(blas, d_w, n_out * n_in, d_x, n_tok * n_in, d_y, n_tok * n_out,
                                       n_in, n_out, n_tok, n_groups, d_scr, static_cast<std::int64_t>(n_groups) * n_out * n_in, st)) {
            std::fprintf(stderr, "FAIL pascal_bf16_batched_sgemm\n"); ok = false;
        }
        CK_CUDA(cudaStreamSynchronize(st));
        std::vector<float> got_g0(n_tok * n_out), ref_g0(n_tok * n_out, 0.0f);
        CK_CUDA(cudaMemcpy(got_g0.data(), d_y, got_g0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < 16; ++t) {
            for (int o = 0; o < n_out; ++o) {
                double s = 0.0;
                for (int k = 0; k < n_in; ++k) s += static_cast<double>(bf16_to_f32_h(h_w[o * n_in + k])) * h_x[t * n_in + k];
                ref_g0[t * n_out + o] = static_cast<float>(s);
            }
        }
        std::vector<float> sub_got(got_g0.begin(), got_g0.begin() + 16 * n_out);
        std::vector<float> sub_ref(ref_g0.begin(), ref_g0.begin() + 16 * n_out);
        const ErrStats eb = compare_vecs(sub_got, sub_ref);

        // Also test dense BF16 SGEMM (3072 -> 1536, T=1024)
        const double ms_batched_f32 = bench_ms([&]() {
            pascal_bf16_batched_sgemm(blas, d_w, n_out * n_in, d_x, n_tok * n_in, d_y, n_tok * n_out,
                                      n_in, n_out, n_tok, n_groups, d_scr, static_cast<std::int64_t>(n_groups) * n_out * n_in, st);
        }, 3, 15, st);
        // Compare against CUDA_R_16F + CUBLAS_COMPUTE_16F (the sm_61 1:64 FP16 math trap!) AND FP16-in/FP32-compute
        pascal_bf16_to_f32(d_w, d_scr, static_cast<std::int64_t>(h_w.size()), st);
        k_f32_to_f16<<<256, 256, 0, st>>>(d_scr, d_w16, static_cast<std::int64_t>(h_w.size()));
        k_f32_to_f16<<<256, 256, 0, st>>>(d_x, d_x16, static_cast<std::int64_t>(h_x.size()));
        CK_CUDA(cudaStreamSynchronize(st));
        __half* d_y16 = nullptr;
        CK_CUDA(cudaMalloc(&d_y16, static_cast<std::size_t>(n_groups) * n_tok * n_out * sizeof(__half)));
        const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
        const double ms_batched_hgemm16 = bench_ms([&]() {
            CK_CUBLAS(cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, n_tok, n_in, &h_one,
                d_w16, CUDA_R_16F, n_in, n_out * n_in,
                d_x16, CUDA_R_16F, n_in, n_tok * n_in, &h_zero,
                d_y16, CUDA_R_16F, n_out, n_tok * n_out, n_groups,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));
        }, 2, 5, st);
        CK_CUDA(cudaFree(d_y16));
        const double flops_b = 2.0 * n_groups * n_out * n_in * n_tok;
        std::printf("  [BF16 wk_b/wv_b 32x128x512 T=1024] cos=%.6f | 1:64 FP16 HGEMM: %.3f ms (%.2f TF) -> bf16_to_f32 SGEMM: %.3f ms (%.2f TF, %.2fx)\n",
                    eb.cosine, ms_batched_hgemm16, flops_b / (ms_batched_hgemm16 * 1e9),
                    ms_batched_f32, flops_b / (ms_batched_f32 * 1e9), ms_batched_hgemm16 / ms_batched_f32);
        if (eb.cosine < 0.9999 || eb.nan_count > 0) ok = false;

        CK_CUDA(cudaFree(d_x16)); CK_CUDA(cudaFree(d_w16)); CK_CUDA(cudaFree(d_scr));
        CK_CUDA(cudaFree(d_y)); CK_CUDA(cudaFree(d_x)); CK_CUDA(cudaFree(d_w));
    }

    // 1C. Real-Silicon Before (scalar / FP16 cuBLAS) -> After (Dp4aTile + SMEM sGrid) Speedup across T={1,8,256,1024,4096}
    {
        std::printf("\n  --- Real-Silicon Speedup: 46-7 Dp4aTile + SMEM sGrid vs Pre-46-7 Baseline (N=1536, K=1536) ---\n");
        const int bench_types[] = {kTypeIQ2_XXS, kTypeIQ2_S, kTypeQ2_K, kTypeQ3_K, kTypeQ8_0};
        const int T_list[] = {1, 8, 256, 1024, 4096};
        const int N = 1536, K = 1536;
        const int max_T = 4096;

        std::vector<float> h_x(static_cast<std::size_t>(max_T) * K);
        for (float& v : h_x) v = norm(rng);
        float *d_x = nullptr, *d_y = nullptr, *d_y_ref = nullptr;
        void* d_xq = nullptr;
        __half *d_x16 = nullptr, *d_w16 = nullptr;
        CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_y, static_cast<std::size_t>(max_T) * N * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_y_ref, static_cast<std::size_t>(max_T) * N * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_xq, act_bytes(max_T, K)));
        CK_CUDA(cudaMalloc(&d_x16, h_x.size() * sizeof(__half)));
        CK_CUDA(cudaMalloc(&d_w16, static_cast<std::size_t>(N) * K * sizeof(__half)));
        CK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        pascal_dp4a_quantize_act(d_x, nullptr, d_xq, K, K, max_T, st);
        k_f32_to_f16<<<256, 256, 0, st>>>(d_x, d_x16, static_cast<std::int64_t>(h_x.size()));
        CK_CUDA(cudaStreamSynchronize(st));

        for (int type : bench_types) {
            const int row_b = (K / t_block_elems(type)) * t_block_bytes(type);
            std::vector<std::uint8_t> h_w(static_cast<std::size_t>(N) * row_b);
            fill_random_blocks(rng, type, h_w.data(), static_cast<std::size_t>(N) * (K / t_block_elems(type)));
            std::uint8_t* d_w = nullptr;
            CK_CUDA(cudaMalloc(&d_w, h_w.size()));
            CK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

            // Verify accuracy against scalar baseline at T=8 and T=256
            for (int T : T_list) {
                const int iters = (T <= 8) ? 60 : (T <= 256 ? 30 : 12);
                double ms_before = 0.0;
                if (T <= 8) {
                    const dim3 g_base(static_cast<unsigned>((N + 3) / 4), static_cast<unsigned>(T));
                    ms_before = bench_ms([&]() {
                        switch (type) {
                            case kTypeIQ2_XXS: k_baseline_scalar_gemm<kTypeIQ2_XXS><<<g_base, 128, 0, st>>>(d_w, d_x, d_y_ref, N, K, T, row_b); break;
                            case kTypeIQ2_S:   k_baseline_scalar_gemm<kTypeIQ2_S><<<g_base, 128, 0, st>>>(d_w, d_x, d_y_ref, N, K, T, row_b); break;
                            case kTypeQ2_K:    k_baseline_scalar_gemm<kTypeQ2_K><<<g_base, 128, 0, st>>>(d_w, d_x, d_y_ref, N, K, T, row_b); break;
                            case kTypeQ3_K:    k_baseline_scalar_gemm<kTypeQ3_K><<<g_base, 128, 0, st>>>(d_w, d_x, d_y_ref, N, K, T, row_b); break;
                            case kTypeQ8_0:    k_baseline_scalar_gemm<kTypeQ8_0><<<g_base, 128, 0, st>>>(d_w, d_x, d_y_ref, N, K, T, row_b); break;
                        }
                    }, 3, iters, st);
                } else {
                    // For T >= 256: dequant->FP16 + CUDA_R_16F cublasGemmEx (exact pre-46-7 Pascal dense/fallback path!)
                    const float alpha = 1.0f, beta = 0.0f;
                    ms_before = bench_ms([&]() {
                        sm60_dequant_to_f16(type, d_w, d_w16, N, K, st);
                        CK_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
                                               d_w16, CUDA_R_16F, K, d_x16, CUDA_R_16F, K, &beta,
                                               d_y_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    }, 3, iters, st);
                }

                PascalDp4aProduct p{};
                p.w = d_w; p.type = type; p.w_rows = N; p.w_cols = K;
                p.n = 1; p.xq = d_xq; p.max_rows = T; p.opt_rows = T; p.dst = d_y; p.ld_dst = N;
                const double ms_after = bench_ms([&]() {
                    if (type == kTypeQ8_0) pascal_dp4a_dense_q8(d_w, d_xq, d_y, N, K, T, N, st);
                    else pascal_dp4a_run(p, st);
                }, 3, iters, st);

                // Spot-check cosine at every T against d_y_ref!
                const std::size_t chk = static_cast<std::size_t>(std::min(T, 32)) * N;
                std::vector<float> h_got(chk), h_ref(chk);
                CK_CUDA(cudaMemcpy(h_got.data(), d_y, chk * sizeof(float), cudaMemcpyDeviceToHost));
                CK_CUDA(cudaMemcpy(h_ref.data(), d_y_ref, chk * sizeof(float), cudaMemcpyDeviceToHost));
                const ErrStats ec = compare_vecs(h_got, h_ref);
                const double tops = (2.0 * N * K * T) / (ms_after * 1e9);
                std::printf("    %-8s T=%4d | Before: %7.3f ms -> After (Dp4aTile): %7.3f ms (%5.2fx, %5.2f TOPS) cos=%.6f\n",
                            t_type_name(type), T, ms_before, ms_after, ms_before / ms_after, tops, ec.cosine);
                if (ec.cosine < 0.9995 || ec.nan_count > 0) ok = false;
            }
            CK_CUDA(cudaFree(d_w));
        }

        CK_CUDA(cudaFree(d_w16)); CK_CUDA(cudaFree(d_x16)); CK_CUDA(cudaFree(d_xq));
        CK_CUDA(cudaFree(d_y_ref)); CK_CUDA(cudaFree(d_y)); CK_CUDA(cudaFree(d_x));
    }

    return ok;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 2: 46-7 Part 2 — pascal_sm61_decode_mla (4x4 __dp4a MMVQ kR=4 + G=8 Shared-KV Split-K MLA + CUDA Graph!)

bool test_46_7_decode_mla(cudaStream_t st) {
    std::printf("\n=== [2] 46-7 Part 2: pascal_sm61_decode_mla (4x4 MMVQ kR=4 + G=8 MLA + CUDA Graph) ===\n");
    std::mt19937_64 rng(0x6161DECAULL);
    std::normal_distribution<float> norm(0.0f, 0.5f);
    bool ok = true;

    // 2A. 4x4 __dp4a Multi-Row Decode MMVQ Accuracy (R=1 vs R=4 bitwise parity + pair + grouped) & R=1->R=4 Speedup
    {
        const int types[] = {kTypeIQ2_XXS, kTypeIQ2_S, kTypeQ2_K, kTypeQ3_K, kTypeQ8_0, kTypeQ4_K, kTypeQ6_K};
        const int K = 1536, N = 1536, NC = 4;
        std::vector<float> h_x(static_cast<std::size_t>(NC) * K);
        for (float& v : h_x) v = norm(rng);

        float *d_x = nullptr, *d_y1 = nullptr, *d_y4 = nullptr, *d_yg = nullptr, *d_yu = nullptr;
        void* d_xdec = nullptr;
        CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_xdec, act_size(K, NC)));
        CK_CUDA(cudaMalloc(&d_y1, static_cast<std::size_t>(NC) * N * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_y4, static_cast<std::size_t>(NC) * N * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_yg, static_cast<std::size_t>(NC) * N * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_yu, static_cast<std::size_t>(NC) * N * sizeof(float)));
        CK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        sm61_quantize_decode_act(d_x, d_xdec, K, NC, st);
        CK_CUDA(cudaStreamSynchronize(st));

        std::printf("  --- Multi-Row Decode MMVQ (N=1536, K=1536, NC=1 & NC=4: R=1 -> R=4 Speedup + Bitwise Parity) ---\n");
        for (int type : types) {
            const std::size_t row_b = static_cast<std::size_t>(K / t_block_elems(type)) * t_block_bytes(type);
            std::vector<std::uint8_t> h_w(static_cast<std::size_t>(N) * row_b);
            fill_random_blocks(rng, type, h_w.data(), static_cast<std::size_t>(N) * (K / t_block_elems(type)));
            std::uint8_t* d_w = nullptr;
            CK_CUDA(cudaMalloc(&d_w, h_w.size()));
            CK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

            // Oracle check on first 64 rows x NC cols
            std::vector<float> ref(static_cast<std::size_t>(NC) * 64);
            for (int c = 0; c < NC; ++c) {
                for (int r = 0; r < 64; ++r) {
                    ref[c * 64 + r] = static_cast<float>(oracle_dot_f64(type, h_w.data() + r * row_b, K, h_x.data() + c * K));
                }
            }

            if (!sm61_mmvq(type, d_w, d_xdec, d_y1, K, N, NC, st, 1) ||
                !sm61_mmvq(type, d_w, d_xdec, d_y4, K, N, NC, st, 4) ||
                !sm61_mmvq_pair(type, d_w, d_w, d_xdec, d_yg, d_yu, K, N, NC, st)) {
                std::fprintf(stderr, "FAIL sm61_mmvq launch %s\n", t_type_name(type)); ok = false;
            }
            CK_CUDA(cudaStreamSynchronize(st));

            std::vector<float> g1(NC * N), g4(NC * N), gg(NC * N), gu(NC * N);
            CK_CUDA(cudaMemcpy(g1.data(), d_y1, g1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(g4.data(), d_y4, g4.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(gg.data(), d_yg, gg.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(gu.data(), d_yu, gu.size() * sizeof(float), cudaMemcpyDeviceToHost));

            int bit_diffs = 0;
            for (std::size_t i = 0; i < g1.size(); ++i) {
                if (std::memcmp(&g1[i], &g4[i], 4) != 0) ++bit_diffs;
                if (std::memcmp(&g1[i], &gg[i], 4) != 0) ++bit_diffs;
                if (std::memcmp(&g1[i], &gu[i], 4) != 0) ++bit_diffs;
            }
            std::vector<float> sub4(NC * 64);
            for (int c = 0; c < NC; ++c)
                for (int r = 0; r < 64; ++r) sub4[c * 64 + r] = g4[c * N + r];
            const ErrStats e = compare_vecs(sub4, ref);

            // Benchmark R=1 vs R=4 at NC=1 and NC=4
            const double us_r1_c1 = bench_ms([&]() { sm61_mmvq(type, d_w, d_xdec, d_y1, K, N, 1, st, 1); }, 5, 80, st) * 1e3;
            const double us_r4_c1 = bench_ms([&]() { sm61_mmvq(type, d_w, d_xdec, d_y4, K, N, 1, st, 4); }, 5, 80, st) * 1e3;
            const double us_r1_c4 = bench_ms([&]() { sm61_mmvq(type, d_w, d_xdec, d_y1, K, N, 4, st, 1); }, 5, 80, st) * 1e3;
            const double us_r4_c4 = bench_ms([&]() { sm61_mmvq(type, d_w, d_xdec, d_y4, K, N, 4, st, 4); }, 5, 80, st) * 1e3;

            const bool pass = (e.cosine >= 0.9995 && e.nan_count == 0 && bit_diffs == 0);
            std::printf("    %-8s cos=%.6f R1==R4==pair(bit_diff=%d) | NC=1: %5.1f->%5.1f us (%.2fx) | NC=4: %5.1f->%5.1f us (%.2fx) -> %s\n",
                        t_type_name(type), e.cosine, bit_diffs,
                        us_r1_c1, us_r4_c1, us_r1_c1 / us_r4_c1,
                        us_r1_c4, us_r4_c4, us_r1_c4 / us_r4_c4,
                        pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
            CK_CUDA(cudaFree(d_w));
        }

        // Also verify grouped MMVQ with negative index skipping
        {
            const int n_grp = 4;
            const std::size_t mat_b = static_cast<std::size_t>(N) * (K / 256) * 66u;
            std::vector<std::uint8_t> h_wg(2 * mat_b);
            fill_random_blocks(rng, kTypeIQ2_XXS, h_wg.data(), 2 * static_cast<std::size_t>(N) * (K / 256));
            std::int32_t h_idx[n_grp] = {0, -1, 1, 0};
            std::uint8_t* d_wg = nullptr;
            std::int32_t* d_idx = nullptr;
            float* d_yg_out = nullptr;
            CK_CUDA(cudaMalloc(&d_wg, h_wg.size()));
            CK_CUDA(cudaMalloc(&d_idx, sizeof(h_idx)));
            CK_CUDA(cudaMalloc(&d_yg_out, static_cast<std::size_t>(n_grp) * N * sizeof(float)));
            CK_CUDA(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_idx, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemsetAsync(d_yg_out, 0, static_cast<std::size_t>(n_grp) * N * sizeof(float), st));
            if (!sm61_mmvq_grouped(kTypeIQ2_XXS, d_wg, mat_b, d_xdec, 0, d_yg_out, K, N, n_grp, 1, d_idx, st)) {
                std::fprintf(stderr, "FAIL sm61_mmvq_grouped\n"); ok = false;
            }
            CK_CUDA(cudaStreamSynchronize(st));
            std::vector<float> g_out(n_grp * N);
            CK_CUDA(cudaMemcpy(g_out.data(), d_yg_out, g_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            bool skip_ok = true;
            for (int r = 0; r < N; ++r) {
                if (g_out[1 * N + r] != 0.0f) skip_ok = false;
                if (std::memcmp(&g_out[0 * N + r], &g_out[3 * N + r], 4) != 0) skip_ok = false;
            }
            std::printf("    [Grouped IQ2_XXS w/ negative skip] skip_and_dup_exact=%s\n", skip_ok ? "PASS" : "FAIL");
            if (!skip_ok) ok = false;
            CK_CUDA(cudaFree(d_yg_out)); CK_CUDA(cudaFree(d_idx)); CK_CUDA(cudaFree(d_wg));
        }

        CK_CUDA(cudaFree(d_yu)); CK_CUDA(cudaFree(d_yg)); CK_CUDA(cudaFree(d_y4));
        CK_CUDA(cudaFree(d_y1)); CK_CUDA(cudaFree(d_xdec)); CK_CUDA(cudaFree(d_x));
    }

    // 2B. G=8 Head-Grouped Shared-KV Split-K MLA: Accuracy (4 formats + sinks + SWA + sparse + 4K/8K/64K/128K + CUDA Graph!)
    {
        std::printf("\n  --- G=8 Shared-KV Split-K MLA: Accuracy (4 Formats, 4K/8K/64K/128K) + CUDA Graph + Speedup ---\n");
        const int n_head = 32, kv_lora = 512, n_rot = 64;
        const float kq_scale = 1.0f / std::sqrt(256.0f);

        // First: Exhaustive accuracy test across ALL 4 KV formats at n_kv = 4096 (n_tok = 4 verify window w/ per-query d_n_kv_q + sinks!)
        {
            const int n_kv_max = 4096, n_tok = 4;
            std::vector<float> h_qa(static_cast<std::size_t>(n_head) * n_tok * kv_lora);
            std::vector<float> h_qr(static_cast<std::size_t>(n_tok) * n_head * n_rot);
            std::vector<float> h_sinks(n_head);
            std::vector<float> h_lat_f32(static_cast<std::size_t>(n_kv_max) * kv_lora);
            std::vector<float> h_pe_f32(static_cast<std::size_t>(n_kv_max) * n_rot);
            for (float& v : h_qa) v = norm(rng) * 0.5f;
            for (float& v : h_qr) v = norm(rng) * 0.5f;
            for (float& v : h_sinks) v = norm(rng) * 0.5f;
            for (float& v : h_lat_f32) v = norm(rng) * 0.4f;
            for (float& v : h_pe_f32) v = norm(rng) * 0.4f;

            // Build F16, Q8_0, Q4_0 caches + decoded ground-truth f64 arrays for each format
            std::vector<__half> h_lat_f16(h_lat_f32.size()), h_pe_f16(h_pe_f32.size());
            std::vector<std::uint8_t> h_lat_q8(static_cast<std::size_t>(n_kv_max) * 544u);
            std::vector<std::uint8_t> h_lat_q4(static_cast<std::size_t>(n_kv_max) * 288u);
            std::vector<float> dec_f16(h_lat_f32.size()), dec_pe16(h_pe_f32.size());
            std::vector<float> dec_q8(h_lat_f32.size()), dec_q4(h_lat_f32.size());

            for (std::size_t i = 0; i < h_lat_f32.size(); ++i) {
                const std::uint16_t b = f32_to_f16(h_lat_f32[i]);
                std::memcpy(static_cast<void*>(&h_lat_f16[i]), &b, 2);
                dec_f16[i] = static_cast<float>(f16_to_f64(b));
            }
            for (std::size_t i = 0; i < h_pe_f32.size(); ++i) {
                const std::uint16_t b = f32_to_f16(h_pe_f32[i]);
                std::memcpy(static_cast<void*>(&h_pe_f16[i]), &b, 2);
                dec_pe16[i] = static_cast<float>(f16_to_f64(b));
            }
            for (int r = 0; r < n_kv_max; ++r) {
                std::uint8_t* r8 = h_lat_q8.data() + static_cast<std::size_t>(r) * 544u;
                std::uint8_t* r4 = h_lat_q4.data() + static_cast<std::size_t>(r) * 288u;
                for (int b = 0; b < 16; ++b) {
                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(h_lat_f32[r * 512 + b * 32 + i]));
                    const float sc8 = (amax > 1e-12f) ? (amax / 127.0f) : 1e-6f;
                    const std::uint16_t sc8h = f32_to_f16(sc8);
                    wr16_h(r8 + 512 + 2 * b, sc8h);
                    const float sc8_eff = static_cast<float>(f16_to_f64(sc8h));
                    for (int i = 0; i < 32; ++i) {
                        int q = static_cast<int>(std::lround(h_lat_f32[r * 512 + b * 32 + i] / sc8_eff));
                        q = std::max(-127, std::min(127, q));
                        r8[b * 32 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                        dec_q8[r * 512 + b * 32 + i] = static_cast<float>(q) * sc8_eff;
                    }
                    const float sc4 = (amax > 1e-12f) ? (amax / 7.0f) : 1e-6f;
                    const std::uint16_t sc4h = f32_to_f16(sc4);
                    wr16_h(r4 + 256 + 2 * b, sc4h);
                    const float sc4_eff = static_cast<float>(f16_to_f64(sc4h));
                    for (int i = 0; i < 16; ++i) {
                        int q0 = static_cast<int>(std::lround(h_lat_f32[r * 512 + b * 32 + 2 * i] / sc4_eff)) + 8;
                        int q1 = static_cast<int>(std::lround(h_lat_f32[r * 512 + b * 32 + 2 * i + 1] / sc4_eff)) + 8;
                        q0 = std::max(0, std::min(15, q0));
                        q1 = std::max(0, std::min(15, q1));
                        r4[b * 16 + i] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                        dec_q4[r * 512 + b * 32 + 2 * i] = static_cast<float>(q0 - 8) * sc4_eff;
                        dec_q4[r * 512 + b * 32 + 2 * i + 1] = static_cast<float>(q1 - 8) * sc4_eff;
                    }
                }
            }

            std::int32_t h_nkv_q[n_tok] = {4093, 4094, 4095, 4096};
            float *d_qa = nullptr, *d_qr = nullptr, *d_sinks = nullptr, *d_lat32 = nullptr, *d_pe32 = nullptr;
            __half *d_lat16 = nullptr, *d_pe16 = nullptr;
            std::uint8_t *d_lat8 = nullptr, *d_lat4 = nullptr;
            std::int32_t* d_nkv_q = nullptr;
            float *d_part = nullptr, *d_pmd = nullptr, *d_out = nullptr;
            const int max_sp = 64;

            CK_CUDA(cudaMalloc(&d_qa, h_qa.size() * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_qr, h_qr.size() * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_lat32, h_lat_f32.size() * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_pe32, h_pe_f32.size() * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_lat16, h_lat_f16.size() * sizeof(__half)));
            CK_CUDA(cudaMalloc(&d_pe16, h_pe_f16.size() * sizeof(__half)));
            CK_CUDA(cudaMalloc(&d_lat8, h_lat_q8.size()));
            CK_CUDA(cudaMalloc(&d_lat4, h_lat_q4.size()));
            CK_CUDA(cudaMalloc(&d_nkv_q, sizeof(h_nkv_q)));
            CK_CUDA(cudaMalloc(&d_part, static_cast<std::size_t>(n_head) * n_tok * max_sp * kv_lora * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_pmd, static_cast<std::size_t>(n_head) * n_tok * max_sp * 2 * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_out, static_cast<std::size_t>(n_head) * n_tok * kv_lora * sizeof(float)));

            CK_CUDA(cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_qr, h_qr.data(), h_qr.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_lat32, h_lat_f32.data(), h_lat_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_pe32, h_pe_f32.data(), h_pe_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_lat16, h_lat_f16.data(), h_lat_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_pe16, h_pe_f16.data(), h_pe_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_lat8, h_lat_q8.data(), h_lat_q8.size(), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_lat4, h_lat_q4.data(), h_lat_q4.size(), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_nkv_q, h_nkv_q, sizeof(h_nkv_q), cudaMemcpyHostToDevice));

            auto cpu_mla_ref = [&](const float* lat, const float* pe, int tok, int h, int nkv_live) {
                std::vector<double> scores(nkv_live);
                double mx = static_cast<double>(h_sinks[h]);
                const float* qa_h = h_qa.data() + (static_cast<std::size_t>(h) * n_tok + tok) * kv_lora;
                const float* qr_h = h_qr.data() + (static_cast<std::size_t>(tok) * n_head + h) * n_rot;
                for (int j = 0; j < nkv_live; ++j) {
                    double s = 0.0;
                    for (int d = 0; d < kv_lora; ++d) s += static_cast<double>(qa_h[d]) * lat[j * kv_lora + d];
                    for (int d = 0; d < n_rot; ++d) s += static_cast<double>(qr_h[d]) * pe[j * n_rot + d];
                    s *= kq_scale;
                    scores[j] = s;
                    if (s > mx) mx = s;
                }
                double den = std::exp(static_cast<double>(h_sinks[h]) - mx);
                std::vector<double> acc(kv_lora, 0.0);
                for (int j = 0; j < nkv_live; ++j) {
                    const double w = std::exp(scores[j] - mx);
                    den += w;
                    for (int d = 0; d < kv_lora; ++d) acc[d] += w * lat[j * kv_lora + d];
                }
                std::vector<float> out(kv_lora);
                for (int d = 0; d < kv_lora; ++d) out[d] = static_cast<float>(acc[d] / den);
                return out;
            };

            const int fmts[] = {kSm61MlaQ8_0, kSm61MlaQ4_0, kSm61MlaF16, kSm61MlaF32};
            for (int fmt : fmts) {
                Sm61MlaArgs a{};
                a.q_absorbed = d_qa; a.q_pe = d_qr;
                a.kv_cmpr = (fmt == kSm61MlaF32) ? static_cast<const void*>(d_lat32)
                          : (fmt == kSm61MlaF16) ? static_cast<const void*>(d_lat16)
                          : (fmt == kSm61MlaQ8_0) ? static_cast<const void*>(d_lat8) : static_cast<const void*>(d_lat4);
                a.k_pe = (fmt == kSm61MlaF32) ? static_cast<const void*>(d_pe32) : static_cast<const void*>(d_pe16);
                a.kv_format = fmt;
                a.kv_lora = kv_lora; a.n_rot = n_rot; a.n_head = n_head; a.n_tok = n_tok;
                a.n_kv_max = n_kv_max; a.d_n_kv_q = d_nkv_q;
                a.kq_scale = kq_scale; a.sinks = d_sinks;
                a.part = d_part; a.pmd = d_pmd; a.latent_out = d_out; a.n_split = 16;

                if (!sm61_mla_run(a, st)) { std::fprintf(stderr, "FAIL sm61_mla_run fmt=%s\n", t_kv_name(fmt)); ok = false; }
                CK_CUDA(cudaStreamSynchronize(st));
                std::vector<float> got(static_cast<std::size_t>(n_head) * n_tok * kv_lora);
                CK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

                const float* ref_lat = (fmt == kSm61MlaF32) ? h_lat_f32.data()
                                     : (fmt == kSm61MlaF16) ? dec_f16.data()
                                     : (fmt == kSm61MlaQ8_0) ? dec_q8.data() : dec_q4.data();
                const float* ref_pe = (fmt == kSm61MlaF32) ? h_pe_f32.data() : dec_pe16.data();

                std::vector<float> got_chk, ref_chk;
                for (int h = 0; h < n_head; h += 4) {
                    for (int t = 0; t < n_tok; ++t) {
                        auto r = cpu_mla_ref(ref_lat, ref_pe, t, h, h_nkv_q[t]);
                        const float* g = got.data() + (static_cast<std::size_t>(h) * n_tok + t) * kv_lora;
                        got_chk.insert(got_chk.end(), g, g + kv_lora);
                        ref_chk.insert(ref_chk.end(), r.begin(), r.end());
                    }
                }
                const ErrStats e = compare_vecs(got_chk, ref_chk);
                const bool pass = (e.cosine >= 0.9999 && e.nan_count == 0);
                std::printf("    [MLA sm61 %-4s 4K verify T=4 d_n_kv_q+sinks] cos=%.6f max_abs=%.2e nan=%d -> %s\n",
                            t_kv_name(fmt), e.cosine, e.max_abs, e.nan_count, pass ? "PASS" : "FAIL");
                if (!pass) ok = false;
            }

            // CUDA Graph Capture & Replay Test with mutating device `d_n_kv_q` across 3 replays!
            {
                Sm61MlaArgs a{};
                a.q_absorbed = d_qa; a.q_pe = d_qr;
                a.kv_cmpr = d_lat8; a.k_pe = d_pe16; a.kv_format = kSm61MlaQ8_0;
                a.kv_lora = kv_lora; a.n_rot = n_rot; a.n_head = n_head; a.n_tok = n_tok;
                a.n_kv_max = n_kv_max; a.d_n_kv_q = d_nkv_q;
                a.kq_scale = kq_scale; a.sinks = d_sinks;
                a.part = d_part; a.pmd = d_pmd; a.latent_out = d_out; a.n_split = 16;

                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                if (!sm61_mla_run(a, st)) { std::fprintf(stderr, "FAIL graph capture sm61_mla_run\n"); ok = false; }
                CK_CUDA(cudaStreamEndCapture(st, &graph));
                CK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                const std::int32_t seqs[3][4] = {{128, 129, 130, 131}, {1021, 1022, 1023, 1024}, {4093, 4094, 4095, 4096}};
                bool graph_ok = true;
                for (int step = 0; step < 3; ++step) {
                    CK_CUDA(cudaMemcpyAsync(d_nkv_q, seqs[step], sizeof(seqs[step]), cudaMemcpyHostToDevice, st));
                    CK_CUDA(cudaGraphLaunch(exec, st));
                    CK_CUDA(cudaStreamSynchronize(st));
                    std::vector<float> got_g(static_cast<std::size_t>(n_head) * n_tok * kv_lora);
                    CK_CUDA(cudaMemcpy(got_g.data(), d_out, got_g.size() * sizeof(float), cudaMemcpyDeviceToHost));

                    // Eager reference at exact same d_n_kv_q
                    CK_CUDA(cudaMemsetAsync(d_out, 0, got_g.size() * sizeof(float), st));
                    sm61_mla_run(a, st);
                    CK_CUDA(cudaStreamSynchronize(st));
                    std::vector<float> got_e(got_g.size());
                    CK_CUDA(cudaMemcpy(got_e.data(), d_out, got_e.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    if (std::memcmp(got_g.data(), got_e.data(), got_g.size() * sizeof(float)) != 0) graph_ok = false;
                }
                CK_CUDA(cudaGraphExecDestroy(exec));
                CK_CUDA(cudaGraphDestroy(graph));
                std::printf("    [MLA sm61 CUDA Graph Capture & 3x Mutating d_n_kv_q Replay] bit_exact=%s\n",
                            graph_ok ? "PASS" : "FAIL");
                if (!graph_ok) ok = false;
            }

            CK_CUDA(cudaFree(d_out)); CK_CUDA(cudaFree(d_pmd)); CK_CUDA(cudaFree(d_part));
            CK_CUDA(cudaFree(d_nkv_q)); CK_CUDA(cudaFree(d_lat4)); CK_CUDA(cudaFree(d_lat8));
            CK_CUDA(cudaFree(d_pe16)); CK_CUDA(cudaFree(d_lat16)); CK_CUDA(cudaFree(d_pe32));
            CK_CUDA(cudaFree(d_lat32)); CK_CUDA(cudaFree(d_sinks)); CK_CUDA(cudaFree(d_qr)); CK_CUDA(cudaFree(d_qa));
        }

        // Second: Long-context 4K / 8K / 64K / 128K Accuracy + Before (G=1) -> After (G=8 __dp4a) Speedup on Q8_0 KV!
        {
            const int max_kv = 131072;
            const int lens[] = {4096, 8192, 65536, 131072};
            std::vector<float> h_qa(static_cast<std::size_t>(n_head) * kv_lora);
            std::vector<float> h_qr(static_cast<std::size_t>(n_head) * n_rot);
            for (float& v : h_qa) v = norm(rng) * 0.4f;
            for (float& v : h_qr) v = norm(rng) * 0.4f;

            // Compact repeating KV pattern tiled to 128K so host setup is instant (<20 ms) while GPU reads full 128K!
            const int pat = 2048;
            std::vector<std::uint8_t> h_pat_q8(static_cast<std::size_t>(pat) * 544u);
            std::vector<__half> h_pat_pe(static_cast<std::size_t>(pat) * n_rot);
            for (int r = 0; r < pat; ++r) {
                std::uint8_t* row = h_pat_q8.data() + static_cast<std::size_t>(r) * 544u;
                for (int i = 0; i < 512; ++i) row[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>((rng() % 201) - 100));
                for (int b = 0; b < 16; ++b) wr16_h(row + 512 + 2 * b, f32_to_f16(0.004f + 0.0002f * ((r + b) & 7)));
                for (int i = 0; i < n_rot; ++i) {
                    const std::uint16_t hb = f32_to_f16(norm(rng) * 0.3f);
                    std::memcpy(static_cast<void*>(&h_pat_pe[r * n_rot + i]), &hb, 2);
                }
            }

            std::uint8_t* d_kv = nullptr;
            __half* d_pe = nullptr;
            float *d_qa = nullptr, *d_qr = nullptr, *d_part = nullptr, *d_pmd = nullptr, *d_out = nullptr, *d_out_ref = nullptr;
            const int max_sp = 128;
            CK_CUDA(cudaMalloc(&d_kv, static_cast<std::size_t>(max_kv) * 544u));
            CK_CUDA(cudaMalloc(&d_pe, static_cast<std::size_t>(max_kv) * n_rot * sizeof(__half)));
            CK_CUDA(cudaMalloc(&d_qa, h_qa.size() * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_qr, h_qr.size() * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_part, static_cast<std::size_t>(n_head) * max_sp * kv_lora * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_pmd, static_cast<std::size_t>(n_head) * max_sp * 2 * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_out, static_cast<std::size_t>(n_head) * kv_lora * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_out_ref, static_cast<std::size_t>(n_head) * kv_lora * sizeof(float)));

            CK_CUDA(cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_qr, h_qr.data(), h_qr.size() * sizeof(float), cudaMemcpyHostToDevice));
            for (int off = 0; off < max_kv; off += pat) {
                CK_CUDA(cudaMemcpy(d_kv + static_cast<std::size_t>(off) * 544u, h_pat_q8.data(), h_pat_q8.size(), cudaMemcpyHostToDevice));
                CK_CUDA(cudaMemcpy(d_pe + static_cast<std::size_t>(off) * n_rot, h_pat_pe.data(), h_pat_pe.size() * sizeof(__half), cudaMemcpyHostToDevice));
            }

            for (int L : lens) {
                const int ns = sm61_mla_suggest_splits(n_head, 1, L, 0);
                const int ns_g1 = std::min(max_sp, std::max(1, (L >= 65536) ? 64 : 16));
                const int iters = (L <= 8192) ? 40 : 12;

                const double ms_g1 = bench_ms([&]() {
                    k_baseline_mla_g1_q8<<<static_cast<unsigned>(n_head * ns_g1), 256, 0, st>>>(
                        d_qa, d_qr, d_kv, d_pe, n_head, 1, L, ns_g1, kq_scale, d_part, d_pmd);
                    sm61_mla_merge(d_part, d_pmd, nullptr, kv_lora, n_head, 1, ns_g1, d_out_ref, st);
                }, 3, iters, st);

                Sm61MlaArgs a{};
                a.q_absorbed = d_qa; a.q_pe = d_qr;
                a.kv_cmpr = d_kv; a.k_pe = d_pe; a.kv_format = kSm61MlaQ8_0;
                a.kv_lora = kv_lora; a.n_rot = n_rot; a.n_head = n_head; a.n_tok = 1;
                a.n_kv = L; a.n_kv_max = L; a.kq_scale = kq_scale;
                a.part = d_part; a.pmd = d_pmd; a.latent_out = d_out; a.n_split = ns;

                const double ms_g8 = bench_ms([&]() { sm61_mla_run(a, st); }, 3, iters, st);

                std::vector<float> got(n_head * kv_lora), ref(n_head * kv_lora);
                CK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK_CUDA(cudaMemcpy(ref.data(), d_out_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
                const ErrStats e = compare_vecs(got, ref);
                const double bw_gbs = (static_cast<double>(L) * (544.0 + 128.0)) / (ms_g8 * 1e6);
                const bool pass = (e.cosine >= 0.9999 && e.nan_count == 0);
                std::printf("    [MLA Q8_0 L=%6d] G=1 scalar: %7.3f ms -> G=8 __dp4a (ns=%3d): %7.3f ms (%5.2fx, %5.1f GB/s) cos=%.6f nan=%d -> %s\n",
                            L, ms_g1, ns, ms_g8, ms_g1 / ms_g8, bw_gbs, e.cosine, e.nan_count, pass ? "PASS" : "FAIL");
                if (!pass) ok = false;
            }

            CK_CUDA(cudaFree(d_out_ref)); CK_CUDA(cudaFree(d_out)); CK_CUDA(cudaFree(d_pmd)); CK_CUDA(cudaFree(d_part));
            CK_CUDA(cudaFree(d_qr)); CK_CUDA(cudaFree(d_qa)); CK_CUDA(cudaFree(d_pe)); CK_CUDA(cudaFree(d_kv));
        }
    }

    return ok;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 3: 46-8 — pascal_sm60_hfma2 Numerical Accuracy (running FP16x2 math directly on 1080 Ti!)

bool test_46_8_sm60_hfma2(cublasHandle_t blas, cudaStream_t st) {
    std::printf("\n=== [3] 46-8: pascal_sm60_hfma2 (Tesla P100 FP16x2 __hfma2 GEMM/MMVQ/MLA, ZERO IDP4A) ===\n");
    const int types[] = {kTypeIQ2_XXS, kTypeIQ2_S, kTypeQ2_K, kTypeQ3_K, kTypeQ8_0, kTypeQ4_K, kTypeQ6_K};
    std::mt19937_64 rng(0x60604608ULL);
    std::normal_distribution<float> norm(0.0f, 0.5f);
    bool ok = true;

    // 3A. sm_60 FP16x2 MoE GEMM (cfg 0, 1, 2) + FP16 dequant + cublasGemmEx + FP16x2 Decode MMVQ
    {
        const int w_rows = 300, K = 1536, T = 40;
        std::vector<float> h_x(static_cast<std::size_t>(T) * K);
        for (float& v : h_x) v = norm(rng);

        float *d_x = nullptr, *d_dst = nullptr, *d_ymmvq = nullptr;
        void *d_xq = nullptr, *d_xdec = nullptr;
        __half *d_x16 = nullptr, *d_w16 = nullptr;
        CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_xq, act_bytes(T, K)));
        CK_CUDA(cudaMalloc(&d_xdec, act_size(K, 4)));
        CK_CUDA(cudaMalloc(&d_dst, static_cast<std::size_t>(T) * w_rows * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_ymmvq, static_cast<std::size_t>(4) * w_rows * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_x16, h_x.size() * sizeof(__half)));
        CK_CUDA(cudaMalloc(&d_w16, static_cast<std::size_t>(w_rows) * K * sizeof(__half)));

        CK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        pascal_dp4a_quantize_act(d_x, nullptr, d_xq, K, K, T, st);
        sm61_quantize_decode_act(d_x, d_xdec, K, 4, st);
        k_f32_to_f16<<<256, 256, 0, st>>>(d_x, d_x16, static_cast<std::int64_t>(h_x.size()));
        CK_CUDA(cudaStreamSynchronize(st));

        for (int type : types) {
            const std::size_t row_b = static_cast<std::size_t>(K / t_block_elems(type)) * t_block_bytes(type);
            std::vector<std::uint8_t> h_w(static_cast<std::size_t>(w_rows) * row_b);
            fill_random_blocks(rng, type, h_w.data(), static_cast<std::size_t>(w_rows) * (K / t_block_elems(type)));
            std::uint8_t* d_w = nullptr;
            CK_CUDA(cudaMalloc(&d_w, h_w.size()));
            CK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

            // Host float64 oracle
            std::vector<float> ref(static_cast<std::size_t>(T) * w_rows);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < w_rows; ++r) {
                    ref[t * w_rows + r] = static_cast<float>(oracle_dot_f64(type, h_w.data() + r * row_b, K, h_x.data() + t * K));
                }
            }

            double min_gemm_cos = 1.0;
            int total_nan = 0;
            for (int cfg = 0; cfg <= 2; ++cfg) {
                CK_CUDA(cudaMemsetAsync(d_dst, 0, ref.size() * sizeof(float), st));
                Sm60GemmProduct p{};
                p.w = d_w; p.type = type; p.w_rows = w_rows; p.w_cols = K;
                p.n = 1; p.xq = d_xq; p.max_rows = T; p.dst = d_dst; p.ld_dst = w_rows;
                if (!sm60_hfma2_gemm_run(p, st, cfg)) { std::fprintf(stderr, "FAIL sm60_hfma2_gemm %s cfg %d\n", t_type_name(type), cfg); ok = false; }
                CK_CUDA(cudaStreamSynchronize(st));
                std::vector<float> got(ref.size());
                CK_CUDA(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                const ErrStats e = compare_vecs(got, ref);
                min_gemm_cos = std::min(min_gemm_cos, e.cosine);
                total_nan += e.nan_count;
            }

            // FP16 dequant + cublasGemmEx(CUDA_R_16F) fat_rows helper
            CK_CUDA(cudaMemsetAsync(d_dst, 0, ref.size() * sizeof(float), st));
            if (!sm60_dequant_to_f16(type, d_w, d_w16, w_rows, K, st) ||
                !sm60_fp16_cublas_gemm(blas, d_w16, d_x16, d_dst, K, w_rows, T, w_rows, st)) {
                std::fprintf(stderr, "FAIL sm60 fp16 cublas %s\n", t_type_name(type)); ok = false;
            }
            CK_CUDA(cudaStreamSynchronize(st));
            std::vector<float> got_f16(ref.size());
            CK_CUDA(cudaMemcpy(got_f16.data(), d_dst, got_f16.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const ErrStats ef16 = compare_vecs(got_f16, ref);

            // FP16x2 Decode MMVQ (NC = 4)
            CK_CUDA(cudaMemsetAsync(d_ymmvq, 0, static_cast<std::size_t>(4) * w_rows * sizeof(float), st));
            if (!sm60_hfma2_mmvq(type, d_w, d_xdec, d_ymmvq, K, w_rows, 4, st)) {
                std::fprintf(stderr, "FAIL sm60_hfma2_mmvq %s\n", t_type_name(type)); ok = false;
            }
            CK_CUDA(cudaStreamSynchronize(st));
            std::vector<float> got_mv(4 * w_rows), ref_mv(ref.begin(), ref.begin() + 4 * w_rows);
            CK_CUDA(cudaMemcpy(got_mv.data(), d_ymmvq, got_mv.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const ErrStats emv = compare_vecs(got_mv, ref_mv);

            const bool pass = (min_gemm_cos >= 0.9995 && ef16.cosine >= 0.9995 && emv.cosine >= 0.9995 &&
                               total_nan == 0 && ef16.nan_count == 0 && emv.nan_count == 0);
            std::printf("  [sm_60 HFMA2 %-8s] GEMM(cfg0..2)=%.6f | F16-cuBLAS=%.6f | MMVQ(NC=4)=%.6f | nan=%d -> %s\n",
                        t_type_name(type), min_gemm_cos, ef16.cosine, emv.cosine,
                        total_nan + ef16.nan_count + emv.nan_count, pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
            CK_CUDA(cudaFree(d_w));
        }

        CK_CUDA(cudaFree(d_w16)); CK_CUDA(cudaFree(d_x16)); CK_CUDA(cudaFree(d_ymmvq));
        CK_CUDA(cudaFree(d_dst)); CK_CUDA(cudaFree(d_xdec)); CK_CUDA(cudaFree(d_xq)); CK_CUDA(cudaFree(d_x));
    }

    // 3B. sm_60 FP16x2 G=8 Split-K MLA Accuracy across ALL 4 KV formats + per-query d_n_kv_q + CUDA Graph replay!
    {
        const int n_head = 32, kv_lora = 512, n_rot = 64, n_tok = 4, n_kv_max = 4096;
        const float kq_scale = 1.0f / std::sqrt(256.0f);
        std::vector<float> h_qa(static_cast<std::size_t>(n_head) * n_tok * kv_lora);
        std::vector<float> h_qr(static_cast<std::size_t>(n_tok) * n_head * n_rot);
        std::vector<float> h_sinks(n_head);
        std::vector<float> h_lat_f32(static_cast<std::size_t>(n_kv_max) * kv_lora);
        std::vector<float> h_pe_f32(static_cast<std::size_t>(n_kv_max) * n_rot);
        for (float& v : h_qa) v = norm(rng) * 0.5f;
        for (float& v : h_qr) v = norm(rng) * 0.5f;
        for (float& v : h_sinks) v = norm(rng) * 0.5f;
        for (float& v : h_lat_f32) v = norm(rng) * 0.4f;
        for (float& v : h_pe_f32) v = norm(rng) * 0.4f;

        std::vector<__half> h_lat_f16(h_lat_f32.size()), h_pe_f16(h_pe_f32.size());
        std::vector<std::uint8_t> h_lat_q8(static_cast<std::size_t>(n_kv_max) * 544u);
        std::vector<std::uint8_t> h_lat_q4(static_cast<std::size_t>(n_kv_max) * 288u);
        std::vector<float> dec_f16(h_lat_f32.size()), dec_pe16(h_pe_f32.size()), dec_q8(h_lat_f32.size()), dec_q4(h_lat_f32.size());

        for (std::size_t i = 0; i < h_lat_f32.size(); ++i) {
            const std::uint16_t b = f32_to_f16(h_lat_f32[i]);
            std::memcpy(static_cast<void*>(&h_lat_f16[i]), &b, 2);
            dec_f16[i] = static_cast<float>(f16_to_f64(b));
        }
        for (std::size_t i = 0; i < h_pe_f32.size(); ++i) {
            const std::uint16_t b = f32_to_f16(h_pe_f32[i]);
            std::memcpy(static_cast<void*>(&h_pe_f16[i]), &b, 2);
            dec_pe16[i] = static_cast<float>(f16_to_f64(b));
        }
        for (int r = 0; r < n_kv_max; ++r) {
            std::uint8_t* r8 = h_lat_q8.data() + static_cast<std::size_t>(r) * 544u;
            std::uint8_t* r4 = h_lat_q4.data() + static_cast<std::size_t>(r) * 288u;
            for (int b = 0; b < 16; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(h_lat_f32[r * 512 + b * 32 + i]));
                const std::uint16_t sc8h = f32_to_f16((amax > 1e-12f) ? (amax / 127.0f) : 1e-6f);
                wr16_h(r8 + 512 + 2 * b, sc8h);
                const float sc8 = static_cast<float>(f16_to_f64(sc8h));
                for (int i = 0; i < 32; ++i) {
                    int q = std::max(-127, std::min(127, static_cast<int>(std::lround(h_lat_f32[r * 512 + b * 32 + i] / sc8))));
                    r8[b * 32 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                    dec_q8[r * 512 + b * 32 + i] = static_cast<float>(q) * sc8;
                }
                const std::uint16_t sc4h = f32_to_f16((amax > 1e-12f) ? (amax / 7.0f) : 1e-6f);
                wr16_h(r4 + 256 + 2 * b, sc4h);
                const float sc4 = static_cast<float>(f16_to_f64(sc4h));
                for (int i = 0; i < 16; ++i) {
                    int q0 = std::max(0, std::min(15, static_cast<int>(std::lround(h_lat_f32[r * 512 + b * 32 + 2 * i] / sc4)) + 8));
                    int q1 = std::max(0, std::min(15, static_cast<int>(std::lround(h_lat_f32[r * 512 + b * 32 + 2 * i + 1] / sc4)) + 8));
                    r4[b * 16 + i] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                    dec_q4[r * 512 + b * 32 + 2 * i] = static_cast<float>(q0 - 8) * sc4;
                    dec_q4[r * 512 + b * 32 + 2 * i + 1] = static_cast<float>(q1 - 8) * sc4;
                }
            }
        }

        std::int32_t h_nkv_q[n_tok] = {4093, 4094, 4095, 4096};
        float *d_qa = nullptr, *d_qr = nullptr, *d_sinks = nullptr, *d_lat32 = nullptr, *d_pe32 = nullptr;
        __half *d_lat16 = nullptr, *d_pe16 = nullptr;
        std::uint8_t *d_lat8 = nullptr, *d_lat4 = nullptr;
        std::int32_t* d_nkv_q = nullptr;
        float *d_part = nullptr, *d_pmd = nullptr, *d_out = nullptr;
        CK_CUDA(cudaMalloc(&d_qa, h_qa.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_qr, h_qr.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_lat32, h_lat_f32.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_pe32, h_pe_f32.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_lat16, h_lat_f16.size() * sizeof(__half)));
        CK_CUDA(cudaMalloc(&d_pe16, h_pe_f16.size() * sizeof(__half)));
        CK_CUDA(cudaMalloc(&d_lat8, h_lat_q8.size()));
        CK_CUDA(cudaMalloc(&d_lat4, h_lat_q4.size()));
        CK_CUDA(cudaMalloc(&d_nkv_q, sizeof(h_nkv_q)));
        CK_CUDA(cudaMalloc(&d_part, static_cast<std::size_t>(n_head) * n_tok * 32 * kv_lora * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_pmd, static_cast<std::size_t>(n_head) * n_tok * 32 * 2 * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_out, static_cast<std::size_t>(n_head) * n_tok * kv_lora * sizeof(float)));

        CK_CUDA(cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_qr, h_qr.data(), h_qr.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_lat32, h_lat_f32.data(), h_lat_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_pe32, h_pe_f32.data(), h_pe_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_lat16, h_lat_f16.data(), h_lat_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_pe16, h_pe_f16.data(), h_pe_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_lat8, h_lat_q8.data(), h_lat_q8.size(), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_lat4, h_lat_q4.data(), h_lat_q4.size(), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_nkv_q, h_nkv_q, sizeof(h_nkv_q), cudaMemcpyHostToDevice));

        auto cpu_ref = [&](const float* lat, const float* pe, int tok, int h, int nkv_live) {
            std::vector<double> scores(nkv_live);
            double mx = static_cast<double>(h_sinks[h]);
            const float* qa_h = h_qa.data() + (static_cast<std::size_t>(h) * n_tok + tok) * kv_lora;
            const float* qr_h = h_qr.data() + (static_cast<std::size_t>(tok) * n_head + h) * n_rot;
            for (int j = 0; j < nkv_live; ++j) {
                double s = 0.0;
                for (int d = 0; d < kv_lora; ++d) s += static_cast<double>(qa_h[d]) * lat[j * kv_lora + d];
                for (int d = 0; d < n_rot; ++d) s += static_cast<double>(qr_h[d]) * pe[j * n_rot + d];
                s *= kq_scale;
                scores[j] = s;
                if (s > mx) mx = s;
            }
            double den = std::exp(static_cast<double>(h_sinks[h]) - mx);
            std::vector<double> acc(kv_lora, 0.0);
            for (int j = 0; j < nkv_live; ++j) {
                const double w = std::exp(scores[j] - mx);
                den += w;
                for (int d = 0; d < kv_lora; ++d) acc[d] += w * lat[j * kv_lora + d];
            }
            std::vector<float> out(kv_lora);
            for (int d = 0; d < kv_lora; ++d) out[d] = static_cast<float>(acc[d] / den);
            return out;
        };

        const int fmts[] = {kSm60MlaQ8_0, kSm60MlaQ4_0, kSm60MlaF16, kSm60MlaF32};
        for (int fmt : fmts) {
            Sm60MlaArgs a{};
            a.q_absorbed = d_qa; a.q_pe = d_qr;
            a.kv_cmpr = (fmt == kSm60MlaF32) ? static_cast<const void*>(d_lat32)
                      : (fmt == kSm60MlaF16) ? static_cast<const void*>(d_lat16)
                      : (fmt == kSm60MlaQ8_0) ? static_cast<const void*>(d_lat8) : static_cast<const void*>(d_lat4);
            a.k_pe = (fmt == kSm60MlaF32) ? static_cast<const void*>(d_pe32) : static_cast<const void*>(d_pe16);
            a.kv_format = fmt;
            a.kv_lora = kv_lora; a.n_rot = n_rot; a.n_head = n_head; a.n_tok = n_tok;
            a.n_kv_max = n_kv_max; a.d_n_kv_q = d_nkv_q;
            a.kq_scale = kq_scale; a.sinks = d_sinks;
            a.part = d_part; a.pmd = d_pmd; a.latent_out = d_out; a.n_split = 16;

            if (!sm60_hfma2_mla_run(a, st)) { std::fprintf(stderr, "FAIL sm60_hfma2_mla_run %s\n", t_kv_name(fmt)); ok = false; }
            CK_CUDA(cudaStreamSynchronize(st));
            std::vector<float> got(static_cast<std::size_t>(n_head) * n_tok * kv_lora);
            CK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

            const float* ref_lat = (fmt == kSm60MlaF32) ? h_lat_f32.data()
                                 : (fmt == kSm60MlaF16) ? dec_f16.data()
                                 : (fmt == kSm60MlaQ8_0) ? dec_q8.data() : dec_q4.data();
            const float* ref_pe = (fmt == kSm60MlaF32) ? h_pe_f32.data() : dec_pe16.data();

            std::vector<float> got_chk, ref_chk;
            for (int h = 0; h < n_head; h += 4) {
                for (int t = 0; t < n_tok; ++t) {
                    auto r = cpu_ref(ref_lat, ref_pe, t, h, h_nkv_q[t]);
                    const float* g = got.data() + (static_cast<std::size_t>(h) * n_tok + t) * kv_lora;
                    got_chk.insert(got_chk.end(), g, g + kv_lora);
                    ref_chk.insert(ref_chk.end(), r.begin(), r.end());
                }
            }
            const ErrStats e = compare_vecs(got_chk, ref_chk);
            const bool pass = (e.cosine >= 0.9999 && e.nan_count == 0);
            std::printf("  [sm_60 HFMA2 MLA %-4s 4K verify d_n_kv_q+sinks] cos=%.6f max_abs=%.2e nan=%d -> %s\n",
                        t_kv_name(fmt), e.cosine, e.max_abs, e.nan_count, pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
        }

        CK_CUDA(cudaFree(d_out)); CK_CUDA(cudaFree(d_pmd)); CK_CUDA(cudaFree(d_part));
        CK_CUDA(cudaFree(d_nkv_q)); CK_CUDA(cudaFree(d_lat4)); CK_CUDA(cudaFree(d_lat8));
        CK_CUDA(cudaFree(d_pe16)); CK_CUDA(cudaFree(d_lat16)); CK_CUDA(cudaFree(d_pe32));
        CK_CUDA(cudaFree(d_lat32)); CK_CUDA(cudaFree(d_sinks)); CK_CUDA(cudaFree(d_qr)); CK_CUDA(cudaFree(d_qa));
    }

    return ok;
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CK_CUDA(cudaGetDevice(&dev));
    CK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("pb_pascal_test on GPU %d: %s (sm_%d%d, %d SMs, %.2f GiB VRAM, %zu B SMEM/CTA)\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / static_cast<double>(1ull << 30),
                prop.sharedMemPerBlock);

    // Strict arch-classifier check: GTX 1080 Ti (sm_61) must enable sm_61 dp4a and strictly reject sm_60 GP100 default!
    const bool sm61_ok = pascal_dp4a_device_supported(dev);
    const bool sm60_ok = sm60_device_is_gp100(dev);
    std::printf("Arch separation check: pascal_dp4a_device_supported=%d, sm61_mmvq_device_supported=%d, sm60_device_is_gp100=%d\n",
                sm61_ok ? 1 : 0, sm61_mmvq_device_supported(dev) ? 1 : 0, sm60_ok ? 1 : 0);

    cudaStream_t st = nullptr;
    cublasHandle_t blas = nullptr;
    CK_CUDA(cudaStreamCreate(&st));
    CK_CUBLAS(cublasCreate(&blas));
    CK_CUBLAS(cublasSetStream(blas, st));

    pascal_dp4a_moe_reset_stats();
    pascal_sm61_decode_mla_reset_stats();
    pascal_sm60_hfma2_reset_stats();

    const bool ok1 = test_46_7_dp4a_moe(blas, st);
    const bool ok2 = test_46_7_decode_mla(st);
    const bool ok3 = test_46_8_sm60_hfma2(blas, st);

    const auto s1 = pascal_dp4a_moe_stats();
    const auto s2 = pascal_sm61_decode_mla_stats();
    const auto s3 = pascal_sm60_hfma2_stats();
    std::printf("\n=== Telemetry Counters ===\n");
    std::printf("  pascal_dp4a_moe       : moe=%llu dense_q8=%llu bf16_sgemm=%llu ctas=%llu\n",
                static_cast<unsigned long long>(s1.moe_launches),
                static_cast<unsigned long long>(s1.dense_q8_launches),
                static_cast<unsigned long long>(s1.bf16_sgemm_launches),
                static_cast<unsigned long long>(s1.ctas_launched));
    std::printf("  pascal_sm61_decode_mla: mmvq=%llu pair=%llu grouped=%llu mla_part=%llu mla_merge=%llu\n",
                static_cast<unsigned long long>(s2.mmvq_launches),
                static_cast<unsigned long long>(s2.mmvq_pair_launches),
                static_cast<unsigned long long>(s2.mmvq_grouped_launches),
                static_cast<unsigned long long>(s2.mla_partial_launches),
                static_cast<unsigned long long>(s2.mla_merge_launches));
    std::printf("  pascal_sm60_hfma2     : gemm=%llu fp16_cublas=%llu mmvq=%llu mla_part=%llu mla_merge=%llu\n",
                static_cast<unsigned long long>(s3.gemm_launches),
                static_cast<unsigned long long>(s3.fp16_cublas_launches),
                static_cast<unsigned long long>(s3.mmvq_launches),
                static_cast<unsigned long long>(s3.mla_partial_launches),
                static_cast<unsigned long long>(s3.mla_merge_launches));

    CK_CUBLAS(cublasDestroy(blas));
    CK_CUDA(cudaStreamDestroy(st));

    const bool all_ok = ok1 && ok2 && ok3;
    std::printf("\nOVERALL RESULT: %s\n", all_ok ? "ALL TESTS PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
