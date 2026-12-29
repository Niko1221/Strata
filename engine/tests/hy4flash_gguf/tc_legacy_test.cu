// Standalone accuracy + performance verification harness for:
//   1) pgemm_tc_legacy.{cuh,cu}  (Turing sm_75 INT8 TC m8n8k16 & Volta sm_70 FP16 HMMA m8n8k4 MoE prefill)
//   2) mla_hmma_legacy.{cuh,cu}  (Turing sm_75 m16n8k8 & Volta sm_70 m8n8k4 FP16 HMMA split-KV MLA attention)
//
// Standalone build examples (zero CMake edits needed):
//   Turing (sm_75):
//     nvcc -O3 -std=c++17 -arch=sm_75 --ptxas-options=-v -Iengine/include -Iengine/src/hy4flash_gguf \
//       engine/tests/hy4flash_gguf/tc_legacy_test.cu \
//       engine/src/hy4flash_gguf/pgemm/pgemm_tc_legacy.cu \
//       engine/src/hy4flash_gguf/own/mla_hmma_legacy.cu -o tc_legacy_test_sm75
//   Volta (sm_70):
//     nvcc -O3 -std=c++17 -arch=sm_70 --ptxas-options=-v -Iengine/include -Iengine/src/hy4flash_gguf \
//       engine/tests/hy4flash_gguf/tc_legacy_test.cu \
//       engine/src/hy4flash_gguf/pgemm/pgemm_tc_legacy.cu \
//       engine/src/hy4flash_gguf/own/mla_hmma_legacy.cu -o tc_legacy_test_sm70

#include "pgemm/pgemm_tc_legacy.cuh"
#include "own/mla_hmma_legacy.cuh"
#include "own/act_format.hpp"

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

#define CK_CUDA(expr)                                                                               \
    do {                                                                                            \
        cudaError_t _e = (expr);                                                                    \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,          \
                         cudaGetErrorString(_e));                                                   \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------
// Host reference helpers (exact IEEE FP16, all 9 GGUF block formats, Rule-E quantization)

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

inline int test_block_bytes(int type) {
    switch (type) {
        case kTypeQ8_0:    return 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_S:   return 82;
        case kTypeIQ3_XXS: return 98;
        case kTypeIQ3_S:   return 110;
        default:           return 0;
    }
}

inline int test_block_elems(int type) { return (type == kTypeQ8_0) ? 32 : 256; }

inline const char* test_type_name(int type) {
    switch (type) {
        case kTypeIQ2_XXS: return "IQ2_XXS";
        case kTypeIQ2_S:   return "IQ2_S";
        case kTypeQ2_K:    return "Q2_K";
        case kTypeQ3_K:    return "Q3_K";
        case kTypeIQ3_XXS: return "IQ3_XXS";
        case kTypeIQ3_S:   return "IQ3_S";
        case kTypeQ4_K:    return "Q4_K";
        case kTypeQ6_K:    return "Q6_K";
        case kTypeQ8_0:    return "Q8_0";
        default:           return "UNKNOWN";
    }
}

inline int popcnt7(std::uint32_t v) {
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
                const std::uint32_t sg = s7 | ((static_cast<std::uint32_t>(popcnt7(s7)) & 1u) << 7);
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
    } else if (type == kTypeIQ3_XXS) {
        const double d = f16_to_f64(rd16_h(b));
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint32_t aux = rd32_h(b + 66 + 4 * ib);
            const double db = d * (0.5 + static_cast<double>(aux >> 28)) * 0.5;
            for (int l = 0; l < 4; ++l) {
                const std::uint32_t s7 = (aux >> (7 * l)) & 127u;
                const std::uint32_t sg = s7 | ((static_cast<std::uint32_t>(popcnt7(s7)) & 1u) << 7);
                const std::uint32_t g0 = iqtab_host::iq3xxs_grid[b[2 + 8 * ib + 2 * l]];
                const std::uint32_t g1 = iqtab_host::iq3xxs_grid[b[2 + 8 * ib + 2 * l + 1]];
                for (int j = 0; j < 4; ++j) {
                    const double m0 = static_cast<double>((g0 >> (8 * j)) & 255u);
                    const double m1 = static_cast<double>((g1 >> (8 * j)) & 255u);
                    y[32 * ib + 8 * l + j]     = ((sg >> j) & 1u) ? (-db * m0) : (db * m0);
                    y[32 * ib + 8 * l + 4 + j] = ((sg >> (4 + j)) & 1u) ? (-db * m1) : (db * m1);
                }
            }
        }
    } else if (type == kTypeIQ3_S) {
        const double d = f16_to_f64(rd16_h(b));
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint32_t qh = b[66 + ib];
            const int sc = (ib & 1) ? (b[106 + (ib >> 1)] >> 4) : (b[106 + (ib >> 1)] & 15);
            const double db = d * (1.0 + 2.0 * sc);
            for (int l = 0; l < 4; ++l) {
                const std::uint8_t sn = b[74 + 4 * ib + l];
                const int i0 = b[2 + 8 * ib + 2 * l] | ((qh << (8 - 2 * l)) & 0x100u);
                const int i1 = b[2 + 8 * ib + 2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100u);
                const std::uint32_t g0 = iqtab_host::iq3s_grid[i0];
                const std::uint32_t g1 = iqtab_host::iq3s_grid[i1];
                for (int j = 0; j < 4; ++j) {
                    const double m0 = static_cast<double>((g0 >> (8 * j)) & 255u);
                    const double m1 = static_cast<double>((g1 >> (8 * j)) & 255u);
                    y[32 * ib + 8 * l + j]     = ((sn >> j) & 1u) ? (-db * m0) : (db * m0);
                    y[32 * ib + 8 * l + 4 + j] = ((sn >> (4 + j)) & 1u) ? (-db * m1) : (db * m1);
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

inline double oracle_dot_rule_e(int type, const std::uint8_t* w_row, int K, const ActBlock* a_row) {
    const int be = test_block_elems(type);
    const int bb = test_block_bytes(type);
    double y[256];
    double sum = 0.0;
    for (int b = 0; b < K / be; ++b) {
        dequant_block_f64(type, w_row + b * bb, y);
        for (int i = 0; i < be; ++i) {
            const int ab_idx = (b * be + i) / 32;
            const int ai = (b * be + i) & 31;
            sum += y[i] * (static_cast<double>(a_row[ab_idx].d) * a_row[ab_idx].q[ai]);
        }
    }
    return sum;
}

inline void fill_random_blocks(std::mt19937_64& rng, int type, std::uint8_t* dst, std::size_t n_blocks) {
    const int bb = test_block_bytes(type);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(2e-4f, 4e-3f);
    for (std::size_t i = 0; i < n_blocks; ++i) {
        std::uint8_t* b = dst + i * bb;
        for (int k = 0; k < bb; ++k) b[k] = static_cast<std::uint8_t>(byte_dist(rng));
        const std::uint16_t dh = f32_to_f16(scale_dist(rng));
        const std::uint16_t dmh = f32_to_f16(scale_dist(rng) * 0.5f);
        if (type == kTypeQ2_K) {
            wr16_h(b + 80, dh);
            wr16_h(b + 82, dmh);
        } else if (type == kTypeQ3_K) {
            wr16_h(b + 108, dh);
        } else if (type == kTypeQ4_K) {
            wr16_h(b + 0, dh);
            wr16_h(b + 2, dmh);
        } else if (type == kTypeQ6_K) {
            wr16_h(b + 208, dh);
        } else {
            wr16_h(b + 0, dh);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Baseline scalar dp4a grouped GEMM (mirrors Hy4.1's current pre-Ampere prompt_gemm.cu <MMA=false> path!)

__device__ __forceinline__ std::uint32_t b_rd32(const std::uint32_t* wr, int boff) {
    const int w = boff >> 2;
    return (boff & 2) ? ((wr[w] >> 16) | (wr[w + 1] << 16)) : wr[w];
}
__device__ __forceinline__ std::uint32_t b_ksigns8(std::uint32_t v) {
    v &= 127u;
    return v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
}
__device__ __forceinline__ std::uint32_t b_sgn4(std::uint32_t g, std::uint32_t b) {
    const std::uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return __vadd4(g ^ (lo * 255u), lo);
}
__device__ __forceinline__ int b_q3k_sc(const std::uint8_t* sc, int is) {
    const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}
__device__ __forceinline__ float b_h2f(const std::uint8_t* p) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(p[0] | (unsigned(p[1]) << 8))));
}

template <int TYPE>
__device__ __forceinline__ std::uint32_t b_wword(const std::uint32_t* wr, int kb, int widx) {
    [[maybe_unused]] const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(wr);
    if constexpr (TYPE == kTypeQ8_0) {
        return b_rd32(wr, kb * 34 + 2 + 4 * widx);
    } else if constexpr (TYPE == kTypeQ4_K) {
        return (wr[4 + 8 * (kb >> 1) + widx] >> (4 * (kb & 1))) & 0x0F0F0F0Fu;
    } else if constexpr (TYPE == kTypeQ3_K) {
        const int n = kb >> 2, qj = kb & 3;
        const std::uint32_t ql = (wr[8 + 8 * n + widx] >> (2 * qj)) & 0x03030303u;
        const std::uint32_t neg = ((~wr[widx]) >> (4 * n + qj)) & 0x01010101u;
        return ql | (neg * 0xFCu);
    } else if constexpr (TYPE == kTypeIQ2_XXS) {
        const std::uint32_t a0 = b_rd32(wr, 2 + 8 * kb);
        const std::uint32_t a1 = b_rd32(wr, 2 + 8 * kb + 4);
        const int l = widx >> 1, hi4 = widx & 1;
        const std::uint64_t g64 = iqtab_dev::iq2xxs_grid[(a0 >> (8 * l)) & 255u];
        const std::uint32_t sg = b_ksigns8(a1 >> (7 * l));
        return b_sgn4(hi4 ? static_cast<std::uint32_t>(g64 >> 32) : static_cast<std::uint32_t>(g64),
                      hi4 ? (sg >> 4) : sg);
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const int l = widx >> 1, half = widx & 1;
        const std::uint32_t qh_b = blk[66 + kb];
        const int idx = blk[2 + 4 * kb + l] | ((qh_b << (8 - 2 * l)) & 0x300u);
        const std::uint64_t g64 = iqtab_dev::iq2s_grid[idx];
        const std::uint32_t sn = blk[34 + 4 * kb + l];
        return b_sgn4(half ? static_cast<std::uint32_t>(g64 >> 32) : static_cast<std::uint32_t>(g64),
                      half ? (sn >> 4) : sn);
    } else if constexpr (TYPE == kTypeIQ3_XXS) {
        const int l = widx >> 1, hi4 = widx & 1;
        const std::uint32_t w32 = b_rd32(wr, 2 + 8 * kb + 4 * (l >> 1));
        const std::uint32_t gidx = (w32 >> (16 * (l & 1) + 8 * hi4)) & 255u;
        const std::uint32_t aux = b_rd32(wr, 66 + 4 * kb);
        const std::uint32_t sg = b_ksigns8(aux >> (7 * l));
        return b_sgn4(iqtab_dev::iq3xxs_grid[gidx], hi4 ? (sg >> 4) : sg);
    } else if constexpr (TYPE == kTypeIQ3_S) {
        const int l = widx >> 1, half = widx & 1;
        const std::uint32_t qh_b = blk[66 + kb];
        const int idx = blk[2 + 8 * kb + widx] | ((qh_b << (8 - widx)) & 0x100u);
        const std::uint32_t sn = blk[74 + 4 * kb + l];
        return b_sgn4(iqtab_dev::iq3s_grid[idx], half ? (sn >> 4) : sn);
    } else if constexpr (TYPE == kTypeQ2_K) {
        return (wr[4 + 8 * (kb >> 2) + widx] >> (2 * (kb & 3))) & 0x03030303u;
    } else {
        // Q6_K
        const int n = kb >> 2, p = kb & 3, h = widx >> 2, t = widx & 3;
        const std::uint32_t ql = wr[16 * n + 8 * (p & 1) + 4 * h + t];
        const std::uint32_t qh = wr[32 + 8 * n + 4 * h + t];
        const std::uint32_t v = ((ql >> (4 * (p >> 1))) & 0x0F0F0F0Fu) | (((qh >> (2 * p)) & 0x03030303u) << 4);
        return __vsub4(v, 0x20202020u);
    }
}

constexpr __host__ __device__ int b_stage_bytes(int type) {
    switch (type) {
        case kTypeQ8_0:    return 8 * 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_S:   return 82;
        case kTypeIQ3_XXS: return 98;
        case kTypeIQ3_S:   return 110;
        default:           return 0;
    }
}
constexpr __host__ __device__ int b_wsw(int type) {
    return (type == kTypeQ6_K) ? 60 : (((b_stage_bytes(type) + 3) / 4 + 3) & ~3);
}

// Baseline scalar dp4a kernel (exact mirror of prompt_gemm.cu's BM=64, BN=64, WM=32, WN=32, MMA=false config)
template <int TYPE>
__global__ void __launch_bounds__(128)
baseline_dp4a_k(const std::uint8_t* w, std::int64_t w_rows, std::int64_t row_bytes, std::size_t expert_bytes,
                int kb_total, const std::uint8_t* xq, std::int64_t act_row_bytes,
                const std::int32_t* bounds, float* dst, std::int64_t ld_dst) {
    constexpr int BM = 64, BN = 64, WM = 32, WN = 32, NT = 128;
    constexpr int WSW = b_wsw(TYPE), SB = b_stage_bytes(TYPE);
    constexpr int kAsw = 84;
    using WfT = typename std::conditional<TYPE == kTypeQ2_K, float4, float2>::type;
    extern __shared__ __align__(16) unsigned char sm[];
    std::uint32_t* sW = reinterpret_cast<std::uint32_t*>(sm);
    std::uint32_t* sA = sW + BM * WSW;
    WfT* sWf = reinterpret_cast<WfT*>(sA + BN * kAsw);

    const int z = static_cast<int>(blockIdx.z);
    const int row0 = bounds[z], rows = bounds[z + 1] - row0;
    const int tok0 = static_cast<int>(blockIdx.y) * BN;
    if (tok0 >= rows) return;
    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, wid = tid >> 5;
    const int wm = wid / 2, wn = wid & 1;
    const std::uint8_t* wbase = w + static_cast<std::size_t>(z) * expert_bytes;
    const std::uint8_t* xbase = xq + static_cast<std::int64_t>(row0 + tok0) * act_row_bytes;

    constexpr int RI = WM / 4, TJ = WN / 8;
    float F[RI * TJ];
#pragma unroll
    for (int i = 0; i < RI * TJ; ++i) F[i] = 0.0f;

    const int nstage = (kb_total + 7) / 8;
    for (int kt = 0; kt < nstage; ++kt) {
        const int nb = min(8, kb_total - kt * 8);
        const int nb_bytes = (TYPE == kTypeQ8_0) ? (nb * 34) : SB;
        const int nu = (nb_bytes + 3) >> 2;
        for (int u = tid; u < BM * nu; u += NT) {
            const int row = u / nu, ww = u - row * nu;
            std::uint32_t v = 0;
            if (j0 + row < w_rows) {
                const std::uint8_t* ptr = wbase + (j0 + row) * row_bytes + static_cast<std::int64_t>(kt) * SB + 4 * ww;
                if (4 * ww + 4 <= nb_bytes) {
                    v = static_cast<std::uint32_t>(ptr[0]) | (static_cast<std::uint32_t>(ptr[1]) << 8) |
                        (static_cast<std::uint32_t>(ptr[2]) << 16) | (static_cast<std::uint32_t>(ptr[3]) << 24);
                } else {
                    for (int bi = 0; bi < nb_bytes - 4 * ww; ++bi) v |= static_cast<std::uint32_t>(ptr[bi]) << (8 * bi);
                }
            }
            sW[row * WSW + ww] = v;
        }
        for (int u = tid; u < BN * nb * 10; u += NT) {
            const int tk = u / (nb * 10), wi = u - tk * (nb * 10);
            std::uint32_t v = 0;
            if (tok0 + tk < rows)
                v = *reinterpret_cast<const std::uint32_t*>(xbase + static_cast<std::int64_t>(tk) * act_row_bytes +
                                                            static_cast<std::int64_t>(kt) * 320 + 4 * wi);
            sA[tk * kAsw + wi] = v;
        }
        __syncthreads();
        for (int u = tid; u < BM * nb; u += NT) {
            const int kb = u / BM, row = u - kb * BM;
            const std::uint32_t* wr = sW + row * WSW;
            const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(wr);
            if constexpr (TYPE == kTypeQ2_K) {
                const float d = b_h2f(blk + 80), dmin = b_h2f(blk + 82);
                sWf[kb * BM + row] = make_float4(d * (blk[2 * kb] & 15), dmin * (blk[2 * kb] >> 4),
                                                 d * (blk[2 * kb + 1] & 15), dmin * (blk[2 * kb + 1] >> 4));
            } else {
                float2 f = make_float2(0.0f, 0.0f);
                if constexpr (TYPE == kTypeQ8_0) {
                    f = make_float2(b_h2f(blk + 34 * kb), 0.0f);
                } else if constexpr (TYPE == kTypeQ4_K) {
                    const float d = b_h2f(blk), dmin = b_h2f(blk + 2);
                    const std::uint8_t* scb = blk + 4;
                    const int sc = kb < 4 ? (scb[kb] & 63) : ((scb[kb + 4] & 15) | ((scb[kb - 4] >> 6) << 4));
                    const int mn = kb < 4 ? (scb[kb + 4] & 63) : ((scb[kb + 4] >> 4) | ((scb[kb] >> 6) << 4));
                    f = make_float2(d * sc, dmin * mn);
                } else if constexpr (TYPE == kTypeQ3_K) {
                    const float d = b_h2f(blk + 108);
                    f = make_float2(d * b_q3k_sc(blk + 96, 2 * kb), d * b_q3k_sc(blk + 96, 2 * kb + 1));
                } else if constexpr (TYPE == kTypeIQ2_XXS) {
                    const float d = b_h2f(blk) * 0.125f;
                    const std::uint32_t a1 = b_rd32(wr, 2 + 8 * kb + 4);
                    f = make_float2(d * (2 * static_cast<int>(a1 >> 28) + 1), 0.0f);
                } else if constexpr (TYPE == kTypeIQ2_S) {
                    const float d = b_h2f(blk);
                    const std::uint8_t sc = blk[74 + kb];
                    f = make_float2(d * (0.5f + (sc & 15)) * 0.25f, d * (0.5f + (sc >> 4)) * 0.25f);
                } else if constexpr (TYPE == kTypeIQ3_XXS) {
                    const float d = b_h2f(blk) * 0.25f;
                    const std::uint32_t aux = b_rd32(wr, 66 + 4 * kb);
                    f = make_float2(d * (2 * static_cast<int>(aux >> 28) + 1), 0.0f);
                } else if constexpr (TYPE == kTypeIQ3_S) {
                    const float d = b_h2f(blk);
                    const int sc = (kb & 1) ? (blk[106 + (kb >> 1)] >> 4) : (blk[106 + (kb >> 1)] & 15);
                    f = make_float2(d * (1.0f + 2.0f * sc), 0.0f);
                } else {
                    const float d = b_h2f(blk + 208);
                    f = make_float2(d * static_cast<std::int8_t>(blk[192 + 2 * kb]),
                                    d * static_cast<std::int8_t>(blk[192 + 2 * kb + 1]));
                }
                sWf[kb * BM + row] = f;
            }
        }
        __syncthreads();

        const int rg = lane >> 3, tg = lane & 7;
        for (int kb = 0; kb < nb; ++kb) {
            std::uint32_t ta[TJ][8];
            float2 af[TJ];
            [[maybe_unused]] int qsum0_j[TJ], qsum1_j[TJ];
#pragma unroll
            for (int jj = 0; jj < TJ; ++jj) {
                const int tk = wn * WN + tg + 8 * jj;
#pragma unroll
                for (int w8 = 0; w8 < 8; ++w8) ta[jj][w8] = sA[tk * kAsw + kb * 10 + 2 + w8];
                af[jj] = *reinterpret_cast<const float2*>(&sA[tk * kAsw + kb * 10]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
#define BWT_DP4A(a, b, c) __dp4a((a), (b), (c))
#else
#define BWT_DP4A(a, b, c) ([&]() -> int { \
    const int _a = (a), _b = (b); int _s = (c); \
    _s += static_cast<int>(static_cast<signed char>(_a)) * static_cast<int>(static_cast<signed char>(_b)); \
    _s += static_cast<int>(static_cast<signed char>(_a >> 8)) * static_cast<int>(static_cast<signed char>(_b >> 8)); \
    _s += static_cast<int>(static_cast<signed char>(_a >> 16)) * static_cast<int>(static_cast<signed char>(_b >> 16)); \
    _s += static_cast<int>(static_cast<signed char>(_a >> 24)) * static_cast<int>(static_cast<signed char>(_b >> 24)); \
    return _s; }())
#endif
                if constexpr (TYPE == kTypeQ2_K) {
                    int qs0 = 0, qs1 = 0;
#pragma unroll
                    for (int w8 = 0; w8 < 4; ++w8) qs0 = BWT_DP4A(0x01010101, static_cast<int>(ta[jj][w8]), qs0);
#pragma unroll
                    for (int w8 = 4; w8 < 8; ++w8) qs1 = BWT_DP4A(0x01010101, static_cast<int>(ta[jj][w8]), qs1);
                    qsum0_j[jj] = qs0; qsum1_j[jj] = qs1;
                }
            }
#pragma unroll
            for (int i = 0; i < RI; ++i) {
                const int r = wm * WM + rg + 4 * i;
                const std::uint32_t* wr = sW + r * WSW;
                std::uint32_t wv[8];
#pragma unroll
                for (int w8 = 0; w8 < 8; ++w8) wv[w8] = b_wword<TYPE>(wr, kb, w8);
                const WfT wf = sWf[kb * BM + r];
#pragma unroll
                for (int jj = 0; jj < TJ; ++jj) {
                    float& f = F[i * TJ + jj];
                    if constexpr (TYPE == kTypeQ2_K) {
                        int s0 = 0, s1 = 0;
#pragma unroll
                        for (int w8 = 0; w8 < 4; ++w8) s0 = BWT_DP4A(static_cast<int>(wv[w8]), static_cast<int>(ta[jj][w8]), s0);
#pragma unroll
                        for (int w8 = 4; w8 < 8; ++w8) s1 = BWT_DP4A(static_cast<int>(wv[w8]), static_cast<int>(ta[jj][w8]), s1);
                        f = fmaf(static_cast<float>(s0), wf.x * af[jj].x, f);
                        f = fmaf(-static_cast<float>(qsum0_j[jj]), wf.y * af[jj].x, f);
                        f = fmaf(static_cast<float>(s1), wf.z * af[jj].x, f);
                        f = fmaf(-static_cast<float>(qsum1_j[jj]), wf.w * af[jj].x, f);
                    } else if constexpr (TYPE == kTypeQ6_K || TYPE == kTypeQ3_K || TYPE == kTypeIQ2_S) {
                        int s0 = 0, s1 = 0;
#pragma unroll
                        for (int w8 = 0; w8 < 4; ++w8) s0 = BWT_DP4A(static_cast<int>(wv[w8]), static_cast<int>(ta[jj][w8]), s0);
#pragma unroll
                        for (int w8 = 4; w8 < 8; ++w8) s1 = BWT_DP4A(static_cast<int>(wv[w8]), static_cast<int>(ta[jj][w8]), s1);
                        f = fmaf(static_cast<float>(s0), wf.x * af[jj].x, f);
                        f = fmaf(static_cast<float>(s1), wf.y * af[jj].x, f);
                    } else {
                        int s = 0;
#pragma unroll
                        for (int w8 = 0; w8 < 8; ++w8) s = BWT_DP4A(static_cast<int>(wv[w8]), static_cast<int>(ta[jj][w8]), s);
                        f = fmaf(static_cast<float>(s), wf.x * af[jj].x, f);
                        if constexpr (TYPE == kTypeQ4_K) f = fmaf(-wf.y, af[jj].y, f);
                    }
                }
            }
#undef BWT_DP4A
        }
        __syncthreads();
    }

    const int rg = lane >> 3, tg = lane & 7;
#pragma unroll
    for (int i = 0; i < RI; ++i) {
#pragma unroll
        for (int jj = 0; jj < TJ; ++jj) {
            const std::int64_t j = j0 + wm * WM + rg + 4 * i;
            const int tk = wn * WN + tg + 8 * jj;
            if (j < w_rows && tok0 + tk < rows)
                dst[static_cast<std::int64_t>(row0 + tok0 + tk) * ld_dst + j] = F[i * TJ + jj];
        }
    }
}

template <int TYPE>
void launch_baseline_dp4a(const std::uint8_t* w, std::int64_t w_rows, int K, std::size_t expert_bytes, int n,
                          const std::uint8_t* xq, const std::int32_t* bounds, int max_rows, float* dst, cudaStream_t st) {
    constexpr std::size_t wf_b = (TYPE == kTypeQ2_K ? 16u : 8u) * 8u * 64u;
    constexpr std::size_t shm = 4u * (64u * b_wsw(TYPE) + 64u * 84u) + wf_b;
    cudaFuncSetAttribute(baseline_dp4a_k<TYPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shm));
    const dim3 grid(static_cast<unsigned>((w_rows + 63) / 64),
                    static_cast<unsigned>((max_rows + 63) / 64),
                    static_cast<unsigned>(n));
    const std::int64_t rb = static_cast<std::int64_t>(K / test_block_elems(TYPE)) * test_block_bytes(TYPE);
    baseline_dp4a_k<TYPE><<<grid, 128, shm, st>>>(w, w_rows, rb, expert_bytes, K / 32, xq,
                                                  static_cast<std::int64_t>(act_row_bytes(K)), bounds, dst, w_rows);
}

void run_baseline_dp4a(int type, const std::uint8_t* w, std::int64_t w_rows, int K, std::size_t expert_bytes, int n,
                       const std::uint8_t* xq, const std::int32_t* bounds, int max_rows, float* dst, cudaStream_t st) {
    switch (type) {
        case kTypeIQ2_XXS: launch_baseline_dp4a<kTypeIQ2_XXS>(w, w_rows, K, expert_bytes, n, xq, bounds, max_rows, dst, st); break;
        case kTypeIQ2_S:   launch_baseline_dp4a<kTypeIQ2_S>(w, w_rows, K, expert_bytes, n, xq, bounds, max_rows, dst, st); break;
        case kTypeQ2_K:    launch_baseline_dp4a<kTypeQ2_K>(w, w_rows, K, expert_bytes, n, xq, bounds, max_rows, dst, st); break;
        case kTypeQ3_K:    launch_baseline_dp4a<kTypeQ3_K>(w, w_rows, K, expert_bytes, n, xq, bounds, max_rows, dst, st); break;
        case kTypeIQ3_XXS: launch_baseline_dp4a<kTypeIQ3_XXS>(w, w_rows, K, expert_bytes, n, xq, bounds, max_rows, dst, st); break;
        case kTypeIQ3_S:   launch_baseline_dp4a<kTypeIQ3_S>(w, w_rows, K, expert_bytes, n, xq, bounds, max_rows, dst, st); break;
        case kTypeQ4_K:    launch_baseline_dp4a<kTypeQ4_K>(w, w_rows, K, expert_bytes, n, xq, bounds, max_rows, dst, st); break;
        case kTypeQ6_K:    launch_baseline_dp4a<kTypeQ6_K>(w, w_rows, K, expert_bytes, n, xq, bounds, max_rows, dst, st); break;
        case kTypeQ8_0:    launch_baseline_dp4a<kTypeQ8_0>(w, w_rows, K, expert_bytes, n, xq, bounds, max_rows, dst, st); break;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Baseline scalar split-KV MLA kernel (mirrors attention.cu `mla_attend_split_k` for apples-to-apples speed + parity)

__device__ __forceinline__ float b_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}
__device__ __forceinline__ float b_warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

template <int FMT>
__device__ __forceinline__ float b_kv_lat(const void* kv_cmpr, int j, int d) {
    if constexpr (FMT == kMlaLegacyF16) {
        return __half2float(static_cast<const __half*>(kv_cmpr)[static_cast<std::int64_t>(j) * 512 + d]);
    } else if constexpr (FMT == kMlaLegacyF32) {
        return static_cast<const float*>(kv_cmpr)[static_cast<std::int64_t>(j) * 512 + d];
    } else if constexpr (FMT == kMlaLegacyQ8_0) {
        const std::uint8_t* row = static_cast<const std::uint8_t*>(kv_cmpr) + static_cast<std::size_t>(j) * 544u;
        const float q = static_cast<float>(reinterpret_cast<const std::int8_t*>(row)[d]);
        const float sc = __half2float(reinterpret_cast<const __half*>(row + 512)[d >> 5]);
        return q * sc;
    } else {
        const std::uint8_t* row = static_cast<const std::uint8_t*>(kv_cmpr) + static_cast<std::size_t>(j) * 288u;
        const unsigned byte = row[d >> 1];
        const int q = static_cast<int>((d & 1) ? (byte >> 4) : (byte & 15u)) - 8;
        const float sc = __half2float(reinterpret_cast<const __half*>(row + 256)[d >> 5]);
        return static_cast<float>(q) * sc;
    }
}

template <int FMT>
__device__ __forceinline__ float b_kv_pe(const void* k_pe, int j, int d) {
    if constexpr (FMT == kMlaLegacyF32) return static_cast<const float*>(k_pe)[static_cast<std::int64_t>(j) * 64 + d];
    return __half2float(static_cast<const __half*>(k_pe)[static_cast<std::int64_t>(j) * 64 + d]);
}

__device__ __forceinline__ float b_neg_inf() {
    return __int_as_float(static_cast<int>(0xFF800000u));
}

template <int FMT>
__global__ void __launch_bounds__(256)
baseline_mla_split_k(const float* q_abs, const float* q_pe, const void* kv_cmpr, const void* k_pe,
                     int n_head, int n_tok, int n_kv, int n_split,
                     const std::int32_t* q_pos, const std::int32_t* kv_pos, int causal_window,
                     float kq_scale, const std::int32_t* sel_slots, int n_sel,
                     const std::uint32_t* sel_mask, int mask_words,
                     float* part, float* pmd) {
    constexpr int kTile = 64;
    const int bi = static_cast<int>(blockIdx.x);
    const int s = bi % n_split;
    const int hi = bi / n_split;
    const int h = hi / n_tok, i = hi % n_tok;
    if (h >= n_head) return;

    const int total_keys = (sel_slots != nullptr && n_sel > 0) ? n_sel : n_kv;
    const int per = (total_keys + n_split - 1) / n_split;
    const int begin = s * per;
    const int end = min(total_keys, begin + per);
    const std::int64_t pm = (static_cast<std::int64_t>(hi) * n_split + s) * 2;
    if (begin >= end) {
        if (threadIdx.x == 0) { pmd[pm] = b_neg_inf(); pmd[pm + 1] = 0.0f; }
        return;
    }

    extern __shared__ float sm_mla[];
    float* qs = sm_mla;
    float* qps = qs + 512;
    float* sc = qps + 64;
    __shared__ float m_run_s, den_s, scale_s;

    const float* qa = q_abs + (static_cast<std::int64_t>(h) * n_tok + i) * 512;
    const float* qp = q_pe + (static_cast<std::int64_t>(i) * n_head + h) * 64;
    for (int d = threadIdx.x; d < 512; d += 256) qs[d] = qa[d];
    for (int d = threadIdx.x; d < 64; d += 256) qps[d] = qp[d];
    if (threadIdx.x == 0) { m_run_s = b_neg_inf(); den_s = 0.0f; }
    __syncthreads();

    const int pos_i = q_pos ? q_pos[i] : (n_kv - n_tok + i);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    float o0 = 0.0f, o1 = 0.0f;

    for (int t0 = begin; t0 < end; t0 += kTile) {
        const int nt = min(kTile, end - t0);
        for (int jj = wp; jj < nt; jj += 8) {
            const int idx = t0 + jj;
            const int j = (sel_slots != nullptr && n_sel > 0) ? sel_slots[static_cast<std::int64_t>(i) * n_sel + idx] : idx;
            bool masked = (j < 0 || j >= n_kv);
            if (!masked) {
                const int pos_j = kv_pos ? kv_pos[j] : j;
                if (pos_j > pos_i || (causal_window > 0 && pos_i - pos_j >= causal_window)) masked = true;
                if (!masked && sel_mask != nullptr && !((sel_mask[static_cast<std::int64_t>(i) * mask_words + (j >> 5)] >> (j & 31)) & 1u))
                    masked = true;
            }
            float acc = b_neg_inf();
            if (!masked) {
                acc = 0.0f;
                for (int d = lane; d < 512; d += 32) acc += qs[d] * b_kv_lat<FMT>(kv_cmpr, j, d);
                for (int d = lane; d < 64; d += 32) acc += qps[d] * b_kv_pe<FMT>(k_pe, j, d);
                acc = b_warp_sum(acc) * kq_scale;
            }
            if (lane == 0) sc[jj] = acc;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            float m = b_neg_inf();
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, sc[j]);
            m = b_warp_max(m);
            const float mn = fmaxf(m_run_s, m);
            const float scale = (m_run_s == b_neg_inf() || mn == b_neg_inf()) ? 1.0f : __expf(m_run_s - mn);
            float sum = 0.0f;
            for (int j = lane; j < nt; j += 32) {
                const float e = (sc[j] == b_neg_inf() || mn == b_neg_inf()) ? 0.0f : __expf(sc[j] - mn);
                sc[j] = e;
                sum += e;
            }
            sum = b_warp_sum(sum);
            if (lane == 0) { den_s = den_s * scale + sum; m_run_s = mn; scale_s = scale; }
        }
        __syncthreads();
        o0 *= scale_s; o1 *= scale_s;
        for (int jj = 0; jj < nt; ++jj) {
            const float p = sc[jj];
            if (p == 0.0f) continue;
            const int idx = t0 + jj;
            const int j = (sel_slots != nullptr && n_sel > 0) ? sel_slots[static_cast<std::int64_t>(i) * n_sel + idx] : idx;
            o0 += p * b_kv_lat<FMT>(kv_cmpr, j, threadIdx.x);
            o1 += p * b_kv_lat<FMT>(kv_cmpr, j, threadIdx.x + 256);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { pmd[pm] = m_run_s; pmd[pm + 1] = den_s; }
    if (m_run_s == b_neg_inf()) return;
    float* out = part + (static_cast<std::int64_t>(hi) * n_split + s) * 512;
    out[threadIdx.x] = o0;
    out[threadIdx.x + 256] = o1;
}

// ---------------------------------------------------------------------------------------------------------------
// Metrics helper

struct ErrStats {
    double max_abs = 0.0;
    double cosine = 0.0;
    double rel_l2 = 0.0;
};

ErrStats compare_vecs(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats s;
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double a = static_cast<double>(got[i]);
        const double b = static_cast<double>(ref[i]);
        if (!std::isfinite(a)) { s.max_abs = 1e9; s.cosine = 0.0; return s; }
        const double d = std::fabs(a - b);
        if (d > s.max_abs) s.max_abs = d;
        dot += a * b;
        na += a * a;
        nb += b * b;
        diff2 += d * d;
    }
    s.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    s.rel_l2 = (nb > 0.0) ? std::sqrt(diff2 / nb) : 0.0;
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
// Test 1: Grouped MoE Prefill Accuracy + All Interface Modes (flat, w_ptrs, xq_row_map, tiles, ids, tails)

bool test_pgemm_accuracy(int cc, cudaStream_t st) {
    std::printf("\n=== [1] Grouped MoE Prefill TC Accuracy (sm_%d) ===\n", cc);
    const int types[] = {kTypeIQ2_XXS, kTypeIQ2_S, kTypeQ2_K, kTypeQ3_K,
                         kTypeIQ3_XXS, kTypeIQ3_S, kTypeQ4_K, kTypeQ6_K, kTypeQ8_0};
    std::mt19937_64 rng(0x5EED7075ULL);
    std::normal_distribution<float> norm(0.0f, 0.5f);
    bool all_ok = true;

    const int n_exp = 6;
    const int w_rows = 300;   // intentionally non-multiple of 64 to exercise tail handling!
    const int K = 1536;
    const int counts[n_exp] = {1, 7, 19, 35, 67, 130};
    std::vector<std::int32_t> bounds(n_exp + 1, 0);
    for (int z = 0; z < n_exp; ++z) bounds[z + 1] = bounds[z] + counts[z];
    const int total_rows = bounds[n_exp];
    const int max_rows = 130;
    const int n_tokens = 96;

    // Generate 1x token activations & random gather map + output scatter permutation
    std::vector<float> x_tok(static_cast<std::size_t>(n_tokens) * K);
    for (float& v : x_tok) v = norm(rng);
    std::vector<ActBlock> xq_tok(static_cast<std::size_t>(n_tokens) * (K / 32));
    for (int t = 0; t < n_tokens; ++t) {
        for (int b = 0; b < K / 32; ++b)
            quantize_act_block(x_tok.data() + static_cast<std::size_t>(t) * K + b * 32,
                               &xq_tok[static_cast<std::size_t>(t) * (K / 32) + b]);
    }
    std::vector<std::int32_t> xq_map(total_rows), out_ids(total_rows);
    for (int r = 0; r < total_rows; ++r) {
        xq_map[r] = static_cast<std::int32_t>(rng() % n_tokens);
        out_ids[r] = total_rows - 1 - r;  // reverse scatter test!
    }
    std::vector<ActBlock> xq_flat(static_cast<std::size_t>(total_rows) * (K / 32));
    for (int r = 0; r < total_rows; ++r) {
        std::memcpy(&xq_flat[static_cast<std::size_t>(r) * (K / 32)],
                    &xq_tok[static_cast<std::size_t>(xq_map[r]) * (K / 32)],
                    static_cast<std::size_t>(K / 32) * sizeof(ActBlock));
    }

    ActBlock *d_xq_flat = nullptr, *d_xq_tok = nullptr;
    std::int32_t *d_bounds = nullptr, *d_xq_map = nullptr, *d_ids = nullptr;
    float* d_dst = nullptr;
    CK_CUDA(cudaMalloc(&d_xq_flat, xq_flat.size() * sizeof(ActBlock)));
    CK_CUDA(cudaMalloc(&d_xq_tok, xq_tok.size() * sizeof(ActBlock)));
    CK_CUDA(cudaMalloc(&d_bounds, bounds.size() * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_xq_map, xq_map.size() * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_ids, out_ids.size() * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_dst, static_cast<std::size_t>(total_rows) * w_rows * sizeof(float)));
    CK_CUDA(cudaMemcpy(d_xq_flat, xq_flat.data(), xq_flat.size() * sizeof(ActBlock), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_xq_tok, xq_tok.data(), xq_tok.size() * sizeof(ActBlock), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_xq_map, xq_map.data(), xq_map.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_ids, out_ids.data(), out_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

    for (int type : types) {
        const std::size_t row_b = static_cast<std::size_t>(K / test_block_elems(type)) * test_block_bytes(type);
        const std::size_t exp_b = (static_cast<std::size_t>(w_rows) * row_b + 63u) & ~std::size_t(63);
        const std::size_t pad_off = 64u;  // test non-zero w_ptr_byte_offset!
        std::vector<std::uint8_t> h_w(static_cast<std::size_t>(n_exp) * exp_b, 0);
        for (int z = 0; z < n_exp; ++z)
            fill_random_blocks(rng, type, h_w.data() + static_cast<std::size_t>(z) * exp_b,
                               static_cast<std::size_t>(w_rows) * (K / test_block_elems(type)));

        // Host float64 oracle (identity output layout)
        std::vector<float> ref(static_cast<std::size_t>(total_rows) * w_rows, 0.0f);
        for (int z = 0; z < n_exp; ++z) {
            const std::uint8_t* wz = h_w.data() + static_cast<std::size_t>(z) * exp_b;
            for (int r = bounds[z]; r < bounds[z + 1]; ++r) {
                const ActBlock* ar = &xq_flat[static_cast<std::size_t>(r) * (K / 32)];
                for (int j = 0; j < w_rows; ++j)
                    ref[static_cast<std::size_t>(r) * w_rows + j] =
                        static_cast<float>(oracle_dot_rule_e(type, wz + static_cast<std::size_t>(j) * row_b, K, ar));
            }
        }

        // Upload flat weights + per-expert pointer table (with pad_off shift!)
        std::uint8_t* d_w = nullptr;
        std::uint8_t* d_w_shifted = nullptr;
        CK_CUDA(cudaMalloc(&d_w, h_w.size()));
        CK_CUDA(cudaMalloc(&d_w_shifted, h_w.size() + pad_off));
        CK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_w_shifted + pad_off, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        std::vector<const void*> h_ptrs(n_exp);
        for (int z = 0; z < n_exp; ++z) h_ptrs[z] = d_w_shifted + static_cast<std::size_t>(z) * exp_b;
        const void** d_ptrs = nullptr;
        CK_CUDA(cudaMalloc(&d_ptrs, n_exp * sizeof(const void*)));
        CK_CUDA(cudaMemcpy(d_ptrs, h_ptrs.data(), n_exp * sizeof(const void*), cudaMemcpyHostToDevice));

        // Test every tile config for this arch + pointer-table + gather + scatter + compact tiles!
        const int n_cfgs = (cc == 75) ? 4 : 2;
        double worst_abs = 0.0, min_cos = 1.0;
        for (int cfg = 0; cfg < n_cfgs; ++cfg) {
            // Mode A: flat stride + pre-scattered xq
            LegacyProduct lp;
            lp.w = d_w;
            lp.type = type;
            lp.w_rows = w_rows;
            lp.w_cols = K;
            lp.expert_bytes = exp_b;
            lp.n = n_exp;
            lp.xq = d_xq_flat;
            lp.bounds = d_bounds;
            lp.max_rows = max_rows;
            lp.dst = d_dst;
            lp.ld_dst = w_rows;

            CK_CUDA(cudaMemsetAsync(d_dst, 0xFF, static_cast<std::size_t>(total_rows) * w_rows * sizeof(float), st));
            const bool ok = (cc == 75) ? legacy_tc_run_sm75(lp, cfg, st) : legacy_tc_run_sm70(lp, cfg, st);
            CK_CUDA(cudaStreamSynchronize(st));
            if (!ok) {
                std::printf("  [FAIL] %-8s cfg=%d launch failed\n", test_type_name(type), cfg);
                all_ok = false;
                continue;
            }
            std::vector<float> got(ref.size());
            CK_CUDA(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ErrStats es = compare_vecs(got, ref);
            worst_abs = std::max(worst_abs, es.max_abs);
            min_cos = std::min(min_cos, es.cosine);

            // Mode B (on cfg == 1): w_ptrs (b.blob[]) + w_ptr_byte_offset + 1x xq_row_map + ids scatter + compact tiles!
            if (cfg == 1) {
                const int bn = 64;
                std::vector<LegacyTileDesc> h_tiles;
                for (int z = 0; z < n_exp; ++z) {
                    const int rc = bounds[z + 1] - bounds[z];
                    for (int t0 = 0; t0 < rc; t0 += bn) h_tiles.push_back(LegacyTileDesc{z, t0});
                }
                LegacyTileDesc* d_tiles = nullptr;
                CK_CUDA(cudaMalloc(&d_tiles, h_tiles.size() * sizeof(LegacyTileDesc)));
                CK_CUDA(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(LegacyTileDesc), cudaMemcpyHostToDevice));

                LegacyProduct lp2;
                lp2.w_ptrs = d_ptrs;
                lp2.w_ptr_byte_offset = pad_off;
                lp2.type = type;
                lp2.w_rows = w_rows;
                lp2.w_cols = K;
                lp2.n = n_exp;
                lp2.xq = d_xq_tok;
                lp2.xq_row_map = d_xq_map;
                lp2.bounds = d_bounds;
                lp2.ids = d_ids;
                lp2.tiles = d_tiles;
                lp2.n_tiles = static_cast<std::int32_t>(h_tiles.size());
                lp2.dst = d_dst;
                lp2.ld_dst = w_rows;

                CK_CUDA(cudaMemsetAsync(d_dst, 0xFF, static_cast<std::size_t>(total_rows) * w_rows * sizeof(float), st));
                const bool ok2 = (cc == 75) ? legacy_tc_run_sm75(lp2, cfg, st) : legacy_tc_run_sm70(lp2, cfg, st);
                CK_CUDA(cudaStreamSynchronize(st));
                CK_CUDA(cudaFree(d_tiles));
                if (!ok2) {
                    std::printf("  [FAIL] %-8s b.blob[]+gather+tiles launch failed\n", test_type_name(type));
                    all_ok = false;
                } else {
                    std::vector<float> got_sc(ref.size()), got_unsc(ref.size());
                    CK_CUDA(cudaMemcpy(got_sc.data(), d_dst, got_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int r = 0; r < total_rows; ++r) {
                        std::memcpy(&got_unsc[static_cast<std::size_t>(r) * w_rows],
                                    &got_sc[static_cast<std::size_t>(out_ids[r]) * w_rows],
                                    static_cast<std::size_t>(w_rows) * sizeof(float));
                    }
                    ErrStats es2 = compare_vecs(got_unsc, ref);
                    worst_abs = std::max(worst_abs, es2.max_abs);
                    min_cos = std::min(min_cos, es2.cosine);
                }
            }
        }

        const bool pass = (worst_abs < 1e-3 && min_cos >= 0.9999);
        if (!pass) all_ok = false;
        std::printf("  [%s] %-8s (%d cfgs + b.blob[] + xq_row_map + tiles): max_abs=%.3e  cosine=%.8f\n",
                    pass ? "PASS" : "FAIL", test_type_name(type), n_cfgs, worst_abs, min_cos);

        CK_CUDA(cudaFree(d_w));
        CK_CUDA(cudaFree(d_w_shifted));
        CK_CUDA(cudaFree(d_ptrs));
    }

    CK_CUDA(cudaFree(d_xq_flat));
    CK_CUDA(cudaFree(d_xq_tok));
    CK_CUDA(cudaFree(d_bounds));
    CK_CUDA(cudaFree(d_xq_map));
    CK_CUDA(cudaFree(d_ids));
    CK_CUDA(cudaFree(d_dst));
    return all_ok;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 2: Grouped MoE Prefill Speed Benchmark (Hy4.1 shape: N=1536, K=1536, 512 experts, T=4096 top_k=16 -> 65536 rows)

void bench_pgemm_speed(int cc, cudaStream_t st) {
    std::printf("\n=== [2] Grouped MoE Prefill Speedup vs Scalar dp4a (sm_%d) ===\n", cc);
    // Use 128 active experts x 128 rows = 16,384 routed rows (exact Hy4.1 1-slice superchunk size,
    // fits comfortably in 11 GB 2080 Ti VRAM for ALL formats including Q6_K!)
    const int n_exp = 128;
    const int rows_per_exp = 128;
    const int total_rows = n_exp * rows_per_exp;
    const int w_rows = 1536;
    const int K = 1536;
    const double flops = 2.0 * static_cast<double>(total_rows) * w_rows * K;

    std::vector<std::int32_t> bounds(n_exp + 1);
    for (int z = 0; z <= n_exp; ++z) bounds[z] = z * rows_per_exp;
    std::mt19937_64 rng(0xBEEF1234ULL);
    std::normal_distribution<float> norm(0.0f, 0.5f);

    std::vector<ActBlock> h_xq(static_cast<std::size_t>(total_rows) * (K / 32));
    std::vector<float> tmp_row(K);
    for (int r = 0; r < 64; ++r) {
        for (float& v : tmp_row) v = norm(rng);
        for (int b = 0; b < K / 32; ++b)
            quantize_act_block(tmp_row.data() + b * 32, &h_xq[static_cast<std::size_t>(r) * (K / 32) + b]);
    }
    for (int r = 64; r < total_rows; ++r)
        std::memcpy(&h_xq[static_cast<std::size_t>(r) * (K / 32)],
                    &h_xq[static_cast<std::size_t>(r & 63) * (K / 32)],
                    static_cast<std::size_t>(K / 32) * sizeof(ActBlock));

    ActBlock* d_xq = nullptr;
    std::int32_t* d_bounds = nullptr;
    float *d_dst_tc = nullptr, *d_dst_dp = nullptr;
    CK_CUDA(cudaMalloc(&d_xq, h_xq.size() * sizeof(ActBlock)));
    CK_CUDA(cudaMalloc(&d_bounds, bounds.size() * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_dst_tc, static_cast<std::size_t>(total_rows) * w_rows * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_dst_dp, static_cast<std::size_t>(total_rows) * w_rows * sizeof(float)));
    CK_CUDA(cudaMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(ActBlock), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

    const int types[] = {kTypeIQ2_XXS, kTypeIQ2_S, kTypeQ2_K, kTypeQ3_K, kTypeIQ3_XXS, kTypeQ4_K, kTypeQ6_K};
    std::printf("  Shape: %d experts x %d rows = %d rows, N=%d, K=%d (%.2f GFLOPs)\n",
                n_exp, rows_per_exp, total_rows, w_rows, K, flops * 1e-9);
    std::printf("  %-8s | %9s | %9s | %9s | %9s | %8s | %s\n",
                "Format", "dp4a (ms)", "TC (ms)", "dp4a TF", "TC TF", "Speedup", "Parity vs dp4a");
    for (int type : types) {
        const std::size_t row_b = static_cast<std::size_t>(K / test_block_elems(type)) * test_block_bytes(type);
        const std::size_t exp_b = (static_cast<std::size_t>(w_rows) * row_b + 63u) & ~std::size_t(63);
        std::vector<std::uint8_t> h_w(static_cast<std::size_t>(n_exp) * exp_b);
        fill_random_blocks(rng, type, h_w.data(), static_cast<std::size_t>(w_rows) * (K / test_block_elems(type)));
        for (int z = 1; z < n_exp; ++z)
            std::memcpy(h_w.data() + static_cast<std::size_t>(z) * exp_b, h_w.data(), exp_b);

        std::uint8_t* d_w = nullptr;
        CK_CUDA(cudaMalloc(&d_w, h_w.size()));
        CK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

        LegacyProduct lp;
        lp.w = d_w;
        lp.type = type;
        lp.w_rows = w_rows;
        lp.w_cols = K;
        lp.expert_bytes = exp_b;
        lp.n = n_exp;
        lp.xq = d_xq;
        lp.bounds = d_bounds;
        lp.max_rows = rows_per_exp;
        lp.opt_rows = rows_per_exp;
        lp.dst = d_dst_tc;
        lp.ld_dst = w_rows;

        const double ms_dp = bench_ms([&] {
            run_baseline_dp4a(type, d_w, w_rows, K, exp_b, n_exp,
                              reinterpret_cast<const std::uint8_t*>(d_xq), d_bounds, rows_per_exp, d_dst_dp, st);
        }, 2, 6, st);

        // Benchmark zero-env auto-dispatch (`legacy_tc_run`, zero config overrides!)
        const double ms_tc = bench_ms([&] {
            legacy_tc_run(lp, st);
        }, 3, 12, st);

        // Verify parity on first 4 experts
        std::vector<float> v_tc(4 * rows_per_exp * w_rows), v_dp(4 * rows_per_exp * w_rows);
        CK_CUDA(cudaMemcpy(v_tc.data(), d_dst_tc, v_tc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(v_dp.data(), d_dst_dp, v_dp.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats es = compare_vecs(v_tc, v_dp);

        const double tf_dp = flops / (ms_dp * 1e9);
        const double tf_tc = flops / (ms_tc * 1e9);
        std::printf("  %-8s | %9.3f | %9.3f | %9.2f | %9.2f | %7.2fx | max=%.2e cos=%.7f%s\n",
                    test_type_name(type), ms_dp, ms_tc, tf_dp, tf_tc, ms_dp / ms_tc,
                    es.max_abs, es.cosine,
                    (cc == 75) ? " [auto:128x64]" : " [auto:64x64]");
        CK_CUDA(cudaFree(d_w));
    }

    CK_CUDA(cudaFree(d_xq));
    CK_CUDA(cudaFree(d_bounds));
    CK_CUDA(cudaFree(d_dst_tc));
    CK_CUDA(cudaFree(d_dst_dp));
}

// ---------------------------------------------------------------------------------------------------------------
// Test 3: FP16 HMMA Split-KV MLA Accuracy + Speedup vs Scalar Split-KV (F16, Q8_0, F32, Q4_0; dense, SWA, sparse)

bool test_and_bench_mla(int cc, cudaStream_t st) {
    std::printf("\n=== [3] FP16 HMMA Split-KV MLA Accuracy & Speedup (sm_%d) ===\n", cc);
    std::mt19937_64 rng(0xA77E470ULL);
    std::normal_distribution<float> norm(0.0f, 0.25f);
    bool all_ok = true;

    const int n_head = 32;
    const int kv_lora = 512;
    const int n_rot = 64;
    const float kq_scale = 1.0f / std::sqrt(192.0f);

    struct MlaCase {
        const char* name;
        int fmt;
        int n_tok;
        int n_kv;
        int window;
        bool sparse_slots;
        bool sparse_mask;
        bool use_sinks;
    };
    const MlaCase cases[] = {
        {"F16  decode  T=1   KV=8192 causal",  kMlaLegacyF16,  1,   8192, 0,   false, false, true},
        {"F16  verify  T=8   KV=8192 causal",  kMlaLegacyF16,  8,   8192, 0,   false, false, true},
        {"F16  prefill T=256 KV=4096 causal",  kMlaLegacyF16,  256, 4096, 0,   false, false, true},
        {"F16  SWA-512 T=128 KV=4096 win=512", kMlaLegacyF16,  128, 4096, 512, false, false, true},
        {"F16  sparse  T=8   KV=8192 sel=2048",kMlaLegacyF16,  8,   8192, 0,   true,  false, true},
        {"F16  mask    T=8   KV=4096 bitmask", kMlaLegacyF16,  8,   4096, 0,   false, true,  false},
        {"Q8_0 verify  T=8   KV=8192 causal",  kMlaLegacyQ8_0, 8,   8192, 0,   false, false, true},
        {"Q8_0 prefill T=256 KV=4096 causal",  kMlaLegacyQ8_0, 256, 4096, 0,   false, false, true},
        {"Q4_0 verify  T=8   KV=4096 causal",  kMlaLegacyQ4_0, 8,   4096, 0,   false, false, true},
        {"F32  verify  T=8   KV=4096 causal",  kMlaLegacyF32,  8,   4096, 0,   false, false, true},
    };

    std::printf("  %-36s | %8s | %8s | %7s | %10s | %10s | %s\n",
                "Case", "Base ms", "HMMA ms", "Speedup", "max_abs", "cosine", "Result");

    for (const MlaCase& tc : cases) {
        std::vector<float> h_qa(static_cast<std::size_t>(n_head) * tc.n_tok * kv_lora);
        std::vector<float> h_qp(static_cast<std::size_t>(tc.n_tok) * n_head * n_rot);
        std::vector<float> h_lat_f32(static_cast<std::size_t>(tc.n_kv) * kv_lora);
        std::vector<float> h_pe_f32(static_cast<std::size_t>(tc.n_kv) * n_rot);
        std::vector<float> h_sinks(n_head);
        for (float& v : h_qa) v = norm(rng);
        for (float& v : h_qp) v = norm(rng);
        for (float& v : h_lat_f32) v = norm(rng);
        for (float& v : h_pe_f32) v = norm(rng);
        for (float& v : h_sinks) v = norm(rng) * 0.5f;

        std::vector<std::int32_t> h_qpos(tc.n_tok), h_kvpos(tc.n_kv);
        for (int j = 0; j < tc.n_kv; ++j) h_kvpos[j] = j;
        for (int t = 0; t < tc.n_tok; ++t) h_qpos[t] = tc.n_kv - tc.n_tok + t;

        // Pack KV cache according to format
        std::vector<std::uint8_t> h_kv_raw, h_pe_raw;
        if (tc.fmt == kMlaLegacyF32) {
            h_kv_raw.resize(h_lat_f32.size() * 4);
            h_pe_raw.resize(h_pe_f32.size() * 4);
            std::memcpy(h_kv_raw.data(), h_lat_f32.data(), h_kv_raw.size());
            std::memcpy(h_pe_raw.data(), h_pe_f32.data(), h_pe_raw.size());
        } else {
            h_pe_raw.resize(h_pe_f32.size() * 2);
            auto* pe16 = reinterpret_cast<std::uint16_t*>(h_pe_raw.data());
            for (std::size_t i = 0; i < h_pe_f32.size(); ++i) pe16[i] = f32_to_f16(h_pe_f32[i]);

            if (tc.fmt == kMlaLegacyF16) {
                h_kv_raw.resize(h_lat_f32.size() * 2);
                auto* lat16 = reinterpret_cast<std::uint16_t*>(h_kv_raw.data());
                for (std::size_t i = 0; i < h_lat_f32.size(); ++i) lat16[i] = f32_to_f16(h_lat_f32[i]);
            } else if (tc.fmt == kMlaLegacyQ8_0) {
                h_kv_raw.resize(static_cast<std::size_t>(tc.n_kv) * 544u, 0);
                for (int j = 0; j < tc.n_kv; ++j) {
                    std::uint8_t* row = h_kv_raw.data() + static_cast<std::size_t>(j) * 544u;
                    auto* q = reinterpret_cast<std::int8_t*>(row);
                    auto* sc = reinterpret_cast<std::uint16_t*>(row + 512);
                    for (int b = 0; b < 16; ++b) {
                        float amax = 0.0f;
                        for (int k = 0; k < 32; ++k) amax = std::fmax(amax, std::fabs(h_lat_f32[j * 512 + b * 32 + k]));
                        const float d = amax > 1e-12f ? amax / 127.0f : 0.0f;
                        sc[b] = f32_to_f16(d);
                        const float inv = d > 0.0f ? 1.0f / static_cast<float>(f16_to_f64(sc[b])) : 0.0f;
                        for (int k = 0; k < 32; ++k) {
                            int qi = static_cast<int>(std::lrintf(h_lat_f32[j * 512 + b * 32 + k] * inv));
                            q[b * 32 + k] = static_cast<std::int8_t>(std::max(-127, std::min(127, qi)));
                        }
                    }
                }
            } else {
                h_kv_raw.resize(static_cast<std::size_t>(tc.n_kv) * 288u, 0);
                for (int j = 0; j < tc.n_kv; ++j) {
                    std::uint8_t* row = h_kv_raw.data() + static_cast<std::size_t>(j) * 288u;
                    auto* sc = reinterpret_cast<std::uint16_t*>(row + 256);
                    for (int b = 0; b < 16; ++b) {
                        float amax = 0.0f;
                        for (int k = 0; k < 32; ++k) amax = std::fmax(amax, std::fabs(h_lat_f32[j * 512 + b * 32 + k]));
                        const float d = amax > 1e-12f ? amax / 7.0f : 0.0f;
                        sc[b] = f32_to_f16(d);
                        const float inv = d > 0.0f ? 1.0f / static_cast<float>(f16_to_f64(sc[b])) : 0.0f;
                        for (int k = 0; k < 16; ++k) {
                            int q0 = std::max(0, std::min(15, static_cast<int>(std::lrintf(h_lat_f32[j * 512 + b * 32 + 2 * k] * inv)) + 8));
                            int q1 = std::max(0, std::min(15, static_cast<int>(std::lrintf(h_lat_f32[j * 512 + b * 32 + 2 * k + 1] * inv)) + 8));
                            row[b * 16 + k] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                        }
                    }
                }
            }
        }

        // Optional sparse slots / bitmask
        const int n_sel = tc.sparse_slots ? 2048 : 0;
        const int mask_words = tc.sparse_mask ? ((tc.n_kv + 31) / 32) : 0;
        std::vector<std::int32_t> h_sel(static_cast<std::size_t>(tc.n_tok) * n_sel, -1);
        std::vector<std::uint32_t> h_mask(static_cast<std::size_t>(tc.n_tok) * mask_words, 0u);
        if (tc.sparse_slots) {
            for (int t = 0; t < tc.n_tok; ++t) {
                for (int k = 0; k < n_sel; ++k) {
                    const int slot = (k * 4 + (t & 3));
                    h_sel[t * n_sel + k] = (slot <= h_qpos[t]) ? slot : -1;
                }
            }
        }
        if (tc.sparse_mask) {
            for (int t = 0; t < tc.n_tok; ++t) {
                for (int j = 0; j < tc.n_kv; j += 3) h_mask[t * mask_words + (j >> 5)] |= (1u << (j & 31));
            }
        }

        const int ns_hmma = mla_hmma_legacy_suggest_splits(n_head, tc.n_tok, tc.n_kv, n_sel);
        const int ns_base = std::min(64, std::max(1, (8 * 68) / std::max(1, n_head * tc.n_tok)));
        const int ns_max = std::max(ns_hmma, ns_base);

        float *d_qa = nullptr, *d_qp = nullptr, *d_sinks = nullptr;
        float *d_part = nullptr, *d_pmd = nullptr, *d_out_hmma = nullptr, *d_out_base = nullptr;
        void *d_kv = nullptr, *d_pe = nullptr;
        std::int32_t *d_qpos = nullptr, *d_kvpos = nullptr, *d_sel = nullptr;
        std::uint32_t* d_mask = nullptr;
        CK_CUDA(cudaMalloc(&d_qa, h_qa.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_qp, h_qp.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_kv, h_kv_raw.size()));
        CK_CUDA(cudaMalloc(&d_pe, h_pe_raw.size()));
        CK_CUDA(cudaMalloc(&d_qpos, h_qpos.size() * sizeof(std::int32_t)));
        CK_CUDA(cudaMalloc(&d_kvpos, h_kvpos.size() * sizeof(std::int32_t)));
        CK_CUDA(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_part, static_cast<std::size_t>(n_head) * tc.n_tok * ns_max * kv_lora * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_pmd, static_cast<std::size_t>(n_head) * tc.n_tok * ns_max * 2 * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_out_hmma, static_cast<std::size_t>(n_head) * tc.n_tok * kv_lora * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_out_base, static_cast<std::size_t>(n_head) * tc.n_tok * kv_lora * sizeof(float)));
        CK_CUDA(cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_kv, h_kv_raw.data(), h_kv_raw.size(), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_pe, h_pe_raw.data(), h_pe_raw.size(), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_qpos, h_qpos.data(), h_qpos.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_kvpos, h_kvpos.data(), h_kvpos.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
        if (tc.sparse_slots) {
            CK_CUDA(cudaMalloc(&d_sel, h_sel.size() * sizeof(std::int32_t)));
            CK_CUDA(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        }
        if (tc.sparse_mask) {
            CK_CUDA(cudaMalloc(&d_mask, h_mask.size() * sizeof(std::uint32_t)));
            CK_CUDA(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
        }

        // Run baseline scalar split-KV + merge
        const std::size_t shm_b = (512 + 64 + 64) * sizeof(float);
        auto run_base = [&] {
            const unsigned grid = static_cast<unsigned>(n_head * tc.n_tok * ns_base);
            if (tc.fmt == kMlaLegacyF16)
                baseline_mla_split_k<kMlaLegacyF16><<<grid, 256, shm_b, st>>>(
                    d_qa, d_qp, d_kv, d_pe, n_head, tc.n_tok, tc.n_kv, ns_base, d_qpos, d_kvpos,
                    tc.window, kq_scale, d_sel, n_sel, d_mask, mask_words, d_part, d_pmd);
            else if (tc.fmt == kMlaLegacyQ8_0)
                baseline_mla_split_k<kMlaLegacyQ8_0><<<grid, 256, shm_b, st>>>(
                    d_qa, d_qp, d_kv, d_pe, n_head, tc.n_tok, tc.n_kv, ns_base, d_qpos, d_kvpos,
                    tc.window, kq_scale, d_sel, n_sel, d_mask, mask_words, d_part, d_pmd);
            else if (tc.fmt == kMlaLegacyQ4_0)
                baseline_mla_split_k<kMlaLegacyQ4_0><<<grid, 256, shm_b, st>>>(
                    d_qa, d_qp, d_kv, d_pe, n_head, tc.n_tok, tc.n_kv, ns_base, d_qpos, d_kvpos,
                    tc.window, kq_scale, d_sel, n_sel, d_mask, mask_words, d_part, d_pmd);
            else
                baseline_mla_split_k<kMlaLegacyF32><<<grid, 256, shm_b, st>>>(
                    d_qa, d_qp, d_kv, d_pe, n_head, tc.n_tok, tc.n_kv, ns_base, d_qpos, d_kvpos,
                    tc.window, kq_scale, d_sel, n_sel, d_mask, mask_words, d_part, d_pmd);
            mla_hmma_legacy_merge(d_part, d_pmd, tc.use_sinks ? d_sinks : nullptr,
                                  kv_lora, n_head, tc.n_tok, ns_base, d_out_base, st);
        };

        MlaHmmaLegacyArgs a;
        a.q_absorbed = d_qa;
        a.q_pe = d_qp;
        a.kv_cmpr = d_kv;
        a.k_pe = d_pe;
        a.kv_format = tc.fmt;
        a.kv_lora = kv_lora;
        a.n_rot = n_rot;
        a.n_head = n_head;
        a.n_tok = tc.n_tok;
        a.n_kv = tc.n_kv;
        a.n_kv_max = tc.n_kv;
        a.q_pos = d_qpos;
        a.kv_pos = d_kvpos;
        a.causal_window = tc.window;
        a.kq_scale = kq_scale;
        a.sel_slots = d_sel;
        a.n_sel = n_sel;
        a.sel_mask = d_mask;
        a.mask_words = mask_words;
        a.sinks = tc.use_sinks ? d_sinks : nullptr;
        a.part = d_part;
        a.pmd = d_pmd;
        a.latent_out = d_out_hmma;
        a.n_split = ns_hmma;

        auto run_hmma = [&] {
            const bool ok = (cc == 75) ? mla_hmma_legacy_partials_sm75(a, st)
                                       : mla_hmma_legacy_partials_sm70(a, st);
            if (ok) mla_hmma_legacy_merge(d_part, d_pmd, a.sinks, kv_lora, n_head, tc.n_tok, ns_hmma, d_out_hmma, st);
        };

        const double ms_base = bench_ms(run_base, 2, 8, st);
        const double ms_hmma = bench_ms(run_hmma, 3, 15, st);

        std::vector<float> got_h(static_cast<std::size_t>(n_head) * tc.n_tok * kv_lora);
        std::vector<float> got_b(got_h.size());
        CK_CUDA(cudaMemcpy(got_h.data(), d_out_hmma, got_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(got_b.data(), d_out_base, got_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats es = compare_vecs(got_h, got_b);
        const bool pass = (es.max_abs < 1e-3 && es.cosine >= 0.9999);
        if (!pass) all_ok = false;

        std::printf("  %-36s | %8.3f | %8.3f | %6.2fx | %10.3e | %10.7f | %s\n",
                    tc.name, ms_base, ms_hmma, ms_base / ms_hmma, es.max_abs, es.cosine,
                    pass ? "PASS" : "FAIL");

        CK_CUDA(cudaFree(d_qa));
        CK_CUDA(cudaFree(d_qp));
        CK_CUDA(cudaFree(d_kv));
        CK_CUDA(cudaFree(d_pe));
        CK_CUDA(cudaFree(d_qpos));
        CK_CUDA(cudaFree(d_kvpos));
        CK_CUDA(cudaFree(d_sinks));
        CK_CUDA(cudaFree(d_part));
        CK_CUDA(cudaFree(d_pmd));
        CK_CUDA(cudaFree(d_out_hmma));
        CK_CUDA(cudaFree(d_out_base));
        if (d_sel) CK_CUDA(cudaFree(d_sel));
        if (d_mask) CK_CUDA(cudaFree(d_mask));
    }
    return all_ok;
}

}  // namespace

int main() {
    int dev = 0;
    CK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK_CUDA(cudaGetDeviceProperties(&prop, dev));
    const int cc = prop.major * 10 + prop.minor;
    std::printf("Device %d: %s (sm_%d, %d SMs, %.1f GiB VRAM)\n",
                dev, prop.name, cc, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("Auto-detect: turing_tc=%d  volta=%d  mla_f16_supported=%d\n",
                legacy_tc_device_is_turing_tc(dev) ? 1 : 0,
                legacy_tc_device_is_volta(dev) ? 1 : 0,
                mla_hmma_legacy_supported(512, 64, 32, kMlaLegacyF16, dev) ? 1 : 0);

    if (cc != 70 && cc != 75) {
        std::printf("NOTE: current device is sm_%d; running Turing sm_75 PTX path check where supported.\n", cc);
    }
    const int run_cc = (cc == 70) ? 70 : 75;

    cudaStream_t st = nullptr;
    CK_CUDA(cudaStreamCreate(&st));
    legacy_tc_reset_stats();
    mla_hmma_legacy_reset_stats();

    const bool ok_pg = test_pgemm_accuracy(run_cc, st);
    bench_pgemm_speed(run_cc, st);
    const bool ok_mla = test_and_bench_mla(run_cc, st);

    const LegacyTcStats ps = legacy_tc_stats();
    const MlaHmmaLegacyStats ms = mla_hmma_legacy_stats();
    std::printf("\n=== Dispatch Telemetry ===\n");
    std::printf("  pgemm_tc_legacy: sm75_launches=%llu (ctas=%llu), sm70_launches=%llu (ctas=%llu)\n",
                static_cast<unsigned long long>(ps.sm75_launches),
                static_cast<unsigned long long>(ps.sm75_ctas),
                static_cast<unsigned long long>(ps.sm70_launches),
                static_cast<unsigned long long>(ps.sm70_ctas));
    std::printf("  mla_hmma_legacy: sm75_launches=%llu, sm70_launches=%llu, merge_launches=%llu\n",
                static_cast<unsigned long long>(ms.sm75_launches),
                static_cast<unsigned long long>(ms.sm70_launches),
                static_cast<unsigned long long>(ms.merge_launches));

    CK_CUDA(cudaStreamDestroy(st));
    const bool ok = ok_pg && ok_mla;
    std::printf("\nOVERALL: %s\n", ok ? "ALL TESTS PASSED" : "FAILED");
    return ok ? 0 : 1;
}
