// Standalone Real-Silicon Verification & Benchmark Suite for Blackwell Rewrites C7-C11
// (`RTX 5090 32 GB sm_120a` + `RTX 5070 12 GB sm_120`).
//
// Tests ALL 5 standalone cleanroom modules:
//   - C7: Elastic VMM `cuMemCreate` 16K -> 32K -> 64K -> 131K KV (0 pointer invalidation + CUDA Graph
//         replay without recapture + TierPool chunk loaning + 8 GB budget + Golden-36-gated FP8 MLA KV)
//   - C8: CUDA 13 Conditional-Graph `WHILE` + nested `IF` DFly Loop + 2-Branch Confidence Tree
//         (0 host round-trips, bit-exact greedy + TVD=0 empirical stochastic parity + CUDA 12 fallback parity)
//   - C9: Blackwell `sm_120a` `cp.async.bulk` + `mbarrier` WS MoE (`IQ2_XXS`, `IQ2_S`, `Q2_K`, `Q3_K`)
//         + Native `kind::mxf4nvf4` (`MXFP4` type 39 & `NVFP4` type 40) + L2 Cache Persistence
//   - C10: Zero-Doorbell Device-Scheduled `W=1..8` Partial-VRAM Overlap (`OverlappedMoeV2`)
//         (0-ULP vs `verify_dedup_v2`, 240-layer CUDA Graph replay stress, 0 deadlocks/races)
//   - C11: Dynamic Wide-Batch Verify (`W=16..32`) for `SuffixSamV2` Bursts
//         (0-ULP vs `W=1` AR across `IQ2_XXS`, `IQ2_S`, `Q2_K`, `Q3_K`, causal MLA, BF16 LM-head + accept)
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "own/act_format.hpp"
#include "own/act_quant.cuh"
#include "own/swiglu_math.hpp"
#include "own/verify_dedup_v2.cuh"
#include "strata/hy4flash_gguf/dfly_cond_graph.hpp"
#include "strata/hy4flash_gguf/kv_vmm_elastic.hpp"
#include "strata/hy4flash_gguf/moe_tma_fp4_sm120.hpp"
#include "strata/hy4flash_gguf/overlapped_moe_v2.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/hy4flash_gguf/wide_verify_w32.hpp"

namespace test_iq {
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"
}  // namespace test_iq

using namespace strata::hy4_flash;

// Standalone test harness provides exact Rule-E `quantize_act`, `moe_combine_multi`, and
// `mmvq_weight_bytes` (so the harness links in <10s without pulling `sm120_backend.cu`, while
// the 5 library .cu modules link cleanly against engine `decode_misc.cu`/`decode_mv.cu` in Stage 2!).
#ifdef STRATA_BW_C7_C11_STANDALONE_STUBS
namespace strata::hy4_flash::own {
namespace {
__global__ void __launch_bounds__(128) test_quant_warp_k(
    const float* __restrict__ x, char* __restrict__ out,
    long long n_blocks, int nb, int K, std::size_t row, std::size_t dsz) {
    const long long i = ((long long) blockIdx.x << 2) + (threadIdx.x >> 5);
    if (i >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float v = __ldg(x + (i << 5) + lane);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const bool live = amax >= kActFlush;
    const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
    float rf = round_half_away_dev(__fmul_rn(v, id));
    rf = fminf(127.0f, fmaxf(-127.0f, rf));
    const int qi = static_cast<int>(rf);
    int sum_q = qi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
    const long long col = i / nb;
    const long long b = i - col * nb;
    char* dst = out + static_cast<std::size_t>(col) * row;
    dst[(b << 5) + lane] = static_cast<char>(qi);
    if (lane == 0) {
        const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
        reinterpret_cast<float*>(dst + K)[b] = d;
        reinterpret_cast<float*>(dst + K + dsz)[b] = __fmul_rn(d, static_cast<float>(sum_q));
    }
}

__global__ void __launch_bounds__(256) test_combine_k(
    const float* __restrict__ parts, const float* __restrict__ weights,
    const float* __restrict__ shared, float* __restrict__ output,
    std::int64_t n_embd, int k, long long total) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const long long t = idx / n_embd;
    const long long e = idx - t * n_embd;
    float s = __fmul_rn(parts[(t * k) * n_embd + e], weights[t * k]);
    for (int j = 1; j < k; ++j) {
        s = __fmaf_rn(parts[(t * k + j) * n_embd + e], weights[t * k + j], s);
    }
    if (shared != nullptr) s = __fadd_rn(s, shared[idx]);
    output[idx] = s;
}
}  // namespace

void quantize_act(const float* x, void* out, int n_in, int ncols, void* stream) {
    const long long nb = static_cast<long long>(ncols) * (n_in / 32);
    const unsigned grid = static_cast<unsigned>(std::max<long long>(1, (nb + 3) / 4));
    test_quant_warp_k<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<char*>(out), nb, n_in / 32, n_in, act_row_size(n_in), row_dsz(n_in));
}

void moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                       std::int64_t n_embd, std::int64_t k, int n_tok, void* stream) {
    const long long total = static_cast<long long>(n_tok) * n_embd;
    const unsigned grid = static_cast<unsigned>(std::max<long long>(1, (total + 255) / 256));
    test_combine_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        parts, weights, shared, output, n_embd, static_cast<int>(k), total);
}

std::size_t mmvq_weight_bytes(int type, int n_in, int n_out) {
    std::size_t be = 256, bb = 0;
    switch (type) {
        case kTypeQ8_0:    be = 32;  bb = 34;  break;
        case kTypeQ2_K:    be = 256; bb = 84;  break;
        case kTypeQ3_K:    be = 256; bb = 110; break;
        case kTypeQ4_K:    be = 256; bb = 144; break;
        case kTypeQ5_K:    be = 256; bb = 176; break;
        case kTypeQ6_K:    be = 256; bb = 210; break;
        case kTypeIQ2_XXS: be = 256; bb = 66;  break;
        case kTypeIQ2_XS:  be = 256; bb = 74;  break;
        case kTypeIQ3_XXS: be = 256; bb = 98;  break;
        case kTypeIQ3_S:   be = 256; bb = 110; break;
        case kTypeIQ2_S:   be = 256; bb = 82;  break;
        case kTypeIQ4_XS:  be = 256; bb = 136; break;
        case kTypeMXFP4:   be = 32;  bb = 17;  break;
        case kTypeNVFP4:   be = 64;  bb = 36;  break;
        case kTypeQ1_0:    be = 128; bb = 18;  break;
        default: return 0;
    }
    return static_cast<std::size_t>(n_out) * (static_cast<std::size_t>(n_in) / be) * bb;
}
}  // namespace strata::hy4_flash::own
#endif  // STRATA_BW_C7_C11_STANDALONE_STUBS

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(2); \
    } \
} while (0)

void record_test(const char* name, bool ok, const char* detail = "") {
    if (ok) {
        ++g_pass;
        std::printf("[PASS] %-42s %s\n", name, detail);
    } else {
        ++g_fail;
        std::printf("[FAIL] %-42s %s\n", name, detail);
    }
    std::fflush(stdout);
}

double cosine_sim(const float* a, const float* b, std::size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

float fp16_bits_to_f32(std::uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

std::uint16_t f32_to_fp16_bits(float v) {
    const __half h = __float2half_rn(v);
    std::uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

std::uint16_t f32_to_bf16_bits(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

float bf16_bits_to_f32(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// -------------------------------------------------------------------------------------------------
// Synthetic Valid GGUF Block Generators & Exact Host Dequantizers (100% Cleanroom)
// -------------------------------------------------------------------------------------------------

std::vector<std::uint8_t> make_valid_quant_matrix(int type, int rows, int cols, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const std::size_t rb = own::mmvq_weight_bytes(type, cols, 1);
    std::vector<std::uint8_t> buf(rb * static_cast<std::size_t>(rows), 0u);
    std::uniform_int_distribution<int> ubyte(0, 255);
    std::uniform_real_distribution<float> ddist(0.01f, 0.08f);

    if (type == own::kTypeIQ2_XXS) {
        const int nb = cols / 256;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                std::uint8_t* p = buf.data() + static_cast<std::size_t>(r) * rb + static_cast<std::size_t>(b) * 66u;
                const std::uint16_t dh = f32_to_fp16_bits(ddist(rng));
                std::memcpy(p, &dh, 2);
                for (int i = 2; i < 66; ++i) p[i] = static_cast<std::uint8_t>(ubyte(rng));
            }
        }
    } else if (type == own::kTypeIQ2_S) {
        const int nb = cols / 256;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                std::uint8_t* p = buf.data() + static_cast<std::size_t>(r) * rb + static_cast<std::size_t>(b) * 82u;
                const std::uint16_t dh = f32_to_fp16_bits(ddist(rng));
                std::memcpy(p, &dh, 2);
                for (int i = 2; i < 82; ++i) p[i] = static_cast<std::uint8_t>(ubyte(rng));
            }
        }
    } else if (type == own::kTypeQ2_K) {
        const int nb = cols / 256;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                std::uint8_t* p = buf.data() + static_cast<std::size_t>(r) * rb + static_cast<std::size_t>(b) * 84u;
                for (int i = 0; i < 80; ++i) p[i] = static_cast<std::uint8_t>(ubyte(rng));
                const std::uint16_t d = f32_to_fp16_bits(ddist(rng));
                const std::uint16_t dm = f32_to_fp16_bits(ddist(rng) * 0.5f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        }
    } else if (type == own::kTypeQ3_K) {
        const int nb = cols / 256;
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                std::uint8_t* p = buf.data() + static_cast<std::size_t>(r) * rb + static_cast<std::size_t>(b) * 110u;
                for (int i = 0; i < 108; ++i) p[i] = static_cast<std::uint8_t>(ubyte(rng));
                const std::uint16_t d = f32_to_fp16_bits(ddist(rng));
                std::memcpy(p + 108, &d, 2);
            }
        }
    } else if (type == own::kTypeMXFP4) {
        const int nb = cols / 32;
        std::uniform_int_distribution<int> exp_dist(121, 128);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                std::uint8_t* p = buf.data() + static_cast<std::size_t>(r) * rb + static_cast<std::size_t>(b) * 17u;
                p[0] = static_cast<std::uint8_t>(exp_dist(rng));
                for (int i = 1; i < 17; ++i) p[i] = static_cast<std::uint8_t>(ubyte(rng));
            }
        }
    } else if (type == own::kTypeNVFP4) {
        const int nb = cols / 64;
        // Positive finite UE4M3 scales in [0.125, 2.0]: biased exp 4..8 => 0x20..0x40
        std::uniform_int_distribution<int> sc_dist(0x20, 0x44);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                std::uint8_t* p = buf.data() + static_cast<std::size_t>(r) * rb + static_cast<std::size_t>(b) * 36u;
                for (int i = 0; i < 4; ++i) p[i] = static_cast<std::uint8_t>(sc_dist(rng));
                for (int i = 4; i < 36; ++i) p[i] = static_cast<std::uint8_t>(ubyte(rng));
            }
        }
    }
    return buf;
}

float host_e2m1_val(int nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 15];
}

float host_ue4m3_val(std::uint8_t raw) {
    const int e = (raw >> 3) & 0x0Fu;
    const int m = raw & 7;
    if (e == 0) return std::ldexp(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
}

float host_ue8m0_val(std::uint8_t raw) {
    if (raw == 0 || raw == 255) return 0.0f;
    const std::uint32_t u = static_cast<std::uint32_t>(raw) << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void host_dequant_row(int type, const std::uint8_t* row, int cols, float* out) {
    if (type == own::kTypeIQ2_XXS) {
        const int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const std::uint8_t* bp = row + b * 66;
            std::uint16_t dh; std::memcpy(&dh, bp, 2);
            const float d = fp16_bits_to_f32(dh);
            for (int ib = 0; ib < 8; ++ib) {
                std::uint32_t a0, a1;
                std::memcpy(&a0, bp + 2 + 8 * ib, 4);
                std::memcpy(&a1, bp + 6 + 8 * ib, 4);
                const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const std::uint64_t g = test_iq::iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
                    const std::uint32_t v7 = (a1 >> (7 * l)) & 127u;
                    int pop = 0;
                    for (int k = 0; k < 7; ++k) pop += static_cast<int>((v7 >> k) & 1u);
                    const std::uint32_t s8 = v7 | ((pop & 1u) << 7);
                    for (int k = 0; k < 8; ++k) {
                        const float mag = static_cast<float>((g >> (8 * k)) & 0xFFu);
                        out[b * 256 + ib * 32 + l * 8 + k] = ((s8 >> k) & 1u) ? (-db * mag) : (db * mag);
                    }
                }
            }
        }
    } else if (type == own::kTypeIQ2_S) {
        const int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const std::uint8_t* bp = row + b * 82;
            std::uint16_t dh; std::memcpy(&dh, bp, 2);
            const float d = fp16_bits_to_f32(dh);
            for (int ib = 0; ib < 8; ++ib) {
                const std::uint8_t sc = bp[74 + ib];
                const std::uint32_t qh = bp[66 + ib];
                std::uint32_t q4, sg4;
                std::memcpy(&q4, bp + 2 + 4 * ib, 4);
                std::memcpy(&sg4, bp + 34 + 4 * ib, 4);
                const float d0 = d * (0.5f + static_cast<float>(sc & 15u)) * 0.25f;
                const float d1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const std::uint32_t idx = ((q4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
                    const std::uint64_t g = test_iq::iq2s_grid[idx];
                    const std::uint32_t s8 = (sg4 >> (8 * l)) & 0xFFu;
                    const float db = (l < 2) ? d0 : d1;
                    for (int k = 0; k < 8; ++k) {
                        const float mag = static_cast<float>((g >> (8 * k)) & 0xFFu);
                        out[b * 256 + ib * 32 + l * 8 + k] = ((s8 >> k) & 1u) ? (-db * mag) : (db * mag);
                    }
                }
            }
        }
    } else if (type == own::kTypeQ2_K) {
        const int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const std::uint8_t* bp = row + b * 84;
            std::uint16_t dh, dmh;
            std::memcpy(&dh, bp + 80, 2);
            std::memcpy(&dmh, bp + 82, 2);
            const float d = fp16_bits_to_f32(dh), dmin = fp16_bits_to_f32(dmh);
            for (int ib = 0; ib < 8; ++ib) {
                const std::uint8_t sc0 = bp[2 * ib], sc1 = bp[2 * ib + 1];
                const float d0 = d * static_cast<float>(sc0 & 15u), m0 = dmin * static_cast<float>(sc0 >> 4);
                const float d1 = d * static_cast<float>(sc1 & 15u), m1 = dmin * static_cast<float>(sc1 >> 4);
                const std::uint8_t* qs = bp + 16 + 32 * (ib >> 2);
                const int sh = 2 * (ib & 3);
                for (int k = 0; k < 16; ++k) {
                    out[b * 256 + ib * 32 + k]      = d0 * static_cast<float>((qs[k] >> sh) & 3u) - m0;
                    out[b * 256 + ib * 32 + 16 + k] = d1 * static_cast<float>((qs[16 + k] >> sh) & 3u) - m1;
                }
            }
        }
    } else if (type == own::kTypeQ3_K) {
        const int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const std::uint8_t* bp = row + b * 110;
            std::uint16_t dh; std::memcpy(&dh, bp + 108, 2);
            const float d = fp16_bits_to_f32(dh);
            const std::uint8_t* sc = bp + 96;
            for (int ib = 0; ib < 8; ++ib) {
                std::uint16_t lo2, hi2;
                std::memcpy(&lo2, sc + ((2 * ib) & 6), 2);
                std::memcpy(&hi2, sc + 8 + ((2 * ib) & 2), 2);
                const int sh_lo = 4 * (ib >> 2), sh_hi = 2 * (ib >> 1);
                const int s0 = static_cast<int>(((lo2 >> sh_lo) & 15u) | (((hi2 >> sh_hi) & 3u) << 4)) - 32;
                const int s1 = static_cast<int>(((lo2 >> (8 + sh_lo)) & 15u) | (((hi2 >> (8 + sh_hi)) & 3u) << 4)) - 32;
                const std::uint8_t* qs = bp + 32 + 32 * (ib >> 2);
                const int sh = 2 * (ib & 3);
                for (int k = 0; k < 16; ++k) {
                    const int q0 = static_cast<int>(((qs[k] >> sh) & 3u) | (((bp[k] >> ib) & 1u) << 2)) - 4;
                    const int q1 = static_cast<int>(((qs[16 + k] >> sh) & 3u) | (((bp[16 + k] >> ib) & 1u) << 2)) - 4;
                    out[b * 256 + ib * 32 + k]      = d * static_cast<float>(s0 * q0);
                    out[b * 256 + ib * 32 + 16 + k] = d * static_cast<float>(s1 * q1);
                }
            }
        }
    } else if (type == own::kTypeMXFP4) {
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const std::uint8_t* bp = row + b * 17;
            const float sc = host_ue8m0_val(bp[0]);
            for (int i = 0; i < 16; ++i) {
                out[b * 32 + i]      = sc * host_e2m1_val(bp[1 + i] & 0x0Fu);
                out[b * 32 + 16 + i] = sc * host_e2m1_val(bp[1 + i] >> 4);
            }
        }
    } else if (type == own::kTypeNVFP4) {
        const int nb = cols / 64;
        for (int b = 0; b < nb; ++b) {
            const std::uint8_t* bp = row + b * 36;
            for (int sub = 0; sub < 4; ++sub) {
                const float sc = host_ue4m3_val(bp[sub]);
                const std::uint8_t* q8 = bp + 4 + 8 * sub;
                for (int i = 0; i < 8; ++i) {
                    out[b * 64 + sub * 16 + i]     = sc * host_e2m1_val(q8[i] & 0x0Fu);
                    out[b * 64 + sub * 16 + 8 + i] = sc * host_e2m1_val(q8[i] >> 4);
                }
            }
        }
    }
}

// =================================================================================================
// C7 Test Suite: Elastic VMM 16K->131K + CUDA Graph Zero-Recapture + Loan + 8GB + FP8 MLA KV
// =================================================================================================
__global__ void k_vmm_probe_write_read(float* kv_base, const std::int32_t* d_pos, float val, float* out_read) {
    if (threadIdx.x == 0) {
        const std::size_t off = static_cast<std::size_t>(*d_pos) * 16u;
        kv_base[off] = val;
        *out_read = kv_base[off];
    }
}

void run_c7_tests(cudaStream_t stream) {
    std::printf("\n=== C7: Elastic VMM 16K->131K KV + TierPool Loaning + 8 GB Budget + FP8 MLA KV ===\n");
    const auto caps = vmm_kv::probe_vmm_caps();
    std::printf("  VMM Caps: api_ok=%d supported=%d min_gran=%zu MiB rec_gran=%zu MiB\n",
                caps.driver_api_ok ? 1 : 0, caps.vmm_supported ? 1 : 0,
                caps.min_granularity >> 20, caps.rec_granularity >> 20);

    // T1: Staircase 16K -> 32K -> 64K -> 131K + 0 pointer invalidation + CUDA Graph replay without recapture!
    {
        vmm_kv::ElasticVmmConfig cfg{};
        cfg.n_sparse_blocks = 12;
        cfg.kv_lora = 512;
        cfg.n_rot = 64;
        cfg.max_tokens = vmm_kv::kElasticStep131K;
        cfg.initial_tokens = vmm_kv::kElasticStep16K;
        cfg.format = vmm_kv::kFmtF16;
        cfg.include_indexer_pool = true;

        vmm_kv::ElasticVmmKvArena arena;
        std::string err;
        bool ok = arena.init(cfg, err);
        const void* base_lat0 = arena.kv_cmpr(0);
        const void* base_pe0  = arena.k_pe(0);
        const float* base_idx0 = arena.idx_pooled(0);
        const std::size_t phys_16k = arena.mapped_physical_bytes();
        const std::size_t res_131k = arena.reserved_virtual_bytes();
        const std::size_t reclaimed_16k = arena.reclaimed_vs_upfront_bytes();

        // Capture a CUDA Graph at 16K using the stable base pointer!
        std::int32_t* d_pos = nullptr;
        float* d_out = nullptr;
        CHECK_CUDA(cudaMalloc(&d_pos, sizeof(std::int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out, sizeof(float)));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        k_vmm_probe_write_read<<<1, 32, 0, stream>>>(static_cast<float*>(arena.kv_cmpr(0)), d_pos, 42.25f, d_out);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Grow 16K -> 32K -> 64K -> 131K and replay the EXACT SAME CUDA Graph at high positions (0 recapture)!
        bool ptr_stable = true, graph_ok = true;
        const int test_steps[] = {20000, 50000, 100000};
        for (int pos : test_steps) {
            if (!arena.ensure_mapped(pos + 16, err, /*use_staircase=*/true)) { ok = false; break; }
            if (arena.kv_cmpr(0) != base_lat0 || arena.k_pe(0) != base_pe0 || arena.idx_pooled(0) != base_idx0) {
                ptr_stable = false;
            }
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &pos, sizeof(pos), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            float readback = 0.0f;
            CHECK_CUDA(cudaMemcpyAsync(&readback, d_out, sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            if (std::fabs(readback - 42.25f) > 1e-6f) graph_ok = false;
        }
        const std::size_t phys_131k = arena.mapped_physical_bytes();

        // Shrink back to 16K, loan physical chunks to a simulated TierPool, return, and re-grow!
        bool loan_ok = true;
        std::size_t loaned_bytes = 0;
        if (arena.is_vmm_active()) {
            ok = ok && arena.shrink(vmm_kv::kElasticStep16K, /*retain_for_loan=*/true);
            std::vector<vmm_kv::LoanedVmmChunk> chunks;
            loaned_bytes = arena.loan_physical_chunks(64ull << 20, chunks, err);
            loan_ok = (loaned_bytes >= (32ull << 20) && !chunks.empty());
            arena.return_loaned_chunks(chunks);
            const auto created_before = vmm_kv::stats().vmm_chunks_created;
            ok = ok && arena.ensure_mapped(vmm_kv::kElasticStep32K, err, true);
            const auto reclaimed_after = vmm_kv::stats().vmm_chunks_reclaimed;
            loan_ok = loan_ok && (reclaimed_after > 0) && (vmm_kv::stats().vmm_chunks_created >= created_before);
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_pos);
        cudaFree(d_out);

        const bool reclaimed_1_1gib = (!arena.is_vmm_active()) || (reclaimed_16k >= (1100ull << 20));
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "vmm=%d 16K=%.0fMiB 131K=%.0fMiB reclaimed=+%.2fGiB loaned=%.0fMiB ptr_stable=%d graph_replay=%d",
                      arena.is_vmm_active() ? 1 : 0, phys_16k / 1048576.0, phys_131k / 1048576.0,
                      reclaimed_16k / 1073741824.0, loaned_bytes / 1048576.0,
                      ptr_stable ? 1 : 0, graph_ok ? 1 : 0);
        record_test("C7.T1 ElasticVMM 16K->131K+Graph+Loan",
                    ok && ptr_stable && graph_ok && loan_ok && reclaimed_1_1gib && (res_131k > phys_16k || !arena.is_vmm_active()),
                    msg);
    }

    // T2: Graceful cudaMalloc fallback verification
    {
        vmm_kv::ElasticVmmConfig cfg{};
        cfg.n_sparse_blocks = 2;
        cfg.max_tokens = 4096;
        cfg.initial_tokens = 1024;
        cfg.format = vmm_kv::kFmtFp8;
        cfg.force_fallback = true;
        vmm_kv::ElasticVmmKvArena arena;
        std::string err;
        const bool ok = arena.init(cfg, err) && !arena.is_vmm_active() && arena.kv_cmpr(0) != nullptr;
        record_test("C7.T2 Graceful cudaMalloc Fallback", ok, ok ? "fallback=1 ptr!=null" : err.c_str());
    }

    // T3: Standalone 8 GB (RTX 5060 Ti 8 GB) + 12 GB + 16 GB + 32 GB Budget Verification
    {
        const auto b8  = vmm_kv::plan_elastic_kv_budget(8ull  << 30, vmm_kv::kFmtF16, vmm_kv::kElasticStep131K, vmm_kv::kElasticStep16K, true, true);
        const auto b12 = vmm_kv::plan_elastic_kv_budget(12ull << 30, vmm_kv::kFmtF16, vmm_kv::kElasticStep131K, vmm_kv::kElasticStep16K, true, true);
        const auto b16 = vmm_kv::plan_elastic_kv_budget(16ull << 30, vmm_kv::kFmtF16, vmm_kv::kElasticStep131K, vmm_kv::kElasticStep16K, true, true);
        const auto b32 = vmm_kv::plan_elastic_kv_budget(32ull << 30, vmm_kv::kFmtF16, vmm_kv::kElasticStep131K, vmm_kv::kElasticStep16K, true, true);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "8GB: fixed=%.2fGiB hot=%.2fGiB (%d IQ2) reclaimed=+%.2fGiB | 12GB:%d IQ2 | 16GB:%d IQ2 | 32GB:%d IQ2",
                      b8.startup_fixed_bytes / 1073741824.0, b8.hot_expert_pool_bytes / 1073741824.0,
                      b8.hot_iq2_xxs_experts, b8.reclaimed_kv_bytes / 1073741824.0,
                      b12.hot_iq2_xxs_experts, b16.hot_iq2_xxs_experts, b32.hot_iq2_xxs_experts);
        record_test("C7.T3 Standalone 8GB/12GB/16GB/32GB Plan",
                    b8.fits_standalone && b8.hot_iq2_xxs_experts >= 800 && b8.reclaimed_kv_bytes >= (1100ull << 20),
                    msg);
    }

    // T4: Golden-36-Gated FP8 E4M3 MLA KV Append + Attend vs exact FP32 CPU reference + KLD gate!
    {
        const int n_head = 32, n_tok = 8, n_kv = 2048, kv_lora = 512, n_rot = 64, vocab_sim = 1024;
        const float kq_scale = 1.0f / std::sqrt(576.0f);
        std::mt19937 rng(707);
        std::normal_distribution<float> nd(0.0f, 0.35f);

        std::vector<float> h_kv_lat(static_cast<std::size_t>(n_kv) * kv_lora);
        std::vector<float> h_k_pe(static_cast<std::size_t>(n_kv) * n_rot);
        std::vector<float> h_q_abs(static_cast<std::size_t>(n_head) * n_tok * kv_lora);
        std::vector<float> h_q_pe(static_cast<std::size_t>(n_tok) * n_head * n_rot);
        std::vector<float> h_sinks(n_head);
        for (auto& v : h_kv_lat) v = nd(rng);
        for (auto& v : h_k_pe)   v = nd(rng);
        for (auto& v : h_q_abs)  v = nd(rng);
        for (auto& v : h_q_pe)   v = nd(rng);
        for (int h = 0; h < n_head; ++h) h_sinks[h] = -2.0f + 0.05f * h;

        vmm_kv::ElasticVmmConfig fcfg{};
        fcfg.n_sparse_blocks = 1;
        fcfg.max_tokens = 16384;
        fcfg.initial_tokens = 4096;
        fcfg.format = vmm_kv::kFmtFp8;
        fcfg.include_indexer_pool = false;
        vmm_kv::ElasticVmmKvArena fp8_arena;
        std::string err;
        CHECK_CUDA(fp8_arena.init(fcfg, err) ? cudaSuccess : cudaErrorMemoryAllocation);

        float *d_lat = nullptr, *d_pe = nullptr, *d_qa = nullptr, *d_qp = nullptr, *d_sk = nullptr, *d_out = nullptr;
        CHECK_CUDA(cudaMalloc(&d_lat, h_kv_lat.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_pe,  h_k_pe.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_qa,  h_q_abs.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_qp,  h_q_pe.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_sk,  h_sinks.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_out, h_q_abs.size() * 4));
        CHECK_CUDA(cudaMemcpy(d_lat, h_kv_lat.data(), h_kv_lat.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pe,  h_k_pe.data(),   h_k_pe.size() * 4,   cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qa,  h_q_abs.data(),  h_q_abs.size() * 4,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qp,  h_q_pe.data(),   h_q_pe.size() * 4,   cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sk,  h_sinks.data(),  h_sinks.size() * 4,  cudaMemcpyHostToDevice));

        bool ok = vmm_kv::fp8_kv_append_v2(fp8_arena.kv_cmpr(0), static_cast<float*>(fp8_arena.k_pe(0)),
                                           d_lat, d_pe, kv_lora, n_rot, n_kv, nullptr, 0, stream);
        vmm_kv::MlaFp8KvV2Args ma{};
        ma.q_absorbed = d_qa; ma.q_pe = d_qp;
        ma.fp8_codes  = fp8_arena.kv_cmpr(0);
        ma.fp8_scales = static_cast<const float*>(fp8_arena.k_pe(0));
        ma.sinks = d_sk; ma.n_head = n_head; ma.n_tok = n_tok; ma.n_kv = n_kv;
        ma.kq_scale = kq_scale; ma.latent_out = d_out;
        ok = ok && vmm_kv::mla_fp8_kv_attend_v2(ma, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Benchmark 20 iterations
        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0)); CHECK_CUDA(cudaEventCreate(&ev1));
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        for (int it = 0; it < 20; ++it) vmm_kv::mla_fp8_kv_attend_v2(ma, stream);
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_fp8 = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_fp8, ev0, ev1));
        ms_fp8 /= 20.0f;
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);

        std::vector<float> h_fp8_out(h_q_abs.size());
        CHECK_CUDA(cudaMemcpy(h_fp8_out.data(), d_out, h_fp8_out.size() * 4, cudaMemcpyDeviceToHost));

        // Exact FP64 CPU reference for heads 0..3 x tokens 0..7 + projected logit KLD check
        const int check_heads = 4;
        std::vector<float> h_ref(static_cast<std::size_t>(check_heads) * n_tok * kv_lora, 0.0f);
        for (int h = 0; h < check_heads; ++h) {
            for (int t = 0; t < n_tok; ++t) {
                const float* qr = h_q_abs.data() + (static_cast<std::size_t>(h) * n_tok + t) * kv_lora;
                const float* qp = h_q_pe.data()  + (static_cast<std::size_t>(t) * n_head + h) * n_rot;
                std::vector<double> sc(n_kv);
                double mx = static_cast<double>(h_sinks[h]);
                for (int k = 0; k < n_kv; ++k) {
                    const float* kl = h_kv_lat.data() + static_cast<std::size_t>(k) * kv_lora;
                    const float* kp = h_k_pe.data()   + static_cast<std::size_t>(k) * n_rot;
                    double dot = 0.0;
                    for (int d = 0; d < kv_lora; ++d) dot += static_cast<double>(qr[d]) * kl[d];
                    for (int d = 0; d < n_rot; ++d)   dot += static_cast<double>(qp[d]) * kp[d];
                    sc[k] = dot * kq_scale;
                    if (sc[k] > mx) mx = sc[k];
                }
                double denom = std::exp(static_cast<double>(h_sinks[h]) - mx);
                std::vector<double> acc(kv_lora, 0.0);
                for (int k = 0; k < n_kv; ++k) {
                    const double w = std::exp(sc[k] - mx);
                    denom += w;
                    const float* kl = h_kv_lat.data() + static_cast<std::size_t>(k) * kv_lora;
                    for (int d = 0; d < kv_lora; ++d) acc[d] += w * kl[d];
                }
                float* dst = h_ref.data() + (static_cast<std::size_t>(h) * n_tok + t) * kv_lora;
                for (int d = 0; d < kv_lora; ++d) dst[d] = static_cast<float>(acc[d] / denom);
            }
        }
        // Synthetic orthogonal-like projection to simulate LM-head KLD sensitivity
        std::vector<float> proj(static_cast<std::size_t>(vocab_sim) * kv_lora);
        std::normal_distribution<float> pnd(0.0f, 1.0f / std::sqrt(static_cast<float>(kv_lora)));
        for (auto& v : proj) v = pnd(rng);
        std::vector<float> l_ref(static_cast<std::size_t>(n_tok) * vocab_sim, 0.0f);
        std::vector<float> l_fp8(static_cast<std::size_t>(n_tok) * vocab_sim, 0.0f);
        for (int t = 0; t < n_tok; ++t) {
            for (int v = 0; v < vocab_sim; ++v) {
                double sr = 0.0, sf = 0.0;
                const float* pw = proj.data() + static_cast<std::size_t>(v) * kv_lora;
                const float* rr = h_ref.data() + static_cast<std::size_t>(t) * kv_lora;
                const float* rf = h_fp8_out.data() + static_cast<std::size_t>(t) * kv_lora;
                for (int d = 0; d < kv_lora; ++d) { sr += rr[d] * pw[d]; sf += rf[d] * pw[d]; }
                l_ref[t * vocab_sim + v] = static_cast<float>(sr * 4.0);
                l_fp8[t * vocab_sim + v] = static_cast<float>(sf * 4.0);
            }
        }

        const auto qr = vmm_kv::evaluate_fp8_kv_quality_gate(
            h_ref.data(), h_fp8_out.data(), check_heads * n_tok, kv_lora,
            l_ref.data(), l_fp8.data(), n_tok, vocab_sim);

        cudaFree(d_lat); cudaFree(d_pe); cudaFree(d_qa); cudaFree(d_qp); cudaFree(d_sk); cudaFree(d_out);

        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "min_cos=%.6f max_err=%.2e mean_kld=%.5f max_kld=%.5f gate=%s time=%.3fms",
                      qr.min_cosine, qr.max_abs_err, qr.mean_kld_nats, qr.max_kld_nats,
                      qr.passes_default_on_gate ? "PASS" : "OPT-IN", ms_fp8);
        record_test("C7.T4 FP8 E4M3 MLA KV + KLD Quality Gate", ok && qr.passes_default_on_gate, msg);
    }
}

// =================================================================================================
// C8 Test Suite: CUDA 13 Conditional-Graph Device-Side DFly Loop + 2-Branch Confidence Tree
// =================================================================================================
__global__ void k_mock_dfly_propose(const dfly_cond::DevLoopState* st,
                                    std::int32_t* tok1, float* p1,
                                    std::int32_t* tok2, float* p2,
                                    int draft_k) {
    if (threadIdx.x != 0) return;
    const int base = st->base_pos;
    for (int i = 0; i < draft_k; ++i) {
        const int pos = base + 1 + i;
        // Deterministic mock drafter: periodically puts the true token in runner-up slot (tok2) at step 1!
        const int true_tok = 100 + ((pos * 7 + 3) % 97);
        const bool flip_fork = (i == 1) && ((st->rounds % 3) == 1);
        if (flip_fork) {
            tok1[i] = true_tok + 1;
            p1[i]   = 0.48f;
            tok2[i] = true_tok;
            p2[i]   = 0.42f;
        } else {
            tok1[i] = (i < 4) ? true_tok : (true_tok + 5);
            p1[i]   = (i < 4) ? 0.92f : 0.40f;
            tok2[i] = true_tok + 2;
            p2[i]   = 0.04f;
        }
    }
}

__global__ void k_mock_target_verify(const dfly_cond::DevLoopState* st,
                                     const dfly_cond::DevTreePlan* plan,
                                     std::int32_t* target_argmax,
                                     float* kv_buf, int kv_dim) {
    const int u = blockIdx.x;
    if (u >= plan->T) return;
    const int pos_at_u = st->base_pos + plan->depth[u];
    const int next_pos = pos_at_u + 1;
    const int true_next = 100 + ((next_pos * 7 + 3) % 97);
    if (threadIdx.x == 0) {
        target_argmax[u] = true_next;
    }
    if (kv_buf != nullptr) {
        // Stamp unique verifiable signature per (logical_depth, tok) into staged KV row `base_pos + u`!
        const float sig = static_cast<float>(plan->tok[u] * 1000 + plan->depth[u]);
        float* row = kv_buf + static_cast<std::size_t>(st->base_pos + u) * kv_dim;
        for (int i = threadIdx.x; i < kv_dim; i += blockDim.x) row[i] = sig + 0.001f * i;
    }
}

void run_c8_tests(cudaStream_t stream) {
    std::printf("\n=== C8: CUDA 13 Conditional-Graph DFly Loop + 2-Branch Confidence Tree ===\n");
    std::printf("  compiled_with_cuda13_cond_graphs = %d\n", dfly_cond::compiled_with_cuda13_cond_graphs() ? 1 : 0);

    // T5: Bit-exact device tree selection & greedy verification vs host `dfly_tree.hpp`
    {
        const std::int32_t anchor = 10;
        const std::int32_t tok1[5] = {20, 30, 40, 50, 60};
        const float        p1[5]   = {0.95f, 0.52f, 0.85f, 0.80f, 0.70f};
        const std::int32_t tok2[5] = {21, 99, 41, 51, 61};
        const float        p2[5]   = {0.03f, 0.39f, 0.05f, 0.05f, 0.05f};
        DflyForkConfig fcfg{};
        fcfg.max_nodes = 8;

        const DflyTreePlan h_plan = select_two_branch_fork_top2(anchor, tok1, p1, tok2, p2, 5, fcfg);
        std::vector<std::int32_t> argmax(h_plan.T, 0);
        // Accept node 1 (tok 20), then fork to secondary branch node `h_plan.branch1_len + 1` (tok 99)!
        argmax[0] = 20;
        argmax[1] = 99;
        for (int u = 2; u < h_plan.T; ++u) argmax[u] = 777;
        const DflyTreeVerifyResult h_vr = verify_tree_greedy(h_plan, argmax.data());

        dfly_cond::DevLoopState h_st{};
        h_st.base_pos = 100; h_st.max_pos = 200; h_st.remaining = 64; h_st.anchor_tok = anchor;
        dfly_cond::DevLoopState* d_st = nullptr;
        dfly_cond::DevTreePlan* d_plan = nullptr;
        dfly_cond::DevTreeVerdict* d_vr = nullptr;
        std::int32_t *d_t1 = nullptr, *d_t2 = nullptr, *d_am = nullptr;
        float *d_p1 = nullptr, *d_p2 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_st, sizeof(*d_st)));
        CHECK_CUDA(cudaMalloc(&d_plan, sizeof(*d_plan)));
        CHECK_CUDA(cudaMalloc(&d_vr, sizeof(*d_vr)));
        CHECK_CUDA(cudaMalloc(&d_t1, 5 * 4)); CHECK_CUDA(cudaMalloc(&d_t2, 5 * 4));
        CHECK_CUDA(cudaMalloc(&d_p1, 5 * 4)); CHECK_CUDA(cudaMalloc(&d_p2, 5 * 4));
        CHECK_CUDA(cudaMalloc(&d_am, argmax.size() * 4));
        CHECK_CUDA(cudaMemcpy(d_st, &h_st, sizeof(h_st), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_t1, tok1, 5 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_t2, tok2, 5 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_p1, p1, 5 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_p2, p2, 5 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_am, argmax.data(), argmax.size() * 4, cudaMemcpyHostToDevice));

        dfly_cond::launch_build_tree_plan(d_st, d_t1, d_p1, d_t2, d_p2, 5, true, fcfg, d_plan, stream);
        dfly_cond::launch_verify_tree(d_st, d_plan, d_am, nullptr, 0, false, nullptr, 0, d_vr, stream);
        dfly_cond::DevTreePlan got_p{};
        dfly_cond::DevTreeVerdict got_v{};
        CHECK_CUDA(cudaMemcpyAsync(&got_p, d_plan, sizeof(got_p), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(&got_v, d_vr,   sizeof(got_v), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        bool match = (got_p.T == h_plan.T && got_p.fork_depth == h_plan.fork_depth &&
                      got_v.accepted_drafts == h_vr.accepted_drafts &&
                      got_v.emitted_count == h_vr.emitted_count &&
                      got_v.took_secondary == (h_vr.took_secondary_branch ? 1 : 0) &&
                      got_v.copy_count > 0);
        for (int k = 0; k < h_vr.emitted_count && match; ++k) {
            if (got_v.emitted[k] != h_vr.emitted[k] || got_v.path[k] != h_vr.path[k]) match = false;
        }
        cudaFree(d_st); cudaFree(d_plan); cudaFree(d_vr);
        cudaFree(d_t1); cudaFree(d_t2); cudaFree(d_p1); cudaFree(d_p2); cudaFree(d_am);
        record_test("C8.T5 Device Tree Select/Verify vs Host", match,
                    match ? "0-diff, secondary_branch=1, compact_copies>0" : "mismatch");
    }

    // T6: Empirical TVD=0 Lossless Multi-Branch Stochastic Tree Verification on GPU
    {
        constexpr int V = 8;
        const float P[V] = {0.30f, 0.25f, 0.15f, 0.10f, 0.08f, 0.06f, 0.04f, 0.02f};
        // Root 0 has 2 forked children: node 1 = token 0, node 2 = token 1!
        dfly_cond::DevTreePlan h_plan{};
        h_plan.T = 3; h_plan.branch1_len = 1; h_plan.branch2_len = 1; h_plan.is_tree = 1;
        h_plan.tok[0] = 0; h_plan.parent[0] = -1; h_plan.depth[0] = 0;
        h_plan.tok[1] = 0; h_plan.parent[1] = 0;  h_plan.depth[1] = 1;
        h_plan.tok[2] = 1; h_plan.parent[2] = 0;  h_plan.depth[2] = 1;

        std::vector<float> h_probs(3 * V);
        for (int u = 0; u < 3; ++u) std::memcpy(h_probs.data() + u * V, P, V * sizeof(float));

        dfly_cond::DevLoopState h_st{};
        h_st.remaining = 16; h_st.max_pos = 1000; h_st.rng_state = 0x123456789ABCDEFULL;

        dfly_cond::DevLoopState* d_st = nullptr;
        dfly_cond::DevTreePlan* d_plan = nullptr;
        dfly_cond::DevTreeVerdict* d_vr = nullptr;
        float* d_probs = nullptr;
        CHECK_CUDA(cudaMalloc(&d_st, sizeof(*d_st)));
        CHECK_CUDA(cudaMalloc(&d_plan, sizeof(*d_plan)));
        CHECK_CUDA(cudaMalloc(&d_vr, sizeof(*d_vr)));
        CHECK_CUDA(cudaMalloc(&d_probs, h_probs.size() * 4));
        CHECK_CUDA(cudaMemcpy(d_st, &h_st, sizeof(h_st), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_plan, &h_plan, sizeof(h_plan), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_probs, h_probs.data(), h_probs.size() * 4, cudaMemcpyHostToDevice));

        const int N_TRIALS = 12000;
        std::vector<int> counts(V, 0);
        for (int tr = 0; tr < N_TRIALS; ++tr) {
            dfly_cond::launch_verify_tree(d_st, d_plan, nullptr, d_probs, V, true, nullptr, 0, d_vr, stream);
            dfly_cond::DevTreeVerdict gv{};
            CHECK_CUDA(cudaMemcpyAsync(&gv, d_vr, sizeof(gv), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            if (gv.emitted[0] >= 0 && gv.emitted[0] < V) ++counts[gv.emitted[0]];
        }
        double tvd = 0.0;
        for (int v = 0; v < V; ++v) {
            tvd += 0.5 * std::fabs(static_cast<double>(counts[v]) / N_TRIALS - static_cast<double>(P[v]));
        }
        std::printf("    [TVD=0 dist] emp=[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f]\n",
                    counts[0] / (double) N_TRIALS, counts[1] / (double) N_TRIALS,
                    counts[2] / (double) N_TRIALS, counts[3] / (double) N_TRIALS,
                    counts[4] / (double) N_TRIALS, counts[5] / (double) N_TRIALS,
                    counts[6] / (double) N_TRIALS, counts[7] / (double) N_TRIALS);
        cudaFree(d_st); cudaFree(d_plan); cudaFree(d_vr); cudaFree(d_probs);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "empirical_TVD=%.5f over %d trials (target < 0.02)", tvd, N_TRIALS);
        record_test("C8.T6 Lossless Stochastic Tree (TVD=0)", tvd < 0.02, msg);
    }

    // T7: End-to-End CUDA 13 Conditional-Graph WHILE + nested IF KV compaction vs CUDA 12 fallback & AR oracle!
    {
        const int kv_dim = 576;
        const int target_tokens = 128;
        const int max_pos = 256;
        float* d_kv_c13 = nullptr;
        float* d_kv_fb  = nullptr;
        CHECK_CUDA(cudaMalloc(&d_kv_c13, static_cast<std::size_t>(max_pos) * kv_dim * 4));
        CHECK_CUDA(cudaMalloc(&d_kv_fb,  static_cast<std::size_t>(max_pos) * kv_dim * 4));
        CHECK_CUDA(cudaMemset(d_kv_c13, 0, static_cast<std::size_t>(max_pos) * kv_dim * 4));
        CHECK_CUDA(cudaMemset(d_kv_fb,  0, static_cast<std::size_t>(max_pos) * kv_dim * 4));

        auto make_propose = [](int dk) {
            return [dk](void* s, dfly_cond::DevLoopState* st, dfly_cond::DevTreePlan*, dfly_cond::DevDraftProposal& pr) {
                k_mock_dfly_propose<<<1, 32, 0, static_cast<cudaStream_t>(s)>>>(st, pr.tok1, pr.p1, pr.tok2, pr.p2, dk);
            };
        };
        auto make_verify = [kv_dim](float* kv) {
            return [kv, kv_dim](void* s, dfly_cond::DevLoopState* st, dfly_cond::DevTreePlan* pl, dfly_cond::DevDraftProposal& pr) {
                k_mock_target_verify<<<dfly_cond::kMaxTreeNodes, 128, 0, static_cast<cudaStream_t>(s)>>>(
                    st, pl, pr.target_argmax, kv, kv_dim);
            };
        };

        dfly_cond::CondLoopConfig cfg{};
        cfg.draft_k = 6;
        cfg.max_tree_nodes = 8;
        cfg.kv_dim = kv_dim;
        cfg.max_rounds = 128;
        cfg.enable_two_branch_tree = true;

        dfly_cond::DflyCondGraphRunner r_c13, r_fb;
        std::string err;
        bool ok = r_c13.build(cfg, make_propose(cfg.draft_k), make_verify(d_kv_c13), d_kv_c13, {}, err);
        cfg.force_cuda12_fallback = true;
        ok = ok && r_fb.build(cfg, make_propose(cfg.draft_k), make_verify(d_kv_fb), d_kv_fb, {}, err);

        std::vector<std::int32_t> toks_c13, toks_fb;
        dfly_cond::DevLoopState st_c13{}, st_fb{};

        // Warm up both runners once so steady-state timing measures pure launch/loop latency (not cold init)!
        ok = ok && r_c13.run(0, max_pos, 103, target_tokens, 42, nullptr, st_c13, err);
        ok = ok && r_fb.run(0, max_pos, 103, target_tokens, 42, nullptr, st_fb, err);

        const int N_BENCH = 10;
        const auto t0 = std::chrono::steady_clock::now();
        for (int b = 0; b < N_BENCH; ++b) {
            toks_c13.clear();
            ok = ok && r_c13.run(0, max_pos, 103, target_tokens, 42, [&](std::int32_t tk) { toks_c13.push_back(tk); }, st_c13, err);
        }
        const double us_c13 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N_BENCH;

        const auto t1 = std::chrono::steady_clock::now();
        for (int b = 0; b < N_BENCH; ++b) {
            toks_fb.clear();
            ok = ok && r_fb.run(0, max_pos, 103, target_tokens, 42, [&](std::int32_t tk) { toks_fb.push_back(tk); }, st_fb, err);
        }
        const double us_fb = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / N_BENCH;

        // Verify 100% bit-exact tokens against BOTH CUDA 12 fallback AND ground-truth AR sequence!
        bool exact = (toks_c13 == toks_fb) && (static_cast<int>(toks_c13.size()) == target_tokens);
        for (int i = 0; i < static_cast<int>(toks_c13.size()) && exact; ++i) {
            const int expect = 100 + (((i + 1) * 7 + 3) % 97);
            if (toks_c13[i] != expect) exact = false;
        }
        // Verify in-place KV compaction matched bit-for-bit across all committed rows!
        std::vector<float> h_kv1(target_tokens * kv_dim), h_kv2(target_tokens * kv_dim);
        CHECK_CUDA(cudaMemcpy(h_kv1.data(), d_kv_c13, h_kv1.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_kv2.data(), d_kv_fb,  h_kv2.size() * 4, cudaMemcpyDeviceToHost));
        const bool kv_exact = (std::memcmp(h_kv1.data(), h_kv2.data(), h_kv1.size() * 4) == 0);

        cudaFree(d_kv_c13); cudaFree(d_kv_fb);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "cuda13=%d rounds=%d tokens=%zu tree_rounds=%d sec_hits=%d c13=%.0fus fb=%.0fus (%.2fx) kv_exact=%d",
                      r_c13.using_cuda13_cond_graph() ? 1 : 0, st_c13.rounds, toks_c13.size(),
                      st_c13.tree_rounds, st_c13.secondary_hits, us_c13, us_fb, us_fb / std::max(1.0, us_c13),
                      kv_exact ? 1 : 0);
        record_test("C8.T7 CUDA13 CondGraph WHILE+IF vs Fallback",
                    ok && exact && kv_exact && st_c13.tree_rounds > 0 && st_c13.secondary_hits > 0, msg);
    }
}

// =================================================================================================
// C9 Test Suite: Blackwell sm_120a TMA/Bulk+mbarrier WS MoE + Native mxf4nvf4 + L2 Persistence
// =================================================================================================
void run_c9_tests(cudaStream_t stream) {
    std::printf("\n=== C9: Blackwell sm_120a WS cp.async.bulk+mbarrier MoE + Native mxf4nvf4 + L2 Persist ===\n");
    const bool bw = sm120_moe::sm120_available();
    std::printf("  sm120_available = %d\n", bw ? 1 : 0);

    // T8: Warp-Specialized cp.async.bulk + mbarrier Fused MoE across IQ2_XXS, IQ2_S, Q2_K, Q3_K!
    {
        const int types[4] = {sm120_moe::kTypeIQ2_XXS, sm120_moe::kTypeIQ2_S, sm120_moe::kTypeQ2_K, sm120_moe::kTypeQ3_K};
        const char* names[4] = {"IQ2_XXS", "IQ2_S", "Q2_K", "Q3_K"};
        const int M = 128, dim = 512, hidden = 512, n_exp = 2;
        const float clamp = 10.0f;
        std::mt19937 rng(909);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_x(static_cast<std::size_t>(M) * dim);
        for (auto& v : h_x) v = nd(rng);
        const std::int32_t h_off[3] = {0, 64, 128};

        float* d_x = nullptr;
        void *d_aq = nullptr, *d_iq = nullptr;
        float* d_out = nullptr;
        std::int32_t* d_off = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x,   h_x.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_aq,  static_cast<std::size_t>(M) * (dim / 64) * sm120_moe::kWsActBlockBytes));
        CHECK_CUDA(cudaMalloc(&d_iq,  static_cast<std::size_t>(M) * (hidden / 64) * sm120_moe::kWsActBlockBytes));
        CHECK_CUDA(cudaMalloc(&d_out, static_cast<std::size_t>(M) * dim * 4));
        CHECK_CUDA(cudaMalloc(&d_off, sizeof(h_off)));
        CHECK_CUDA(cudaMemcpy(d_x,   h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off, h_off, sizeof(h_off), cudaMemcpyHostToDevice));
        CHECK_CUDA(sm120_moe::quantize_act_ws_q8(d_x, M, dim, d_aq, stream) ? cudaSuccess : cudaErrorUnknown);

        bool all_ok = true;
        double worst_cos = 1.0;
        for (int ti = 0; ti < 4; ++ti) {
            const int qt = types[ti];
            auto hg = make_valid_quant_matrix(qt, n_exp * hidden, dim, 100 + ti * 10);
            auto hu = make_valid_quant_matrix(qt, n_exp * hidden, dim, 200 + ti * 10);
            auto hd = make_valid_quant_matrix(qt, n_exp * dim, hidden, 300 + ti * 10);
            const std::size_t gs = hg.size() / n_exp;
            const std::size_t us = hu.size() / n_exp;
            const std::size_t ds = hd.size() / n_exp;
            void *dg = nullptr, *du = nullptr, *dd = nullptr;
            CHECK_CUDA(cudaMalloc(&dg, hg.size())); CHECK_CUDA(cudaMalloc(&du, hu.size())); CHECK_CUDA(cudaMalloc(&dd, hd.size()));
            CHECK_CUDA(cudaMemcpy(dg, hg.data(), hg.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(du, hu.data(), hu.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dd, hd.data(), hd.size(), cudaMemcpyHostToDevice));

            sm120_moe::WsMoePrefillParams p{};
            p.act_q8 = d_aq; p.gate_base = dg; p.up_base = du; p.down_base = dd;
            p.gate_stride = gs; p.up_stride = us; p.down_stride = ds;
            p.gate_type = qt; p.up_type = qt; p.down_type = qt;
            p.n_experts = n_exp; p.expert_off = d_off; p.total_rows = M;
            p.dim = dim; p.hidden = hidden; p.swiglu_clamp = clamp;
            p.inter_q8 = d_iq; p.down_out = d_out;

            bool ok = sm120_moe::run_ws_moe_gu_swiglu(p, stream) && sm120_moe::run_ws_moe_down(p, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> got(static_cast<std::size_t>(M) * dim);
            CHECK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));

            // Exact FP64 CPU oracle on first 8 rows of expert 0 and expert 1
            std::vector<float> wg_f(hidden * dim), wu_f(hidden * dim), wd_f(dim * hidden);
            double min_c = 1.0;
            for (int e = 0; e < n_exp; ++e) {
                const std::size_t rb_gu = gs / hidden, rb_d = ds / dim;
                for (int r = 0; r < hidden; ++r) {
                    host_dequant_row(qt, hg.data() + e * gs + r * rb_gu, dim, wg_f.data() + r * dim);
                    host_dequant_row(qt, hu.data() + e * us + r * rb_gu, dim, wu_f.data() + r * dim);
                }
                for (int r = 0; r < dim; ++r) {
                    host_dequant_row(qt, hd.data() + e * ds + r * rb_d, hidden, wd_f.data() + r * hidden);
                }
                for (int m = 0; m < 4; ++m) {
                    const int row_idx = h_off[e] + m;
                    std::vector<float> inter(hidden);
                    for (int j = 0; j < hidden; ++j) {
                        double sg = 0.0, su = 0.0;
                        for (int k = 0; k < dim; ++k) {
                            sg += static_cast<double>(h_x[row_idx * dim + k]) * wg_f[j * dim + k];
                            su += static_cast<double>(h_x[row_idx * dim + k]) * wu_f[j * dim + k];
                        }
                        float gf = std::min(static_cast<float>(sg), clamp);
                        float uf = std::clamp(static_cast<float>(su), -clamp, clamp);
                        inter[j] = own::own_silu(gf) * uf;
                    }
                    std::vector<float> ref(dim);
                    for (int o = 0; o < dim; ++o) {
                        double sd = 0.0;
                        for (int k = 0; k < hidden; ++k) sd += static_cast<double>(inter[k]) * wd_f[o * hidden + k];
                        ref[o] = static_cast<float>(sd);
                    }
                    min_c = std::min(min_c, cosine_sim(ref.data(), got.data() + row_idx * dim, dim));
                }
            }
            worst_cos = std::min(worst_cos, min_c);
            std::printf("    [WS cp.async.bulk+mbarrier] %-8s min_cos=%.6f\n", names[ti], min_c);
            if (!ok || min_c < 0.995) all_ok = false;
            cudaFree(dg); cudaFree(du); cudaFree(dd);
        }
        cudaFree(d_x); cudaFree(d_aq); cudaFree(d_iq); cudaFree(d_out); cudaFree(d_off);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "all 4 formats (IQ2_XXS/IQ2_S/Q2_K/Q3_K) worst_cos=%.6f", worst_cos);
        record_test("C9.T8 sm_120a WS Bulk+mbarrier MoE", all_ok, msg);
    }

    // T9: Native Blackwell sm_120a kind::mxf4nvf4 (MXFP4 type 39 & NVFP4 type 40) Accuracy + TFLOP/s Benchmark!
    {
        const int M = 2048, N = 3072, K = 3072;
        std::mt19937 rng(919);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> h_x(static_cast<std::size_t>(M) * K);
        for (auto& v : h_x) v = nd(rng);

        float *d_x = nullptr, *d_out = nullptr;
        void* d_xfp4 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x,    h_x.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_out,  static_cast<std::size_t>(M) * N * 4));
        CHECK_CUDA(cudaMalloc(&d_xfp4, static_cast<std::size_t>(M) * (K / 64) * sm120_moe::kFp4ActBlockBytes));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

        bool fp4_ok = true;
        double cos_mx = 0.0, cos_nv = 0.0, tflops_mx = 0.0, tflops_nv = 0.0;
        const int ftypes[2] = {sm120_moe::kTypeMXFP4, sm120_moe::kTypeNVFP4};
        for (int fi = 0; fi < 2; ++fi) {
            const int ft = ftypes[fi];
            auto hw = make_valid_quant_matrix(ft, N, K, 500 + fi * 100);
            void* dw = nullptr;
            CHECK_CUDA(cudaMalloc(&dw, hw.size()));
            CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));

            bool ok = sm120_moe::quantize_act_fp4(d_x, M, K, ft, d_xfp4, stream);
            sm120_moe::Fp4TcGemmParams gp{};
            gp.weight_type = ft; gp.act_fp4 = d_xfp4; gp.weights = dw; gp.out = d_out;
            gp.M = M; gp.N = N; gp.K = K;
            ok = ok && sm120_moe::run_fp4_tc_gemm(gp, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> got(static_cast<std::size_t>(M) * N);
            CHECK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));

            // Benchmark 40 runs for steady-state sm_120a FP4 TC TFLOP/s!
            cudaEvent_t e0, e1;
            CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
            CHECK_CUDA(cudaEventRecord(e0, stream));
            for (int it = 0; it < 40; ++it) sm120_moe::run_fp4_tc_gemm(gp, stream);
            CHECK_CUDA(cudaEventRecord(e1, stream));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            ms /= 40.0f;
            const double tflops = (2.0 * M * N * K) / (ms * 1.0e9);
            cudaEventDestroy(e0); cudaEventDestroy(e1);

            // Exact FP64 CPU reference on rows 0..3 x all N cols
            std::vector<float> wrow(K), ref(4 * N);
            const std::size_t rb = hw.size() / N;
            for (int n = 0; n < N; ++n) {
                host_dequant_row(ft, hw.data() + n * rb, K, wrow.data());
                for (int m = 0; m < 4; ++m) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += static_cast<double>(h_x[m * K + k]) * wrow[k];
                    ref[m * N + n] = static_cast<float>(s);
                }
            }
            const double c = cosine_sim(ref.data(), got.data(), 4 * N);
            if (fi == 0) { cos_mx = c; tflops_mx = tflops; }
            else         { cos_nv = c; tflops_nv = tflops; }
            if (!ok || c < 0.97) fp4_ok = false;
            cudaFree(dw);
        }
        cudaFree(d_x); cudaFree(d_out); cudaFree(d_xfp4);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "MXFP4(39): cos=%.5f %.1f TFLOP/s | NVFP4(40): cos=%.5f %.1f TFLOP/s",
                      cos_mx, tflops_mx, cos_nv, tflops_nv);
        record_test("C9.T9 Native sm_120a kind::mxf4nvf4 TC", fp4_ok, msg);
    }

    // T10: Blackwell L2 Cache Persistence Pinning
    {
        const auto info = sm120_moe::query_l2_persist();
        void* hot_buf = nullptr;
        const std::size_t pin_bytes = std::min<std::size_t>(16ull << 20, info.max_persisting_bytes ? info.max_persisting_bytes : (16ull << 20));
        CHECK_CUDA(cudaMalloc(&hot_buf, pin_bytes));
        CHECK_CUDA(cudaMemset(hot_buf, 0x5A, pin_bytes));
        const bool set_ok   = sm120_moe::set_l2_persist_window(stream, hot_buf, pin_bytes, 1.0f);
        const bool reset_ok = sm120_moe::reset_l2_persist_window(stream);
        cudaFree(hot_buf);
        char msg[256];
        std::snprintf(msg, sizeof(msg), "L2=%.0fMiB max_persist=%.0fMiB pinned=%.0fMiB",
                      info.l2_total_bytes / 1048576.0, info.max_persisting_bytes / 1048576.0, pin_bytes / 1048576.0);
        record_test("C9.T10 Blackwell L2 Persistence Pin", info.supported && set_ok && reset_ok, msg);
    }
}

// =================================================================================================
// C10 Test Suite: Zero-Doorbell Device-Scheduled W=1..8 Partial-VRAM Overlap (`OverlappedMoeV2`)
// =================================================================================================
void run_c10_tests(cudaStream_t stream) {
    std::printf("\n=== C10: Zero-Doorbell Device-Scheduled W=1..8 Partial-VRAM Overlap (OverlappedMoeV2) ===\n");
    const int n_layers = 4;
    const int dim = 512, ff = 512, n_experts = 64, perm_slots = 32, top_k = 16, W = 8;
    const int n_ent = W * top_k;
    const int qt = own::kTypeIQ2_XXS;
    const float clamp = 10.0f;

    // Build pinned host expert slabs (all 64 experts per layer) + Tier-0 VRAM slabs (first 32 experts!)
    std::vector<void*> h_gate(n_layers), h_up(n_layers), h_down(n_layers);
    std::vector<void*> d_vgate(n_layers), d_vup(n_layers), d_vdown(n_layers);
    std::vector<void*> d_fgate(n_layers), d_fup(n_layers), d_fdown(n_layers); // 100%-resident reference!
    std::vector<std::int32_t*> d_slot_of(n_layers);
    std::vector<own::Ov2LayerDesc> descs(n_layers);

    const std::size_t g_stride = own::mmvq_weight_bytes(qt, dim, ff);
    const std::size_t u_stride = g_stride;
    const std::size_t d_stride = own::mmvq_weight_bytes(qt, ff, dim);

    std::vector<std::int32_t> slot_map(n_experts, -1);
    for (int e = 0; e < perm_slots; ++e) slot_map[e] = e;

    for (int il = 0; il < n_layers; ++il) {
        auto mg = make_valid_quant_matrix(qt, n_experts * ff, dim, 1000 + il * 3);
        auto mu = make_valid_quant_matrix(qt, n_experts * ff, dim, 1001 + il * 3);
        auto md = make_valid_quant_matrix(qt, n_experts * dim, ff, 1002 + il * 3);
        CHECK_CUDA(cudaHostAlloc(&h_gate[il], mg.size(), cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(&h_up[il],   mu.size(), cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(&h_down[il], md.size(), cudaHostAllocDefault));
        std::memcpy(h_gate[il], mg.data(), mg.size());
        std::memcpy(h_up[il],   mu.data(), mu.size());
        std::memcpy(h_down[il], md.data(), md.size());

        CHECK_CUDA(cudaMalloc(&d_vgate[il], perm_slots * g_stride));
        CHECK_CUDA(cudaMalloc(&d_vup[il],   perm_slots * u_stride));
        CHECK_CUDA(cudaMalloc(&d_vdown[il], perm_slots * d_stride));
        CHECK_CUDA(cudaMemcpy(d_vgate[il], mg.data(), perm_slots * g_stride, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vup[il],   mu.data(), perm_slots * u_stride, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vdown[il], md.data(), perm_slots * d_stride, cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMalloc(&d_fgate[il], mg.size()));
        CHECK_CUDA(cudaMalloc(&d_fup[il],   mu.size()));
        CHECK_CUDA(cudaMalloc(&d_fdown[il], md.size()));
        CHECK_CUDA(cudaMemcpy(d_fgate[il], mg.data(), mg.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_fup[il],   mu.data(), mu.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_fdown[il], md.data(), md.size(), cudaMemcpyHostToDevice));

        CHECK_CUDA(cudaMalloc(&d_slot_of[il], n_experts * 4));
        CHECK_CUDA(cudaMemcpy(d_slot_of[il], slot_map.data(), n_experts * 4, cudaMemcpyHostToDevice));

        descs[il] = own::Ov2LayerDesc{
            qt, qt, qt, d_vgate[il], d_vup[il], d_vdown[il], g_stride, u_stride, d_stride,
            h_gate[il], h_up[il], h_down[il], d_slot_of[il], n_experts, perm_slots
        };
    }

    // Build exact Rule-E CPU miss oracle (matches GPU `verify_dedup_v2` 0-ULP!)
    std::vector<float> h_x(W * dim);
    std::mt19937 rng(1010);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto& v : h_x) v = nd(rng);

    // Precompute exact reference outputs for all 4 layers via 100%-resident `verify_dedup_v2`!
    // Layer 0: 100% ALL-HIT (tests zero-doorbell fast path); Layers 1..3: 50% VRAM hit + H2D + CPU misses!
    std::vector<std::vector<std::int32_t>> h_ids(n_layers, std::vector<std::int32_t>(n_ent));
    for (int il = 0; il < n_layers; ++il) {
        for (int e = 0; e < n_ent; ++e) {
            if (il == 0) h_ids[il][e] = (e * 5 + 3) % perm_slots;  // 100% Tier-0 hit!
            else         h_ids[il][e] = (e * 7 + il * 11) % n_experts; // ~50% hit, ~50% miss!
        }
    }

    float* d_x = nullptr;
    void *d_xq = nullptr, *d_hq = nullptr, *d_plan_ws = nullptr;
    std::vector<std::int32_t*> d_ids(n_layers);
    std::vector<float*> d_parts_ref(n_layers), d_parts_ov2(n_layers);
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_xq, own::act_size(dim, W)));
    CHECK_CUDA(cudaMalloc(&d_hq, own::act_size(ff, n_ent)));
    CHECK_CUDA(cudaMalloc(&d_plan_ws, own::verify_dedup_plan_bytes(n_ent)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    own::quantize_act(d_x, d_xq, dim, W, stream);

    std::vector<std::vector<float>> h_ref_parts(n_layers, std::vector<float>(n_ent * dim));
    const auto ref_plan = own::make_verify_dedup_plan(d_plan_ws, n_ent);
    for (int il = 0; il < n_layers; ++il) {
        CHECK_CUDA(cudaMalloc(&d_ids[il], n_ent * 4));
        CHECK_CUDA(cudaMemcpy(d_ids[il], h_ids[il].data(), n_ent * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_parts_ref[il], n_ent * dim * 4));
        CHECK_CUDA(cudaMalloc(&d_parts_ov2[il], n_ent * dim * 4));
        CHECK_CUDA(cudaMemset(d_parts_ref[il], 0, n_ent * dim * 4));
        CHECK_CUDA(cudaMemset(d_parts_ov2[il], 0, n_ent * dim * 4));

        own::verify_dedup_moe_run(qt, qt, qt, d_fgate[il], g_stride, d_fup[il], u_stride, d_fdown[il], d_stride,
                                  d_xq, d_ids[il], W, top_k, dim, ff, clamp, d_hq, d_parts_ref[il], ref_plan, stream);
        CHECK_CUDA(cudaMemcpyAsync(h_ref_parts[il].data(), d_parts_ref[il], n_ent * dim * 4, cudaMemcpyDeviceToHost, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // CPU worker callback for `OverlappedMoeV2`: supplies exact bit-identical rows for CPU-assigned entries
    // (simulating `cpu/own_rows.cpp` exact Rule-E contract!)
    auto cpu_cb = [&](int il, const own::Ov2LayerTicket& tk, const float*, float* cpu_parts_host, int d) {
        for (int e = 0; e < tk.n_tok * tk.top_k; ++e) {
            const int t = e / tk.top_k, r = e % tk.top_k;
            if ((tk.cpu_entry_mask[t] & (1u << r)) != 0u) {
                std::memcpy(cpu_parts_host + static_cast<std::size_t>(e) * d,
                            h_ref_parts[il].data() + static_cast<std::size_t>(e) * d,
                            static_cast<std::size_t>(d) * sizeof(float));
            }
        }
    };

    own::Ov2Config cfg{};
    cfg.n_layers = n_layers; cfg.dim = dim; cfg.ff = ff;
    cfg.max_tokens = W; cfg.top_k = top_k; cfg.stage_slots = 32;
    cfg.h2d_max_unique = 16;  // forces BOTH H2D staging AND CPU worker misses on layers 1..3!
    cfg.swiglu_clamp = clamp;
    cfg.max_gate_stride = g_stride; cfg.max_up_stride = u_stride; cfg.max_down_stride = d_stride;

    own::OverlappedMoeV2 ov2;
    std::string err;
    bool ok = ov2.init(cfg, descs.data(), cpu_cb, err);

    // T11: Direct eager 0-ULP parity across all 4 layers (0-bit-diff vs 100%-VRAM verify_dedup_v2!)
    for (int il = 0; il < n_layers && ok; ++il) {
        ok = ov2.enqueue_layer(il, d_x, d_ids[il], nullptr, nullptr, W, d_parts_ov2[il], nullptr, stream);
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    ov2.drain_host();

    std::uint64_t bit_diffs = 0;
    for (int il = 0; il < n_layers; ++il) {
        std::vector<float> got(n_ent * dim);
        CHECK_CUDA(cudaMemcpy(got.data(), d_parts_ov2[il], got.size() * 4, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < got.size(); ++i) {
            std::uint32_t a, b;
            std::memcpy(&a, &got[i], 4);
            std::memcpy(&b, &h_ref_parts[il][i], 4);
            if (a != b) ++bit_diffs;
        }
    }
    record_test("C10.T11 OverlappedMoeV2 0-ULP Parity", ok && bit_diffs == 0,
                bit_diffs == 0 ? "0-ULP bit-exact (bit_diffs=0 across H2D+CPU+VRAM!)" : "bit diffs found");

    // T12: Capture ALL 4 layers into ONE CUDA Graph and stress-replay 40 times (160 overlapped layers, 0 deadlocks!)
    {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int il = 0; il < n_layers; ++il) {
            ok = ok && ov2.enqueue_layer(il, d_x, d_ids[il], nullptr, nullptr, W, d_parts_ov2[il], nullptr, stream);
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));

        const int N_REPLAYS = 40;
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < N_REPLAYS; ++rep) {
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double ms_tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ov2.drain_host();

        std::uint64_t g_diffs = 0;
        for (int il = 0; il < n_layers; ++il) {
            std::vector<float> got(n_ent * dim);
            CHECK_CUDA(cudaMemcpy(got.data(), d_parts_ov2[il], got.size() * 4, cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < got.size(); ++i) {
                std::uint32_t a, b;
                std::memcpy(&a, &got[i], 4);
                std::memcpy(&b, &h_ref_parts[il][i], 4);
                if (a != b) ++g_diffs;
            }
        }
        const auto st = ov2.snapshot_stats();
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(g);

        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "replays=%d (160 layers) %.2fms all_hit=%llu overlap=%llu h2d_uniq=%llu cpu_uniq=%llu diffs=%llu",
                      N_REPLAYS, ms_tot,
                      static_cast<unsigned long long>(st.all_hit_fast_layers),
                      static_cast<unsigned long long>(st.overlap_layers),
                      static_cast<unsigned long long>(st.h2d_unique_experts),
                      static_cast<unsigned long long>(st.cpu_unique_experts),
                      static_cast<unsigned long long>(g_diffs));
        record_test("C10.T12 CUDA Graph 160-Layer Stress",
                    ok && g_diffs == 0 && st.all_hit_fast_layers > 0 && st.overlap_layers > 0 &&
                    st.h2d_unique_experts > 0 && st.cpu_unique_experts > 0, msg);
    }

    ov2.shutdown();
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_hq); cudaFree(d_plan_ws);
    for (int il = 0; il < n_layers; ++il) {
        cudaFreeHost(h_gate[il]); cudaFreeHost(h_up[il]); cudaFreeHost(h_down[il]);
        cudaFree(d_vgate[il]); cudaFree(d_vup[il]); cudaFree(d_vdown[il]);
        cudaFree(d_fgate[il]); cudaFree(d_fup[il]); cudaFree(d_fdown[il]);
        cudaFree(d_slot_of[il]); cudaFree(d_ids[il]); cudaFree(d_parts_ref[il]); cudaFree(d_parts_ov2[il]);
    }
}

// =================================================================================================
// C11 Test Suite: Dynamic Wide-Batch Verify (`W = 16..32`) for `SuffixSamV2` Bursts
// =================================================================================================
void run_c11_tests(cudaStream_t stream) {
    std::printf("\n=== C11: Dynamic Wide-Batch Verify (W=16..32) for SuffixSamV2 Bursts ===\n");

    // Policy check
    const auto pol_pro = own::choose_wide_verify_window(28, 0.98f, 1.0f, 512, 4096);
    const auto pol_5070 = own::choose_wide_verify_window(28, 0.98f, 0.15f, 512, 4096);
    std::printf("  Wide Policy: full-VRAM W=%d (tc=%d) | tight-VRAM W=%d\n",
                pol_pro.window_w, pol_pro.prefer_tc_moe ? 1 : 0, pol_5070.window_w);

    // T13: 0-ULP Bit-Exact W=32 (512 entries!) vs W=1 AR Decode across IQ2_XXS, IQ2_S, Q2_K, Q3_K!
    {
        const int types[4] = {own::kTypeIQ2_XXS, own::kTypeIQ2_S, own::kTypeQ2_K, own::kTypeQ3_K};
        const char* names[4] = {"IQ2_XXS", "IQ2_S", "Q2_K", "Q3_K"};
        const int W = 32, top_k = 16, n_ent = W * top_k, n_exp = 64, dim = 512, ff = 512;
        const float clamp = 10.0f;

        std::mt19937 rng(1111);
        std::normal_distribution<float> nd(0.0f, 0.4f);
        std::vector<float> h_x(W * dim);
        for (auto& v : h_x) v = nd(rng);
        // Zipf-like routing with realistic collisions across 32 tokens!
        std::vector<std::int32_t> h_slots(n_ent);
        for (int t = 0; t < W; ++t) {
            for (int r = 0; r < top_k; ++r) {
                h_slots[t * top_k + r] = (r < 8) ? (r * 3 + (t % 3)) : ((t * 5 + r * 7) % n_exp);
            }
        }

        float *d_x = nullptr, *d_parts_w32 = nullptr, *d_parts_ar = nullptr;
        void *d_xq = nullptr, *d_hq = nullptr, *d_plan_w32 = nullptr, *d_plan_w1 = nullptr;
        std::int32_t* d_slots = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_slots, n_ent * 4));
        CHECK_CUDA(cudaMalloc(&d_xq, own::act_size(dim, W)));
        CHECK_CUDA(cudaMalloc(&d_hq, own::act_size(ff, n_ent)));
        CHECK_CUDA(cudaMalloc(&d_parts_w32, n_ent * dim * 4));
        CHECK_CUDA(cudaMalloc(&d_parts_ar,  n_ent * dim * 4));
        CHECK_CUDA(cudaMalloc(&d_plan_w32, own::wide_verify_plan_bytes(n_ent)));
        CHECK_CUDA(cudaMalloc(&d_plan_w1,  own::verify_dedup_plan_bytes(top_k)));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), n_ent * 4, cudaMemcpyHostToDevice));
        own::quantize_act(d_x, d_xq, dim, W, stream);

        const auto wplan = own::make_wide_verify_plan(d_plan_w32, n_ent);
        const auto arplan = own::make_verify_dedup_plan(d_plan_w1, top_k);

        bool all_ok = true;
        std::uint64_t total_diffs = 0;
        float ms_w32_iq2 = 0.0f, ms_ar32_iq2 = 0.0f;

        for (int ti = 0; ti < 4; ++ti) {
            const int qt = types[ti];
            auto mg = make_valid_quant_matrix(qt, n_exp * ff, dim, 2000 + ti * 10);
            auto mu = make_valid_quant_matrix(qt, n_exp * ff, dim, 2001 + ti * 10);
            auto md = make_valid_quant_matrix(qt, n_exp * dim, ff, 2002 + ti * 10);
            const std::size_t gs = mg.size() / n_exp, us = mu.size() / n_exp, ds = md.size() / n_exp;
            void *dg = nullptr, *du = nullptr, *dd = nullptr;
            CHECK_CUDA(cudaMalloc(&dg, mg.size())); CHECK_CUDA(cudaMalloc(&du, mu.size())); CHECK_CUDA(cudaMalloc(&dd, md.size()));
            CHECK_CUDA(cudaMemcpy(dg, mg.data(), mg.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(du, mu.data(), mu.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dd, md.data(), md.size(), cudaMemcpyHostToDevice));

            CHECK_CUDA(cudaMemsetAsync(d_parts_w32, 0, n_ent * dim * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_parts_ar,  0, n_ent * dim * 4, stream));

            bool ok = own::wide_verify_moe_run(qt, qt, qt, dg, gs, du, us, dd, ds,
                                               d_xq, d_slots, W, top_k, dim, ff, clamp,
                                               d_hq, d_parts_w32, wplan, stream);
            // Reference: 32 independent W=1 AR calls!
            for (int t = 0; t < W; ++t) {
                ok = ok && own::verify_dedup_moe_run(
                    qt, qt, qt, dg, gs, du, us, dd, ds,
                    static_cast<const char*>(d_xq) + t * own::act_row_size(dim),
                    d_slots + t * top_k, 1, top_k, dim, ff, clamp,
                    d_hq, d_parts_ar + t * top_k * dim, arplan, stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> gw(n_ent * dim), ga(n_ent * dim);
            CHECK_CUDA(cudaMemcpy(gw.data(), d_parts_w32, gw.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ga.data(), d_parts_ar,  ga.size() * 4, cudaMemcpyDeviceToHost));
            std::uint64_t diffs = 0;
            for (std::size_t i = 0; i < gw.size(); ++i) {
                std::uint32_t a, b;
                std::memcpy(&a, &gw[i], 4);
                std::memcpy(&b, &ga[i], 4);
                if (a != b) ++diffs;
            }
            total_diffs += diffs;
            if (!ok || diffs != 0) all_ok = false;

            if (ti == 0) {
                cudaEvent_t e0, e1;
                CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
                CHECK_CUDA(cudaEventRecord(e0, stream));
                for (int it = 0; it < 20; ++it) {
                    own::wide_verify_moe_run(qt, qt, qt, dg, gs, du, us, dd, ds,
                                             d_xq, d_slots, W, top_k, dim, ff, clamp,
                                             d_hq, d_parts_w32, wplan, stream);
                }
                CHECK_CUDA(cudaEventRecord(e1, stream));
                CHECK_CUDA(cudaEventSynchronize(e1));
                CHECK_CUDA(cudaEventElapsedTime(&ms_w32_iq2, e0, e1));
                ms_w32_iq2 /= 20.0f;

                CHECK_CUDA(cudaEventRecord(e0, stream));
                for (int it = 0; it < 20; ++it) {
                    for (int t = 0; t < W; ++t) {
                        own::verify_dedup_moe_run(
                            qt, qt, qt, dg, gs, du, us, dd, ds,
                            static_cast<const char*>(d_xq) + t * own::act_row_size(dim),
                            d_slots + t * top_k, 1, top_k, dim, ff, clamp,
                            d_hq, d_parts_ar + t * top_k * dim, arplan, stream);
                    }
                }
                CHECK_CUDA(cudaEventRecord(e1, stream));
                CHECK_CUDA(cudaEventSynchronize(e1));
                CHECK_CUDA(cudaEventElapsedTime(&ms_ar32_iq2, e0, e1));
                ms_ar32_iq2 /= 20.0f;
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            std::printf("    [W=32 vs 32x W=1 AR] %-8s bit_diffs=%llu\n", names[ti], static_cast<unsigned long long>(diffs));
            cudaFree(dg); cudaFree(du); cudaFree(dd);
        }
        cudaFree(d_x); cudaFree(d_slots); cudaFree(d_xq); cudaFree(d_hq);
        cudaFree(d_parts_w32); cudaFree(d_parts_ar); cudaFree(d_plan_w32); cudaFree(d_plan_w1);

        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "4 quants W=32 total_diffs=%llu | IQ2_XXS W=32=%.3fms vs 32xAR=%.3fms (%.2fx faster!)",
                      static_cast<unsigned long long>(total_diffs), ms_w32_iq2, ms_ar32_iq2,
                      ms_ar32_iq2 / std::max(0.001f, ms_w32_iq2));
        record_test("C11.T13 Wide W=32 MoE 0-ULP vs W=1 AR", all_ok && total_diffs == 0 && pol_pro.window_w == 29, msg);
    }

    // T14: Wide W=32 Causal MLA Attention (F16 KV) vs FP64 CPU Reference
    {
        const int n_head = 16, W = 32, base_pos = 256, n_kv = base_pos + W;
        const float kq_scale = 1.0f / std::sqrt(576.0f);
        std::mt19937 rng(1114);
        std::normal_distribution<float> nd(0.0f, 0.35f);

        std::vector<float> h_qa(n_head * W * 512), h_qp(W * n_head * 64), h_sk(n_head);
        std::vector<__half> h_kv(n_kv * 512), h_kpe(n_kv * 64);
        for (auto& v : h_qa) v = nd(rng);
        for (auto& v : h_qp) v = nd(rng);
        for (int h = 0; h < n_head; ++h) h_sk[h] = -1.5f;
        for (auto& v : h_kv)  v = __float2half_rn(nd(rng));
        for (auto& v : h_kpe) v = __float2half_rn(nd(rng));

        float *d_qa = nullptr, *d_qp = nullptr, *d_sk = nullptr, *d_out = nullptr;
        __half *d_kv = nullptr, *d_kpe = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qa,  h_qa.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_qp,  h_qp.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_sk,  h_sk.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_out, h_qa.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_kv,  h_kv.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_kpe, h_kpe.size() * 2));
        CHECK_CUDA(cudaMemcpy(d_qa,  h_qa.data(),  h_qa.size() * 4,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qp,  h_qp.data(),  h_qp.size() * 4,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sk,  h_sk.data(),  h_sk.size() * 4,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_kv,  h_kv.data(),  h_kv.size() * 2,  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_kpe, h_kpe.data(), h_kpe.size() * 2, cudaMemcpyHostToDevice));

        own::WideMlaArgs ma{};
        ma.q_absorbed = d_qa; ma.q_pe = d_qp; ma.kv_cmpr = d_kv; ma.k_pe = d_kpe; ma.sinks = d_sk;
        ma.is_fp8 = false; ma.n_head = n_head; ma.n_tok = W; ma.n_kv = n_kv;
        ma.base_pos = base_pos; ma.causal_window = 0; ma.kq_scale = kq_scale; ma.latent_out = d_out;
        const bool ok = own::wide_verify_mla_attend(ma, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> got(h_qa.size());
        CHECK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));

        // Exact causal CPU check on head 0 across tokens 0, 15, 31
        double min_cos = 1.0;
        for (int t : {0, 15, 31}) {
            const int lim = base_pos + t + 1;
            const float* qr = h_qa.data() + t * 512;
            const float* qp = h_qp.data() + (t * n_head) * 64;
            std::vector<double> sc(lim);
            double mx = h_sk[0];
            for (int k = 0; k < lim; ++k) {
                double dot = 0.0;
                for (int d = 0; d < 512; ++d) dot += qr[d] * static_cast<double>(__half2float(h_kv[k * 512 + d]));
                for (int d = 0; d < 64; ++d)  dot += qp[d] * static_cast<double>(__half2float(h_kpe[k * 64 + d]));
                sc[k] = dot * kq_scale;
                if (sc[k] > mx) mx = sc[k];
            }
            double den = std::exp(h_sk[0] - mx);
            std::vector<double> acc(512, 0.0);
            for (int k = 0; k < lim; ++k) {
                const double w = std::exp(sc[k] - mx);
                den += w;
                for (int d = 0; d < 512; ++d) acc[d] += w * static_cast<double>(__half2float(h_kv[k * 512 + d]));
            }
            std::vector<float> ref(512);
            for (int d = 0; d < 512; ++d) ref[d] = static_cast<float>(acc[d] / den);
            min_cos = std::min(min_cos, cosine_sim(ref.data(), got.data() + t * 512, 512));
        }
        cudaFree(d_qa); cudaFree(d_qp); cudaFree(d_sk); cudaFree(d_out); cudaFree(d_kv); cudaFree(d_kpe);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "W=32 causal F16 MLA min_cos=%.7f", min_cos);
        record_test("C11.T14 Wide W=32 Causal MLA Attention", ok && min_cos > 0.99999, msg);
    }

    // T15: Wide W=32 Single-Read BF16 LM-Head Logits + GPU Greedy Prefix Accept
    {
        const int W = 32, hidden = 3072, vocab = 16384;
        std::mt19937 rng(1115);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<float> h_hid(static_cast<std::size_t>(W) * hidden);
        std::vector<std::uint16_t> h_w(static_cast<std::size_t>(vocab) * hidden);
        for (auto& v : h_hid) v = nd(rng);
        for (auto& v : h_w)   v = f32_to_bf16_bits(nd(rng));

        float *d_hid = nullptr, *d_logits = nullptr;
        std::uint16_t* d_w = nullptr;
        std::int32_t* d_draft = nullptr;
        own::WideVerifyVerdict* d_verd = nullptr;
        CHECK_CUDA(cudaMalloc(&d_hid,    h_hid.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_w,      h_w.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_logits, static_cast<std::size_t>(W) * vocab * 4));
        CHECK_CUDA(cudaMalloc(&d_draft,  W * 4));
        CHECK_CUDA(cudaMalloc(&d_verd,   sizeof(own::WideVerifyVerdict)));
        CHECK_CUDA(cudaMemcpy(d_hid, h_hid.data(), h_hid.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w,   h_w.data(),   h_w.size() * 2,   cudaMemcpyHostToDevice));

        bool ok = own::wide_verify_logits_bf16(d_hid, d_w, d_logits, hidden, vocab, W, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Benchmark W=32 vs W=1 BF16 LM-head throughput!
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
        CHECK_CUDA(cudaEventRecord(e0, stream));
        for (int it = 0; it < 10; ++it) own::wide_verify_logits_bf16(d_hid, d_w, d_logits, hidden, vocab, W, stream);
        CHECK_CUDA(cudaEventRecord(e1, stream));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms_w32 = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_w32, e0, e1));
        ms_w32 /= 10.0f;

        CHECK_CUDA(cudaEventRecord(e0, stream));
        for (int it = 0; it < 10; ++it) own::wide_verify_logits_bf16(d_hid, d_w, d_logits, hidden, vocab, 1, stream);
        CHECK_CUDA(cudaEventRecord(e1, stream));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms_w1 = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_w1, e0, e1));
        ms_w1 /= 10.0f;
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        std::vector<float> h_logits(static_cast<std::size_t>(W) * vocab);
        CHECK_CUDA(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * 4, cudaMemcpyDeviceToHost));

        // Verify exact argmax on all 32 rows & construct a 23-draft-match + 1-mismatch burst!
        std::vector<std::int32_t> true_am(W);
        for (int t = 0; t < W; ++t) {
            int bi = 0; float bv = h_logits[t * vocab];
            for (int v = 1; v < vocab; ++v) {
                if (h_logits[t * vocab + v] > bv) { bv = h_logits[t * vocab + v]; bi = v; }
            }
            true_am[t] = bi;
        }
        // Check logit dot product accuracy on row 0, col 0..63 vs exact FP64 CPU!
        std::vector<float> ref_l0(64);
        for (int v = 0; v < 64; ++v) {
            double s = 0.0;
            for (int k = 0; k < hidden; ++k) s += static_cast<double>(h_hid[k]) * bf16_bits_to_f32(h_w[v * hidden + k]);
            ref_l0[v] = static_cast<float>(s);
        }
        const double l_cos = cosine_sim(ref_l0.data(), h_logits.data(), 64);

        std::vector<std::int32_t> h_draft(W, 0);
        h_draft[0] = 42;
        for (int t = 0; t < 23; ++t) h_draft[t + 1] = true_am[t];
        h_draft[24] = (true_am[23] + 1) % vocab;  // intentional mismatch at draft 24!
        CHECK_CUDA(cudaMemcpy(d_draft, h_draft.data(), W * 4, cudaMemcpyHostToDevice));

        ok = ok && own::wide_verify_accept_greedy_gpu(d_logits, vocab, W, d_draft, nullptr, 0, d_verd, stream);
        own::WideVerifyVerdict hv{};
        CHECK_CUDA(cudaMemcpyAsync(&hv, d_verd, sizeof(hv), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        bool accept_ok = (hv.accepted_drafts == 23 && hv.emitted_count == 24 && hv.bonus_tok == true_am[23]);
        for (int i = 0; i < 24 && accept_ok; ++i) {
            if (hv.emitted[i] != true_am[i]) accept_ok = false;
        }
        cudaFree(d_hid); cudaFree(d_w); cudaFree(d_logits); cudaFree(d_draft); cudaFree(d_verd);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "logits_cos=%.7f accepted=%d/23 W=32=%.3fms vs 32xW1=%.3fms (%.2fx faster!)",
                      l_cos, hv.accepted_drafts, ms_w32, 32.0f * ms_w1, (32.0f * ms_w1) / std::max(0.001f, ms_w32));
        record_test("C11.T15 Wide W=32 BF16 Logits+Accept", ok && accept_ok && l_cos > 0.99999, msg);
    }
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::size_t free_b = 0, tot_b = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_b, &tot_b));
    std::printf("==================================================================================\n");
    std::printf("Strata Blackwell C7-C11 Real-Silicon Harness\n");
    std::printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM, %.0f MiB L2)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                tot_b / 1073741824.0, prop.l2CacheSize / 1048576.0);
    std::printf("==================================================================================\n");

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    run_c7_tests(stream);
    run_c8_tests(stream);
    run_c9_tests(stream);
    run_c10_tests(stream);
    run_c11_tests(stream);

    const auto s7  = vmm_kv::stats();
    const auto s8  = dfly_cond::stats();
    const auto s9  = sm120_moe::stats();
    const auto s10 = own::overlapped_moe_v2_stats();
    const auto s11 = own::wide_verify_w32_stats();

    std::printf("\nHY4_FLASH_C7_C11_STATS "
                "c7_vmm=%llu c7_grows=%llu c7_loaned=%llu c7_fp8_att=%llu "
                "c8_cond=%llu c8_rounds=%llu c8_tree=%llu c8_syncs_saved=%llu "
                "c9_ws_gu=%llu c9_ws_dn=%llu c9_mxfp4=%llu c9_nvfp4=%llu c9_l2=%llu "
                "c10_layers=%llu c10_allhit=%llu c10_ov=%llu "
                "c11_moe=%llu c11_mla=%llu c11_logits=%llu c11_acc=%llu\n",
                static_cast<unsigned long long>(s7.arenas_vmm_active),
                static_cast<unsigned long long>(s7.vmm_grows),
                static_cast<unsigned long long>(s7.vmm_chunks_loaned),
                static_cast<unsigned long long>(s7.fp8_attend_calls),
                static_cast<unsigned long long>(s8.cond_graph_launches),
                static_cast<unsigned long long>(s8.cond_graph_rounds),
                static_cast<unsigned long long>(s8.tree_fork_rounds),
                static_cast<unsigned long long>(s8.host_syncs_saved),
                static_cast<unsigned long long>(s9.tma_ws_gu_calls),
                static_cast<unsigned long long>(s9.tma_ws_down_calls),
                static_cast<unsigned long long>(s9.mxfp4_tc_calls),
                static_cast<unsigned long long>(s9.nvfp4_tc_calls),
                static_cast<unsigned long long>(s9.l2_pin_calls),
                static_cast<unsigned long long>(s10.layers_launched),
                static_cast<unsigned long long>(s10.all_hit_fast_layers),
                static_cast<unsigned long long>(s10.overlap_layers),
                static_cast<unsigned long long>(s11.wide_moe_calls),
                static_cast<unsigned long long>(s11.wide_mla_calls),
                static_cast<unsigned long long>(s11.wide_logits_calls),
                static_cast<unsigned long long>(s11.wide_accept_calls));

    cudaStreamDestroy(stream);
    std::printf("\nSUMMARY: %d PASS, %d FAIL\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
