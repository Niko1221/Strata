// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_batch_check.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;
static_assert(D == strata::core::kCompiledGeometry.idx_key_dim && R == strata::core::kCompiledGeometry.idx_block && ROT == strata::core::kCompiledGeometry.n_rot,
              "native_qsa_indexer is compiled for core/geometry.hpp");
__device__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
#if !defined(__HIPCC__)
struct E12QuantSmem {
    uint32_t amax_bits_w[4];
    int bad_w[4];
    double sum_res2_w[4];
    double sum_k2_w[4];
    double sum_kdeq2_w[4];
    uint16_t sf16;
    float scale;
    int fail_closed;
    int zero_row;
};

__device__ __forceinline__ void e12_quantize_row_cta(float y, int d, int8_t* __restrict__ q8_row,
                                                     uint32_t* __restrict__ meta_out, E12QuantSmem& sm) {
    const int lane = d & 31;
    const int w = d >> 5;
    if (d < D) {
        const bool fin = e12_decode::is_finite_f32(y);
        // Bitwise uint32_t max is immune to --use_fast_math (--ftz=true) subnormal flushing.
        uint32_t abits = fin ? (e12_decode::float_to_bits(y) & 0x7fffffffu) : 0u;
        const unsigned bad_mask = __ballot_sync(0xffffffffu, !fin);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, abits, o);
            if (other > abits) abits = other;
        }
        if (lane == 0) {
            sm.amax_bits_w[w] = abits;
            sm.bad_w[w] = bad_mask != 0u ? 1 : 0;
        }
    }
    __syncthreads();
    if (d == 0) {
        uint32_t amax_bits = sm.amax_bits_w[0];
        int bad = sm.bad_w[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (sm.amax_bits_w[i] > amax_bits) amax_bits = sm.amax_bits_w[i];
            bad |= sm.bad_w[i];
        }
        sm.fail_closed = 0;
        sm.zero_row = 0;
        sm.sf16 = 0u;
        sm.scale = 0.0f;
        if (bad || amax_bits > e12_decode::float_to_bits(e12_decode::kMaxAbsKey)) {
            sm.fail_closed = 1;
        } else if (amax_bits == 0u) {
            sm.zero_row = 1;
        } else if (amax_bits < 0x00800000u) {
            sm.fail_closed = 1;
        } else {
            const float amax = e12_decode::bits_to_float(amax_bits);
            const uint16_t sf = e12_decode::pack_f16_rn(amax / 127.0f);
            if (sf < 0x0400u || sf >= 0x7c00u) {
                sm.fail_closed = 1;
            } else {
                sm.sf16 = sf;
                sm.scale = e12_decode::unpack_f16(sf);
            }
        }
    }
    __syncthreads();
    if (sm.fail_closed || sm.zero_row) {
        if (d < D) q8_row[d] = 0;
        if (d == 0) *meta_out = sm.fail_closed ? e12_decode::kMetaFailClosed : 0u;
        __syncthreads();
        return;
    }
    if (d < D) {
        const float sc = sm.scale;
        const float inv_sc = 1.0f / sc;
        int qi = __float2int_rn(y * inv_sc);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q8_row[d] = static_cast<int8_t>(qi);
        const double kd = static_cast<double>(y);
        const double kdeq = static_cast<double>(sc) * static_cast<double>(qi);
        const double diff = kd - kdeq;
        double r2 = diff * diff;
        double k2 = kd * kd;
        double d2 = kdeq * kdeq;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r2 += __shfl_xor_sync(0xffffffffu, r2, o);
            k2 += __shfl_xor_sync(0xffffffffu, k2, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        }
        if (lane == 0) {
            sm.sum_res2_w[w] = r2;
            sm.sum_k2_w[w] = k2;
            sm.sum_kdeq2_w[w] = d2;
        }
    }
    __syncthreads();
    if (d == 0) {
        double sr = 0.0, sk = 0.0, sd = 0.0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sr += sm.sum_res2_w[i];
            sk += sm.sum_k2_w[i];
            sd += sm.sum_kdeq2_w[i];
        }
        const double reff = (sqrt(sr) + e12_decode::kGammaFp32 * (sqrt(sk) + sqrt(sd))) * (1.0 + 1e-12);
        *meta_out = e12_decode::pack_meta(sm.sf16, e12_decode::pack_bf16_ru(reff));
    }
    __syncthreads();
}

__device__ __forceinline__ void e12_quantize_fp16_row_cta(float y, int d, uint16_t* __restrict__ f16_row,
                                                          uint32_t* __restrict__ meta_out, E12QuantSmem& sm) {
    const int lane = d & 31;
    const int w = d >> 5;
    uint16_t h16 = 0u;
    if (d < D) {
        const bool fin = e12_decode::is_finite_f32(y);
        const uint32_t abits = e12_decode::float_to_bits(y) & 0x7fffffffu;
        const bool subnorm = fin && abits != 0u && abits < 0x00800000u;
        h16 = (fin && !subnorm) ? e12_decode::pack_f16_rn(y) : 0x7c00u;
        const bool bad_lane = !fin || subnorm || ((h16 & 0x7c00u) == 0x7c00u);
        const unsigned bad_mask = __ballot_sync(0xffffffffu, bad_lane);
        const double kd = bad_lane ? 0.0 : static_cast<double>(y);
        const double kdeq = bad_lane ? 0.0 : static_cast<double>(e12_decode::unpack_f16(h16));
        const double diff = kd - kdeq;
        double r2 = diff * diff;
        double k2 = kd * kd;
        double d2 = kdeq * kdeq;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r2 += __shfl_xor_sync(0xffffffffu, r2, o);
            k2 += __shfl_xor_sync(0xffffffffu, k2, o);
            d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        }
        if (lane == 0) {
            sm.bad_w[w] = bad_mask != 0u ? 1 : 0;
            sm.sum_res2_w[w] = r2;
            sm.sum_k2_w[w] = k2;
            sm.sum_kdeq2_w[w] = d2;
        }
    }
    __syncthreads();
    if (d == 0) {
        const int bad = sm.bad_w[0] | sm.bad_w[1] | sm.bad_w[2] | sm.bad_w[3];
        sm.fail_closed = bad != 0 ? 1 : 0;
        if (bad != 0) {
            *meta_out = e12_decode::kMetaFailClosed;
        } else {
            double sr = 0.0, sk = 0.0, sd = 0.0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sr += sm.sum_res2_w[i];
                sk += sm.sum_k2_w[i];
                sd += sm.sum_kdeq2_w[i];
            }
            if (sk == 0.0) {
                *meta_out = 0u;
            } else {
                const double reff = (sqrt(sr) + e12_decode::kGammaFp32 * (sqrt(sk) + sqrt(sd))) * (1.0 + 1e-12);
                *meta_out = e12_decode::pack_meta(0u, e12_decode::pack_bf16_ru(reff));
            }
        }
    }
    __syncthreads();
    if (d < D) {
        f16_row[d] = sm.fail_closed ? 0u : h16;
    }
    __syncthreads();
}

template <int E12_MODE>
__device__ __forceinline__ void e12_quantize_dispatch_cta(float y, int d, int8_t* __restrict__ pooled_q8,
                                                          uint32_t* __restrict__ pooled_q8_meta,
                                                          std::size_t row, E12QuantSmem& sm) {
    if constexpr (E12_MODE == e12_decode::kE12ModeInt8) {
        e12_quantize_row_cta(y, d, pooled_q8 + row * D, pooled_q8_meta + row, sm);
    } else if constexpr (E12_MODE == e12_decode::kE12ModeFp16) {
        e12_quantize_fp16_row_cta(y, d, reinterpret_cast<uint16_t*>(pooled_q8) + row * D,
                                  pooled_q8_meta + row, sm);
    } else {
        (void) y; (void) d; (void) pooled_q8; (void) pooled_q8_meta; (void) row; (void) sm;
    }
}

struct E12GroupShadows {
    int8_t* q8[QsaIndexerAppendGroups::kMax] = {};
    uint32_t* meta[QsaIndexerAppendGroups::kMax] = {};
};

struct E12LayerShadows {
    int8_t* q8[QsaIndexerLayers::kMax] = {};
    uint32_t* meta[QsaIndexerLayers::kMax] = {};
};

template <typename G, typename = void>
struct HasGroupPosPtr : std::false_type {};
template <typename G>
struct HasGroupPosPtr<G, std::void_t<decltype(std::declval<const G&>().pos_ptr),
                                     decltype(std::declval<const G&>().tail_src)>> : std::true_type {};

template <typename GroupT>
__device__ __forceinline__ void e12_apply_group_overrides(const GroupT& g, const int32_t*& gpos, int& gstride) {
    if constexpr (HasGroupPosPtr<GroupT>::value) {
        if (g.tail_src != nullptr) {
            for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) g.buffers.tail[j] = g.tail_src[j];
            __syncthreads();
        }
        if (g.pos_ptr != nullptr) {
            gpos = g.pos_ptr;
            gstride = 1;
        }
    } else {
        (void) g; (void) gpos; (void) gstride;
    }
}
#endif  // !__HIPCC__

// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).
template <bool TAB, int E12_MODE = 0, bool PAGED = false>
__device__ __forceinline__ void append_body(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps,
                        int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead,
                        float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                        int max_cells, float theta_scale, float freq_scale, float corr_low,
                        float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, const RopeTab& rt,
                        int8_t* __restrict__ pooled_q8 = nullptr,
                        uint32_t* __restrict__ pooled_q8_meta = nullptr,
                        const int32_t* __restrict__ page_table = nullptr) {
    __shared__ float values[D];
    __shared__ float partials[32];
#if !defined(__HIPCC__)
    __shared__ E12QuantSmem e12_sm;
#endif
    const int d = threadIdx.x;
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = pos_dev[(std::size_t) step_idx * pos_stride];
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + (std::size_t) step_idx * D;
            const int slot = pos % R;
            float incoming = 0.0f;
            if (d < D) {
                // SET_ROWS stores F16; GET_ROWS expands those exact values to F32.
                incoming = __half2float(__float2half_rn(raw_step[d]));
                if (slot < R - 1) tail[slot * D + d] = incoming;
            }
            if (pos == 0 || slot == R - 1) {
                float mean = 0.0f;
                if (d < D) {
                    // The spare's four gather indices all name cell zero. Completed blocks
                    // use chronological slices; each graph ADD materializes an F32 sum.
                    float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
                    for (int j = 1; j < R; ++j)
                        sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d]);
                    mean = __fmaf_rn(0.25f, sum, 0.0f); // SCALE includes a zero bias.
                }
                float square_sum = 0.0f;
                if (d < D) square_sum += mean * mean;
                square_sum = warp_sum(square_sum);
                const int lane = d % 32;
                if (lane == 0) partials[d / 32] = square_sum;
                __syncthreads();
                square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
                square_sum = warp_sum(square_sum);
                const float scale = rsqrtf(square_sum / D + epsilon);
                if (d < D) values[d] = scale * mean * gamma[d];
                __syncthreads();
                float y_out = 0.0f;
                float dead_val = 0.0f;
                if (d < D) {
                    const int b = pos / R;
                    const int rope_pos = pos == 0 ? 0 : pos_base + R * b;
                    float y = values[d];
                    if (d < ROT) {
                        const int pair = d % (ROT / 2);
                        // The spare (pos == 0) keeps its zero angle; under YaRN the mscale magnitude still rides in
                        // through cos(0) - which is exactly what the queries are scaled by, so the top-k is unmoved.
                        float c, s;
                        if (!(TAB && rope_tab_cs(rt, pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
                            const float theta_extrap = (pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
                            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
                        }
                        const float a = values[pair], z = values[pair + ROT / 2];
                        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
                    }
                    y_out = y;
                    if constexpr (PAGED) {
                        const int phys_b = page_table != nullptr ? page_table[b] : b;
                        if (phys_b >= 0) pooled[std::size_t(phys_b) * D + d] = y;
                        if (pos == 0) dead[d] = y;
                    } else {
                        pooled[std::size_t(b) * D + d] = y;
                        if (pos == 0) dead[d] = y;
                        else {
                            dead_val = dead[d];
                            pooled[std::size_t(b + 1) * D + d] = dead_val;
                        }
                    }
                    if (d == 0 && pos != 0) *block_pos = rope_pos;
                }
#if !defined(__HIPCC__)
                if constexpr (E12_MODE != 0) {
                    if (pooled_q8 != nullptr && pooled_q8_meta != nullptr) {
                        const int b = pos / R;
                        e12_quantize_dispatch_cta<E12_MODE>(y_out, d, pooled_q8, pooled_q8_meta, std::size_t(b), e12_sm);
                        if (pos != 0) {
                            e12_quantize_dispatch_cta<E12_MODE>(dead_val, d, pooled_q8, pooled_q8_meta,
                                                                std::size_t(b + 1), e12_sm);
                        }
                    }
                }
#else
                (void) y_out; (void) dead_val; (void) pooled_q8; (void) pooled_q8_meta;
#endif
            }
        }
        if (n_steps > 1) __syncthreads();
    }
}
template <bool TAB>
__global__ void append(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps,
                        int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead,
                        float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                        int max_cells, float theta_scale, float freq_scale, float corr_low,
                        float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, RopeTab rt) {
    append_body<TAB>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled, block_pos, max_cells,
                     theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt);
}
template <bool TAB>
__global__ void append_groups(const float* raw, const int32_t* pos, int pos_stride, const float* gamma, float epsilon,
                              QsaIndexerAppendGroups groups, float theta_scale, float freq_scale, float corr_low,
                              float corr_high, float ext_factor, float mscale, const int32_t* mtab, RopeTab rt) {
    const auto& g = groups.group[blockIdx.x];
    if (g.tail_src != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) g.buffers.tail[j] = g.tail_src[j];
        __syncthreads();
    }
    const int32_t* gpos = g.pos_ptr != nullptr ? g.pos_ptr : (pos + (size_t) g.first * pos_stride);
    const int gstride = g.pos_ptr != nullptr ? 1 : pos_stride;
    append_body<TAB>(raw + (size_t) g.first * D, gpos, gstride, g.ntok,
                     0, gamma, epsilon, g.buffers.tail, g.buffers.dead, g.buffers.pooled, g.buffers.block_pos,
                     (int) g.max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt);
}

template <bool TAB>
__global__ void commit_groups_kernel(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                                     QsaIndexerCommitGroups groups, float theta_scale, float freq_scale,
                                     float corr_low, float corr_high, float ext_factor, float mscale,
                                     const int32_t* __restrict__ mtab, RopeTab rt) {
    const int gi = (int) blockIdx.x;
    if (gi >= groups.ng) return;
    const auto& g = groups.group[gi];
    float* tail = g.buffers.tail;
    if (g.tail_src != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) tail[j] = g.tail_src[j];
        __syncthreads();
    }
    append_body<TAB>(raw + (std::size_t) g.first * D, g.pos, 1, g.ntok, 0, gamma, epsilon, tail,
                     g.buffers.dead, g.buffers.pooled, g.buffers.block_pos, g.max_cells, theta_scale,
                     freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt);
}

// engine-latency: the commit's appends of several QSA layers in one launch, one block per layer (blockIdx.x); each block
// first restores its layer's tail from the window's snapshot (the commit's copy_from_mapped), then runs append's body
template <bool TAB>
__global__ void append_layers(const float* __restrict__ raw0, long long raw_stride, const int32_t* __restrict__ pos_dev,
                              int pos_stride, int n_steps, int pos_base, float epsilon, QsaIndexerLayers L, int max_cells,
                              float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                              float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int i = blockIdx.x;
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) tail[j] = L.tail_src[i][j];
        __syncthreads();
    }
    append_body<TAB>(raw0 + (long long) i * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i], epsilon, tail,
                     L.dead[i], L.pooled[i], L.block_pos[i], max_cells, theta_scale, freq_scale, corr_low, corr_high,
                     ext_factor, mscale, mtab, rt);
}
#if !defined(__HIPCC__)
template <bool TAB, int E12_MODE>
__global__ void append_e12(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                           int pos_stride, int n_steps, int pos_base, const float* __restrict__ gamma, float epsilon,
                           float* __restrict__ tail, float* __restrict__ dead, float* __restrict__ pooled,
                           int32_t* __restrict__ block_pos, int max_cells, float theta_scale, float freq_scale,
                           float corr_low, float corr_high, float ext_factor, float mscale,
                           const int32_t* __restrict__ mtab, RopeTab rt,
                           int8_t* __restrict__ pooled_q8, uint32_t* __restrict__ pooled_q8_meta) {
    append_body<TAB, E12_MODE, false>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled,
                                      block_pos, max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor,
                                      mscale, mtab, rt, pooled_q8, pooled_q8_meta, nullptr);
}

template <bool TAB, int E12_MODE>
__global__ void append_groups_e12(const float* raw, const int32_t* pos, int pos_stride, const float* gamma,
                                  float epsilon, QsaIndexerAppendGroups groups, E12GroupShadows sh,
                                  float theta_scale, float freq_scale, float corr_low, float corr_high,
                                  float ext_factor, float mscale, const int32_t* mtab, RopeTab rt) {
    const auto& g = groups.group[blockIdx.x];
    const int32_t* gpos = pos != nullptr ? (pos + (size_t) g.first * pos_stride) : nullptr;
    int gstride = pos_stride;
    e12_apply_group_overrides(g, gpos, gstride);
    append_body<TAB, E12_MODE, false>(raw + (size_t) g.first * D, gpos, gstride, g.ntok,
                                      0, gamma, epsilon, g.buffers.tail, g.buffers.dead, g.buffers.pooled,
                                      g.buffers.block_pos, (int) g.max_cells, theta_scale, freq_scale, corr_low,
                                      corr_high, ext_factor, mscale, mtab, rt, sh.q8[blockIdx.x], sh.meta[blockIdx.x],
                                      nullptr);
}

template <bool TAB, int E12_MODE>
__global__ void append_layers_e12(const float* __restrict__ raw0, long long raw_stride,
                                  const int32_t* __restrict__ pos_dev, int pos_stride, int n_steps, int pos_base,
                                  float epsilon, QsaIndexerLayers L, E12LayerShadows sh, int max_cells,
                                  float theta_scale, float freq_scale, float corr_low, float corr_high,
                                  float ext_factor, float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int i = blockIdx.x;
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) tail[j] = L.tail_src[i][j];
        __syncthreads();
    }
    append_body<TAB, E12_MODE, false>(raw0 + (long long) i * raw_stride, pos_dev, pos_stride, n_steps, pos_base,
                                      L.gamma[i], epsilon, tail, L.dead[i], L.pooled[i], L.block_pos[i], max_cells,
                                      theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt,
                                      sh.q8[i], sh.meta[i], nullptr);
}

template <int E12_MODE>
__global__ void e12_quantize_rows_kernel(const float* __restrict__ pooled, int8_t* __restrict__ q8,
                                         uint32_t* __restrict__ meta, int64_t row_begin, int64_t row_count) {
    __shared__ E12QuantSmem e12_sm;
    const int d = threadIdx.x;
    for (int64_t r = (int64_t) blockIdx.x; r < row_count; r += (int64_t) gridDim.x) {
        const int64_t row = row_begin + r;
        const float y = d < D ? pooled[std::size_t(row) * D + d] : 0.0f;
        e12_quantize_dispatch_cta<E12_MODE>(y, d, q8, meta, std::size_t(row), e12_sm);
    }
}

template <bool IS_FP16>
__global__ void e12_zero_pooled_kernel(float* __restrict__ pooled, int8_t* __restrict__ q8,
                                       uint32_t* __restrict__ meta, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t warps_per_cta = blockDim.x >> 5;
    const int64_t wstride = (int64_t) gridDim.x * warps_per_cta;
    for (int64_t r = (int64_t) blockIdx.x * warps_per_cta + warp; r < rows; r += wstride) {
        if (pooled != nullptr) {
            *reinterpret_cast<float4*>(pooled + std::size_t(r) * D + lane * 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (q8 != nullptr) {
            if constexpr (IS_FP16) {
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(q8) + std::size_t(r) * D + lane * 4) =
                    make_uint2(0u, 0u);
            } else {
                *reinterpret_cast<int32_t*>(q8 + std::size_t(r) * D + lane * 4) = 0;
            }
        }
        if (meta != nullptr && lane == 0) {
            meta[r] = 0u;
        }
    }
}

template <bool TAB>
__global__ void append_paged(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                             int pos_stride, int n_steps, int pos_base, const float* __restrict__ gamma, float epsilon,
                             float* __restrict__ tail, float* __restrict__ dead, float* __restrict__ pooled,
                             int32_t* __restrict__ block_pos, const int32_t* __restrict__ page_table, int max_cells,
                             float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                             float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    append_body<TAB, 0, true>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled,
                              block_pos, max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                              mtab, rt, nullptr, nullptr, page_table);
}
template <bool TAB>
__global__ void append_groups_paged(const float* raw, const int32_t* pos, int pos_stride, const float* gamma,
                                    float epsilon, QsaIndexerAppendGroups groups, float theta_scale, float freq_scale,
                                    float corr_low, float corr_high, float ext_factor, float mscale,
                                    const int32_t* mtab, RopeTab rt) {
    const auto& g = groups.group[blockIdx.x];
    const int32_t* gpos = pos != nullptr ? (pos + (size_t) g.first * pos_stride) : nullptr;
    int gstride = pos_stride;
    e12_apply_group_overrides(g, gpos, gstride);
    if (g.buffers.page_table != nullptr) {
        append_body<TAB, 0, true>(raw + (size_t) g.first * D, gpos, gstride, g.ntok,
                                  0, gamma, epsilon, g.buffers.tail, g.buffers.dead, g.buffers.pooled,
                                  g.buffers.block_pos, (int) g.max_cells, theta_scale, freq_scale, corr_low, corr_high,
                                  ext_factor, mscale, mtab, rt, nullptr, nullptr, g.buffers.page_table);
    } else {
        append_body<TAB, 0, false>(raw + (size_t) g.first * D, gpos, gstride, g.ntok,
                                   0, gamma, epsilon, g.buffers.tail, g.buffers.dead, g.buffers.pooled,
                                   g.buffers.block_pos, (int) g.max_cells, theta_scale, freq_scale, corr_low, corr_high,
                                   ext_factor, mscale, mtab, rt, nullptr, nullptr, nullptr);
    }
}
template <bool TAB>
__global__ void append_layers_paged(const float* __restrict__ raw0, long long raw_stride,
                                    const int32_t* __restrict__ pos_dev, int pos_stride, int n_steps, int pos_base,
                                    float epsilon, QsaIndexerLayers L, int max_cells, float theta_scale,
                                    float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
                                    const int32_t* __restrict__ mtab, RopeTab rt) {
    const int i = blockIdx.x;
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) tail[j] = L.tail_src[i][j];
        __syncthreads();
    }
    if (L.page_table[i] != nullptr) {
        append_body<TAB, 0, true>(raw0 + (long long) i * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i],
                                  epsilon, tail, L.dead[i], L.pooled[i], L.block_pos[i], max_cells, theta_scale,
                                  freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt,
                                  nullptr, nullptr, L.page_table[i]);
    } else {
        append_body<TAB, 0, false>(raw0 + (long long) i * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i],
                                   epsilon, tail, L.dead[i], L.pooled[i], L.block_pos[i], max_cells, theta_scale,
                                   freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt,
                                   nullptr, nullptr, nullptr);
    }
}
#endif  // !__HIPCC__
// ---- C-2: the batched append.  The pooled key of a completed block b (its last cell pos = 4b+3), computed with
// the single append's arithmetic: keys rounded through F16, summed tail[0]+tail[1]+tail[2]+incoming in that order,
// the RMS norm, gamma, the rotation at pos_base + 4b.  `k(j)` is the key of the block's cell j: a row of this batch
// (cell >= p0) or the tail the previous batch left (cell < p0).  Only the batch's last completed block writes the
// spare after it (every earlier one's is overwritten by the next block in order).
template <bool TAB>
__device__ __forceinline__ float pooled_value(const float* values, int d, int rope_pos, float theta_scale,
                                              float freq_scale, float corr_low, float corr_high,
                                              float ext_factor, float mscale, const int32_t* mtab, bool zero_pos,
                                              const RopeTab& rt) {
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        // The same rotation the single append applies, rope_scaling.hpp's helper shared: under none this is
        // today's cosf/sinf; under linear/YaRN the pooled keys move with the cache's K, and the spare's zero
        // angle carries the mscale magnitude through cos(0) exactly as the single append's does.
        float c, s;
        if (!(TAB && rope_tab_cs(rt, zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
            const float theta_extrap = (zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        }
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    return y;
}
__device__ __forceinline__ float norm_scale(float mean, float* partials, int d) {
    float square_sum = d < D ? mean * mean : 0.0f;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    return square_sum;
}
// cell 0 of a sequence: the spare (every gather index names cell 0), written to pooled[0] and dead
template <bool TAB, int E12_MODE = 0, bool PAGED = false>
__global__ void append_first(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                             float* __restrict__ dead, float* __restrict__ pooled, float theta_scale,
                             float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
                             const int32_t* __restrict__ mtab, RopeTab rt,
                             int8_t* __restrict__ pooled_q8 = nullptr,
                             uint32_t* __restrict__ pooled_q8_meta = nullptr,
                             const int32_t* __restrict__ page_table = nullptr) {
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
#if !defined(__HIPCC__)
    __shared__ E12QuantSmem e12_sm;
#endif
    float mean = 0.0f;
    if (d < D) {
        const float incoming = __half2float(__float2half_rn(raw[d]));
        float sum = incoming;
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, incoming);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    float y_out = 0.0f;
    if (d < D) {
        y_out = pooled_value<TAB>(values, d, 0, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                  mtab, true, rt);
        if constexpr (PAGED) {
            const int phys0 = page_table != nullptr ? page_table[0] : 0;
            if (phys0 >= 0) pooled[std::size_t(phys0) * D + d] = y_out;
        } else {
            pooled[d] = y_out;
        }
        dead[d] = y_out;
    }
#if !defined(__HIPCC__)
    if constexpr (E12_MODE != 0) {
        if (pooled_q8 != nullptr && pooled_q8_meta != nullptr)
            e12_quantize_dispatch_cta<E12_MODE>(y_out, d, pooled_q8, pooled_q8_meta, 0, e12_sm);
    }
#else
    (void) y_out; (void) pooled_q8; (void) pooled_q8_meta;
#endif
}
template <bool TAB, int E12_MODE = 0, bool PAGED = false>
__global__ void append_blocks(const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base,
                              const float* __restrict__ gamma, float epsilon, const float* __restrict__ tail,
                              const float* __restrict__ dead, float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                              int64_t first_block, int64_t last_block, float theta_scale, float freq_scale,
                              float corr_low, float corr_high, float ext_factor, float mscale,
                              const int32_t* __restrict__ mtab, RopeTab rt,
                              int8_t* __restrict__ pooled_q8 = nullptr,
                              uint32_t* __restrict__ pooled_q8_meta = nullptr,
                              const int32_t* __restrict__ page_table = nullptr) {
    const int64_t b = first_block + blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
#if !defined(__HIPCC__)
    __shared__ E12QuantSmem e12_sm;
#endif
    float mean = 0.0f;
    if (d < D) {
        auto key = [&](int j) -> float {
            const int64_t cell = b * R + j;
            return cell >= p0 ? __half2float(__float2half_rn(raw[(cell - p0) * D + d])) : tail[j * D + d];
        };
        float sum = key(0);
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, key(j));
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    float y_out = 0.0f;
    float dead_val = 0.0f;
    if (d < D) {
        const int rope_pos = pos_base + R * (int) b;
        y_out = pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                  ext_factor, mscale, mtab, false, rt);
        if constexpr (PAGED) {
            const int phys_b = page_table != nullptr ? page_table[b] : (int) b;
            if (phys_b >= 0) pooled[std::size_t(phys_b) * D + d] = y_out;
            if (b == last_block && d == 0) *block_pos = rope_pos;
        } else {
            pooled[std::size_t(b) * D + d] = y_out;
            if (b == last_block) {
                dead_val = dead[d];
                pooled[std::size_t(b + 1) * D + d] = dead_val;
                if (d == 0) *block_pos = rope_pos;
            }
        }
    }
#if !defined(__HIPCC__)
    if constexpr (E12_MODE != 0) {
        if (pooled_q8 != nullptr && pooled_q8_meta != nullptr) {
            e12_quantize_dispatch_cta<E12_MODE>(y_out, d, pooled_q8, pooled_q8_meta, std::size_t(b), e12_sm);
            if (b == last_block) {
                e12_quantize_dispatch_cta<E12_MODE>(dead_val, d, pooled_q8, pooled_q8_meta,
                                                    std::size_t(b + 1), e12_sm);
            }
        }
    }
#else
    (void) y_out; (void) dead_val; (void) pooled_q8; (void) pooled_q8_meta;
#endif
}
// the tail after the batch: slot s holds the key of the batch's last cell with cell % 4 == s (s < 3), if any
__global__ void append_tail(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail) {
    const int s = blockIdx.x, d = threadIdx.x;
    if (d >= D) return;
    const int64_t last = p0 + n - 1;
    int64_t cell = last - ((last % R) - s + R) % R;       // the last cell <= last with cell % 4 == s
    if (cell < p0) return;
    tail[s * D + d] = __half2float(__float2half_rn(raw[(cell - p0) * D + d]));
}
struct Span { const void* p; std::size_t n; };
void validate(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p)
        throw std::invalid_argument("native QSA indexer requires aligned bounded spans");
}
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}
__device__ __forceinline__ float tree_qsa_warp_sum_nc(float v) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <bool TAB>
__global__ void __launch_bounds__(128) tree_intra_block_scores_kernel(
    const float* __restrict__ idx_tail, const float* __restrict__ idx_raw,
    const float* __restrict__ gamma, float epsilon, const float* __restrict__ q_idx,
    const int32_t* __restrict__ step_in, const int32_t* __restrict__ step_sel,
    const uint32_t* __restrict__ d_anc_mask, int64_t max_blocks,
    float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
    const int32_t* __restrict__ mtab, RopeTab rt, float* __restrict__ scores) {
    const int t = (int) blockIdx.x;
    const int b_off = (int) blockIdx.y;
    const int d = (int) threadIdx.x;  // 0..127
    const int pos0 = step_in[kStepPos];
    const int b0 = pos0 / R;
    const int n_bid = step_sel[(size_t) t * kStepCount + kStepNBid];
    const int b = b0 + b_off;
    if (b >= n_bid || b >= max_blocks) return;

    __shared__ __align__(16) float values[D];
    __shared__ float partials[32];
    __shared__ int32_t s_anc[32];

    const uint32_t inc = d_anc_mask[t] | (1u << t);
    if (d < 32) {
        if ((inc >> d) & 1u) {
            const int ord = __popc(inc & ((1u << d) - 1u));
            s_anc[ord] = d;
        }
    }
    __syncthreads();

    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int p = b * R + j;
        float v;
        if (p < pos0) {
            v = idx_tail[(p & (R - 1)) * D + d];
        } else {
            const int anc_node = s_anc[p - pos0];
            v = __half2float(__float2half_rn(idx_raw[(size_t) anc_node * D + d]));
        }
        sum = (j == 0) ? v : __fadd_rn(sum, v);
    }
    const float mean = __fmaf_rn(0.25f, sum, 0.0f);
    // 4-wave (128-thread) RMS reduction, 0-ULP bit-identical to norm_scale (warps 4..7 are 0.0f)
    const float mean_sq = mean * mean;
    float square_sum = tree_qsa_warp_sum_nc(mean_sq);
    const int wlane = d & 31;
    if (wlane == 0) partials[d >> 5] = square_sum;
    __syncthreads();
    square_sum = warp_sum(wlane < 4 ? partials[wlane] : 0.0f);
    const float scale = rsqrtf(square_sum / D + epsilon);
    values[d] = scale * mean * gamma[d];
    __syncthreads();

    const int rope_pos = R * b;
    const float ky = pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                       ext_factor, mscale, mtab, false, rt);
    __syncthreads();
    values[d] = ky;
    __syncthreads();

    // 4 waves (1 per indexer head), bit-identical float4 dot + warp XOR reduce + ReLU + head sum to qsa_block_scores.
    const int h = d >> 5;
    const int lane = d & 31;
    const float4 k4 = reinterpret_cast<const float4*>(values)[lane];
    const float4 q4 = reinterpret_cast<const float4*>(q_idx + ((size_t) t * 4 + h) * D)[lane];
    float dot = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
    dot = tree_qsa_warp_sum_nc(dot);
    if (lane == 0) partials[h] = dot > 0.0f ? dot : 0.0f;
    __syncthreads();

    if (d == 0) {
        scores[(size_t) t * max_blocks + b] = ((partials[0] + partials[1]) + partials[2]) + partials[3];
    }
}

} // namespace

void native_qsa_indexer_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_indexer_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                                     const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid frequency/scaling and explicit stream");
    const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
    const std::size_t pooled_rows = (b.page_table != nullptr && b.pooled_pages > 0) ? (std::size_t) b.pooled_pages : std::size_t(max_cells / R + 1);
    const Span spans[] = {{raw,std::size_t(n_steps)*D*4},{relative_pos_device,pos_span},{gamma,D*4},{b.tail,(R-1)*D*4},
        {b.dead,D*4},{b.pooled,pooled_rows*D*4},{b.block_pos,4}};
    for (const auto& span : spans) validate(span);
    if (b.page_table != nullptr) validate({b.page_table, std::size_t((max_cells + R - 1) / R) * 4});
    for (int i = 0; i < 7; ++i) for (int j = i + 1; j < 7; ++j)
        if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const RopeTab rt = rope_table_for(scaling);
#if !defined(__HIPCC__)
    E12PooledShadow sh{};
    const int e12_mode = e12_decode::e12_decode_mode();
    if (b.page_table != nullptr) {
        if (rt.cos != nullptr)
            append_paged<true><<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
                b.tail,b.dead,b.pooled,b.block_pos,b.page_table,int(max_cells),theta_scale,k.freq_scale,
                k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt);
        else
            append_paged<false><<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
                b.tail,b.dead,b.pooled,b.block_pos,b.page_table,int(max_cells),theta_scale,k.freq_scale,
                k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt);
    } else if (e12_mode != e12_decode::kE12ModeOff && e12_decode_lookup_pooled(b.pooled, sh)) {
        const cudaStream_t cs = static_cast<cudaStream_t>(stream);
        if (e12_mode == e12_decode::kE12ModeFp16) {
            if (rt.cos != nullptr)
                append_e12<true, e12_decode::kE12ModeFp16><<<1,THREADS,0,cs>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
                    b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
                    k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt,sh.q8,sh.meta);
            else
                append_e12<false, e12_decode::kE12ModeFp16><<<1,THREADS,0,cs>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
                    b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
                    k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt,sh.q8,sh.meta);
        } else {
            if (rt.cos != nullptr)
                append_e12<true, e12_decode::kE12ModeInt8><<<1,THREADS,0,cs>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
                    b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
                    k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt,sh.q8,sh.meta);
            else
                append_e12<false, e12_decode::kE12ModeInt8><<<1,THREADS,0,cs>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
                    b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
                    k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt,sh.q8,sh.meta);
        }
    } else
#endif
    if (rt.cos != nullptr)
        append<true><<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt);
    else
        append<false><<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append_groups(const float* raw, const int32_t* pos, int pos_stride,
                                      const float* gamma, float epsilon, const QsaIndexerAppendGroups& groups,
                                      const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    if (groups.ng < 1) return;
    if (!stream || groups.ng > QsaIndexerAppendGroups::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (groups): bad geometry, group count or parameters");
    bool any_paged = false;
    for (int i = 0; i < groups.ng; ++i) {
        const auto& g = groups.group[i];
        if (g.first < 0 || g.ntok < 1 || g.max_cells < 1 || g.max_cells > INT32_MAX)
            throw std::invalid_argument("native QSA indexer (groups): bad row range or capacity");
        const int32_t* gpos = g.pos_ptr != nullptr ? g.pos_ptr : (pos != nullptr ? pos + (size_t) g.first * pos_stride : nullptr);
        const int gstride = g.pos_ptr != nullptr ? 1 : pos_stride;
        if (gpos == nullptr || (g.ntok > 1 && gstride <= 0))
            throw std::invalid_argument("native QSA indexer (groups): missing positions");
        const std::size_t prows = (g.buffers.page_table != nullptr && g.buffers.pooled_pages > 0)
            ? (std::size_t) g.buffers.pooled_pages : size_t(g.max_cells / R + 1);
        const Span spans[] = {{raw + (size_t) g.first * D, (size_t) g.ntok * D * 4},
            {gpos, (size_t(g.ntok - 1) * gstride + 1) * 4},
            {gamma, D * 4}, {g.buffers.tail, (R - 1) * D * 4}, {g.buffers.dead, D * 4},
            {g.buffers.pooled, prows * D * 4}, {g.buffers.block_pos, 4}};
        for (const auto& span : spans) validate(span);
        if (g.buffers.page_table != nullptr) {
            validate({g.buffers.page_table, size_t((g.max_cells + R - 1) / R) * 4});
            any_paged = true;
        }
        for (int a = 0; a < 7; ++a) for (int b = a + 1; b < 7; ++b)
            if (overlaps(spans[a], spans[b])) throw std::invalid_argument("native QSA indexer buffers overlap");
        if (g.tail_src != nullptr) {
            const Span ts{g.tail_src, (R - 1) * D * 4};
            validate(ts);
            for (int a = 0; a < 7; ++a)
                if (overlaps(ts, spans[a])) throw std::invalid_argument("native QSA indexer tail_src overlaps buffers");
        }
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
#if !defined(__HIPCC__)
    bool any_e12 = false;
    E12GroupShadows gsh{};
    if (!any_paged && e12_decode::e12_decode_enabled()) {
        for (int i = 0; i < groups.ng; ++i) {
            E12PooledShadow sh{};
            if (e12_decode_lookup_pooled(groups.group[i].buffers.pooled, sh)) {
                gsh.q8[i] = sh.q8;
                gsh.meta[i] = sh.meta;
                any_e12 = true;
            }
        }
    }
    const int e12_mode = e12_decode::e12_decode_mode();
    if (any_paged) {
        if (rt.cos != nullptr)
            append_groups_paged<true><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
        else
            append_groups_paged<false><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
                k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    } else if (any_e12) {
        if (e12_mode == e12_decode::kE12ModeFp16) {
            if (rt.cos != nullptr)
                append_groups_e12<true, e12_decode::kE12ModeFp16><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, pos, pos_stride, gamma, epsilon, groups, gsh, theta_scale,
                    k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
            else
                append_groups_e12<false, e12_decode::kE12ModeFp16><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, pos, pos_stride, gamma, epsilon, groups, gsh, theta_scale,
                    k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
        } else {
            if (rt.cos != nullptr)
                append_groups_e12<true, e12_decode::kE12ModeInt8><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, pos, pos_stride, gamma, epsilon, groups, gsh, theta_scale,
                    k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
            else
                append_groups_e12<false, e12_decode::kE12ModeInt8><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, pos, pos_stride, gamma, epsilon, groups, gsh, theta_scale,
                    k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
        }
    } else
#else
    (void) any_paged;
#endif
    if (rt.cos != nullptr)
        append_groups<true><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
            k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    else
        append_groups<false><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
            k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_commit_groups(const float* raw, const float* gamma, float epsilon,
                                      const QsaIndexerCommitGroups& groups, const QsaShapes& s,
                                      const RopeScaling& scaling, void* stream) {
    if (groups.ng < 1) return;
    if (!stream || groups.ng > QsaIndexerCommitGroups::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (commit groups): bad geometry, group count or parameters");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (rt.cos != nullptr)
        commit_groups_kernel<true><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, gamma, epsilon, groups, theta_scale,
            k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    else
        commit_groups_kernel<false><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, gamma, epsilon, groups, theta_scale,
            k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
namespace {
__global__ void restore_spare_kernel(QsaIndexerLayers layers, int row) {
    const int i = blockIdx.x;
    const int d = threadIdx.x;
    layers.pooled[i][std::size_t(row) * D + d] = layers.dead[i][d];
    if (d == 0) *layers.block_pos[i] = row > 0 ? (row - 1) * R : 0;
}
}

void native_qsa_restore_spare(const QsaIndexerLayers& layers, int count, int64_t row, void* stream) {
    if (!stream || count < 1 || count > QsaIndexerLayers::kMax || row < 0 || row > INT32_MAX / R)
        throw std::invalid_argument("native QSA indexer: invalid spare row launch");
    restore_spare_kernel<<<count, D, 0, static_cast<cudaStream_t>(stream)>>>(layers, int(row));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#endif

void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& s,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0 || n_layers <= 0) return;
    if (!stream || n_layers > QsaIndexerLayers::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (layers): bad geometry, layer count or parameters");
    bool any_paged = false;
    for (int i = 0; i < n_layers; ++i) {   // the per-layer append's span checks, layer by layer
        const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
        const std::size_t prows = (layers.page_table[i] != nullptr && layers.pooled_pages[i] > 0)
            ? (std::size_t) layers.pooled_pages[i] : std::size_t(max_cells / R + 1);
        const Span spans[] = {{raw0 + (std::size_t) i * (std::size_t) raw_stride, std::size_t(n_steps)*D*4},
            {relative_pos_device,pos_span},{layers.gamma[i],D*4},{layers.tail[i],(R-1)*D*4},{layers.dead[i],D*4},
            {layers.pooled[i],prows*D*4},{layers.block_pos[i],4}};
        for (const auto& span : spans) validate(span);
        if (layers.page_table[i] != nullptr) {
            validate({layers.page_table[i], std::size_t((max_cells + R - 1) / R) * 4});
            any_paged = true;
        }
        for (int a = 0; a < 7; ++a) for (int b = a + 1; b < 7; ++b)
            if (overlaps(spans[a], spans[b])) throw std::invalid_argument("native QSA indexer buffers overlap");
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
#if !defined(__HIPCC__)
    bool any_e12 = false;
    E12LayerShadows lsh{};
    if (!any_paged && e12_decode::e12_decode_enabled()) {
        for (int i = 0; i < n_layers; ++i) {
            E12PooledShadow sh{};
            if (e12_decode_lookup_pooled(layers.pooled[i], sh)) {
                lsh.q8[i] = sh.q8;
                lsh.meta[i] = sh.meta;
                any_e12 = true;
            }
        }
    }
    const int e12_mode = e12_decode::e12_decode_mode();
    if (any_paged) {
        if (rt.cos != nullptr)
            append_layers_paged<true><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
                pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
                k.attn_factor, mrope_table(), rt);
        else
            append_layers_paged<false><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
                pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
                k.attn_factor, mrope_table(), rt);
    } else if (any_e12) {
        if (e12_mode == e12_decode::kE12ModeFp16) {
            if (rt.cos != nullptr)
                append_layers_e12<true, e12_decode::kE12ModeFp16><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
                    pos_base, epsilon, layers, lsh, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
                    k.attn_factor, mrope_table(), rt);
            else
                append_layers_e12<false, e12_decode::kE12ModeFp16><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
                    pos_base, epsilon, layers, lsh, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
                    k.attn_factor, mrope_table(), rt);
        } else {
            if (rt.cos != nullptr)
                append_layers_e12<true, e12_decode::kE12ModeInt8><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
                    pos_base, epsilon, layers, lsh, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
                    k.attn_factor, mrope_table(), rt);
            else
                append_layers_e12<false, e12_decode::kE12ModeInt8><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
                    pos_base, epsilon, layers, lsh, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
                    k.attn_factor, mrope_table(), rt);
        }
    } else
#else
    (void) any_paged;
#endif
    if (rt.cos != nullptr)
        append_layers<true><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    else
        append_layers<false><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                               const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    native_qsa_indexer_append_steps(raw, relative_pos_device, 0, 1, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream);
}
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    {   // #5822: the failed predicate and its values, not one text for seven causes (qsa_batch_check.hpp)
        QsaBatchArgs ca;
        ca.has_stream = stream != nullptr;
        ca.idx_dim = s.idx_dim; ca.idx_block = s.idx_block; ca.n_rot = s.n_rot;
        ca.want_dim = D; ca.want_block = R; ca.want_rot = ROT;
        ca.n = n; ca.p0 = p0; ca.max_cells = max_cells; ca.pos_base = pos_base; ca.epsilon = epsilon;
        ca.rope_problem = rope_scaling_invalid(scaling);
        const std::string why = qsa_batch_problem(ca);
        if (!why.empty()) throw std::invalid_argument(why);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const float fsf = k.freq_scale, cl = k.corr_low, ch = k.corr_high, ef = k.ext_factor, ms = k.attn_factor;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t* mtab = mrope_table();
    const RopeTab rt = rope_table_for(scaling);
#if !defined(__HIPCC__)
    E12PooledShadow sh{};
    const int e12_mode = e12_decode::e12_decode_mode();
    const bool use_e12 = e12_mode != e12_decode::kE12ModeOff && e12_decode_lookup_pooled(b.pooled, sh);
#endif
    if (p0 == 0) {
#if !defined(__HIPCC__)
        if (b.page_table != nullptr) {
            if (rt.cos != nullptr)
                append_first<true, 0, true><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                   fsf, cl, ch, ef, ms, mtab, rt, nullptr, nullptr, b.page_table);
            else
                append_first<false, 0, true><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                    fsf, cl, ch, ef, ms, mtab, rt, nullptr, nullptr, b.page_table);
        } else if (use_e12) {
            if (e12_mode == e12_decode::kE12ModeFp16) {
                if (rt.cos != nullptr)
                    append_first<true, e12_decode::kE12ModeFp16, false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                                        fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta, nullptr);
                else
                    append_first<false, e12_decode::kE12ModeFp16, false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                                         fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta, nullptr);
            } else {
                if (rt.cos != nullptr)
                    append_first<true, e12_decode::kE12ModeInt8, false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                                        fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta, nullptr);
                else
                    append_first<false, e12_decode::kE12ModeInt8, false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                                         fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta, nullptr);
            }
        } else
#endif
        if (rt.cos != nullptr)
            append_first<true><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                      fsf, cl, ch, ef, ms, mtab, rt);
        else
            append_first<false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                       fsf, cl, ch, ef, ms, mtab, rt);
    }
    // completed blocks: those whose last cell (4b+3) lies in [p0, p0 + n)
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;       // the smallest b with 4b+3 >= p0
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;   // the largest b with 4b+3 <= p0+n-1
#if !defined(__HIPCC__)
    if (hi >= first && b.page_table != nullptr) {
        if (rt.cos != nullptr)
            append_blocks<true, 0, true><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, nullptr, nullptr, b.page_table);
        else
            append_blocks<false, 0, true><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, nullptr, nullptr, b.page_table);
    } else if (use_e12 && hi >= first) {
        if (e12_mode == e12_decode::kE12ModeFp16) {
            if (rt.cos != nullptr)
                append_blocks<true, e12_decode::kE12ModeFp16, false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta, nullptr);
            else
                append_blocks<false, e12_decode::kE12ModeFp16, false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta, nullptr);
        } else {
            if (rt.cos != nullptr)
                append_blocks<true, e12_decode::kE12ModeInt8, false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta, nullptr);
            else
                append_blocks<false, e12_decode::kE12ModeInt8, false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, sh.q8, sh.meta, nullptr);
        }
    } else
#endif
    if (hi >= first && rt.cos != nullptr)
        append_blocks<true><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
            b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
    else if (hi >= first)
        append_blocks<false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
            b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
    append_tail<<<R - 1, D, 0, st>>>(raw, n, p0, b.tail);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_qsa_tree_intra_block_scores(const float* idx_tail, const float* idx_raw, const float* gamma,
                                        float epsilon, const float* q_idx, const int32_t* step_in,
                                        const int32_t* step_sel, const uint32_t* d_anc_mask, int T,
                                        int64_t max_blocks, const QsaShapes& s, const RopeScaling& scaling,
                                        float* scores, void* stream) {
    if (T <= 0 || T > 32 || max_blocks <= 0) return;
    if (s.idx_dim != D || s.idx_block != R || s.idx_n_head != 4 || s.n_rot != ROT)
        throw std::invalid_argument("native_qsa_tree_intra_block_scores: unsupported QSA shape");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    // Max completed intra-window blocks across depth < T is ceil((3 + T) / 4).
    const unsigned max_intra_b = (unsigned) ((3 + T + 3) / 4);
    const dim3 grid((unsigned) T, max_intra_b, 1u);
    if (rt.cos != nullptr) {
        tree_intra_block_scores_kernel<true><<<grid, 128, 0, st>>>(
            idx_tail, idx_raw, gamma, epsilon, q_idx, step_in, step_sel, d_anc_mask, max_blocks,
            theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            mrope_table(), rt, scores);
    } else {
        tree_intra_block_scores_kernel<false><<<grid, 128, 0, st>>>(
            idx_tail, idx_raw, gamma, epsilon, q_idx, step_in, step_sel, d_anc_mask, max_blocks,
            theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            mrope_table(), rt, scores);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}


namespace {
struct E12ShadowEntry {
    const float* pooled = nullptr;
    E12PooledShadow shadow{};
};
struct E12ShadowRegistry {
    std::mutex mu;
    std::vector<E12ShadowEntry> entries;
};
E12ShadowRegistry& e12_shadow_registry() {
    static E12ShadowRegistry* reg = new E12ShadowRegistry;
    return *reg;
}
} // namespace

void e12_decode_register_pooled(const float* pooled, int8_t* q8, uint32_t* meta, int64_t rows, bool host_fp32) {
    if (pooled == nullptr || q8 == nullptr || meta == nullptr || rows <= 0) return;
    E12ShadowRegistry& reg = e12_shadow_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (auto& e : reg.entries) {
        if (e.pooled == pooled) {
            e.shadow = {q8, meta, rows, host_fp32};
            return;
        }
    }
    reg.entries.push_back({pooled, {q8, meta, rows, host_fp32}});
}

void e12_decode_unregister_pooled(const float* pooled) {
    if (pooled == nullptr) return;
    E12ShadowRegistry& reg = e12_shadow_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (std::size_t i = 0; i < reg.entries.size(); ++i) {
        if (reg.entries[i].pooled == pooled) {
            reg.entries[i] = reg.entries.back();
            reg.entries.pop_back();
            return;
        }
    }
}

bool e12_decode_lookup_pooled(const float* pooled, E12PooledShadow& out) {
    if (pooled == nullptr) return false;
    E12ShadowRegistry& reg = e12_shadow_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (const auto& e : reg.entries) {
        if (e.pooled == pooled) {
            out = e.shadow;
            return out.q8 != nullptr && out.meta != nullptr && out.rows > 0;
        }
    }
    return false;
}

void e12_decode_quantize_pooled_rows(const float* pooled, int8_t* q8, uint32_t* meta,
                                     int64_t row_begin, int64_t row_count, void* stream) {
#if !defined(__HIPCC__)
    if (pooled == nullptr || q8 == nullptr || meta == nullptr || row_begin < 0 || row_count <= 0) return;
    const unsigned grid = (unsigned) (row_count < 65535 ? row_count : 65535);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (e12_decode::e12_decode_fp16_enabled()) {
        e12_quantize_rows_kernel<e12_decode::kE12ModeFp16><<<grid, THREADS, 0, cs>>>(
            pooled, q8, meta, row_begin, row_count);
    } else {
        e12_quantize_rows_kernel<e12_decode::kE12ModeInt8><<<grid, THREADS, 0, cs>>>(
            pooled, q8, meta, row_begin, row_count);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
#else
    (void) pooled; (void) q8; (void) meta; (void) row_begin; (void) row_count; (void) stream;
#endif
}

void e12_decode_zero_pooled(float* pooled, int8_t* q8, uint32_t* meta, int64_t rows, void* stream) {
#if !defined(__HIPCC__)
    if (rows <= 0 || (pooled == nullptr && q8 == nullptr && meta == nullptr)) return;
    const int64_t blocks = (rows + 7) / 8;
    const unsigned grid = (unsigned) (blocks < 256 ? (blocks > 0 ? blocks : 1) : 256);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (e12_decode::e12_decode_fp16_enabled()) {
        e12_zero_pooled_kernel<true><<<grid, THREADS, 0, cs>>>(pooled, q8, meta, rows);
    } else {
        e12_zero_pooled_kernel<false><<<grid, THREADS, 0, cs>>>(pooled, q8, meta, rows);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
#else
    (void) pooled; (void) q8; (void) meta; (void) rows; (void) stream;
#endif
}
} // namespace strata::kernels
