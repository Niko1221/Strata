// Strata's own small decode-side kernels for the Hy4-Flash GGUF engine: the rule E activation quantisers (plain and
// fused with SwiGLU), the weighted expert combine, the weight dequantiser to F32 and the BF16 matvec. Clean-room.
#include "strata/hy4flash_gguf/own_decode.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "own/act_quant.cuh"
#include "own/swiglu_math.hpp"

namespace strata::hy4_flash::own {
namespace {

namespace iqtab {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab

__device__ __forceinline__ unsigned ksigns8_misc(unsigned v) {
    v &= 127u;
    return v | ((static_cast<unsigned>(__popc(v)) & 1u) << 7);
}

__device__ __forceinline__ int q3k_scale_misc(const unsigned char* sc, int is) {
    const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

constexpr int kThreads = 128;

unsigned grid_for(long long n, int threads = kThreads) { return (unsigned) std::max<long long>(1, (n + threads - 1) / threads); }

void need_stream(const char* who, const void* stream) {
    if (stream == nullptr) throw std::invalid_argument(std::string(who) + ": a non-null stream is required");
}

// ------------------------------------------------------------------ activation quantisers

template <bool VEC>
__global__ void quant_k(const float* x, char* out, long long n_blocks, int nb, int K, size_t row, size_t dsz) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    float v[32];
    load32<VEC>(x + i * 32, v);
    store_dec_block(out, i, nb, K, row, dsz, v);
}

// own_silu: the exponential shared with the CPU expert rows (own/swiglu_math.hpp), so that both quantise the same h
__device__ __forceinline__ float silu_dev(float g) { return own_silu(g); }

/// CLAMP: gate bounded above by `limit` only, up at both ends. MASKED: columns with mask[col] < 0 are skipped.
template <bool VEC, bool CLAMP, bool MASKED>
__global__ void swiglu_quant_k(const float* gate, const float* up, char* out, long long n_blocks, int blocks_per_col, int K, size_t row, size_t dsz,
                               float limit, const int32_t* mask) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    if (MASKED && mask[i / blocks_per_col] < 0) return;
    float g[32], u[32], h[32];
    load32<VEC>(gate + i * 32, g);
    load32<VEC>(up + i * 32, u);
#pragma unroll
    for (int e = 0; e < 32; ++e) {
        float ge = g[e], ue = u[e];
        if (CLAMP) {
            ge = fminf(ge, limit);
            ue = fminf(fmaxf(ue, -limit), limit);
        }
        h[e] = __fmul_rn(silu_dev(ge), ue);
    }
    store_dec_block(out, i, blocks_per_col, K, row, dsz, h);
}

bool aligned16(const void* a, const void* b = nullptr) {
    return ((reinterpret_cast<std::uintptr_t>(a) | (b ? reinterpret_cast<std::uintptr_t>(b) : 0)) & 15u) == 0;
}

template <bool CLAMP, bool MASKED>
void swiglu_launch(const char* who, const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                   const int32_t* mask, void* stream) {
    need_stream(who, stream);
    if (n_in <= 0 || n_in % 32 != 0 || ncols < 1) throw std::invalid_argument(std::string(who) + ": bad shape");
    const long long nb = (long long) ncols * (n_in / 32);
    const auto s = static_cast<cudaStream_t>(stream);
    auto* o = static_cast<char*>(out);
    const size_t row = act_row_size(n_in), dsz = row_dsz(n_in);
    if (aligned16(gate, up))
        swiglu_quant_k<true, CLAMP, MASKED><<<grid_for(nb), kThreads, 0, s>>>(gate, up, o, nb, n_in / 32, n_in, row, dsz, limit, mask);
    else
        swiglu_quant_k<false, CLAMP, MASKED><<<grid_for(nb), kThreads, 0, s>>>(gate, up, o, nb, n_in / 32, n_in, row, dsz, limit, mask);
}

// ------------------------------------------------------------------ expert combine

__global__ void combine_k(const float* parts, const float* weights, const float* shared, float* out, long long n_embd,
                          int k, long long total) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long t = i / n_embd, e = i - t * n_embd;
    const float* pr = parts + t * k * n_embd + e;
    const float* wr = weights + t * k;
    float acc = __fmul_rn(pr[0], wr[0]);
    for (int j = 1; j < k; ++j) acc = __fmaf_rn(pr[(long long) j * n_embd], wr[j], acc);
    if (shared != nullptr) acc = __fadd_rn(acc, shared[i]);
    out[i] = acc;
}

// ------------------------------------------------------------------ dequantisation to F32

__device__ __forceinline__ float half_bits(unsigned bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }

__global__ void dequant_k(int type, const unsigned char* blocks, long long row0, long long rows, long long cols, float* out) {
    const long long e = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= rows * cols) return;
    const long long r = row0 + e / cols;
    const int c = (int) (e % cols);
    float v;
    switch (type) {
        case kTypeQ8_0: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 34;
            const float d = half_bits(b[0] | (b[1] << 8));
            v = __fmul_rn(d, (float) (int) (signed char) b[2 + (c & 31)]);
            break;
        }
        case kTypeQ4_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 144;
            const int i = c & 255, g = i >> 6, hh = (i >> 5) & 1, l = i & 31, j = 2 * g + hh;
            const float d = half_bits(b[0] | (b[1] << 8)), dmin = half_bits(b[2] | (b[3] << 8));
            const unsigned char* sc = b + 4;
            int s, m;
            if (j < 4) {
                s = sc[j] & 63;
                m = sc[j + 4] & 63;
            } else {
                s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
                m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
            const unsigned char qb = b[16 + 32 * g + l];
            const int q = hh ? (qb >> 4) : (qb & 15);
            v = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) s), (float) q), __fmul_rn(dmin, (float) m));
            break;
        }
        case kTypeQ6_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 210;
            const int i = c & 255, n = i >> 7, p = (i >> 5) & 3, l = i & 31;
            const unsigned char qlb = b[64 * n + (p & 1) * 32 + l];
            const int low4 = (p >> 1) ? (qlb >> 4) : (qlb & 15);
            const int high2 = (b[128 + 32 * n + l] >> (2 * p)) & 3;
            const int q = low4 + 16 * high2 - 32;
            const int sc = (int) (signed char) b[192 + 8 * n + 2 * p + (l >> 4)];
            const float d = half_bits(b[208] | (b[209] << 8));
            v = __fmul_rn(__fmul_rn(d, (float) sc), (float) q);
            break;
        }
        case kTypeQ3_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 110;
            const int i = c & 255, ib = i >> 5, l = i & 31;
            const int n = ib >> 2, qj = ib & 3;
            const int ql = (b[32 + 32 * n + l] >> (2 * qj)) & 3;
            const int hm = (b[l] >> (4 * n + qj)) & 1;
            const int q = ql - (hm ? 0 : 4);
            const int sc = q3k_scale_misc(b + 96, 8 * n + 2 * qj + (l >> 4));
            const float d = half_bits(b[108] | (b[109] << 8));
            v = __fmul_rn(__fmul_rn(d, (float) sc), (float) q);
            break;
        }
        case kTypeIQ2_XXS: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 66;
            const int i = c & 255, ib = i >> 5, l = (i >> 3) & 3, j = i & 7;
            const unsigned char* q = b + 2 + 8 * ib;
            const unsigned aux = (unsigned) q[4] | ((unsigned) q[5] << 8) | ((unsigned) q[6] << 16) | ((unsigned) q[7] << 24);
            const uint64_t g64 = iqtab::iq2xxs_grid[q[l]];
            const int mag = (int) ((g64 >> (8 * j)) & 0xffu);
            const unsigned sg = ksigns8_misc(aux >> (7 * l));
            const int sgn = ((sg >> j) & 1u) ? -1 : 1;
            const int sc = 2 * (int) (aux >> 28) + 1;
            const float d = __fmul_rn(half_bits(b[0] | (b[1] << 8)), 0.125f);
            v = __fmul_rn(__fmul_rn(d, (float) sc), (float) (sgn * mag));
            break;
        }
        case kTypeIQ3_XXS: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 98;
            const int i = c & 255, ib = i >> 5, l = (i >> 3) & 3, j = i & 7;
            const unsigned char* qs = b + 2;
            const unsigned gidx = qs[8 * ib + 2 * l + (j >> 2)];
            const unsigned g32 = iqtab::iq3xxs_grid[gidx];
            const int mag = (int) ((g32 >> (8 * (j & 3))) & 0xffu);
            const unsigned char* ap = qs + 64 + 4 * ib;
            const unsigned aux = (unsigned) ap[0] | ((unsigned) ap[1] << 8) | ((unsigned) ap[2] << 16) | ((unsigned) ap[3] << 24);
            const unsigned sg = ksigns8_misc(aux >> (7 * l));
            const int sgn = ((sg >> j) & 1u) ? -1 : 1;
            const int sc = 2 * (int) (aux >> 28) + 1;
            const float d = __fmul_rn(half_bits(b[0] | (b[1] << 8)), 0.25f);
            v = __fmul_rn(__fmul_rn(d, (float) sc), (float) (sgn * mag));
            break;
        }
        case kTypeBF16: {
            const unsigned short* h = reinterpret_cast<const unsigned short*>(blocks) + r * cols + c;
            v = __uint_as_float(((unsigned) *h) << 16);
            break;
        }
        case kTypeF16: {
            const unsigned short* h = reinterpret_cast<const unsigned short*>(blocks) + r * cols + c;
            v = half_bits(*h);
            break;
        }
        default: {
            v = reinterpret_cast<const float*>(blocks)[r * cols + c];
            break;
        }
    }
    out[e] = v;
}

// ------------------------------------------------------------------ BF16 matvec

/// Element i of a row belongs to lane (i >> 3) & 31; a lane adds its elements in increasing i with one fma chain a
/// column; the 32 partials are added by the xor butterfly 16, 8, 4, 2, 1.
/// Supports 1..NC active columns and `gridDim.y` independent groups in one launch.
template <int NC, bool VEC, bool XV>
__global__ void __launch_bounds__(128) bf16_k(const float* x, const unsigned short* w, std::size_t w_stride_bytes,
                                              float* y, long long n_in, long long n_out, int nc_active, int ncols_total) {
    const int lane = threadIdx.x & 31;
    const long long row = (long long) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int g = (int) blockIdx.y;
    const unsigned short* wr = reinterpret_cast<const unsigned short*>(reinterpret_cast<const char*>(w) + (std::size_t) g * w_stride_bytes) + row * n_in;
    const float* xg = x + (long long) g * ncols_total * n_in;
    float* yg = y + (long long) g * ncols_total * n_out;
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
    for (long long c = lane; c * 8 < n_in; c += 32) {
        unsigned short wv[8];
        if (VEC) {
            const uint4 t = __ldg(reinterpret_cast<const uint4*>(wr) + c);
            wv[0] = (unsigned short) t.x; wv[1] = (unsigned short) (t.x >> 16);
            wv[2] = (unsigned short) t.y; wv[3] = (unsigned short) (t.y >> 16);
            wv[4] = (unsigned short) t.z; wv[5] = (unsigned short) (t.z >> 16);
            wv[6] = (unsigned short) t.w; wv[7] = (unsigned short) (t.w >> 16);
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) wv[t] = (c * 8 + t < n_in) ? __ldg(wr + c * 8 + t) : (unsigned short) 0;
        }
        float xr[NC][8];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc_active) {
                if (XV) {   // 16-byte aligned activations: two vector loads a column
                    const float4* xp = reinterpret_cast<const float4*>(xg + (long long) j * n_in + c * 8);
                    const float4 a = __ldg(xp), b = __ldg(xp + 1);
                    xr[j][0] = a.x; xr[j][1] = a.y; xr[j][2] = a.z; xr[j][3] = a.w;
                    xr[j][4] = b.x; xr[j][5] = b.y; xr[j][6] = b.z; xr[j][7] = b.w;
                } else {
#pragma unroll
                    for (int t = 0; t < 8; ++t) xr[j][t] = (VEC || c * 8 + t < n_in) ? __ldg(xg + (long long) j * n_in + c * 8 + t) : 0.0f;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float wf = __uint_as_float(((unsigned) wv[t]) << 16);
            if (VEC || c * 8 + t < n_in) {
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    if (j < nc_active) acc[j] = __fmaf_rn(xr[j][t], wf, acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < nc_active) {
            float v = acc[j];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
            if (lane == 0) yg[(long long) j * n_out + row] = v;
        }
    }
}

template <int NC>
void bf16_launch_g(const float* x, const unsigned short* w, std::size_t w_stride_bytes, float* y,
                   long long n_in, long long n_out, int n_group, int nc_active, int ncols_total, cudaStream_t s) {
    const dim3 grid((unsigned) ((n_out + 3) / 4), (unsigned) n_group, 1);
    const bool w_aligned = n_in % 8 == 0 && aligned16(w) && (w_stride_bytes % 16 == 0);
    if (w_aligned) {
        if (aligned16(x) && ((long long) ncols_total * n_in * 4) % 16 == 0)
            bf16_k<NC, true, true><<<grid, 128, 0, s>>>(x, w, w_stride_bytes, y, n_in, n_out, nc_active, ncols_total);
        else
            bf16_k<NC, true, false><<<grid, 128, 0, s>>>(x, w, w_stride_bytes, y, n_in, n_out, nc_active, ncols_total);
    } else {
        bf16_k<NC, false, false><<<grid, 128, 0, s>>>(x, w, w_stride_bytes, y, n_in, n_out, nc_active, ncols_total);
    }
}

}  // namespace

void quantize_act(const float* x, void* out, int n_in, int ncols, void* stream) {
    need_stream("quantize_act", stream);
    if (n_in <= 0 || n_in % 32 != 0 || ncols < 1) throw std::invalid_argument("quantize_act: n_in must be a positive multiple of 32");
    const long long nb = (long long) ncols * (n_in / 32);
    const auto s = static_cast<cudaStream_t>(stream);
    if (aligned16(x))
        quant_k<true><<<grid_for(nb), kThreads, 0, s>>>(x, static_cast<char*>(out), nb, n_in / 32, n_in, act_row_size(n_in), row_dsz(n_in));
    else
        quant_k<false><<<grid_for(nb), kThreads, 0, s>>>(x, static_cast<char*>(out), nb, n_in / 32, n_in, act_row_size(n_in), row_dsz(n_in));
}

void swiglu_quantize_act(const float* gate, const float* up, void* out, int n_in, int ncols, void* stream) {
    swiglu_launch<false, false>("swiglu_quantize_act", gate, up, out, n_in, ncols, 0.0f, nullptr, stream);
}

void swiglu_clamp_quantize_act(const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                               void* stream) {
    swiglu_launch<true, false>("swiglu_clamp_quantize_act", gate, up, out, n_in, ncols, limit, nullptr, stream);
}

void swiglu_clamp_quantize_act_masked(const float* gate, const float* up, void* out, int n_in, int ncols, float limit,
                                      const int32_t* mask, void* stream) {
    if (mask == nullptr) throw std::invalid_argument("swiglu_clamp_quantize_act_masked: the mask is required");
    swiglu_launch<true, true>("swiglu_clamp_quantize_act_masked", gate, up, out, n_in, ncols, limit, mask, stream);
}

void moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output, std::int64_t n_embd,
                       std::int64_t k, int n_tok, void* stream) {
    need_stream("moe_combine_multi", stream);
    if (n_embd < 1 || k < 1 || n_tok < 1) throw std::invalid_argument("moe_combine_multi: bad shape");
    const long long total = (long long) n_tok * n_embd;
    combine_k<<<grid_for(total, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(parts, weights, shared, output, n_embd,
                                                                                     (int) k, total);
}

bool dequant_f32(int type, const void* blocks, std::int64_t row0, std::int64_t rows, std::int64_t cols, float* out,
                 void* stream) {
    const bool known = type == kTypeQ8_0 || type == kTypeQ3_K || type == kTypeQ4_K || type == kTypeQ6_K ||
                       type == kTypeIQ2_XXS || type == kTypeIQ3_XXS || type == kTypeBF16 ||
                       type == kTypeF16 || type == kTypeF32;
    if (!known || stream == nullptr || rows < 1 || cols < 1) return false;
    const bool b256 = type == kTypeQ3_K || type == kTypeQ4_K || type == kTypeQ6_K ||
                      type == kTypeIQ2_XXS || type == kTypeIQ3_XXS;
    if ((type == kTypeQ8_0 && cols % 32 != 0) || (b256 && cols % 256 != 0)) return false;
    const long long n = rows * cols;
    dequant_k<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        type, static_cast<const unsigned char*>(blocks), row0, rows, cols, out);
    return true;
}

void bf16_gemv(const float* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out, void* stream) {
    bf16_gemv_cols(x, w, y, n_in, n_out, 1, stream);
}

void bf16_gemv_cols(const float* x, const std::uint16_t* w, float* y, std::int64_t n_in, std::int64_t n_out, int ncols,
                    void* stream) {
    bf16_gemv_grouped(x, w, 0, y, n_in, n_out, 1, ncols, stream);
}

void bf16_gemv_grouped(const float* x, const void* w, std::size_t w_stride_bytes, float* y, std::int64_t n_in,
                       std::int64_t n_out, int n_group, int ncols, void* stream) {
    need_stream("bf16_gemv_grouped", stream);
    if (n_in < 2 || n_in % 2 != 0 || n_out < 1 || n_group < 1 || ncols < 1)
        throw std::invalid_argument("bf16_gemv_grouped: bad shape");
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* wv = static_cast<const unsigned short*>(w);
    for (int c0 = 0; c0 < ncols;) {
        const int left = ncols - c0;
        const int take = left > 8 ? 8 : left;
        const float* xc = x + (std::int64_t) c0 * n_in;
        float* yc = y + (std::int64_t) c0 * n_out;
        if (take >= 5) bf16_launch_g<8>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, take, ncols, s);
        else if (take >= 3) bf16_launch_g<4>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, take, ncols, s);
        else if (take == 2) bf16_launch_g<2>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, 2, ncols, s);
        else bf16_launch_g<1>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, 1, ncols, s);
        c0 += take;
    }
}

}  // namespace strata::hy4_flash::own
