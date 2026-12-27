// Strata's own small decode-side kernels for the Hy4-Flash GGUF engine: the rule E activation quantisers (plain and
// fused with SwiGLU), the weighted expert combine, the weight dequantiser to F32 and the BF16 matvec. Clean-room.
#include "strata/hy4flash_gguf/own.hpp"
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

__device__ __forceinline__ float e8m0_half_dev(unsigned char raw) {
    if (raw == 255) return 0.0f;
    return ldexpf(1.0f, static_cast<int>(raw) - 127) * 0.5f;
}

__device__ __forceinline__ float ue4m3_half_dev(unsigned char raw) {
    const int e = (raw >> 3) & 0x0Fu, m = raw & 7;
    if (e == 0) return ldexpf(static_cast<float>(m), -9) * 0.5f;
    if (e == 15 && m == 7) return 0.0f;
    return (1.0f + static_cast<float>(m) * 0.125f) * ldexpf(1.0f, e - 7) * 0.5f;
}

__device__ __forceinline__ float dequant_elem(int type, const unsigned char* blocks, long long r, int c, long long cols) {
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
        case kTypeQ2_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 84;
            const int i = c & 255, n = i >> 7, sub = (i >> 5) & 3, l = i & 31;
            const float d = half_bits(b[80] | (b[81] << 8)), dmin = half_bits(b[82] | (b[83] << 8));
            const unsigned char scb = b[8 * n + 2 * sub + (l >> 4)];
            const int q = (b[16 + 32 * n + l] >> (2 * sub)) & 3;
            v = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) (scb & 15)), (float) q), __fmul_rn(dmin, (float) (scb >> 4)));
            break;
        }
        case kTypeQ5_K: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 176;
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
            const unsigned char qb = b[48 + 32 * g + l];
            const int q = (hh ? (qb >> 4) : (qb & 15)) | (((b[16 + l] >> j) & 1) << 4);
            v = __fsub_rn(__fmul_rn(__fmul_rn(d, (float) s), (float) q), __fmul_rn(dmin, (float) m));
            break;
        }
        case kTypeIQ2_XS: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 74;
            const int i = c & 255, ib = i >> 5, l = (i >> 3) & 3, j = i & 7;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned sc_byte = b[66 + ib];
            const unsigned sc_nib = (l < 2) ? (sc_byte & 15u) : (sc_byte >> 4);
            const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float) sc_nib)), 0.25f);
            const unsigned char* qp = b + 2 + 8 * ib + 2 * l;
            const unsigned q16 = (unsigned) qp[0] | ((unsigned) qp[1] << 8);
            const uint64_t g64 = iqtab::iq2xs_grid[q16 & 511u];
            const unsigned sg = iqtab::ksigns_iq2xs[q16 >> 9];
            const int mag = (int) ((g64 >> (8 * j)) & 0xffu);
            const int sgn = ((sg >> j) & 1u) ? -1 : 1;
            v = __fmul_rn(db, (float) (sgn * mag));
            break;
        }
        case kTypeIQ4_NL: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 18;
            const int i = c & 31, hh = i >> 4, j = i & 15;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned qb = b[2 + j];
            const int q = iqtab::kvalues_iq4nl[hh ? (qb >> 4) : (qb & 15u)];
            v = __fmul_rn(d, (float) q);
            break;
        }
        case kTypeIQ3_S: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 110;
            const int i = c & 255, ib32 = i >> 5, l = (i >> 3) & 3, h4 = (i >> 2) & 1, k = i & 3;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned sc_byte = b[106 + (ib32 >> 1)];
            const unsigned sc_nib = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 15u);
            const float db = __fmul_rn(d, __fadd_rn(1.0f, __fmul_rn(2.0f, (float) sc_nib)));
            const unsigned qh_b = b[66 + ib32];
            const unsigned idx = (unsigned) b[2 + 8 * ib32 + 2 * l + h4] | ((qh_b << (8 - 2 * l - h4)) & 0x100u);
            const unsigned gv = (iqtab::iq3s_grid[idx] >> (8 * k)) & 0xFFu;
            const unsigned sn = b[74 + 4 * ib32 + l];
            const int sgv = (sn & (1u << (4 * h4 + k))) ? -(int) gv : (int) gv;
            v = __fmul_rn(db, (float) sgv);
            break;
        }
        case kTypeIQ2_S: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 82;
            const int i = c & 255, ib32 = i >> 5, l = (i >> 3) & 3, k = i & 7;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned sc_byte = b[74 + ib32];
            const unsigned sc_nib = (l < 2) ? (sc_byte & 15u) : (sc_byte >> 4);
            const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float) sc_nib)), 0.25f);
            const unsigned idx = (unsigned) b[2 + 4 * ib32 + l] | (((unsigned) b[66 + ib32] << (8 - 2 * l)) & 0x300u);
            const unsigned gv = (unsigned) ((iqtab::iq2s_grid[idx] >> (8 * k)) & 0xFFu);
            const unsigned sn = b[34 + 4 * ib32 + l];
            const int sgv = (sn & (1u << k)) ? -(int) gv : (int) gv;
            v = __fmul_rn(db, (float) sgv);
            break;
        }
        case kTypeIQ4_XS: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 136;
            const int i = c & 255, ib = i >> 5, hh = (i >> 4) & 1, j = i & 15;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned scales_h = (unsigned) b[2] | ((unsigned) b[3] << 8);
            const int ls = (int) (((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = __fmul_rn(d, (float) (ls - 32));
            const unsigned qb = b[8 + 16 * ib + j];
            const int q = iqtab::kvalues_iq4nl[hh ? (qb >> 4) : (qb & 15u)];
            v = __fmul_rn(dl, (float) q);
            break;
        }
        case kTypeMXFP4: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 17;
            const int i = c & 31, hh = i >> 4, j = i & 15;
            const float d = e8m0_half_dev(b[0]);
            const unsigned qb = b[1 + j];
            const int q = iqtab::kvalues_fp4[hh ? (qb >> 4) : (qb & 15u)];
            v = __fmul_rn(d, (float) q);
            break;
        }
        case kTypeNVFP4: {
            const unsigned char* b = blocks + (r * (cols / 64) + c / 64) * 36;
            const int i = c & 63, sub16 = i >> 4, hh = (i >> 3) & 1, j = i & 7;
            const float d = ue4m3_half_dev(b[sub16]);
            const unsigned qb = b[4 + 8 * sub16 + j];
            const int q = iqtab::kvalues_fp4[hh ? (qb >> 4) : (qb & 15u)];
            v = __fmul_rn(d, (float) q);
            break;
        }
        case kTypeQ4_0: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 18;
            const int i = c & 31, hh = i >> 4, j = i & 15;
            const float d = half_bits(b[0] | (b[1] << 8));
            const int q = (int) (hh ? (b[2 + j] >> 4) : (b[2 + j] & 15u)) - 8;
            v = __fmul_rn(d, (float) q);
            break;
        }
        case kTypeQ4_1: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 20;
            const int i = c & 31, hh = i >> 4, j = i & 15;
            const float d = half_bits(b[0] | (b[1] << 8));
            const float m = half_bits(b[2] | (b[3] << 8));
            const int q = (int) (hh ? (b[4 + j] >> 4) : (b[4 + j] & 15u));
            v = __fmaf_rn(d, (float) q, m);
            break;
        }
        case kTypeQ5_0: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 22;
            const int i = c & 31, hh = i >> 4, j = i & 15;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned qh = (unsigned) b[2] | ((unsigned) b[3] << 8) | ((unsigned) b[4] << 16) | ((unsigned) b[5] << 24);
            const unsigned lo = hh ? (b[6 + j] >> 4) : (b[6 + j] & 15u);
            const unsigned hi = ((qh >> i) & 1u) << 4;
            v = __fmul_rn(d, (float) ((int) (lo | hi) - 16));
            break;
        }
        case kTypeQ5_1: {
            const unsigned char* b = blocks + (r * (cols / 32) + c / 32) * 24;
            const int i = c & 31, hh = i >> 4, j = i & 15;
            const float d = half_bits(b[0] | (b[1] << 8));
            const float m = half_bits(b[2] | (b[3] << 8));
            const unsigned qh = (unsigned) b[4] | ((unsigned) b[5] << 8) | ((unsigned) b[6] << 16) | ((unsigned) b[7] << 24);
            const unsigned lo = hh ? (b[8 + j] >> 4) : (b[8 + j] & 15u);
            const unsigned hi = ((qh >> i) & 1u) << 4;
            v = __fmaf_rn(d, (float) (lo | hi), m);
            break;
        }
        case kTypeIQ1_S: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 50;
            const int i = c & 255, ib = i >> 5, l = (i >> 3) & 3, k = i & 7;
            const float d = half_bits(b[0] | (b[1] << 8));
            const unsigned qh = (unsigned) b[34 + 2 * ib] | ((unsigned) b[35 + 2 * ib] << 8);
            const float dl = __fmul_rn(d, (float) (2 * ((qh >> 12) & 7u) + 1));
            const int delta8 = (qh & 0x8000u) ? -1 : 1;
            const unsigned idx = (unsigned) b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
            const int gv = (int) ((iqtab::iq1s_grid_gpu[idx] >> (8 * (k & 3) + 4 * (k >> 2))) & 0x0Fu) - 1;
            v = __fmul_rn(__fmul_rn(dl, 0.125f), (float) (8 * gv + delta8));
            break;
        }
        case kTypeIQ1_M: {
            const unsigned char* b = blocks + (r * (cols / 256) + c / 256) * 56;
            const int i = c & 255, ib = i >> 5, l = (i >> 3) & 3, k = i & 7;
            const unsigned sc0 = (unsigned) b[48] | ((unsigned) b[49] << 8);
            const unsigned sc1 = (unsigned) b[50] | ((unsigned) b[51] << 8);
            const unsigned sc2 = (unsigned) b[52] | ((unsigned) b[53] << 8);
            const unsigned sc3 = (unsigned) b[54] | ((unsigned) b[55] << 8);
            const unsigned d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
            const float d = half_bits((unsigned short) d16);
            const unsigned scw = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
            const unsigned sc3b = (scw >> (6 * (ib & 1) + (l >= 2 ? 3 : 0))) & 7u;
            const float dl = __fmul_rn(d, (float) (2 * sc3b + 1));
            const unsigned qhb = b[32 + 2 * ib + (l >> 1)];
            const unsigned idx = (unsigned) b[4 * ib + l] | (((qhb << ((l & 1) ? 4 : 8)) & 0x700u));
            const int delta8 = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -1 : 1;
            const int gv = (int) ((iqtab::iq1s_grid_gpu[idx] >> (8 * (k & 3) + 4 * (k >> 2))) & 0x0Fu) - 1;
            v = __fmul_rn(__fmul_rn(dl, 0.125f), (float) (8 * gv + delta8));
            break;
        }
        case kTypeQ1_0: {
            const unsigned char* b = blocks + (r * (cols / 128) + c / 128) * 18;
            const int i = c & 127;
            const float d = half_bits(b[0] | (b[1] << 8));
            v = ((b[2 + (i >> 3)] >> (i & 7)) & 1u) ? d : -d;
            break;
        }
        case kTypeQ2_0: {
            const unsigned char* b = blocks + (r * (cols / 64) + c / 64) * 18;
            const int i = c & 63;
            const float d = half_bits(b[0] | (b[1] << 8));
            const int q = (int) ((b[2 + (i >> 2)] >> ((i & 3) * 2)) & 3u) - 1;
            v = __fmul_rn(d, (float) q);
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
    return v;
}

__global__ void dequant_k(int type, const unsigned char* blocks, long long row0, long long rows, long long cols, float* out) {
    const long long e = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= rows * cols) return;
    const long long r = row0 + e / cols;
    const int c = (int) (e % cols);
    out[e] = dequant_elem(type, blocks, r, c, cols);
}

__global__ void dequant_gather_broadcast_k(int type, const unsigned char* blocks, const int32_t* row_ids,
                                           long long single_row, int n_tok, long long cols, int hc, float* out) {
    own_pdl_trigger();
    own_pdl_wait();
    const long long total = (long long) n_tok * cols;
    for (long long e = (long long) blockIdx.x * blockDim.x + threadIdx.x; e < total;
         e += (long long) gridDim.x * blockDim.x) {
        const long long t = e / cols;
        const int c = (int) (e - t * cols);
        const long long r = row_ids != nullptr ? static_cast<long long>(row_ids[t]) : single_row;
        const float v = dequant_elem(type, blocks, r, c, cols);
        const long long base = t * (long long) hc * cols + c;
        for (int h = 0; h < hc; ++h) out[base + (long long) h * cols] = v;
    }
}

int dequant_block_elems(int type) {
    switch (type) {
        case kTypeF32:
        case kTypeF16:
        case kTypeBF16:   return 1;
        case kTypeQ4_0:
        case kTypeQ4_1:
        case kTypeQ5_0:
        case kTypeQ5_1:
        case kTypeQ8_0:
        case kTypeIQ4_NL:
        case kTypeMXFP4:  return 32;
        case kTypeNVFP4:
        case kTypeQ2_0:   return 64;
        case kTypeQ1_0:   return 128;
        case kTypeQ2_K:
        case kTypeQ3_K:
        case kTypeQ4_K:
        case kTypeQ5_K:
        case kTypeQ6_K:
        case kTypeIQ2_XXS:
        case kTypeIQ2_XS:
        case kTypeIQ3_XXS:
        case kTypeIQ1_S:
        case kTypeIQ3_S:
        case kTypeIQ2_S:
        case kTypeIQ4_XS:
        case kTypeIQ1_M:  return 256;
        default:          return 0;
    }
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
    const int be = dequant_block_elems(type);
    if (be == 0 || stream == nullptr || rows < 1 || cols < 1 || cols % be != 0) return false;
    const long long n = rows * cols;
    dequant_k<<<grid_for(n, 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        type, static_cast<const unsigned char*>(blocks), row0, rows, cols, out);
    return true;
}

bool dequant_f32_gather_broadcast(int type, const void* blocks, const std::int32_t* d_row_ids,
                                  std::int64_t single_row, int n_tok, std::int64_t cols, int hc,
                                  float* out, void* stream) {
    const int be = dequant_block_elems(type);
    if (be == 0 || blocks == nullptr || out == nullptr || stream == nullptr || n_tok < 1 || hc < 1 ||
        cols < 1 || cols % be != 0 || (n_tok > 1 && d_row_ids == nullptr))
        return false;
    const long long total = (long long) n_tok * cols;
    const unsigned grid = (unsigned) std::min<long long>(65535, std::max<long long>(1, (total + 255) / 256));
    own_launch_pdl(dequant_gather_broadcast_k, dim3(grid), dim3(256), 0, static_cast<cudaStream_t>(stream),
                   type, static_cast<const unsigned char*>(blocks), d_row_ids, (long long) single_row,
                   n_tok, (long long) cols, hc, out);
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
        if (take >= 8) bf16_launch_g<8>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, 8, ncols, s);
        else if (take == 7) bf16_launch_g<7>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, 7, ncols, s);
        else if (take == 6) bf16_launch_g<6>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, 6, ncols, s);
        else if (take == 5) bf16_launch_g<5>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, 5, ncols, s);
        else if (take == 4) bf16_launch_g<4>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, 4, ncols, s);
        else if (take == 3) bf16_launch_g<3>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, 3, ncols, s);
        else if (take == 2) bf16_launch_g<2>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, 2, ncols, s);
        else bf16_launch_g<1>(xc, wv, w_stride_bytes, yc, n_in, n_out, n_group, 1, ncols, s);
        c0 += take;
    }
}

}  // namespace strata::hy4_flash::own
