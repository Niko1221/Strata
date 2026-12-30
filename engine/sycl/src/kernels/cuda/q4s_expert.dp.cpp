// src/kernels/cuda/q4s_expert.dp.cpp - SYCL Q4S (.strata Section 4) routed-expert kernels for Intel Arc (Alchemist / Battlemage).
//
// Ported from the proven engine/src/q4lite/sycl/port/sycl/q4_sy_moe.cpp and engine/src/ling32/sycl/ling32_sy.hpp
// primitives onto the main SYCL engine's Q4sBlobHeader + grouped verify/prefill/MTP interfaces.
//
// Exact 0-ULP parity with strata::q4lite::cpu::expert_forward across all 8 S_K codes (1..8) on the SG32 float path
// (both decode/verify and exact prefill), plus Xe2/Xe3 XMX joint_matrix (8x16x16, 22-bit hi+lo) fast prefill.
#include "strata/kernels/q4s_expert_sycl.hpp"

#include "strata/core/q4s_header.hpp"
#include "strata/kprof.hpp"
#include "strata/sycl_queue.hpp"
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
#include "../../qwen4_bmg.hpp"
#ifdef STRATA_Q4_LITE
#include "../../q4s_bmg_pack.hpp"
#endif
#include "strata/sycl_doorbell.hpp"
#ifdef STRATA_Q4_LITE
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#endif
#include <atomic>
#endif
#endif

#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define Q4S_HAVE_GRF 1
#else
#define Q4S_HAVE_GRF 0
#endif

#if __has_include(<sycl/ext/oneapi/matrix/matrix.hpp>)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#define Q4S_HAVE_JM 1
#else
#define Q4S_HAVE_JM 0
#endif

// Match engine/sycl/src/prefill/xmx_moe.dp.cpp: pure Alchemist / Xe-HPC AOT builds omit SG16 joint_matrix;
// Xe2 AOT (bmg/lnl) and universal SPIR-V builds (compiled with -fsycl-device-code-split=per_kernel) include it
// and dispatch at runtime via strata::intel_gpu_gen(q.get_device()) == IntelGpuGen::Battlemage.
#if Q4S_HAVE_JM && !defined(STRATA_XMX_SG8_ONLY) && !defined(STRATA_NO_DG2_XMX)
#define Q4S_HAVE_XMX_SG16 1
#else
#define Q4S_HAVE_XMX_SG16 0
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

using strata::core::Q4sBlobHeader;
using strata::core::kQ4sFlagHasSxd;
using strata::core::kQ4sHeaderBytes;

constexpr float kNorm128 = 0.08838834764831845f;
constexpr int kDecRB = 2;    // rows per SG32 warp in decode/verify grouped kernel (8 rows / 128-thread WG)
#if defined(STRATA_Q4S_BMG_AOT)
// Most Qwen4 verify groups share an expert across only one or two tokens.
// Larger groups iterate over pairs, keeping the FP32 dot and reduction order.
constexpr int kDecNT = 2;
#else
constexpr int kDecNT = 8;    // entries shared per weight pass in decode/verify (covers max_t <= 8 in one pass)
#endif
constexpr int kPfRB = 2;     // rows per SG32 warp in scalar grouped prefill
constexpr int kPfNT = 16;    // scalar, legacy XMX and activation tile width

constexpr int q4s_sb_bytes(int code) {
    return code == 1 ? 58 : code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 :
           code == 5 ? 166 : code == 6 ? 198 : code == 7 ? 70 : code == 8 ? 262 : 0;
}
constexpr float q4s_sk_half(int code) {
    return code == 2 ? 1.5f : code == 3 ? 3.5f : code == 4 ? 7.5f : code == 5 ? 15.5f : code == 6 ? 31.5f : 0.0f;
}
constexpr bool q4s_code_signed(int code) {
    return code == 1 || code == 7 || code == 8;
}

// Compile-time exactly rounded u / 255.0f table (matches CPU static_cast<float>(u) / 255.0f bit-for-bit).
struct Div255Table {
    float v[256];
    constexpr Div255Table() : v() {
        for (int i = 0; i < 256; ++i) v[i] = static_cast<float>(i) / 255.0f;
    }
};
inline constexpr Div255Table kDiv255{};

#ifdef STRATA_Q4S_BMG_AOT
// The two parts of 1/255 reproduce the correctly rounded quotient for
// every byte. Avoid an indirect scale-table read for each output column.
inline float q4s_div255(uint8_t byte) {
    const float x = float(byte);
    return sycl::fma(x, 0x1.0101p-8f, x * 0x1.010102p-32f);
}
#endif

inline uint32_t ld16(const uint8_t* p) {
#ifdef STRATA_Q4S_BMG_AOT
    // The header is 256 bytes. Each matrix, superblock and two-code field
    // starts on a two-byte boundary in both expert and MTP packs.
    uint16_t word;
    __builtin_memcpy(&word, __builtin_assume_aligned(p, 2), sizeof(word));
    return word;
#else
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
#endif
}
inline float h2f(uint16_t h) { return static_cast<float>(sycl::bit_cast<sycl::half>(h)); }
inline uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f)); }
inline uint32_t swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// Device-safe Cephes expf matching strata::q4lite::q4_expf bit-for-bit using sycl::fma / sycl::floor.
inline float q4s_expf(float x) {
    if (!(x == x)) return x;
    if (x > 88.7228f) return sycl::bit_cast<float>(0x7F800000u);
    if (x < -87.3365f) return 0.0f;
    const float z = sycl::fma(x, 1.44269504088896341f, 0.5f);
    const float n = sycl::floor(z);
    float r = sycl::fma(-n, 0.693359375f, x);
    r = sycl::fma(-n, -2.12194440e-4f, r);
    float y = 1.9875691500E-4f;
    y = sycl::fma(y, r, 1.3981999507E-3f);
    y = sycl::fma(y, r, 8.3334519073E-3f);
    y = sycl::fma(y, r, 4.1665795894E-2f);
    y = sycl::fma(y, r, 1.6666665459E-1f);
    y = sycl::fma(y, r, 5.0000001201E-1f);
    const float rr = r * r;
    y = sycl::fma(y, rr, r);
    y = y + 1.0f;
    const int ni = static_cast<int>(n);
    const float sc = sycl::bit_cast<float>(static_cast<uint32_t>(ni + 127) << 23);
    return y * sc;
}
inline float q4s_silu(float x) { return x / (1.0f + q4s_expf(-x)); }

// Exact 256 x 8 E8P magnitude codebook (identical to strata::q4lite::build_e8p_codebook).
void build_e8p_codebook_host(uint8_t out[2048]) {
    int n = 0;
    auto put = [&](const int (&v)[8]) {
        for (int j = 0; j < 8; ++j) out[n * 8 + j] = static_cast<uint8_t>(v[j]);
        ++n;
    };
    { const int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = 2; v[b] = 2; put(v); }
    { const int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; put(v); }
    for (int a = 0; a < 8; ++a) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = 4; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b)
            for (int c = b + 1; c < 8; ++c)
                for (int d = c + 1; d < 8; ++d) {
                    int v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    v[a] = v[b] = v[c] = v[d] = 2;
                    put(v);
                }
    for (int a = 0; a < 8; ++a) { int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; v[a] = 3; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b)
            for (int c = b + 1; c < 8; ++c)
                for (int d = c + 1; d < 8; ++d)
                    for (int e = d + 1; e < 8; ++e)
                        for (int f = e + 1; f < 8; ++f) {
                            int v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                            v[a] = v[b] = v[c] = v[d] = v[e] = v[f] = 2;
                            put(v);
                        }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b) {
            int v[8] = {1, 1, 1, 1, 1, 1, 1, 1};
            v[a] = 3;
            v[b] = 3;
            put(v);
        }
    for (int p4 = 0; p4 < 8; ++p4) {
        int rem[7], k = 0;
        for (int i = 0; i < 8; ++i)
            if (i != p4) rem[k++] = i;
        for (int i = 0; i < 7; ++i)
            for (int j = i + 1; j < 7; ++j)
                if (((p4 + rem[i] + rem[j]) % 2) == 0) {
                    int v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    v[p4] = 4;
                    v[rem[i]] = 2;
                    v[rem[j]] = 2;
                    put(v);
                }
    }
}

// Per-context E8P codebook table cache (multi-GPU and standalone queue safe).
std::mutex g_e8p_mu;
std::vector<std::pair<sycl::context, uint32_t*>> g_e8p_tables;

const uint32_t* get_e8p_table(sycl::queue& q) {
    const sycl::context ctx = q.get_context();
    {
        std::lock_guard<std::mutex> lk(g_e8p_mu);
        for (const auto& kv : g_e8p_tables) {
            if (kv.first == ctx) return kv.second;
        }
    }
    if (!q4s_init(q)) return nullptr;
    std::lock_guard<std::mutex> lk(g_e8p_mu);
    for (const auto& kv : g_e8p_tables) {
        if (kv.first == ctx) return kv.second;
    }
    return nullptr;
}

template <class F>
inline void dispatch_code(int code, F&& f) {
    switch (code) {
    case 1: f(std::integral_constant<int, 1>()); break;
    case 2: f(std::integral_constant<int, 2>()); break;
    case 3: f(std::integral_constant<int, 3>()); break;
    case 4: f(std::integral_constant<int, 4>()); break;
    case 5: f(std::integral_constant<int, 5>()); break;
    case 6: f(std::integral_constant<int, 6>()); break;
    case 7: f(std::integral_constant<int, 7>()); break;
    case 8: f(std::integral_constant<int, 8>()); break;
    default: break;
    }
}

template <int C>
inline void fill_tab(sycl::nd_item<1> it, uint32_t* s_tab, const uint32_t* e8p) {
    const int tid = static_cast<int>(it.get_local_id(0));
    const int nt = static_cast<int>(it.get_local_range(0));
    if constexpr (C == 7) {
        for (int i = tid; i < 512; i += nt) s_tab[i] = e8p[i];
        sycl::group_barrier(it.get_group());
    } else if constexpr (C == 1) {
        for (int idx = tid; idx < 256; idx += nt) {
            uint32_t lo = 0, hi = 0;
            if (idx < 243) {
                int x = idx;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
                    x /= 3;
                }
                hi = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
            }
            s_tab[2 * idx] = lo;
            s_tab[2 * idx + 1] = hi;
        }
        sycl::group_barrier(it.get_group());
    }
}

#ifdef STRATA_Q4S_BMG_AOT
// Expand four consecutive codes into bytes, low code first. Each step
// separates the two halves before expanding the fields inside each half.
inline uint32_t spread_nibbles(uint32_t v) {
    const uint32_t pairs = (v | (v << 8)) & 0x00ff00ffu;
    return (pairs | (pairs << 4)) & 0x0f0f0f0fu;
}
inline uint32_t spread_pairs(uint32_t v) {
    const uint32_t pairs = (v | (v << 12)) & 0x000f000fu;
    return (pairs | (pairs << 6)) & 0x03030303u;
}
inline uint32_t spread_bits(uint32_t v) {
    return (v * 0x00204081u) & 0x01010101u;
}
#endif

template <int CODE>
inline void load_w8(const uint8_t* pl, int idx0, uint32_t& w0, uint32_t& w1) {
    if constexpr (CODE == 8) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(pl + idx0);
        w0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
        w1 = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
    } else if constexpr (CODE == 2 || CODE == 3) {
        const int nb2 = idx0 >> 2;
#ifdef STRATA_Q4S_BMG_AOT
        const uint32_t pair = ld16(pl + nb2);
        const uint32_t c0 = pair & 255u, c1 = pair >> 8;
        uint32_t a = spread_pairs(c0), b = spread_pairs(c1);
        if constexpr (CODE == 3) {
            const uint32_t hb = pl[64 + (idx0 >> 3)];
            a |= spread_bits(hb & 15u) << 2;
            b |= spread_bits(hb >> 4) << 2;
        }
#else
        const uint32_t c0 = pl[nb2], c1 = pl[nb2 + 1];
        uint32_t a = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        uint32_t b = (c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24);
        if constexpr (CODE == 3) {
            const uint32_t hb = pl[64 + (idx0 >> 3)];
            a |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
            b |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
        }
#endif
        w0 = a;
        w1 = b;
    } else {
        const int nb = idx0 >> 1;
        const uint16_t* pn = reinterpret_cast<const uint16_t*>(pl + nb);
        const uint32_t n01 = pn[0], n23 = pn[1];
#ifdef STRATA_Q4S_BMG_AOT
        uint32_t a = spread_nibbles(n01), b = spread_nibbles(n23);
        if constexpr (CODE == 5) {
            const uint32_t hb = pl[128 + (idx0 >> 3)];
            a |= spread_bits(hb & 15u) << 4;
            b |= spread_bits(hb >> 4) << 4;
        } else if constexpr (CODE == 6) {
            const uint32_t hi = ld16(pl + 128 + (idx0 >> 2));
            a |= spread_pairs(hi & 255u) << 4;
            b |= spread_pairs(hi >> 8) << 4;
        }
#else
        const uint32_t b0 = n01 & 0xFFu, b1 = n01 >> 8, b2 = n23 & 0xFFu, b3 = n23 >> 8;
        uint32_t a = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
        uint32_t b = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
        if constexpr (CODE == 5) {
            const uint32_t hb = pl[128 + (idx0 >> 3)];
            a |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            b |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
        } else if constexpr (CODE == 6) {
            const uint32_t h0 = pl[128 + (idx0 >> 2)], h1 = pl[128 + (idx0 >> 2) + 1];
            a |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
            b |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
        }
#endif
        w0 = a;
        w1 = b;
    }
}

template <int C>
inline void unpack8(const uint8_t* blk, int lane, const uint32_t* tab, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == 7) {
        const uint32_t v = ld16(blk + 6 + 2 * lane);
        const uint32_t idx = v & 0xFFu, sg = v >> 8;
        const uint32_t m0 = tab[idx * 2], m1 = tab[idx * 2 + 1];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(m0 ^ n0, n0);
        w1 = swar_sub4(m1 ^ n1, n1);
    } else if constexpr (C == 1) {
        const uint8_t* pl = blk + 6;
        const int p = 8 * lane, k0 = p / 5, o = p - 5 * k0;
        const int b0 = pl[k0], b1 = pl[k0 + 1], b2 = pl[k0 + 2];
        const uint64_t u0 = static_cast<uint64_t>(tab[2 * b0]) | (static_cast<uint64_t>(tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(tab[2 * b1]) | (static_cast<uint64_t>(tab[2 * b1 + 1]) << 32);
        const uint64_t u2 = static_cast<uint64_t>(tab[2 * b2]) | (static_cast<uint64_t>(tab[2 * b2 + 1]) << 32);
        const uint64_t lo = u0 | (u1 << 40);
        const uint64_t hi = (u1 >> 24) | (u2 << 16);
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
    } else {
        load_w8<C>(blk + 6, 8 * lane, w0, w1);
    }
}

template <int C>
inline float qval(uint32_t w, int j) {
    const uint32_t byte = (w >> (8 * j)) & 0xFFu;
    if constexpr (q4s_code_signed(C)) return static_cast<float>(static_cast<int8_t>(byte));
    else return static_cast<float>(byte) - q4s_sk_half(C);
}

inline float warp_sum_xor(sycl::sub_group sg, float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        v += sycl::permute_group_by_xor(sg, v, static_cast<unsigned>(off));
    return v;
}

// FWHT-128 across a 32-lane sub-group (lane l owns elements 4*l .. 4*l + 3).
// Exact butterfly order of strata::q4lite::cpu::fwht128.
inline void fwht128_warp(sycl::sub_group sg, float v[4]) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    const int lane = static_cast<int>(sg.get_local_linear_id());
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = sycl::permute_group_by_xor(sg, v[i], static_cast<unsigned>(mask));
            v[i] = upper ? (p - v[i]) : (v[i] + p);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kNorm128;
}

// A 32-lane subgroup has just finished one 128-element transform. The two
// 64-channel halves use independent, exact power-of-two activation scales.
template<bool Packed>
inline void store_rotated(sycl::sub_group sg, float* dst, int k, int off, float v[4]) {
    if constexpr (!Packed) {
        for (int j = 0; j < 4; ++j) dst[off + j] = v[j];
        return;
    }
    float m = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = sycl::fmax(m, sycl::fabs(v[j]));
#pragma unroll
    for (int mask = 8; mask; mask >>= 1) m = sycl::fmax(m, sycl::permute_group_by_xor(sg, m, mask));
    const int e = sycl::max(int((sycl::bit_cast<uint32_t>(m) >> 23) & 255) - 127, -100);
    const float sc = sycl::bit_cast<float>(uint32_t(127 + 10 - e) << 23);
    // The FP16 row occupies the first half of the existing FP32 row.
    // The inverse scales follow it, one FP32 per 64 columns.
    if (!(off & 63)) dst[k / 2 + off / 64] = sycl::bit_cast<float>(uint32_t(127 + e - 10) << 23);
    sycl::half4 hi;
#pragma unroll
    for (int j = 0; j < 4; ++j) hi[j] = sycl::half(v[j] * sc);
    *reinterpret_cast<sycl::half4*>(reinterpret_cast<sycl::half*>(dst) + off) = hi;
}

// Use a two-bit signed representation for ternary weights in the
// native panels and ordered dots. Keep the byte table for legacy XMX.
template <int C>
inline void fill_dot_table(sycl::nd_item<1> it, uint32_t* table, const uint32_t* e8p) {
#ifdef STRATA_Q4S_BMG_AOT
    if constexpr (C == 1) {
        const int tid = int(it.get_local_id(0));
        const int size = int(it.get_local_range(0));
        for (int t = tid; t < 256; t += size) {
            uint32_t digits = 0;
            if (t < 243) {
                int code = t;
#pragma unroll
                for (int j = 0; j < 5; ++j) {
                    digits |= (uint32_t(code % 3 - 1) & 3u) << (2 * j);
                    code /= 3;
                }
            }
            table[t] = digits;
        }
        sycl::group_barrier(it.get_group());
        return;
    }
#endif
    fill_tab<C>(it, table, e8p);
}

#ifdef STRATA_Q4S_BMG_AOT
inline uint32_t load_trits8(const uint8_t* block, int lane, const uint32_t* table) {
    const int cell = (lane * 8) / 5;
    // Three bytes always suffice. The two aligned reads of the last
    // lane start at byte 48 of the 52-byte payload.
    const auto* pair = block + 6 + (cell & ~1);
    const auto bytes = (ld16(pair) | (ld16(pair + 2) << 16)) >> (8 * (cell & 1));
    const auto digits = table[bytes & 255u] | (table[(bytes >> 8) & 255u] << 10) |
                        (table[(bytes >> 16) & 255u] << 20);
    return digits >> (2 * (lane * 8 - cell * 5));
}
#endif

// 0-ULP float row dot product over RB rows and NT tokens simultaneously (weights decoded once per superblock).
template <int C, int RB, int NT>
inline void row_dot_f32(sycl::sub_group sg, const uint8_t* const (&rowp)[RB], int nsb,
                        const float* const (&act)[NT], int ntok, int lane, const uint32_t* tab,
                        float (&acc)[RB][NT]) {
    constexpr int SB = q4s_sb_bytes(C);
    const int g = lane >> 3, idx0 = lane * 8;
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t w0[RB], w1[RB];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint8_t* blk = rowp[r] + static_cast<size_t>(sb) * SB;
            const float D = h2f(static_cast<uint16_t>(ld16(blk)));
#ifdef STRATA_Q4S_BMG_AOT
            eff[r] = D * q4s_div255(blk[2 + g]);
#else
            eff[r] = D * kDiv255.v[blk[2 + g]];
#endif
#ifdef STRATA_Q4S_BMG_AOT
            if constexpr (C == 1)
                w0[r] = load_trits8(blk, lane, tab);
            else
#endif
                unpack8<C>(blk, lane, tab, w0[r], w1[r]);
        }
        float q[RB][8];
#pragma unroll
        for (int r = 0; r < RB; ++r)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#ifdef STRATA_Q4S_BMG_AOT
                if constexpr (C == 1)
                    q[r][j] = float(static_cast<int32_t>(w0[r] << (30 - 2 * j)) >> 30);
                else
#endif
                    q[r][j] = qval<C>(j < 4 ? w0[r] : w1[r], j & 3);
            }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < ntok) {
                const sycl::float4* xp = reinterpret_cast<const sycl::float4*>(act[t] + sb * 256 + idx0);
                const sycl::float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x(), xa.y(), xa.z(), xa.w(), xb.x(), xb.y(), xb.z(), xb.w()};
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) s = sycl::fma(q[r][j], xs[j], s);
                    acc[r][t] = sycl::fma(eff[r], s, acc[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < ntok) acc[r][t] = warp_sum_xor(sg, acc[r][t]);
}

#if Q4S_HAVE_GRF
// Native Xe2 SIMD16 0-ULP bit-exact row dot product:
// Lane l in [0..15] computes exact SIMD32 lanes (l) and (l+16) in separate accumulators,
// then combines (acc_lo + acc_hi) before XOR 8,4,2,1 — bit-identical to SIMD32 XOR 16,8,4,2,1!
// Halves GRF pressure per float (128-GRF, 0 B spill, 2x EU occupancy on Arc Pro B70).
template <int C, int RB, int NT>
inline void row_dot_f32_sg16(sycl::sub_group sg, const uint8_t* const (&rowp)[RB], int nsb,
                             const float* const (&act)[NT], int ntok, int lane16, const uint32_t* tab,
                             float (&acc)[RB][NT]) {
    constexpr int SB = q4s_sb_bytes(C);
    const int g0 = lane16 >> 3, idx0 = lane16 * 8;
    const int g1 = g0 + 2, idx1 = idx0 + 128;
    float acc_lo[RB][NT];
    float acc_hi[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc_lo[r][t] = 0.0f;
            acc_hi[r][t] = 0.0f;
        }
    for (int sb = 0; sb < nsb; ++sb) {
        // Half 0: original lanes 0..15
        {
            uint32_t w0[RB], w1[RB];
            float eff[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const uint8_t* blk = rowp[r] + static_cast<size_t>(sb) * SB;
                const float D = h2f(static_cast<uint16_t>(ld16(blk)));
#ifdef STRATA_Q4S_BMG_AOT
                eff[r] = D * q4s_div255(blk[2 + g0]);
                if constexpr (C == 1) w0[r] = load_trits8(blk, lane16, tab);
                else unpack8<C>(blk, lane16, tab, w0[r], w1[r]);
#else
                eff[r] = D * kDiv255.v[blk[2 + g0]];
                unpack8<C>(blk, lane16, tab, w0[r], w1[r]);
#endif
            }
            float q[RB][8];
#pragma unroll
            for (int r = 0; r < RB; ++r)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#ifdef STRATA_Q4S_BMG_AOT
                    if constexpr (C == 1) q[r][j] = float(static_cast<int32_t>(w0[r] << (30 - 2 * j)) >> 30);
                    else
#endif
                        q[r][j] = qval<C>(j < 4 ? w0[r] : w1[r], j & 3);
                }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const sycl::float4* xp = reinterpret_cast<const sycl::float4*>(act[t] + sb * 256 + idx0);
                    const sycl::float4 xa = xp[0], xb = xp[1];
                    const float xs[8] = {xa.x(), xa.y(), xa.z(), xa.w(), xb.x(), xb.y(), xb.z(), xb.w()};
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        float s = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) s = sycl::fma(q[r][j], xs[j], s);
                        acc_lo[r][t] = sycl::fma(eff[r], s, acc_lo[r][t]);
                    }
                }
            }
        }
        // Half 1: original lanes 16..31
        {
            uint32_t w0[RB], w1[RB];
            float eff[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const uint8_t* blk = rowp[r] + static_cast<size_t>(sb) * SB;
                const float D = h2f(static_cast<uint16_t>(ld16(blk)));
#ifdef STRATA_Q4S_BMG_AOT
                eff[r] = D * q4s_div255(blk[2 + g1]);
                if constexpr (C == 1) w0[r] = load_trits8(blk, lane16 + 16, tab);
                else unpack8<C>(blk, lane16 + 16, tab, w0[r], w1[r]);
#else
                eff[r] = D * kDiv255.v[blk[2 + g1]];
                unpack8<C>(blk, lane16 + 16, tab, w0[r], w1[r]);
#endif
            }
            float q[RB][8];
#pragma unroll
            for (int r = 0; r < RB; ++r)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#ifdef STRATA_Q4S_BMG_AOT
                    if constexpr (C == 1) q[r][j] = float(static_cast<int32_t>(w0[r] << (30 - 2 * j)) >> 30);
                    else
#endif
                        q[r][j] = qval<C>(j < 4 ? w0[r] : w1[r], j & 3);
                }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const sycl::float4* xp = reinterpret_cast<const sycl::float4*>(act[t] + sb * 256 + idx1);
                    const sycl::float4 xa = xp[0], xb = xp[1];
                    const float xs[8] = {xa.x(), xa.y(), xa.z(), xa.w(), xb.x(), xb.y(), xb.z(), xb.w()};
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        float s = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) s = sycl::fma(q[r][j], xs[j], s);
                        acc_hi[r][t] = sycl::fma(eff[r], s, acc_hi[r][t]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < ntok) {
                float v = acc_lo[r][t] + acc_hi[r][t];
                v += sycl::permute_group_by_xor(sg, v, 8u);
                v += sycl::permute_group_by_xor(sg, v, 4u);
                v += sycl::permute_group_by_xor(sg, v, 2u);
                v += sycl::permute_group_by_xor(sg, v, 1u);
                acc[r][t] = v;
            }
        }
    }
}

template <class F>
inline void launch_sg16_grf128(sycl::queue& q, int grid, int block, size_t smem, F f) {
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem ? smem : 1), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(grid) * block, static_cast<size_t>(block)),
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                f(it, lm.get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
}
#endif

template <class F>
inline void launch_sg32_grf(sycl::queue& q, int grid, int block, size_t smem, bool use_grf256, F f) {
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem ? smem : 1), h);
#if Q4S_HAVE_GRF
        if (use_grf256) {
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(grid) * block, static_cast<size_t>(block)),
                sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    f(it, lm.get_multi_ptr<sycl::access::decorated::no>().get());
                });
            return;
        }
#else
        (void) use_grf256;
#endif
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(grid) * block, static_cast<size_t>(block)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                f(it, lm.get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
}

// ========================================================================= Xe2 XMX grouped expert GEMM (prefill)
#if Q4S_HAVE_XMX_SG16
constexpr int kXmxBmr = 128;              // weight rows per work-group
constexpr int kXmxWg = 128;               // 8 sub-groups of 16
constexpr int kXmxLdb = kXmxBmr * 2 + 8;  // bank-conflict-free VNNI-2 row stride in halves
constexpr int kXmxXld = 72;               // activation row stride in halves
constexpr int kXmxTn = kPfNT;             // 16 entries per tile

struct XmxSmem {
    uint16_t* sB;     // [32][kXmxLdb] halves (VNNI-2 packed weights)
    uint16_t* sXh;    // [16][kXmxXld] halves (hi activation)
    uint16_t* sXl;    // [16][kXmxXld] halves (lo activation)
    float* sC;        // aliases sB
    float* sIsc;      // [16]
    float* sEff;      // [128]
    int32_t* sTok;    // [16] input row indices
    int32_t* sDst;    // [16] output row indices
    uint32_t* sTab;   // [512] (2 KiB LUT for S1.5 / S2_E8P)

    static constexpr size_t bytes() {
        return size_t(32) * kXmxLdb * 2 + size_t(2) * kXmxTn * kXmxXld * 2 +
               kXmxTn * 4 + kXmxBmr * 4 + 2 * kXmxTn * 4 + 512 * 4 + 64;
    }
    explicit XmxSmem(char* p) {
        sB = reinterpret_cast<uint16_t*>(p); p += size_t(32) * kXmxLdb * 2;
        sXh = reinterpret_cast<uint16_t*>(p); p += size_t(kXmxTn) * kXmxXld * 2;
        sXl = reinterpret_cast<uint16_t*>(p); p += size_t(kXmxTn) * kXmxXld * 2;
        sC = reinterpret_cast<float*>(sB);
        sIsc = reinterpret_cast<float*>(p); p += kXmxTn * 4;
        sEff = reinterpret_cast<float*>(p); p += kXmxBmr * 4;
        sTok = reinterpret_cast<int32_t*>(p); p += kXmxTn * 4;
        sDst = reinterpret_cast<int32_t*>(p); p += kXmxTn * 4;
        p = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + 15) & ~uintptr_t(15));
        sTab = reinterpret_cast<uint32_t*>(p);
    }
};

inline uint32_t pack_h2_u16(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

template <int C>
inline void bytes8_to_h2x4(uint32_t w0, uint32_t w1, uint32_t wq[4]) {
    using h2 = sycl::vec<sycl::half, 2>;
    constexpr bool kSigned = q4s_code_signed(C);
    constexpr float kBase = kSigned ? 1152.0f : 512.0f + q4s_sk_half(C);
    const h2 cst(static_cast<sycl::half>(kBase), static_cast<sycl::half>(kBase));
    auto fin = [&](uint32_t two_bytes) -> uint32_t {
        const uint32_t b0 = two_bytes & 0xFFu, b1 = (two_bytes >> 8) & 0xFFu;
        const uint32_t w = b0 | (b1 << 16);
        const uint32_t u = kSigned ? ((w ^ 0x00800080u) | 0x64006400u) : ((w << 1) | 0x60006000u);
        const h2 r = sycl::bit_cast<h2>(u) - cst;
        return sycl::bit_cast<uint32_t>(r);
    };
    wq[0] = fin(w0 & 0xFFFFu);
    wq[1] = fin(w0 >> 16);
    wq[2] = fin(w1 & 0xFFFFu);
    wq[3] = fin(w1 >> 16);
}

template <int C>
inline void xmx_phase_a(sycl::nd_item<1> it, XmxSmem& sm, const uint8_t* wbase, int rows, int nsb,
                        int row0, int sb, int g, const float* x, int K, int nt, bool one_pass) {
    constexpr int SBB = q4s_sb_bytes(C);
    const int tid = static_cast<int>(it.get_local_id(0));
    const int r = tid;  // kXmxWg == kXmxBmr == 128
    const int grow = (row0 + r < rows) ? (row0 + r) : row0;
    const uint8_t* rowg = wbase + (static_cast<size_t>(grow) * nsb + sb) * SBB;
    uint32_t* sB32 = reinterpret_cast<uint32_t*>(sm.sB);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t w0, w1, wq[4];
        unpack8<C>(rowg, g * 8 + c, sm.sTab, w0, w1);
        bytes8_to_h2x4<C>(w0, w1, wq);
#pragma unroll
        for (int j = 0; j < 4; ++j) sB32[(c * 4 + j) * (kXmxLdb / 2) + r] = wq[j];
    }
    const float Dh = h2f(static_cast<uint16_t>(ld16(rowg)));
    sm.sEff[r] = (row0 + r < rows) ? Dh * kDiv255.v[rowg[2 + g]] : 0.0f;

    // 128 threads = 16 entries x 8 threads (each 8-lane half of an SG16 sub-group owns one 64-float slice)
    const int kk8 = (tid & 7) * 8;
    const int pr = tid >> 3;
    const bool x_ok = pr < nt;
    const size_t xrow = static_cast<size_t>(sm.sTok[pr]);
    const float* xp = x + xrow * K + (sb * 4 + g) * 64 + kk8;
    float v[8], am = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = x_ok ? xp[i] : 0.0f;
        am = sycl::fmax(am, sycl::fabs(v[i]));
    }
    auto sg = it.get_sub_group();
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1)
        am = sycl::fmax(am, sycl::permute_group_by_xor(sg, am, static_cast<unsigned>(m)));
    int e = static_cast<int>((sycl::bit_cast<uint32_t>(am) >> 23) & 255u) - 127;
    e = sycl::max(e, -100);
    const float sc = sycl::bit_cast<float>(static_cast<uint32_t>(127 + 10 - e) << 23);
    const float isc = sycl::bit_cast<float>(static_cast<uint32_t>(127 + e - 10) << 23);
    if ((tid & 7) == 0) sm.sIsc[pr] = isc;
    uint16_t hi[8], lo[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float sv = v[i] * sc;
        hi[i] = f2h(sv);
        if (!one_pass) lo[i] = f2h(sv - h2f(hi[i]));
    }
    uint32_t* xh32 = reinterpret_cast<uint32_t*>(sm.sXh) + (pr * kXmxXld + kk8) / 2;
    uint32_t* xl32 = reinterpret_cast<uint32_t*>(sm.sXl) + (pr * kXmxXld + kk8) / 2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xh32[i] = pack_h2_u16(hi[2 * i], hi[2 * i + 1]);
        if (!one_pass) xl32[i] = pack_h2_u16(lo[2 * i], lo[2 * i + 1]);
    }
}

template <int C>
inline void xmx_tile_body(sycl::nd_item<1> it, XmxSmem& sm, const uint8_t* wbase, int rows, int K,
                          const float* x, float* out, int nt, int row0, const uint32_t* e8p, bool one_pass) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int JN = 16;
    fill_tab<C>(it, sm.sTab, e8p);
    const int tid = static_cast<int>(it.get_local_id(0));
    const int nsb = K >> 8;
    const int sgi = tid / JN, lane = tid % JN;
    const int rbase = sgi * JN;
    float* sCs = sm.sC + sgi * kXmxTn * JN;
    auto sg = it.get_sub_group();
    auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
        reinterpret_cast<sycl::half*>(sm.sB));
    auto pH = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
        reinterpret_cast<sycl::half*>(sm.sXh));
    auto pL = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
        reinterpret_cast<sycl::half*>(sm.sXl));
    auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sCs);

    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, JN> t0, t1, c0, c1;
    jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
    jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, JN, jm::layout::ext_intel_packed> bm;
    jm::joint_matrix_fill(sg, t0, 0.0f);
    jm::joint_matrix_fill(sg, t1, 0.0f);

    for (int sb = 0; sb < nsb; ++sb) {
        for (int g = 0; g < 4; ++g) {
            xmx_phase_a<C>(it, sm, wbase, rows, nsb, row0, sb, g, x, K, nt, one_pass);
            sycl::group_barrier(it.get_group());
            jm::joint_matrix_fill(sg, c0, 0.0f);
            jm::joint_matrix_fill(sg, c1, 0.0f);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                jm::joint_matrix_load(sg, bm, pB + ks * 8 * kXmxLdb + rbase * 2, kXmxLdb);
                jm::joint_matrix_load(sg, a0, pH + ks * 16, kXmxXld);
                jm::joint_matrix_load(sg, a1, pH + 8 * kXmxXld + ks * 16, kXmxXld);
                jm::joint_matrix_mad(sg, c0, a0, bm, c0);
                jm::joint_matrix_mad(sg, c1, a1, bm, c1);
                if (!one_pass) {
                    jm::joint_matrix_load(sg, a0, pL + ks * 16, kXmxXld);
                    jm::joint_matrix_load(sg, a1, pL + 8 * kXmxXld + ks * 16, kXmxXld);
                    jm::joint_matrix_mad(sg, c0, a0, bm, c0);
                    jm::joint_matrix_mad(sg, c1, a1, bm, c1);
                }
            }
            const float eff = sm.sEff[rbase + lane];
            int ia = 0;
            jm::joint_matrix_apply(sg, t0, c0, [&](float& tv, float& cv) { tv += (eff * sm.sIsc[ia]) * cv; ++ia; });
            ia = 8;
            jm::joint_matrix_apply(sg, t1, c1, [&](float& tv, float& cv) { tv += (eff * sm.sIsc[ia]) * cv; ++ia; });
            sycl::group_barrier(it.get_group());
        }
    }
    jm::joint_matrix_store(sg, t0, pC, JN, jm::layout::row_major);
    jm::joint_matrix_store(sg, t1, pC + 8 * JN, JN, jm::layout::row_major);
    sycl::group_barrier(sg);
    const int row = row0 + rbase + lane;
    if (row < rows) {
        for (int m = 0; m < kXmxTn; ++m)
            if (m < nt) out[static_cast<size_t>(sm.sDst[m]) * rows + row] = sCs[m * JN + lane];
    }
}

#if defined(STRATA_Q4S_BMG_AOT) && Q4S_HAVE_GRF
// Native Qwen4. Each subgroup owns 16 output columns across a panel of
// tokens. The 64-element scale group is the reduction boundary in Q4S.
constexpr int kScaleGroup = 64;
// At 64 tokens, give the packed activations to twice as many output
// columns. Shorter panels retain the smaller group for better occupancy.
template <int M> inline constexpr int kPanelN = M == 64 ? 512 : 256;
template <int PanelM, bool Single = false> struct alignas(32) PanelScratch {
    // Only the largest panel has enough work between swaps to amortize
    // a second tile. Smaller panels reuse the same memory after a barrier.
    static constexpr int planes = PanelM == 64 ? 2 : 1;
    // Each activation fragment reads 8 rows with a stride of 16,
    // independently of the scale group shared by the four fragments.
    sycl::half hi[planes][4][PanelM][16];
    sycl::half lo[Single ? 1 : planes * 4 * PanelM * 16];
    alignas(32) float inverse[Single ? 32 : planes][PanelM];
    int src[PanelM];
    int dst[PanelM];
    alignas(16) uint32_t table[Single ? 2048 : 512];
};

template <int PanelM>
inline void pack_panel_rows(sycl::nd_item<1> it, PanelScratch<PanelM>& sm, const float* x,
                            int K, int k, int nt, int plane) {
    const int tid = static_cast<int>(it.get_local_id(0));
    // Eight lanes pack one row. In the smallest panel only whole subgroups skip packing.
    const int first = tid / 8;
    const int kk = (tid % 8) * 8;
    const auto sg = it.get_sub_group();
#pragma unroll
    for (int r = first; r < PanelM; r += kPanelN<PanelM> / 8) {
        // Skip whole fragments (in pairs for the largest panel) so
        // every subgroup operation stays converged.
        constexpr int span = PanelM == 64 ? 16 : 8;
        if (r / span * span >= nt) continue;
        const auto* src = x + size_t(sm.src[r]) * K + k + kk;
        // Eight lanes cover one 64-element scale group, in the same order as xmx_phase_a.
        sycl::float8 v;
        v.load(0,
               sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(src));
        float m = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) m = sycl::fmax(m, sycl::fabs(float(v[j])));
#pragma unroll
        for (int mask = 4; mask; mask >>= 1) m = sycl::fmax(m, sycl::permute_group_by_xor(sg, m, mask));
        const int e = sycl::max(int((sycl::bit_cast<uint32_t>(m) >> 23) & 255) - 127, -100);
        const float sc = sycl::bit_cast<float>(uint32_t(127 + 10 - e) << 23);
        if (!kk) sm.inverse[plane][r] = sycl::bit_cast<float>(uint32_t(127 + e - 10) << 23);
        sycl::half8 hi, lo;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float scaled = v[j] * sc;
            hi[j] = sycl::half(scaled);
            lo[j] = sycl::half(scaled - float(hi[j]));
        }
        hi.store(0, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        &sm.hi[plane][kk / 16][r][kk % 16]));
        auto* dst = sm.lo + ((plane * 4 + kk / 16) * PanelM + r) * 16 + kk % 16;
        lo.store(0, sycl::address_space_cast<sycl::access::address_space::local_space,
                    sycl::access::decorated::no>(dst));
    }
}

// Spread two consecutive fields into the low bits of two halfwords.
// This is used for both the low and high planes of a 256-value superblock.
template <int Bits>
inline uint32_t panel_pair(uint32_t bits) {
    static_assert(Bits >= 1 && Bits <= 4);
    constexpr uint32_t mask = ((1u << Bits) - 1) * 0x00010001u;
    return (bits | (bits << (16 - Bits))) & mask;
}

template <int C>
inline void panel_weight16(const uint8_t* block, int chunk, const uint32_t* table, uint32_t (&out)[8]) {
    const auto* codes = block + 6;
    if constexpr (C == 1) {
        // Four bytes of five trits cover any group of sixteen. The last
        // fragment starts at byte 48 and ends exactly at byte 51.
        const int start = chunk * 16, cell = start / 5;
        const int shift = 2 * (start - cell * 5);
        uint32_t raw;
        __builtin_memcpy(&raw, codes + cell, sizeof(raw));
        const uint32_t w = (table[raw & 255u] >> shift) |
                           (table[(raw >> 8) & 255u] << (10 - shift)) |
                           (table[(raw >> 16) & 255u] << (20 - shift)) |
                           (table[raw >> 24] << (30 - shift));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t bits = panel_pair<2>((w >> (4 * j)) & 15u);
            // Two-bit signed trits become 0, +1 or -1 in binary16.
            out[j] = ((bits & 0x00010001u) * 0x3c00u) | ((bits & 0x00020002u) << 14);
        }
    } else if constexpr (C >= 2 && C <= 6) {
        using h2 = sycl::vec<sycl::half, 2>;
        constexpr int low_bits = C <= 3 ? 2 : 4;
        constexpr int high_bits = C - low_bits;
        const h2 center(sycl::half(512.f + q4s_sk_half(C)));
        const auto* lo = codes + 2 * low_bits * chunk;
        const auto* hi = codes + 32 * low_bits + 2 * high_bits * chunk;
        uint32_t extra = 0;
        if constexpr (high_bits >= 1) extra = ld16(hi);
        if constexpr (high_bits == 2) extra |= ld16(hi + 2) << 16;
        // Insert the unsigned codes into mantissas at 512, then
        // subtract the original half-integer centre in packed pairs.
        constexpr int pairs = 8 / low_bits;
#pragma unroll
        for (int i = 0; i < low_bits; ++i) {
            const uint32_t word = ld16(lo + i * 2);
#pragma unroll
            for (int p = 0; p < pairs; ++p) {
                const int j = i * pairs + p;
                uint32_t u = panel_pair<low_bits>(word >> (p * low_bits * 2));
                if constexpr (high_bits)
                    u |= panel_pair<high_bits>((extra >> (j * high_bits * 2)) & 15u) << low_bits;
                const uint32_t mantissas = 0x60006000u | (u << 1);
                out[j] = sycl::bit_cast<uint32_t>(sycl::bit_cast<h2>(mantissas) - center);
            }
        }
    } else {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t a, b;
            unpack8<C>(block, chunk * 2 + u, table, a, b);
            bytes8_to_h2x4<C>(a, b, out + u * 4);
        }
    }
}

// The complete 64-row panel dominates the routed GEMMs. Specialize it
// outside the K loop so all of its DPAS fragments issue unconditionally.
// An incomplete panel loads two 8-row fragments at a time. Unused rows
// read the first valid token and never write to the output.
template <int C, int PanelM, bool Full, bool Single, typename Out>
inline void q4s_xmx_panel(sycl::nd_item<1> it, PanelScratch<PanelM, Single>& sm, const uint8_t* wbase, int columns, int K,
                          const float* x, Out* out, int nt, int n0, const uint32_t* e8p) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    using Acc = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;
    using Activation = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major>;
    using Weight = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
    auto sg = it.get_sub_group();
    const int col = n0 + int(it.get_local_id(0));
    constexpr int tiles = PanelM / 8;
    if constexpr (C == 7 && Single) {
        static_assert(kPanelN<PanelM> == 512);
        // Each E8P code has a magnitude index and a sign mask. Tabulate
        // both as four FP16 pairs per index. The K loop only XORs them.
        const unsigned tid = it.get_local_id(0);
        const unsigned v = e8p[tid];
        const auto bytes = sycl::bit_cast<sycl::uchar4>(v);
        reinterpret_cast<sycl::half4*>(sm.table)[tid] = bytes.convert<sycl::half>();
        const unsigned mask = tid & 255;
        const int pair = (tid >> 8) * 2;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned b = mask >> (2 * (j + pair));
            sm.table[1024 + mask * 4 + pair + j] = ((b << 15) | (b << 30)) & 0x80008000u;
        }
        it.barrier(sycl::access::fence_space::local_space);
    } else {
        fill_dot_table<C>(it, sm.table, e8p);
    }
    const uint8_t* row = wbase + size_t(col) * (K / 256) * q4s_sb_bytes(C);
    Acc total[tiles];
#pragma unroll
    for (int i = 0; i < tiles; ++i) jm::joint_matrix_fill(sg, total[i], 0.f);

    sycl::half8 next;
    const sycl::half* packed = nullptr;
    const int tid = int(it.get_local_id(0));
    const int pack_row = tid / 8, lane = tid % 8;
    if constexpr (Single) {
        // Eight lanes own one row of the FWHT output. Stage the complete
        // scale vector once while the first activation fragment is in flight.
        static_assert(PanelM == 64 && kPanelN<PanelM> == 512);
        const auto* input = x + size_t(sm.src[pack_row]) * K;
        packed = reinterpret_cast<const sycl::half*>(input) + lane * 8;
        next = *reinterpret_cast<const sycl::half8*>(packed);
        const auto* scale = input + K / 2;
        if (K == 2048) {
            const auto v = reinterpret_cast<const sycl::float4*>(scale)[lane];
#pragma unroll
            for (int j = 0; j < 4; ++j) sm.inverse[lane * 4 + j][pack_row] = v[j];
        } else {
            sm.inverse[lane][pack_row] = scale[lane];
        }
    }
    for (int k = 0; k < K; k += kScaleGroup) {
        const int plane = k / kScaleGroup % PanelScratch<PanelM, Single>::planes;
        if constexpr (Single) {
            *reinterpret_cast<sycl::half8*>(&sm.hi[plane][lane / 2][pack_row][lane % 2 * 8]) = next;
            if (k + kScaleGroup < K)
                next = *reinterpret_cast<const sycl::half8*>(packed + k + kScaleGroup);
        } else {
            pack_panel_rows(it, sm, x, K, k, Full ? PanelM : nt, plane);
        }
        auto ph = sycl::address_space_cast<sycl::access::address_space::local_space,
            sycl::access::decorated::no>(&sm.hi[plane][0][0][0]);

        const uint8_t* block = row + (k / 256) * q4s_sb_bytes(C);
        const int group = k / kScaleGroup % 4;
        const float eff = h2f(uint16_t(ld16(block))) * q4s_div255(block[2 + group]);
        it.barrier(sycl::access::fence_space::local_space);
        // Accumulate the selected activation components before applying the group scale.
        Acc acc[tiles];
#pragma unroll
        for (int i = 0; i < tiles; ++i) jm::joint_matrix_fill(sg, acc[i], 0.f);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t decoded[8];
            if constexpr (C == 7 && Single) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const auto* table = reinterpret_cast<const sycl::uint4*>(sm.table);
                    const uint32_t code = ld16(block + 6 + group * 16 + s * 4 + j * 2);
                    const auto words = table[code & 255u] ^ table[256 + (code >> 8)];
#pragma unroll
                    for (int u = 0; u < 4; ++u) decoded[4 * j + u] = words[u];
                }
            } else {
                panel_weight16<C>(block, group * 4 + s, sm.table, decoded);
            }
            // On BMG the packed 16x16 B fragment holds one output column per lane,
            // with consecutive pairs of K in each word. Keep it in registers for
            // all 8x16 products. Only the token panel crosses subgroups.
            Weight w;
            int index = 0;
            jm::joint_matrix_fill(sg, w, sycl::half(0));
            jm::joint_matrix_apply(sg, w, [&](sycl::half& v) {
                const int j = index++;
                v = sycl::bit_cast<sycl::half>(uint16_t(decoded[j / 2] >> ((j % 2) * 16)));
            });
            // The last expert panel is usually partial. Each test is uniform
            // across the whole work-group and skips a complete DPAS fragment.
#pragma unroll
            for (int i = 0; i < tiles; ++i) {
                if (!Full && (PanelM == 64 ? i / 2 * 16 : i * 8) >= nt) continue;
                Activation h;
                jm::joint_matrix_load(sg, h, ph + (s * PanelM + i * 8) * 16, 16);
                jm::joint_matrix_mad(sg, acc[i], h, w, acc[i]);
                if constexpr (!Single) {
                    Activation l;
                    auto pl = sycl::address_space_cast<sycl::access::address_space::local_space,
                        sycl::access::decorated::no>(sm.lo + plane * 4 * PanelM * 16);
                    jm::joint_matrix_load(sg, l, pl + (s * PanelM + i * 8) * 16, 16);
                    jm::joint_matrix_mad(sg, acc[i], l, w, acc[i]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < tiles; ++i) {
            if (!Full && (PanelM == 64 ? i / 2 * 16 : i * 8) >= nt) continue;
            int j = 0;
            sycl::float8 inv;
            inv.load(0, sycl::address_space_cast<sycl::access::address_space::local_space,
                         sycl::access::decorated::no>(sm.inverse[Single ? k / kScaleGroup : plane] + 8 * i));
            jm::joint_matrix_apply(sg, total[i], acc[i],
                        [&](float& sum, float& v) { sum += (eff * inv[j++]) * v; });
        }
        // With two planes the next pack writes a disjoint tile. Its barrier
        // also finishes every reader before this tile can be overwritten.
        if constexpr (PanelScratch<PanelM, Single>::planes == 1) it.barrier(sycl::access::fence_space::local_space);
    }
#pragma unroll
    for (int i = 0; i < tiles; i++) {
        int j = i * 8;
        jm::joint_matrix_apply(sg, total[i], [&](float& v) {
            const int r = j++;
            if (Full || r < nt) {
                const size_t ix = size_t(sm.dst[r]) * columns + col;
                if constexpr (std::is_same_v<Out, sycl::half>)
                    out[ix] = sycl::half(sycl::clamp(v, -65504.f, 65504.f));
                else
                    out[ix] = v;
            }
        });
    }
}

template <bool DN, int PanelM, bool Single = false, typename Out = float>
void launch_q4s_panel_gemm(sycl::queue& q, const uint8_t* const* grp_ptr, const int32_t* grp_start,
                           const int32_t* ent_tok, const int32_t* ent_dst, int n_groups, int n_entries, int rows,
                           int K, const float* x, Out* out, const uint32_t* e8p) {
    constexpr int PanelN = kPanelN<PanelM>;
    constexpr int Grf = PanelM == 64 ? 256 : 128;
    const int column_panels = rows / PanelN;
    // Give group g the tile interval [g + floor(start[g]/M), g+1 + floor(start[g+1]/M)).
    // It fits ceil(count/M) panels with at most one empty panel per group.
    // A hot expert no longer pads the launch for every other expert.
    const int grid = column_panels * (n_entries / PanelM + n_groups);
    static const bool reported = [] {
        std::fprintf(stderr, "strata prefill: Q4S BMG XMX %s active (%d rows, %d columns%s)\n",
                     DN ? "down" : "gate/up", PanelM, PanelN, Single ? ", single pass" : "");
        return true;
    }();
    (void)reported;
    strata::kprof::kp(&q, __FILE__, DN ? "q4s_panel_down" : "q4s_panel_gu", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<PanelScratch<PanelM, Single>, 1> lm(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>(size_t(grid) * PanelN, PanelN),
                       sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<Grf>},
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                           const int bid = static_cast<int>(it.get_group(0));
                           const int tile = bid / column_panels;
                           int g = 0, hi = n_groups;
                           while (g + 1 < hi) {
                               const int mid = (g + hi) / 2;
                               if (grp_start[mid] / PanelM + mid <= tile)
                                   g = mid;
                               else
                                   hi = mid;
                           }
                           const int start = grp_start[g];
                           const int e0 = start + (tile - g - start / PanelM) * PanelM;
                           const int end = grp_start[g + 1];
                           if (e0 >= end) return;
                           const uint8_t* blob = grp_ptr[g];
                           if (!blob) return;
                           const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
                           const int code = DN ? hdr->dn_code : hdr->gu_code;
                           const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
                           const int nt = sycl::min(PanelM, end - e0);
                           const int tid = static_cast<int>(it.get_local_id(0));
                           auto& sm = lm[0];
                           if (tid < PanelM) {
                               const int e = (tid < nt) ? e0 + tid : e0;
                               sm.src[tid] = DN ? e : ent_tok[e];
                               sm.dst[tid] = DN && !Single ? ent_dst[e] : e;
                           }
                           it.barrier(sycl::access::fence_space::local_space);
                           dispatch_code(code, [&](auto cc) {
                               constexpr int c = decltype(cc)::value;
                               const int n0 = bid % column_panels * PanelN;
                               if constexpr (PanelM == 64) {
                                   if (nt == PanelM) {
                                       q4s_xmx_panel<c, PanelM, true, Single>(it, sm, wbase, rows, K, x, out, nt, n0, e8p);
                                       return;
                                   }
                               }
                               q4s_xmx_panel<c, PanelM, false, Single>(it, sm, wbase, rows, K, x, out, nt, n0, e8p);
                           });
                       });
    });
}
#endif

template <bool DN>
bool try_q4s_prefill_xmx(sycl::queue& q, const uint8_t* const* grp_ptr, const int32_t* grp_start,
                         const int32_t* ent_tok, const int32_t* ent_dst,
                         int n_groups, int n_entries, int max_tiles_per_grp,
                         int rows, int K, const float* x, float* out,
                         const uint32_t* e8p, bool force_exact) {
    if (force_exact) return false;
    static const bool env_exact = [] {
        const char* a = std::getenv("STRATA_Q4S_EXACT");
        const char* b = std::getenv("STRATA_Q4_ARCH_EXACT");
        return (a && a[0] == '1') || (b && b[0] == '1');
    }();
    static const int xmx_on = [] {
        const char* v = std::getenv("STRATA_Q4S_XMX");
        return v ? std::atoi(v) : 1;
    }();
    static const int min_avg = [] {
        const char* v = std::getenv("STRATA_Q4S_XMX_MIN");
        return v ? std::atoi(v) : 4;
    }();
    static const int one_pass_env = [] {
        const char* v = std::getenv("STRATA_Q4S_XMX_1PASS");
        return v ? std::atoi(v) : 0;
    }();
    if (env_exact || !xmx_on || (K & 255) != 0) return false;
    if (strata::intel_gpu_gen(q.get_device()) != strata::IntelGpuGen::Battlemage) return false;
    if (n_entries / std::max(1, n_groups) < min_avg && !std::getenv("STRATA_Q4S_XMX")) return false;
    const bool one_pass = (one_pass_env != 0) && (n_entries >= 256);

#if Q4S_HAVE_GRF
    static const bool grf256 = !std::getenv("STRATA_Q4S_GRF") || std::atoi(std::getenv("STRATA_Q4S_GRF")) != 0;
#if defined(STRATA_Q4S_BMG_AOT)
    // The initial prompt chunk typically routes eight tokens per expert.
    // Keep the existing arithmetic for sparse groups and opt-in single pass.
    const int avg = n_entries / n_groups;
    const int panel_n = avg >= 48 ? kPanelN<64> : kPanelN<32>;
    if (grf256 && !one_pass && rows % panel_n == 0 && avg >= 8) {
        if (avg >= 48)
            launch_q4s_panel_gemm<DN, 64>(q, grp_ptr, grp_start, ent_tok, ent_dst, n_groups, n_entries,
                                           rows, K, x, out, e8p);
        else if (avg >= 16)
            launch_q4s_panel_gemm<DN, 32>(q, grp_ptr, grp_start, ent_tok, ent_dst, n_groups, n_entries,
                                           rows, K, x, out, e8p);
        else
            launch_q4s_panel_gemm<DN, 16>(q, grp_ptr, grp_start, ent_tok, ent_dst, n_groups, n_entries,
                                           rows, K, x, out, e8p);
        return true;
    }
#endif
#endif
    const int gx = (rows + kXmxBmr - 1) / kXmxBmr;
    const size_t total_wgs = static_cast<size_t>(gx) * static_cast<size_t>(n_groups) * static_cast<size_t>(max_tiles_per_grp);
    if (total_wgs == 0) return true;
    const size_t smem = XmxSmem::bytes();
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem), h);
        auto body = [=](sycl::nd_item<1> it) {
            const int bid = static_cast<int>(it.get_group(0));
            const int bx = bid % gx;
            const int rem = bid / gx;
            const int tile = rem % max_tiles_per_grp;
            const int g = rem / max_tiles_per_grp;
            const int g_start = grp_start[g];
            const int g_end = grp_start[g + 1];
            const int e0 = g_start + tile * kXmxTn;
            if (e0 >= g_end) return;
            const uint8_t* blob = grp_ptr[g];
            if (!blob) return;
            const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
            const uint8_t* wbody = blob + kQ4sHeaderBytes;
            const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
            const uint8_t* wbase = wbody + (DN ? hdr->dn_off : hdr->gu_off);
            const int nt = sycl::min(kXmxTn, g_end - e0);
            XmxSmem sm(lm.get_multi_ptr<sycl::access::decorated::no>().get());
            const int tid = static_cast<int>(it.get_local_id(0));
            if (tid < kXmxTn) {
                const int e = (tid < nt) ? (e0 + tid) : e0;
                sm.sTok[tid] = DN ? e : ent_tok[e];
                sm.sDst[tid] = DN ? ent_dst[e] : e;
            }
            sycl::group_barrier(it.get_group());
            const int row0 = bx * kXmxBmr;
            dispatch_code(code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                xmx_tile_body<C>(it, sm, wbase, rows, K, x, out, nt, row0, e8p, one_pass);
            });
        };
        const size_t global_items = total_wgs * kXmxWg;
#if Q4S_HAVE_GRF
        if (grf256) {
            h.parallel_for(
                sycl::nd_range<1>(global_items, kXmxWg),
                sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { body(it); });
            return;
        }
#endif
        h.parallel_for(
            sycl::nd_range<1>(global_items, kXmxWg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { body(it); });
    });
    return true;
}
#endif  // Q4S_HAVE_XMX_SG16

template <bool DN>
void launch_q4s_prefill_scalar(sycl::queue& q, const uint8_t* const* grp_ptr, const int32_t* grp_start,
                               const int32_t* ent_tok, const int32_t* ent_dst,
                               int n_groups, int max_tiles_per_grp,
                               int rows, int K, const float* act, float* out,
                               const uint32_t* e8p) {
    const int gx = (rows + 4 * kPfRB - 1) / (4 * kPfRB);
    const int grid = gx * n_groups * max_tiles_per_grp;
    if (grid <= 0) return;
    const bool use_grf = strata::intel_gpu_gen(q.get_device()) == strata::IntelGpuGen::Battlemage;
    launch_sg32_grf(q, grid, 128, 512 * sizeof(uint32_t), use_grf, [=](sycl::nd_item<1> it, char* smem) {
        uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem);
        const int bid = static_cast<int>(it.get_group(0));
        const int bx = bid % gx;
        const int rem = bid / gx;
        const int tile = rem % max_tiles_per_grp;
        const int g = rem / max_tiles_per_grp;
        const int g_start = grp_start[g];
        const int g_end = grp_start[g + 1];
        const int e0 = g_start + tile * kPfNT;
        if (e0 >= g_end) return;
        const uint8_t* blob = grp_ptr[g];
        if (!blob) return;
        const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const uint8_t* body = blob + kQ4sHeaderBytes;
        const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
        const uint8_t* wbase = body + (DN ? hdr->dn_off : hdr->gu_off);
        const int cnt = sycl::min(kPfNT, g_end - e0);
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int warp = static_cast<int>(it.get_local_id(0)) >> 5;
        const float* ap[kPfNT];
        int dst_row[kPfNT];
#pragma unroll
        for (int t = 0; t < kPfNT; ++t) {
            const int e = (t < cnt) ? (e0 + t) : e0;
            ap[t] = act + static_cast<size_t>(DN ? e : ent_tok[e]) * K;
            dst_row[t] = DN ? ent_dst[e] : e;
        }
        const int row0 = (bx * 4 + warp) * kPfRB;
        dispatch_code(code, [&](auto cc) {
            constexpr int C = decltype(cc)::value;
            fill_dot_table<C>(it, s_tab, e8p);
            const int nsb = K >> 8;
            const uint8_t* rp[kPfRB];
#pragma unroll
            for (int r = 0; r < kPfRB; ++r)
                rp[r] = wbase + static_cast<size_t>(sycl::min(row0 + r, rows - 1)) * nsb * q4s_sb_bytes(C);
            float acc[kPfRB][kPfNT];
            row_dot_f32<C, kPfRB, kPfNT>(sg, rp, nsb, ap, cnt, lane, s_tab, acc);
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < kPfRB; ++r)
                    if (row0 + r < rows)
#pragma unroll
                        for (int t = 0; t < kPfNT; ++t)
                            if (t < cnt) out[static_cast<size_t>(dst_row[t]) * rows + row0 + r] = acc[r][t];
            }
        });
    });
}

}  // namespace

bool q4s_init(sycl::queue& q) {
    const sycl::context ctx = q.get_context();
    {
        std::lock_guard<std::mutex> lk(g_e8p_mu);
        for (const auto& kv : g_e8p_tables) {
            if (kv.first == ctx) return kv.second != nullptr;
        }
    }
    uint8_t host_tab[2048];
    build_e8p_codebook_host(host_tab);
#ifdef STRATA_Q4_LITE
    constexpr size_t table_words = sizeof(host_tab) / sizeof(uint32_t);
#if defined(STRATA_Q4S_BMG_AOT) && Q4S_HAVE_GRF && Q4S_HAVE_XMX_SG16
    constexpr size_t extra_words = 2 * table_words;
#else
    constexpr size_t extra_words = 0;
#endif
    uint32_t* dev_tab = sycl::malloc_device<uint32_t>(table_words + extra_words, q);
#else
    uint32_t* dev_tab = sycl::malloc_device<uint32_t>(512, q);
#endif
    if (!dev_tab) return false;
    q.memcpy(dev_tab, host_tab, sizeof(host_tab)).wait();
#ifdef STRATA_Q4_LITE
#if defined(STRATA_Q4S_BMG_AOT) && Q4S_HAVE_GRF && Q4S_HAVE_XMX_SG16
    // The decode kernel uses bytes. Cache the same magnitudes as FP16
    // pairs for the DPAS consumer in the same context allocation.
    sycl::half magnitudes[2048];
    for (size_t i = 0; i < 2048; ++i) magnitudes[i] = sycl::half(float(host_tab[i]));
    q.memcpy(dev_tab + table_words, magnitudes, sizeof(magnitudes)).wait();
#endif
#endif
    std::lock_guard<std::mutex> lk(g_e8p_mu);
    for (const auto& kv : g_e8p_tables) {
        if (kv.first == ctx) {
            sycl::free(dev_tab, q);
            return kv.second != nullptr;
        }
    }
    g_e8p_tables.emplace_back(ctx, dev_tab);
    return true;
}

bool q4s_init(void* stream) {
    return q4s_init(*strata::q_of(stream));
}

template<bool Packed>
static void launch_fwht128(const float* x, float* y, int M, int K, void* stream) {
    if (M <= 0 || K <= 0) return;
    sycl::queue& q = *strata::q_of(stream);
    const int nblk = K / 128;
    const int warps = std::min(nblk, 8);
    const int block = warps * 32;
    strata::kprof::kp(&q, __FILE__, "q4s_fwht128", __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(M) * block, static_cast<size_t>(block)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int m = static_cast<int>(it.get_group(0));
                auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int warp = static_cast<int>(it.get_local_id(0)) >> 5;
                const float* xr = x + static_cast<size_t>(m) * K;
                float* yr = y + static_cast<size_t>(m) * K;
                for (int blk = warp; blk < nblk; blk += warps) {
                    const int off = blk * 128 + lane * 4;
                    float v[4] = {xr[off], xr[off + 1], xr[off + 2], xr[off + 3]};
                    fwht128_warp(sg, v);
                    store_rotated<Packed>(sg, yr, K, off, v);
                }
            });
    });
}

void q4s_fwht128(const float* x, float* y, int M, int K, void* stream) {
    launch_fwht128<false>(x, y, M, K, stream);
}

#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
// Use the same 32-lane FWHT as the separate kernel. Publish the original
// input for CPU misses and keep the rotated rows on the compute queue.
void q4s_publish_rotated(sycl::queue& queue, const float* x, float* rotated, int rows, const int32_t* ids,
                         const int32_t* slots, float* host, int32_t* host_ids, uint32_t* sequence) {
    queue.parallel_for(sycl::nd_range<1>{512, 512}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int tid = it.get_local_linear_id();
        bool miss = false;
        if (tid < 8 * rows) {
            const int e = ids[tid];
            strata::sys_store_mapped(host_ids + tid, e);
            miss = !slots || e < 0 || e >= 256 || slots[e] < 0;
        }
        const bool send = sycl::any_of_group(it.get_group(), miss);
        for (int j = 0; j < rows; ++j) {
            const sycl::float4 a = reinterpret_cast<const sycl::float4*>(x + j * 2048)[tid];
            if (send) {
#pragma unroll
                for (int k = 0; k < 4; ++k) strata::sys_store_mapped(host + j * 2048 + tid * 4 + k, float(a[k]));
            }
            float v[4] = {a[0], a[1], a[2], a[3]};
            fwht128_warp(it.get_sub_group(), v);
            reinterpret_cast<sycl::float4*>(rotated + j * 2048)[tid] = sycl::float4(v[0], v[1], v[2], v[3]);
        }
        // Match doorbell_publish_res without the optional checksum. Ring
        // payload and tag must reach the host before the sequence changes.
        sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
        it.barrier();
        if (tid == 0) {
            const uint32_t next = strata::sys_load(sequence) + 1;
            strata::sys_store(sequence + 2 + 2 * (next % 4), 0);
            strata::sys_store(sequence + 1 + 2 * (next % 4), next);
            sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
            strata::sys_store(sequence, next);
        }
    });
}
#endif

#endif
template <int NT>
void launch_q4s_expert_grouped_nt(sycl::queue& q,
                                  const uint32_t* e8p,
                                  const unsigned long long* grp_ptr,
                                  const int32_t* grp_start,
                                  const int32_t* grp_count,
                                  const int32_t* ent_dst,
                                  const int32_t* ent_tok,
                                  int mg,
                                  const float* xr_f32,
                                  float* gu_scratch,
                                  float* act_scratch,
                                  float* out_f32,
                                  int D,
                                  int I,
                                  bool use_grf) {
    const int I2 = 2 * I;
    // Stage 1: Gate + Up  gu[e, 2*I] = W_gu . xr[ent_tok[e]]
    {
        const int gx = (I2 + 4 * kDecRB - 1) / (4 * kDecRB);
        launch_sg32_grf(q, gx * mg, 128, 512 * sizeof(uint32_t), use_grf, [=](sycl::nd_item<1> it, char* smem) {
            uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem);
            const int bid = static_cast<int>(it.get_group(0));
            const int bx = bid % gx, g = bid / gx;
            if (g >= grp_count[0]) return;
            const int start = grp_start[g], end = grp_start[g + 1];
            if (end <= start) return;
            const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            if (!blob) return;
            const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
            const uint8_t* wbase = blob + kQ4sHeaderBytes + hdr->gu_off;
            const int code = static_cast<int>(hdr->gu_code);
            auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int warp = static_cast<int>(it.get_local_id(0)) >> 5;
            const int row0 = (bx * 4 + warp) * kDecRB;
            dispatch_code(code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                fill_dot_table<C>(it, s_tab, e8p);
                const int nsb = D >> 8;
                const uint8_t* rp[kDecRB];
#pragma unroll
                for (int r = 0; r < kDecRB; ++r)
                    rp[r] = wbase + static_cast<size_t>(sycl::min(row0 + r, I2 - 1)) * nsb * q4s_sb_bytes(C);
                for (int e0 = start; e0 < end; e0 += NT) {
                    const int cnt = sycl::min(NT, end - e0);
                    const float* ap[NT];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int e = (t < cnt) ? (e0 + t) : e0;
                        ap[t] = xr_f32 + static_cast<size_t>(ent_tok[e]) * D;
                    }
                    float acc[kDecRB][NT];
                    row_dot_f32<C, kDecRB, NT>(sg, rp, nsb, ap, cnt, lane, s_tab, acc);
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < kDecRB; ++r)
                            if (row0 + r < I2)
#pragma unroll
                                for (int t = 0; t < NT; ++t)
                                    if (t < cnt) gu_scratch[static_cast<size_t>(e0 + t) * I2 + row0 + r] = acc[r][t];
                    }
                }
            });
        });
    }

    // Stage 2: SwiGLU (/ S_xd if present) + FWHT-128  act[e, I] = FWHT128(silu(gate) * up [/ S_xd])
    {
        const int nblk = I / 128;
        const int warps = std::min(nblk, 8);
        const int block = warps * 32;
        strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(mg) * block, static_cast<size_t>(block)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    const int g = static_cast<int>(it.get_group(0));
                    if (g >= grp_count[0]) return;
                    const int start = grp_start[g], end = grp_start[g + 1];
                    if (end <= start) return;
                    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
                    if (!blob) return;
                    const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
                    const uint8_t* body = blob + kQ4sHeaderBytes;
                    const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
                    const uint16_t* sxd = has_sxd ? reinterpret_cast<const uint16_t*>(body + hdr->sxd_off) : nullptr;
                    auto sg = it.get_sub_group();
                    const int lane = static_cast<int>(sg.get_local_linear_id());
                    const int warp = static_cast<int>(it.get_local_id(0)) >> 5;
                    for (int e = start; e < end; ++e) {
                        const float* ge = gu_scratch + static_cast<size_t>(e) * I2;
                        float* dst = act_scratch + static_cast<size_t>(e) * I;
                        for (int blk = warp; blk < nblk; blk += warps) {
                            float v[4];
                            const int base = blk * 128 + lane * 4;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const int idx = base + i;
                                float val = q4s_silu(ge[idx]) * ge[I + idx];
                                if (has_sxd) val = val / h2f(sxd[idx]);
                                v[i] = val;
                            }
                            fwht128_warp(sg, v);
                            dst[base] = v[0];
                            dst[base + 1] = v[1];
                            dst[base + 2] = v[2];
                            dst[base + 3] = v[3];
                        }
                    }
                });
        });
    }

    // Stage 3: Down  out[ent_dst[e], D] = W_dn . act[e]
    {
        const int gx = (D + 4 * kDecRB - 1) / (4 * kDecRB);
        launch_sg32_grf(q, gx * mg, 128, 512 * sizeof(uint32_t), use_grf, [=](sycl::nd_item<1> it, char* smem) {
            uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem);
            const int bid = static_cast<int>(it.get_group(0));
            const int bx = bid % gx, g = bid / gx;
            if (g >= grp_count[0]) return;
            const int start = grp_start[g], end = grp_start[g + 1];
            if (end <= start) return;
            const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            if (!blob) return;
            const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
            const uint8_t* wbase = blob + kQ4sHeaderBytes + hdr->dn_off;
            const int code = static_cast<int>(hdr->dn_code);
            auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int warp = static_cast<int>(it.get_local_id(0)) >> 5;
            const int row0 = (bx * 4 + warp) * kDecRB;
            dispatch_code(code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                fill_dot_table<C>(it, s_tab, e8p);
                const int nsb = I >> 8;
                const uint8_t* rp[kDecRB];
#pragma unroll
                for (int r = 0; r < kDecRB; ++r)
                    rp[r] = wbase + static_cast<size_t>(sycl::min(row0 + r, D - 1)) * nsb * q4s_sb_bytes(C);
                for (int e0 = start; e0 < end; e0 += NT) {
                    const int cnt = sycl::min(NT, end - e0);
                    const float* ap[NT];
                    int dst_row[NT];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int e = (t < cnt) ? (e0 + t) : e0;
                        ap[t] = act_scratch + static_cast<size_t>(e) * I;
                        dst_row[t] = ent_dst[e];
                    }
                    float acc[kDecRB][NT];
                    row_dot_f32<C, kDecRB, NT>(sg, rp, nsb, ap, cnt, lane, s_tab, acc);
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < kDecRB; ++r)
                            if (row0 + r < D)
#pragma unroll
                                for (int t = 0; t < NT; ++t)
                                    if (t < cnt) out_f32[static_cast<size_t>(dst_row[t]) * D + row0 + r] = acc[r][t];
                    }
                }
            });
        });
    }
}

#if Q4S_HAVE_GRF
#ifdef STRATA_Q4_LITE
// A verifier group typically uses its weights for either one or two rows.
// Specialize the inner count once per group and retain the same FMA and
// XOR order, including when a longer group has a single trailing entry.
template <bool Small, int C, int RB, int NT>
inline void grouped_dot_sg16(sycl::sub_group sg, const uint8_t* const (&rp)[RB], int nsb,
                             const float* const (&ap)[NT], int cnt, int lane, const uint32_t* tab,
                             float (&acc)[RB][NT]) {
    if constexpr (Small) {
        static_assert(NT == 2);
        if (cnt == 1) row_dot_f32_sg16<C, RB, NT>(sg, rp, nsb, ap, 1, lane, tab, acc);
        else row_dot_f32_sg16<C, RB, NT>(sg, rp, nsb, ap, 2, lane, tab, acc);
    } else {
        row_dot_f32_sg16<C, RB, NT>(sg, rp, nsb, ap, cnt, lane, tab, acc);
    }
}
#ifdef STRATA_Q4_LITE

#if defined(STRATA_Q4S_BMG_AOT) && Q4S_HAVE_XMX_SG16
}  // namespace strata::kernels

#include "q4s_bmg_layout.dp.hpp"
#include "q4s_bmg_decode.dp.hpp"
#include "q4s_bmg_prompt.dp.hpp"

namespace strata::kernels {
#endif

template <int RB, int NT, bool Small = false, bool Panels = false>
#else


template <int RB, int NT, bool Small = false>
#endif
#else
template <int RB, int NT>
#endif
void launch_q4s_expert_grouped_sg16(sycl::queue& q,
                                    const uint32_t* e8p,
                                    const unsigned long long* grp_ptr,
                                    const int32_t* grp_start,
                                    const int32_t* grp_count,
                                    const int32_t* ent_dst,
                                    const int32_t* ent_tok,
                                    int mg,
                                    const float* xr_f32,
                                    float* gu_scratch,
                                    float* act_scratch,
                                    float* out_f32,
#ifdef STRATA_Q4_LITE
                                    int n_embd,
                                    int n_ff) {
    const int D = Small ? 2048 : n_embd;
    const int I = Small ? 512 : n_ff;
#else
                                    int D,
                                    int I) {
#endif
    const int I2 = 2 * I;
#ifdef STRATA_Q4_LITE
    constexpr int kSGs = Small ? 2 : 8;
    // Small groups read the cached E8P table directly. Only trits require SLM.
    constexpr size_t table_bytes = (Small ? 256 : 512) * sizeof(uint32_t);
#else
    constexpr int kSGs = 8;  // 8 SG16s = 128 threads/WG, 128-GRF -> 2x EU occupancy
#endif
    // Stage 1: Gate + Up  gu[e, 2*I] = W_gu . xr[ent_tok[e]]
#ifdef STRATA_Q4_LITE
#if defined(STRATA_Q4S_BMG_AOT) && Q4S_HAVE_XMX_SG16
    if constexpr (Panels) {
        q4s_bmg::verify_projection<false>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                           mg, xr_f32, gu_scratch);
    } else
#endif
#endif
    {
        const int gx = (I2 + kSGs * RB - 1) / (kSGs * RB);
#ifdef STRATA_Q4_LITE
        launch_sg16_grf128(q, gx * mg, kSGs * 16, table_bytes, [=](sycl::nd_item<1> it, char* smem) {
#else
        launch_sg16_grf128(q, gx * mg, kSGs * 16, 512 * sizeof(uint32_t), [=](sycl::nd_item<1> it, char* smem) {
#endif
            uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem);
            const int bid = static_cast<int>(it.get_group(0));
            const int bx = bid % gx, g = bid / gx;
            if (g >= grp_count[0]) return;
            const int start = grp_start[g], end = grp_start[g + 1];
            if (end <= start) return;
            const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            if (!blob) return;
            const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
            const uint8_t* wbase = blob + kQ4sHeaderBytes + hdr->gu_off;
            const int code = static_cast<int>(hdr->gu_code);
            auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgi = static_cast<int>(it.get_local_id(0)) >> 4;
            const int row0 = (bx * kSGs + sgi) * RB;
            dispatch_code(code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
#ifdef STRATA_Q4_LITE
                if constexpr (!Small || C != 7) fill_dot_table<C>(it, s_tab, e8p);
                const auto* tab = Small && C == 7 ? e8p : s_tab;
#else
                fill_dot_table<C>(it, s_tab, e8p);
#endif
                const int nsb = D >> 8;
                const uint8_t* rp[RB];
#pragma unroll
                for (int r = 0; r < RB; ++r)
                    rp[r] = wbase + static_cast<size_t>(sycl::min(row0 + r, I2 - 1)) * nsb * q4s_sb_bytes(C);
                for (int e0 = start; e0 < end; e0 += NT) {
                    const int cnt = sycl::min(NT, end - e0);
                    const float* ap[NT];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int e = (t < cnt) ? (e0 + t) : e0;
                        ap[t] = xr_f32 + static_cast<size_t>(ent_tok[e]) * D;
                    }
                    float acc[RB][NT];
#ifdef STRATA_Q4_LITE
                    grouped_dot_sg16<Small, C, RB, NT>(sg, rp, nsb, ap, cnt, lane, tab, acc);
#else
                    row_dot_f32_sg16<C, RB, NT>(sg, rp, nsb, ap, cnt, lane, s_tab, acc);
#endif
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < RB; ++r)
                            if (row0 + r < I2)
#pragma unroll
                                for (int t = 0; t < NT; ++t)
                                    if (t < cnt) gu_scratch[static_cast<size_t>(e0 + t) * I2 + row0 + r] = acc[r][t];
                    }
                }
            });
        });
    }

    // Stage 2: SwiGLU (/ S_xd if present) + FWHT-128
    {
        const int nblk = I / 128;
        const int warps = std::min(nblk, 8);
        const int block = warps * 32;
        strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(mg) * block, static_cast<size_t>(block)),
#ifdef STRATA_Q4_LITE
                sycl::ext::oneapi::experimental::properties{
                    sycl::ext::intel::experimental::grf_size<128>,
                    sycl::ext::oneapi::experimental::sub_group_size<32>},
                [=](sycl::nd_item<1> it) {
#else
                sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>},
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                    const int g = static_cast<int>(it.get_group(0));
                    if (g >= grp_count[0]) return;
                    const int start = grp_start[g], end = grp_start[g + 1];
                    if (end <= start) return;
                    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
                    if (!blob) return;
                    const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
                    const uint8_t* body = blob + kQ4sHeaderBytes;
                    const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
                    const uint16_t* sxd = has_sxd ? reinterpret_cast<const uint16_t*>(body + hdr->sxd_off) : nullptr;
                    auto sg = it.get_sub_group();
                    const int lane = static_cast<int>(sg.get_local_linear_id());
                    const int warp = static_cast<int>(it.get_local_id(0)) >> 5;
                    for (int e = start; e < end; ++e) {
                        const float* ge = gu_scratch + static_cast<size_t>(e) * I2;
                        float* dst = act_scratch + static_cast<size_t>(e) * I;
                        for (int blk = warp; blk < nblk; blk += warps) {
                            float v[4];
                            const int base = blk * 128 + lane * 4;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const int idx = base + i;
                                float val = q4s_silu(ge[idx]) * ge[I + idx];
                                if (has_sxd) val = val / h2f(sxd[idx]);
                                v[i] = val;
                            }
                            fwht128_warp(sg, v);
                            dst[base] = v[0];
                            dst[base + 1] = v[1];
                            dst[base + 2] = v[2];
                            dst[base + 3] = v[3];
                        }
                    }
                });
        });
    }

    // Stage 3: Down  out[ent_dst[e], D] = W_dn . act[e]
#ifdef STRATA_Q4_LITE
#if defined(STRATA_Q4S_BMG_AOT) && Q4S_HAVE_XMX_SG16
    if constexpr (Panels) {
        q4s_bmg::verify_projection<true>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                           mg, act_scratch, out_f32);
    } else
#endif
#endif
    {
        const int gx = (D + kSGs * RB - 1) / (kSGs * RB);
#ifdef STRATA_Q4_LITE
        launch_sg16_grf128(q, gx * mg, kSGs * 16, table_bytes, [=](sycl::nd_item<1> it, char* smem) {
#else
        launch_sg16_grf128(q, gx * mg, kSGs * 16, 512 * sizeof(uint32_t), [=](sycl::nd_item<1> it, char* smem) {
#endif
            uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem);
            const int bid = static_cast<int>(it.get_group(0));
            const int bx = bid % gx, g = bid / gx;
            if (g >= grp_count[0]) return;
            const int start = grp_start[g], end = grp_start[g + 1];
            if (end <= start) return;
            const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            if (!blob) return;
            const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
            const uint8_t* wbase = blob + kQ4sHeaderBytes + hdr->dn_off;
            const int code = static_cast<int>(hdr->dn_code);
            auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgi = static_cast<int>(it.get_local_id(0)) >> 4;
            const int row0 = (bx * kSGs + sgi) * RB;
            dispatch_code(code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
#ifdef STRATA_Q4_LITE
                if constexpr (!Small || C != 7) fill_dot_table<C>(it, s_tab, e8p);
                const auto* tab = Small && C == 7 ? e8p : s_tab;
#else
                fill_dot_table<C>(it, s_tab, e8p);
#endif
                const int nsb = I >> 8;
                const uint8_t* rp[RB];
#pragma unroll
                for (int r = 0; r < RB; ++r)
                    rp[r] = wbase + static_cast<size_t>(sycl::min(row0 + r, D - 1)) * nsb * q4s_sb_bytes(C);
                for (int e0 = start; e0 < end; e0 += NT) {
                    const int cnt = sycl::min(NT, end - e0);
                    const float* ap[NT];
                    int dst_row[NT];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int e = (t < cnt) ? (e0 + t) : e0;
                        ap[t] = act_scratch + static_cast<size_t>(e) * I;
                        dst_row[t] = ent_dst[e];
                    }
                    float acc[RB][NT];
#ifdef STRATA_Q4_LITE
                    grouped_dot_sg16<Small, C, RB, NT>(sg, rp, nsb, ap, cnt, lane, tab, acc);
#else
                    row_dot_f32_sg16<C, RB, NT>(sg, rp, nsb, ap, cnt, lane, s_tab, acc);
#endif
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < RB; ++r)
                            if (row0 + r < D)
#pragma unroll
                                for (int t = 0; t < NT; ++t)
                                    if (t < cnt) out_f32[static_cast<size_t>(dst_row[t]) * D + row0 + r] = acc[r][t];
                    }
                }
            });
        });
    }
}
#endif

#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4S_BMG_AOT
static std::atomic<bool> panel_cache{false};

bool q4s_panels_active() {
    return panel_cache.load(std::memory_order_relaxed) && qwen4_bmg::partial_q4s();
}

bool q4s_prepare_panel_cache(sycl::queue& queue, const uint8_t* const* slots, int count) {
#if Q4S_HAVE_GRF && Q4S_HAVE_XMX_SG16
    if (!slots || count <= 0 || !queue.is_in_order() || !qwen4_bmg::partial_q4s()) return false;
    auto** device = sycl::malloc_device<const uint8_t*>(count, queue);
    if (!device) return false;
    try {
        queue.memcpy(device, slots, count * sizeof(slots[0]));
        q4s_bmg::prepare_panels<false>(queue, device, count);
        queue.wait_and_throw();
    } catch (...) {
        queue.wait();
        sycl::free(device, queue);
        throw;
    }
    sycl::free(device, queue);
    panel_cache.store(true, std::memory_order_relaxed);
    return true;
#else
    return false;
#endif
}
#endif

#endif
void q4s_expert_grouped(const unsigned long long* grp_ptr,
                        const int32_t* grp_start,
                        const int32_t* grp_count,
                        const int32_t* ent_dst,
                        const int32_t* ent_tok,
                        int64_t max_groups,
                        int64_t max_entries,
                        const float* xr_f32,
                        float* gu_scratch,
                        float* act_scratch,
                        float* out_f32,
                        int64_t n_embd,
                        int64_t n_ff,
#ifdef STRATA_Q4_LITE
                        void* stream, bool trunk) {
#else
                        void* stream) {
#endif
    if (max_groups <= 0 || n_embd <= 0 || n_ff <= 0) return;
    sycl::queue& q = *strata::q_of(stream);
    const uint32_t* e8p = get_e8p_table(q);
    const int D = static_cast<int>(n_embd);
    const int I = static_cast<int>(n_ff);
    const int mg = static_cast<int>(max_groups);
#if defined(STRATA_Q4S_BMG_AOT) && Q4S_HAVE_GRF
    static const bool use_sg16 = [] {
        const char* v = std::getenv("STRATA_Q4S_DEC_SG16");
        return v == nullptr || v[0] != '0';
    }();
#ifdef STRATA_Q4_LITE
#if Q4S_HAVE_XMX_SG16
    if (trunk && q4s_panels_active() && D == 2048 && I == 512 && max_entries <= 16) {
        launch_q4s_expert_grouped_sg16<2, 2, true, true>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                                          mg, xr_f32, gu_scratch, act_scratch, out_f32, D, I);
        return;
    }
#endif
#endif
    if (use_sg16 && max_entries < 128) {
        if (max_entries >= 24) {
            launch_q4s_expert_grouped_sg16<2, 4>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                                 mg, xr_f32, gu_scratch, act_scratch, out_f32, D, I);
#ifdef STRATA_Q4_LITE
        } else if (max_entries <= 16 && D == 2048 && I == 512 && qwen4_bmg::partial_q4s()) {
            launch_q4s_expert_grouped_sg16<2, 2, true>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                                       mg, xr_f32, gu_scratch, act_scratch, out_f32, D, I);
#endif
        } else {
            launch_q4s_expert_grouped_sg16<2, 2>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                                 mg, xr_f32, gu_scratch, act_scratch, out_f32, D, I);
        }
        return;
    }
    if (max_entries >= 128) {
        launch_q4s_expert_grouped_nt<8>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                        mg, xr_f32, gu_scratch, act_scratch, out_f32, D, I, true);
    } else {
        launch_q4s_expert_grouped_nt<kDecNT>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                             mg, xr_f32, gu_scratch, act_scratch, out_f32, D, I, false);
    }
#elif defined(STRATA_Q4S_BMG_AOT)
    if (max_entries >= 128) {
        launch_q4s_expert_grouped_nt<8>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                        mg, xr_f32, gu_scratch, act_scratch, out_f32, D, I, true);
    } else {
        launch_q4s_expert_grouped_nt<kDecNT>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                             mg, xr_f32, gu_scratch, act_scratch, out_f32, D, I, false);
    }
#else
    const bool use_grf = strata::intel_gpu_gen(q.get_device()) == strata::IntelGpuGen::Battlemage;
    launch_q4s_expert_grouped_nt<kDecNT>(q, e8p, grp_ptr, grp_start, grp_count, ent_dst, ent_tok,
                                         mg, xr_f32, gu_scratch, act_scratch, out_f32, D, I, use_grf);
#endif
}

#ifdef STRATA_Q4S_BMG_AOT
bool q4s_group_routes(sycl::queue& q, const Q4sResidentLayer& layer, const int32_t* ids, int tokens,
                      Q4sDeviceRows rows, void* scratch, size_t scratch_bytes, int64_t* active) {
#if !Q4S_HAVE_XMX_SG16 || !Q4S_HAVE_GRF
    return false;
#else
    constexpr int parts = 32, experts = 256, top = 8;
    if (tokens < 1 || tokens > 262144 || !q.is_in_order() || !layer.cache || !ids || !rows.weights ||
        !rows.offsets || !rows.tokens || !rows.experts || !rows.slots || !active || !scratch ||
        scratch_bytes < parts * experts * sizeof(int32_t)) return false;
    auto* hist = static_cast<int32_t*>(scratch);
    const int entries = tokens * top;
    const int slice = (entries + parts - 1) / parts;
    // Local ranks avoid global atomics. They are not a reduction order:
    // the consumer still combines the contributions in router rank order.
    using Inc = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>;
    strata::kprof::kp(&q, __FILE__, "q4s_route_counts", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> counts(experts, h);
        h.parallel_for(sycl::nd_range<1>{parts * experts, experts}, [=](sycl::nd_item<1> it) {
            const int id = it.get_local_id(0), part = it.get_group(0);
            counts[id] = 0;
            it.barrier(sycl::access::fence_space::local_space);
            for (int j = id; j < slice; j += experts) {
                const int i = part * slice + j;
                if (i < entries) rows.slots[i] = Inc(counts[ids[i]]).fetch_add(1);
            }
            it.barrier(sycl::access::fence_space::local_space);
            hist[part * experts + id] = counts[id];
        });
    });
    strata::kprof::kp(&q, __FILE__, "q4s_route_offsets", __LINE__)->parallel_for(
        sycl::nd_range<1>{experts, experts}, [=](sycl::nd_item<1> it) {
            const int e = it.get_local_id(0);
            int total = 0;
#pragma unroll
            for (int j = 0; j < parts; ++j) total += hist[j * experts + e];
            int off = sycl::exclusive_scan_over_group(it.get_group(), total, sycl::plus<int>());
            const int used = sycl::reduce_over_group(it.get_group(), int(total > 0), sycl::plus<int>());
            rows.offsets[e] = off;
            rows.weights[e] = layer.cache + size_t(layer.lines[e]) * 64;
            if (!e) {
                rows.offsets[experts] = entries;
                *active += used;
            }
#pragma unroll
            for (int j = 0; j < parts; ++j) {
                int& n = hist[j * experts + e];
                const int count = n;
                n = off;
                off += count;
            }
        });
    strata::kprof::kp(&q, __FILE__, "q4s_route_scatter", __LINE__)->parallel_for(
        sycl::range<1>{size_t(entries)}, [=](sycl::id<1> idx) {
            const int i = idx[0], e = ids[i];
            const int at = hist[(i / slice) * experts + e] + rows.slots[i];
            rows.slots[i] = at;
            rows.tokens[at] = i / top;
            rows.experts[at] = e;
        });
    return true;
#endif
}
#endif

// Stage 2 is shared with the host-grouped path. Avoid a launch padded to
// the hottest group when each sorted row already has its expert index.
template <bool Sorted>
static void q4s_swiglu(sycl::queue& q, const uint8_t* const* grp_ptr_dev, const int32_t* grp_start_dev,
                        const int32_t* entry_expert, int n_groups, int n_entries, int max_tiles, int I,
                        const float* gu_scratch, float* act_scratch) {
    const int I2 = 2 * I;
    const int nblk = I / 128;
    const int warps = std::min(nblk, 8);
    const int block = warps * 32;
    const size_t total_wgs = Sorted ? size_t(n_entries) : size_t(n_groups) * max_tiles;
    strata::kprof::kp(&q, __FILE__, Sorted ? "q4s_sorted_swiglu" : "q4s_prefill_grouped", __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(total_wgs * block, static_cast<size_t>(block)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int bid = static_cast<int>(it.get_group(0));
                const int g = Sorted ? entry_expert[bid] : bid / max_tiles;
                const int g_end = Sorted ? bid + 1 : grp_start_dev[g + 1];
                const int e0 = Sorted ? bid : grp_start_dev[g] + (bid % max_tiles) * kPfNT;
                if (e0 >= g_end) return;
                const uint8_t* blob = grp_ptr_dev[g];
                if (!blob) return;
                const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
                const uint8_t* body = blob + kQ4sHeaderBytes;
                const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
                const uint16_t* sxd = has_sxd ? reinterpret_cast<const uint16_t*>(body + hdr->sxd_off) : nullptr;
                auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int warp = static_cast<int>(it.get_local_id(0)) >> 5;
                const int e1 = sycl::min(e0 + kPfNT, g_end);
                for (int e = e0; e < e1; ++e) {
                    const float* ge = gu_scratch + static_cast<size_t>(e) * I2;
                    float* dst = act_scratch + static_cast<size_t>(e) * I;
                    for (int blk = warp; blk < nblk; blk += warps) {
                        float v[4];
                        const int base = blk * 128 + lane * 4;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int idx = base + i;
                            float val = q4s_silu(ge[idx]) * ge[I + idx];
                            if (has_sxd) val = val / h2f(sxd[idx]);
                            v[i] = val;
                        }
                        fwht128_warp(sg, v);
                        store_rotated<Sorted>(sg, dst, I, base, v);
                    }
                }
            });
    });
}

#ifdef STRATA_Q4S_BMG_AOT
// ---- Cleanroom Xe2 INT8 XMX (DPAS s8 x s8 -> s32, 8x16x32) for Q4S routed experts (all 8 codes C=1..8, 0 spills) ----
#if Q4S_HAVE_XMX_SG16 && Q4S_HAVE_GRF
inline void store_rotated_i8(sycl::sub_group sg, float* dst, int k, int off, float v[4]) {
    float m = sycl::fmax(sycl::fmax(sycl::fabs(v[0]), sycl::fabs(v[1])),
                         sycl::fmax(sycl::fabs(v[2]), sycl::fabs(v[3])));
#pragma unroll
    for (int mask = 8; mask; mask >>= 1) m = sycl::fmax(m, sycl::permute_group_by_xor(sg, m, mask));
    const float inv = m > 0.f ? 127.0f / m : 0.f;
    uint32_t w = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        w |= (static_cast<uint32_t>(static_cast<int>(sycl::rint(v[j] * inv))) & 255u) << (8 * j);
    // Pack int8 codes in first K bytes (K/4 floats), followed by per-64-group FP32 scales at dst[K/4..K/4+K/64-1].
    *reinterpret_cast<uint32_t*>(reinterpret_cast<int8_t*>(dst) + off) = w;
    if (!(off & 63)) dst[k / 4 + off / 64] = m * (1.0f / 127.0f);
}

static void launch_fwht128_i8(const float* x, float* y, int M, int K, sycl::queue& q) {
    if (M <= 0 || K <= 0) return;
    const int nblk = K / 128;
    const int warps = std::min(nblk, 8);
    const int block = warps * 32;
    strata::kprof::kp(&q, __FILE__, "q4s_fwht128_i8", __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(M) * block, static_cast<size_t>(block)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int m = static_cast<int>(it.get_group(0));
                auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int warp = static_cast<int>(it.get_local_id(0)) >> 5;
                const float* xr = x + static_cast<size_t>(m) * K;
                float* yr = y + static_cast<size_t>(m) * K;
                for (int blk = warp; blk < nblk; blk += warps) {
                    const int off = blk * 128 + lane * 4;
                    float v[4] = {xr[off], xr[off + 1], xr[off + 2], xr[off + 3]};
                    fwht128_warp(sg, v);
                    store_rotated_i8(sg, yr, K, off, v);
                }
            });
    });
}

static void q4s_swiglu_i8(sycl::queue& q, const uint8_t* const* grp_ptr_dev, const int32_t* entry_expert,
                          int n_entries, int I, const float* gu_scratch, float* act_scratch) {
    const int I2 = 2 * I;
    const int nblk = I / 128;
    const int warps = std::min(nblk, 8);
    const int block = warps * 32;
    strata::kprof::kp(&q, __FILE__, "q4s_sorted_swiglu_i8", __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_entries) * block, static_cast<size_t>(block)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int e = static_cast<int>(it.get_group(0));
                const int g = entry_expert[e];
                const uint8_t* blob = grp_ptr_dev[g];
                if (!blob) return;
                const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
                const uint8_t* body = blob + kQ4sHeaderBytes;
                const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
                const uint16_t* sxd = has_sxd ? reinterpret_cast<const uint16_t*>(body + hdr->sxd_off) : nullptr;
                auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int warp = static_cast<int>(it.get_local_id(0)) >> 5;
                const float* ge = gu_scratch + static_cast<size_t>(e) * I2;
                float* dst = act_scratch + static_cast<size_t>(e) * I;
                for (int blk = warp; blk < nblk; blk += warps) {
                    float v[4];
                    const int base = blk * 128 + lane * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int idx = base + i;
                        float val = q4s_silu(ge[idx]) * ge[I + idx];
                        if (has_sxd) val = val / h2f(sxd[idx]);
                        v[i] = val;
                    }
                    fwht128_warp(sg, v);
                    store_rotated_i8(sg, dst, I, base, v);
                }
            });
    });
}

// Exact integer decode of 32 consecutive weights in a 256-elem Q4S superblock -> 8 VNNI-4 words (32 signed int8).
// For unsigned-centered codes C=2..6, emits exact (2*q - bias) in [-63..+63] and caller multiplies scale by 0.5f.
template <int C>
inline void decode_q4s_32_i8(const uint8_t* blk, int t0, const uint32_t* s_tab, uint32_t (&w)[8]) {
    const int l0 = t0 >> 3;  // 0..28, step 4 (4 groups of 8 weights = 32 weights)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t w0 = 0u, w1 = 0u;
        unpack8<C>(blk, l0 + q, s_tab, w0, w1);
        if constexpr (!q4s_code_signed(C)) {
            constexpr uint32_t bias_b = (C == 2) ? 3u : (C == 3) ? 7u : (C == 4) ? 15u : (C == 5) ? 31u : 63u;
            constexpr uint32_t bias4 = bias_b * 0x01010101u;
            w0 = (((w0 << 1) | 0x80808080u) - bias4) ^ 0x80808080u;
            w1 = (((w1 << 1) | 0x80808080u) - bias4) ^ 0x80808080u;
        }
        w[2 * q] = w0;
        w[2 * q + 1] = w1;
    }
}

struct alignas(32) PanelScratchI8 {
    static constexpr int planes = 2;
    int8_t hi[planes][2][64][32];       // 8 KiB: double-buffered 64x64 int8 activation panel
    alignas(32) float inverse[32][64];  // 8 KiB: per-64-group FP32 activation scales
    int src[64];
    alignas(16) uint32_t tab[512];      // 2 KiB: E8P or S1.5 byte table
};

template <int C, bool Full, typename Out>
inline void q4s_xmx_panel_i8(sycl::nd_item<1> it, PanelScratchI8& sm, const uint8_t* wbase, int columns, int K,
                             const float* x_packed, Out* out, int nt, int n0, int e0, const uint32_t* e8p) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int PanelM = 64;
    constexpr int tiles = PanelM / 8;
    using AccF = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;
    using AccI = jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 16>;
    using Activation = jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major>;
    using Weight = jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 16, jm::layout::ext_intel_packed>;

    auto sg = it.get_sub_group();
    const int tid = static_cast<int>(it.get_local_id(0));
    const int col = n0 + tid;
    fill_tab<C>(it, sm.tab, e8p);

    const uint8_t* row = wbase + static_cast<size_t>(col) * (K / 256) * q4s_sb_bytes(C);
    constexpr float scale_mul = q4s_code_signed(C) ? 1.0f : 0.5f;

    AccF total[tiles];
#pragma unroll
    for (int i = 0; i < tiles; ++i) jm::joint_matrix_fill(sg, total[i], 0.f);

    const int pack_row = tid >> 3, lane = tid & 7;
    const float* input = x_packed + static_cast<size_t>(sm.src[pack_row]) * K;
    const int8_t* packed = reinterpret_cast<const int8_t*>(input) + lane * 8;
    sycl::vec<int8_t, 8> next = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(packed);
    const float* scale = input + K / 4;
    if (K == 2048) {
        const auto v = reinterpret_cast<const sycl::float4*>(scale)[lane];
#pragma unroll
        for (int j = 0; j < 4; ++j) sm.inverse[lane * 4 + j][pack_row] = v[j];
    } else {
        sm.inverse[lane][pack_row] = scale[lane];
    }

    for (int k = 0; k < K; k += kScaleGroup) {
        const int plane = (k / kScaleGroup) & 1;
        *reinterpret_cast<sycl::vec<int8_t, 8>*>(&sm.hi[plane][lane >> 2][pack_row][(lane & 3) * 8]) = next;
        if (k + kScaleGroup < K)
            next = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(packed + k + kScaleGroup);

        auto ph = sycl::address_space_cast<sycl::access::address_space::local_space,
            sycl::access::decorated::no>(&sm.hi[plane][0][0][0]);

        const uint8_t* block = row + (k / 256) * q4s_sb_bytes(C);
        const int group = (k / kScaleGroup) & 3;
        const float eff = h2f(static_cast<uint16_t>(ld16(block))) * q4s_div255(block[2 + group]) * scale_mul;
        it.barrier(sycl::access::fence_space::local_space);

        AccI acc[tiles];
#pragma unroll
        for (int i = 0; i < tiles; ++i) jm::joint_matrix_fill(sg, acc[i], 0);

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t decoded[8];
            decode_q4s_32_i8<C>(block, group * 64 + s * 32, sm.tab, decoded);
            Weight w;
            int idx = 0;
            jm::joint_matrix_fill(sg, w, static_cast<int8_t>(0));
            jm::joint_matrix_apply(sg, w, [&](int8_t& v) {
                const int j = idx++;
                v = static_cast<int8_t>((decoded[j >> 2] >> ((j & 3) * 8)) & 0xFFu);
            });
#pragma unroll
            for (int i = 0; i < tiles; ++i) {
                if (!Full && (i / 2 * 16) >= nt) continue;
                Activation h;
                jm::joint_matrix_load(sg, h, ph + (s * PanelM + i * 8) * 32, 32);
                jm::joint_matrix_mad(sg, acc[i], h, w, acc[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < tiles; ++i) {
            if (!Full && (i / 2 * 16) >= nt) continue;
            int j = 0;
            sycl::float8 inv;
            inv.load(0, sycl::address_space_cast<sycl::access::address_space::local_space,
                         sycl::access::decorated::no>(sm.inverse[k / kScaleGroup] + 8 * i));
            jm::joint_matrix_apply(sg, total[i], acc[i],
                                   [&](float& sum, int32_t& v) { sum += (eff * inv[j++]) * static_cast<float>(v); });
        }
    }
#pragma unroll
    for (int i = 0; i < tiles; ++i) {
        int j = i * 8;
        jm::joint_matrix_apply(sg, total[i], [&](float& v) {
            const int r = j++;
            if (Full || r < nt) {
                const size_t ix = static_cast<size_t>(e0 + r) * columns + col;
                if constexpr (std::is_same_v<Out, sycl::half>)
                    out[ix] = sycl::half(sycl::clamp(v, -65504.f, 65504.f));
                else
                    out[ix] = v;
            }
        });
    }
}

template <bool DN, typename Out>
void launch_q4s_i8_panel_gemm(sycl::queue& q, const uint8_t* const* grp_ptr, const int32_t* grp_start,
                              const int32_t* ent_tok, int n_groups, int n_entries, int rows, int K,
                              const float* x_packed, Out* out, const uint32_t* e8p) {
    constexpr int PanelM = 64;
    constexpr int PanelN = 512;
    const int column_panels = rows / PanelN;
    const int grid = column_panels * (n_entries / PanelM + n_groups);
    static const bool reported = [] {
        std::fprintf(stderr, "strata prefill: Q4S BMG INT8 XMX %s active (64x512 register-only DPAS s8 8x16x32)\n",
                     DN ? "down" : "gate/up");
        return true;
    }();
    (void) reported;
    strata::kprof::kp(&q, __FILE__, DN ? "q4s_i8_down" : "q4s_i8_gu", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<PanelScratchI8, 1> lm(sycl::range<1>(1), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(grid) * PanelN, PanelN),
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int bid = static_cast<int>(it.get_group(0));
                const int tile = bid / column_panels;
                int g = 0, hi = n_groups;
                while (g + 1 < hi) {
                    const int mid = (g + hi) / 2;
                    if (grp_start[mid] / PanelM + mid <= tile) g = mid;
                    else hi = mid;
                }
                const int start = grp_start[g];
                const int e0 = start + (tile - g - start / PanelM) * PanelM;
                const int end = grp_start[g + 1];
                if (e0 >= end) return;
                const uint8_t* blob = grp_ptr[g];
                if (!blob) return;
                const auto* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
                const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
                const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
                const int nt = sycl::min(PanelM, end - e0);
                const int tid = static_cast<int>(it.get_local_id(0));
                auto& sm = lm[0];
                if (tid < PanelM) {
                    const int e = (tid < nt) ? (e0 + tid) : e0;
                    sm.src[tid] = DN ? e : ent_tok[e];
                }
                it.barrier(sycl::access::fence_space::local_space);
                const int n0 = (bid % column_panels) * PanelN;
                dispatch_code(code, [&](auto cc) {
                    constexpr int c = decltype(cc)::value;
                    if (nt == PanelM) {
                        q4s_xmx_panel_i8<c, true>(it, sm, wbase, rows, K, x_packed, out, nt, n0, e0, e8p);
                    } else {
                        q4s_xmx_panel_i8<c, false>(it, sm, wbase, rows, K, x_packed, out, nt, n0, e0, e8p);
                    }
                });
            });
    });
}
#endif

void q4s_project_routes(sycl::queue& q, Q4sDeviceRows rows, int groups, int entries,
                        const float* input, int tokens, float* rotated, float* gate_up, float* hidden,
                        sycl::half* down) {
#if Q4S_HAVE_XMX_SG16 && Q4S_HAVE_GRF
    constexpr int d = 2048, ff = 512;
    const auto* table = get_e8p_table(q);
    static const bool use_i8_xmx = [] {
        const char* e = std::getenv("STRATA_Q4S_I8_XMX");
        return e == nullptr || e[0] != '0';
    }();
    if (use_i8_xmx) {
        launch_fwht128_i8(input, rotated, tokens, d, q);
        launch_q4s_i8_panel_gemm<false>(q, rows.weights, rows.offsets, rows.tokens, groups, entries,
                                        2 * ff, d, rotated, gate_up, table);
        q4s_swiglu_i8(q, rows.weights, rows.experts, entries, ff, gate_up, hidden);
        launch_q4s_i8_panel_gemm<true>(q, rows.weights, rows.offsets, nullptr, groups, entries,
                                       d, ff, hidden, down, table);
        return;
    }
    launch_fwht128<true>(input, rotated, tokens, d, &q);
    launch_q4s_panel_gemm<false, 64, true>(q, rows.weights, rows.offsets, rows.tokens, nullptr,
                                           groups, entries, 2 * ff, d, rotated, gate_up, table);
    q4s_swiglu<true>(q, rows.weights, rows.offsets, rows.experts, groups, entries, 1, ff, gate_up, hidden);
    launch_q4s_panel_gemm<true, 64, true>(q, rows.weights, rows.offsets, nullptr, nullptr,
                                          groups, entries, d, ff, hidden, down, table);
#endif
}
#endif

void q4s_prefill_grouped(const uint8_t* const* grp_ptr_dev,
                         const int32_t* grp_start_dev,
                         const int32_t* ent_tok_dev,
                         const int32_t* ent_dst_dev,
                         int n_groups,
                         int n_entries,
                         int max_group_rows,
                         const float* xr_f32,
                         float* gu_scratch,
                         float* act_scratch,
                         float* out_f32,
                         int64_t n_embd,
                         int64_t n_ff,
                         void* stream,
#ifdef STRATA_Q4_LITE
                         bool force_exact, const int32_t* tiles, int tile_count) {
#else
                         bool force_exact) {
#endif
    if (n_groups <= 0 || n_entries <= 0 || max_group_rows <= 0 || n_embd <= 0 || n_ff <= 0) return;
    sycl::queue& q = *strata::q_of(stream);
    const uint32_t* e8p = get_e8p_table(q);
    const int D = static_cast<int>(n_embd);
    const int I = static_cast<int>(n_ff);
    const int I2 = 2 * I;
    const int max_tiles = (max_group_rows + kPfNT - 1) / kPfNT;
#ifdef STRATA_Q4_LITE
#if defined(STRATA_Q4S_BMG_AOT) && Q4S_HAVE_XMX_SG16 && Q4S_HAVE_GRF
    if (q4s_panels_active() && D == 2048 && I == 512) {
        // The native two-component XMX path starts at four rows per
        // expert. Its group order and FP32 scale boundaries are unchanged.
        if (!force_exact && n_entries / n_groups >= 4) {
            q4s_bmg::prepare_panels<false>(q, grp_ptr_dev, n_groups);
            q4s_bmg::prompt::projection<false>(q, grp_ptr_dev, grp_start_dev, ent_tok_dev, ent_dst_dev,
#ifdef STRATA_Q4_LITE
                                                n_groups, n_entries, xr_f32, gu_scratch, e8p + 512, tiles, tile_count);
#else
                                                n_groups, n_entries, xr_f32, gu_scratch, e8p + 512);
#endif
            q4s_bmg::prompt_activation(q, grp_ptr_dev, grp_start_dev, n_groups, n_entries, gu_scratch, act_scratch);
            q4s_bmg::prompt::projection<true>(q, grp_ptr_dev, grp_start_dev, ent_tok_dev, ent_dst_dev,
#ifdef STRATA_Q4_LITE
                                               n_groups, n_entries, act_scratch, out_f32, e8p + 512, tiles, tile_count);
#else
                                               n_groups, n_entries, act_scratch, out_f32, e8p + 512);
#endif
            return;
        }
        q4s_bmg::prepare_panels<true>(q, grp_ptr_dev, n_groups);
    }
#endif
#endif

    // Stage 1: Gate + Up
    bool gu_done = false;
#if Q4S_HAVE_XMX_SG16
    gu_done = try_q4s_prefill_xmx<false>(q, grp_ptr_dev, grp_start_dev, ent_tok_dev, ent_dst_dev,
                                         n_groups, n_entries, max_tiles, I2, D, xr_f32, gu_scratch, e8p, force_exact);
#else
    (void) force_exact;
#endif
    if (!gu_done) {
        launch_q4s_prefill_scalar<false>(q, grp_ptr_dev, grp_start_dev, ent_tok_dev, ent_dst_dev,
                                         n_groups, max_tiles, I2, D, xr_f32, gu_scratch, e8p);
    }

    q4s_swiglu<false>(q, grp_ptr_dev, grp_start_dev, nullptr, n_groups, n_entries, max_tiles, I,
                      gu_scratch, act_scratch);

    // Stage 3: Down
    bool dn_done = false;
#if Q4S_HAVE_XMX_SG16
    dn_done = try_q4s_prefill_xmx<true>(q, grp_ptr_dev, grp_start_dev, ent_tok_dev, ent_dst_dev,
                                        n_groups, n_entries, max_tiles, D, I, act_scratch, out_f32, e8p, force_exact);
#endif
    if (!dn_done) {
        launch_q4s_prefill_scalar<true>(q, grp_ptr_dev, grp_start_dev, ent_tok_dev, ent_dst_dev,
                                        n_groups, max_tiles, D, I, act_scratch, out_f32, e8p);
    }
}

}  // namespace strata::kernels
