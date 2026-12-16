// src/kernels/cuda/q4s_expert.dp.cpp - SYCL Q4S (.strata Section 4) routed-expert kernels for Intel Arc (Alchemist / Battlemage).
//
// Ported from the proven engine/src/q4lite/sycl/port/sycl/q4_sy_moe.cpp and engine/src/ling32/sycl/ling32_sy.hpp
// primitives onto the main SYCL engine's Q4sBlobHeader + grouped verify/prefill/MTP interfaces.
//
// Exact 0-ULP parity with strata::q4lite::cpu::expert_forward across all 8 S_K codes (1..8) on the SG32 float path
// (both decode/verify and exact prefill), plus Xe2/Xe3 XMX joint_matrix (8x16x16, 256-GRF, 22-bit hi+lo) fast prefill.
#include "strata/kernels/q4s_expert_sycl.hpp"

#include "strata/core/q4s_header.hpp"
#include "strata/kprof.hpp"
#include "strata/sycl_queue.hpp"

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
constexpr int kDecNT = 8;    // entries shared per weight pass in decode/verify (covers max_t <= 8 in one pass)
constexpr int kPfRB = 2;     // rows per SG32 warp in scalar grouped prefill
constexpr int kPfNT = 16;    // entries per tile in grouped prefill (matches XMX TN = 16)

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

inline uint32_t ld16(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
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

template <int CODE>
inline void load_w8(const uint8_t* pl, int idx0, uint32_t& w0, uint32_t& w1) {
    if constexpr (CODE == 8) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(pl + idx0);
        w0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
        w1 = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
    } else if constexpr (CODE == 2 || CODE == 3) {
        const int nb2 = idx0 >> 2;
        const uint32_t c0 = pl[nb2], c1 = pl[nb2 + 1];
        uint32_t a = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        uint32_t b = (c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24);
        if constexpr (CODE == 3) {
            const uint32_t hb = pl[64 + (idx0 >> 3)];
            a |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
            b |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
        }
        w0 = a;
        w1 = b;
    } else {
        const int nb = idx0 >> 1;
        const uint16_t* pn = reinterpret_cast<const uint16_t*>(pl + nb);
        const uint32_t n01 = pn[0], n23 = pn[1];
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
            eff[r] = D * kDiv255.v[blk[2 + g]];
            unpack8<C>(blk, lane, tab, w0[r], w1[r]);
        }
        float q[RB][8];
#pragma unroll
        for (int r = 0; r < RB; ++r)
#pragma unroll
            for (int j = 0; j < 8; ++j) q[r][j] = qval<C>(j < 4 ? w0[r] : w1[r], j & 3);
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
        static const bool grf256 = !std::getenv("STRATA_Q4S_GRF") || std::atoi(std::getenv("STRATA_Q4S_GRF")) != 0;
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
            fill_tab<C>(it, s_tab, e8p);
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
    uint32_t* dev_tab = sycl::malloc_device<uint32_t>(512, q);
    if (!dev_tab) return false;
    q.memcpy(dev_tab, host_tab, sizeof(host_tab)).wait();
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

void q4s_fwht128(const float* x, float* y, int M, int K, void* stream) {
    if (M <= 0 || K <= 0) return;
    sycl::queue& q = *strata::q_of(stream);
    const int nblk = K / 128;
    const int warps = std::min(nblk, 8);
    const int block = warps * 32;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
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
                    yr[off] = v[0];
                    yr[off + 1] = v[1];
                    yr[off + 2] = v[2];
                    yr[off + 3] = v[3];
                }
            });
    });
}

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
                        void* stream) {
    (void) max_entries;
    if (max_groups <= 0 || n_embd <= 0 || n_ff <= 0) return;
    sycl::queue& q = *strata::q_of(stream);
    const uint32_t* e8p = get_e8p_table(q);
    const int D = static_cast<int>(n_embd);
    const int I = static_cast<int>(n_ff);
    const int I2 = 2 * I;
    const int mg = static_cast<int>(max_groups);
    const bool use_grf = strata::intel_gpu_gen(q.get_device()) == strata::IntelGpuGen::Battlemage;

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
                fill_tab<C>(it, s_tab, e8p);
                const int nsb = D >> 8;
                const uint8_t* rp[kDecRB];
#pragma unroll
                for (int r = 0; r < kDecRB; ++r)
                    rp[r] = wbase + static_cast<size_t>(sycl::min(row0 + r, I2 - 1)) * nsb * q4s_sb_bytes(C);
                for (int e0 = start; e0 < end; e0 += kDecNT) {
                    const int cnt = sycl::min(kDecNT, end - e0);
                    const float* ap[kDecNT];
#pragma unroll
                    for (int t = 0; t < kDecNT; ++t) {
                        const int e = (t < cnt) ? (e0 + t) : e0;
                        ap[t] = xr_f32 + static_cast<size_t>(ent_tok[e]) * D;
                    }
                    float acc[kDecRB][kDecNT];
                    row_dot_f32<C, kDecRB, kDecNT>(sg, rp, nsb, ap, cnt, lane, s_tab, acc);
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < kDecRB; ++r)
                            if (row0 + r < I2)
#pragma unroll
                                for (int t = 0; t < kDecNT; ++t)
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
                fill_tab<C>(it, s_tab, e8p);
                const int nsb = I >> 8;
                const uint8_t* rp[kDecRB];
#pragma unroll
                for (int r = 0; r < kDecRB; ++r)
                    rp[r] = wbase + static_cast<size_t>(sycl::min(row0 + r, D - 1)) * nsb * q4s_sb_bytes(C);
                for (int e0 = start; e0 < end; e0 += kDecNT) {
                    const int cnt = sycl::min(kDecNT, end - e0);
                    const float* ap[kDecNT];
                    int dst_row[kDecNT];
#pragma unroll
                    for (int t = 0; t < kDecNT; ++t) {
                        const int e = (t < cnt) ? (e0 + t) : e0;
                        ap[t] = act_scratch + static_cast<size_t>(e) * I;
                        dst_row[t] = ent_dst[e];
                    }
                    float acc[kDecRB][kDecNT];
                    row_dot_f32<C, kDecRB, kDecNT>(sg, rp, nsb, ap, cnt, lane, s_tab, acc);
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < kDecRB; ++r)
                            if (row0 + r < D)
#pragma unroll
                                for (int t = 0; t < kDecNT; ++t)
                                    if (t < cnt) out_f32[static_cast<size_t>(dst_row[t]) * D + row0 + r] = acc[r][t];
                    }
                }
            });
        });
    }
}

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
                         bool force_exact) {
    if (n_groups <= 0 || n_entries <= 0 || max_group_rows <= 0 || n_embd <= 0 || n_ff <= 0) return;
    sycl::queue& q = *strata::q_of(stream);
    const uint32_t* e8p = get_e8p_table(q);
    const int D = static_cast<int>(n_embd);
    const int I = static_cast<int>(n_ff);
    const int I2 = 2 * I;
    const int max_tiles = (max_group_rows + kPfNT - 1) / kPfNT;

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

    // Stage 2: SwiGLU (/ S_xd) + FWHT-128 across all tiles (parallel over (group, tile_entry))
    {
        const int nblk = I / 128;
        const int warps = std::min(nblk, 8);
        const int block = warps * 32;
        const size_t total_wgs = static_cast<size_t>(n_groups) * static_cast<size_t>(max_tiles);
        strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(total_wgs * block, static_cast<size_t>(block)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    const int bid = static_cast<int>(it.get_group(0));
                    const int tile = bid % max_tiles;
                    const int g = bid / max_tiles;
                    const int g_start = grp_start_dev[g];
                    const int g_end = grp_start_dev[g + 1];
                    const int e0 = g_start + tile * kPfNT;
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
                            dst[base] = v[0];
                            dst[base + 1] = v[1];
                            dst[base + 2] = v[2];
                            dst[base + 3] = v[3];
                        }
                    }
                });
        });
    }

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
