// src/q4lite/sycl/q4_sy_moe.cpp - SYCL routed-expert kernels for Qwen4-35B-A3B (codes 1..8 incl. S1.5 & S2_E8P),
// with SG32 decode (exact float & Q8_1 dp4a) and Xe2 XMX joint_matrix (8x16x16, 256-GRF, 22-bit hi+lo) grouped prefill.
#include "../q4_moe.hpp"
#include "sycl/ling32_sy.hpp"

#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define Q4_HAVE_GRF 1
#else
#define Q4_HAVE_GRF 0
#endif

#if __has_include(<sycl/ext/oneapi/matrix/matrix.hpp>)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#define Q4_HAVE_JM 1
#else
#define Q4_HAVE_JM 0
#endif

#if Q4_HAVE_JM && defined(__SYCL_DEVICE_ONLY__)
#if (defined(__SYCL_TARGET_INTEL_GPU_BMG_G21__) && __SYCL_TARGET_INTEL_GPU_BMG_G21__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_BMG_G31__) && __SYCL_TARGET_INTEL_GPU_BMG_G31__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_LNL_M__) && __SYCL_TARGET_INTEL_GPU_LNL_M__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_PTL_H__) && __SYCL_TARGET_INTEL_GPU_PTL_H__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_PTL_U__) && __SYCL_TARGET_INTEL_GPU_PTL_U__ == 1) || \
    (defined(__SYCL_TARGET_INTEL_GPU_PVC__) && __SYCL_TARGET_INTEL_GPU_PVC__ == 1)
#define Q4_PASS_JM16 1
#endif
#endif
#ifndef Q4_PASS_JM16
#define Q4_PASS_JM16 0
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace strata::ling32::gpu {
extern int g_tc_min_n;
int moe_is_xe2(cudaStream_t s);
}  // namespace strata::ling32::gpu

namespace strata::q4lite::gpu {

namespace sy = strata::ling32::gpu::sy;

namespace {

constexpr int kRB = 4;       // rows per warp in per-pair decode kernels
constexpr int kGRB = 2;      // rows per warp in scalar grouped kernels
constexpr int kGNT = 16;     // pairs per tile in GroupWork (matches XMX TN = 16)

inline uint32_t ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
inline uint32_t swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// Device-safe Cephes expf matching q4_codec.hpp bit-for-bit using sycl::fma / sycl::floor
inline float q4_sy_expf(float x) {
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
inline float q4_sy_silu(float x) { return x / (1.0f + q4_sy_expf(-x)); }
inline float q4_sy_swiglu(float g, float u, float lim, int post_silu) {
    if (lim > 0.0f) {
        const float gg = post_silu ? sycl::fmin(q4_sy_silu(g), lim) : q4_sy_silu(sycl::fmin(g, lim));
        return gg * sycl::fmax(-lim, sycl::fmin(u, lim));
    }
    return q4_sy_silu(g) * u;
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
inline void fill_tab(const sy::Blk& b, uint32_t* s_tab, const uint32_t* e8p) {
    const int tid = b.tid(), nt = b.bdim();
    if constexpr (C == 7) {
        for (int i = tid; i < 512; i += nt) s_tab[i] = e8p[i];
        b.sync();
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
        b.sync();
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
        uint32_t w[2];
        sy::load_w8<C>(blk + 6, 8 * lane, w);
        w0 = w[0];
        w1 = w[1];
    }
}

template <int C>
inline float qval(uint32_t w, int j) {
    const uint32_t byte = (w >> (8 * j)) & 0xFFu;
    if constexpr (code_signed(C)) return static_cast<float>(static_cast<int8_t>(byte));
    else return static_cast<float>(byte) - sk_half(C);
}

template <int C, bool Q8, int RB, int NT>
inline void row_dot_q4(const sy::Blk& b, const uint8_t* const (&rowp)[RB], int nsb, const void* const (&act)[NT], int ntok, int lane, const uint32_t* tab, float (&acc)[RB][NT]) {
    constexpr int SB = sb_bytes(C);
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
            const float D = sy::h2f(static_cast<uint16_t>(ld16(blk)));
            eff[r] = D * sy::kDiv255.v[blk[2 + g]];
            unpack8<C>(blk, lane, tab, w0[r], w1[r]);
        }
        if constexpr (!Q8) {
            float q[RB][8];
#pragma unroll
            for (int r = 0; r < RB; ++r)
#pragma unroll
                for (int j = 0; j < 8; ++j) q[r][j] = qval<C>(j < 4 ? w0[r] : w1[r], j & 3);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const sycl::float4* xp = reinterpret_cast<const sycl::float4*>(static_cast<const float*>(act[t]) + sb * 256 + idx0);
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
        } else {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const Q8Blk& xb = static_cast<const Q8Blk*>(act[t])[sb * 4 + g];
                    int x0, x1;
                    std::memcpy(&x0, xb.qs + (lane & 7) * 8, 4);
                    std::memcpy(&x1, xb.qs + (lane & 7) * 8 + 4, 4);
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        int isum = sy::dp4a(static_cast<int>(w0[r]), x0, 0);
                        isum = sy::dp4a(static_cast<int>(w1[r]), x1, isum);
                        if constexpr (code_signed(C)) {
                            acc[r][t] = sycl::fma(eff[r] * xb.d, static_cast<float>(isum), acc[r][t]);
                        } else {
                            const float tt = sycl::fma(xb.d, static_cast<float>(isum), -((sk_half(C) * 0.125f) * xb.s));
                            acc[r][t] = sycl::fma(eff[r], tt, acc[r][t]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < ntok) acc[r][t] = sy::warp_sum_xor(b, acc[r][t]);
}

// Launch with optional 256-GRF on Xe2 (reduces spill in multi-row/token inner loops)
template <class F>
inline void launch_sg32_grf(cudaStream_t s, int grid, int block, size_t smem, bool use_grf256, F f) {
    auto& q = strata::sy::queue_of(s);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem ? smem : 1), h);
#if Q4_HAVE_GRF
        if (use_grf256) {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(grid) * block, static_cast<size_t>(block)),
                           sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                               f(sy::Blk{it}, lm.get_multi_ptr<sycl::access::decorated::no>().get());
                           });
            return;
        }
#else
        (void)use_grf256;
#endif
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(grid) * block, static_cast<size_t>(block)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           f(sy::Blk{it}, lm.get_multi_ptr<sycl::access::decorated::no>().get());
                       });
    });
}

template <bool DN, bool Q8>
void launch_k_gemv(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int P, int top_k, int rows, int K, int I,
                   const void* act, float* out, const uint8_t* const* slab_ptrs, const uint32_t* e8p, cudaStream_t s) {
    if (P <= 0) return;
    const int gx = (rows + 4 * kRB - 1) / (4 * kRB);
    static const bool grf = (!std::getenv("Q4_DEC_GRF") || std::atoi(std::getenv("Q4_DEC_GRF")) != 0);
    const bool use_grf = grf && strata::ling32::gpu::moe_is_xe2(s) != 0;
    launch_sg32_grf(s, gx * P, 128, 512 * sizeof(uint32_t), use_grf, [=](sy::Blk b, char* smem) {
        uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem);
        const int bx = b.bid() % gx, p = b.bid() / gx;
        const int lane = b.lane(), warp = b.warp();
        const int e = layer_base + idx[p];
        const ExpertDesc d = desc[e];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : sec4 + d.off;
        if (!slab) return;
        const int code = DN ? d.dn_code : d.gu_code;
        const size_t a_off = DN ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
        const void* a = Q8 ? static_cast<const void*>(static_cast<const Q8Blk*>(act) + a_off * (K >> 6))
                           : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
        const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
        const int row0 = (bx * 4 + warp) * kRB;
        dispatch_code(code, [&](auto cc) {
            constexpr int C = decltype(cc)::value;
            fill_tab<C>(b, s_tab, e8p);
            const int nsb = K >> 8;
            const uint8_t* rp[kRB];
#pragma unroll
            for (int r = 0; r < kRB; ++r) rp[r] = wbase + static_cast<size_t>(sycl::min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
            float acc[kRB][1];
            const void* ap[1] = {a};
            row_dot_q4<C, Q8, kRB, 1>(b, rp, nsb, ap, 1, lane, s_tab, acc);
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < kRB; ++r)
                    if (row0 + r < rows) out[static_cast<size_t>(p) * rows + row0 + r] = acc[r][0];
            }
        });
    });
}

// ================================================================================================ Xe2 XMX grouped expert GEMM (codes 1..8 incl. S1.5 & S2_E8P)
constexpr int kXmxBmr = 128;              // weight rows per work-group
constexpr int kXmxWg = 128;               // 8 sub-groups of 16
constexpr int kXmxLdb = kXmxBmr * 2 + 8;  // bank-conflict-free VNNI-2 row stride in halves
constexpr int kXmxXld = 72;               // activation row stride in halves
constexpr int kXmxTn = 16;                // pairs per tile == kGNT

struct XmxSmem {
    uint16_t* sB;     // [32][kXmxLdb] halves (VNNI-2 packed weights)
    uint16_t* sXh;    // [16][kXmxXld] halves (hi activation)
    uint16_t* sXl;    // [16][kXmxXld] halves (lo activation)
    float* sC;        // aliases sB
    float* sIsc;      // [16]
    float* sEff;      // [128]
    int* sPairs;      // [16]
    uint32_t* sTab;   // [512] (2 KiB LUT for S1.5 / S2_E8P)
    static constexpr size_t bytes() {
        return size_t(32) * kXmxLdb * 2 + size_t(2) * kXmxTn * kXmxXld * 2 + kXmxTn * 4 + kXmxBmr * 4 + kXmxTn * 4 + 512 * 4 + 64;
    }
    explicit XmxSmem(char* p) {
        sB = reinterpret_cast<uint16_t*>(p); p += size_t(32) * kXmxLdb * 2;
        sXh = reinterpret_cast<uint16_t*>(p); p += size_t(kXmxTn) * kXmxXld * 2;
        sXl = reinterpret_cast<uint16_t*>(p); p += size_t(kXmxTn) * kXmxXld * 2;
        sC = reinterpret_cast<float*>(sB);
        sIsc = reinterpret_cast<float*>(p); p += kXmxTn * 4;
        sEff = reinterpret_cast<float*>(p); p += kXmxBmr * 4;
        sPairs = reinterpret_cast<int*>(p); p += kXmxTn * 4;
        p = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + 15) & ~uintptr_t(15));
        sTab = reinterpret_cast<uint32_t*>(p);
    }
};

inline uint32_t pack_h2_u16(uint16_t lo, uint16_t hi) { return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16); }

// Convert 8 unpacked weight bytes (w0 = bytes 0..3, w1 = bytes 4..7) into 4 packed half2 words in wq[0..3] (exact in fp16)
template <int C>
inline void bytes8_to_h2x4(uint32_t w0, uint32_t w1, uint32_t wq[4]) {
    using h2 = sycl::vec<sycl::half, 2>;
    constexpr bool kSigned = code_signed(C);
    constexpr float kBase = kSigned ? 1152.0f : 512.0f + sk_half(C);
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

template <int C, bool DN>
inline void xmx_phase_a(const sy::Blk& b, XmxSmem& sm, const uint8_t* wbase, int rows, int nsb, int row0, int sb, int g,
                        const float* x, int K, int nt, int top_k, bool one_pass) {
    constexpr int SBB = sb_bytes(C);
    const int tid = b.tid();
    const int r = tid;   // kXmxWg == kXmxBmr == 128: one thread per weight row
    const int grow = row0 + r < rows ? row0 + r : row0;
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
    const float Dh = sy::h2f(static_cast<uint16_t>(ld16(rowg)));
    sm.sEff[r] = (row0 + r < rows) ? Dh * sy::kDiv255.v[rowg[2 + g]] : 0.0f;

    // 128 threads = 16 pairs x 8 threads
    const int kk8 = (tid & 7) * 8;
    const int pr = tid >> 3;
    const bool x_ok = pr < nt;
    const size_t xrow = static_cast<size_t>(DN ? sm.sPairs[pr] : sm.sPairs[pr] / top_k);
    const float* xp = x + xrow * K + (sb * 4 + g) * 64 + kk8;
    float v[8], am = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = x_ok ? xp[i] : 0.0f;
        am = sycl::fmax(am, sycl::fabs(v[i]));
    }
    auto sg = b.it.get_sub_group();
    for (int m = 4; m >= 1; m >>= 1) am = sycl::fmax(am, sycl::permute_group_by_xor(sg, am, static_cast<unsigned>(m)));
    int e = static_cast<int>((sycl::bit_cast<uint32_t>(am) >> 23) & 255u) - 127;
    e = sycl::max(e, -100);
    const float sc = sycl::bit_cast<float>(static_cast<uint32_t>(127 + 10 - e) << 23);
    const float isc = sycl::bit_cast<float>(static_cast<uint32_t>(127 + e - 10) << 23);
    if ((tid & 7) == 0) sm.sIsc[pr] = isc;
    uint16_t hi[8], lo[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float sv = v[i] * sc;
        hi[i] = sy::f2h(sv);
        if (!one_pass) lo[i] = sy::f2h(sv - sy::h2f(hi[i]));
    }
    uint32_t* xh32 = reinterpret_cast<uint32_t*>(sm.sXh) + (pr * kXmxXld + kk8) / 2;
    uint32_t* xl32 = reinterpret_cast<uint32_t*>(sm.sXl) + (pr * kXmxXld + kk8) / 2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xh32[i] = pack_h2_u16(hi[2 * i], hi[2 * i + 1]);
        if (!one_pass) xl32[i] = pack_h2_u16(lo[2 * i], lo[2 * i + 1]);
    }
}

template <int C, bool DN>
inline void xmx_tile_body(const sy::Blk& b, XmxSmem& sm, const uint8_t* wbase, int rows, int K, const float* x, float* out,
                          const int* pairs, int nt, int top_k, int row0, const uint32_t* e8p, bool one_pass) {
    constexpr int JN = 16;
    fill_tab<C>(b, sm.sTab, e8p);
    const int tid = b.tid(), nsb = K >> 8;
    const int sgi = tid / JN, lane = tid % JN;
    if (tid < kXmxTn) sm.sPairs[tid] = tid < nt ? pairs[tid] : pairs[0];
    b.sync();
    const int rbase = sgi * JN;
    float* sCs = sm.sC + sgi * kXmxTn * JN;
#if Q4_PASS_JM16
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    auto sg = b.it.get_sub_group();
    auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sm.sB));
    auto pH = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sm.sXh));
    auto pL = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sm.sXl));
    auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sCs);
    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, JN> t0, t1, c0, c1;
    jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
    jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, JN, jm::layout::ext_intel_packed> bm;
    jm::joint_matrix_fill(sg, t0, 0.0f);
    jm::joint_matrix_fill(sg, t1, 0.0f);
    for (int sb = 0; sb < nsb; ++sb) {
        for (int g = 0; g < 4; ++g) {
            xmx_phase_a<C, DN>(b, sm, wbase, rows, nsb, row0, sb, g, x, K, nt, top_k, one_pass);
            b.sync();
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
            b.sync();
        }
    }
    jm::joint_matrix_store(sg, t0, pC, JN, jm::layout::row_major);
    jm::joint_matrix_store(sg, t1, pC + 8 * JN, JN, jm::layout::row_major);
    sycl::group_barrier(sg);
    const int row = row0 + rbase + lane;
    if (row < rows) {
        for (int m = 0; m < kXmxTn; ++m)
            if (m < nt) out[static_cast<size_t>(sm.sPairs[m]) * rows + row] = sCs[m * JN + lane];
    }
#else
    float tot[kXmxTn];
    for (int m = 0; m < kXmxTn; ++m) tot[m] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        for (int g = 0; g < 4; ++g) {
            xmx_phase_a<C, DN>(b, sm, wbase, rows, nsb, row0, sb, g, x, K, nt, top_k, false);
            b.sync();
            float cg[kXmxTn];
            for (int m = 0; m < kXmxTn; ++m) cg[m] = 0.0f;
            for (int k = 0; k < 64; ++k) {
                const float w = sy::h2f(sm.sB[(k >> 1) * kXmxLdb + (rbase + lane) * 2 + (k & 1)]);
                for (int m = 0; m < kXmxTn; ++m) cg[m] += w * sy::h2f(sm.sXh[m * kXmxXld + k]) + w * sy::h2f(sm.sXl[m * kXmxXld + k]);
            }
            const float eff = sm.sEff[rbase + lane];
            for (int m = 0; m < kXmxTn; ++m) tot[m] += (eff * sm.sIsc[m]) * cg[m];
            b.sync();
        }
    }
    const int row = row0 + rbase + lane;
    if (row < rows) {
        for (int m = 0; m < kXmxTn; ++m)
            if (m < nt) out[static_cast<size_t>(sm.sPairs[m]) * rows + row] = tot[m];
    }
    (void)sCs;
#endif
}

template <bool DN>
bool try_q4_grouped_xmx(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                        int P, int top_k, int rows, int K, int I, const float* x, float* out, const uint32_t* e8p, cudaStream_t s) {
    static const int xmx_on = std::getenv("Q4_MOE_XMX") ? std::atoi(std::getenv("Q4_MOE_XMX")) : 1;
    static const int min_avg = std::getenv("Q4_MOE_XMX_MIN") ? std::atoi(std::getenv("Q4_MOE_XMX_MIN")) : 4;
    static const int moe_1p = std::getenv("STRATA_Q4_MOE_1PASS") ? std::atoi(std::getenv("STRATA_Q4_MOE_1PASS")) : 1;
    if (!xmx_on || (K & 255) != 0 || strata::ling32::gpu::moe_is_xe2(s) == 0) return false;
    if (P / std::max(1, w.n_exp) < min_avg && !std::getenv("Q4_MOE_XMX")) return false;
    const bool one_pass = (moe_1p != 0) && (P >= 256);

    const int gx = (rows + kXmxBmr - 1) / kXmxBmr;
    const int max_tiles = std::min(w.max_tiles, P / kGNT + w.n_exp + 1);
    const int *perm = w.perm, *tile_e = w.tile_e, *tile_j = w.tile_j, *exp_start = w.exp_start, *exp_cnt = w.exp_cnt, *ntiles = w.ntiles;
    auto& q = strata::sy::queue_of(s);
    const size_t smem = XmxSmem::bytes();
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem), h);
        auto body = [=](sycl::nd_item<1> it) {
            const sy::Blk b{it};
            const int bx = b.bid() % gx, tile = b.bid() / gx;
            if (tile >= ntiles[0]) return;
            const int e = tile_e[tile], j = tile_j[tile];
            const int e_glob = layer_base + e;
            const ExpertDesc d = desc[e_glob];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : sec4 + d.off;
            if (!slab) return;
            const int first = exp_start[e] + j * kXmxTn;
            const int nt = sycl::min(kXmxTn, exp_cnt[e] - j * kXmxTn);
            const int code = DN ? d.dn_code : d.gu_code;
            const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
            XmxSmem sm(lm.get_multi_ptr<sycl::access::decorated::no>().get());
            const int row0 = bx * kXmxBmr;
            dispatch_code(code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                xmx_tile_body<C, DN>(b, sm, wbase, rows, K, x, out, perm + first, nt, top_k, row0, e8p, one_pass);
            });
        };
        const size_t total = static_cast<size_t>(gx) * max_tiles * kXmxWg;
#if Q4_HAVE_GRF
        static const bool grf256 = !std::getenv("Q4_MOE_GRF") || std::atoi(std::getenv("Q4_MOE_GRF")) != 0;
        if (grf256) {
            h.parallel_for(sycl::nd_range<1>(total, kXmxWg),
                           sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { body(it); });
            return;
        }
#endif
        h.parallel_for(sycl::nd_range<1>(total, kXmxWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { body(it); });
    });
    return true;
}

template <bool DN>
void launch_k_grouped_scalar(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs,
                             int P, int top_k, int rows, int K, int I, const float* act, float* out, const uint32_t* e8p, cudaStream_t s) {
    const int max_tiles = std::min(w.max_tiles, P / kGNT + w.n_exp + 1);
    const int gx = (rows + 4 * kGRB - 1) / (4 * kGRB);
    const int *perm = w.perm, *tile_e = w.tile_e, *tile_j = w.tile_j, *exp_start = w.exp_start, *exp_cnt = w.exp_cnt, *ntiles = w.ntiles;
    const bool use_grf = strata::ling32::gpu::moe_is_xe2(s) != 0;
    launch_sg32_grf(s, gx * max_tiles, 128, 512 * sizeof(uint32_t), use_grf, [=](sy::Blk b, char* smem) {
        uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem);
        const int bx = b.bid() % gx, tile = b.bid() / gx;
        if (tile >= ntiles[0]) return;
        const int e = tile_e[tile], j = tile_j[tile];
        const int e_glob = layer_base + e;
        const ExpertDesc d = desc[e_glob];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : sec4 + d.off;
        if (!slab) return;
        const int start = exp_start[e] + j * kGNT;
        const int cnt = sycl::min(kGNT, exp_cnt[e] - j * kGNT);
        const int lane = b.lane(), warp = b.warp();
        const void* ap[kGNT];
        int pp[kGNT];
#pragma unroll
        for (int t = 0; t < kGNT; ++t) {
            pp[t] = t < cnt ? perm[start + t] : perm[start];
            ap[t] = act + static_cast<size_t>(DN ? pp[t] : pp[t] / top_k) * K;
        }
        const int code = DN ? d.dn_code : d.gu_code;
        const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
        const int row0 = (bx * 4 + warp) * kGRB;
        dispatch_code(code, [&](auto cc) {
            constexpr int C = decltype(cc)::value;
            fill_tab<C>(b, s_tab, e8p);
            const int nsb = K >> 8;
            const uint8_t* rp[kGRB];
#pragma unroll
            for (int r = 0; r < kGRB; ++r) rp[r] = wbase + static_cast<size_t>(sycl::min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
            float acc[kGRB][kGNT];
            row_dot_q4<C, false, kGRB, kGNT>(b, rp, nsb, ap, cnt, lane, s_tab, acc);
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < kGRB; ++r)
                    if (row0 + r < rows)
#pragma unroll
                        for (int t = 0; t < kGNT; ++t)
                            if (t < cnt) out[static_cast<size_t>(pp[t]) * rows + row0 + r] = acc[r][t];
            }
        });
    });
}

// ---------------------------------------------------------------------------------------------- host E8P table per device
std::mutex g_mu;
const uint32_t* g_e8p_dev[64] = {};

const uint32_t* e8p_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t* p = g_e8p_dev[dev & 63];
    if (!p) {
        moe_init(dev);
        p = g_e8p_dev[dev & 63];
    }
    return p;
}

}  // namespace

bool moe_set_e8p_table(const uint8_t* host_2048) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    uint32_t* p = const_cast<uint32_t*>(g_e8p_dev[dev & 63]);
    if (!p) {
        void* q = nullptr;
        if (cudaMalloc(&q, 2048) != cudaSuccess) return false;
        p = static_cast<uint32_t*>(q);
        g_e8p_dev[dev & 63] = p;
    }
    return cudaMemcpy(p, host_2048, 2048, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool moe_init(int device) {
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    if (device >= 0 && device != cur && cudaSetDevice(device) != cudaSuccess) return false;
    // Enable Xe2 XMX systolic trunk GEMM for prefill chunks (N >= 16) by default unless overridden
    if (strata::ling32::gpu::g_tc_min_n == 0) {
        const char* ev = std::getenv("Q4_TRUNK_XMX_MIN");
        strata::ling32::gpu::g_tc_min_n = ev ? std::atoi(ev) : 16;
    }
    uint8_t tab[2048];
    build_e8p_codebook(tab);
    bool ok = false;
    int dev = 0;
    cudaGetDevice(&dev);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        ok = g_e8p_dev[dev & 63] != nullptr;
    }
    if (!ok) ok = moe_set_e8p_table(tab);
    if (device >= 0 && device != cur) cudaSetDevice(cur);
    return ok;
}

void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) {
    strata::ling32::gpu::fwht128(x, y, M, K, s);
}

void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) {
    strata::ling32::gpu::quant_q8(x, out, M, K, fwht, s);
}

void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void)E;
    if (act_q8) launch_k_gemv<false, true>(sec4, desc, layer_base, idx, N * top_k, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev(), s);
    else launch_k_gemv<false, false>(sec4, desc, layer_base, idx, N * top_k, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev(), s);
}

void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs) {
    const int P = N * top_k;
    if (P <= 0) return;
    const int block = (I / 128) * 32;
    const int ps = post_silu ? 1 : 0;
    if (out_q8) {
        sy::launch(s, P, block, 0, [=](sy::Blk b, char*) {
            const int p = b.bid(), lane = b.lane(), blk = b.warp();
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + desc[layer_base + idx[p]].off;
            if (!slab) return;
            const uint16_t* sxd = reinterpret_cast<const uint16_t*>(slab);
            const float* g = gu + static_cast<size_t>(p) * 2 * I;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = blk * 128 + lane * 4 + i;
                v[i] = q4_sy_swiglu(g[e], g[I + e], lim, ps) / sy::h2f(sxd[e]);
            }
            sy::fwht128_warp(b, v);
            sy::q8_store_warp(b, v, static_cast<Q8Blk*>(out) + (static_cast<size_t>(p) * (I / 64) + blk * 2));
        });
    } else {
        sy::launch(s, P, block, 0, [=](sy::Blk b, char*) {
            const int p = b.bid(), lane = b.lane(), blk = b.warp();
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + desc[layer_base + idx[p]].off;
            if (!slab) return;
            const uint16_t* sxd = reinterpret_cast<const uint16_t*>(slab);
            const float* g = gu + static_cast<size_t>(p) * 2 * I;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = blk * 128 + lane * 4 + i;
                v[i] = q4_sy_swiglu(g[e], g[I + e], lim, ps) / sy::h2f(sxd[e]);
            }
            sy::fwht128_warp(b, v);
            float* dst = static_cast<float*>(out) + static_cast<size_t>(p) * I + blk * 128 + lane * 4;
            dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
        });
    }
}

void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void)E;
    if (act_q8) launch_k_gemv<true, true>(sec4, desc, layer_base, idx, N * top_k, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev(), s);
    else launch_k_gemv<true, false>(sec4, desc, layer_base, idx, N * top_k, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev(), s);
}

// Persistent cross-WG spin-wait is unsafe on Level Zero without cooperative launch guarantees; use non-blocking moe_gu + moe_act + moe_dn.
bool moe_experts_fused_ok(int, int, int) { return false; }
void moe_experts_fused(const uint8_t*, const ExpertDesc*, int, const int*, int, int, int, const float*, float, bool, float*, float*, int*, const uint8_t* const*, cudaStream_t) {
    std::fprintf(stderr, "q4lite (SYCL): moe_experts_fused is disabled on Level Zero\n");
    std::abort();
}

bool grouped_alloc(GroupWork& w, int max_pairs, int n_exp) {
    grouped_free(w);
    w.max_pairs = max_pairs;
    w.n_exp = n_exp;
    w.max_tiles = max_pairs / kGNT + n_exp + 1;
    bool ok = true;
    ok = ok && cudaMalloc(&w.perm, sizeof(int) * max_pairs) == cudaSuccess;
    ok = ok && cudaMalloc(&w.tile_e, sizeof(int) * w.max_tiles) == cudaSuccess;
    ok = ok && cudaMalloc(&w.tile_j, sizeof(int) * w.max_tiles) == cudaSuccess;
    ok = ok && cudaMalloc(&w.exp_start, sizeof(int) * n_exp) == cudaSuccess;
    ok = ok && cudaMalloc(&w.exp_cnt, sizeof(int) * n_exp) == cudaSuccess;
    ok = ok && cudaMalloc(&w.ntiles, sizeof(int)) == cudaSuccess;
    if (!ok) grouped_free(w);
    return ok;
}

void grouped_free(GroupWork& w) {
    cudaFree(w.perm); cudaFree(w.tile_e); cudaFree(w.tile_j); cudaFree(w.exp_start); cudaFree(w.exp_cnt); cudaFree(w.ntiles);
    w = GroupWork{};
}

void grouped_route(const GroupWork& w, const int* idx, int P, cudaStream_t s) {
    const int E = w.n_exp;
    int *perm = w.perm, *tile_e = w.tile_e, *tile_j = w.tile_j, *exp_start = w.exp_start, *exp_cnt = w.exp_cnt, *ntiles = w.ntiles;
    sy::launch(s, 1, 256, sizeof(int) * 2 * E, [=](sy::Blk b, char* smem) {
        int* sm = reinterpret_cast<int*>(smem);
        int* cnt = sm;
        int* cur = sm + E;
        for (int e = b.tid(); e < 2 * E; e += b.bdim()) sm[e] = 0;
        b.sync();
        for (int p = b.tid(); p < P; p += b.bdim()) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(cnt[idx[p]]).fetch_add(1);
        }
        b.sync();
        if (b.tid() == 0) {
            int run = 0, nt = 0;
            for (int e = 0; e < E; ++e) {
                exp_start[e] = run;
                exp_cnt[e] = cnt[e];
                run += cnt[e];
                for (int j = 0; j * kGNT < cnt[e]; ++j) {
                    tile_e[nt] = e;
                    tile_j[nt] = j;
                    ++nt;
                }
            }
            ntiles[0] = nt;
        }
        b.sync();
        for (int p = b.tid(); p < P; p += b.bdim()) {
            const int e = idx[p];
            const int pos = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(cur[e]).fetch_add(1);
            perm[exp_start[e] + pos] = p;
        }
    });
}

void grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu,
                cudaStream_t s) {
    if (try_q4_grouped_xmx<false>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, I, x, gu, e8p_dev(), s)) return;
    launch_k_grouped_scalar<false>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, I, x, gu, e8p_dev(), s);
}

void grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye,
                cudaStream_t s) {
    if (try_q4_grouped_xmx<true>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, I, act, ye, e8p_dev(), s)) return;
    launch_k_grouped_scalar<true>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, I, act, ye, e8p_dev(), s);
}

namespace debug {

void decode_sb(int code, const uint8_t* blocks, int n_sb, float* out, cudaStream_t s) {
    if (n_sb <= 0) return;
    const uint32_t* e8p = e8p_dev();
    sy::launch(s, n_sb, 32, 512 * sizeof(uint32_t), [=](sy::Blk b, char* smem) {
        uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem);
        const int lane = b.tid();
        dispatch_code(code, [&](auto cc) {
            constexpr int C = decltype(cc)::value;
            fill_tab<C>(b, s_tab, e8p);
            const uint8_t* blk = blocks + static_cast<size_t>(b.bid()) * sb_bytes(C);
            const float D = sy::h2f(static_cast<uint16_t>(ld16(blk)));
            const float eff = D * sy::kDiv255.v[blk[2 + (lane >> 3)]];
            uint32_t w0, w1;
            unpack8<C>(blk, lane, s_tab, w0, w1);
#pragma unroll
            for (int j = 0; j < 8; ++j) out[static_cast<size_t>(b.bid()) * 256 + lane * 8 + j] = qval<C>(j < 4 ? w0 : w1, j & 3) * eff;
        });
    });
}

void dot_rows(int code, const uint8_t* W, int rows, int K, const float* x, const Q8Blk* q8, float* out, cudaStream_t s) {
    if (rows <= 0) return;
    const int grid = (rows + 3) / 4;
    const uint32_t* e8p = e8p_dev();
    if (q8) {
        sy::launch(s, grid, 128, 512 * sizeof(uint32_t), [=](sy::Blk b, char* smem) {
            uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem);
            const int lane = b.lane(), row = b.bid() * 4 + b.warp();
            dispatch_code(code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                fill_tab<C>(b, s_tab, e8p);
                const int nsb = K >> 8;
                const uint8_t* rp[1] = {W + static_cast<size_t>(sycl::min(row, rows - 1)) * nsb * sb_bytes(C)};
                float acc[1][1];
                const void* ap[1] = {q8};
                row_dot_q4<C, true, 1, 1>(b, rp, nsb, ap, 1, lane, s_tab, acc);
                if (lane == 0 && row < rows) out[row] = acc[0][0];
            });
        });
    } else {
        sy::launch(s, grid, 128, 512 * sizeof(uint32_t), [=](sy::Blk b, char* smem) {
            uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem);
            const int lane = b.lane(), row = b.bid() * 4 + b.warp();
            dispatch_code(code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                fill_tab<C>(b, s_tab, e8p);
                const int nsb = K >> 8;
                const uint8_t* rp[1] = {W + static_cast<size_t>(sycl::min(row, rows - 1)) * nsb * sb_bytes(C)};
                float acc[1][1];
                const void* ap[1] = {x};
                row_dot_q4<C, false, 1, 1>(b, rp, nsb, ap, 1, lane, s_tab, acc);
                if (lane == 0 && row < rows) out[row] = acc[0][0];
            });
        });
    }
}

}  // namespace debug

}  // namespace strata::q4lite::gpu
