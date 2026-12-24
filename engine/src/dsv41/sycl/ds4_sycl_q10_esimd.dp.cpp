// engine/src/dsv41/sycl/ds4_sycl_q10_esimd.dp.cpp
// Cleanroom Intel Xe2 Battlemage (bmg-g31 / bmg-g21) ESIMD XMX DPAS (s2 x s8) Q1_0 kernels for strata-dsv41.
// Ported from Strata-Kernel-Lab xe2_q10_decode_gemv (0 B GRF spill, cos_sim = 1.000000 on Arc Pro B70).
// Operates directly on raw GGUF Q1_0 weight bytes (18 B / 128 weights) and Q8_0 activations (int8_t xq + float xd)
// with zero weight repacking, zero scratch buffers, and zero extra launches.
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include "ds4_sycl_q10_esimd.hpp"
#include "ds4_sycl_rt.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define DS4_Q10_GRF_PROP 1
#else
#define DS4_Q10_GRF_PROP 0
#endif

#include <cstdint>
#include <cstdlib>
#include <utility>

namespace strata::ds4::sycl_q10 {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;

#define Q10_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION
#define Q10_LAMBDA SYCL_ESIMD_FUNCTION

constexpr int kBlockW = 128;
constexpr int kBlockB = 18;

bool q10_esimd_enabled(int dev) {
    static const bool env_on = [] {
        const char* v = std::getenv("DS4_SYCL_NO_Q10_ESIMD");
        return v == nullptr || v[0] == '0';
    }();
    return env_on && sycl_rt::device_info(dev).is_xe2_plus;
}

template <class F, int... I>
Q10_FN void urange_(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F>
Q10_FN void urange(F&& f) {
    urange_(f, std::make_integer_sequence<int, N>{});
}

Q10_FN uint16_t ld_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

template <class T, int N>
Q10_FN es::simd<T, N> ld_weight(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::streaming>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<4>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N>
Q10_FN es::simd<T, N> ld_act(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<4>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <int R>
Q10_FN es::simd<int, 16 * R> dpas_s2(es::simd<uint32_t, 32> w, es::simd<int8_t, 32 * R> a) {
    return es::xmx::dpas<8, R, int, uint32_t, int8_t,
                         es::xmx::dpas_argument_type::s2,
                         es::xmx::dpas_argument_type::s8>(w, a);
}

// Subnormal-preserving fp16 -> f32 conversion (matches xe2_q10_decode.hpp bit-for-bit).
Q10_FN es::simd<float, 32> scales_f32(es::simd<uint16_t, 32> d16) {
    es::simd<uint32_t, 32> h = d16;
    es::simd<uint32_t, 32> m = h & 0x7FFFu;
    es::simd<uint32_t, 32> sub = m | 0x3F000000u;
    es::simd<float, 32> fs = es::simd<float, 32>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, 32> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, 32>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits = bits | ((h & 0x8000u) << 16);
    return es::simd<float, 32>(bits.template bit_cast_view<float>());
}

Q10_FN es::simd<float, 16> swiglu_clamped_v16(es::simd<float, 16> g, es::simd<float, 16> u, float lim) {
    if (lim > 0.0f) {
        g = es::min<float>(g, es::simd<float, 16>(lim));
        u = es::min<float>(es::max<float>(u, es::simd<float, 16>(-lim)), es::simd<float, 16>(lim));
    }
    return (g / (1.0f + es::exp(-g))) * u;
}

// 16 rows x 256 weights x R tokens accumulate using Xe2 hardware s2 x s8 DPAS.
// Activations are read from standard contiguous Q8_0 (int8_t xq[K], float xd[K/32])
// and deinterleaved to even/odd 16+16 in registers with zero extra memory traffic.
template <int R>
Q10_FN void mac_tile_q8(es::simd<float, 16 * R>& acc,
                        es::simd<float, 32> dw,
                        es::simd<uint32_t, 128> bits,
                        const es::simd<uint64_t, R> xq_ptrs,
                        const es::simd<uint64_t, R> xd_ptrs,
                        int pair, bool second_valid) {
    if constexpr (R <= 4) {
        es::simd<int8_t, 256 * R> q;
        es::simd<float, 8 * R> da;
        urange<R>([&](auto r) Q10_LAMBDA {
            const uint8_t* xqp = reinterpret_cast<const uint8_t*>((uintptr_t)(uint64_t)xq_ptrs[r]) + (size_t)pair * 256u;
            const uint8_t* xdp = reinterpret_cast<const uint8_t*>((uintptr_t)(uint64_t)xd_ptrs[r]) + (size_t)pair * 32u;
            if (second_valid) {
                es::simd<uint32_t, 64> qw = ld_act<uint32_t, 64>(xqp);
                q.template select<256, 1>(256 * r) = qw.template bit_cast_view<int8_t>();
                da.template select<8, 1>(8 * r) = ld_act<float, 8>(xdp);
            } else {
                es::simd<uint32_t, 32> qw = ld_act<uint32_t, 32>(xqp);
                q.template select<128, 1>(256 * r) = qw.template bit_cast_view<int8_t>();
                q.template select<128, 1>(256 * r + 128) = int8_t(0);
                da.template select<4, 1>(8 * r) = ld_act<float, 4>(xdp);
                da.template select<4, 1>(8 * r + 4) = 0.0f;
            }
        });
        urange<2>([&](auto b) Q10_LAMBDA {
            es::simd<float, 16 * R> t;
            urange<4>([&](auto s) Q10_LAMBDA {
                constexpr int sb = 4 * b + s;
                es::simd<uint32_t, 16> nw = ~es::simd<uint32_t, 16>(bits.template select<16, 1>(16 * sb));
                es::simd<uint32_t, 32> w;
                w.template select<16, 1>(0) = (nw << 1) | 0x55555555u;
                w.template select<16, 1>(16) = nw | 0x55555555u;
                es::simd<int8_t, 32 * R> a;
                urange<R>([&](auto r) Q10_LAMBDA {
                    es::simd<int8_t, 32> raw_q = q.template select<32, 1>(256 * r + 32 * sb);
                    a.template select<16, 1>(32 * r)      = raw_q.template select<16, 2>(0);
                    a.template select<16, 1>(32 * r + 16) = raw_q.template select<16, 2>(1);
                });
                es::simd<float, 16 * R> f = dpas_s2<R>(w, a);
                urange<R>([&](auto r) Q10_LAMBDA {
                    const float d = da[8 * r + sb];
                    if constexpr (s == 0) t.template select<16, 1>(16 * r) = f.template select<16, 1>(16 * r) * d;
                    else                  t.template select<16, 1>(16 * r) += f.template select<16, 1>(16 * r) * d;
                });
            });
            urange<R>([&](auto r) Q10_LAMBDA {
                acc.template select<16, 1>(16 * r) += dw.template select<16, 1>(16 * b) * t.template select<16, 1>(16 * r);
            });
        });
    } else {
        // Wave-2 R=8 streamed activation path: loads 32 B/token per sub-block (4 GRFs instead of 32 GRFs -> 0 B spill on GRF128!)
        urange<2>([&](auto b) Q10_LAMBDA {
            if constexpr (b == 1) {
                if (!second_valid) return;
            }
            es::simd<float, 16 * R> t;
            urange<4>([&](auto s) Q10_LAMBDA {
                constexpr int sb = 4 * b + s;
                es::simd<uint32_t, 16> nw = ~es::simd<uint32_t, 16>(bits.template select<16, 1>(16 * sb));
                es::simd<uint32_t, 32> w;
                w.template select<16, 1>(0) = (nw << 1) | 0x55555555u;
                w.template select<16, 1>(16) = nw | 0x55555555u;
                es::simd<int8_t, 32 * R> a;
                es::simd<float, R> da_sb;
                urange<R>([&](auto r) Q10_LAMBDA {
                    const uint8_t* xqp = reinterpret_cast<const uint8_t*>((uintptr_t)(uint64_t)xq_ptrs[r]) + (size_t)pair * 256u + (size_t)sb * 32u;
                    const float* xdp = reinterpret_cast<const float*>((uintptr_t)(uint64_t)xd_ptrs[r]) + (size_t)pair * 8u + sb;
                    es::simd<uint32_t, 8> qw = ld_act<uint32_t, 8>(xqp);
                    es::simd<int8_t, 32> raw_q = qw.template bit_cast_view<int8_t>();
                    a.template select<16, 1>(32 * r)      = raw_q.template select<16, 2>(0);
                    a.template select<16, 1>(32 * r + 16) = raw_q.template select<16, 2>(1);
                    da_sb[r] = *xdp;
                });
                es::simd<float, 16 * R> f = dpas_s2<R>(w, a);
                urange<R>([&](auto r) Q10_LAMBDA {
                    const float d = da_sb[r];
                    if constexpr (s == 0) t.template select<16, 1>(16 * r) = f.template select<16, 1>(16 * r) * d;
                    else                  t.template select<16, 1>(16 * r) += f.template select<16, 1>(16 * r) * d;
                });
            });
            urange<R>([&](auto r) Q10_LAMBDA {
                acc.template select<16, 1>(16 * r) += dw.template select<16, 1>(16 * b) * t.template select<16, 1>(16 * r);
            });
        });
    }
}

template <int R>
struct RawChunk {
    static constexpr int blocks = (R <= 2) ? 14 : ((R <= 4) ? 6 : 2);
    static constexpr int bytes  = (R <= 2) ? 256 : ((R <= 4) ? 128 : 64);
};

template <int R, bool Odd, bool Edge>
Q10_FN es::simd<float, 16 * R> gemv16_raw_q8(const uint8_t* w, size_t ld, int N, int K, int r0,
                                             const es::simd<uint64_t, R> xq_ptrs,
                                             const es::simd<uint64_t, R> xd_ptrs,
                                             int part, int parts) {
    constexpr int CB = RawChunk<R>::blocks;
    constexpr int LD = RawChunk<R>::bytes;
    constexpr int LW = LD / 2;
    const int nb = K / kBlockW;
    const int64_t rb = static_cast<int64_t>(ld);
    const int64_t total = static_cast<int64_t>(N) * rb;
    es::simd<float, 16 * R> acc(0.0f);
    const int nc = (nb + CB - 1) / CB;
    const int bs = (nc * part / parts) * CB;
    const int bt = (nc * (part + 1) / parts) * CB;
    const int be = (bt < nb) ? bt : nb;

    for (int b0 = bs; b0 < be; b0 += CB) {
        es::simd<uint32_t, (LD / 4) * 16> rows;
        urange<16>([&](auto i) Q10_LAMBDA {
            int row = r0 + i;
            if constexpr (Edge) row = (row < N) ? row : (N - 1);
            int64_t off = static_cast<int64_t>(row) * rb + static_cast<int64_t>(b0) * kBlockB;
            if constexpr (Odd) off &= ~(int64_t)3;
            if constexpr (!Edge) {
                rows.template select<LD / 4, 1>(i * (LD / 4)) = ld_weight<uint32_t, LD / 4>(w + off);
            } else {
                const int64_t lim = (total - LD) & ~(int64_t)3;
                const int64_t at = (off < lim) ? off : lim;
                es::simd<uint32_t, LD / 2> two(0u);
                two.template select<LD / 4, 1>(0) = ld_weight<uint32_t, LD / 4>(w + at);
                if (total & 2) {
                    two.template select<1, 1>(LD / 4) = static_cast<uint32_t>(ld_u16(w + total - 2));
                }
                rows.template select<LD / 4, 1>(i * (LD / 4)) = two.template select<LD / 4, 1>(static_cast<int>((off - at) >> 2));
            }
        });
        urange<CB / 2>([&](auto p) Q10_LAMBDA {
            const int b = b0 + 2 * p;
            if (b < nb) {
                es::simd<uint16_t, 32> d16;
                es::simd<uint32_t, 128> bits;
                urange<2>([&](auto q) Q10_LAMBDA {
                    constexpr int at = 9 * (2 * p + q);
                    es::simd<uint16_t, 128> t;
                    urange<16>([&](auto i) Q10_LAMBDA {
                        constexpr int sh = Odd ? (i & 1) : 0;
                        d16.template select<1, 1>(16 * q + i) = rows.template bit_cast_view<uint16_t>().template select<1, 1>(i * LW + at + sh);
                        t.template select<8, 1>(8 * i) = rows.template bit_cast_view<uint16_t>().template select<8, 1>(i * LW + at + sh + 1);
                    });
                    es::simd<uint32_t, 64> t4 = t.template bit_cast_view<uint32_t>();
                    urange<4>([&](auto s) Q10_LAMBDA {
                        bits.template select<16, 1>(16 * (4 * q + s)) = t4.template select<16, 4>(s);
                    });
                });
                const bool second_ok = (b + 1 < nb);
                if constexpr (Odd) {
                    if (!second_ok) d16.template select<16, 1>(16) = static_cast<uint16_t>(0);
                }
                mac_tile_q8<R>(acc, scales_f32(d16), bits, xq_ptrs, xd_ptrs, b / 2, second_ok);
            }
        });
    }
    return acc;
}

template <int R, bool Odd>
Q10_FN es::simd<float, 16 * R> gemv16_dispatch(const uint8_t* w, size_t ld, int N, int K, int r0,
                                               const es::simd<uint64_t, R> xq_ptrs,
                                               const es::simd<uint64_t, R> xd_ptrs,
                                               int part = 0, int parts = 1) {
    const int64_t rb = static_cast<int64_t>(ld);
    if ((static_cast<int64_t>(r0) + 16) * rb + RawChunk<R>::bytes > static_cast<int64_t>(N) * rb) {
        return gemv16_raw_q8<R, Odd, true>(w, ld, N, K, r0, xq_ptrs, xd_ptrs, part, parts);
    }
    return gemv16_raw_q8<R, Odd, false>(w, ld, N, K, r0, xq_ptrs, xd_ptrs, part, parts);
}

Q10_FN void store_rows16(float* y, es::simd<float, 16> v, int r0, int N) {
    constexpr sx::properties h{es::alignment<4>};
    if (r0 + 16 <= N) {
        es::block_store<float, 16>(y + r0, v, h);
    } else {
        urange<16>([&](auto i) Q10_LAMBDA {
            if (r0 + i < N) {
                es::simd<float, 1> sv(v.template select<1, 1>(i));
                es::block_store<float, 1>(y + r0 + i, sv, h);
            }
        });
    }
}

// ---- Kernel Tags ----
template <int R, bool Odd, int S> class KQ10Mv;
template <int R, bool Odd, int S> class KQ10MoeGu;
template <int R, bool Odd, int S> class KQ10MoeDn;
template <int R, bool Odd, int S> class KQ10SingleGu;

template <int R, bool Odd, int S>
void launch_mv_t(sycl::queue& q, const uint8_t* w, size_t ld,
                 const int8_t* xq, const float* xd,
                 float* y, size_t ycs, const float* bias, float alpha,
                 int N, int K, int ncol) {
    const size_t nt = static_cast<size_t>((N + 15) / 16);
    const size_t nb32 = static_cast<size_t>(K / 32);
    const size_t wg = (S > 1) ? static_cast<size_t>(S) : 1u;
#if DS4_Q10_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& cg) {
        cg.parallel_for<KQ10Mv<R, Odd, S>>(
            sycl::nd_range<1>(nt * wg, wg),
#if DS4_Q10_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int r0 = static_cast<int>(it.get_group(0)) * 16;
                const int part = (S > 1) ? static_cast<int>(it.get_local_id(0)) : 0;
                es::simd<uint64_t, R> xqp, xdp;
                urange<R>([&](auto c) Q10_LAMBDA {
                    const int ci = (static_cast<int>(c) < ncol) ? static_cast<int>(c) : (ncol - 1);
                    xqp[c] = reinterpret_cast<uintptr_t>(xq + static_cast<size_t>(ci) * static_cast<size_t>(K));
                    xdp[c] = reinterpret_cast<uintptr_t>(xd + static_cast<size_t>(ci) * nb32);
                });
                es::simd<float, 16 * R> acc = gemv16_dispatch<R, Odd>(w, ld, N, K, r0, xqp, xdp, part, S);
                if constexpr (S > 1) {
                    es::slm_init<S * 16 * R * 4>();
                    constexpr sx::properties sh{es::alignment<64>};
                    urange<R>([&](auto c) Q10_LAMBDA {
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((part * R + c) * 64),
                                                       acc.template select<16, 1>(16 * c), sh);
                    });
                    es::barrier();
                    if (part != 0) return;
                    for (int p = 1; p < S; ++p) {
                        urange<R>([&](auto c) Q10_LAMBDA {
                            acc.template select<16, 1>(16 * c) +=
                                es::slm_block_load<float, 16>(static_cast<uint32_t>((p * R + c) * 64), sh);
                        });
                    }
                }
                es::simd<float, 16> bv(0.0f);
                if (bias != nullptr) {
                    if (r0 + 16 <= N) {
                        bv = ld_act<float, 16>(reinterpret_cast<const uint8_t*>(bias + r0));
                    } else {
                        urange<16>([&](auto i) Q10_LAMBDA {
                            if (r0 + i < N) bv[i] = bias[r0 + i];
                        });
                    }
                }
                urange<R>([&](auto c) Q10_LAMBDA {
                    if (static_cast<int>(c) < ncol) {
                        es::simd<float, 16> out = acc.template select<16, 1>(16 * c) * alpha + bv;
                        store_rows16(y + static_cast<size_t>(c) * ycs, out, r0, N);
                    }
                });
            });
    });
}

template <int R, bool Odd, int S>
void launch_moe_gu_t(sycl::queue& q,
                     const unsigned long long* plan_ptr,
                     const unsigned long long* grp_ptr,
                     const int* grp_start, const int* grp_ent, const int* n_groups,
                     size_t tr0, size_t tr1,
                     int groups, int n_embd, int n_ff, float limit,
                     const int8_t* xq, const float* xd, float* h) {
    const size_t nt = static_cast<size_t>((n_ff + 15) / 16);
    const size_t ld = static_cast<size_t>(n_embd / kBlockW) * kBlockB;
    const size_t nb32 = static_cast<size_t>(n_embd / 32);
    const size_t wg = (S > 1) ? static_cast<size_t>(S) : 1u;
#if DS4_Q10_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& cg) {
        cg.parallel_for<KQ10MoeGu<R, Odd, S>>(
            sycl::nd_range<2>({static_cast<size_t>(groups), nt * wg}, {1u, wg}),
#if DS4_Q10_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int grp = static_cast<int>(it.get_group(0));
                const int r0 = static_cast<int>(it.get_group(1)) * 16;
                const int part = (S > 1) ? static_cast<int>(it.get_local_id(1)) : 0;
                const uint8_t* blob = nullptr;
                int m0 = 0, m1 = 0;
                if (grp_ptr == nullptr) {
                    const unsigned long long p = plan_ptr[grp];
                    if (p == 0ull) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p));
                    m0 = grp; m1 = grp + 1;
                } else {
                    if (grp >= *n_groups) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
                    m0 = grp_start[grp]; m1 = grp_start[grp + 1];
                }
                const uint8_t* gw = blob + tr0;
                const uint8_t* uw = blob + tr1;
                if constexpr (S > 1) {
                    es::slm_init<S * 2 * 16 * R * 4>();
                }
                for (int mm = m0; mm < m1; mm += R) {
                    const int ne = (m1 - mm < R) ? (m1 - mm) : R;
                    int es_idx[R];
                    es::simd<uint64_t, R> xqp, xdp;
                    urange<R>([&](auto c) Q10_LAMBDA {
                        const int k = (static_cast<int>(c) < ne) ? (mm + static_cast<int>(c)) : mm;
                        const int e = (grp_ptr != nullptr) ? grp_ent[k] : k;
                        const int xi = (grp_ptr != nullptr) ? (e >> 3) : 0;
                        es_idx[c] = e;
                        xqp[c] = reinterpret_cast<uintptr_t>(xq + static_cast<size_t>(xi) * static_cast<size_t>(n_embd));
                        xdp[c] = reinterpret_cast<uintptr_t>(xd + static_cast<size_t>(xi) * nb32);
                    });
                    es::simd<float, 16 * R> ag = gemv16_dispatch<R, Odd>(gw, ld, n_ff, n_embd, r0, xqp, xdp, part, S);
                    es::simd<float, 16 * R> au = gemv16_dispatch<R, Odd>(uw, ld, n_ff, n_embd, r0, xqp, xdp, part, S);
                    if constexpr (S > 1) {
                        constexpr sx::properties sh{es::alignment<64>};
                        urange<R>([&](auto c) Q10_LAMBDA {
                            es::slm_block_store<float, 16>(static_cast<uint32_t>((part * 2 * R + c) * 64),
                                                           ag.template select<16, 1>(16 * c), sh);
                            es::slm_block_store<float, 16>(static_cast<uint32_t>((part * 2 * R + R + c) * 64),
                                                           au.template select<16, 1>(16 * c), sh);
                        });
                        es::barrier();
                        if (part == 0) {
                            for (int p = 1; p < S; ++p) {
                                urange<R>([&](auto c) Q10_LAMBDA {
                                    ag.template select<16, 1>(16 * c) +=
                                        es::slm_block_load<float, 16>(static_cast<uint32_t>((p * 2 * R + c) * 64), sh);
                                    au.template select<16, 1>(16 * c) +=
                                        es::slm_block_load<float, 16>(static_cast<uint32_t>((p * 2 * R + R + c) * 64), sh);
                                });
                            }
                            urange<R>([&](auto c) Q10_LAMBDA {
                                if (static_cast<int>(c) < ne) {
                                    es::simd<float, 16> out = swiglu_clamped_v16(
                                        ag.template select<16, 1>(16 * c),
                                        au.template select<16, 1>(16 * c), limit);
                                    store_rows16(h + static_cast<size_t>(es_idx[c]) * static_cast<size_t>(n_ff), out, r0, n_ff);
                                }
                            });
                        }
                        if (mm + R < m1) es::barrier();
                    } else {
                        urange<R>([&](auto c) Q10_LAMBDA {
                            if (static_cast<int>(c) < ne) {
                                es::simd<float, 16> out = swiglu_clamped_v16(
                                    ag.template select<16, 1>(16 * c),
                                    au.template select<16, 1>(16 * c), limit);
                                store_rows16(h + static_cast<size_t>(es_idx[c]) * static_cast<size_t>(n_ff), out, r0, n_ff);
                            }
                        });
                    }
                }
            });
    });
}

template <int R, bool Odd, int S>
void launch_moe_dn_t(sycl::queue& q,
                     const unsigned long long* plan_ptr,
                     const unsigned long long* grp_ptr,
                     const int* grp_start, const int* grp_ent, const int* n_groups,
                     size_t tr2,
                     int groups, int n_embd, int n_ff,
                     const int8_t* hq, const float* hd, float* part_out) {
    const size_t nt = static_cast<size_t>((n_embd + 15) / 16);
    const size_t ld = static_cast<size_t>(n_ff / kBlockW) * kBlockB;
    const size_t nb32 = static_cast<size_t>(n_ff / 32);
    const size_t wg = (S > 1) ? static_cast<size_t>(S) : 1u;
#if DS4_Q10_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& cg) {
        cg.parallel_for<KQ10MoeDn<R, Odd, S>>(
            sycl::nd_range<2>({static_cast<size_t>(groups), nt * wg}, {1u, wg}),
#if DS4_Q10_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int grp = static_cast<int>(it.get_group(0));
                const int r0 = static_cast<int>(it.get_group(1)) * 16;
                const int part = (S > 1) ? static_cast<int>(it.get_local_id(1)) : 0;
                const uint8_t* blob = nullptr;
                int m0 = 0, m1 = 0;
                if (grp_ptr == nullptr) {
                    const unsigned long long p = plan_ptr[grp];
                    if (p == 0ull) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p));
                    m0 = grp; m1 = grp + 1;
                } else {
                    if (grp >= *n_groups) return;
                    blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
                    m0 = grp_start[grp]; m1 = grp_start[grp + 1];
                }
                const uint8_t* dw = blob + tr2;
                if constexpr (S > 1) {
                    es::slm_init<S * 16 * R * 4>();
                }
                for (int mm = m0; mm < m1; mm += R) {
                    const int ne = (m1 - mm < R) ? (m1 - mm) : R;
                    int es_idx[R];
                    es::simd<uint64_t, R> hqp, hdp;
                    urange<R>([&](auto c) Q10_LAMBDA {
                        const int k = (static_cast<int>(c) < ne) ? (mm + static_cast<int>(c)) : mm;
                        const int e = (grp_ptr != nullptr) ? grp_ent[k] : k;
                        es_idx[c] = e;
                        hqp[c] = reinterpret_cast<uintptr_t>(hq + static_cast<size_t>(e) * static_cast<size_t>(n_ff));
                        hdp[c] = reinterpret_cast<uintptr_t>(hd + static_cast<size_t>(e) * nb32);
                    });
                    es::simd<float, 16 * R> ad = gemv16_dispatch<R, Odd>(dw, ld, n_embd, n_ff, r0, hqp, hdp, part, S);
                    if constexpr (S > 1) {
                        constexpr sx::properties sh{es::alignment<64>};
                        urange<R>([&](auto c) Q10_LAMBDA {
                            es::slm_block_store<float, 16>(static_cast<uint32_t>((part * R + c) * 64),
                                                           ad.template select<16, 1>(16 * c), sh);
                        });
                        es::barrier();
                        if (part == 0) {
                            for (int p = 1; p < S; ++p) {
                                urange<R>([&](auto c) Q10_LAMBDA {
                                    ad.template select<16, 1>(16 * c) +=
                                        es::slm_block_load<float, 16>(static_cast<uint32_t>((p * R + c) * 64), sh);
                                });
                            }
                            urange<R>([&](auto c) Q10_LAMBDA {
                                if (static_cast<int>(c) < ne) {
                                    store_rows16(part_out + static_cast<size_t>(es_idx[c]) * static_cast<size_t>(n_embd),
                                                 ad.template select<16, 1>(16 * c), r0, n_embd);
                                }
                            });
                        }
                        if (mm + R < m1) es::barrier();
                    } else {
                        urange<R>([&](auto c) Q10_LAMBDA {
                            if (static_cast<int>(c) < ne) {
                                store_rows16(part_out + static_cast<size_t>(es_idx[c]) * static_cast<size_t>(n_embd),
                                             ad.template select<16, 1>(16 * c), r0, n_embd);
                            }
                        });
                    }
                }
            });
    });
}

template <int R, bool Odd, int S>
void launch_single_gu_t(sycl::queue& q, const uint8_t* w1, const uint8_t* w3, size_t ld,
                        const int8_t* xq, const float* xd, float* hid,
                        int FF, int D, int T, float limit) {
    const size_t nt = static_cast<size_t>((FF + 15) / 16);
    const size_t nb32 = static_cast<size_t>(D / 32);
    const size_t wg = (S > 1) ? static_cast<size_t>(S) : 1u;
#if DS4_Q10_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& cg) {
        cg.parallel_for<KQ10SingleGu<R, Odd, S>>(
            sycl::nd_range<1>(nt * wg, wg),
#if DS4_Q10_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int r0 = static_cast<int>(it.get_group(0)) * 16;
                const int part = (S > 1) ? static_cast<int>(it.get_local_id(0)) : 0;
                es::simd<uint64_t, R> xqp, xdp;
                urange<R>([&](auto c) Q10_LAMBDA {
                    const int ci = (static_cast<int>(c) < T) ? static_cast<int>(c) : (T - 1);
                    xqp[c] = reinterpret_cast<uintptr_t>(xq + static_cast<size_t>(ci) * static_cast<size_t>(D));
                    xdp[c] = reinterpret_cast<uintptr_t>(xd + static_cast<size_t>(ci) * nb32);
                });
                es::simd<float, 16 * R> ag = gemv16_dispatch<R, Odd>(w1, ld, FF, D, r0, xqp, xdp, part, S);
                es::simd<float, 16 * R> au = gemv16_dispatch<R, Odd>(w3, ld, FF, D, r0, xqp, xdp, part, S);
                if constexpr (S > 1) {
                    es::slm_init<S * 2 * 16 * R * 4>();
                    constexpr sx::properties sh{es::alignment<64>};
                    urange<R>([&](auto c) Q10_LAMBDA {
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((part * 2 * R + c) * 64),
                                                       ag.template select<16, 1>(16 * c), sh);
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((part * 2 * R + R + c) * 64),
                                                       au.template select<16, 1>(16 * c), sh);
                    });
                    es::barrier();
                    if (part != 0) return;
                    for (int p = 1; p < S; ++p) {
                        urange<R>([&](auto c) Q10_LAMBDA {
                            ag.template select<16, 1>(16 * c) +=
                                es::slm_block_load<float, 16>(static_cast<uint32_t>((p * 2 * R + c) * 64), sh);
                            au.template select<16, 1>(16 * c) +=
                                es::slm_block_load<float, 16>(static_cast<uint32_t>((p * 2 * R + R + c) * 64), sh);
                        });
                    }
                }
                urange<R>([&](auto c) Q10_LAMBDA {
                    if (static_cast<int>(c) < T) {
                        es::simd<float, 16> out = swiglu_clamped_v16(
                            ag.template select<16, 1>(16 * c),
                            au.template select<16, 1>(16 * c), limit);
                        store_rows16(hid + static_cast<size_t>(c) * static_cast<size_t>(FF), out, r0, FF);
                    }
                });
            });
    });
}

}  // namespace

bool q10_mv_esimd(sycl::queue& q, int dev,
                  const uint8_t* w, size_t ld,
                  const int8_t* xq, const float* xd,
                  float* y, size_t ycs, const float* bias, float alpha,
                  int N, int K, int ncol) {
    if (!q10_esimd_enabled(dev) || !w || !xq || !xd || !y) return false;
    if (N <= 0 || K <= 0 || (K % kBlockW) != 0 || ncol <= 0) return false;
    const size_t min_ld = static_cast<size_t>(K / kBlockW) * kBlockB;
    if (ld < min_ld || static_cast<size_t>(N) * ld < 256u) return false;
    if ((reinterpret_cast<uintptr_t>(w) & 3u) != 0u) return false;
    const bool odd = ((ld & 3u) != 0u) || (((K / kBlockW) & 1) != 0);
    const int nt = (N + 15) / 16;
    const bool use_split4 = (nt < 512) && ((K / kBlockW) >= 8);
    const size_t nb32 = static_cast<size_t>(K / 32);
    for (int c0 = 0; c0 < ncol; ) {
        const int rem = ncol - c0;
        const int8_t* xqc = xq + static_cast<size_t>(c0) * static_cast<size_t>(K);
        const float* xdc  = xd + static_cast<size_t>(c0) * nb32;
        float* yc         = y  + static_cast<size_t>(c0) * ycs;
        if (rem == 1) {
            if (!odd && use_split4)      launch_mv_t<1, false, 4>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, 1);
            else if (!odd)               launch_mv_t<1, false, 1>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, 1);
            else if (use_split4)         launch_mv_t<1, true,  4>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, 1);
            else                         launch_mv_t<1, true,  1>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, 1);
            c0 += 1;
        } else if (rem <= 4) {
            if (!odd && use_split4)      launch_mv_t<4, false, 4>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, rem);
            else if (!odd)               launch_mv_t<4, false, 1>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, rem);
            else if (use_split4)         launch_mv_t<4, true,  4>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, rem);
            else                         launch_mv_t<4, true,  1>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, rem);
            c0 += rem;
        } else {
            const int take = (rem >= 8) ? 8 : rem;
            if (!odd && use_split4)      launch_mv_t<8, false, 4>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, take);
            else if (!odd)               launch_mv_t<8, false, 1>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, take);
            else if (use_split4)         launch_mv_t<8, true,  4>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, take);
            else                         launch_mv_t<8, true,  1>(q, w, ld, xqc, xdc, yc, ycs, bias, alpha, N, K, take);
            c0 += take;
        }
    }
    return true;
}

bool q10_moe_gu_esimd(sycl::queue& q, int dev,
                      const unsigned long long* plan_ptr,
                      const unsigned long long* grp_ptr,
                      const int* grp_start, const int* grp_ent, const int* n_groups,
                      size_t tr0, size_t tr1,
                      int groups, int ne_max, int n_embd, int n_ff, float limit,
                      const int8_t* xq, const float* xd, float* h) {
    if (!q10_esimd_enabled(dev) || groups <= 0 || n_ff <= 0 || n_embd <= 0 || (n_embd % kBlockW) != 0) return false;
    const size_t ld = static_cast<size_t>(n_embd / kBlockW) * kBlockB;
    if (static_cast<size_t>(n_ff) * ld < 256u || (tr0 & 3u) != 0u || (tr1 & 3u) != 0u) return false;
    const bool odd = ((ld & 3u) != 0u) || (((n_embd / kBlockW) & 1) != 0);
    const bool use_split4 = (groups * ((n_ff + 15) / 16) < 512) && ((n_embd / kBlockW) >= 8);
    if (ne_max <= 1) {
        if (!odd && use_split4)      launch_moe_gu_t<1, false, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else if (!odd)               launch_moe_gu_t<1, false, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else if (use_split4)         launch_moe_gu_t<1, true,  4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else                         launch_moe_gu_t<1, true,  1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
    } else if (ne_max <= 4) {
        if (!odd && use_split4)      launch_moe_gu_t<4, false, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else if (!odd)               launch_moe_gu_t<4, false, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else if (use_split4)         launch_moe_gu_t<4, true,  4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else                         launch_moe_gu_t<4, true,  1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
    } else {
        if (!odd && use_split4)      launch_moe_gu_t<8, false, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else if (!odd)               launch_moe_gu_t<8, false, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else if (use_split4)         launch_moe_gu_t<8, true,  4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
        else                         launch_moe_gu_t<8, true,  1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr0, tr1, groups, n_embd, n_ff, limit, xq, xd, h);
    }
    return true;
}

bool q10_moe_dn_esimd(sycl::queue& q, int dev,
                      const unsigned long long* plan_ptr,
                      const unsigned long long* grp_ptr,
                      const int* grp_start, const int* grp_ent, const int* n_groups,
                      size_t tr2,
                      int groups, int ne_max, int n_embd, int n_ff,
                      const int8_t* hq, const float* hd, float* part_out) {
    if (!q10_esimd_enabled(dev) || groups <= 0 || n_embd <= 0 || n_ff <= 0 || (n_ff % kBlockW) != 0) return false;
    const size_t ld = static_cast<size_t>(n_ff / kBlockW) * kBlockB;
    if (static_cast<size_t>(n_embd) * ld < 256u || (tr2 & 3u) != 0u) return false;
    const bool odd = ((ld & 3u) != 0u) || (((n_ff / kBlockW) & 1) != 0);
    const bool use_split4 = (groups * ((n_embd + 15) / 16) < 512) && ((n_ff / kBlockW) >= 8);
    if (ne_max <= 1) {
        if (!odd && use_split4)      launch_moe_dn_t<1, false, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
        else if (!odd)               launch_moe_dn_t<1, false, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
        else if (use_split4)         launch_moe_dn_t<1, true,  4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
        else                         launch_moe_dn_t<1, true,  1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
    } else if (ne_max <= 4) {
        if (!odd && use_split4)      launch_moe_dn_t<4, false, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
        else if (!odd)               launch_moe_dn_t<4, false, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
        else if (use_split4)         launch_moe_dn_t<4, true,  4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
        else                         launch_moe_dn_t<4, true,  1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
    } else {
        if (!odd && use_split4)      launch_moe_dn_t<8, false, 4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
        else if (!odd)               launch_moe_dn_t<8, false, 1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
        else if (use_split4)         launch_moe_dn_t<8, true,  4>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
        else                         launch_moe_dn_t<8, true,  1>(q, plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, tr2, groups, n_embd, n_ff, hq, hd, part_out);
    }
    return true;
}

bool q10_single_gu_esimd(sycl::queue& q, int dev,
                         const uint8_t* w1, const uint8_t* w3, size_t ld,
                         const int8_t* xq, const float* xd, float* hid,
                         int FF, int D, int T, float limit) {
    if (!q10_esimd_enabled(dev) || !w1 || !w3 || !xq || !xd || !hid) return false;
    if (FF <= 0 || D <= 0 || (D % kBlockW) != 0 || T <= 0) return false;
    const size_t min_ld = static_cast<size_t>(D / kBlockW) * kBlockB;
    if (ld < min_ld || static_cast<size_t>(FF) * ld < 256u) return false;
    if ((reinterpret_cast<uintptr_t>(w1) & 3u) != 0u || (reinterpret_cast<uintptr_t>(w3) & 3u) != 0u) return false;
    const bool odd = ((ld & 3u) != 0u) || (((D / kBlockW) & 1) != 0);
    const bool use_split4 = (((FF + 15) / 16) < 512) && ((D / kBlockW) >= 8);
    const size_t nb32 = static_cast<size_t>(D / 32);
    for (int t0 = 0; t0 < T; ) {
        const int rem = T - t0;
        const int8_t* xqt = xq + static_cast<size_t>(t0) * static_cast<size_t>(D);
        const float* xdt  = xd + static_cast<size_t>(t0) * nb32;
        float* hidt       = hid + static_cast<size_t>(t0) * static_cast<size_t>(FF);
        if (rem == 1) {
            if (!odd && use_split4)      launch_single_gu_t<1, false, 4>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, 1, limit);
            else if (!odd)               launch_single_gu_t<1, false, 1>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, 1, limit);
            else if (use_split4)         launch_single_gu_t<1, true,  4>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, 1, limit);
            else                         launch_single_gu_t<1, true,  1>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, 1, limit);
            t0 += 1;
        } else if (rem <= 4) {
            if (!odd && use_split4)      launch_single_gu_t<4, false, 4>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, rem, limit);
            else if (!odd)               launch_single_gu_t<4, false, 1>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, rem, limit);
            else if (use_split4)         launch_single_gu_t<4, true,  4>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, rem, limit);
            else                         launch_single_gu_t<4, true,  1>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, rem, limit);
            t0 += rem;
        } else {
            const int take = (rem >= 8) ? 8 : rem;
            if (!odd && use_split4)      launch_single_gu_t<8, false, 4>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, take, limit);
            else if (!odd)               launch_single_gu_t<8, false, 1>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, take, limit);
            else if (use_split4)         launch_single_gu_t<8, true,  4>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, take, limit);
            else                         launch_single_gu_t<8, true,  1>(q, w1, w3, ld, xqt, xdt, hidt, FF, D, take, limit);
            t0 += take;
        }
    }
    return true;
}

}  // namespace strata::ds4::sycl_q10
