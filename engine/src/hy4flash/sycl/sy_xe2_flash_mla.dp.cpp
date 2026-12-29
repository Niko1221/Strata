// SPDX-License-Identifier: MIT
// sy_xe2_flash_mla.dp.cpp - Intel Xe2 (bmg-g31 / bmg-g21) GRF128 0-Spill Unabsorbed Multi-Query XMX Flash-MLA Prefill
//
// All kernels strictly target GRF128 (`grf_size<128>`) with 0 B register spills on bmg-g31 / bmg-g21.
// 100% cleanroom Strata implementation.

#include "sy_xe2_flash_mla.dp.hpp"
#include "sy_esimd_mla_q8.dp.hpp"
#include "sy_xe2_mla.hpp"

#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define HY4_FMLA_GRF_PROP 1
#else
#define HY4_FMLA_GRF_PROP 0
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace hy4s {
namespace flash_mla {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;
namespace xmx = sycl::ext::intel::esimd::xmx;

#define HY4_FMLA_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION

constexpr float kLog2e = 1.44269504f;
constexpr float kNegLog2e = -1.44269504f;
constexpr float kMasked = -1e30f;
constexpr auto kAl16 = sx::properties{es::alignment<16>};
constexpr sx::properties kCached{
    es::cache_hint_L1<es::cache_hint::cached>,
    es::cache_hint_L2<es::cache_hint::cached>,
    es::alignment<4>};
constexpr sx::properties kStream{
    es::cache_hint_L1<es::cache_hint::streaming>,
    es::cache_hint_L2<es::cache_hint::cached>,
    es::alignment<4>};

std::atomic<uint64_t> g_unabs_calls{0};
std::atomic<uint64_t> g_unabs_swa_calls{0};
std::atomic<uint64_t> g_unabs_causal_calls{0};
std::atomic<uint64_t> g_kv_gemm_calls{0};

constexpr size_t align64(size_t n) { return (n + 63u) & ~size_t(63u); }

template <int N>
HY4_FMLA_FN es::simd<float, N> fp16_to_f32_safe(es::simd<uint16_t, N> d16) {
    es::simd<uint32_t, N> h = d16;
    es::simd<uint32_t, N> m = h & 0x7FFFu;
    es::simd<uint32_t, N> sub = m | 0x3F000000u;
    es::simd<float, N> fs = es::simd<float, N>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, N> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, N>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits |= ((h & 0x8000u) << 16);
    return es::simd<float, N>(bits.template bit_cast_view<float>());
}

HY4_FMLA_FN es::simd<int8_t, 32> ld32_q8_bytes(const uint8_t* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t mis = static_cast<uint32_t>(addr & 3u);
    const uint32_t* base = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3u));
    es::simd<uint32_t, 8> lo = es::block_load<uint32_t, 8>(base);
    if (mis == 0u) return lo.template bit_cast_view<int8_t>();
    const uint32_t tail = base[8];
    es::simd<uint32_t, 8> hi;
    hi.template select<7, 1>(0) = lo.template select<7, 1>(1);
    hi[7] = tail;
    const uint32_t sh = mis * 8u;
    es::simd<uint32_t, 8> res = (lo >> sh) | (hi << (32u - sh));
    return res.template bit_cast_view<int8_t>();
}

HY4_FMLA_FN uint16_t ld_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

// Kernel Tags (all contain "Xe2" so spill auditor explicitly tracks every kernel!)
class KHy4Xe2Bf16KbToFp16;
class KHy4Xe2Bf16VbToFp16;
class KHy4Xe2MlaPackQ;
class KHy4Xe2MlaExtractKvQ8;
class KHy4Xe2MlaExtractKvF16;
class KHy4Xe2MlaKvGemmFp16;
class KHy4Xe2FlashMlaUnabs;

}  // namespace

FlashMlaStats get_flash_mla_stats() {
    FlashMlaStats s;
    s.unabs_calls = g_unabs_calls.load(std::memory_order_relaxed);
    s.unabs_swa_calls = g_unabs_swa_calls.load(std::memory_order_relaxed);
    s.unabs_causal_calls = g_unabs_causal_calls.load(std::memory_order_relaxed);
    s.kv_gemm_calls = g_kv_gemm_calls.load(std::memory_order_relaxed);
    return s;
}

void reset_flash_mla_stats() {
    g_unabs_calls.store(0, std::memory_order_relaxed);
    g_unabs_swa_calls.store(0, std::memory_order_relaxed);
    g_unabs_causal_calls.store(0, std::memory_order_relaxed);
    g_kv_gemm_calls.store(0, std::memory_order_relaxed);
}

// -----------------------------------------------------------------------------
// 1. Fast ESIMD GRF128 BF16 -> FP16 Dequant + Transpose for W_kb & W_vb
// -----------------------------------------------------------------------------
bool dequant_bf16_kb_xe2(sycl::queue& q, const uint16_t* w_kb_bf16, half* wk_fp16, int NH) {
    if (!w_kb_bf16 || !wk_fp16 || NH <= 0) return false;
    // W_kb_bf16: [NH][512][192] -> wk_fp16: [NH][192][512]
    // Tile 16 c-rows x 16 n-cols per thread using SLM 16x16 transpose -> 100% coalesced reads & writes!
    // WG = 16 threads along c (each thread processes 16x16 = 1 tile; 32 c-tiles x 12 n-tiles per head!)
    const size_t n_tiles_c = 512u / 16u;  // 32
    const size_t n_tiles_n = 192u / 16u;  // 12
    const size_t total = static_cast<size_t>(NH) * n_tiles_c * n_tiles_n;
#if HY4_FMLA_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2Bf16KbToFp16>(
            sycl::nd_range<1>(total, 16u),
#if HY4_FMLA_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = static_cast<int>(it.get_global_id(0));
                const int tn = id % 12;
                const int rem = id / 12;
                const int tc = rem % 32;
                const int hh = rem / 32;
                const int c0 = tc * 16;
                const int n0 = tn * 16;

                es::simd<half, 16> rows[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const uint16_t* sp = w_kb_bf16 + (static_cast<size_t>(hh) * 512u + c0 + r) * 192u + n0;
                    es::simd<uint16_t, 16> b16 = es::block_load<uint16_t, 16>(sp, kStream);
                    es::simd<uint32_t, 16> bu = es::simd<uint32_t, 16>(b16) << 16;
                    rows[r] = es::simd<float, 16>(bu.template bit_cast_view<float>());
                }
#pragma unroll
                for (int col = 0; col < 16; ++col) {
                    es::simd<half, 16> out;
#pragma unroll
                    for (int r = 0; r < 16; ++r) out[r] = rows[r][col];
                    half* dp = wk_fp16 + (static_cast<size_t>(hh) * 192u + n0 + col) * 512u + c0;
                    es::block_store<half, 16>(dp, out);
                }
            });
    });
    return true;
}

bool dequant_bf16_vb_xe2(sycl::queue& q, const uint16_t* w_vb_bf16, half* wv_fp16, int NH) {
    if (!w_vb_bf16 || !wv_fp16 || NH <= 0) return false;
    // W_vb_bf16: [NH][256][512] -> wv_fp16: [NH][256][512] (linear 64-elem conversion!)
    const size_t n64 = (static_cast<size_t>(NH) * 256u * 512u) / 64u;
#if HY4_FMLA_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2Bf16VbToFp16>(
            sycl::nd_range<1>(n64, 16u),
#if HY4_FMLA_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const size_t off = it.get_global_id(0) * 64u;
                es::simd<uint16_t, 64> b16 = es::block_load<uint16_t, 64>(w_vb_bf16 + off, kStream);
                es::simd<uint32_t, 64> bu = es::simd<uint32_t, 64>(b16) << 16;
                es::simd<half, 64> vh = es::simd<float, 64>(bu.template bit_cast_view<float>());
                es::block_store<half, 64>(wv_fp16 + off, vh);
            });
    });
    return true;
}

// -----------------------------------------------------------------------------
// 2. Pack Q_b FP32 [M, NH, 256] -> Q_u FP16 [M, NH, 256] with Fused RoPE on [192..255]
// -----------------------------------------------------------------------------
static void launch_pack_q_rope(sycl::queue& q, const float* q_b, half* q_u,
                               int M, int NH, int p0, float theta) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(NH);
    size_t wg = 16u;
    while (wg > 1u && (total % wg) != 0u) wg >>= 1;
#if HY4_FMLA_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2MlaPackQ>(
            sycl::nd_range<1>(total, wg),
#if HY4_FMLA_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const size_t idx = it.get_global_id(0);
                const int t = static_cast<int>(idx / static_cast<size_t>(NH));
                const float* src = q_b + idx * 256u;
                half* dst = q_u + idx * 256u;

                // Copy & convert 192 nope dims (6 x 32 floats)
#pragma unroll
                for (int c = 0; c < 6; ++c) {
                    es::simd<float, 32> vf = es::block_load<float, 32>(src + c * 32, kStream);
                    es::simd<half, 32> vh = vf;
                    es::block_store<half, 32>(dst + c * 32, vh);
                }

                // Fused RoPE on 64 pe dims (2 x 16 pairs)
                const float pos_f = static_cast<float>(p0 + t);
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const int pbase = blk * 16;
                    es::simd<float, 32> rp = es::block_load<float, 32>(src + 192 + blk * 32, kStream);
                    es::simd<float, 16> x0 = rp.template select<16, 2>(0);
                    es::simd<float, 16> x1 = rp.template select<16, 2>(1);
                    es::simd<float, 16> idx_f(static_cast<float>(pbase * 2), 2.0f);
                    es::simd<float, 16> freq = es::pow(es::simd<float, 16>(theta), es::simd<float, 16>(idx_f * (-1.0f / 64.0f)));
                    es::simd<float, 16> ang = freq * pos_f;
                    es::simd<float, 16> cs = es::cos(ang);
                    es::simd<float, 16> sn = es::sin(ang);
                    es::simd<float, 32> out_r;
                    out_r.template select<16, 2>(0) = x0 * cs - x1 * sn;
                    out_r.template select<16, 2>(1) = x0 * sn + x1 * cs;
                    es::simd<half, 32> oh = out_r;
                    es::block_store<half, 32>(dst + 192 + blk * 32, oh);
                }
            });
    });
}

// -----------------------------------------------------------------------------
// 3. Extract Contiguous c_kv[T_kv, 512] FP16 + k_rope[T_kv, 64] FP16 from KV Cache
// -----------------------------------------------------------------------------
static void launch_extract_kv(sycl::queue& q, const void* cache, int kv_fmt,
                              half* c_kv_out, half* k_rope_out,
                              int lo_u, int T_kv, int ring) {
#if HY4_FMLA_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    if (kv_fmt == KV_Q8_0) {
        const uint8_t* c8 = static_cast<const uint8_t*>(cache);
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4Xe2MlaExtractKvQ8>(
                sycl::nd_range<1>(static_cast<size_t>(T_kv) * 16u, 16u),
#if HY4_FMLA_GRF_PROP
                props,
#endif
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    const int kv = static_cast<int>(it.get_group(0));
                    const int b = static_cast<int>(it.get_local_id(0));  // 0..15 (32 dims each = 512)
                    const int pos = lo_u + kv;
                    const int slot = (ring > 0) ? (pos % ring) : pos;
                    const uint8_t* sbase = c8 + static_cast<size_t>(slot) * mla_v2::kMlaQ8SlotBytes;
                    const uint8_t* blk = sbase + static_cast<size_t>(b) * 34u;
                    const uint16_t d16 = ld_u16_le(blk);
                    const float df = fp16_to_f32_safe<1>(es::simd<uint16_t, 1>(d16))[0];
                    es::simd<int8_t, 32> qb = ld32_q8_bytes(blk + 2);
                    es::simd<float, 32> vf = es::convert<float>(qb) * df;
                    es::simd<half, 32> vh = vf;
                    es::block_store<half, 32>(c_kv_out + static_cast<size_t>(kv) * 512u + b * 32, vh);
                    if (b < 2) {
                        const half* rp = reinterpret_cast<const half*>(sbase + mla_v2::kMlaQ8RopeOffset) + b * 32;
                        es::simd<half, 32> rh = es::block_load<half, 32>(rp);
                        es::block_store<half, 32>(k_rope_out + static_cast<size_t>(kv) * 64u + b * 32, rh);
                    }
                });
        });
    } else {
        const half* cf16 = static_cast<const half*>(cache);
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4Xe2MlaExtractKvF16>(
                sycl::nd_range<1>(static_cast<size_t>(T_kv) * 16u, 16u),
#if HY4_FMLA_GRF_PROP
                props,
#endif
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    const int kv = static_cast<int>(it.get_group(0));
                    const int b = static_cast<int>(it.get_local_id(0));
                    const int pos = lo_u + kv;
                    const int slot = (ring > 0) ? (pos % ring) : pos;
                    const half* sbase = cf16 + static_cast<size_t>(slot) * MLA_ROW;
                    es::simd<half, 32> vh = es::block_load<half, 32>(sbase + b * 32);
                    es::block_store<half, 32>(c_kv_out + static_cast<size_t>(kv) * 512u + b * 32, vh);
                    if (b < 2) {
                        es::simd<half, 32> rh = es::block_load<half, 32>(sbase + 512 + b * 32);
                        es::block_store<half, 32>(k_rope_out + static_cast<size_t>(kv) * 64u + b * 32, rh);
                    }
                });
        });
    }
}

// -----------------------------------------------------------------------------
// 4. QFN-Class 64M x 128N PANEL_N=8 L2-Swizzled GRF128 0-Spill FP16 XMX GEMM -> FP16 Out
// -----------------------------------------------------------------------------
bool gemm_fp16_to_fp16_xe2(sycl::queue& q, const half* W_f16, const half* X_f16, half* Y_f16,
                           int M, int N, int K) {
    if (!W_f16 || !X_f16 || !Y_f16 || M <= 0 || N <= 0 || K <= 0 || (K & 15) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(W_f16) & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(X_f16) & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(Y_f16) & 63u) != 0u) {
        return false;
    }
    constexpr int MT = 2, NT = 2;
    constexpr int TM = MT * 8, TN = NT * 16;       // 16M x 32N per thread
    constexpr int WGM = 4, WGN = 4, WG = WGM * WGN;
    constexpr int BM = WGM * TM, BN = WGN * TN;    // 64M x 128N per WG
    constexpr int kPanelN = 8;

    const int nbm = (M + BM - 1) / BM;
    const int nbn = (N + BN - 1) / BN;
    const uint32_t* Au = reinterpret_cast<const uint32_t*>(X_f16);
    const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W_f16);
    const unsigned a_w = static_cast<unsigned>(K) * 2u - 1u;
    const unsigned a_h = static_cast<unsigned>(M) - 1u;
    const unsigned a_p = a_w;
    const unsigned b_w = static_cast<unsigned>(K) * 2u - 1u;
    const unsigned b_h = static_cast<unsigned>(N) - 1u;
    const unsigned b_p = b_w;

#if HY4_FMLA_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2MlaKvGemmFp16>(
            sycl::nd_range<1>(static_cast<size_t>(nbm) * static_cast<size_t>(nbn) * WG, WG),
#if HY4_FMLA_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int wg_id = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int tm = lid / WGN;
                const int tn = lid % WGN;

                const int wg_per_full = kPanelN * nbm;
                const int full_panels = nbn / kPanelN;
                int bm, bn;
                if (wg_id < full_panels * wg_per_full) {
                    const int p = wg_id / wg_per_full;
                    const int rem = wg_id - p * wg_per_full;
                    bm = rem / kPanelN;
                    bn = p * kPanelN + (rem % kPanelN);
                } else {
                    const int rem = wg_id - full_panels * wg_per_full;
                    const int rem_n = nbn - full_panels * kPanelN;
                    bm = rem / rem_n;
                    bn = full_panels * kPanelN + (rem % rem_n);
                }
                const int m0 = bm * BM + tm * TM;
                const int n0 = bn * BN + tn * TN;
                if (m0 >= M || n0 >= N) return;

                es::simd<float, 128> acc[MT][NT];
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int j = 0; j < NT; ++j) acc[i][j] = 0.0f;

                sx::properties pfp{es::cache_hint_L1<es::cache_hint::cached>,
                                   es::cache_hint_L2<es::cache_hint::cached>};

                for (int k = 0; k < K; k += 16) {
                    const int kd = k >> 1;
                    es::simd<uint32_t, TM * 8> a = es::load_2d<uint32_t, 8, TM, 1, false, false>(Au, a_w, a_h, a_p, kd, m0);
                    es::simd<half, 256> b[NT];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        es::simd<uint32_t, 128> bw = es::load_2d<uint32_t, 8, 16, 1, true, false>(Wu, b_w, b_h, b_p, kd, n0 + 16 * j);
                        b[j] = bw.template bit_cast_view<half>();
                    }
                    if (k + 32 < K) {
                        const int kp = (k + 32) >> 1;
                        es::prefetch_2d<uint32_t, 8, TM, 1>(Au, a_w, a_h, a_p, kp, m0, pfp);
#pragma unroll
                        for (int j = 0; j < NT; ++j)
                            es::prefetch_2d<uint32_t, 8, 16, 1>(Wu, b_w, b_h, b_p, kp, n0 + 16 * j, pfp);
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        es::simd<uint32_t, 64> au = a.template select<64, 1>(64 * i);
                        es::simd<half, 128> ah = au.template bit_cast_view<half>();
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            acc[i][j] = xmx::dpas<8, 8, float, float, half, half>(acc[i][j], b[j], ah);
                        }
                    }
                }

#pragma unroll
                for (int i = 0; i < MT; ++i) {
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const int col = n0 + 16 * j;
                        if (col >= N) continue;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int row = m0 + 8 * i + r;
                            if (row >= M) continue;
                            es::simd<half, 16> vh = acc[i][j].template select<16, 1>(r * 16);
                            half* dst = Y_f16 + static_cast<size_t>(row) * N + col;
                            if (col + 16 <= N) {
                                es::block_store<half, 16>(dst, vh);
                            } else {
                                for (int c = 0; c < N - col; ++c) dst[c] = vh[c];
                            }
                        }
                    }
                }
            });
    });
    g_kv_gemm_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// -----------------------------------------------------------------------------
// 5. Multi-Query Unabsorbed XMX Flash-MLA Kernel (BM=32, BN=64, D_k=256, D_v=256)
//    * WG = 16 ESIMD threads, 32.5 KiB SLM (3 WGs/Xe2 core!), ~60 GRFs peak -> STRICT 0 B SPILLS @ GRF128!
//    * 2x fewer WGs vs BM=16 -> 2x less K_nope & V global memory bandwidth across all 30 SWA layers!
//    * Phase 1 (Q.K^T): All 16 threads run 4x4 (32Q x 64K) FP16 DPAS reading cooperatively staged K from SLM.
//    * Phase 2 (Online Softmax): 2 query rows/thread in registers, ZERO cross-thread reductions!
//    * Phase 3 (P.V): Cooperative 16-thread V staging into reused 8 KiB OFF_KV -> BOTH q-halves read V from SLM!
//    * Epilogue: Fused inv_l normalization + sigmoid(gate) -> FP16 o_h[M, NH, 256]!
// -----------------------------------------------------------------------------
static void launch_flash_mla_unabs(sycl::queue& q,
                                   const half* Q_u,      // [M, NH, 256]
                                   const half* K_nope,   // [T_kv, NH, 192]
                                   const half* K_rope,   // [T_kv, 64]
                                   const half* V,        // [T_kv, NH, 256]
                                   const float* sinks,   // [NH] or nullptr
                                   const float* gate,    // [M, NH, 256] or nullptr
                                   half* o_h,            // [M, NH, 256]
                                   int M, int NH, int p0, int lo_u, int T_kv,
                                   int mode, int window, float scale) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int WG = 16;

    // SLM Layout (33,024 B = 32.25 KiB -> 3 WGs = 48 threads / Xe2 core!):
    constexpr uint32_t OFF_Q     = 0u;      // 32 * 256 * 2 B = 16,384 B
    constexpr uint32_t OFF_KV    = 16384u;  // 8,192 B: Phase 1 K[4 tiles][32 k-pairs][16 keys] -> Phase 3 V[8 v_t][2 h][8 pairs][16 cols]
    constexpr uint32_t OFF_SP    = 24576u;  // sS: 32 * 64 * 4 B = 8,192 B -> overwritten by sP: 32 * 64 * 2 B = 4,096 B
    constexpr uint32_t OFF_ALPHA = 32768u;  // 32 floats = 128 B
    constexpr uint32_t OFF_LRUN  = 32896u;  // 32 floats = 128 B
    constexpr uint32_t kSlmTotal = 33024u;

    const int nbm = (M + BM - 1) / BM;
    const size_t total_wgs = static_cast<size_t>(nbm) * static_cast<size_t>(NH);

#if HY4_FMLA_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Xe2FlashMlaUnabs>(
            sycl::nd_range<1>(total_wgs * WG, WG),
#if HY4_FMLA_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmTotal>();
                const int wg = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));  // 0..15
                const int hh = wg % NH;
                const int bm = wg / NH;
                const int m0 = bm * BM;
                const int m_cur = (M - m0 < BM) ? (M - m0) : BM;

                // Stage Q_u[m0..m0+31, hh, 0..255] ONCE into SLM (each of 16 threads stages 2 queries = 512 halves)
                for (int r2 = 0; r2 < 2; ++r2) {
                    const int qr = tid * 2 + r2;
                    const int gm = m0 + qr;
                    const uint32_t q_slm = OFF_Q + static_cast<uint32_t>(qr) * 512u;
                    if (gm < M) {
                        const uint32_t* qp = reinterpret_cast<const uint32_t*>(
                            Q_u + (static_cast<size_t>(gm) * NH + hh) * 256u);
                        es::slm_block_store<uint32_t, 64>(q_slm,        es::block_load<uint32_t, 64>(qp,      kCached), kAl16);
                        es::slm_block_store<uint32_t, 64>(q_slm + 256u, es::block_load<uint32_t, 64>(qp + 64, kCached), kAl16);
                    } else {
                        es::slm_block_store<uint32_t, 64>(q_slm,        es::simd<uint32_t, 64>(0u), kAl16);
                        es::slm_block_store<uint32_t, 64>(q_slm + 256u, es::simd<uint32_t, 64>(0u), kAl16);
                    }
                }
                es::barrier();

                // Active KV range for this 32-query block [kv_beg .. kv_end)
                const int pos_min = p0 + m0;
                const int pos_max = p0 + m0 + m_cur - 1;
                int abs_lo = (mode == MLA_WINDOW) ? (pos_min - window + 1) : 0;
                if (abs_lo < 0) abs_lo = 0;
                int kv_beg = abs_lo - lo_u;
                if (kv_beg < 0) kv_beg = 0;
                int kv_end = (pos_max - lo_u) + 1;
                if (kv_end > T_kv) kv_end = T_kv;

                // Online softmax state owned by thread `tid` for its 2 query rows (qr0 = 2*tid, qr1 = 2*tid+1)
                float m_run0 = kMasked, m_run1 = kMasked;
                float l_run0 = 0.0f,    l_run1 = 0.0f;
                if (sinks) {
                    const float sk = sinks[hh] * kLog2e;
                    m_run0 = sk; m_run1 = sk;
                    l_run0 = 1.0f; l_run1 = 1.0f;
                }

                // Output accumulators owned by thread `tid`: 16 queries (q_blk*16..+15) x 32 V-dims (v_t*32..+31) = 32 GRFs!
                es::simd<float, 128> o00(0.0f), o01(0.0f), o10(0.0f), o11(0.0f);

                const int q_grp  = tid >> 2;  // 0..3 (Phase 1: 4 query groups of 8 rows)
                const int k_tile = tid & 3;   // 0..3 (Phase 1: 4 key tiles of 16 keys)
                const int kt_ld  = tid >> 2;  // 0..3 (Phase 1 K load: 4 tiles)
                const int kh_ld  = tid & 3;   // 0..3 (Phase 1 K load: 4 keys/thread!)
                const int q_blk  = tid >> 3;  // 0..1 (Phase 3: queries 0..15 vs 16..31)
                const int v_t    = tid & 7;   // 0..7 (Phase 3: 32 V-cols)
                const float scale_l2e = scale * kLog2e;

                for (int kv0 = kv_beg; kv0 < kv_end; kv0 += BN) {
                    // ---- Phase 1: Q.K^T [32 x 64] across 4 chunks of 64 dims ----
                    es::simd<float, 128> sc(0.0f);  // 8 queries x 16 keys = 8 GRFs!

                    for (int dc = 0; dc < 4; ++dc) {
                        // Cooperatively stage 64 keys x 64 dims into OFF_KV (each of 16 threads loads ONLY 4 keys!)
                        for (int sub = 0; sub < 2; ++sub) {
                            es::simd<uint32_t, 64> k_blk(0u);  // 4 keys x 16 k-pairs (4 GRFs!)
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int kv = kv0 + kt_ld * 16 + kh_ld * 4 + r;
                                if (kv < kv_end) {
                                    const half* kp = (dc < 3)
                                                         ? (K_nope + (static_cast<size_t>(kv) * NH + hh) * 192u + dc * 64 + sub * 32)
                                                         : (K_rope + static_cast<size_t>(kv) * 64u + sub * 32);
                                    k_blk.template select<16, 1>(r * 16) =
                                        es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(kp), kCached);
                                }
                            }
                            const uint32_t dst_base = OFF_KV + static_cast<uint32_t>(kt_ld) * 2048u +
                                                      static_cast<uint32_t>(sub) * 1024u +
                                                      static_cast<uint32_t>(kh_ld) * 16u;
#pragma unroll
                            for (int kp = 0; kp < 16; ++kp) {
                                es::simd<uint32_t, 4> col = k_blk.template select<4, 16>(kp);
                                es::slm_block_store<uint32_t, 4>(dst_base + static_cast<uint32_t>(kp) * 64u, col, kAl16);
                            }
                        }
                        es::barrier();

                        // 4 DPAS steps of 16 dims each (= 64 dims)
#pragma unroll
                        for (int k16 = 0; k16 < 4; ++k16) {
                            es::simd<half, 128> a_q;
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                a_q.template select<16, 1>(r * 16) = es::slm_block_load<half, 16>(
                                    OFF_Q + static_cast<uint32_t>((q_grp * 8 + r) * 512 + (dc * 64 + k16 * 16) * 2), kAl16);
                            }
                            const uint32_t b_off = OFF_KV + static_cast<uint32_t>(k_tile) * 2048u +
                                                   static_cast<uint32_t>(k16) * 512u;
                            es::simd<uint32_t, 128> b_u32;
                            b_u32.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(b_off,        kAl16);
                            b_u32.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(b_off + 256u, kAl16);
                            es::simd<half, 256> b_h = b_u32.template bit_cast_view<half>();
                            sc = xmx::dpas<8, 8, float, float, half, half>(sc, b_h, a_q);
                        }
                        es::barrier();
                    }

                    // Store Q.K^T scores into sS[32][64]
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        es::slm_block_store<float, 16>(
                            OFF_SP + static_cast<uint32_t>((q_grp * 8 + r) * 64 + k_tile * 16) * 4u,
                            sc.template select<16, 1>(r * 16), kAl16);
                    }
                    es::barrier();

                    // ---- Phase 2: Online Softmax (2 rows/thread across 16 threads = 32 rows, ZERO reductions!) ----
                    es::simd<int, 64> k_idx(kv0, 1);
                    es::simd<int, 64> k_abs = k_idx + lo_u;

                    es::simd<half, 64> p_row0(0.0f), p_row1(0.0f);
                    float alpha0 = 1.0f, alpha1 = 1.0f;

                    {
                        const int qr = tid * 2;
                        const int gm = m0 + qr;
                        if (gm < M) {
                            const int pos_q = p0 + gm;
                            int lo_q = (mode == MLA_WINDOW) ? (pos_q - window + 1) : 0;
                            if (lo_q < 0) lo_q = 0;
                            es::simd<float, 64> sr = es::slm_block_load<float, 64>(
                                OFF_SP + static_cast<uint32_t>(qr) * 256u, kAl16) * scale_l2e;
                            es::simd_mask<64> bad = (k_idx >= kv_end) | (k_abs > pos_q) | (k_abs < lo_q);
                            sr.merge(es::simd<float, 64>(kMasked), bad);
                            const float rmax = es::hmax<float>(sr);
                            const float m_new = (rmax > m_run0) ? rmax : m_run0;
                            alpha0 = (m_run0 > (kMasked * 0.5f)) ? es::exp2(es::simd<float, 1>(m_run0 - m_new))[0] : 0.0f;
                            es::simd<float, 64> pv = es::exp2(sr - m_new);
                            pv.merge(es::simd<float, 64>(0.0f), bad);
                            const float psum = es::reduce<float>(pv, std::plus<>());
                            l_run0 = l_run0 * alpha0 + psum;
                            m_run0 = m_new;
                            p_row0 = pv;
                        }
                    }
                    {
                        const int qr = tid * 2 + 1;
                        const int gm = m0 + qr;
                        if (gm < M) {
                            const int pos_q = p0 + gm;
                            int lo_q = (mode == MLA_WINDOW) ? (pos_q - window + 1) : 0;
                            if (lo_q < 0) lo_q = 0;
                            es::simd<float, 64> sr = es::slm_block_load<float, 64>(
                                OFF_SP + static_cast<uint32_t>(qr) * 256u, kAl16) * scale_l2e;
                            es::simd_mask<64> bad = (k_idx >= kv_end) | (k_abs > pos_q) | (k_abs < lo_q);
                            sr.merge(es::simd<float, 64>(kMasked), bad);
                            const float rmax = es::hmax<float>(sr);
                            const float m_new = (rmax > m_run1) ? rmax : m_run1;
                            alpha1 = (m_run1 > (kMasked * 0.5f)) ? es::exp2(es::simd<float, 1>(m_run1 - m_new))[0] : 0.0f;
                            es::simd<float, 64> pv = es::exp2(sr - m_new);
                            pv.merge(es::simd<float, 64>(0.0f), bad);
                            const float psum = es::reduce<float>(pv, std::plus<>());
                            l_run1 = l_run1 * alpha1 + psum;
                            m_run1 = m_new;
                            p_row1 = pv;
                        }
                    }
                    es::barrier();  // All threads done reading sS before overwriting with sP!

                    es::slm_block_store<half, 64>(OFF_SP + static_cast<uint32_t>(tid * 2)     * 128u, p_row0, kAl16);
                    es::slm_block_store<half, 64>(OFF_SP + static_cast<uint32_t>(tid * 2 + 1) * 128u, p_row1, kAl16);
                    es::simd<float, 2> av; av[0] = alpha0; av[1] = alpha1;
                    es::slm_block_store<float, 2>(OFF_ALPHA + static_cast<uint32_t>(tid) * 8u, av);
                    es::barrier();

                    // Rescale O accumulators by alpha[q_blk*16 .. q_blk*16+15]
                    es::simd<float, 16> a16 = es::slm_block_load<float, 16>(
                        OFF_ALPHA + static_cast<uint32_t>(q_blk) * 64u, kAl16);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float al0 = a16[r];
                        const float al1 = a16[8 + r];
                        o00.template select<16, 1>(r * 16) *= al0;
                        o01.template select<16, 1>(r * 16) *= al0;
                        o10.template select<16, 1>(r * 16) *= al1;
                        o11.template select<16, 1>(r * 16) *= al1;
                    }

                    // ---- Phase 3: P.V [32 x 64] x [64 x 256] with Cooperative 16-Thread V Staging into OFF_KV! ----
                    // Each k16 step stages 16 keys x 256 V-cols = 8 KiB into OFF_KV in VNNI-2 layout [v_t=0..7][2 halves][8 pairs][16 cols]:
                    // Thread `tid` (`pr = tid >> 1`, `vh = tid & 1`) loads ONLY 2 rows x 128 halves -> 2x less V global BW!
                    const int v_pr = tid >> 1;  // 0..7 (key pair within 16 keys)
                    const int v_hf = tid & 1;   // 0..1 (cols 0..127 vs 128..255)
#pragma unroll 1
                    for (int k16 = 0; k16 < 4; ++k16) {
                        if (kv0 + k16 * 16 >= kv_end) break;

                        const int kv_e = kv0 + k16 * 16 + 2 * v_pr;
                        const int kv_o = kv_e + 1;
                        // Stage 4 chunks of 32 V-cols (v_t = v_hf*4 + c4) for pair `v_pr`
#pragma unroll
                        for (int c4 = 0; c4 < 4; ++c4) {
                            const int vt_dst = v_hf * 4 + c4;
                            const int col_base = vt_dst * 32;
                            es::simd<half, 32> ve(0.0f), vo(0.0f);
                            if (kv_e < kv_end) {
                                ve = es::block_load<half, 32>(V + (static_cast<size_t>(kv_e) * NH + hh) * 256u + col_base, kCached);
                            }
                            if (kv_o < kv_end) {
                                vo = es::block_load<half, 32>(V + (static_cast<size_t>(kv_o) * NH + hh) * 256u + col_base, kCached);
                            }
                            es::simd<half, 32> p0, p1;
                            p0.template select<16, 2>(0) = ve.template select<16, 1>(0);
                            p0.template select<16, 2>(1) = vo.template select<16, 1>(0);
                            p1.template select<16, 2>(0) = ve.template select<16, 1>(16);
                            p1.template select<16, 2>(1) = vo.template select<16, 1>(16);
                            const uint32_t dst_vt = OFF_KV + static_cast<uint32_t>(vt_dst) * 1024u +
                                                    static_cast<uint32_t>(v_pr) * 64u;
                            es::slm_block_store<half, 32>(dst_vt,        p0, kAl16);
                            es::slm_block_store<half, 32>(dst_vt + 512u, p1, kAl16);
                        }
                        es::barrier();

                        // Load P A-tiles A0 [q_blk*16..+7] and A1 [q_blk*16+8..+15] from sP
                        es::simd<half, 128> a0, a1;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            a0.template select<16, 1>(r * 16) = es::slm_block_load<half, 16>(
                                OFF_SP + static_cast<uint32_t>((q_blk * 16 + r) * 128 + k16 * 32), kAl16);
                            a1.template select<16, 1>(r * 16) = es::slm_block_load<half, 16>(
                                OFF_SP + static_cast<uint32_t>((q_blk * 16 + 8 + r) * 128 + k16 * 32), kAl16);
                        }

                        // Load pre-packed VNNI-2 V tiles b0 & b1 STRAIGHT FROM SLM!
                        const uint32_t vt_off = OFF_KV + static_cast<uint32_t>(v_t) * 1024u;
                        es::simd<uint32_t, 128> bu0, bu1;
                        bu0.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(vt_off,        kAl16);
                        bu0.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(vt_off + 256u, kAl16);
                        bu1.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(vt_off + 512u, kAl16);
                        bu1.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(vt_off + 768u, kAl16);
                        es::simd<half, 256> b0 = bu0.template bit_cast_view<half>();
                        es::simd<half, 256> b1 = bu1.template bit_cast_view<half>();

                        o00 = xmx::dpas<8, 8, float, float, half, half>(o00, b0, a0);
                        o10 = xmx::dpas<8, 8, float, float, half, half>(o10, b0, a1);
                        o01 = xmx::dpas<8, 8, float, float, half, half>(o01, b1, a0);
                        o11 = xmx::dpas<8, 8, float, float, half, half>(o11, b1, a1);
                        es::barrier();
                    }
                }

                // Store final l_run[0..31] to SLM and emit normalized + sigmoid-gated FP16 output!
                es::simd<float, 2> lv; lv[0] = l_run0; lv[1] = l_run1;
                es::slm_block_store<float, 2>(OFF_LRUN + static_cast<uint32_t>(tid) * 8u, lv);
                es::barrier();

                es::simd<float, 16> l16 = es::slm_block_load<float, 16>(
                    OFF_LRUN + static_cast<uint32_t>(q_blk) * 64u, kAl16);
                es::simd<float, 16> inv_l(0.0f);
                inv_l.merge(es::inv(l16), l16 > 0.0f);

                const int v_col = v_t * 32;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm0 = m0 + q_blk * 16 + r;
                    if (gm0 < M) {
                        const float il = inv_l[r];
                        es::simd<float, 32> ov;
                        ov.template select<16, 1>(0)  = o00.template select<16, 1>(r * 16) * il;
                        ov.template select<16, 1>(16) = o01.template select<16, 1>(r * 16) * il;
                        const size_t oidx = (static_cast<size_t>(gm0) * NH + hh) * 256u + v_col;
                        if (gate) {
                            es::simd<float, 32> gv = es::block_load<float, 32>(gate + oidx, kStream);
                            ov *= es::inv(es::exp2(es::simd<float, 32>(gv * kNegLog2e)) + 1.0f);
                        }
                        es::simd<half, 32> oh = ov;
                        es::block_store<half, 32>(o_h + oidx, oh);
                    }
                    const int gm1 = m0 + q_blk * 16 + 8 + r;
                    if (gm1 < M) {
                        const float il = inv_l[8 + r];
                        es::simd<float, 32> ov;
                        ov.template select<16, 1>(0)  = o10.template select<16, 1>(r * 16) * il;
                        ov.template select<16, 1>(16) = o11.template select<16, 1>(r * 16) * il;
                        const size_t oidx = (static_cast<size_t>(gm1) * NH + hh) * 256u + v_col;
                        if (gate) {
                            es::simd<float, 32> gv = es::block_load<float, 32>(gate + oidx, kStream);
                            ov *= es::inv(es::exp2(es::simd<float, 32>(gv * kNegLog2e)) + 1.0f);
                        }
                        es::simd<half, 32> oh = ov;
                        es::block_store<half, 32>(o_h + oidx, oh);
                    }
                }
            });
    });
}

bool run_unabsorbed_prefill_xe2(sycl::queue& q,
                                const float* q_b,
                                const void* cache, int kv_fmt,
                                const half* wk_fp16, const half* wv_fp16,
                                const float* sinks, const float* gate,
                                half* o_h,
                                half* qa_scratch, size_t qa_bytes,
                                void* f1_scratch, size_t f1_bytes,
                                void* f2_scratch, size_t f2_bytes,
                                const MlaAttnArgs& a, float theta) {
    if (!q_b || !cache || !wk_fp16 || !wv_fp16 || !o_h || !qa_scratch || !f1_scratch || !f2_scratch) return false;
    if (a.M < 64 || a.NH <= 0 || a.tree.n != 0) return false;
    if (a.mode != MLA_WINDOW && a.mode != MLA_CAUSAL) return false;
    if (kv_fmt != KV_Q8_0 && kv_fmt != KV_FP16) return false;

    const int lo_u = (a.mode == MLA_WINDOW) ? std::max(0, a.p0 - a.window + 1) : 0;
    const int T_kv = (a.p0 + a.M - 1) - lo_u + 1;
    if (T_kv <= 0) return false;

    const size_t need_q = static_cast<size_t>(a.M) * static_cast<size_t>(a.NH) * 256u * sizeof(half);
    const size_t k_nope_b = align64(static_cast<size_t>(T_kv) * static_cast<size_t>(a.NH) * 192u * sizeof(half));
    const size_t c_kv_b   = align64(static_cast<size_t>(T_kv) * 512u * sizeof(half));
    const size_t k_rope_b = align64(static_cast<size_t>(T_kv) * 64u * sizeof(half));
    const size_t need_f1  = k_nope_b + c_kv_b + k_rope_b;
    const size_t need_f2  = static_cast<size_t>(T_kv) * static_cast<size_t>(a.NH) * 256u * sizeof(half);

    if (qa_bytes < need_q || f1_bytes < need_f1 || f2_bytes < need_f2) return false;

    // Partition f1_scratch cleanly (all 64-byte aligned for Xe2 2D block loads!)
    uint8_t* f1_u8 = static_cast<uint8_t*>(f1_scratch);
    half* K_nope = reinterpret_cast<half*>(f1_u8);
    half* c_kv   = reinterpret_cast<half*>(f1_u8 + k_nope_b);
    half* K_rope = reinterpret_cast<half*>(f1_u8 + k_nope_b + c_kv_b);
    half* V      = static_cast<half*>(f2_scratch);

    // Step 1: Pack & RoPE q_b (may alias f2_scratch!) -> qa_scratch (after this, f2_scratch is free!)
    launch_pack_q_rope(q, q_b, qa_scratch, a.M, a.NH, a.p0, theta);

    // Step 2: Extract contiguous c_kv[T_kv, 512] + K_rope[T_kv, 64] from KV cache
    launch_extract_kv(q, cache, kv_fmt, c_kv, K_rope, lo_u, T_kv, a.ring);

    // Step 3: Batched 64x128 PANEL_N=8 FP16 XMX GEMMs for K_nope & V
    if (!gemm_fp16_to_fp16_xe2(q, wk_fp16, c_kv, K_nope, T_kv, a.NH * 192, 512)) return false;
    if (!gemm_fp16_to_fp16_xe2(q, wv_fp16, c_kv, V,      T_kv, a.NH * 256, 512)) return false;

    // Step 4: Multi-Query Unabsorbed XMX Flash-MLA with fused sigmoid gate -> o_h
    launch_flash_mla_unabs(q, qa_scratch, K_nope, K_rope, V, sinks, gate, o_h,
                           a.M, a.NH, a.p0, lo_u, T_kv, a.mode, a.window, a.scale);

    g_unabs_calls.fetch_add(1, std::memory_order_relaxed);
    if (a.mode == MLA_WINDOW) g_unabs_swa_calls.fetch_add(1, std::memory_order_relaxed);
    else                      g_unabs_causal_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace flash_mla
}  // namespace hy4s
