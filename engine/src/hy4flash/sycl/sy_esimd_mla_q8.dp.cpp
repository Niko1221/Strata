// SPDX-License-Identifier: MIT
// sy_esimd_mla_q8.dp.cpp - Intel Xe2 (bmg-g31 / bmg-g21) GRF128 0-Spill ESIMD XMX DPAS Kernels for:
//   1. Tiled ESIMD Q8_0 MLA Attention (`mla_attend_q8_esimd_v2` + `mla_write_kv_q8_esimd_v2`):
//      16 query heads share 1 Q8_0 KV latent load (16x less KV DRAM bandwidth vs scalar mla_attend_quant!),
//      16-bit hi/lo s8/u8 XMX DPAS for Q.K + FP16 XMX DPAS for RoPE & P.V, split-K, GRF128, 0 B spills!
//   2. XMX DPAS Sparse Indexer (`indexer_score_xmx_v2`):
//      8x16x16 FP16 XMX DPAS across 16 heads x 16 pooled keys simultaneously (supports StepParams & Tree-8!).
//   3. Fast Vectorized BF16 XMX `lm_head` & Router (`bf16_gemm_xmx_v2`):
//      GRF128 0-spill 64M x 128N PANEL_N=8 L2-swizzled BF16 XMX GEMM (M >= 8) + native BF16 `dpas<8, R>` GEMV (M=1..8)!
// 100% cleanroom Strata implementation; strict 0 B Xe2 register spills; 100% WDDM command_graph safe.

#include "sy_esimd_mla_q8.dp.hpp"

#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define HY4_MLAV2_GRF_PROP 1
#else
#define HY4_MLAV2_GRF_PROP 0
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace hy4s {
namespace mla_v2 {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::oneapi::experimental;
namespace xmx = sycl::ext::intel::esimd::xmx;

#define HY4_MLA_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION

constexpr float kLog2e = 1.44269504f;
constexpr float kMasked = -1e30f;
constexpr auto kAl16 = sx::properties{es::alignment<16>};

std::atomic<uint64_t> g_mla_q8_launches{0};
std::atomic<uint64_t> g_mla_q8_pf_fast{0};
std::atomic<uint64_t> g_mla_q8_merges{0};
std::atomic<uint64_t> g_idx_xmx_launches{0};
std::atomic<uint64_t> g_bf16_gemv_launches{0};
std::atomic<uint64_t> g_bf16_gemm_launches{0};

// -----------------------------------------------------------------------------
// Low-Level ESIMD Helpers (Subnormal-safe FP16, exact int8->fp16, FP32->BF16 RNE)
// -----------------------------------------------------------------------------
template <int N>
HY4_MLA_FN es::simd<float, N> fp16_to_f32_safe(es::simd<uint16_t, N> d16) {
    es::simd<uint32_t, N> h = d16;
    es::simd<uint32_t, N> m = h & 0x7FFFu;
    es::simd<uint32_t, N> sub = m | 0x3F000000u;
    es::simd<float, N> fs = es::simd<float, N>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, N> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, N>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits |= ((h & 0x8000u) << 16);
    return es::simd<float, N>(bits.template bit_cast_view<float>());
}

HY4_MLA_FN uint16_t f32_to_fp16_bits(float x) {
    es::simd<float, 1> fv(x);
    es::simd<uint32_t, 1> bits = fv.template bit_cast_view<uint32_t>();
    const uint32_t f = bits[0];
    const uint32_t s = (f >> 16) & 0x8000u;
    const uint32_t a = f & 0x7FFFFFFFu;
    if (a == 0u) return static_cast<uint16_t>(s);
    const int e = static_cast<int>(a >> 23) - 112;
    const uint32_t m = (a & 0x7FFFFFu) | 0x800000u;
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu);
    if (e >= 1) {
        const uint32_t r = (m >> 13) + (((m >> 12) & 1u) & (((m & 0xFFFu) != 0u) | ((m >> 13) & 1u)));
        return static_cast<uint16_t>(s | ((static_cast<uint32_t>(e - 1) << 10) + r));
    }
    const int sh = 14 - e;
    if (sh > 25) return static_cast<uint16_t>(s);
    const uint32_t r = (m >> sh) + (((m >> (sh - 1)) & 1u) & (((m & ((1u << (sh - 1)) - 1u)) != 0u) | ((m >> sh) & 1u)));
    return static_cast<uint16_t>(s | r);
}

// Exact int8 -> fp16 conversion in registers via 1536 + q (0x6600) exact fp16 bias trick.
template <int N>
HY4_MLA_FN es::simd<half, N> int8_to_fp16_v(es::simd<int8_t, N> q) {
    es::simd<int16_t, N> v = q;
    es::simd<int16_t, N> b = v + static_cast<int16_t>(0x6600);
    es::simd<half, N> bh = b.template bit_cast_view<half>();
    es::simd<uint16_t, N> z16(0x6600u);
    es::simd<half, N> zh = z16.template bit_cast_view<half>();
    return bh - zh;
}

template <int N>
HY4_MLA_FN es::simd<uint16_t, N> f32_to_bf16_rne(es::simd<float, N> x) {
    es::simd<uint32_t, N> u = x.template bit_cast_view<uint32_t>();
    es::simd<uint32_t, N> rnd = 0x7FFFu + ((u >> 16) & 1u);
    return es::simd<uint16_t, N>((u + rnd) >> 16);
}

// Unaligned 32-byte load at 2-byte aligned address (for Q8_0 34-byte blocks starting at byte +2).
HY4_MLA_FN es::simd<int8_t, 32> ld32_q8_bytes(const uint8_t* p) {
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

HY4_MLA_FN uint16_t ld_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

// Helper for 8-dim x 16-cell FP16 XMX DPAS value accumulation (avoids lambda capture spills).
HY4_MLA_FN void mla_vchunk_dpas(es::simd<int8_t, 512>& v_i8, int d_off,
                                const es::simd<half, 256>& p_h, float smax,
                                es::simd<float, 128>& acc_c) {
    es::simd<int8_t, 128> vt_i8;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        vt_i8.template select<16, 1>(d * 16) = v_i8.template select<16, 32>(d_off + d);
    }
    es::simd<half, 128> vt_h = int8_to_fp16_v<128>(vt_i8);
    es::simd<float, 128> delta = xmx::dpas<8, 8, float, float, half, half>(
        es::simd<float, 128>(0.0f), p_h, vt_h);
    acc_c += delta * smax;
}

// Helper for split-K merge accumulation (avoids lambda capture spills).
HY4_MLA_FN void mla_merge_add_blk(const float* src, int off, es::simd<float, 16> f, es::simd<float, 128>& ac) {
    es::simd<float, 64> a0 = es::block_load<float, 64>(src + off);
    es::simd<float, 64> a1 = es::block_load<float, 64>(src + off + 64);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        ac.template select<16, 1>(r * 16)       += a0.template select<16, 1>(r * 16) * f;
        ac.template select<16, 1>((r + 4) * 16) += a1.template select<16, 1>(r * 16) * f;
    }
}

// ARCH-21 1-pass coalesced 672-byte Q8_0 KV cell loader -> SLM [16 blk][64 cells][32 i8] & [4 rb][64 cells][16 fp16].
// Replaces 64 unaligned per-block global loads across Phase 1+3 with 4 coalesced 32B-aligned block loads per cell!
HY4_MLA_FN void mla_pf32_load_cell(const uint8_t* cache, int sl, uint32_t ci,
                                   uint32_t off_k8, uint32_t off_krope,
                                   es::simd<uint16_t, 16>& dk_out) {
    if (sl < 0) {
        dk_out = 0u;
        const es::simd<uint32_t, 8> z8(0u);
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            es::slm_block_store<uint32_t, 8>(off_k8 + (static_cast<uint32_t>(b) * 64u + ci) * 32u, z8, kAl16);
        }
#pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
            es::slm_block_store<uint32_t, 8>(off_krope + (static_cast<uint32_t>(rb) * 64u + ci) * 32u, z8, kAl16);
        }
        return;
    }
    const uint32_t* base = reinterpret_cast<const uint32_t*>(cache + static_cast<size_t>(sl) * kMlaQ8SlotBytes);
    // 1. RoPE 64 halves = 128 B at +544 B (= +136 u32, 32-byte aligned!)
    {
        es::simd<uint32_t, 32> wr = es::block_load<uint32_t, 32>(base + 136);
#pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
            es::slm_block_store<uint32_t, 8>(
                off_krope + (static_cast<uint32_t>(rb) * 64u + ci) * 32u,
                wr.template select<8, 1>(rb * 8), kAl16);
        }
    }
    // 2. Latent blocks 0..6 + first half of block 7 from u32[0..63] (256 B)
    es::simd<uint16_t, 16> q7(0u);
    {
        es::simd<uint32_t, 64> w0 = es::block_load<uint32_t, 64>(base);
        auto u0 = w0.template bit_cast_view<uint16_t>();
#pragma unroll
        for (int b = 0; b < 7; ++b) {
            dk_out[b] = u0[b * 17];
            es::simd<uint16_t, 16> qb = u0.template select<16, 1>(b * 17 + 1);
            es::slm_block_store<uint32_t, 8>(
                off_k8 + (static_cast<uint32_t>(b) * 64u + ci) * 32u,
                qb.template bit_cast_view<uint32_t>(), kAl16);
        }
        dk_out[7] = u0[119];
        q7.template select<8, 1>(0) = u0.template select<8, 1>(120);
    }
    // 3. Second half of block 7 + blocks 8..14 + scale of block 15 from u32[64..127] (256 B)
    {
        es::simd<uint32_t, 64> w1 = es::block_load<uint32_t, 64>(base + 64);
        auto u1 = w1.template bit_cast_view<uint16_t>();
        q7.template select<8, 1>(8) = u1.template select<8, 1>(0);
        es::slm_block_store<uint32_t, 8>(
            off_k8 + (7u * 64u + ci) * 32u,
            q7.template bit_cast_view<uint32_t>(), kAl16);
#pragma unroll
        for (int b = 8; b < 15; ++b) {
            const int o = (b - 8) * 17 + 8;
            dk_out[b] = u1[o];
            es::simd<uint16_t, 16> qb = u1.template select<16, 1>(o + 1);
            es::slm_block_store<uint32_t, 8>(
                off_k8 + (static_cast<uint32_t>(b) * 64u + ci) * 32u,
                qb.template bit_cast_view<uint32_t>(), kAl16);
        }
        dk_out[15] = u1[127];
    }
    // 4. Payload of block 15 from u32[128..135] (32 B, exact 16 u16!)
    {
        es::simd<uint32_t, 8> w2 = es::block_load<uint32_t, 8>(base + 128);
        es::slm_block_store<uint32_t, 8>(off_k8 + (15u * 64u + ci) * 32u, w2, kAl16);
    }
}

// Kernel Tags
class KHy4MlaQ8Write;
class KHy4MlaQ8Attend;
class KHy4MlaQ8AttendPf;
class KHy4MlaQ8AttendPf32;
class KHy4MlaQ8Merge;
class KHy4IdxScoreXmx;
class KHy4Bf16ConvF32;
class KHy4Bf16ConvF16;
class KHy4Bf16GemmFast;
template <int R> class KHy4Bf16Gemv;

// Split-K partial record stride per (t, head_tile, split):
//   [0..63]:     m_run[16] (float)
//   [64..127]:   l_run[16] (float)
//   [128..32895]: acc[512 dims][16 heads] (float = 32,768 B)
constexpr size_t kMlaPartStride = (512u + 2u) * 16u * sizeof(float);  // 32,896 B

}  // namespace

// -----------------------------------------------------------------------------
// 1. Tiled ESIMD Q8_0 MLA Writer & Attention (16 Heads Share 1 KV Load, GRF128, 0 B Spills)
// -----------------------------------------------------------------------------
size_t mla_q8_workspace_bytes(int M, int NH, int splits) {
    if (M <= 0 || NH <= 0 || splits <= 1) return 0;
    const int nht = (NH + 15) / 16;
    return static_cast<size_t>(M) * nht * static_cast<size_t>(splits) * kMlaPartStride;
}

int mla_q8_choose_splits(const MlaAttnArgs& a) {
    const int nht = (a.NH + 15) / 16;
    const int base_wgs = a.M * nht;
    int est_keys = a.p0 + a.M;
    if (a.mode == MLA_WINDOW) est_keys = std::min(est_keys, a.window);
    else if (a.mode == MLA_LIST) est_keys = a.kmax > 0 ? a.kmax : 2048;
    if (est_keys <= 256 || base_wgs >= 64) return 1;
    // I7: Coarse split buckets prevent redundant short-chat (<2048) command_graph re-captures
    // while keeping steady-state SWA (4 splits) and >=2K Sparse MLA_LIST (16 splits) identical!
    const int want = std::max(1, 64 / std::max(1, base_wgs));
    int s = 1;
    if (a.mode == MLA_WINDOW) {
        s = 4;  // Single transition at est_keys == 257; constant 4 splits thereafter.
    } else if (a.mode == MLA_LIST) {
        const int max_by_keys = std::max(1, est_keys / 128);
        s = std::min({want, max_by_keys, 16});
    } else {
        // MLA_CAUSAL: coarse buckets {1 (<=256), 4 (257..2048), 16 (>2048)} -> at most 1 transition in 0..2047!
        s = (est_keys <= 2048) ? 4 : 16;
    }
    s = std::min({s, want, 16});
    return std::max(1, s);
}

bool mla_write_kv_q8_esimd_v2(sycl::queue& q,
                              const float* kv_a, const float* norm_w,
                              uint8_t* cache, int M, int p0_host,
                              const StepParams* d_step, bool use_dfly_a,
                              int ring, float theta, float eps, TreePos tp_host) {
    if (!kv_a || !norm_w || !cache || M <= 0) return false;
#if HY4_MLAV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4MlaQ8Write>(
            sycl::nd_range<1>(static_cast<size_t>(M) * 16u, 16u),
#if HY4_MLAV2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                // SLM: [0..63] ss partial sums (16 floats), [64..735] packed 672-byte KV_Q8_0 slot!
                es::slm_init<768>();
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));  // owns Q8_0 block b = tid (32 dims)
                const int p0 = d_step ? (use_dfly_a ? d_step->a : d_step->p0) : p0_host;
                const bool tree_on = !use_dfly_a && (d_step ? (d_step->tree_on != 0) : (tp_host.n > 0));
                const float* row = kv_a + static_cast<size_t>(t) * MLA_ROW;

                es::simd<float, 32> x = es::block_load<float, 32>(row + tid * 32);
                const float ss_part = es::reduce<float>(x * x, std::plus<>());
                es::slm_block_store<float, 1>(static_cast<uint32_t>(tid * 4), es::simd<float, 1>(ss_part));
                es::barrier();

                es::simd<float, 16> ss_all = es::slm_block_load<float, 16>(0u, kAl16);
                const float ss_tot = es::reduce<float>(ss_all, std::plus<>());
                const float inv_rms = es::rsqrt(es::simd<float, 1>(ss_tot * (1.0f / static_cast<float>(MLA_KV_LORA)) + eps))[0];
                es::simd<float, 32> nw = es::block_load<float, 32>(norm_w + tid * 32);
                es::simd<float, 32> lat = x * (inv_rms * nw);

                const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(lat)));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(lat * inv_d));
                qi = es::min<int>(es::max<int>(qi, es::simd<int, 32>(-127)), es::simd<int, 32>(127));
                es::simd<int8_t, 32> qb = es::convert<int8_t>(qi);
                const uint16_t dh = f32_to_fp16_bits(d);

                // Write 34-byte Q8_0 block into SLM [64 + tid*34 .. +33]
                const uint32_t boff = 64u + static_cast<uint32_t>(tid) * 34u;
                es::slm_scatter<uint16_t, 1>(es::simd<uint32_t, 1>(boff), es::simd<uint16_t, 1>(dh));
                es::simd<uint16_t, 16> q16 = qb.template bit_cast_view<uint16_t>();
                es::simd<uint32_t, 16> qoff(boff + 2u, 2u);
                es::slm_scatter<uint16_t, 16>(qoff, q16);

                // Threads 0..1 compute the 64 RoPE dims (32 pairs = 16 pairs/thread) into SLM [64 + 544 .. +671]
                const int phys_pos = p0 + t;
                const int rope_pos = p0 + (tree_on ? static_cast<int>(d_step ? d_step->tree.depth[t] : tp_host.depth[t]) : t);
                if (tid < 2) {
                    const int pbase = tid * 16;
                    es::simd<float, 32> rp = es::block_load<float, 32>(row + MLA_KV_LORA + pbase * 2);
                    es::simd<float, 16> x0 = rp.template select<16, 2>(0);
                    es::simd<float, 16> x1 = rp.template select<16, 2>(1);
                    es::simd<float, 16> idx_f = es::simd<float, 16>(static_cast<float>(pbase * 2), 2.0f);
                    es::simd<float, 16> freq = es::pow(es::simd<float, 16>(theta), es::simd<float, 16>(idx_f * (-1.0f / 64.0f)));
                    es::simd<float, 16> ang = freq * static_cast<float>(rope_pos);
                    es::simd<float, 16> cs = es::cos(ang);
                    es::simd<float, 16> sn = es::sin(ang);
                    es::simd<float, 32> out_r;
                    out_r.template select<16, 2>(0) = x0 * cs - x1 * sn;
                    out_r.template select<16, 2>(1) = x0 * sn + x1 * cs;
                    es::simd<half, 32> oh = out_r;
                    es::slm_block_store<uint32_t, 16>(
                        64u + static_cast<uint32_t>(kMlaQ8RopeOffset) + static_cast<uint32_t>(tid) * 64u,
                        oh.template bit_cast_view<uint32_t>(), kAl16);
                }
                es::barrier();

                // Emit coalesced 672 B (= 168 dwords = 21 x 8 dwords) store to cache[slot]!
                const int slot = (ring > 0) ? (phys_pos % ring) : phys_pos;
                uint32_t* dst = reinterpret_cast<uint32_t*>(cache + static_cast<size_t>(slot) * kMlaQ8SlotBytes);
                for (int blk = tid; blk < 21; blk += 16) {
                    es::simd<uint32_t, 8> v = es::slm_block_load<uint32_t, 8>(64u + static_cast<uint32_t>(blk) * 32u, kAl16);
                    es::block_store<uint32_t, 8>(dst + blk * 8, v);
                }
            });
    });
    return true;
}

bool mla_attend_q8_esimd_v2(sycl::queue& q,
                            const half* qa, const uint8_t* cache, const float* sinks,
                            half* ctx, const MlaAttnArgs& a,
                            const StepParams* d_step, bool use_dfly_a,
                            void* ws, size_t ws_bytes, int forced_splits) {
    if (!qa || !cache || !ctx || a.M <= 0 || a.NH <= 0 || (a.NH & 15) != 0) return false;
    const int nht = a.NH >> 4;
    int splits = (forced_splits > 0) ? forced_splits : mla_q8_choose_splits(a);
    if (splits > 1) {
        if (!ws || ws_bytes < mla_q8_workspace_bytes(a.M, a.NH, splits)) splits = 1;
    }

    // SLM Layout (26,112 B = 25.5 KiB total, 100% GRF128 0 B spills, high Xe2 occupancy!):
    constexpr uint32_t OFF_QHI   = 0u;      // 16 blocks * 512 B = 8,192 B
    constexpr uint32_t OFF_QLO   = 8192u;   // 16 blocks * 512 B = 8,192 B
    constexpr uint32_t OFF_DQ    = 16384u;  // 16 blocks * 64 B  = 1,024 B
    constexpr uint32_t OFF_QROPE = 17408u;  // 4 blocks * 512 B  = 2,048 B
    constexpr uint32_t OFF_PVNNI = 19456u;  // 64 pairs * 64 B   = 4,096 B
    constexpr uint32_t OFF_MBLK  = 23552u;  // 16 thr * 64 B     = 1,024 B
    constexpr uint32_t OFF_PSUM  = 24576u;  // 16 thr * 64 B     = 1,024 B
    constexpr uint32_t OFF_SLOTS = 25600u;  // 128 ints * 4 B    = 512 B
    constexpr uint32_t kSlmTotal = 26112u;

    uint8_t* part_buf = static_cast<uint8_t*>(ws);
    const size_t total_wgs = static_cast<size_t>(a.M) * nht * static_cast<size_t>(splits);
#if HY4_MLAV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif

    // ARCH-21 Fast 32-Head Coalesced SLM-Staged Prefill Q8_0 Sparse MLA (`M >= 32, NH % 32 == 0, splits == 1`):
    // 1 WG = 32 threads handles ALL 32 heads x 1 token; stages 64 KV cells into 64.0 KiB SLM in ONE coalesced
    // 4-load-per-cell pass shared across ALL 32 heads AND BOTH Phase 1 (Q.K) and Phase 3 (P.V)!
    // Eliminates 4x redundant global KV reads + 64x unaligned ld32_q8_bytes shifts! GRF128, 0 B spills!
    if (a.M >= 32 && splits == 1 && d_step == nullptr && a.tree.n == 0 && (a.NH & 31) == 0) {
        constexpr uint32_t PF32_Q8    = 0u;      // 2 hg * 16 blk * 512 B = 16,384 B
        constexpr uint32_t PF32_DQ    = 16384u;  // 2 hg * 16 blk * 64 B  =  2,048 B
        constexpr uint32_t PF32_QROPE = 18432u;  // 2 hg * 4 rb * 512 B   =  4,096 B
        constexpr uint32_t PF32_K8    = 22528u;  // 16 blk * 64 cells * 32 B = 32,768 B
        constexpr uint32_t PF32_DK    = 55296u;  // 16 blk * 64 cells * 2 B  =  2,048 B
        constexpr uint32_t PF32_SCR   = 57344u;  // 8,192 B time-multiplexed: KROPE -> SC1 -> (MBLK|PVNNI|PSUM)
        constexpr uint32_t PF32_KROPE = PF32_SCR;          // 4 rb * 64 cells * 32 B = 8,192 B
        constexpr uint32_t PF32_SC1   = PF32_SCR;          // 16 (hg,cg8) * 512 B    = 8,192 B
        constexpr uint32_t PF32_MBLK  = PF32_SCR + 0u;     // 16 (hg,cg8) * 64 B     = 1,024 B
        constexpr uint32_t PF32_PVNNI = PF32_SCR + 1024u;  // 16 (hg,cg8) * 256 B    = 4,096 B
        constexpr uint32_t PF32_PSUM  = PF32_SCR + 5120u;  // 16 (hg,cg8) * 64 B     = 1,024 B
        constexpr uint32_t kPf32Slm   = 65536u;            // Exact 64.0 KiB -> 2 WGs / Xe2 core!

        const int nht32 = a.NH >> 5;
        const size_t total_wgs32 = static_cast<size_t>(a.M) * static_cast<size_t>(nht32);

        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4MlaQ8AttendPf32>(
                sycl::nd_range<1>(total_wgs32 * 32u, 32u),
#if HY4_MLAV2_GRF_PROP
                props,
#endif
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    es::slm_init<kPf32Slm>();
                    const int wg = static_cast<int>(it.get_group(0));
                    const int tid = static_cast<int>(it.get_local_id(0));  // 0..31
                    const int hg = tid >> 4;                               // 0..1 (16-head group)
                    const int lid = tid & 15;                              // 0..15 (block index in Step 0 & Phase 3)
                    const int cg8 = (tid >> 1) & 7;                        // 0..7 (8-cell group in Phase 1 & 2)
                    const int kh = tid & 1;                                // 0..1 (K-half in Phase 1)
                    const int ht32 = wg % nht32;
                    const int t = wg / nht32;
                    const int head0 = ht32 * 32 + hg * 16;
                    const int pos = a.p0 + t;

                    // Step 0: Pack ALL 32 query heads into SLM once per WG (all 32 threads active!).
                    const float qs = a.scale * kLog2e;
                    {
                        es::simd<uint32_t, 128> wq(0u);
                        es::simd<float, 16> dq(0.0f);
                        for (int h_i = 0; h_i < 16; ++h_i) {
                            const half* qp = qa + (static_cast<size_t>(t) * a.NH + head0 + h_i) * MLA_ROW + lid * 32;
                            es::simd<half, 32> qh = es::block_load<half, 32>(qp);
                            es::simd<float, 32> qf = qh;
                            const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(qf)));
                            const float d = amax * (1.0f / 127.0f);
                            const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                            es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(qf * inv_d));
                            qi = es::min<int>(es::max<int>(qi, es::simd<int, 32>(-127)), es::simd<int, 32>(127));
                            es::simd<int8_t, 32> q8 = es::convert<int8_t>(qi);
                            wq.template select<8, 16>(h_i) = q8.template bit_cast_view<uint32_t>();
                            dq[h_i] = d * qs;
                        }
                        const uint32_t qidx = static_cast<uint32_t>(hg * 16 + lid);
                        es::slm_block_store<uint32_t, 64>(PF32_Q8 + qidx * 512u,
                                                          wq.template select<64, 1>(0), kAl16);
                        es::slm_block_store<uint32_t, 64>(PF32_Q8 + qidx * 512u + 256u,
                                                          wq.template select<64, 1>(64), kAl16);
                        es::slm_block_store<float, 16>(PF32_DQ + qidx * 64u, dq, kAl16);
                    }
                    if (lid < 4) {
                        es::simd<uint32_t, 128> qr(0u);
                        for (int h_i = 0; h_i < 16; ++h_i) {
                            const half* rp = qa + (static_cast<size_t>(t) * a.NH + head0 + h_i) * MLA_ROW + MLA_KV_LORA + lid * 16;
                            es::simd<half, 16> rh = es::block_load<half, 16>(rp);
                            es::simd<float, 16> rf = rh;
                            es::simd<half, 16> rs = es::simd<float, 16>(rf * qs);
                            qr.template select<8, 16>(h_i) = rs.template bit_cast_view<uint32_t>();
                        }
                        const uint32_t ridx = static_cast<uint32_t>(hg * 4 + lid);
                        es::slm_block_store<uint32_t, 64>(PF32_QROPE + ridx * 512u,
                                                          qr.template select<64, 1>(0), kAl16);
                        es::slm_block_store<uint32_t, 64>(PF32_QROPE + ridx * 512u + 256u,
                                                          qr.template select<64, 1>(64), kAl16);
                    }
                    es::barrier();

                    int lo = 0, nkeys = 0;
                    if (a.mode == MLA_CAUSAL) {
                        lo = 0; nkeys = pos + 1;
                    } else if (a.mode == MLA_WINDOW) {
                        lo = (pos + 1 > a.window) ? (pos + 1 - a.window) : 0;
                        nkeys = pos + 1 - lo;
                    } else {
                        nkeys = a.nkeys[t];
                    }

                    es::simd<float, 16> m_run(kMasked);
                    es::simd<float, 16> l_run(0.0f);
                    if (sinks) {
                        es::simd<float, 16> sk = es::block_load<float, 16>(sinks + head0);
                        m_run = sk * kLog2e;
                        l_run = 32768.0f;
                    }
                    es::simd<float, 128> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);

                    for (int c0 = 0; c0 < nkeys; c0 += 64) {
                        // Step A: Cooperative 1-pass coalesced load of 64 KV cells (2 cells per thread).
                        {
                            const int j0 = c0 + tid * 2;
                            const int j1 = j0 + 1;
                            int sl0 = -1, sl1 = -1;
                            if (j0 < nkeys) {
                                int lp = (a.mode == MLA_CAUSAL) ? j0
                                       : (a.mode == MLA_WINDOW) ? (lo + j0)
                                       : a.keys[static_cast<size_t>(t) * a.kmax + j0];
                                if (lp >= 0) sl0 = (a.ring > 0) ? (lp % a.ring) : lp;
                            }
                            if (j1 < nkeys) {
                                int lp = (a.mode == MLA_CAUSAL) ? j1
                                       : (a.mode == MLA_WINDOW) ? (lo + j1)
                                       : a.keys[static_cast<size_t>(t) * a.kmax + j1];
                                if (lp >= 0) sl1 = (a.ring > 0) ? (lp % a.ring) : lp;
                            }
                            es::simd<uint16_t, 16> dk0(0u), dk1(0u);
                            mla_pf32_load_cell(cache, sl0, static_cast<uint32_t>(tid * 2), PF32_K8, PF32_KROPE, dk0);
                            mla_pf32_load_cell(cache, sl1, static_cast<uint32_t>(tid * 2 + 1), PF32_K8, PF32_KROPE, dk1);
                            es::simd<uint32_t, 16> dk_pair = es::simd<uint32_t, 16>(dk0)
                                                           | (es::simd<uint32_t, 16>(dk1) << 16u);
                            es::simd<uint32_t, 16> dk_off(PF32_DK + static_cast<uint32_t>(tid) * 4u, 128u);
                            es::slm_scatter<uint32_t, 16>(dk_off, dk_pair);
                        }
                        es::barrier();

                        // Step B (Phase 1): ALL 32 threads run full dpas<8,8> on half the K-dims (kh=0: b0..7+rb0..1, kh=1: b8..15+rb2..3).
                        es::simd<float, 128> sc(0.0f);
                        {
                            const int b_start = kh * 8;
#pragma unroll 1
                            for (int b = b_start; b < b_start + 8; ++b) {
                                es::simd<uint32_t, 4> dkw = es::slm_block_load<uint32_t, 4>(
                                    PF32_DK + static_cast<uint32_t>(b * 64 + cg8 * 8) * 2u, kAl16);
                                es::simd<uint16_t, 8> dk16 = dkw.template bit_cast_view<uint16_t>();
                                es::simd<uint32_t, 64> kw = es::slm_block_load<uint32_t, 64>(
                                    PF32_K8 + static_cast<uint32_t>(b * 64 + cg8 * 8) * 32u, kAl16);
                                es::simd<int8_t, 256> ki8 = kw.template bit_cast_view<int8_t>();
                                es::simd<float, 8> dk = fp16_to_f32_safe<8>(dk16);
                                const uint32_t qoff = PF32_Q8 + static_cast<uint32_t>(hg * 16 + b) * 512u;
                                es::simd<uint32_t, 128> wtmp;
                                wtmp.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(qoff, kAl16);
                                wtmp.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(qoff + 256u, kAl16);
                                es::simd<int, 128> z = xmx::dpas<8, 8, int, int, uint32_t, int8_t,
                                                                 xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
                                    es::simd<int, 128>(0), wtmp, ki8);
                                es::simd<float, 16> dq = es::slm_block_load<float, 16>(
                                    PF32_DQ + static_cast<uint32_t>(hg * 16 + b) * 64u, kAl16);
                                es::simd<float, 128> zf = z;
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dkr = dk[r];
                                    sc.template select<16, 1>(r * 16) += zf.template select<16, 1>(r * 16) * (dq * dkr);
                                }
                            }
                            const int rb_start = kh * 2;
#pragma unroll 1
                            for (int rb = rb_start; rb < rb_start + 2; ++rb) {
                                es::simd<uint32_t, 64> krw = es::slm_block_load<uint32_t, 64>(
                                    PF32_KROPE + static_cast<uint32_t>(rb * 64 + cg8 * 8) * 32u, kAl16);
                                es::simd<half, 128> kr = krw.template bit_cast_view<half>();
                                const uint32_t qroff = PF32_QROPE + static_cast<uint32_t>(hg * 4 + rb) * 512u;
                                es::simd<uint32_t, 128> qr;
                                qr.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(qroff, kAl16);
                                qr.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(qroff + 256u, kAl16);
                                es::simd<half, 256> qr_h = qr.template bit_cast_view<half>();
                                sc = xmx::dpas<8, 8, float, float, half, half>(sc, qr_h, kr);
                            }
                        }
                        es::barrier();  // All threads done reading PF32_KROPE; safe to reuse PF32_SCR as PF32_SC1!

                        const uint32_t sc_off = PF32_SC1 + static_cast<uint32_t>(hg * 8 + cg8) * 512u;
                        if (kh == 1) {
                            es::slm_block_store<float, 64>(sc_off,        sc.template select<64, 1>(0),  kAl16);
                            es::slm_block_store<float, 64>(sc_off + 256u, sc.template select<64, 1>(64), kAl16);
                        }
                        es::barrier();

                        uint32_t valid_mask = 0u;
                        es::simd<float, 16> top16(kMasked);
                        if (kh == 0) {
                            sc.template select<64, 1>(0)  += es::slm_block_load<float, 64>(sc_off,        kAl16);
                            sc.template select<64, 1>(64) += es::slm_block_load<float, 64>(sc_off + 256u, kAl16);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const int j = c0 + cg8 * 8 + r;
                                bool ok = (j < nkeys);
                                if (ok && a.mode == MLA_LIST) {
                                    ok = (a.keys[static_cast<size_t>(t) * a.kmax + j] >= 0);
                                }
                                if (ok) valid_mask |= (1u << r);
                                es::simd<float, 16> sr = ok
                                                             ? es::simd<float, 16>(sc.template select<16, 1>(r * 16))
                                                             : es::simd<float, 16>(kMasked);
                                sc.template select<16, 1>(r * 16) = sr;
                                top16 = es::max<float>(top16, sr);
                            }
                        }
                        es::barrier();  // All kh==0 done reading PF32_SC1; safe to reuse PF32_SCR for MBLK|PVNNI|PSUM!

                        if (kh == 0) {
                            es::slm_block_store<float, 16>(
                                PF32_MBLK + static_cast<uint32_t>(hg * 8 + cg8) * 64u, top16, kAl16);
                        }
                        es::barrier();

                        // Phase 2: Online softmax rescale (all 32 threads) + P_vnni/psum packing (16 kh==0 threads).
                        es::simd<float, 16> m_new = m_run;
#pragma unroll
                        for (int g = 0; g < 8; ++g) {
                            m_new = es::max<float>(m_new, es::slm_block_load<float, 16>(
                                PF32_MBLK + static_cast<uint32_t>(hg * 8 + g) * 64u, kAl16));
                        }
                        es::simd<float, 16> alpha(0.0f);
                        alpha.merge(es::exp2(m_run - m_new), m_run > (kMasked * 0.5f));
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            acc0.template select<16, 1>(r * 16) *= alpha;
                            acc1.template select<16, 1>(r * 16) *= alpha;
                            acc2.template select<16, 1>(r * 16) *= alpha;
                            acc3.template select<16, 1>(r * 16) *= alpha;
                        }
                        l_run *= alpha;
                        m_run = m_new;

                        if (kh == 0) {
                            es::simd<float, 16> bias = -m_new + 15.0f;
                            es::simd<float, 16> psum(0.0f);
                            es::simd<uint32_t, 64> p_vnni(0u);
#pragma unroll
                            for (int pr = 0; pr < 4; ++pr) {
                                es::simd<float, 16> s0 = sc.template select<16, 1>((2 * pr) * 16);
                                es::simd<float, 16> s1 = sc.template select<16, 1>((2 * pr + 1) * 16);
                                es::simd<float, 16> p0v(0.0f), p1v(0.0f);
                                if (valid_mask & (1u << (2 * pr)))     p0v = es::exp2(s0 + bias);
                                if (valid_mask & (1u << (2 * pr + 1))) p1v = es::exp2(s1 + bias);
                                psum += p0v + p1v;
                                es::simd<half, 16> p0h = p0v;
                                es::simd<half, 16> p1h = p1v;
                                es::simd<half, 32> pair_h;
                                pair_h.template select<16, 2>(0) = p0h;
                                pair_h.template select<16, 2>(1) = p1h;
                                p_vnni.template select<16, 1>(pr * 16) = pair_h.template bit_cast_view<uint32_t>();
                            }
                            es::slm_block_store<uint32_t, 64>(
                                PF32_PVNNI + static_cast<uint32_t>(hg * 8 + cg8) * 256u, p_vnni, kAl16);
                            es::slm_block_store<float, 16>(
                                PF32_PSUM + static_cast<uint32_t>(hg * 8 + cg8) * 64u, psum, kAl16);
                        }
                        es::barrier();

#pragma unroll
                        for (int g = 0; g < 8; ++g) {
                            l_run += es::slm_block_load<float, 16>(
                                PF32_PSUM + static_cast<uint32_t>(hg * 8 + g) * 64u, kAl16);
                        }

                        // Step C (Phase 3): P.V Accumulation from SLM K8/DK/PVNNI (ZERO global loads, ALL 32 threads active!).
#pragma unroll 1
                        for (int cg = 0; cg < 4; ++cg) {
                            es::simd<uint32_t, 8> dkw = es::slm_block_load<uint32_t, 8>(
                                PF32_DK + static_cast<uint32_t>(lid * 64 + cg * 16) * 2u, kAl16);
                            es::simd<uint16_t, 16> dk16 = dkw.template bit_cast_view<uint16_t>();
                            es::simd<float, 16> dk = fp16_to_f32_safe<16>(dk16);
                            const float smax = es::hmax<float>(es::simd<float, 16>(es::abs(dk)));
                            if (smax <= 0.0f) continue;

                            es::simd<uint32_t, 128> vw;
                            const uint32_t koff = PF32_K8 + static_cast<uint32_t>(lid * 64 + cg * 16) * 32u;
                            vw.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(koff, kAl16);
                            vw.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(koff + 256u, kAl16);
                            es::simd<int8_t, 512> v_i8 = vw.template bit_cast_view<int8_t>();

                            const float inv_s = 1.0f / smax;
                            es::simd<half, 16> dkn = es::simd<float, 16>(dk * inv_s);
                            es::simd<uint32_t, 128> p_raw;
                            const uint32_t poff = PF32_PVNNI + static_cast<uint32_t>(hg * 4 + cg) * 512u;
                            p_raw.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(poff, kAl16);
                            p_raw.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(poff + 256u, kAl16);
                            es::simd<half, 256> p_h = p_raw.template bit_cast_view<half>();
#pragma unroll
                            for (int pr = 0; pr < 8; ++pr) {
                                const half s0 = dkn[2 * pr];
                                const half s1 = dkn[2 * pr + 1];
                                p_h.template select<16, 2>(pr * 32)     *= s0;
                                p_h.template select<16, 2>(pr * 32 + 1) *= s1;
                            }
                            mla_vchunk_dpas(v_i8, 0,  p_h, smax, acc0);
                            mla_vchunk_dpas(v_i8, 8,  p_h, smax, acc1);
                            mla_vchunk_dpas(v_i8, 16, p_h, smax, acc2);
                            mla_vchunk_dpas(v_i8, 24, p_h, smax, acc3);
                        }
                        es::barrier();
                    }

                    es::simd<float, 16> inv_l(0.0f);
                    inv_l.merge(es::inv(l_run), l_run > 0.0f);
                    for (int h_i = 0; h_i < 16; ++h_i) {
                        const float il = inv_l[h_i];
                        es::simd<float, 32> v32;
                        v32.template select<8, 1>(0)  = acc0.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(8)  = acc1.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(16) = acc2.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(24) = acc3.template select<8, 16>(h_i) * il;
                        es::simd<half, 32> vh = v32;
                        half* dst = ctx + (static_cast<size_t>(t) * a.NH + head0 + h_i) * MLA_KV_LORA + lid * 32;
                        es::block_store<half, 32>(dst, vh);
                    }
                });
        });
        g_mla_q8_launches.fetch_add(1, std::memory_order_relaxed);
        g_mla_q8_pf_fast.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // ARCH-21 Fast Prefill Q8_0 Sparse MLA (`M >= 16, splits == 1, !d_step, tree.n == 0`):
    // Uses per-32-block 8-bit Q x 8-bit K single s8x8 DPAS (2x fewer Q.K DPAS & SLM loads, 17.5 KiB SLM -> +50% occupancy!),
    // while keeping decode/verify (M <= 8 / d_step) 100% on 16-bit hi/lo for 64/64 bit-exact parity!
    if (a.M >= 16 && splits == 1 && d_step == nullptr && a.tree.n == 0) {
        constexpr uint32_t PF_Q8    = 0u;      // 16 blocks * 512 B = 8,192 B
        constexpr uint32_t PF_DQ    = 8192u;   // 16 blocks * 64 B  = 1,024 B
        constexpr uint32_t PF_QROPE = 9216u;   // 4 blocks * 512 B  = 2,048 B
        constexpr uint32_t PF_PVNNI = 11264u;  // 64 pairs * 64 B   = 4,096 B
        constexpr uint32_t PF_MBLK  = 15360u;  // 16 thr * 64 B     = 1,024 B
        constexpr uint32_t PF_PSUM  = 16384u;  // 16 thr * 64 B     = 1,024 B
        constexpr uint32_t PF_SLOTS = 17408u;  // 128 ints * 4 B    = 512 B
        constexpr uint32_t kPfSlm   = 17920u;  // 17.5 KiB -> 6 WGs / Xe2 core!

        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4MlaQ8AttendPf>(
                sycl::nd_range<1>(total_wgs * 16u, 16u),
#if HY4_MLAV2_GRF_PROP
                props,
#endif
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    es::slm_init<kPfSlm>();
                    const int wg = static_cast<int>(it.get_group(0));
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const int ht = wg % nht;
                    const int t = wg / nht;
                    const int head0 = ht * 16;
                    const int pos = a.p0 + t;

                    const float qs = a.scale * kLog2e;
                    {
                        es::simd<uint32_t, 128> wq(0u);
                        es::simd<float, 16> dq(0.0f);
                        for (int h_i = 0; h_i < 16; ++h_i) {
                            const half* qp = qa + (static_cast<size_t>(t) * a.NH + head0 + h_i) * MLA_ROW + tid * 32;
                            es::simd<half, 32> qh = es::block_load<half, 32>(qp);
                            es::simd<float, 32> qf = qh;
                            const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(qf)));
                            const float d = amax * (1.0f / 127.0f);
                            const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                            es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(qf * inv_d));
                            qi = es::min<int>(es::max<int>(qi, es::simd<int, 32>(-127)), es::simd<int, 32>(127));
                            es::simd<int8_t, 32> q8 = es::convert<int8_t>(qi);
                            wq.template select<8, 16>(h_i) = q8.template bit_cast_view<uint32_t>();
                            dq[h_i] = d * qs;
                        }
                        es::slm_block_store<uint32_t, 64>(PF_Q8 + static_cast<uint32_t>(tid) * 512u,
                                                          wq.template select<64, 1>(0), kAl16);
                        es::slm_block_store<uint32_t, 64>(PF_Q8 + static_cast<uint32_t>(tid) * 512u + 256u,
                                                          wq.template select<64, 1>(64), kAl16);
                        es::slm_block_store<float, 16>(PF_DQ + static_cast<uint32_t>(tid) * 64u, dq, kAl16);
                    }
                    if (tid < 4) {
                        es::simd<uint32_t, 128> qr(0u);
                        for (int h_i = 0; h_i < 16; ++h_i) {
                            const half* rp = qa + (static_cast<size_t>(t) * a.NH + head0 + h_i) * MLA_ROW + MLA_KV_LORA + tid * 16;
                            es::simd<half, 16> rh = es::block_load<half, 16>(rp);
                            es::simd<float, 16> rf = rh;
                            es::simd<half, 16> rs = es::simd<float, 16>(rf * qs);
                            qr.template select<8, 16>(h_i) = rs.template bit_cast_view<uint32_t>();
                        }
                        es::slm_block_store<uint32_t, 64>(PF_QROPE + static_cast<uint32_t>(tid) * 512u,
                                                          qr.template select<64, 1>(0), kAl16);
                        es::slm_block_store<uint32_t, 64>(PF_QROPE + static_cast<uint32_t>(tid) * 512u + 256u,
                                                          qr.template select<64, 1>(64), kAl16);
                    }
                    es::barrier();

                    int lo = 0, nkeys = 0;
                    if (a.mode == MLA_CAUSAL) {
                        lo = 0; nkeys = pos + 1;
                    } else if (a.mode == MLA_WINDOW) {
                        lo = (pos + 1 > a.window) ? (pos + 1 - a.window) : 0;
                        nkeys = pos + 1 - lo;
                    } else {
                        nkeys = a.nkeys[t];
                    }

                    es::simd<float, 16> m_run(kMasked);
                    es::simd<float, 16> l_run(0.0f);
                    if (sinks) {
                        es::simd<float, 16> sk = es::block_load<float, 16>(sinks + head0);
                        m_run = sk * kLog2e;
                        l_run = 32768.0f;
                    }
                    es::simd<float, 128> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);

                    for (int c0 = 0; c0 < nkeys; c0 += 128) {
                        es::simd<int32_t, 8> my_slots(-1);
                        bool any_valid = false;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int j = c0 + tid * 8 + r;
                            if (j < nkeys) {
                                int lp = (a.mode == MLA_CAUSAL) ? j
                                       : (a.mode == MLA_WINDOW) ? (lo + j)
                                       : a.keys[static_cast<size_t>(t) * a.kmax + j];
                                if (lp >= 0) {
                                    my_slots[r] = (a.ring > 0) ? (lp % a.ring) : lp;
                                    any_valid = true;
                                }
                            }
                        }
                        es::slm_block_store<int32_t, 8>(PF_SLOTS + static_cast<uint32_t>(tid) * 32u, my_slots, kAl16);

                        es::simd<float, 128> sc(0.0f);
                        if (any_valid) {
#pragma unroll 1
                            for (int b = 0; b < 16; ++b) {
                                es::simd<int8_t, 256> ki8(0);
                                es::simd<uint16_t, 8> dk16(0u);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const int sl = my_slots[r];
                                    if (sl >= 0) {
                                        const uint8_t* blk = cache + static_cast<size_t>(sl) * kMlaQ8SlotBytes + static_cast<size_t>(b) * 34u;
                                        dk16[r] = ld_u16_le(blk);
                                        ki8.template select<32, 1>(r * 32) = ld32_q8_bytes(blk + 2);
                                    }
                                }
                                es::simd<float, 8> dk = fp16_to_f32_safe<8>(dk16);
                                es::simd<uint32_t, 128> wtmp;
                                wtmp.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(PF_Q8 + static_cast<uint32_t>(b) * 512u, kAl16);
                                wtmp.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(PF_Q8 + static_cast<uint32_t>(b) * 512u + 256u, kAl16);
                                es::simd<int, 128> z = xmx::dpas<8, 8, int, int, uint32_t, int8_t,
                                                                 xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
                                    es::simd<int, 128>(0), wtmp, ki8);
                                es::simd<float, 16> dq = es::slm_block_load<float, 16>(PF_DQ + static_cast<uint32_t>(b) * 64u, kAl16);
                                es::simd<float, 128> zf = z;
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float dkr = dk[r];
                                    sc.template select<16, 1>(r * 16) += zf.template select<16, 1>(r * 16) * (dq * dkr);
                                }
                            }
#pragma unroll 1
                            for (int rb = 0; rb < 4; ++rb) {
                                es::simd<half, 128> kr(0.0f);
#pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const int sl = my_slots[r];
                                    if (sl >= 0) {
                                        const half* rp = reinterpret_cast<const half*>(
                                            cache + static_cast<size_t>(sl) * kMlaQ8SlotBytes + kMlaQ8RopeOffset) + rb * 16;
                                        kr.template select<16, 1>(r * 16) = es::block_load<half, 16>(rp);
                                    }
                                }
                                es::simd<uint32_t, 128> qr;
                                qr.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(PF_QROPE + static_cast<uint32_t>(rb) * 512u, kAl16);
                                qr.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(PF_QROPE + static_cast<uint32_t>(rb) * 512u + 256u, kAl16);
                                es::simd<half, 256> qr_h = qr.template bit_cast_view<half>();
                                sc = xmx::dpas<8, 8, float, float, half, half>(sc, qr_h, kr);
                            }
                        }

                        es::simd<float, 16> top16(kMasked);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            es::simd<float, 16> sr = (my_slots[r] >= 0)
                                                         ? es::simd<float, 16>(sc.template select<16, 1>(r * 16))
                                                         : es::simd<float, 16>(kMasked);
                            sc.template select<16, 1>(r * 16) = sr;
                            top16 = es::max<float>(top16, sr);
                        }
                        es::slm_block_store<float, 16>(PF_MBLK + static_cast<uint32_t>(tid) * 64u, top16, kAl16);
                        es::barrier();

                        es::simd<float, 16> m_new = m_run;
#pragma unroll
                        for (int b = 0; b < 16; ++b) {
                            m_new = es::max<float>(m_new, es::slm_block_load<float, 16>(PF_MBLK + static_cast<uint32_t>(b) * 64u, kAl16));
                        }
                        es::simd<float, 16> alpha(0.0f);
                        alpha.merge(es::exp2(m_run - m_new), m_run > (kMasked * 0.5f));
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            acc0.template select<16, 1>(r * 16) *= alpha;
                            acc1.template select<16, 1>(r * 16) *= alpha;
                            acc2.template select<16, 1>(r * 16) *= alpha;
                            acc3.template select<16, 1>(r * 16) *= alpha;
                        }
                        l_run *= alpha;
                        m_run = m_new;

                        es::simd<float, 16> bias = -m_new + 15.0f;
                        es::simd<float, 16> psum(0.0f);
                        es::simd<uint32_t, 64> p_vnni(0u);
#pragma unroll
                        for (int pr = 0; pr < 4; ++pr) {
                            es::simd<float, 16> s0 = sc.template select<16, 1>((2 * pr) * 16);
                            es::simd<float, 16> s1 = sc.template select<16, 1>((2 * pr + 1) * 16);
                            es::simd<float, 16> p0v(0.0f), p1v(0.0f);
                            if (my_slots[2 * pr] >= 0) p0v = es::exp2(s0 + bias);
                            if (my_slots[2 * pr + 1] >= 0) p1v = es::exp2(s1 + bias);
                            psum += p0v + p1v;
                            es::simd<half, 16> p0h = p0v;
                            es::simd<half, 16> p1h = p1v;
                            es::simd<half, 32> pair_h;
                            pair_h.template select<16, 2>(0) = p0h;
                            pair_h.template select<16, 2>(1) = p1h;
                            p_vnni.template select<16, 1>(pr * 16) = pair_h.template bit_cast_view<uint32_t>();
                        }
                        es::slm_block_store<uint32_t, 64>(PF_PVNNI + static_cast<uint32_t>(tid) * 256u, p_vnni, kAl16);
                        es::slm_block_store<float, 16>(PF_PSUM + static_cast<uint32_t>(tid) * 64u, psum, kAl16);
                        es::barrier();

#pragma unroll
                        for (int b = 0; b < 16; ++b) {
                            l_run += es::slm_block_load<float, 16>(PF_PSUM + static_cast<uint32_t>(b) * 64u, kAl16);
                        }

#pragma unroll 1
                        for (int cg = 0; cg < 8; ++cg) {
                            es::simd<int32_t, 16> gslots = es::slm_block_load<int32_t, 16>(
                                PF_SLOTS + static_cast<uint32_t>(cg) * 64u, kAl16);
                            es::simd<uint16_t, 16> dk16(0u);
                            es::simd<int8_t, 512> v_i8(0);
                            bool grp_valid = false;
#pragma unroll
                            for (int ci = 0; ci < 16; ++ci) {
                                const int sl = gslots[ci];
                                if (sl >= 0) {
                                    const uint8_t* blk = cache + static_cast<size_t>(sl) * kMlaQ8SlotBytes + static_cast<size_t>(tid) * 34u;
                                    dk16[ci] = ld_u16_le(blk);
                                    v_i8.template select<32, 1>(ci * 32) = ld32_q8_bytes(blk + 2);
                                    grp_valid = true;
                                }
                            }
                            if (!grp_valid) continue;
                            es::simd<float, 16> dk = fp16_to_f32_safe<16>(dk16);
                            const float smax = es::hmax<float>(es::simd<float, 16>(es::abs(dk)));
                            if (smax <= 0.0f) continue;
                            const float inv_s = 1.0f / smax;
                            es::simd<half, 16> dkn = es::simd<float, 16>(dk * inv_s);
                            es::simd<uint32_t, 128> p_raw;
                            p_raw.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(PF_PVNNI + static_cast<uint32_t>(cg) * 512u, kAl16);
                            p_raw.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(PF_PVNNI + static_cast<uint32_t>(cg) * 512u + 256u, kAl16);
                            es::simd<half, 256> p_h = p_raw.template bit_cast_view<half>();
#pragma unroll
                            for (int pr = 0; pr < 8; ++pr) {
                                const half s0 = dkn[2 * pr];
                                const half s1 = dkn[2 * pr + 1];
                                p_h.template select<16, 2>(pr * 32)     *= s0;
                                p_h.template select<16, 2>(pr * 32 + 1) *= s1;
                            }
                            mla_vchunk_dpas(v_i8, 0,  p_h, smax, acc0);
                            mla_vchunk_dpas(v_i8, 8,  p_h, smax, acc1);
                            mla_vchunk_dpas(v_i8, 16, p_h, smax, acc2);
                            mla_vchunk_dpas(v_i8, 24, p_h, smax, acc3);
                        }
                        es::barrier();
                    }

                    es::simd<float, 16> inv_l(0.0f);
                    inv_l.merge(es::inv(l_run), l_run > 0.0f);
                    for (int h_i = 0; h_i < 16; ++h_i) {
                        const float il = inv_l[h_i];
                        es::simd<float, 32> v32;
                        v32.template select<8, 1>(0)  = acc0.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(8)  = acc1.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(16) = acc2.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(24) = acc3.template select<8, 16>(h_i) * il;
                        es::simd<half, 32> vh = v32;
                        half* dst = ctx + (static_cast<size_t>(t) * a.NH + head0 + h_i) * MLA_KV_LORA + tid * 32;
                        es::block_store<half, 32>(dst, vh);
                    }
                });
        });
        g_mla_q8_launches.fetch_add(1, std::memory_order_relaxed);
        g_mla_q8_pf_fast.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4MlaQ8Attend>(
            sycl::nd_range<1>(total_wgs * 16u, 16u),
#if HY4_MLAV2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmTotal>();
                const int wg = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));  // 0..15
                const int sp = wg % splits;
                const int rem = wg / splits;
                const int ht = rem % nht;
                const int t = rem / nht;
                const int head0 = ht * 16;

                const int p0 = d_step ? (use_dfly_a ? d_step->a : d_step->p0) : a.p0;
                const TreePos tp = (!use_dfly_a && d_step && d_step->tree_on) ? d_step->tree : a.tree;
                const int pos = p0 + (tp.n > 0 ? static_cast<int>(tp.depth[t]) : t);

                // Step 0: Pack 16 query heads into SLM once per WG!
                // Thread `tid` packs latent Q8 block `b = tid` (32 dims) across all 16 heads into 16-bit hi/lo DPAS B-tiles.
                const float qs = a.scale * kLog2e;
                {
                    es::simd<uint32_t, 128> whi(0u), wlo(0u);
                    es::simd<float, 16> dq(0.0f);
                    for (int h_i = 0; h_i < 16; ++h_i) {
                        const half* qp = qa + (static_cast<size_t>(t) * a.NH + head0 + h_i) * MLA_ROW + tid * 32;
                        es::simd<half, 32> qh = es::block_load<half, 32>(qp);
                        es::simd<float, 32> qf = qh;
                        const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(qf)));
                        const float d = amax * (1.0f / 32767.0f);
                        const float inv_d = (amax > 1e-30f) ? (32767.0f / amax) : 0.0f;
                        es::simd<int, 32> qi = es::rnde<float>(es::simd<float, 32>(qf * inv_d));
                        qi = es::min<int>(es::max<int>(qi, es::simd<int, 32>(-32767)), es::simd<int, 32>(32767));
                        es::simd<int8_t, 32> hi8 = es::convert<int8_t>(qi >> 8);
                        es::simd<uint8_t, 32> lo8 = es::convert<uint8_t>(qi & 255);
                        whi.template select<8, 16>(h_i) = hi8.template bit_cast_view<uint32_t>();
                        wlo.template select<8, 16>(h_i) = lo8.template bit_cast_view<uint32_t>();
                        dq[h_i] = d * qs;
                    }
                    es::slm_block_store<uint32_t, 64>(OFF_QHI + static_cast<uint32_t>(tid) * 512u,
                                                      whi.template select<64, 1>(0), kAl16);
                    es::slm_block_store<uint32_t, 64>(OFF_QHI + static_cast<uint32_t>(tid) * 512u + 256u,
                                                      whi.template select<64, 1>(64), kAl16);
                    es::slm_block_store<uint32_t, 64>(OFF_QLO + static_cast<uint32_t>(tid) * 512u,
                                                      wlo.template select<64, 1>(0), kAl16);
                    es::slm_block_store<uint32_t, 64>(OFF_QLO + static_cast<uint32_t>(tid) * 512u + 256u,
                                                      wlo.template select<64, 1>(64), kAl16);
                    es::slm_block_store<float, 16>(OFF_DQ + static_cast<uint32_t>(tid) * 64u, dq, kAl16);
                }
                // Threads 0..3 pack 64 RoPE dims (4 blocks of 16 halves) in VNNI-2 DPAS B-layout, pre-scaled by `scale * log2e`.
                if (tid < 4) {
                    es::simd<uint32_t, 128> qr(0u);
                    for (int h_i = 0; h_i < 16; ++h_i) {
                        const half* rp = qa + (static_cast<size_t>(t) * a.NH + head0 + h_i) * MLA_ROW + MLA_KV_LORA + tid * 16;
                        es::simd<half, 16> rh = es::block_load<half, 16>(rp);
                        es::simd<float, 16> rf = rh;
                        es::simd<half, 16> rs = es::simd<float, 16>(rf * qs);
                        qr.template select<8, 16>(h_i) = rs.template bit_cast_view<uint32_t>();
                    }
                    es::slm_block_store<uint32_t, 64>(OFF_QROPE + static_cast<uint32_t>(tid) * 512u,
                                                      qr.template select<64, 1>(0), kAl16);
                    es::slm_block_store<uint32_t, 64>(OFF_QROPE + static_cast<uint32_t>(tid) * 512u + 256u,
                                                      qr.template select<64, 1>(64), kAl16);
                }
                es::barrier();

                // Determine key range [k_beg, k_end) for this split.
                int lo = 0, nkeys = 0;
                if (a.mode == MLA_CAUSAL) {
                    lo = 0; nkeys = pos + 1;
                } else if (a.mode == MLA_WINDOW) {
                    lo = (pos + 1 > a.window) ? (pos + 1 - a.window) : 0;
                    nkeys = pos + 1 - lo;
                } else {
                    nkeys = a.nkeys[t];
                }
                const int per_split = (nkeys + splits - 1) / splits;
                const int k_beg = sp * per_split;
                const int k_end = (k_beg + per_split < nkeys) ? (k_beg + per_split) : nkeys;

                // Online softmax state (scores in base-2, probabilities shifted by +15 -> p in [0, 32768]!).
                // Only split 0 includes the learnable sink term so split-K merge never double-counts sinks!
                es::simd<float, 16> m_run(kMasked);
                es::simd<float, 16> l_run(0.0f);
                if (sinks && sp == 0) {
                    es::simd<float, 16> sk = es::block_load<float, 16>(sinks + head0);
                    m_run = sk * kLog2e;
                    l_run = 32768.0f;  // exp2(sink*log2e - m_run + 15.0f) = 2^15 = 32768
                }
                // Output accumulator owned by thread `tid`: 32 latent dims (4 x 8 dims) x 16 heads = 512 floats (32 GRFs)!
                es::simd<float, 128> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);

                for (int c0 = k_beg; c0 < k_end; c0 += 128) {
                    // Resolve 8 physical cache slots for thread `tid` into SLM OFF_SLOTS.
                    es::simd<int32_t, 8> my_slots(-1);
                    bool any_valid = false;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int j = c0 + tid * 8 + r;
                        if (j < k_end) {
                            int lp = (a.mode == MLA_CAUSAL) ? j
                                   : (a.mode == MLA_WINDOW) ? (lo + j)
                                   : a.keys[static_cast<size_t>(t) * a.kmax + j];
                            if (lp >= 0) {
                                if (tp.n > 0 && lp >= p0) lp = p0 + static_cast<int>(tp.anc[t][(lp - p0) & 7]);
                                my_slots[r] = (a.ring > 0) ? (lp % a.ring) : lp;
                                any_valid = true;
                            }
                        }
                    }
                    es::slm_block_store<int32_t, 8>(OFF_SLOTS + static_cast<uint32_t>(tid) * 32u, my_slots, kAl16);

                    // ---- Phase 1: Q.K Scores for 8 cells x 16 heads via 16-bit hi/lo s8/u8 XMX DPAS ----
                    es::simd<float, 128> sc(0.0f);
                    if (any_valid) {
                        // 16 latent Q8_0 blocks (512 dims)
#pragma unroll 1
                        for (int b = 0; b < 16; ++b) {
                            es::simd<int8_t, 256> ki8(0);
                            es::simd<uint16_t, 8> dk16(0u);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const int sl = my_slots[r];
                                if (sl >= 0) {
                                    const uint8_t* blk = cache + static_cast<size_t>(sl) * kMlaQ8SlotBytes + static_cast<size_t>(b) * 34u;
                                    dk16[r] = ld_u16_le(blk);
                                    ki8.template select<32, 1>(r * 32) = ld32_q8_bytes(blk + 2);
                                }
                            }
                            es::simd<float, 8> dk = fp16_to_f32_safe<8>(dk16);
                            es::simd<uint32_t, 128> wtmp;
                            wtmp.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(OFF_QHI + static_cast<uint32_t>(b) * 512u, kAl16);
                            wtmp.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(OFF_QHI + static_cast<uint32_t>(b) * 512u + 256u, kAl16);
                            es::simd<int, 128> z = xmx::dpas<8, 8, int, int, uint32_t, int8_t,
                                                             xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(
                                es::simd<int, 128>(0), wtmp, ki8);
                            wtmp.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(OFF_QLO + static_cast<uint32_t>(b) * 512u, kAl16);
                            wtmp.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(OFF_QLO + static_cast<uint32_t>(b) * 512u + 256u, kAl16);
                            z = xmx::dpas<8, 8, int, int, uint32_t, int8_t,
                                          xmx::dpas_argument_type::u8, xmx::dpas_argument_type::s8>(
                                es::simd<int, 128>(z << 8), wtmp, ki8);
                            es::simd<float, 16> dq = es::slm_block_load<float, 16>(OFF_DQ + static_cast<uint32_t>(b) * 64u, kAl16);
                            es::simd<float, 128> zf = z;
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float dkr = dk[r];
                                sc.template select<16, 1>(r * 16) += zf.template select<16, 1>(r * 16) * (dq * dkr);
                            }
                        }
                        // 64 RoPE dims (4 blocks of 16 halves via FP16 XMX DPAS)
#pragma unroll 1
                        for (int rb = 0; rb < 4; ++rb) {
                            es::simd<half, 128> kr(0.0f);
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const int sl = my_slots[r];
                                if (sl >= 0) {
                                    const half* rp = reinterpret_cast<const half*>(
                                        cache + static_cast<size_t>(sl) * kMlaQ8SlotBytes + kMlaQ8RopeOffset) + rb * 16;
                                    kr.template select<16, 1>(r * 16) = es::block_load<half, 16>(rp);
                                }
                            }
                            es::simd<uint32_t, 128> qr;
                            qr.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(OFF_QROPE + static_cast<uint32_t>(rb) * 512u, kAl16);
                            qr.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(OFF_QROPE + static_cast<uint32_t>(rb) * 512u + 256u, kAl16);
                            es::simd<half, 256> qrh = qr.template bit_cast_view<half>();
                            sc = xmx::dpas<8, 8, float, float, half, half>(sc, qrh, kr);
                        }
                    }

                    // Mask invalid cells & compute per-thread max across 8 cells.
                    es::simd<float, 16> top16(kMasked);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        es::simd<float, 16> sr = (my_slots[r] >= 0)
                                                     ? es::simd<float, 16>(sc.template select<16, 1>(r * 16))
                                                     : es::simd<float, 16>(kMasked);
                        sc.template select<16, 1>(r * 16) = sr;
                        top16 = es::max<float>(top16, sr);
                    }
                    es::slm_block_store<float, 16>(OFF_MBLK + static_cast<uint32_t>(tid) * 64u, top16, kAl16);
                    es::barrier();

                    // ---- Phase 2: Online Softmax Update & Pack FP16 P_vnni into SLM ----
                    es::simd<float, 16> m_new = m_run;
#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        es::simd<float, 16> mb = es::slm_block_load<float, 16>(OFF_MBLK + static_cast<uint32_t>(b) * 64u, kAl16);
                        m_new = es::max<float>(m_new, mb);
                    }
                    es::simd<float, 16> alpha(0.0f);
                    alpha.merge(es::exp2(m_run - m_new), m_run > (kMasked * 0.5f));
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        acc0.template select<16, 1>(r * 16) *= alpha;
                        acc1.template select<16, 1>(r * 16) *= alpha;
                        acc2.template select<16, 1>(r * 16) *= alpha;
                        acc3.template select<16, 1>(r * 16) *= alpha;
                    }
                    l_run *= alpha;
                    m_run = m_new;

                    es::simd<float, 16> bias = -m_new + 15.0f;
                    es::simd<float, 16> psum(0.0f);
                    es::simd<uint32_t, 64> p_vnni(0u);  // 4 cell pairs * 16 heads * 2 fp16
#pragma unroll
                    for (int pr = 0; pr < 4; ++pr) {
                        es::simd<float, 16> s0 = sc.template select<16, 1>((2 * pr) * 16);
                        es::simd<float, 16> s1 = sc.template select<16, 1>((2 * pr + 1) * 16);
                        es::simd<float, 16> p0v(0.0f), p1v(0.0f);
                        if (my_slots[2 * pr] >= 0) p0v = es::exp2(s0 + bias);
                        if (my_slots[2 * pr + 1] >= 0) p1v = es::exp2(s1 + bias);
                        psum += p0v + p1v;
                        es::simd<half, 16> p0h = p0v;
                        es::simd<half, 16> p1h = p1v;
                        es::simd<half, 32> pair_h;
                        pair_h.template select<16, 2>(0) = p0h;
                        pair_h.template select<16, 2>(1) = p1h;
                        p_vnni.template select<16, 1>(pr * 16) = pair_h.template bit_cast_view<uint32_t>();
                    }
                    es::slm_block_store<uint32_t, 64>(OFF_PVNNI + static_cast<uint32_t>(tid) * 256u, p_vnni, kAl16);
                    es::slm_block_store<float, 16>(OFF_PSUM + static_cast<uint32_t>(tid) * 64u, psum, kAl16);
                    es::barrier();

#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        l_run += es::slm_block_load<float, 16>(OFF_PSUM + static_cast<uint32_t>(b) * 64u, kAl16);
                    }

                    // ---- Phase 3: P.V Accumulation via FP16 XMX DPAS (Thread `tid` owns Q8_0 block `b = tid` = 32 dims!) ----
                    // Processes 8 groups of 16 cells (= 128 cells); 4x dpas<8,8,fp16> per 16 cells = ALL 32 dims x 16 heads!
#pragma unroll 1
                    for (int cg = 0; cg < 8; ++cg) {
                        es::simd<int32_t, 16> gslots = es::slm_block_load<int32_t, 16>(
                            OFF_SLOTS + static_cast<uint32_t>(cg) * 64u, kAl16);
                        es::simd<uint16_t, 16> dk16(0u);
                        es::simd<int8_t, 512> v_i8(0);  // [16 cells][32 dims]
                        bool grp_valid = false;
#pragma unroll
                        for (int ci = 0; ci < 16; ++ci) {
                            const int sl = gslots[ci];
                            if (sl >= 0) {
                                const uint8_t* blk = cache + static_cast<size_t>(sl) * kMlaQ8SlotBytes + static_cast<size_t>(tid) * 34u;
                                dk16[ci] = ld_u16_le(blk);
                                v_i8.template select<32, 1>(ci * 32) = ld32_q8_bytes(blk + 2);
                                grp_valid = true;
                            }
                        }
                        if (!grp_valid) continue;

                        es::simd<float, 16> dk = fp16_to_f32_safe<16>(dk16);
                        const float smax = es::hmax<float>(es::simd<float, 16>(es::abs(dk)));
                        if (smax <= 0.0f) continue;
                        const float inv_s = 1.0f / smax;
                        es::simd<half, 16> dkn = es::simd<float, 16>(dk * inv_s);  // in [-1.0, +1.0] -> p * dkn in [-32768, +32768] exact FP16!

                        // Load P_vnni [8 cell pairs][16 heads][2 fp16] and scale each cell pair by dkn[2*pr], dkn[2*pr+1].
                        es::simd<uint32_t, 128> p_raw;
                        p_raw.template select<64, 1>(0)  = es::slm_block_load<uint32_t, 64>(OFF_PVNNI + static_cast<uint32_t>(cg) * 512u, kAl16);
                        p_raw.template select<64, 1>(64) = es::slm_block_load<uint32_t, 64>(OFF_PVNNI + static_cast<uint32_t>(cg) * 512u + 256u, kAl16);
                        es::simd<half, 256> p_h = p_raw.template bit_cast_view<half>();
#pragma unroll
                        for (int pr = 0; pr < 8; ++pr) {
                            const half s0 = dkn[2 * pr];
                            const half s1 = dkn[2 * pr + 1];
                            p_h.template select<16, 2>(pr * 32)     *= s0;
                            p_h.template select<16, 2>(pr * 32 + 1) *= s1;
                        }

                        // Transpose 4 chunks of 8 dims x 16 cells into FP16 DPAS A-operands and fire 4x dpas<8,8,fp16>!
                        mla_vchunk_dpas(v_i8, 0,  p_h, smax, acc0);
                        mla_vchunk_dpas(v_i8, 8,  p_h, smax, acc1);
                        mla_vchunk_dpas(v_i8, 16, p_h, smax, acc2);
                        mla_vchunk_dpas(v_i8, 24, p_h, smax, acc3);
                    }
                    es::barrier();
                }

                // Epilogue: single-split writes directly to `ctx[t, head0..+15, tid*32..+31]`;
                // multi-split writes partial `(m_run, l_run, acc)` to workspace for non-blocking merge kernel!
                if (splits == 1) {
                    es::simd<float, 16> inv_l(0.0f);
                    inv_l.merge(es::inv(l_run), l_run > 0.0f);
                    // Direct clean per-head store: each thread `tid` owns 32 contiguous dims `tid*32 .. tid*32+31` of EVERY head!
                    for (int h_i = 0; h_i < 16; ++h_i) {
                        const float il = inv_l[h_i];
                        es::simd<float, 32> v32;
                        v32.template select<8, 1>(0)  = acc0.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(8)  = acc1.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(16) = acc2.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(24) = acc3.template select<8, 16>(h_i) * il;
                        es::simd<half, 32> vh = v32;
                        half* dst = ctx + (static_cast<size_t>(t) * a.NH + head0 + h_i) * MLA_KV_LORA + tid * 32;
                        es::block_store<half, 32>(dst, vh);
                    }
                } else {
                    uint8_t* p_out = part_buf + (static_cast<size_t>(t * nht + ht) * splits + sp) * kMlaPartStride;
                    if (tid == 0) {
                        es::block_store<float, 16>(reinterpret_cast<float*>(p_out), m_run);
                        es::block_store<float, 16>(reinterpret_cast<float*>(p_out + 64u), l_run);
                    }
                    float* acc_dst = reinterpret_cast<float*>(p_out + 128u) + static_cast<size_t>(tid) * 512u;
                    es::block_store<float, 64>(acc_dst + 0,   acc0.template select<64, 1>(0));
                    es::block_store<float, 64>(acc_dst + 64,  acc0.template select<64, 1>(64));
                    es::block_store<float, 64>(acc_dst + 128, acc1.template select<64, 1>(0));
                    es::block_store<float, 64>(acc_dst + 192, acc1.template select<64, 1>(64));
                    es::block_store<float, 64>(acc_dst + 256, acc2.template select<64, 1>(0));
                    es::block_store<float, 64>(acc_dst + 320, acc2.template select<64, 1>(64));
                    es::block_store<float, 64>(acc_dst + 384, acc3.template select<64, 1>(0));
                    es::block_store<float, 64>(acc_dst + 448, acc3.template select<64, 1>(64));
                }
            });
    });
    g_mla_q8_launches.fetch_add(1, std::memory_order_relaxed);

    if (splits > 1) {
        const size_t merge_wgs = static_cast<size_t>(a.M) * nht;
        q.submit([&](sycl::handler& h) {
            h.parallel_for<KHy4MlaQ8Merge>(
                sycl::nd_range<1>(merge_wgs * 16u, 16u),
#if HY4_MLAV2_GRF_PROP
                props,
#endif
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    const int wg = static_cast<int>(it.get_group(0));
                    const int tid = static_cast<int>(it.get_local_id(0));  // owns 32 dims
                    const int ht = wg % nht;
                    const int t = wg / nht;
                    const int head0 = ht * 16;

                    es::simd<float, 16> m_max(kMasked);
                    for (int sp = 0; sp < splits; ++sp) {
                        const uint8_t* p_in = part_buf + (static_cast<size_t>(t * nht + ht) * splits + sp) * kMlaPartStride;
                        es::simd<float, 16> ms = es::block_load<float, 16>(reinterpret_cast<const float*>(p_in));
                        m_max = es::max<float>(m_max, ms);
                    }
                    es::simd<float, 16> l_tot(0.0f);
                    es::simd<float, 128> acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
                    for (int sp = 0; sp < splits; ++sp) {
                        const uint8_t* p_in = part_buf + (static_cast<size_t>(t * nht + ht) * splits + sp) * kMlaPartStride;
                        es::simd<float, 16> ms = es::block_load<float, 16>(reinterpret_cast<const float*>(p_in));
                        es::simd<float, 16> ls = es::block_load<float, 16>(reinterpret_cast<const float*>(p_in + 64u));
                        es::simd<float, 16> f(0.0f);
                        f.merge(es::exp2(ms - m_max), ms > (kMasked * 0.5f));
                        l_tot += ls * f;
                        const float* src = reinterpret_cast<const float*>(p_in + 128u) + static_cast<size_t>(tid) * 512u;
                        mla_merge_add_blk(src, 0,   f, acc0);
                        mla_merge_add_blk(src, 128, f, acc1);
                        mla_merge_add_blk(src, 256, f, acc2);
                        mla_merge_add_blk(src, 384, f, acc3);
                    }
                    es::simd<float, 16> inv_l(0.0f);
                    inv_l.merge(es::inv(l_tot), l_tot > 0.0f);
                    for (int h_i = 0; h_i < 16; ++h_i) {
                        const float il = inv_l[h_i];
                        es::simd<float, 32> v32;
                        v32.template select<8, 1>(0)  = acc0.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(8)  = acc1.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(16) = acc2.template select<8, 16>(h_i) * il;
                        v32.template select<8, 1>(24) = acc3.template select<8, 16>(h_i) * il;
                        es::simd<half, 32> vh = v32;
                        half* dst = ctx + (static_cast<size_t>(t) * a.NH + head0 + h_i) * MLA_KV_LORA + tid * 32;
                        es::block_store<half, 32>(dst, vh);
                    }
                });
        });
        g_mla_q8_merges.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

// -----------------------------------------------------------------------------
// 2. XMX DPAS Sparse Indexer Scorer (Replaces Scalar `score_dev_impl` for T=1..8 & Prefill!)
//    * 1 WG of 8 ESIMD threads = 128 pooled keys/WG, sharing `iq[t][16][128]` in SLM (4 KiB!).
//    * Each thread scores 16 pools x 16 heads via 16x FP16 `dpas<8,8>` -> GRF128, 0 B spills!
//    * Supports both eager (`d_step == nullptr`) AND fixed-grid `command_graph` (`d_step != nullptr`) + Tree-8!
// -----------------------------------------------------------------------------
bool indexer_score_xmx_v2(sycl::queue& q,
                          const half* iq, const float* hw,
                          const half* pooled, const half* tmp_pooled,
                          float* sc, int p0_host, int G_host,
                          TreePos tp_host, const StepParams* d_step,
                          int ldS, float hscale, int T) {
    if (!iq || !hw || !pooled || !sc || T <= 0 || ldS <= 0) return false;
    // Fixed grid when d_step != nullptr (command_graph replayable up to 128K context); exact grid otherwise!
    constexpr int kFixedWgPerTok = 128;  // 128 WGs * 128 pools = 16,384 pools/pass (2 passes @ 128K = 32,768 pools!)
    const int nb_per_tok = d_step ? kFixedWgPerTok : std::max(1, (G_host + 127) / 128);

#if HY4_MLAV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4IdxScoreXmx>(
            sycl::nd_range<1>(static_cast<size_t>(T) * nb_per_tok * 8u, 8u),
#if HY4_MLAV2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                // SLM: [0..4095] iq[16][128] FP16 (4 KiB), [4096..4159] hw_scaled[16] FP32 (64 B)
                es::slm_init<4160>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lt = static_cast<int>(it.get_local_id(0));  // 0..7
                const int t = wg / nb_per_tok;
                const int gb0 = wg % nb_per_tok;

                const int p0 = d_step ? d_step->p0 : p0_host;
                const bool tree_on = d_step ? (d_step->tree_on != 0) : (tp_host.n > 0);
                const TreePos tp = d_step ? d_step->tree : tp_host;
                int G = G_host;
                if (d_step) {
                    int max_d = T - 1;
                    if (tree_on) {
                        max_d = 0;
                        for (int i = 0; i < tp.n; ++i) max_d = (static_cast<int>(tp.depth[i]) > max_d) ? static_cast<int>(tp.depth[i]) : max_d;
                    }
                    G = (p0 + max_d + 1) >> 2;
                    if (G < 1) G = 1;
                }
                const int nb_need = (G + 127) >> 7;
                if (gb0 >= nb_need) return;

                // Cooperatively stage iq[t][16][128] (2048 halves = 256 halves/thread = 128 dwords/thread) into SLM.
                const uint32_t* iq_u32 = reinterpret_cast<const uint32_t*>(iq + static_cast<size_t>(t) * 2048u);
                es::simd<uint32_t, 64> q0 = es::block_load<uint32_t, 64>(iq_u32 + lt * 128);
                es::simd<uint32_t, 64> q1 = es::block_load<uint32_t, 64>(iq_u32 + lt * 128 + 64);
                es::slm_block_store<uint32_t, 64>(static_cast<uint32_t>(lt) * 512u, q0, kAl16);
                es::slm_block_store<uint32_t, 64>(static_cast<uint32_t>(lt) * 512u + 256u, q1, kAl16);
                if (lt == 0) {
                    es::simd<float, 16> hwv = es::block_load<float, 16>(hw + static_cast<size_t>(t) * 16u) * hscale;
                    es::slm_block_store<float, 16>(4096u, hwv, kAl16);
                }
                es::barrier();

                es::simd<float, 16> hwv = es::slm_block_load<float, 16>(4096u, kAl16);
                const int g0_tree = p0 >> 2;
                const int grp = (p0 + (tree_on ? static_cast<int>(tp.depth[t]) : t)) >> 2;

                for (int gb = gb0; gb < nb_need; gb += nb_per_tok) {
                    const int gbase = gb * 128 + lt * 16;
                    if (gbase >= G) break;
                    if (gbase >= grp) {
                        es::simd<float, 16> ninf(-INFINITY);
                        if (gbase + 16 <= G) {
                            es::block_store<float, 16>(sc + static_cast<size_t>(t) * ldS + gbase, ninf);
                        } else {
                            for (int i = 0; i < G - gbase; ++i) sc[static_cast<size_t>(t) * ldS + gbase + i] = -INFINITY;
                        }
                        continue;
                    }

                    // 2 accumulator tiles: [heads 0..7 x 16 pools] and [heads 8..15 x 16 pools]
                    es::simd<float, 128> acc_lo(0.0f), acc_hi(0.0f);
#pragma unroll 1
                    for (int k = 0; k < 128; k += 16) {
                        // Load 16 pools x 16 halves -> VNNI-2 B-operand [8 k-pairs][16 pools][2 fp16]
                        es::simd<uint32_t, 128> b_vnni(0u);
#pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            const int gg = gbase + p;
                            if (gg < grp && gg < G) {
                                const half* pr = (tree_on && tmp_pooled && gg >= g0_tree)
                                                     ? (tmp_pooled + static_cast<size_t>(t * 2 + (gg - g0_tree)) * 128u + k)
                                                     : (pooled + static_cast<size_t>(gg) * 128u + k);
                                es::simd<uint32_t, 8> kw = es::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(pr));
                                b_vnni.template select<8, 16>(p) = kw;
                            }
                        }
                        es::simd<half, 256> bh = b_vnni.template bit_cast_view<half>();

                        // Load A0 = iq[0..7][k..k+15], A1 = iq[8..15][k..k+15] from SLM
                        es::simd<half, 128> a0, a1;
#pragma unroll
                        for (int hh = 0; hh < 8; ++hh) {
                            a0.template select<16, 1>(hh * 16) = es::slm_block_load<half, 16>(
                                static_cast<uint32_t>((hh * 128 + k) * 2), kAl16);
                            a1.template select<16, 1>(hh * 16) = es::slm_block_load<half, 16>(
                                static_cast<uint32_t>(((hh + 8) * 128 + k) * 2), kAl16);
                        }
                        acc_lo = xmx::dpas<8, 8, float, float, half, half>(acc_lo, bh, a0);
                        acc_hi = xmx::dpas<8, 8, float, float, half, half>(acc_hi, bh, a1);
                    }

                    // ReLU + head-weighted sum across 16 heads in SIMD16 registers!
                    es::simd<float, 16> res(0.0f);
#pragma unroll
                    for (int hh = 0; hh < 8; ++hh) {
                        es::simd<float, 16> d0 = es::max<float>(es::simd<float, 16>(acc_lo.template select<16, 1>(hh * 16)), es::simd<float, 16>(0.0f));
                        es::simd<float, 16> d1 = es::max<float>(es::simd<float, 16>(acc_hi.template select<16, 1>(hh * 16)), es::simd<float, 16>(0.0f));
                        const float w0 = hwv[hh];
                        const float w1 = hwv[hh + 8];
                        res += d0 * w0 + d1 * w1;
                    }
                    es::simd<int, 16> g_idx(gbase, 1);
                    res.merge(es::simd<float, 16>(-INFINITY), g_idx >= grp);
                    if (gbase + 16 <= G) {
                        es::block_store<float, 16>(sc + static_cast<size_t>(t) * ldS + gbase, res);
                    } else {
                        for (int i = 0; i < G - gbase; ++i) sc[static_cast<size_t>(t) * ldS + gbase + i] = res[i];
                    }
                }
            });
    });
    g_idx_xmx_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// -----------------------------------------------------------------------------
// 3. Fast Vectorized BF16 XMX `lm_head` & Router GEMM/GEMV (GRF128, 0 B Spills!)
//    * Prefill/Batch (M >= 8): 64M x 128N WG, PANEL_N=8 L2 swizzle, `load_2d` VNNI-2 BF16 XMX DPAS, 0 SLM, 0 barriers!
//    * Decode/Verify (M = 1..8): Native BF16 `dpas<8, R>` reading 708 MiB `output.weight` ONCE with L1-streaming hints!
//    * Slices `W` in <= 32,768-row strips so `load_2d` works identically for arbitrary vocab sizes (120,832, 248,320+)!
// -----------------------------------------------------------------------------
namespace {

void convert_f32_to_bf16(sycl::queue& q, const float* src, uint16_t* dst, size_t n) {
    const size_t n32 = (n + 31u) / 32u;
#if HY4_MLAV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Bf16ConvF32>(
            sycl::range<1>(n32),
#if HY4_MLAV2_GRF_PROP
            props,
#endif
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                const size_t off = id[0] * 32u;
                if (off + 32u <= n) {
                    es::simd<float, 32> v = es::block_load<float, 32>(src + off);
                    es::block_store<uint16_t, 32>(dst + off, f32_to_bf16_rne<32>(v));
                } else {
                    for (size_t i = off; i < n; ++i) {
                        es::simd<float, 1> v(src[i]);
                        dst[i] = f32_to_bf16_rne<1>(v)[0];
                    }
                }
            });
    });
}

void convert_f16_to_bf16(sycl::queue& q, const half* src, uint16_t* dst, size_t n) {
    const size_t n32 = (n + 31u) / 32u;
#if HY4_MLAV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Bf16ConvF16>(
            sycl::range<1>(n32),
#if HY4_MLAV2_GRF_PROP
            props,
#endif
            [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                const size_t off = id[0] * 32u;
                if (off + 32u <= n) {
                    es::simd<half, 32> vh = es::block_load<half, 32>(src + off);
                    es::simd<float, 32> vf = vh;
                    es::block_store<uint16_t, 32>(dst + off, f32_to_bf16_rne<32>(vf));
                } else {
                    for (size_t i = off; i < n; ++i) {
                        es::simd<float, 1> v(static_cast<float>(src[i]));
                        dst[i] = f32_to_bf16_rne<1>(v)[0];
                    }
                }
            });
    });
}

// High-throughput GRF128 BF16 XMX GEMV for M = 1..8 (reads W ONCE across all R tokens using native BF16 `dpas<8, R>`!).
template <int R>
void launch_bf16_gemv_xmx(sycl::queue& q, const uint16_t* W, const uint16_t* X_bf16,
                          float* Y, int M_rem, int N, int K) {
    static_assert(R == 1 || R == 4 || R == 8);
    // 1 thread computes 16 output columns (32 cols when R==1? Keep 16 cols -> 16*R floats acc = 8 GRFs at R=8!)
    // Workgroup of 16 threads = 256 cols/WG sharing X in L1!
    const int ntiles = (N + 15) / 16;
    const size_t wg = 16u;
    const size_t nwg = (static_cast<size_t>(ntiles) + wg - 1u) / wg;
    const bool aligned_w = ((reinterpret_cast<uintptr_t>(W) & 63u) == 0u) && ((K & 31) == 0);
#if HY4_MLAV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Bf16Gemv<R>>(
            sycl::nd_range<1>(nwg * wg, wg),
#if HY4_MLAV2_GRF_PROP
            props,
#endif
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int tile = static_cast<int>(it.get_global_id(0));
                const int n0 = tile * 16;
                if (n0 >= N) return;

                // Slice W in 32,768-row strips so 2D block load surface_height is always <= 32,767!
                const int strip = n0 & ~32767;
                const int n_loc = n0 - strip;
                const int h_strip = (N - strip < 32768) ? (N - strip) : 32768;
                const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(strip) * K);
                const unsigned b_w = static_cast<unsigned>(K) * 2u - 1u;
                const unsigned b_h = static_cast<unsigned>(h_strip) - 1u;
                const unsigned b_p = static_cast<unsigned>(K) * 2u - 1u;

                constexpr sx::properties kStreamHint{
                    es::cache_hint_L1<es::cache_hint::streaming>,
                    es::cache_hint_L2<es::cache_hint::cached>,
                    es::alignment<4>};
                constexpr sx::properties kCachedHint{
                    es::cache_hint_L1<es::cache_hint::cached>,
                    es::cache_hint_L2<es::cache_hint::cached>,
                    es::alignment<4>};

                es::simd<float, 16 * R> acc(0.0f);
                for (int k = 0; k < K; k += 16) {
                    es::simd<uint32_t, 8 * R> a_u32;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int mr = (r < M_rem) ? r : (M_rem - 1);
                        a_u32.template select<8, 1>(r * 8) = es::block_load<uint32_t, 8>(
                            reinterpret_cast<const uint32_t*>(X_bf16 + static_cast<size_t>(mr) * K + k), kCachedHint);
                    }
                    es::simd<uint32_t, 128> bw;
                    if (aligned_w) {
                        bw = es::load_2d<uint32_t, 8, 16, 1, true, false>(Wu, b_w, b_h, b_p, k >> 1, n_loc);
                    } else {
                        bw = 0u;
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            if (n0 + j < N) {
                                bw.template select<8, 16>(j) = es::block_load<uint32_t, 8>(
                                    reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(n0 + j) * K + k), kStreamHint);
                            }
                        }
                    }
                    es::simd<int, 128> bi = bw.template bit_cast_view<int>();
                    es::simd<int, 8 * R> ai = a_u32.template bit_cast_view<int>();
                    acc = xmx::dpas<8, R, float, float, int, int,
                                    xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc, bi, ai);
                }

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < M_rem) {
                        float* dst = Y + static_cast<size_t>(r) * N + n0;
                        if (n0 + 16 <= N) {
                            es::block_store<float, 16>(dst, acc.template select<16, 1>(r * 16));
                        } else {
                            for (int j = 0; j < N - n0; ++j) dst[j] = acc[r * 16 + j];
                        }
                    }
                }
            });
    });
}

// High-occupancy GRF128 0-spill BF16 XMX GEMM for M >= 8 (64M x 128N WG, PANEL_N=8 L2 swizzle, 0 SLM, 0 barriers!).
void launch_bf16_gemm_fast(sycl::queue& q, const uint16_t* W, const uint16_t* X_bf16,
                           float* Y, int M, int N, int K) {
    constexpr int MT = 2, NT = 2;
    constexpr int TM = MT * 8, TN = NT * 16;      // 16M x 32N per ESIMD thread
    constexpr int WGM = 4, WGN = 4, WG = WGM * WGN;
    constexpr int BM = WGM * TM, BN = WGN * TN;   // 64M x 128N per WG
    constexpr int kPanelN = 8;

    const int nbm = (M + BM - 1) / BM;
    const int nbn = (N + BN - 1) / BN;
    const uint32_t* Au = reinterpret_cast<const uint32_t*>(X_bf16);
    const unsigned a_w = static_cast<unsigned>(K) * 2u - 1u;
    const unsigned a_h = static_cast<unsigned>(M) - 1u;
    const unsigned a_p = static_cast<unsigned>(K) * 2u - 1u;

#if HY4_MLAV2_GRF_PROP
    sx::properties props{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4Bf16GemmFast>(
            sycl::nd_range<1>(static_cast<size_t>(nbm) * static_cast<size_t>(nbn) * WG, WG),
#if HY4_MLAV2_GRF_PROP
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

                // Slice W in 32,768-row strips (BN=128 divides 32,768 cleanly -> a thread never crosses a strip!).
                const int strip = n0 & ~32767;
                const int n_loc = n0 - strip;
                const int h_strip = (N - strip < 32768) ? (N - strip) : 32768;
                const uint32_t* Wu = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(strip) * K);
                const unsigned b_w = static_cast<unsigned>(K) * 2u - 1u;
                const unsigned b_h = static_cast<unsigned>(h_strip) - 1u;
                const unsigned b_p = static_cast<unsigned>(K) * 2u - 1u;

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
                    es::simd<int, 128> b[NT];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        es::simd<uint32_t, 128> bw = es::load_2d<uint32_t, 8, 16, 1, true, false>(Wu, b_w, b_h, b_p, kd, n_loc + 16 * j);
                        b[j] = bw.template bit_cast_view<int>();
                    }
                    if (k + 32 < K) {
                        const int kp = (k + 32) >> 1;
                        es::prefetch_2d<uint32_t, 8, TM, 1>(Au, a_w, a_h, a_p, kp, m0, pfp);
#pragma unroll
                        for (int j = 0; j < NT; ++j)
                            es::prefetch_2d<uint32_t, 8, 16, 1>(Wu, b_w, b_h, b_p, kp, n_loc + 16 * j, pfp);
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        es::simd<uint32_t, 64> au = a.template select<64, 1>(64 * i);
                        es::simd<int, 64> ai = au.template bit_cast_view<int>();
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            acc[i][j] = xmx::dpas<8, 8, float, float, int, int,
                                                  xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc[i][j], b[j], ai);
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
                            float* dst = Y + static_cast<size_t>(row) * N + col;
                            if (col + 16 <= N) {
                                es::block_store<float, 16>(dst, acc[i][j].template select<16, 1>(r * 16));
                            } else {
                                for (int c = 0; c < N - col; ++c) dst[c] = acc[i][j][r * 16 + c];
                            }
                        }
                    }
                }
            });
    });
}

}  // namespace

bool bf16_gemm_xmx_v2(sycl::queue& q,
                      const uint16_t* w_bf16,
                      const uint16_t* x_bf16, const half* x_f16, const float* x_f32,
                      float* y, int M, int N, int K,
                      uint16_t* scratch_bf16, size_t scratch_bytes) {
    if (!w_bf16 || !y || M <= 0 || N <= 0 || K <= 0 || (K & 15) != 0) return false;
    if (!x_bf16 && !x_f16 && !x_f32) return false;

    const size_t need_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t);
    uint16_t* owned_tmp = nullptr;
    const uint16_t* x_use = x_bf16;
    if (!x_use) {
        uint16_t* dst_b = (scratch_bf16 && scratch_bytes >= need_bytes) ? scratch_bf16 : nullptr;
        if (!dst_b) {
            owned_tmp = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * K, q);
            if (!owned_tmp) return false;
            dst_b = owned_tmp;
        }
        if (x_f32) convert_f32_to_bf16(q, x_f32, dst_b, static_cast<size_t>(M) * K);
        else       convert_f16_to_bf16(q, x_f16, dst_b, static_cast<size_t>(M) * K);
        x_use = dst_b;
    }

    const bool fast_gemm_ok = (M >= 9) &&
                              ((reinterpret_cast<uintptr_t>(w_bf16) & 63u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(x_use) & 63u) == 0u) &&
                              ((K & 31) == 0);
    if (fast_gemm_ok) {
        launch_bf16_gemm_fast(q, w_bf16, x_use, y, M, N, K);
        g_bf16_gemm_launches.fetch_add(1, std::memory_order_relaxed);
    } else {
        for (int m0 = 0; m0 < M; ) {
            const int rem = M - m0;
            const uint16_t* xm = x_use + static_cast<size_t>(m0) * K;
            float* ym = y + static_cast<size_t>(m0) * N;
            if (rem == 1) {
                launch_bf16_gemv_xmx<1>(q, w_bf16, xm, ym, 1, N, K);
                m0 += 1;
            } else if (rem <= 4) {
                launch_bf16_gemv_xmx<4>(q, w_bf16, xm, ym, rem, N, K);
                m0 += rem;
            } else {
                const int take = std::min(rem, 8);
                launch_bf16_gemv_xmx<8>(q, w_bf16, xm, ym, take, N, K);
                m0 += take;
            }
        }
        g_bf16_gemv_launches.fetch_add(1, std::memory_order_relaxed);
    }

    if (owned_tmp) {
        q.wait_and_throw();
        sycl::free(owned_tmp, q);
    }
    return true;
}

MlaV2DispatchStats get_mla_v2_stats() {
    MlaV2DispatchStats s;
    s.mla_q8_esimd_launches = g_mla_q8_launches.load(std::memory_order_relaxed);
    s.mla_q8_pf_fast_launches = g_mla_q8_pf_fast.load(std::memory_order_relaxed);
    s.mla_q8_splitk_merges = g_mla_q8_merges.load(std::memory_order_relaxed);
    s.indexer_xmx_launches = g_idx_xmx_launches.load(std::memory_order_relaxed);
    s.bf16_xmx_gemv_launches = g_bf16_gemv_launches.load(std::memory_order_relaxed);
    s.bf16_xmx_gemm_launches = g_bf16_gemm_launches.load(std::memory_order_relaxed);
    return s;
}

void reset_mla_v2_stats() {
    g_mla_q8_launches.store(0, std::memory_order_relaxed);
    g_mla_q8_pf_fast.store(0, std::memory_order_relaxed);
    g_mla_q8_merges.store(0, std::memory_order_relaxed);
    g_idx_xmx_launches.store(0, std::memory_order_relaxed);
    g_bf16_gemv_launches.store(0, std::memory_order_relaxed);
    g_bf16_gemm_launches.store(0, std::memory_order_relaxed);
}

}  // namespace mla_v2
}  // namespace hy4s
