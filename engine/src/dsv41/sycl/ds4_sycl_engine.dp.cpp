// engine/src/dsv41/sycl/ds4_sycl_engine.dp.cpp
// 100% Cleanroom Intel Arc SYCL implementation of:
//   - strata::ds4::* (ds4_kernels.cuh)
//   - strata::dsv41k::glmf::moe_win_group (moe_win.hpp)
//   - strata::dsv41k::sample_tokens / sample_draft / sample_verify (sampler.hpp)
//   - strata::dsv41k::exl3::* (exl3.hpp: rows_f16 + GGUF-path helpers/stubs)
// Tuned for Intel Xe2 Battlemage (bmg-g31 Arc Pro B70 / bmg-g21 B580) + portable spir64.

#include "ds4_sycl_rt.hpp"
#include "ds4_sycl_w3_esimd.hpp"
#include "ds4_sycl_w4_esimd.hpp"
#include "ds4_kernels.cuh"
#include "strata/dsv41/exl3.hpp"
#include "strata/dsv41/exl3_cpu.hpp"
#include "strata/dsv41/moe_win.hpp"
#include "strata/dsv41/sampler.hpp"
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define DS4_ENG_GRF_PROP 1
#else
#define DS4_ENG_GRF_PROP 0
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace strata::ds4 {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kFinMax = 32;
constexpr int kAttTile = 64;
constexpr int kStage = 16;

inline int cdiv(int a, int b) { return (a + b - 1) / b; }

inline float bf16_to_f32(uint16_t b) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}
inline uint16_t f32_to_bf16(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float f16_to_f32(uint16_t h) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
}
inline uint16_t f32_to_f16(float f) {
    return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f));
}
inline uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
inline uint32_t rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline float sg_sum(sycl::sub_group sg, float v) {
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}
inline float sg_max(sycl::sub_group sg, float v) {
#pragma unroll
    for (uint32_t o = 16u; o > 0u; o >>= 1) v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, o));
    return v;
}

template <int NWARPS>
inline float wg_sum(sycl::nd_item<1> it, sycl::sub_group sg, float v, float* red) {
    const uint32_t lane = sg.get_local_linear_id();
    const uint32_t wid = sg.get_group_linear_id();
    v = sg_sum(sg, v);
    if (lane == 0u) red[wid] = v;
    it.barrier(sycl::access::fence_space::local_space);
    float tot = 0.0f;
    if (wid == 0u) {
        tot = (lane < static_cast<uint32_t>(NWARPS)) ? red[lane] : 0.0f;
        tot = sg_sum(sg, tot);
        if (lane == 0u) red[0] = tot;
    }
    it.barrier(sycl::access::fence_space::local_space);
    const float r = red[0];
    it.barrier(sycl::access::fence_space::local_space);
    return r;
}

template <int NWARPS>
inline float wg_sum2(sycl::nd_item<2> it, sycl::sub_group sg, float v, float* red) {
    const uint32_t lane = sg.get_local_linear_id();
    const uint32_t wid = sg.get_group_linear_id();
    v = sg_sum(sg, v);
    if (lane == 0u) red[wid] = v;
    it.barrier(sycl::access::fence_space::local_space);
    float tot = 0.0f;
    if (wid == 0u) {
        tot = (lane < static_cast<uint32_t>(NWARPS)) ? red[lane] : 0.0f;
        tot = sg_sum(sg, tot);
        if (lane == 0u) red[0] = tot;
    }
    it.barrier(sycl::access::fence_space::local_space);
    const float r = red[0];
    it.barrier(sycl::access::fence_space::local_space);
    return r;
}

// Numerics matching ds4_numerics.cuh & ds4_kernels.cu exactly
inline float pow2_ceil(float x) {
    const uint32_t b = sycl::bit_cast<uint32_t>(x);
    const int e = static_cast<int>((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
    return sycl::bit_cast<float>(static_cast<uint32_t>(e + 127) << 23);
}

inline float e4m3_val(uint8_t q) {
    const uint32_t e = (q >> 3) & 15u, m = q & 7u;
    float v;
    if (e == 15u && m == 7u) v = sycl::bit_cast<float>(0x7FC00000u);
    else if (e == 0u) v = static_cast<float>(m) * 0.001953125f;
    else v = sycl::bit_cast<float>(((e + 120u) << 23) | (m << 20));
    return (q & 0x80u) ? -v : v;
}

inline float e4m3_rt(float v) {
    const float a = sycl::fabs(v);
    if (!(a == a)) return v;
    float r;
    if (a >= 448.0f) r = 448.0f;
    else if (a == 0.0f) r = 0.0f;
    else {
        const int e = static_cast<int>((sycl::bit_cast<uint32_t>(a) >> 23) & 0xFFu) - 127;
        const float step = (e < -6) ? 0.001953125f : sycl::bit_cast<float>(static_cast<uint32_t>(e - 3 + 127) << 23);
        r = sycl::fmin(sycl::rint(a / step) * step, 448.0f);
    }
    return (v < 0.0f) ? -r : r;
}

inline float e2m1_rt(float v) {
    const float a = sycl::fabs(v);
    float r;
    if (a <= 0.25f) r = 0.0f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a < 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return sycl::copysign(r, v);
}

inline uint32_t e2m1_code(float q) {
    const float a = sycl::fabs(q);
    const uint32_t m = a <= 1.5f ? static_cast<uint32_t>(a * 2.0f)
                     : a <= 2.0f ? 4u
                     : a <= 3.0f ? 5u
                     : a <= 4.0f ? 6u : 7u;
    return m | ((sycl::bit_cast<uint32_t>(q) >> 31) << 3);
}

inline uint32_t e4m3_code(float v, int k = 0) {
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    const uint32_t sg = (b >> 24) & 0x80u;
    const uint32_t a = b & 0x7FFFFFFFu;
    if (a == 0u) return sg;
    const int e = static_cast<int>(a >> 23) - 127 - k;
    if (e >= -6) return sg | (static_cast<uint32_t>(e + 7) << 3) | ((a >> 20) & 7u);
    return sg | (((a & 0x7FFFFFu) | 0x800000u) >> (14 - e));
}

inline float e2m1_val14(uint32_t c) {
    const uint16_t h = static_cast<uint16_t>(((c & 8u) << 12) | ((c & 7u) << 9));
    return f16_to_f32(h);
}

inline float ue8m0_val(uint32_t b) {
    return sycl::bit_cast<float>(b << 23);
}

inline uint32_t ord_key(float f) {
    const uint32_t b = sycl::bit_cast<uint32_t>(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline void rows_at_sycl(const Rows& r, int t, int& n, int& k) {
    if (r.gen == 0) {
        n = r.n[t];
        k = r.k[t];
        return;
    }
    const int nn = static_cast<int>((r.p0 + t + 1) / r.R);
    const int cb = sycl::min(r.ccap, (nn + r.blk - 1) / r.blk);
    switch (r.gen) {
        case 1: n = nn; k = sycl::min(r.kcap, nn); break;
        case 2: n = nn; k = cb; break;
        case 3: n = cb * r.blk; k = sycl::min(r.kcap, nn); break;
        default: n = (nn + r.blk - 1) / r.blk; k = r.kcap; break;
    }
}

inline void unpack32_sycl(const uint8_t* rr, int part, uint16_t* dst) {
    const float k0 = e4m3_val(rr[256 + part * 2]) * 16384.0f;
    const float k1 = e4m3_val(rr[256 + part * 2 + 1]) * 16384.0f;
    const uint8_t* src = rr + part * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t b = src[i];
        const float ks = (i < 8) ? k0 : k1;
        const float lo = e2m1_val14(b) * ks;
        const float hi = e2m1_val14(b >> 4) * ks;
        dst[2 * i]     = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(lo) >> 16);
        dst[2 * i + 1] = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(hi) >> 16);
    }
}

inline float q6k_value_sycl(const uint8_t* b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = f16_to_f32(rd_u16(b + 208));
    const int h = i >> 7, w = i & 127, quarter = w >> 5, l = w & 31;
    ql += h * 64;
    qh += h * 32;
    sc += h * 8;
    const int lo = (quarter & 1) ? ql[l + 32] : ql[l];
    const int q = ((quarter & 2 ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * quarter)) & 3) << 4)) - 32;
    return (d * static_cast<float>(sc[(l >> 4) + 2 * quarter])) * static_cast<float>(q);
}

inline int* router_bad_ptr(int dev) {
    static std::mutex mu;
    static std::unordered_map<int, int*> map;
    std::lock_guard<std::mutex> lk(mu);
    auto it = map.find(dev);
    if (it != map.end()) return it->second;
    auto& q = sycl_rt::queue_of(dev);
    int* p = sycl::malloc_device<int>(1, q);
    q.memset(p, 0, sizeof(int)).wait();
    map[dev] = p;
    return p;
}

inline int route_fallback_pick_sycl(const int* pick, int r, int n, int* bad_flag) {
    if (bad_flag) *bad_flag = 1;
    int ix = 0;
    for (bool again = true; again;) {
        again = false;
        for (int q = 0; q < r && !again; ++q)
            if (pick[q] == ix) { ++ix; again = true; }
    }
    return ix < n ? ix : 0;
}

}  // namespace

// ---------------------------------------------------------------- embed
void embed(const uint16_t* rows_bf16, int T, float* h, int dim, int hc, cudaStream_t s) {
    if (T <= 0 || dim <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t gx = static_cast<size_t>(cdiv(dim, kThreads)) * kThreads;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int e = static_cast<int>(it.get_global_id(1));
            if (e >= dim) return;
            const float v = bf16_to_f32(rows_bf16[static_cast<size_t>(t) * dim + e]);
            for (int st = 0; st < hc; ++st)
                h[(static_cast<size_t>(t) * hc + st) * dim + e] = v;
        });
}

// ---------------------------------------------------------------- finish
template <bool kPack>
static void finish_launch(sycl::queue& q, float* x, int n_vec, int len, long long stride, Finish f) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWarps), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_vec) * kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int bidx = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                float* v = x + static_cast<long long>(bidx) * stride;
                float r[kFinMax];
                const int nj = (len + kThreads - 1) / kThreads;
                float ss = 0.0f;
#pragma unroll
                for (int j = 0; j < kFinMax; ++j) {
                    if (j >= nj) break;
                    const int e = tid + j * kThreads;
                    r[j] = (e < len) ? v[e] : 0.0f;
                    ss += r[j] * r[j];
                }
                if (f.w != nullptr) {
                    const float tot = wg_sum<kWarps>(it, sg, ss, red.get_multi_ptr<sycl::access::decorated::no>().get());
                    const float inv = sycl::rsqrt(tot / static_cast<float>(len) + f.eps);
#pragma unroll
                    for (int j = 0; j < kFinMax; ++j) {
                        if (j >= nj) break;
                        const int e = tid + j * kThreads;
                        if (e < len) r[j] = r[j] * inv * f.w[e];
                    }
                }
                if (f.rd > 0) {
                    const int r0 = len - f.rd;
                    const int pos = f.pos + (bidx / f.vpp) * f.pos_step;
#pragma unroll
                    for (int j = 0; j < kFinMax; ++j) {
                        if (j >= nj) break;
                        const int e = tid + j * kThreads;
                        const float other = sycl::permute_group_by_xor(sg, r[j], 1u);
                        if (e >= r0 && e < len) {
                            const int i = (e - r0) >> 1;
                            const float ang = static_cast<float>(pos) * f.freqs[i];
                            const float c = sycl::cos(ang);
                            const float sn = f.inverse ? -sycl::sin(ang) : sycl::sin(ang);
                            if (((e - r0) & 1) == 0) r[j] = r[j] * c - other * sn;
                            else r[j] = other * sn + r[j] * c;
                        }
                    }
                }
                if (f.quant != 0 && !kPack) {
                    const int g = (f.quant == 2) ? 16 : 32;
#pragma unroll
                    for (int j = 0; j < kFinMax; ++j) {
                        if (j >= nj) break;
                        const int e = tid + j * kThreads;
                        float a = (e < len) ? sycl::fabs(r[j]) : 0.0f;
                        for (uint32_t o = static_cast<uint32_t>(g / 2); o > 0u; o >>= 1)
                            a = sycl::fmax(a, sycl::permute_group_by_xor(sg, a, o));
                        if (e >= len) continue;
                        if (f.quant == 1) {
                            const float sc = pow2_ceil(sycl::fmax(a, 1e-4f) * (1.0f / 448.0f));
                            r[j] = e4m3_rt(sycl::fmin(sycl::fmax(r[j] / sc, -448.0f), 448.0f)) * sc;
                        } else if (f.quant == 2) {
                            const float sc = e4m3_rt(sycl::fmax(a, 6.0f * 0.001953125f) / 6.0f);
                            r[j] = e2m1_rt(sycl::fmin(sycl::fmax(r[j] / sc, -6.0f), 6.0f)) * sc;
                        } else {
                            const float sc = pow2_ceil(sycl::fmax(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                            r[j] = e2m1_rt(sycl::fmin(sycl::fmax(r[j] / sc, -6.0f), 6.0f)) * sc;
                        }
                    }
                }
                if constexpr (kPack) {
                    const int g = (f.quant == 2) ? 16 : 32;
                    uint8_t* pr = f.pdst + static_cast<long long>(bidx) * f.pdst_stride;
#pragma unroll
                    for (int j = 0; j < kFinMax; ++j) {
                        if (j >= nj) break;
                        const int e = tid + j * kThreads;
                        float a = (e < len) ? sycl::fabs(r[j]) : 0.0f;
                        for (uint32_t o = static_cast<uint32_t>(g / 2); o > 0u; o >>= 1)
                            a = sycl::fmax(a, sycl::permute_group_by_xor(sg, a, o));
                        float qv = 0.0f, sc = 1.0f;
                        if (e < len) {
                            if (f.quant == 1) {
                                sc = pow2_ceil(sycl::fmax(a, 1e-4f) * (1.0f / 448.0f));
                                qv = e4m3_rt(sycl::fmin(sycl::fmax(r[j] / sc, -448.0f), 448.0f));
                            } else if (f.quant == 2) {
                                sc = e4m3_rt(sycl::fmax(a, 6.0f * 0.001953125f) / 6.0f);
                                qv = e2m1_rt(sycl::fmin(sycl::fmax(r[j] / sc, -6.0f), 6.0f));
                            } else {
                                sc = pow2_ceil(sycl::fmax(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                                qv = e2m1_rt(sycl::fmin(sycl::fmax(r[j] / sc, -6.0f), 6.0f));
                            }
                            r[j] = qv * sc;
                        }
                        if (f.quant == 1) {
                            if (e < len) pr[e] = static_cast<uint8_t>(e4m3_code(qv));
                        } else {
                            const uint32_t c = e2m1_code(qv);
                            const uint32_t hi = sycl::shift_group_left(sg, c, 1u);
                            if (e < len && (e & 1) == 0) pr[e >> 1] = static_cast<uint8_t>(c | (hi << 4));
                        }
                        if (e < len && (e % g) == 0) {
                            pr[(f.quant == 1 ? len : len / 2) + e / g] = static_cast<uint8_t>(
                                (f.quant == 2) ? e4m3_code(sc) : (sycl::bit_cast<uint32_t>(sc) >> 23));
                        }
                    }
                }
                uint16_t* d = (f.dst != nullptr) ? (f.dst + static_cast<long long>(bidx) * f.dst_stride) : nullptr;
#pragma unroll
                for (int j = 0; j < kFinMax; ++j) {
                    if (j >= nj) break;
                    const int e = tid + j * kThreads;
                    if (e >= len) continue;
                    if (d != nullptr) d[e] = f32_to_bf16(r[j]);
                    else if constexpr (!kPack) v[e] = r[j];
                }
            });
    });
}

void finish(float* x, int n_vec, int len, long long stride, const Finish& f, cudaStream_t s) {
    if (n_vec <= 0 || len <= 0 || len > kFinMax * kThreads) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const int dev = sycl_rt::device_from_stream(s);
    if (f.pdst != nullptr) {
        if (f.quant < kKvFp8 || f.quant > kKvFp4p || (len % 32) != 0) return;
        finish_launch<true>(q, x, n_vec, len, stride, f);
    } else {
        // Wave-3 Xe2 Battlemage: 0-spill ESIMD RMSNorm + cached planar Q8_0 (`xe2_norm3`) for pure in-place norms.
        if (f.w != nullptr && f.rd == 0 && f.quant == 0 && f.dst == nullptr &&
            stride == len && sycl_w3::w3_finish_rmsnorm_q8_esimd(q, dev, x, f.w, f.eps, n_vec, len)) {
            return;
        }
        sycl_w3::w3_norm3_invalidate(dev, x);
        finish_launch<false>(q, x, n_vec, len, stride, f);
    }
}

// ---------------------------------------------------------------- hyper-connections
void hc_mix(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s) {
    if (T <= 0 || n_mix <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWarps), cg);
        cg.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(n_mix) * kThreads),
                              sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int m = static_cast<int>(it.get_group(1));
                const int tid = static_cast<int>(it.get_local_id(1));
                const auto sg = it.get_sub_group();
                const float* w = fn + static_cast<size_t>(m) * hcdim;
                const float* x = h + static_cast<size_t>(t) * hcdim;
                float acc = 0.0f, ss = 0.0f;
                for (int k = tid * 4; k < hcdim; k += kThreads * 4) {
                    const float x0 = x[k], x1 = x[k + 1], x2 = x[k + 2], x3 = x[k + 3];
                    const float w0 = w[k], w1 = w[k + 1], w2 = w[k + 2], w3 = w[k + 3];
                    acc += x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                    ss  += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
                }
                float* rp = red.get_multi_ptr<sycl::access::decorated::no>().get();
                acc = wg_sum2<kWarps>(it, sg, acc, rp);
                ss  = wg_sum2<kWarps>(it, sg, ss, rp);
                if (tid == 0) mixes[static_cast<size_t>(t) * 32 + m] = acc * sycl::rsqrt(ss / static_cast<float>(hcdim) + eps);
            });
    });
}

void hc_split(const float* mixes, const float* scale, const float* base, int hc, int iters, float hc_eps, int T,
              float* pre, float* post, float* comb, cudaStream_t s) {
    if (T <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 32u, 32u),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int t = static_cast<int>(it.get_group(0));
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const float* mx = mixes + static_cast<size_t>(t) * 32;
            float* pr = pre + static_cast<size_t>(t) * 8;
            float* po = post + static_cast<size_t>(t) * 8;
            float* cb = comb + static_cast<size_t>(t) * 64;
            if (lane < hc) {
                pr[lane] = 1.0f / (1.0f + sycl::exp(-(mx[lane] * scale[0] + base[lane]))) + hc_eps;
                po[lane] = 2.0f / (1.0f + sycl::exp(-(mx[hc + lane] * scale[1] + base[hc + lane])));
            }
            if (hc == 4) {
                const bool on = lane < 16;
                float c = on ? (mx[8 + lane] * scale[2] + base[8 + lane]) : -FLT_MAX;
                auto row_sum = [&](float v) {
                    v += sycl::permute_group_by_xor(sg, v, 1u);
                    return v + sycl::permute_group_by_xor(sg, v, 2u);
                };
                auto col_sum = [&](float v) {
                    v += sycl::permute_group_by_xor(sg, v, 4u);
                    return v + sycl::permute_group_by_xor(sg, v, 8u);
                };
                float m = sycl::fmax(c, sycl::permute_group_by_xor(sg, c, 1u));
                m = sycl::fmax(m, sycl::permute_group_by_xor(sg, m, 2u));
                c = on ? sycl::exp(c - m) : 0.0f;
                c = c / row_sum(c) + hc_eps;
                c = on ? c : 0.0f;
                c = c / (col_sum(c) + hc_eps);
                for (int itn = 1; itn < iters; ++itn) {
                    c = c / (row_sum(c) + hc_eps);
                    c = c / (col_sum(c) + hc_eps);
                }
                if (on) cb[lane] = c;
                return;
            }
            if (lane != 0) return;
            float c[8][8];
            for (int j = 0; j < hc; ++j) {
                float m = -FLT_MAX;
                for (int k = 0; k < hc; ++k) {
                    c[j][k] = mx[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k];
                    m = sycl::fmax(m, c[j][k]);
                }
                float sm = 0.0f;
                for (int k = 0; k < hc; ++k) { c[j][k] = sycl::exp(c[j][k] - m); sm += c[j][k]; }
                for (int k = 0; k < hc; ++k) c[j][k] = c[j][k] / sm + hc_eps;
            }
            for (int k = 0; k < hc; ++k) {
                float sm = 0.0f;
                for (int j = 0; j < hc; ++j) sm += c[j][k];
                for (int j = 0; j < hc; ++j) c[j][k] /= sm + hc_eps;
            }
            for (int itn = 1; itn < iters; ++itn) {
                for (int j = 0; j < hc; ++j) {
                    float sm = 0.0f;
                    for (int k = 0; k < hc; ++k) sm += c[j][k];
                    for (int k = 0; k < hc; ++k) c[j][k] /= sm + hc_eps;
                }
                for (int k = 0; k < hc; ++k) {
                    float sm = 0.0f;
                    for (int j = 0; j < hc; ++j) sm += c[j][k];
                    for (int j = 0; j < hc; ++j) c[j][k] /= sm + hc_eps;
                }
            }
            for (int j = 0; j < hc; ++j)
                for (int k = 0; k < hc; ++k) cb[j * hc + k] = c[j][k];
        });
}

void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* /*cnt*/,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s) {
    hc_mix(h, fn, hcdim, n_mix, T, eps, mixes, s);
    hc_split(mixes, scale, base, hc, iters, hc_eps, T, pre, post, comb, s);
}

void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s) {
    hc_mix(h, fn, hcdim, n_mix, T, eps, mixes, s);
    hc_split(mixes, scale, base, hc, iters, hc_eps, T, pre, post, comb, s);
}

void hc_pre_norm(const float* h, const float* mix, const float* w, int dim, int hc, int T, float eps, float* x,
                 cudaStream_t s) {
    if (T <= 0 || dim <= 0) return;
    sycl_w3::w3_norm3_invalidate(sycl_rt::device_from_stream(s), x);
    auto& q = sycl_rt::queue_from_stream(s);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWarps), cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const float* ht = h + static_cast<size_t>(t) * hc * dim;
                const float* mt = mix + static_cast<size_t>(t) * 8;
                float* xt = x + static_cast<size_t>(t) * dim;
                float r[32];
                float ss = 0.0f;
                int n = 0;
                for (int e = tid; e < dim; e += kThreads, ++n) {
                    float a = 0.0f;
                    for (int st = 0; st < hc; ++st) a += mt[st] * ht[static_cast<size_t>(st) * dim + e];
                    r[n] = a;
                    ss += a * a;
                }
                const float tot = wg_sum<kWarps>(it, sg, ss, red.get_multi_ptr<sycl::access::decorated::no>().get());
                const float inv = sycl::rsqrt(tot / static_cast<float>(dim) + eps);
                n = 0;
                for (int e = tid; e < dim; e += kThreads, ++n)
                    xt[e] = (w != nullptr) ? (r[n] * inv * w[e]) : r[n];
            });
    });
}

void hc_post(const float* y, const float* res, const float* post, const float* comb, int dim, int hc, int T,
             float* out, cudaStream_t s) {
    if (T <= 0 || dim <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const int n = dim * hc;
    const size_t gx = static_cast<size_t>(cdiv(n, kThreads)) * kThreads;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int i = static_cast<int>(it.get_global_id(1));
            if (i >= n) return;
            const int k = i / dim, e = i - k * dim;
            const float* r = res + static_cast<size_t>(t) * hc * dim;
            float a = post[static_cast<size_t>(t) * 8 + k] * y[static_cast<size_t>(t) * dim + e];
            for (int j = 0; j < hc; ++j)
                a += comb[static_cast<size_t>(t) * 64 + j * hc + k] * r[static_cast<size_t>(j) * dim + e];
            out[static_cast<size_t>(t) * hc * dim + i] = a;
        });
}

void hc_post_inplace(const float* y, float* h, const float* post, const float* comb, int dim, int hc, int T,
                     cudaStream_t s) {
    if (T <= 0 || dim <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t gx = static_cast<size_t>(cdiv(dim, kThreads)) * kThreads;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int e = static_cast<int>(it.get_global_id(1));
            if (e >= dim) return;
            float* r = h + static_cast<size_t>(t) * hc * dim;
            float rv[8];
            for (int j = 0; j < hc; ++j) rv[j] = r[static_cast<size_t>(j) * dim + e];
            const float yv = y[static_cast<size_t>(t) * dim + e];
            for (int k = 0; k < hc; ++k) {
                float a = post[static_cast<size_t>(t) * 8 + k] * yv;
                for (int j = 0; j < hc; ++j) a += comb[static_cast<size_t>(t) * 64 + j * hc + k] * rv[j];
                r[static_cast<size_t>(k) * dim + e] = a;
            }
        });
}

void hc_mix_scale(const float* h, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s) {
    if (T <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWarps), cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const float* x = h + static_cast<size_t>(t) * hcdim;
                float ss = 0.0f;
                for (int k = tid * 4; k < hcdim; k += kThreads * 4) {
                    const float x0 = x[k], x1 = x[k + 1], x2 = x[k + 2], x3 = x[k + 3];
                    ss += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
                }
                const float tot = wg_sum<kWarps>(it, sg, ss, red.get_multi_ptr<sycl::access::decorated::no>().get());
                const float inv = sycl::rsqrt(tot / static_cast<float>(hcdim) + eps);
                if (tid < n_mix) mixes[static_cast<size_t>(t) * 32 + tid] *= inv;
            });
    });
}

// ---------------------------------------------------------------- gemv_f16 / gemv_f16_rows / gemv_f32
void gemv_f16(const uint16_t* W, const float* x, int n, int k, int T, float alpha, float* y, cudaStream_t s) {
    gemv_f16_rows(W, x, static_cast<size_t>(k), n, k, T, alpha, y, static_cast<size_t>(n), s);
}

void gemv_f16_rows(const uint16_t* W, const float* x, size_t ldx, int n, int k, int T, float alpha, float* y, size_t ldy,
                   cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t gx = static_cast<size_t>(cdiv(n, kWarps)) * kThreads;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const int t = static_cast<int>(it.get_group(0));
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int row = static_cast<int>(it.get_group(1)) * kWarps + static_cast<int>(sg.get_group_linear_id());
            if (row >= n) return;
            const uint16_t* wr = W + static_cast<size_t>(row) * k;
            const float* xv = x + static_cast<size_t>(t) * ldx;
            float acc = 0.0f;
            for (int c = lane * 8; c < k; c += 32 * 8) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (c + i < k) acc += f16_to_f32(wr[c + i]) * xv[c + i];
                }
            }
            acc = sg_sum(sg, acc);
            if (lane == 0) y[static_cast<size_t>(t) * ldy + row] = alpha * acc;
        });
}

void gemv_f32(const float* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t gx = static_cast<size_t>(cdiv(n, kWarps)) * kThreads;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const int t = static_cast<int>(it.get_group(0));
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int row = static_cast<int>(it.get_group(1)) * kWarps + static_cast<int>(sg.get_group_linear_id());
            if (row >= n) return;
            const float* wr = W + static_cast<size_t>(row) * k;
            const float* xv = x + static_cast<size_t>(t) * k;
            float acc = 0.0f;
            for (int c = lane * 4; c < k; c += 32 * 4) {
                acc = sycl::fma(wr[c],     xv[c],     acc);
                acc = sycl::fma(wr[c + 1], xv[c + 1], acc);
                acc = sycl::fma(wr[c + 2], xv[c + 2], acc);
                acc = sycl::fma(wr[c + 3], xv[c + 3], acc);
            }
            acc = sg_sum(sg, acc);
            if (lane == 0) y[static_cast<size_t>(t) * ldy + row] = acc;
        });
}

// ---------------------------------------------------------------- route / route_publish / route_ahead
void route(const float* logits, const float* bias, int n, int k, int T, float route_scale, int* idx, float* w,
           cudaStream_t s, const float* bias_vl, const VlBits* vl) {
    if (T <= 0) return;
    static const VlBits none = {};
    const VlBits vlb = (vl != nullptr) ? *vl : none;
    const float* bvl = (vl != nullptr) ? bias_vl : nullptr;
    auto& q = sycl_rt::queue_from_stream(s);
    const int dev = sycl_rt::device_from_stream(s);
    if (sycl_w3::w3_route_tokens_esimd(q, dev, logits, bias, bvl, vlb.w[0], T, n, k, route_scale, idx, w)) {
        return;
    }
    int* bad = router_bad_ptr(dev);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(1024), cg);
        sycl::local_accessor<float, 1> bs(sycl::range<1>(1024), cg);
        sycl::local_accessor<float, 1> bv(sycl::range<1>(kWarps), cg);
        sycl::local_accessor<int, 1>   bi(sycl::range<1>(kWarps), cg);
        sycl::local_accessor<int, 1>   pick(sycl::range<1>(16), cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int wp = static_cast<int>(sg.get_group_linear_id());
                const float* lg = logits + static_cast<size_t>(t) * 1024;
                const float* bptr = (bvl != nullptr && ((vlb.w[t >> 5] >> (t & 31)) & 1u)) ? bvl : bias;
                for (int i = tid; i < n; i += kThreads) {
                    const float l = lg[i];
                    const float sp = (l > 20.0f) ? l : sycl::log1p(sycl::exp(l));
                    sc[i] = sycl::sqrt(sp);
                    bs[i] = sc[i] + bptr[i];
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int r = 0; r < k; ++r) {
                    float best = -FLT_MAX;
                    int bix = 0x7fffffff;
                    for (int i = tid; i < n; i += kThreads)
                        if (bs[i] > best || (bs[i] == best && i < bix)) { best = bs[i]; bix = i; }
                    for (uint32_t o = 16u; o > 0u; o >>= 1) {
                        const float ov = sycl::permute_group_by_xor(sg, best, o);
                        const int oi = sycl::permute_group_by_xor(sg, bix, o);
                        if (ov > best || (ov == best && oi < bix)) { best = ov; bix = oi; }
                    }
                    if (lane == 0) { bv[wp] = best; bi[wp] = bix; }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0) {
                        float b = -FLT_MAX;
                        int ix = 0x7fffffff;
                        for (int qn = 0; qn < kWarps; ++qn)
                            if (bv[qn] > b || (bv[qn] == b && bi[qn] < ix)) { b = bv[qn]; ix = bi[qn]; }
                        if (ix >= n) ix = route_fallback_pick_sycl(pick.get_multi_ptr<sycl::access::decorated::no>().get(), r, n, bad);
                        pick[r] = ix;
                        bs[ix] = -FLT_MAX;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                if (tid == 0) {
                    float sm = 0.0f;
                    for (int r = 0; r < k; ++r) sm += sc[pick[r]];
                    for (int r = 0; r < k; ++r) {
                        idx[static_cast<size_t>(t) * kPicks + r] = pick[r];
                        w[static_cast<size_t>(t) * kPicks + r] = sc[pick[r]] / (sm + 1e-20f) * route_scale;
                    }
                }
            });
    });
}

void route_publish(const float* logits, const float* bias, int n, int k, int T, float route_scale,
                   const unsigned long long* vram, const float* x, int dim, int* idx, float* w,
                   unsigned long long* plan_ptr, Req* req, unsigned seq, cudaStream_t s, const float* bias_vl,
                   unsigned vl, int na0, int na1) {
    if (T <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    int* bad = router_bad_ptr(sycl_rt::device_from_stream(s));
    const float* bvl = (vl != 0u) ? bias_vl : nullptr;
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(1024), cg);
        sycl::local_accessor<float, 1> bs(sycl::range<1>(1024), cg);
        sycl::local_accessor<float, 1> bv(sycl::range<1>(kWarps), cg);
        sycl::local_accessor<int, 1>   bi(sycl::range<1>(kWarps), cg);
        sycl::local_accessor<int, 1>   pick(sycl::range<1>(16), cg);
        sycl::local_accessor<int, 1>   on_cpu(sycl::range<1>(1), cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int wp = static_cast<int>(sg.get_group_linear_id());
                const float* lg = logits + static_cast<size_t>(t) * 1024;
                const float* bptr = (bvl != nullptr && ((vl >> t) & 1u)) ? bvl : bias;
                for (int i = tid; i < n; i += kThreads) {
                    const float l = lg[i];
                    const float sp = (l > 20.0f) ? l : sycl::log1p(sycl::exp(l));
                    sc[i] = sycl::sqrt(sp);
                    bs[i] = sc[i] + bptr[i];
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int r = 0; r < k; ++r) {
                    float best = -FLT_MAX;
                    int bix = 0x7fffffff;
                    for (int i = tid; i < n; i += kThreads)
                        if (bs[i] > best || (bs[i] == best && i < bix)) { best = bs[i]; bix = i; }
                    for (uint32_t o = 16u; o > 0u; o >>= 1) {
                        const float ov = sycl::permute_group_by_xor(sg, best, o);
                        const int oi = sycl::permute_group_by_xor(sg, bix, o);
                        if (ov > best || (ov == best && oi < bix)) { best = ov; bix = oi; }
                    }
                    if (lane == 0) { bv[wp] = best; bi[wp] = bix; }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0) {
                        float b = -FLT_MAX;
                        int ix = 0x7fffffff;
                        for (int qn = 0; qn < kWarps; ++qn)
                            if (bv[qn] > b || (bv[qn] == b && bi[qn] < ix)) { b = bv[qn]; ix = bi[qn]; }
                        if (ix >= n) ix = route_fallback_pick_sycl(pick.get_multi_ptr<sycl::access::decorated::no>().get(), r, n, bad);
                        pick[r] = ix;
                        bs[ix] = -FLT_MAX;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                if (tid == 0) {
                    float sm = 0.0f;
                    for (int r = 0; r < k; ++r) sm += sc[pick[r]];
                    int cpu = 0;
                    for (int r = 0; r < k; ++r) {
                        const float wv = sc[pick[r]] / (sm + 1e-20f) * route_scale;
                        idx[static_cast<size_t>(t) * kPicks + r] = pick[r];
                        w[static_cast<size_t>(t) * kPicks + r] = wv;
                        plan_ptr[static_cast<size_t>(t) * kPicks + r] = vram[pick[r]];
                        cpu |= (vram[pick[r]] == 0ull) ? 1 : 0;
                        if (req != nullptr) {
                            req->ids[t][r] = pick[r];
                            req->w[t][r] = wv;
                        }
                    }
                    on_cpu[0] = cpu;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (req != nullptr && on_cpu[0]) {
                    for (int i = tid; i < dim; i += kThreads)
                        req->x[t][i] = x[static_cast<size_t>(t) * dim + i];
                }
            });
    });
    if (req != nullptr) {
        q.single_task([=]() {
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
            req->na[0] = na0;
            req->na[1] = na1;
            req->T = T;
            sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
            sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                aref(req->seq);
            aref.store(seq, sycl::memory_order::release);
        });
    }
}

void route_ahead(const float* logits, const float* bias, int n, int m, int T, Req* req, int off, cudaStream_t s) {
    if (!req || m <= 0 || T <= 0 || n > 1024 || off + m > kAhead) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> bs(sycl::range<1>(1024), cg);
        sycl::local_accessor<float, 1> bv(sycl::range<1>(kWarps), cg);
        sycl::local_accessor<int, 1>   bi(sycl::range<1>(kWarps), cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int wp = static_cast<int>(sg.get_group_linear_id());
                const float* lg = logits + static_cast<size_t>(t) * 1024;
                for (int i = tid; i < n; i += kThreads) {
                    const float l = lg[i];
                    const float sp = (l > 20.0f) ? l : sycl::log1p(sycl::exp(l));
                    bs[i] = sycl::sqrt(sp) + bias[i];
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int r = 0; r < m; ++r) {
                    float best = -FLT_MAX;
                    int bix = 0x7fffffff;
                    for (int i = tid; i < n; i += kThreads)
                        if (bs[i] > best || (bs[i] == best && i < bix)) { best = bs[i]; bix = i; }
                    for (uint32_t o = 16u; o > 0u; o >>= 1) {
                        const float ov = sycl::permute_group_by_xor(sg, best, o);
                        const int oi = sycl::permute_group_by_xor(sg, bix, o);
                        if (ov > best || (ov == best && oi < bix)) { best = ov; bix = oi; }
                    }
                    if (lane == 0) { bv[wp] = best; bi[wp] = bix; }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0) {
                        float b = -FLT_MAX;
                        int ix = 0x7fffffff;
                        for (int qn = 0; qn < kWarps; ++qn)
                            if (bv[qn] > b || (bv[qn] == b && bi[qn] < ix)) { b = bv[qn]; ix = bi[qn]; }
                        req->ahead[t][off + r] = (ix < n) ? ix : -1;
                        if (ix < n) bs[ix] = -FLT_MAX;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
}

void zc_stage(unsigned long long* plan, const int* idx, const unsigned long long* zc_tab, int k, uint8_t* stage,
              size_t stride, size_t bytes, cudaStream_t s) {
    if (k <= 0 || bytes == 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t n16 = bytes / 16;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(k), 64u * 256u), sycl::range<2>(1, 256u)),
        [=](sycl::nd_item<2> it) {
            const int i = static_cast<int>(it.get_group(0));
            if (plan[i] != 0ull) return;
            const unsigned long long p = zc_tab[idx[i]];
            if (p == 0ull) return;
            const sycl::uint4* src = reinterpret_cast<const sycl::uint4*>(static_cast<uintptr_t>(p));
            sycl::uint4* dst = reinterpret_cast<sycl::uint4*>(stage + static_cast<size_t>(i) * stride);
            const size_t gsize = it.get_global_range(1);
            for (size_t o = it.get_global_id(1); o < n16; o += gsize) dst[o] = src[o];
        });
    q.parallel_for(sycl::range<1>(static_cast<size_t>(k)), [=](sycl::id<1> id) {
        const int i = static_cast<int>(id[0]);
        if (plan[i] == 0ull && zc_tab[idx[i]] != 0ull)
            plan[i] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(stage + static_cast<size_t>(i) * stride));
    });
}

void wait_seq(const unsigned* seq_ptr, unsigned seq, cudaStream_t s) {
    auto& q = sycl_rt::queue_from_stream(s);
    unsigned* ptr = const_cast<unsigned*>(seq_ptr);
    q.single_task([=]() {
        sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>
            aref(*ptr);
        while (aref.load(sycl::memory_order::acquire) != seq) {
        }
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    });
}

bool router_nonfinite_take(cudaStream_t s) {
    auto& q = sycl_rt::queue_from_stream(s);
    q.wait();
    int* bad = router_bad_ptr(sycl_rt::device_from_stream(s));
    int v = 0;
    q.memcpy(&v, bad, sizeof(int)).wait();
    if (v != 0) {
        const int z = 0;
        q.memcpy(bad, &z, sizeof(int)).wait();
    }
    return v != 0;
}

// ---------------------------------------------------------------- swiglu & compress_win
void swiglu(const float* g, const float* u, int n, float lim, float* h, cudaStream_t s) {
    if (n <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const size_t i = id[0];
        float gv = g[i], uv = u[i];
        if (lim > 0.0f) {
            gv = sycl::fmin(gv, lim);
            uv = sycl::clamp(uv, -lim, lim);
        }
        h[i] = (gv / (1.0f + sycl::exp(-gv))) * uv;
    });
}

void compress_win(const float* kv, const float* score, float* kv_state, float* score_state, int ratio, int p0, int T,
                  int d, const float* w, float eps, float* latent, cudaStream_t s) {
    if (T <= 0 || d <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWarps), cg);
        cg.parallel_for(sycl::nd_range<1>(kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                float* rp = red.get_multi_ptr<sycl::access::decorated::no>().get();
                int g = 0;
                for (int t = 0; t < T; ++t) {
                    const int slot = (p0 + t) % ratio;
                    const bool pool = ((p0 + t + 1) % ratio) == 0;
                    for (int e = tid; e < d; e += kThreads) {
                        kv_state[static_cast<size_t>(slot) * d + e] = kv[static_cast<size_t>(t) * d + e];
                        score_state[static_cast<size_t>(slot) * d + e] = score[static_cast<size_t>(t) * d + e];
                    }
                    it.barrier(sycl::access::fence_space::global_and_local);
                    if (!pool) continue;
                    float val[8];
                    float ss = 0.0f;
                    int n = 0;
                    for (int e = tid; e < d; e += kThreads, ++n) {
                        float m = -FLT_MAX;
                        for (int st = 0; st < ratio; ++st) m = sycl::fmax(m, score_state[static_cast<size_t>(st) * d + e]);
                        float den = 0.0f;
                        for (int st = 0; st < ratio; ++st) den += sycl::exp(score_state[static_cast<size_t>(st) * d + e] - m);
                        float acc = 0.0f;
                        for (int st = 0; st < ratio; ++st)
                            acc += kv_state[static_cast<size_t>(st) * d + e] * (sycl::exp(score_state[static_cast<size_t>(st) * d + e] - m) / den);
                        val[n] = acc;
                        ss += acc * acc;
                    }
                    const float tot = wg_sum<kWarps>(it, sg, ss, rp);
                    const float inv = sycl::rsqrt(tot / static_cast<float>(d) + eps);
                    n = 0;
                    for (int e = tid; e < d; e += kThreads, ++n)
                        latent[static_cast<size_t>(g) * d + e] = val[n] * inv * w[e];
                    ++g;
                    it.barrier(sycl::access::fence_space::global_and_local);
                }
            });
    });
}

// ---------------------------------------------------------------- index_score / topk / cand_blocks
template <int KF>
static void index_score_launch(sycl::queue& q, const float* qptr, const float* w, const uint8_t* kc,
                               int heads, int T, int n, const int* cand, int cand_stride, int blk,
                               Rows lim, float* out, long long out_stride) {
    constexpr int HD = 128;
    const size_t gx = static_cast<size_t>(cdiv(n, kThreads)) * kThreads;
    const size_t row_b = kv_row_bytes(KF, HD);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(static_cast<size_t>(heads * HD + heads)), cg);
        cg.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(1));
                for (int i = tid; i < heads * HD; i += kThreads)
                    qs[i] = qptr[static_cast<size_t>(t) * heads * HD + i];
                for (int i = tid; i < heads; i += kThreads)
                    qs[heads * HD + i] = w[static_cast<size_t>(t) * 64 + i];
                it.barrier(sycl::access::fence_space::local_space);

                const int i = static_cast<int>(it.get_global_id(1));
                if (i >= n) return;
                float* o = out + static_cast<long long>(t) * out_stride;
                int ln, lk;
                rows_at_sycl(lim, t, ln, lk);
                int p = i;
                if (cand != nullptr) {
                    if (i >= lk * blk) { o[i] = -INFINITY; return; }
                    p = cand[static_cast<size_t>(t) * cand_stride + i / blk] * blk + (i % blk);
                }
                if (p >= ln) { o[i] = -INFINITY; return; }
                const uint8_t* kr = kc + static_cast<size_t>(p) * row_b;
                float acc[32];
#pragma unroll
                for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
                for (int c = 0; c < HD; c += 8) {
                    float kv[8];
                    if constexpr (KF == kKvFp4p) {
                        const uint32_t cw = rd_u32(kr + c / 2);
                        const float ks = ue8m0_val(kr[HD / 2 + c / 32]);
#pragma unroll
                        for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;
                    } else {
                        const uint16_t* bp = reinterpret_cast<const uint16_t*>(kr + c * 2);
#pragma unroll
                        for (int x = 0; x < 8; ++x) kv[x] = bf16_to_f32(bp[x]);
                    }
                    for (int h = 0; h < heads; ++h) {
                        float ssum = acc[h];
                        const int base = h * HD + c;
#pragma unroll
                        for (int x = 0; x < 8; ++x) ssum += qs[base + x] * kv[x];
                        acc[h] = ssum;
                    }
                }
                float ssum = 0.0f;
                for (int h = 0; h < heads; ++h) ssum += sycl::fmax(acc[h], 0.0f) * qs[heads * HD + h];
                o[i] = ssum;
            });
    });
}

void index_score(const float* q, const float* w, const void* k, int heads, int hd, int T, int n, const int* cand,
                 int cand_stride, int blk, const Rows& lim, float* out, long long out_stride, cudaStream_t s,
                 int kfmt) {
    if (hd != 128 || heads > 32 || n <= 0 || T <= 0) return;
    auto& sq = sycl_rt::queue_from_stream(s);
    if (kfmt == kKvFp4p)
        index_score_launch<kKvFp4p>(sq, q, w, static_cast<const uint8_t*>(k), heads, T, n, cand, cand_stride, blk, lim, out, out_stride);
    else if (kfmt == kKvBf16)
        index_score_launch<kKvBf16>(sq, q, w, static_cast<const uint8_t*>(k), heads, T, n, cand, cand_stride, blk, lim, out, out_stride);
}

void topk(const float* vals, long long stride, int T, const Rows& r, const int* cand, int cand_stride, int blk,
          int* out, int out_stride, cudaStream_t s) {
    if (T <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<unsigned, 1> hist(sycl::range<1>(256), cg);
        sycl::local_accessor<uint32_t, 1> s_state(sycl::range<1>(5), cg);  // prefix, mask, rem, cnt_gt, cnt_eq
        sycl::local_accessor<int, 1> wgt(sycl::range<1>(kWarps), cg);
        sycl::local_accessor<int, 1> weq(sycl::range<1>(kWarps), cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int wid = static_cast<int>(sg.get_group_linear_id());
                int n, k;
                rows_at_sycl(r, t, n, k);
                const float* vt = vals + static_cast<long long>(t) * stride;
                int* ot = out + static_cast<size_t>(t) * out_stride;
                const int* cd = (cand != nullptr) ? (cand + static_cast<size_t>(t) * cand_stride) : nullptr;
                if (n <= 0) return;
                if (k >= n) {
                    for (int i = tid; i < n; i += kThreads)
                        ot[i] = (cd != nullptr) ? (cd[i / blk] * blk + (i % blk)) : i;
                    return;
                }
                if (tid == 0) {
                    s_state[0] = 0u;
                    s_state[1] = 0u;
                    s_state[2] = static_cast<uint32_t>(k);
                    s_state[3] = 0u;
                    s_state[4] = 0u;
                }
                it.barrier(sycl::access::fence_space::local_space);
                for (int shift = 24; shift >= 0; shift -= 8) {
                    if (tid < 256) hist[tid] = 0u;
                    it.barrier(sycl::access::fence_space::local_space);
                    const uint32_t prefix = s_state[0], mask = s_state[1];
                    for (int i = tid; i < n; i += kThreads) {
                        const uint32_t u = ord_key(vt[i]);
                        if ((u & mask) == prefix) {
                            sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                ha(hist[(u >> shift) & 0xFFu]);
                            ha.fetch_add(1u);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0) {
                        const int rem = static_cast<int>(s_state[2]);
                        int cum = 0;
                        for (int d = 255; d >= 0; --d) {
                            const int h = static_cast<int>(hist[d]);
                            if (cum + h >= rem) {
                                s_state[0] = prefix | (static_cast<uint32_t>(d) << shift);
                                s_state[1] = mask | (0xFFu << shift);
                                s_state[2] = static_cast<uint32_t>(rem - cum);
                                break;
                            }
                            cum += h;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const uint32_t thr = s_state[0];
                const int remaining = static_cast<int>(s_state[2]);
                const int n_gt = k - remaining;
                for (int i0 = 0; i0 < n; i0 += kThreads) {
                    const int i = i0 + tid;
                    const uint32_t u = (i < n) ? ord_key(vt[i]) : 0u;
                    const int gt = (i < n && u > thr) ? 1 : 0;
                    const int eq = (i < n && u == thr) ? 1 : 0;
                    const int g_ex = sycl::exclusive_scan_over_group(sg, gt, sycl::plus<int>{});
                    const int e_ex = sycl::exclusive_scan_over_group(sg, eq, sycl::plus<int>{});
                    if (lane == 31) {
                        wgt[wid] = g_ex + gt;
                        weq[wid] = e_ex + eq;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0) {
                        int cg_base = static_cast<int>(s_state[3]);
                        int ce_base = static_cast<int>(s_state[4]);
                        for (int w = 0; w < kWarps; ++w) {
                            const int gn = wgt[w], en = weq[w];
                            wgt[w] = cg_base;
                            weq[w] = ce_base;
                            cg_base += gn;
                            ce_base += en;
                        }
                        s_state[3] = static_cast<uint32_t>(cg_base);
                        s_state[4] = static_cast<uint32_t>(ce_base);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    int slot = -1;
                    if (gt) slot = wgt[wid] + g_ex;
                    else if (eq) {
                        const int e = weq[wid] + e_ex;
                        if (e < remaining) slot = n_gt + e;
                    }
                    if (slot >= 0) ot[slot] = (cd != nullptr) ? (cd[i / blk] * blk + (i % blk)) : i;
                    it.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
}

void cand_blocks(const float* score, long long stride, int T, const Rows& r, int blk, float* bm, long long bm_stride,
                 int* out, int out_stride, cudaStream_t s) {
    if (T <= 0) return;
    int nb_max = 1;
    Rows rb = r;
    if (r.gen != 0) {
        rb.gen = 4;
        rb.blk = blk;
        nb_max = cdiv(static_cast<int>((r.p0 + T) / r.R), blk);
    } else {
        for (int t = 0; t < T; ++t) {
            rb.n[t] = cdiv(r.n[t], blk);
            rb.k[t] = r.k[t];
            if (rb.n[t] > nb_max) nb_max = rb.n[t];
        }
    }
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t gx = static_cast<size_t>(cdiv(nb_max, kThreads)) * kThreads;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int b = static_cast<int>(it.get_global_id(1));
            int n, k_;
            rows_at_sycl(r, t, n, k_);
            const int nb = (n + blk - 1) / blk;
            if (b >= nb) return;
            float m = -INFINITY;
            for (int j = 0; j < blk; ++j) {
                const int p = b * blk + j;
                if (p < n) m = sycl::fmax(m, score[static_cast<long long>(t) * stride + p]);
            }
            if (b == (n - 1) / blk) m = INFINITY;
            bm[static_cast<long long>(t) * bm_stride + b] = m;
        });
    topk(bm, bm_stride, T, rb, nullptr, 0, 1, out, out_stride, s);
}

// ---------------------------------------------------------------- sparse_attn
template <bool kContig>
static void sparse_attn_bf16_launch(sycl::queue& sq, const float* q, const uint16_t* win, const uint16_t* ckv,
                                    const int* sel, int sel_stride, AttnRows ar, const float* sink,
                                    int heads, int d, int T, float scale, float* out) {
    sq.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(512), cg);
        sycl::local_accessor<float, 1> sc(sycl::range<1>(kAttTile), cg);
        sycl::local_accessor<const uint16_t*, 1> rows(sycl::range<1>(kAttTile), cg);
        sycl::local_accessor<float, 1> sm_st(sycl::range<1>(3), cg);  // m_run, tile_scale, den
        cg.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(heads) * kThreads),
                              sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int h = static_cast<int>(it.get_group(1));
                const int tid = static_cast<int>(it.get_local_id(1));
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int wp = static_cast<int>(sg.get_group_linear_id());
                int n_win, n_sel, w0;
                if (ar.gen) {
                    const long long ta = ar.t0 + t, pa = ar.p0 + ta;
                    const long long first = sycl::max(static_cast<long long>(ar.win) - ar.p0, ta + 1);
                    w0 = static_cast<int>(first);
                    n_win = static_cast<int>(ar.win + ta - first + 1);
                    n_sel = (ar.R > 0) ? static_cast<int>(sycl::min(static_cast<long long>(ar.kcap), (pa + 1) / ar.R)) : 0;
                } else {
                    n_win = ar.nwin[t]; n_sel = ar.nsel[t]; w0 = ar.win0[t];
                }
                const uint16_t* wbase = win + static_cast<size_t>(w0) * d;
                const int* sl = sel + static_cast<size_t>(t) * sel_stride;
                for (int i = tid; i < d; i += kThreads) qs[i] = q[(static_cast<size_t>(t) * heads + h) * d + i];
                if (tid == 0) { sm_st[0] = -1e30f; sm_st[2] = 0.0f; }
                it.barrier(sycl::access::fence_space::local_space);
                float o0 = 0.0f, o1 = 0.0f;
                const int total = n_win + n_sel;
                for (int t0 = 0; t0 < total; t0 += kAttTile) {
                    const int nt = sycl::min(kAttTile, total - t0);
                    if (tid < nt) {
                        const int j = t0 + tid;
                        rows[tid] = (j < n_win) ? (wbase + static_cast<size_t>(j) * d)
                                                : (ckv + (kContig ? (static_cast<size_t>(t) * sel_stride + (j - n_win))
                                                                  : static_cast<size_t>(sl[j - n_win])) * d);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int jj = wp; jj < nt; jj += kWarps) {
                        const uint16_t* rr = rows[jj] + lane * 16;
                        float ssum = 0.0f;
#pragma unroll
                        for (int x = 0; x < 16; ++x) ssum += qs[lane * 16 + x] * bf16_to_f32(rr[x]);
                        ssum = sg_sum(sg, ssum);
                        if (lane == 0) sc[jj] = ssum * scale;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (wp == 0) {
                        float m = -INFINITY;
                        for (int j = lane; j < nt; j += 32) m = sycl::fmax(m, sc[j]);
                        m = sg_max(sg, m);
                        const float m_old = sm_st[0];
                        const float m_new = sycl::fmax(m_old, m);
                        float ssum = 0.0f;
                        for (int j = lane; j < nt; j += 32) {
                            const float p = sycl::exp(sc[j] - m_new);
                            sc[j] = p;
                            ssum += p;
                        }
                        ssum = sg_sum(sg, ssum);
                        if (lane == 0) {
                            const float ts = sycl::exp(m_old - m_new);
                            sm_st[1] = ts;
                            sm_st[2] = sm_st[2] * ts + ssum;
                            sm_st[0] = m_new;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const float cs = sm_st[1];
                    o0 *= cs;
                    o1 *= cs;
                    const int c = tid * 2;
                    for (int j = 0; j < nt; ++j) {
                        const uint16_t* rr = rows[j] + c;
                        o0 += sc[j] * bf16_to_f32(rr[0]);
                        o1 += sc[j] * bf16_to_f32(rr[1]);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float den = sm_st[2] + sycl::exp(sink[h] - sm_st[0]);
                const int c = tid * 2;
                float* ov = out + (static_cast<size_t>(t) * heads + h) * d;
                ov[c] = o0 / den;
                ov[c + 1] = o1 / den;
            });
    });
}

template <int G>
static void sparse_attn_packed_launch(sycl::queue& sq, const float* q, const uint16_t* win, const uint8_t* ckv,
                                      const int* sel, int sel_stride, AttnRows ar, const float* sink,
                                      int heads, int T, float scale, float* out) {
    constexpr int d = 512, W = kWarps / G;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    const size_t nblocks_x = static_cast<size_t>(heads / G);
    sq.submit([&](sycl::handler& cg) {
        sycl::local_accessor<uint16_t, 1> tile(sycl::range<1>(kStage * d), cg);
        sycl::local_accessor<float, 1> sc(sycl::range<1>(G * kAttTile), cg);
        sycl::local_accessor<const uint8_t*, 1> rows(sycl::range<1>(kAttTile), cg);
        sycl::local_accessor<float, 1> m_run_s(sycl::range<1>(G), cg);
        sycl::local_accessor<float, 1> tile_scale_s(sycl::range<1>(G), cg);
        sycl::local_accessor<float, 1> den_s(sycl::range<1>(G), cg);
        cg.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), nblocks_x * kThreads),
                              sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int hb = static_cast<int>(it.get_group(1)) * G;
                const int tid = static_cast<int>(it.get_local_id(1));
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int wp = static_cast<int>(sg.get_group_linear_id());
                const int gw = wp / W, wr = wp % W;
                int n_win, n_sel, w0;
                if (ar.gen) {
                    const long long ta = ar.t0 + t, pa = ar.p0 + ta;
                    const long long first = sycl::max(static_cast<long long>(ar.win) - ar.p0, ta + 1);
                    w0 = static_cast<int>(first);
                    n_win = static_cast<int>(ar.win + ta - first + 1);
                    n_sel = (ar.R > 0) ? static_cast<int>(sycl::min(static_cast<long long>(ar.kcap), (pa + 1) / ar.R)) : 0;
                } else {
                    n_win = ar.nwin[t]; n_sel = ar.nsel[t]; w0 = ar.win0[t];
                }
                const uint16_t* wbase = win + static_cast<size_t>(w0) * d;
                const int* sl = sel + static_cast<size_t>(t) * sel_stride;
                float qr[16];
#pragma unroll
                for (int x = 0; x < 16; ++x) qr[x] = q[(static_cast<size_t>(t) * heads + hb + gw) * d + lane * 16 + x];
                if (tid < G) { m_run_s[tid] = -1e30f; den_s[tid] = 0.0f; }
                float o0[G], o1[G];
#pragma unroll
                for (int g = 0; g < G; ++g) { o0[g] = 0.0f; o1[g] = 0.0f; }
                const int c = tid * 2;
                const int sr = tid >> 4, part = tid & 15;
                uint16_t* tile_p = tile.get_multi_ptr<sycl::access::decorated::no>().get();
                auto stage = [&](int t0, int s0, int n) {
                    if (sr >= n) return;
                    const int j = s0 + sr;
                    uint16_t* dst = tile_p + sr * d + part * 32;
                    if (t0 + j < n_win) {
                        const uint16_t* src = reinterpret_cast<const uint16_t*>(rows[j]) + part * 32;
#pragma unroll
                        for (int x = 0; x < 32; ++x) dst[x] = src[x];
                    } else {
                        unpack32_sycl(rows[j], part, dst);
                    }
                };
                const int total = n_win + n_sel;
                for (int t0 = 0; t0 < total; t0 += kAttTile) {
                    const int nt = sycl::min(kAttTile, total - t0);
                    if (tid < nt) {
                        const int j = t0 + tid;
                        rows[tid] = (j < n_win) ? reinterpret_cast<const uint8_t*>(wbase + static_cast<size_t>(j) * d)
                                                : (ckv + static_cast<size_t>(sl[j - n_win]) * crow);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int s0 = 0; s0 < nt; s0 += kStage) {
                        const int n = sycl::min(kStage, nt - s0);
                        stage(t0, s0, n);
                        it.barrier(sycl::access::fence_space::local_space);
                        for (int r = wr; r < n; r += W) {
                            const uint16_t* vr = tile_p + r * d + lane * 16;
                            float ssum = 0.0f;
#pragma unroll
                            for (int x = 0; x < 16; ++x) ssum += qr[x] * bf16_to_f32(vr[x]);
                            ssum = sg_sum(sg, ssum);
                            if (lane == 0) sc[gw * kAttTile + s0 + r] = ssum * scale;
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    if (wp < G) {
                        float* scg = sc.get_multi_ptr<sycl::access::decorated::no>().get() + wp * kAttTile;
                        float m = -INFINITY;
                        for (int j = lane; j < nt; j += 32) m = sycl::fmax(m, scg[j]);
                        m = sg_max(sg, m);
                        const float m_old = m_run_s[wp];
                        const float m_new = sycl::fmax(m_old, m);
                        float ssum = 0.0f;
                        for (int j = lane; j < nt; j += 32) {
                            const float p = sycl::exp(scg[j] - m_new);
                            scg[j] = p;
                            ssum += p;
                        }
                        ssum = sg_sum(sg, ssum);
                        if (lane == 0) {
                            const float ts = sycl::exp(m_old - m_new);
                            tile_scale_s[wp] = ts;
                            den_s[wp] = den_s[wp] * ts + ssum;
                            m_run_s[wp] = m_new;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        const float cs = tile_scale_s[g];
                        o0[g] *= cs;
                        o1[g] *= cs;
                    }
                    for (int s0 = 0; s0 < nt; s0 += kStage) {
                        const int n = sycl::min(kStage, nt - s0);
                        stage(t0, s0, n);
                        it.barrier(sycl::access::fence_space::local_space);
                        for (int r = 0; r < n; ++r) {
                            const uint16_t* vr = tile_p + r * d + c;
                            const float v0 = bf16_to_f32(vr[0]), v1 = bf16_to_f32(vr[1]);
#pragma unroll
                            for (int g = 0; g < G; ++g) {
                                const float wv = sc[g * kAttTile + s0 + r];
                                o0[g] += wv * v0;
                                o1[g] += wv * v1;
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float den = den_s[g] + sycl::exp(sink[hb + g] - m_run_s[g]);
                    float* ov = out + (static_cast<size_t>(t) * heads + hb + g) * d;
                    ov[c] = o0[g] / den;
                    ov[c + 1] = o1[g] / den;
                }
            });
    });
}

void sparse_attn(const float* q, const uint16_t* win, const void* ckv, const int* sel, int sel_stride,
                 const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out, cudaStream_t s,
                 int ckv_fmt, int heads_per_block, const AttnScratch* scr) {
    if (d != 512 || T <= 0 || (ckv_fmt != kKvFp4 && ckv_fmt != kKvBf16)) return;
    auto& sq = sycl_rt::queue_from_stream(s);
    if (ckv_fmt == kKvBf16) {
        sparse_attn_bf16_launch<false>(sq, q, win, static_cast<const uint16_t*>(ckv), sel, sel_stride, a, sink, heads, d, T, scale, out);
        return;
    }
    const bool few = (heads_per_block == -1) || (heads_per_block == 0 && T <= kAttnScratchT);
    if (few && scr != nullptr && scr->rows != nullptr && T <= scr->max_t && sel_stride <= scr->cap) {
        const size_t gx = static_cast<size_t>(cdiv(sel_stride, kStage)) * kThreads;
        const uint8_t* cptr = static_cast<const uint8_t*>(ckv);
        const int cap = scr->cap;
        uint16_t* srows = scr->rows;
        const size_t crow = kv_row_bytes(kKvFp4, 512);
        sq.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(1));
                const int i = static_cast<int>(it.get_group(1)) * kStage + (tid >> 4);
                const int part = tid & 15;
                int n_sel;
                if (a.gen) {
                    const long long pa = a.p0 + a.t0 + t;
                    n_sel = (a.R > 0) ? static_cast<int>(sycl::min(static_cast<long long>(a.kcap), (pa + 1) / a.R)) : 0;
                } else {
                    n_sel = a.nsel[t];
                }
                if (i >= n_sel) return;
                const size_t r = static_cast<size_t>(t) * cap + i;
                unpack32_sycl(cptr + static_cast<size_t>(sel[static_cast<size_t>(t) * sel_stride + i]) * crow, part,
                              srows + r * 512 + part * 32);
            });
        sparse_attn_bf16_launch<true>(sq, q, win, scr->rows, nullptr, scr->cap, a, sink, heads, d, T, scale, out);
        return;
    }
    int G = heads_per_block;
    if (G != 1 && G != 2 && G != 4 && G != 8) {
        const int cus = static_cast<int>(std::max<uint32_t>(1u, sycl_rt::device_info(sycl_rt::device_from_stream(s)).max_compute_units));
        G = 8;
        while (G > 1 && ((heads % G) != 0 || (heads / G) * T < 2 * cus)) G /= 2;
    }
    if ((heads % G) != 0) G = 1;
    const uint8_t* cptr = static_cast<const uint8_t*>(ckv);
    if (G == 8) sparse_attn_packed_launch<8>(sq, q, win, cptr, sel, sel_stride, a, sink, heads, T, scale, out);
    else if (G == 4) sparse_attn_packed_launch<4>(sq, q, win, cptr, sel, sel_stride, a, sink, heads, T, scale, out);
    else if (G == 2) sparse_attn_packed_launch<2>(sq, q, win, cptr, sel, sel_stride, a, sink, heads, T, scale, out);
    else sparse_attn_packed_launch<1>(sq, q, win, cptr, sel, sel_stride, a, sink, heads, T, scale, out);
}

// ---------------------------------------------------------------- ring_to_ext / ext_to_ring / ring_restore
void ring_to_ext(const uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, cudaStream_t s) {
    if (n <= 0 || d <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t rb = kv_row_bytes(kKvFp8, d);
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * kThreads, kThreads),
        [=](sycl::nd_item<1> it) {
            const int r = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const long long p = static_cast<long long>(p0) - n + r;
            const uint8_t* row = ring + static_cast<size_t>(p >= 0 ? p % n : 0) * rb;
            for (int e = tid; e < d; e += kThreads)
                ext[static_cast<size_t>(r) * d + e] = (p >= 0) ? f32_to_bf16(e4m3_val(row[e]) * ue8m0_val(row[d + e / 32])) : uint16_t(0);
        });
}

void ext_to_ring(const uint16_t* ext, uint8_t* ring, int64_t p0, int n, int T, int d, cudaStream_t s, uint8_t* backup) {
    if (T <= 0 || (d % 32) != 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t rb = kv_row_bytes(kKvFp8, d);
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * kThreads, kThreads),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const auto sg = it.get_sub_group();
            if (T - t > n) return;
            uint8_t* row = ring + static_cast<size_t>((static_cast<long long>(p0) + t) % n) * rb;
            if (backup != nullptr) {
                for (size_t i = static_cast<size_t>(tid); i < rb; i += kThreads)
                    backup[static_cast<size_t>(t) * rb + i] = row[i];
                it.barrier(sycl::access::fence_space::global_space);
            }
            const uint16_t* src = ext + static_cast<size_t>(n + t) * d;
            for (int e0 = 0; e0 < d; e0 += kThreads) {
                const int e = e0 + tid;
                const float v = (e < d) ? bf16_to_f32(src[e]) : 0.0f;
                uint32_t a = sycl::bit_cast<uint32_t>(v) & 0x7FFFFFFFu;
#pragma unroll
                for (uint32_t o = 16u; o > 0u; o >>= 1) a = sycl::max(a, sycl::permute_group_by_xor(sg, a, o));
                const int k = (a == 0u) ? 0 : (static_cast<int>(a >> 23) - 135 + ((a & 0x7FFFFFu) > 0x600000u ? 1 : 0));
                if (e >= d) continue;
                row[e] = static_cast<uint8_t>(e4m3_code(v, k));
                if ((e & 31) == 0) row[d + e / 32] = static_cast<uint8_t>(k + 127);
            }
        });
}

void ring_restore(uint8_t* ring, const uint8_t* backup, int64_t p0, int n, int keep, int T, int d, cudaStream_t s) {
    if (T <= keep) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t rb = kv_row_bytes(kKvFp8, d);
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T - keep) * kThreads, kThreads),
        [=](sycl::nd_item<1> it) {
            const int t = keep + static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            uint8_t* row = ring + static_cast<size_t>((static_cast<long long>(p0) + t) % n) * rb;
            for (size_t i = static_cast<size_t>(tid); i < rb; i += kThreads)
                row[i] = backup[static_cast<size_t>(t) * rb + i];
        });
}

void ring_restore_batch(const RingBatch& b, int64_t p0, int n, int keep, int T, int d, cudaStream_t s) {
    if (T <= keep || b.n <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t rb = kv_row_bytes(kKvFp8, d);
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(b.n), static_cast<size_t>(T - keep) * kThreads),
                          sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) {
            const int li = static_cast<int>(it.get_group(0));
            const int t = keep + static_cast<int>(it.get_group(1));
            const int tid = static_cast<int>(it.get_local_id(1));
            uint8_t* row = b.ring[li] + static_cast<size_t>((static_cast<long long>(p0) + t) % n) * rb;
            const uint8_t* src = b.bak[li] + static_cast<size_t>(t) * rb;
            for (size_t i = static_cast<size_t>(tid); i < rb; i += kThreads) row[i] = src[i];
        });
}

// ---------------------------------------------------------------- engram
void engram_dequant(const uint8_t* rows, const uint8_t* scales, int n, int hd, float* out, cudaStream_t s,
                    int fmt, size_t row_stride) {
    if (n <= 0 || hd <= 0) return;
    const size_t rs = row_stride ? row_stride : static_cast<size_t>(hd);
    auto& q = sycl_rt::queue_from_stream(s);
    const auto iq = sycl_rt::iq_tables_of(sycl_rt::device_from_stream(s));
    const int8_t* k_iq4nl = iq.kvalues_iq4nl;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n) * kThreads, kThreads),
        [=](sycl::nd_item<1> it) {
            const int r = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const uint8_t* row = rows + static_cast<size_t>(r) * rs;
            if (fmt == 4) {
                for (int e = tid; e < hd; e += kThreads)
                    out[static_cast<size_t>(r) * hd + e] = bf16_to_f32(rd_u16(row + e * 2));
                return;
            }
            if (fmt == 5) {
                for (int e = tid; e < hd; e += kThreads) {
                    const uint8_t* blk = row + static_cast<size_t>(e / 32) * 34;
                    out[static_cast<size_t>(r) * hd + e] = f16_to_f32(rd_u16(blk)) * static_cast<float>(static_cast<int8_t>(blk[2 + (e & 31)]));
                }
                return;
            }
            if (fmt == 1) {
                for (int e = tid; e < hd; e += kThreads)
                    out[static_cast<size_t>(r) * hd + e] = q6k_value_sycl(row + static_cast<size_t>(e / 256) * 210, e & 255);
                return;
            }
            if (fmt == 2) {
                for (int e = tid; e < hd; e += kThreads) {
                    const uint8_t* blk = row + static_cast<size_t>(e / 32) * 18;
                    const uint8_t qv = blk[2 + (e & 15)];
                    const int nib = (e & 16) ? (qv >> 4) : (qv & 15);
                    out[static_cast<size_t>(r) * hd + e] = f16_to_f32(rd_u16(blk)) * static_cast<float>(k_iq4nl[nib]);
                }
                return;
            }
            for (int e = tid; e < hd; e += kThreads) {
                const float hv = e4m3_val(row[e]);
                const uint8_t sb = scales[static_cast<size_t>(r) * (hd / 32) + e / 32];
                const float sc = (sb == 0xFFu) ? sycl::bit_cast<float>(0x7FC00000u)
                               : (sb == 0u)    ? 5.877471754111438e-39f
                                               : sycl::bit_cast<float>(static_cast<uint32_t>(sb) << 23);
                out[static_cast<size_t>(r) * hd + e] = hv * sc;
            }
        });
}

void engram_dequant_tok(const uint8_t* src, size_t per, int cols, int T, int hd, float* out, cudaStream_t s,
                        int fmt, size_t row_stride) {
    if (T <= 0 || cols <= 0 || hd <= 0) return;
    const size_t rs = row_stride ? row_stride : static_cast<size_t>(hd);
    auto& q = sycl_rt::queue_from_stream(s);
    const auto iq = sycl_rt::iq_tables_of(sycl_rt::device_from_stream(s));
    const int8_t* k_iq4nl = iq.kvalues_iq4nl;
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T * cols) * kThreads, kThreads),
        [=](sycl::nd_item<1> it) {
            const int r = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const int t = r / cols, c = r - t * cols;
            const uint8_t* row = src + static_cast<size_t>(t) * per + static_cast<size_t>(c) * rs;
            const uint8_t* scs = src + static_cast<size_t>(t) * per + static_cast<size_t>(cols) * rs + static_cast<size_t>(c) * (hd / 32);
            if (fmt == 4) {
                for (int e = tid; e < hd; e += kThreads)
                    out[static_cast<size_t>(r) * hd + e] = bf16_to_f32(rd_u16(row + e * 2));
                return;
            }
            if (fmt == 5) {
                for (int e = tid; e < hd; e += kThreads) {
                    const uint8_t* blk = row + static_cast<size_t>(e / 32) * 34;
                    out[static_cast<size_t>(r) * hd + e] = f16_to_f32(rd_u16(blk)) * static_cast<float>(static_cast<int8_t>(blk[2 + (e & 31)]));
                }
                return;
            }
            if (fmt == 1) {
                for (int e = tid; e < hd; e += kThreads)
                    out[static_cast<size_t>(r) * hd + e] = q6k_value_sycl(row + static_cast<size_t>(e / 256) * 210, e & 255);
                return;
            }
            if (fmt == 2) {
                for (int e = tid; e < hd; e += kThreads) {
                    const uint8_t* blk = row + static_cast<size_t>(e / 32) * 18;
                    const uint8_t qv = blk[2 + (e & 15)];
                    const int nib = (e & 16) ? (qv >> 4) : (qv & 15);
                    out[static_cast<size_t>(r) * hd + e] = f16_to_f32(rd_u16(blk)) * static_cast<float>(k_iq4nl[nib]);
                }
                return;
            }
            for (int e = tid; e < hd; e += kThreads) {
                const float hv = e4m3_val(row[e]);
                const uint8_t sb = scs[e / 32];
                const float sc = (sb == 0xFFu) ? sycl::bit_cast<float>(0x7FC00000u)
                               : (sb == 0u)    ? 5.877471754111438e-39f
                                               : sycl::bit_cast<float>(static_cast<uint32_t>(sb) << 23);
                out[static_cast<size_t>(r) * hd + e] = hv * sc;
            }
        });
}

void engram_gate(float* h, const float* kv, const float* w, int hc, int dim, int T, float eps, cudaStream_t s) {
    if (T <= 0 || hc <= 0 || dim <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWarps), cg);
        cg.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(hc) * kThreads),
                              sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int k = static_cast<int>(it.get_group(1));
                const int tid = static_cast<int>(it.get_local_id(1));
                const auto sg = it.get_sub_group();
                float* hk = h + (static_cast<size_t>(t) * hc + k) * dim;
                const float* kvt = kv + static_cast<size_t>(t) * (hc + 1) * dim;
                const float* key = kvt + static_cast<size_t>(k) * dim;
                const float* val = kvt + static_cast<size_t>(hc) * dim;
                const float* wk = w + static_cast<size_t>(k) * dim;
                float sh = 0.0f, sk = 0.0f, sd = 0.0f;
                for (int e = tid; e < dim; e += kThreads) {
                    const float hv = hk[e], kv_ = key[e];
                    sh += hv * hv;
                    sk += kv_ * kv_;
                    sd += hv * wk[e] * kv_;
                }
                float* rp = red.get_multi_ptr<sycl::access::decorated::no>().get();
                sh = wg_sum2<kWarps>(it, sg, sh, rp);
                sk = wg_sum2<kWarps>(it, sg, sk, rp);
                sd = wg_sum2<kWarps>(it, sg, sd, rp);
                const float rstd = sycl::rsqrt(sh / static_cast<float>(dim) + eps) * sycl::rsqrt(sk / static_cast<float>(dim) + eps);
                const float dot = sd * rstd * sycl::rsqrt(static_cast<float>(dim));
                const float sq = sycl::copysign(sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f)), dot);
                const float gate = 1.0f / (1.0f + sycl::exp(-sq));
                for (int e = tid; e < dim; e += kThreads) hk[e] = hk[e] + gate * val[e];
            });
    });
}

// ---------------------------------------------------------------- gather / combine / moe_sort / moe_combine / init_pre
void gather_rows(const float* x, const Gather& g, int n, int cols, float* out, cudaStream_t s) {
    if (n <= 0 || cols <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t gx = static_cast<size_t>(cdiv(cols, kThreads)) * kThreads;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) {
            const int r = static_cast<int>(it.get_group(0));
            const int c = static_cast<int>(it.get_global_id(1));
            if (c < cols) out[static_cast<size_t>(r) * cols + c] = x[static_cast<size_t>(g.src[r]) * cols + c];
        });
}

void combine(const float* ed, const float* cpu, const float* sh, const Combine& cm, int T, int dim, float* out,
             cudaStream_t s) {
    if (T <= 0 || dim <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t gx = static_cast<size_t>(cdiv(dim, kThreads)) * kThreads;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int e = static_cast<int>(it.get_global_id(1));
            if (e >= dim) return;
            float a = 0.0f;
            for (int j = 0; j < cm.n[t]; ++j) a += cm.w[t][j] * ed[static_cast<size_t>(cm.row[t][j]) * dim + e];
            if (cpu != nullptr && cm.cpu[t]) a += cpu[static_cast<size_t>(t) * dim + e];
            if (sh != nullptr) a += sh[static_cast<size_t>(t) * dim + e];
            out[static_cast<size_t>(t) * dim + e] = a;
        });
}

template <bool FILL>
static void moe_sort_pass(sycl::queue& q, const int* idx, int T, int k, const int* vs, int n_vs,
                          int* bounds, int* row_tok, int* pos) {
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<int, 1> warp_n(sycl::range<1>(kWarps), cg);
        sycl::local_accessor<int, 1> base_s(sycl::range<1>(1), cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_vs) * kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int slot = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int wp = static_cast<int>(sg.get_group_linear_id());
                if (tid == 0) base_s[0] = FILL ? bounds[slot] : 0;
                it.barrier(sycl::access::fence_space::local_space);
                const int n = T * k;
                for (int q0 = 0; q0 < n; q0 += kThreads) {
                    const int qi = q0 + tid;
                    const int t = qi / k, i = qi - t * k;
                    const int hit = (qi < n && vs[idx[static_cast<size_t>(t) * kPicks + i]] == slot) ? 1 : 0;
                    const int ex = sycl::exclusive_scan_over_group(sg, hit, sycl::plus<int>{});
                    if (lane == 31) warp_n[wp] = ex + hit;
                    it.barrier(sycl::access::fence_space::local_space);
                    int before = 0, total = 0;
                    for (int w = 0; w < kWarps; ++w) {
                        if (w < wp) before += warp_n[w];
                        total += warp_n[w];
                    }
                    if constexpr (FILL) {
                        if (hit) {
                            const int r = base_s[0] + before + ex;
                            row_tok[r] = t;
                            pos[static_cast<size_t>(t) * kPicks + i] = r;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid == 0) base_s[0] += total;
                    it.barrier(sycl::access::fence_space::local_space);
                }
                if constexpr (!FILL) {
                    if (tid == 0) bounds[slot + 1] = base_s[0];
                }
            });
    });
}

void moe_sort(const int* idx, int T, int k, const int* vs, int n_vs, int* bounds, int* row_tok, int* pos,
              cudaStream_t s) {
    if (n_vs <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    moe_sort_pass<false>(q, idx, T, k, vs, n_vs, bounds, row_tok, pos);
    q.single_task([=]() {
        bounds[0] = 0;
        for (int sv = 0; sv < n_vs; ++sv) bounds[sv + 1] += bounds[sv];
    });
    moe_sort_pass<true>(q, idx, T, k, vs, n_vs, bounds, row_tok, pos);
}

void moe_combine(float* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1, int dim,
                 cudaStream_t s) {
    if (r1 <= r0 || T <= 0 || dim <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t gx = static_cast<size_t>(cdiv(dim, kThreads)) * kThreads;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int e = static_cast<int>(it.get_global_id(1));
            if (e >= dim) return;
            float a = acc[static_cast<size_t>(t) * dim + e];
            bool any = false;
            for (int i = 0; i < k; ++i) {
                const int r = pos[static_cast<size_t>(t) * kPicks + i];
                if (r < r0 || r >= r1) continue;
                a = sycl::fma(w[static_cast<size_t>(t) * kPicks + i], y[static_cast<size_t>(r - r0) * dim + e], a);
                any = true;
            }
            if (any) acc[static_cast<size_t>(t) * dim + e] = a;
        });
}

void init_pre(float* pre, int T, cudaStream_t s) {
    if (T <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.parallel_for(sycl::range<1>(static_cast<size_t>(T) * 8u), [=](sycl::id<1> id) {
        const size_t i = id[0];
        pre[i] = ((i % 8u) == 0u) ? 1.0f : 0.0f;
    });
}

// ---------------------------------------------------------------- DSpark drafter helpers
void hc_mean(const float* h, int T, int hc, int dim, float* out, long long out_stride, cudaStream_t s) {
    if (T <= 0 || dim <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t gx = static_cast<size_t>(cdiv(dim, kThreads)) * kThreads;
    q.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), gx), sycl::range<2>(1, kThreads)),
        [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int e = static_cast<int>(it.get_global_id(1));
            if (e >= dim) return;
            float a = 0.0f;
            for (int st = 0; st < hc; ++st) a += h[(static_cast<size_t>(t) * hc + st) * dim + e];
            out[static_cast<long long>(t) * out_stride + e] = a / static_cast<float>(hc);
        });
}

void iota_rows(int* out, int T, int n, int stride, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 64u, 64u), [=](sycl::nd_item<1> it) {
        const int t = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        for (int i = tid; i < n; i += 64) out[static_cast<size_t>(t) * stride + i] = i;
    });
}

void markov_add(float* logits, const uint16_t* E, const uint16_t* H, const int* tok, int V, int R, cudaStream_t s) {
    if (V <= 0 || R <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    sycl_w4::w4_invalidate_head_argmax(sycl_rt::device_from_stream(s), logits);
    const size_t gx = static_cast<size_t>(cdiv(V, kWarps)) * kThreads;
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> er(sycl::range<1>(static_cast<size_t>(R)), cg);
        cg.parallel_for(sycl::nd_range<1>(gx, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int tid = static_cast<int>(it.get_local_id(0));
                const uint16_t* erow = E + static_cast<size_t>(*tok) * R;
                for (int i = tid; i < R; i += kThreads) er[i] = bf16_to_f32(erow[i]);
                it.barrier(sycl::access::fence_space::local_space);
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int v = static_cast<int>(it.get_group(0)) * kWarps + static_cast<int>(sg.get_group_linear_id());
                if (v >= V) return;
                const uint16_t* hr = H + static_cast<size_t>(v) * R;
                float a = 0.0f;
                for (int c = lane * 8; c < R; c += 32 * 8) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        if (c + i < R) a += f16_to_f32(hr[c + i]) * er[c + i];
                }
                a = sg_sum(sg, a);
                if (lane == 0) logits[v] += a;
            });
    });
}

void markov_add_q8(float* logits, const uint16_t* E, const uint8_t* Hq, const int* tok, int V, int R, cudaStream_t s) {
    if (V <= 0 || R <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    sycl_w4::w4_invalidate_head_argmax(sycl_rt::device_from_stream(s), logits);
    const size_t gx = static_cast<size_t>(cdiv(V, kWarps)) * kThreads;
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> er(sycl::range<1>(static_cast<size_t>(R)), cg);
        cg.parallel_for(sycl::nd_range<1>(gx, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int tid = static_cast<int>(it.get_local_id(0));
                const uint16_t* erow = E + static_cast<size_t>(*tok) * R;
                for (int i = tid; i < R; i += kThreads) er[i] = bf16_to_f32(erow[i]);
                it.barrier(sycl::access::fence_space::local_space);
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int v = static_cast<int>(it.get_group(0)) * kWarps + static_cast<int>(sg.get_group_linear_id());
                if (v >= V) return;
                const uint8_t* hr = Hq + static_cast<size_t>(v) * static_cast<size_t>(R / 32) * 34;
                float a = 0.0f;
                for (int c = lane * 8; c < R; c += 32 * 8) {
                    const uint8_t* blk = hr + static_cast<size_t>(c >> 5) * 34;
                    const float d = f16_to_f32(rd_u16(blk));
                    const int8_t* qp = reinterpret_cast<const int8_t*>(blk + 2 + (c & 31));
                    float t = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) t += static_cast<float>(qp[i]) * er[c + i];
                    a += d * t;
                }
                a = sg_sum(sg, a);
                if (lane == 0) logits[v] += a;
            });
    });
}

void markov_share(float* logits, const uint16_t* H, const uint16_t* erow, int vn, int R, cudaStream_t s) {
    if (vn <= 0 || R <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    const size_t gx = static_cast<size_t>(cdiv(vn, kWarps)) * kThreads;
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> er(sycl::range<1>(static_cast<size_t>(R)), cg);
        cg.parallel_for(sycl::nd_range<1>(gx, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int tid = static_cast<int>(it.get_local_id(0));
                for (int i = tid; i < R; i += kThreads) er[i] = bf16_to_f32(erow[i]);
                it.barrier(sycl::access::fence_space::local_space);
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int v = static_cast<int>(it.get_group(0)) * kWarps + static_cast<int>(sg.get_group_linear_id());
                if (v >= vn) return;
                const uint16_t* hr = H + static_cast<size_t>(v) * R;
                float a = 0.0f;
                for (int c = lane * 8; c < R; c += 32 * 8) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        if (c + i < R) a += f16_to_f32(hr[c + i]) * er[c + i];
                }
                a = sg_sum(sg, a);
                if (lane == 0) logits[v] += a;
            });
    });
}

void argmax_share(const float* row, int vn, int v0, unsigned* slot, unsigned seq, cudaStream_t s) {
    auto& q = sycl_rt::queue_from_stream(s);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(kWarps), cg);
        sycl::local_accessor<int, 1>   si(sycl::range<1>(kWarps), cg);
        cg.parallel_for(sycl::nd_range<1>(kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int wp = static_cast<int>(sg.get_group_linear_id());
                float bv = sycl::bit_cast<float>(0xFF800000u);
                int bi = 0x7fffffff;
                for (int i = tid; i < vn; i += kThreads) {
                    const float x = row[i];
                    if (x > bv) { bv = x; bi = i; }
                }
                for (uint32_t o = 16u; o > 0u; o >>= 1) {
                    const float ov = sycl::permute_group_by_xor(sg, bv, o);
                    const int oi = sycl::permute_group_by_xor(sg, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { sv[wp] = bv; si[wp] = bi; }
                it.barrier(sycl::access::fence_space::local_space);
                if (tid == 0) {
                    for (int w = 1; w < kWarps; ++w)
                        if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
                    slot[0] = sycl::bit_cast<unsigned>(bv);
                    slot[1] = static_cast<unsigned>(v0 + (bi == 0x7fffffff ? 0 : bi));
                    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
                    sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                     sycl::access::address_space::global_space>
                        aref(slot[2]);
                    aref.store(seq, sycl::memory_order::release);
                }
            });
    });
}

void markov_pick(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E, uint16_t* erow, int R,
                 cudaStream_t s) {
    auto& q = sycl_rt::queue_from_stream(s);
    unsigned* sl_mut = const_cast<unsigned*>(slots);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<int, 1> pick(sycl::range<1>(1), cg);
        cg.parallel_for(sycl::nd_range<1>(kThreads, kThreads), [=](sycl::nd_item<1> it) {
            const int tid = static_cast<int>(it.get_local_id(0));
            if (tid < nm) {
                sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                 sycl::access::address_space::global_space>
                    aref(sl_mut[static_cast<size_t>(tid) * 4 + 2]);
                while (static_cast<int>(aref.load(sycl::memory_order::acquire) - seq) < 0) {}
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (tid == 0) {
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
                float bv = sycl::bit_cast<float>(0xFF800000u);
                int bi = 0x7fffffff;
                for (int m = 0; m < nm; ++m) {
                    const float v = sycl::bit_cast<float>(sl_mut[static_cast<size_t>(m) * 4]);
                    const int i = static_cast<int>(sl_mut[static_cast<size_t>(m) * 4 + 1]);
                    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
                }
                if (bi == 0x7fffffff) bi = 0;   // all slots NaN or nm == 0: match argmax_share's fallback
                pick[0] = bi;
                *tok = bi;
            }
            it.barrier(sycl::access::fence_space::local_space);
            const int pk = pick[0];
            for (int i = tid; i < R; i += kThreads) erow[i] = E[static_cast<size_t>(pk) * R + i];
        });
    });
}

void confidence(const float* x, const uint16_t* E, const int* tok, const float* w, int T, int dim, int R, float* out,
                cudaStream_t s) {
    if (T <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.submit([&](sycl::handler& cg) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(kWarps), cg);
        cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * kThreads, kThreads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const auto sg = it.get_sub_group();
                const float* xt = x + static_cast<size_t>(t) * dim;
                const uint16_t* er = E + static_cast<size_t>(tok[t]) * R;
                float a = 0.0f;
                for (int i = tid; i < dim + R; i += kThreads)
                    a += w[i] * ((i < dim) ? xt[i] : bf16_to_f32(er[i - dim]));
                a = wg_sum<kWarps>(it, sg, a, red.get_multi_ptr<sycl::access::decorated::no>().get());
                if (tid == 0) out[t] = 1.0f / (1.0f + sycl::exp(-a));
            });
    });
}

// ---------------------------------------------------------------- xfer / flags / tab_set / allreduce
void win_submit(cudaStream_t /*s*/) {
    // Level Zero v2 immediate command lists submit immediately.
}

void xfer_put(const Xfer& x, unsigned* flag, unsigned seq, unsigned* /*cnt*/, cudaStream_t s) {
    auto& q = sycl_rt::queue_from_stream(s);
    for (int i = 0; i < x.n; ++i) {
        if (x.bytes[i] > 0) q.memcpy(x.dst[i], x.src[i], x.bytes[i]);
    }
    if (flag != nullptr) set_flag(flag, seq, s);
}

void xfer_get(const Xfer& x, const unsigned* flag, unsigned seq, cudaStream_t s) {
    if (flag != nullptr) wait_flags(flag, 1, 1, seq, s);
    auto& q = sycl_rt::queue_from_stream(s);
    for (int i = 0; i < x.n; ++i) {
        if (x.bytes[i] > 0) q.memcpy(x.dst[i], x.src[i], x.bytes[i]);
    }
}

void wait_flags(const unsigned* flags, int n, int stride, unsigned seq, cudaStream_t s) {
    if (n <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    unsigned* fm = const_cast<unsigned*>(flags);
    q.single_task([=]() {
        for (int i = 0; i < n; ++i) {
            sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>
                aref(fm[static_cast<size_t>(i) * stride]);
            while (static_cast<int>(aref.load(sycl::memory_order::acquire) - seq) < 0) {}
        }
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    });
}

void set_flag(unsigned* flag, unsigned v, cudaStream_t s) {
    if (!flag) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.single_task([=]() {
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
        sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                         sycl::access::address_space::global_space>
            aref(*flag);
        aref.store(v, sycl::memory_order::release);
    });
}

void tab_set(const unsigned long long* pairs, int n, cudaStream_t s) {
    if (n <= 0) return;
    auto& q = sycl_rt::queue_from_stream(s);
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const size_t i = id[0];
        *reinterpret_cast<unsigned long long*>(static_cast<uintptr_t>(pairs[2 * i])) = pairs[2 * i + 1];
    });
}

void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s) {
    if (a.nm <= 1 || n <= 0) return;
    const int slot = static_cast<int>(seq % static_cast<unsigned>(a.slots));
    Xfer xp;
    xp.n = 1;
    xp.src[0] = x;
    xp.dst[0] = a.data + (static_cast<size_t>(mi) * a.slots + slot) * a.stride;
    xp.bytes[0] = static_cast<size_t>(n) * sizeof(float);
    xfer_put(xp, a.flags + (static_cast<size_t>(mi) * a.slots + slot) * 32, seq, cnt, s);
    for (int m = 0; m < a.nm; ++m) {
        if (m != mi) wait_flags(a.flags + (static_cast<size_t>(m) * a.slots + slot) * 32, 1, 1, seq, s);
    }
    auto& q = sycl_rt::queue_from_stream(s);
    const float* peers = a.data;
    const size_t stride = a.stride;
    const int nm = a.nm, slots = a.slots;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const size_t qidx = id[0];
        float v = 0.0f;
        for (int m = 0; m < nm; ++m) {
            const float p = (m == mi) ? x[qidx] : peers[(static_cast<size_t>(m) * slots + slot) * stride + qidx];
            v = (m == 0) ? p : (v + p);
        }
        x[qidx] = v;
    });
}

}  // namespace strata::ds4

// ================================================================ moe_win_group
namespace strata::dsv41k::glmf {

void moe_win_group(const MoeWin& w, cudaStream_t s) {
    auto& q = strata::ds4::sycl_rt::queue_from_stream(s);
    q.single_task([=]() {
        constexpr int kWinEnt = kMaxWinTokens * 8;
        unsigned long long gp[kWinEnt];
        int cnt[kWinEnt], gof[kWinEnt], fill[kWinEnt + 1];
        int ng = 0;
        for (int t = 0; t < w.T; ++t) {
            for (int i = 0; i < 8; ++i) {
                const int e = t * 8 + i;
                gof[e] = -1;
                const unsigned long long p = (i < w.k) ? w.plan_ptr[e] : 0ull;
                if (p == 0ull) continue;
                int g = 0;
                while (g < ng && gp[g] != p) ++g;
                if (g == ng) {
                    gp[ng] = p;
                    cnt[ng++] = 0;
                }
                ++cnt[g];
                gof[e] = g;
            }
        }
        fill[0] = 0;
        for (int g = 0; g < ng; ++g) {
            w.grp_ptr[g] = gp[g];
            w.grp_start[g] = fill[g];
            fill[g + 1] = fill[g] + cnt[g];
        }
        w.grp_start[ng] = fill[ng];
        for (int e = 0; e < w.T * 8; ++e)
            if (gof[e] >= 0) w.grp_ent[fill[gof[e]]++] = e;
        *w.n_groups = ng;
    });
}

}  // namespace strata::dsv41k::glmf

// ================================================================ sampler
namespace strata::dsv41k {
namespace {

inline uint32_t host_umulhi(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}

inline float host_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = static_cast<uint32_t>(counter), c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = static_cast<uint32_t>(seed), c3 = static_cast<uint32_t>(seed >> 32);
    for (int i = 0; i < 10; ++i) {
        const uint32_t hi0 = host_umulhi(0x9E3779B9u, c0), hi1 = host_umulhi(0xBB67AE85u, c2);
        const uint32_t lo0 = 0x9E3779B9u * c0, lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ static_cast<uint32_t>(i), n1 = lo1, n2 = hi0 ^ c3, n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

inline float host_penalised(float logit, int count, const SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else logit /= p.penalty_repeat;
    logit -= static_cast<float>(count) * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

template <int MODE>
void host_sample_sycl(const float* dlogits, int n_tokens, int n_vocab, const int* dhistory, int history_len,
                      const SamplerParams& p, int* dout, SpecList* dql, const int* ddraft, void* stream) {
    auto& q = strata::ds4::sycl_rt::queue_from_stream(static_cast<cudaStream_t>(stream));
    q.wait();
    std::vector<float> logits(static_cast<size_t>(n_tokens) * n_vocab);
    q.memcpy(logits.data(), dlogits, logits.size() * sizeof(float)).wait();
    std::vector<int> history;
    if (dhistory != nullptr && history_len > 0 && p.penalty_last_n > 0) {
        history.resize(static_cast<size_t>(n_tokens) * history_len);
        q.memcpy(history.data(), dhistory, history.size() * sizeof(int)).wait();
    }
    std::vector<float> bias;
    if (p.logit_bias != nullptr) {
        bias.resize(static_cast<size_t>(n_vocab));
        q.memcpy(bias.data(), p.logit_bias, bias.size() * sizeof(float)).wait();
    }
    std::vector<SpecList> ql;
    if (dql != nullptr) {
        ql.resize(static_cast<size_t>(n_tokens));
        if constexpr (MODE == 2) q.memcpy(ql.data(), dql, ql.size() * sizeof(SpecList)).wait();
    }
    std::vector<int> draft;
    if constexpr (MODE == 2) {
        draft.resize(static_cast<size_t>(n_tokens));
        q.memcpy(draft.data(), ddraft, draft.size() * sizeof(int)).wait();
    }
    std::vector<int> out(static_cast<size_t>(n_tokens), 0);

    const float inv_t = p.temperature > 0.0f ? (1.0f / p.temperature) : 0.0f;
    constexpr int KMAX = 64;
    int k = (p.top_k > 0 && p.top_k < KMAX) ? p.top_k : KMAX;
    if (k > n_vocab) k = n_vocab;

    std::vector<float> sc(static_cast<size_t>(n_vocab));
    std::vector<int> idx(static_cast<size_t>(n_vocab));
    std::vector<int> counts(static_cast<size_t>(n_vocab), 0);

    for (int t = 0; t < n_tokens; ++t) {
        const float* l = logits.data() + static_cast<size_t>(t) * n_vocab;
        int hlen = 0;
        const int* hrow = nullptr;
        if (!history.empty()) {
            hlen = std::min(p.penalty_last_n, history_len);
            if (hlen < 0) hlen = 0;
            hrow = history.data() + static_cast<size_t>(t) * history_len + (history_len - hlen);
            for (int i = 0; i < hlen; ++i)
                if (hrow[i] >= 0 && hrow[i] < n_vocab) ++counts[static_cast<size_t>(hrow[i])];
        }
        for (int v = 0; v < n_vocab; ++v) {
            const float lv = bias.empty() ? l[v] : (l[v] + bias[static_cast<size_t>(v)]);
            sc[static_cast<size_t>(v)] = host_penalised(lv, counts[static_cast<size_t>(v)], p);
            idx[static_cast<size_t>(v)] = v;
        }
        if (hrow != nullptr) {
            for (int i = 0; i < hlen; ++i)
                if (hrow[i] >= 0 && hrow[i] < n_vocab) counts[static_cast<size_t>(hrow[i])] = 0;
        }
        auto less_than = [&](int a, int b) {
            const float x = sc[static_cast<size_t>(a)], y = sc[static_cast<size_t>(b)];
            const bool nx = (x != x), ny = (y != y);
            if (nx != ny) return ny;
            if (nx && ny) return a < b;
            if (x != y) return x > y;
            return a < b;
        };
        std::nth_element(idx.begin(), idx.begin() + (k - 1), idx.end(), less_than);
        std::sort(idx.begin(), idx.begin() + k, less_than);
        int sel_ids[64];
        float sel_logit[64];
        for (int i = 0; i < k; ++i) {
            sel_ids[i] = idx[static_cast<size_t>(i)];
            sel_logit[i] = sc[static_cast<size_t>(sel_ids[i])];
        }
        int n_keep = k;
        float mx = sel_logit[0];
        for (int i = 1; i < k; ++i) mx = std::max(mx, sel_logit[i]);
        if (p.top_p < 1.0f) {
            double sum = 0.0;
            for (int i = 0; i < k; ++i) sum += std::exp(static_cast<double>(sel_logit[i]) - static_cast<double>(mx));
            double cum = 0.0;
            int cut = k;
            for (int i = 0; i < k; ++i) {
                cum += std::exp(static_cast<double>(sel_logit[i]) - static_cast<double>(mx)) / sum;
                if (cum >= static_cast<double>(p.top_p)) { cut = i + 1; break; }
            }
            if (cut < p.min_keep) cut = std::min(p.min_keep, k);
            n_keep = cut;
        }
        if (p.min_p > 0.0f) {
            const float thresh = sel_logit[0] + std::log(p.min_p);
            for (int i = 0; i < n_keep; ++i)
                if (sel_logit[i] < thresh) { n_keep = i; break; }
        }
        auto scaled = [&](int i) { return sel_logit[i] * inv_t; };
        float smx = scaled(0);
        for (int i = 1; i < n_keep; ++i) smx = std::max(smx, scaled(i));
        double sum = 0.0;
        for (int i = 0; i < n_keep; ++i) sum += std::exp(static_cast<double>(scaled(i)) - static_cast<double>(smx));
        double w[64];
        for (int i = 0; i < n_keep; ++i) w[i] = std::exp(static_cast<double>(scaled(i)) - static_cast<double>(smx)) / sum;
        auto draw = [&](float u) -> int {
            double cum = 0.0;
            int pick = sel_ids[n_keep - 1];
            for (int i = 0; i < n_keep; ++i) {
                cum += w[i];
                if (static_cast<double>(u) < cum) { pick = sel_ids[i]; break; }
            }
            return pick;
        };
        if constexpr (MODE == 0) {
            out[static_cast<size_t>(t)] = draw(host_philox_uniform(p.seed, p.counter + static_cast<uint64_t>(t)));
        } else if constexpr (MODE == 1) {
            SpecList& sq = ql[static_cast<size_t>(t)];
            sq.n = n_keep;
            for (int i = 0; i < n_keep; ++i) { sq.ids[i] = sel_ids[i]; sq.p[i] = w[i]; }
            out[static_cast<size_t>(t)] = draw(host_philox_uniform(p.seed ^ 0x5bd1e9955bd1e995ull, p.counter + static_cast<uint64_t>(t)));
        } else {
            const SpecList& sq = ql[static_cast<size_t>(t)];
            const int d = draft[static_cast<size_t>(t)];
            const int qn = std::min(sq.n, KMAX);
            auto qof = [&](int id) -> double {
                for (int j = 0; j < qn; ++j) if (sq.ids[j] == id) return sq.p[j];
                return 0.0;
            };
            double pd = 0.0;
            for (int i = 0; i < n_keep; ++i) if (sel_ids[i] == d) { pd = w[i]; break; }
            const double qd = qof(d);
            int pick = -1;
            if (qd <= 0.0) {
                pick = draw(host_philox_uniform(p.seed, p.counter + static_cast<uint64_t>(t)));
            } else if (static_cast<double>(host_philox_uniform(p.seed ^ 0x9e3779b97f4a7c15ull, p.counter + static_cast<uint64_t>(t))) * qd < pd) {
                pick = d;
            } else {
                double r[64], z = 0.0;
                for (int i = 0; i < n_keep; ++i) {
                    const double x = w[i] - qof(sel_ids[i]);
                    r[i] = (x > 0.0) ? x : 0.0;
                    z += r[i];
                }
                const float u = host_philox_uniform(p.seed ^ 0xc2b2ae3d27d4eb4full, p.counter + static_cast<uint64_t>(t));
                if (z > 0.0) {
                    double cum = 0.0;
                    for (int i = 0; i < n_keep; ++i) {
                        if (r[i] <= 0.0) continue;
                        pick = sel_ids[i];
                        cum += r[i] / z;
                        if (static_cast<double>(u) < cum) break;
                    }
                } else {
                    pick = draw(u);
                }
            }
            out[static_cast<size_t>(t)] = pick;
        }
    }

    if constexpr (MODE == 1) {
        if (dql != nullptr) q.memcpy(dql, ql.data(), ql.size() * sizeof(SpecList));
    }
    q.memcpy(dout, out.data(), out.size() * sizeof(int)).wait();
}

}  // namespace

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (p.greedy || p.temperature <= 0.0f) {
        const bool has_pen = (history != nullptr && history_len > 0 && p.penalty_last_n > 0);
        if (has_pen) {
            // Greedy with penalties: run exact host penalty pass and argmax
            auto& q = strata::ds4::sycl_rt::queue_from_stream(static_cast<cudaStream_t>(stream));
            q.wait();
            std::vector<float> hlog(static_cast<size_t>(n_tokens) * n_vocab);
            std::vector<int> hhist(static_cast<size_t>(n_tokens) * history_len);
            std::vector<float> hbias;
            q.memcpy(hlog.data(), logits, hlog.size() * sizeof(float)).wait();
            q.memcpy(hhist.data(), history, hhist.size() * sizeof(int)).wait();
            if (p.logit_bias != nullptr) {
                hbias.resize(static_cast<size_t>(n_vocab));
                q.memcpy(hbias.data(), p.logit_bias, hbias.size() * sizeof(float)).wait();
            }
            std::vector<int> hout(static_cast<size_t>(n_tokens), 0);
            std::vector<int> counts(static_cast<size_t>(n_vocab), 0);
            for (int t = 0; t < n_tokens; ++t) {
                const int hlen = std::max(0, std::min(p.penalty_last_n, history_len));
                const int* hr = hhist.data() + static_cast<size_t>(t) * history_len + (history_len - hlen);
                for (int i = 0; i < hlen; ++i)
                    if (hr[i] >= 0 && hr[i] < n_vocab) ++counts[static_cast<size_t>(hr[i])];
                const float* l = hlog.data() + static_cast<size_t>(t) * n_vocab;
                float bv = -INFINITY;
                int bi = n_vocab;
                for (int v = 0; v < n_vocab; ++v) {
                    const float lv = hbias.empty() ? l[v] : (l[v] + hbias[static_cast<size_t>(v)]);
                    const float sv = host_penalised(lv, counts[static_cast<size_t>(v)], p);
                    if (sv > bv) { bv = sv; bi = v; }
                }
                for (int i = 0; i < hlen; ++i)
                    if (hr[i] >= 0 && hr[i] < n_vocab) counts[static_cast<size_t>(hr[i])] = 0;
                hout[static_cast<size_t>(t)] = (bi < n_vocab) ? bi : 0;
            }
            q.memcpy(out, hout.data(), hout.size() * sizeof(int)).wait();
            return;
        }
        // Fast GPU-resident parallel argmax (zero D2H, lowest-index tie-break)
        auto& q = strata::ds4::sycl_rt::queue_from_stream(static_cast<cudaStream_t>(stream));
        const int dev = strata::ds4::sycl_rt::device_from_stream(static_cast<cudaStream_t>(stream));
        if (p.logit_bias == nullptr &&
            strata::ds4::sycl_w4::w4_try_consume_head_argmax(q, dev, logits, n_tokens, n_vocab, out)) {
            return;
        }
        const float* lb = p.logit_bias;
        constexpr int kST = 256, kSW = kST / 32;
        q.submit([&](sycl::handler& cg) {
            sycl::local_accessor<float, 1> sv(sycl::range<1>(kSW), cg);
            sycl::local_accessor<int, 1>   si(sycl::range<1>(kSW), cg);
            cg.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tokens) * kST, kST),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    const int t = static_cast<int>(it.get_group(0));
                    const int tid = static_cast<int>(it.get_local_id(0));
                    const auto sg = it.get_sub_group();
                    const int lane = static_cast<int>(sg.get_local_linear_id());
                    const int wp = static_cast<int>(sg.get_group_linear_id());
                    const float* l = logits + static_cast<size_t>(t) * n_vocab;
                    float bv = sycl::bit_cast<float>(0xFF800000u);
                    int best = n_vocab;
                    for (int v = tid; v < n_vocab; v += kST) {
                        const float s = (lb != nullptr) ? (l[v] + lb[v]) : l[v];
                        if (s > bv) { bv = s; best = v; }
                    }
                    for (uint32_t o = 16u; o > 0u; o >>= 1) {
                        const float ov = sycl::permute_group_by_xor(sg, bv, o);
                        const int oi = sycl::permute_group_by_xor(sg, best, o);
                        if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
                    }
                    if (lane == 0) { sv[wp] = bv; si[wp] = best; }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (wp == 0) {
                        float wv = (lane < kSW) ? sv[lane] : sycl::bit_cast<float>(0xFF800000u);
                        int wi = (lane < kSW) ? si[lane] : n_vocab;
                        for (uint32_t o = 16u; o > 0u; o >>= 1) {
                            const float ov = sycl::permute_group_by_xor(sg, wv, o);
                            const int oi = sycl::permute_group_by_xor(sg, wi, o);
                            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
                        }
                        if (lane == 0) out[t] = (wi < n_vocab) ? wi : 0;
                    }
                });
        });
        if (stream == nullptr) q.wait();
        return;
    }
    host_sample_sycl<0>(logits, n_tokens, n_vocab, history, history_len, p, out, nullptr, nullptr, stream);
}

void sample_draft(const float* logits, int n_tokens, int n_vocab, const SamplerParams& p, SpecList* q, int* out,
                  void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    host_sample_sycl<1>(logits, n_tokens, n_vocab, nullptr, 0, p, out, q, nullptr, stream);
}

void sample_verify(const float* logits, int n_tokens, int n_vocab, const SamplerParams& p, const SpecList* q,
                   const int* draft, int* out, void* stream, const int* history, int history_len) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    host_sample_sycl<2>(logits, n_tokens, n_vocab, history, history_len, p, out, const_cast<SpecList*>(q), draft, stream);
}

}  // namespace strata::dsv41k

// ================================================================ exl3 helpers + GGUF-path stubs
namespace strata::dsv41k::exl3 {

Mat view(const Mat& m, int c0, int nc) {
    Mat v = m;
    v.n = nc;
    if (v.svh != nullptr) v.svh += c0;
    if (v.trellis != nullptr) v.trellis += static_cast<size_t>(c0 / 16) * 8u * static_cast<size_t>(v.K);
    if (v.ld == 0) v.ld = m.n / 16;
    return v;
}

bool supported(const Mat&) { return false; }
bool mv(const MvJob*, int, cudaStream_t) { return false; }
void set_skip(const int*) {}
int mv_splits(const Mat&) { return 1; }
int mv_cols(const Mat&) { return 16; }
bool prepare(cudaStream_t) { return true; }
void moe_gate_up(const MoeArgs&, const float*, float*, cudaStream_t) {}
void moe_down(const MoeArgs&, const float*, const float*, float*, cudaStream_t) {}
bool win_experts(const WinArgs&, cudaStream_t) { return false; }
bool several_ok() { return true; }
bool mma_supported() { return false; }
void set_gate_up(const SetArgs&, const float*, int, const int*, uint16_t*, int, cudaStream_t) {}
void set_down(const SetArgs&, const uint16_t*, int, float*, int, cudaStream_t) {}
void gemm_rows(const Mat&, const uint16_t*, int, int, float*, int, float, cudaStream_t) {}
void reconstruct_rows(const Mat&, uint16_t*, bool, cudaStream_t) {}
void reconstruct_inner_rows(const Mat&, uint16_t*, cudaStream_t) {}
void rows_rot_f16(const float*, int, const int*, int, int, const uint16_t*, uint16_t*, cudaStream_t) {}
void rows_rot_out(float*, int, int, int, const uint16_t*, cudaStream_t) {}
void reconstruct_inner(const Mat&, uint16_t*, cudaStream_t) {}
int launch_errors() { return 0; }

void rows_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, cudaStream_t s) {
    if (nrows <= 0 || ncols <= 0) return;
    auto& q = strata::ds4::sycl_rt::queue_from_stream(s);
    const size_t total = static_cast<size_t>(nrows) * static_cast<size_t>(ncols);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const int r = static_cast<int>(i / static_cast<size_t>(ncols));
        const int c = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(ncols));
        const int sr = (idx != nullptr) ? idx[r] : r;
        const float v = x[static_cast<size_t>(sr) * ldx + c];
        out[i] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(v));
    });
}

}  // namespace strata::dsv41k::exl3

// ================================================================ exl3_cpu tier + GGUF-path stubs
namespace strata::dsv41k::cpu {

int exl3_cpu_tier() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(__x86_64__))
    int r[4] = {};
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuid(r, 1);
    const bool osxsave = (r[2] & (1 << 27)) != 0;
    const bool fma = (r[2] & (1 << 12)) != 0;
    const bool f16c = (r[2] & (1 << 29)) != 0;
    if (!osxsave || !fma || !f16c) return 0;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ull) != 0x6ull) return 0;
    __cpuidex(r, 7, 0);
    const bool avx2 = (r[1] & (1 << 5)) != 0;
    if (!avx2) return 0;
    const bool avx512 = ((xcr0 & 0xE6ull) == 0xE6ull) && ((r[1] & (1 << 16)) != 0) && ((r[1] & (1 << 30)) != 0);
    if (avx512 && !(std::getenv("STRATA_FORCE_AVX2") && std::atoi(std::getenv("STRATA_FORCE_AVX2")) != 0)) return 2;
    return 1;
#else
    return 1;
#endif
}

bool exl3_cpu_vector() { return exl3_cpu_tier() > 0; }
float exl3_cpu_prepare(const Exl3Part&, const float*, float*) { return 0.0f; }
float exl3_cpu_prepare_block(const uint16_t*, const float*, float*) { return 0.0f; }
void exl3_cpu_band(const Exl3Part&, const float*, float, int, float*) {}
void exl3_cpu_band_acc(const Exl3Part&, const float*, int, int, int, float*) {}
void exl3_cpu_band_acc_n(const Exl3Part&, const float* const*, int, int, int, int, float* const*) {}
void exl3_cpu_rows_acc(const Exl3Part&, const float*, int, int, float*) {}
void exl3_cpu_rows_acc_n(const Exl3Part&, const float* const*, int, int, int, float* const*) {}
void exl3_cpu_rows_acc_cols_n(const Exl3Part&, const float* const*, int, int, int, int, int, float* const*) {}
size_t exl3_cpu_gemm_scratch() { return 0; }
void exl3_cpu_band_gemm(const Exl3Part&, const float* const*, int, int, int, float* const*, float*) {}
bool exl3_cpu_band_acc_on(int, const Exl3Part&, const float* const*, int, int, int, int, float* const*) { return false; }
void exl3_cpu_band_out(const Exl3Part&, const float*, float, int, float*) {}

}  // namespace strata::dsv41k::cpu
