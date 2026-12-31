// sycl/src/kernels/cuda/dflash2.dp.cpp - the small kernels of the DFlash2 drafter on SYCL (Intel Arc).  Hand port of src/kernels/cuda/dflash2.cu for the
// Q4_0 drafter pack; the interface is include/strata/kernels/dflash2.hpp (a `stream` is a sycl::queue*, null = the default in-order queue).
//
// Differences from the CUDA file, all on purpose:
//   * Q4_0 pack only (df2_gemm throws for a Q8 matrix, df2_q8_tile is absent).
//   * DF-03, active columns: the GEMM is instantiated per column count NC = 1..8 (acc[R][NC]); the arithmetic of a column does not depend on NC (same steps,
//     same fma order, same shuffle tree), so the first n columns of an 8-column launch are bitwise the n-column launch.  Alchemist has 128 GRFs a thread:
//     at 32 lanes a float is 4 GRFs, so acc[8][8] cannot live in registers; fewer columns is the difference between spilling and not.
//   * conv_rms_quant takes 256 threads (a work-group is at most 512 on Alchemist), the sum of the squares reduces over 8 sub-group partials, not 32.
//   * attention: no register staging of the next K/V tile (loads go to local memory directly).
//   * math: sycl::exp / rsqrt / rint (precise) where CUDA uses __expf / rsqrtf.
// Everything is asynchronous on the queue, allocates nothing and can be recorded into a sycl graph.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/dp4a.hpp"
#ifdef STRATA_Q4_LITE
#include "../../qwen4_bmg.hpp"
#include "strata/kqp_b70.hpp"
#endif
#if defined(STRATA_XMX_SG16)
#include <sycl/ext/intel/esimd.hpp>
#ifdef STRATA_Q4_LITE
#include <sycl/ext/oneapi/bfloat16.hpp>
#endif
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#ifdef STRATA_Q4_LITE
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#else
#include "../../qwen4_bmg.hpp"
#endif
#include "strata/kernels/dflash2_prompt.hpp"
#endif

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HD = kDf2Hd;
#ifndef DF2_ATTN_CHUNK_AUTO
#define DF2_ATTN_CHUNK_AUTO 64
#endif
#ifndef DF2_ATTN_AUTO
#define DF2_ATTN_AUTO 2
#endif
int g_gemm_variant = 0;   // bench only (df2_gemm_variant)
int g_attn_chunk = 0;     // bench only (df2_attention_chunk)
int g_attn_variant = 0;   // 0: STRATA_DF2_ATTN or the default; 1: the CUDA file kernel (128 work-items); 2: 256 work-items, O[2][8]

#define DF2_SG32 [[sycl::reqd_sub_group_size(32)]]
#define DF2_SG16 [[sycl::reqd_sub_group_size(16)]]

using sycl::nd_item;
inline float bf16f(uint16_t h) { return sycl::bit_cast<float>((uint32_t) h << 16); }
inline float xorf(const sycl::sub_group& sg, float v, int o) { return sycl::permute_group_by_xor(sg, v, (unsigned) o); }
inline int xori(const sycl::sub_group& sg, int v, int o) { return sycl::permute_group_by_xor(sg, v, (unsigned) o); }
inline void bar(const nd_item<1>& it) { it.barrier(sycl::access::fence_space::local_space); }
inline void bar(const nd_item<2>& it) { it.barrier(sycl::access::fence_space::local_space); }

// one 32-block of one row to the planar activation layout (a sub-group: lane = element)
#ifdef STRATA_Q4_LITE
template<bool GroupMax = false>
#endif
inline void quant_block(const sycl::sub_group& sg, float v, int blk, int col, int K, int8_t* xq, float* xd) {
    const int lane = (int) sg.get_local_linear_id();
    float amax = sycl::fabs(v);
#ifdef STRATA_Q4_LITE
    if constexpr (GroupMax)
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
    else
        for (int o = 16; o > 0; o >>= 1) amax = sycl::fmax(amax, xorf(sg, amax, o));
#else
    for (int o = 16; o > 0; o >>= 1) amax = sycl::fmax(amax, xorf(sg, amax, o));
#endif
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = (int) sycl::rint(v * inv);
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

// ---- the grouped dynamic 2-tap convolution over the block's rows
void conv_launch(sycl::queue* q, const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group) {
    const int n = rows * H;
    q->parallel_for(sycl::nd_range<1>((size_t) ((n + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const int i = (int) it.get_global_id(0);
        if (i >= n) return;
        const int b = i / H, c = i % H;
        const int groups = H / group;
        float acc = 0.0f;
        #pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;
            const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
            acc = sycl::fma(k, x[(size_t) (b - o) * H + c], acc);
        }
        out[i] = resid ? resid[i] + acc : acc;
    });
}

inline void rope_cs_cyc(float cyc_hi, float cyc_lo, int32_t pos, float& c, float& s) {
    const float pos_hi = static_cast<float>(pos & ~0xFFFu);
    const float pos_lo = static_cast<float>(pos & 0xFFFu);
    float r = sycl::fma(pos_hi, cyc_hi, -sycl::rint(pos_hi * cyc_hi));
    r += sycl::fma(pos_lo, cyc_hi, -sycl::rint(pos_lo * cyc_hi));
    r = sycl::fma(static_cast<float>(pos), cyc_lo, r);
    r -= sycl::rint(r);
    const float ang = r * 6.283185307179586f;
    s = sycl::sin(ang);
    c = sycl::cos(ang);
}

struct Df2CycTab {
    float hi[64];
    float lo[64];
};

inline Df2CycTab make_cyc_tab(float theta) {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    Df2CycTab t{};
    for (int i = 0; i < 64; ++i) {
        const double inv = std::pow(static_cast<double>(theta), -static_cast<double>(2 * i) / static_cast<double>(HD));
        const double cyc = inv / kTwoPi;
        const float hi = static_cast<float>(cyc);
        const float lo = static_cast<float>(cyc - static_cast<double>(hi));
        t.hi[i] = hi;
        t.lo[i] = lo;
    }
    return t;
}

// ---- norm + rope of one (row, head), 128 work-items: out = rope(rmsnorm(in) * gamma)
inline float head_norm(const nd_item<2>& it, const sycl::local_accessor<float, 1>& red, float x, float eps) {
    (void) eps;
    const sycl::sub_group sg = it.get_sub_group();
    const int d = (int) it.get_local_id(1);
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += xorf(sg, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    bar(it);
    const float tot = red[0] + red[1] + red[2] + red[3];
    return tot;
}

}  // namespace

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group, void* stream) {
    conv_launch(strata::q_of(stream), x, dyn, dyn_stride, base, resid, out, rows, H, group);
}

void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream) {
    if (rows <= 0) return;
    strata::q_of(stream)->parallel_for(sycl::nd_range<1>((size_t) ((rows + 63) / 64) * 64, 64), [=](nd_item<1> it) {
        const int i = (int) it.get_global_id(0);
        if (i < rows) pos[i] = pos0 + i;
    });
}

void df2_rope_inv(float theta, double* inv, void* stream) {
    // Store two-part FP32 cycles (hi, lo) inside the 64-double (128-float) buffer on host -> zero device FP64 on Alchemist/Battlemage.
    const Df2CycTab t = make_cyc_tab(theta);
    float h_cyc[128];
    for (int i = 0; i < 64; ++i) {
        h_cyc[2 * i + 0] = t.hi[i];
        h_cyc[2 * i + 1] = t.lo[i];
    }
    strata::q_of(stream)->memcpy(inv, h_cyc, sizeof(h_cyc));
}

void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream) {
    if (rows <= 0) return;
    const Df2CycTab ct = make_cyc_tab(theta);
    strata::q_of(stream)->parallel_for(sycl::nd_range<1>((size_t) rows * 64, 64), [=](nd_item<1> it) {
        const int r = (int) it.get_group(0), i = (int) it.get_local_id(0);
        float c, s;
        rope_cs_cyc(ct.hi[i], ct.lo[i], pos[r], c, s);
        table[(r * 2 + 0) * 64 + i] = c;
        table[(r * 2 + 1) * 64 + i] = s;
    });
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv_tab, float* table, void* stream) {
    if (rows <= 0) return;
    const float* cyc = reinterpret_cast<const float*>(inv_tab);
    strata::q_of(stream)->parallel_for(sycl::nd_range<1>((size_t) rows * 64, 64), [=](nd_item<1> it) {
        const int r = (int) it.get_group(0), i = (int) it.get_local_id(0);
        float c, s;
        rope_cs_cyc(cyc[2 * i + 0], cyc[2 * i + 1], pos[r], c, s);
        table[(r * 2 + 0) * 64 + i] = c;
        table[(r * 2 + 1) * 64 + i] = s;
    });
}

void df2_rope_table_cpu(const int32_t* pos, int rows, float theta, float* table) {
    const double two_pi = 6.283185307179586476925286766559;
    for (int i = 0; i < 64; ++i) {
        const double inv = std::pow((double) theta, -(double) (2 * i) / (double) HD);
        for (int r = 0; r < rows; ++r) {
            double ang = (double) pos[r] * inv;
            ang -= two_pi * std::nearbyint(ang / two_pi);   // [-pi, pi]
            table[(r * 2 + 0) * 64 + i] = (float) std::cos((float) ang);
            table[(r * 2 + 1) * 64 + i] = (float) std::sin((float) ang);
        }
    }
}

void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod, int rows, int heads,
                   float eps, void* stream) {
    sycl::queue* q = strata::q_of(stream);
    q->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(4, h), y(HD, h);
        h.parallel_for(sycl::nd_range<2>({(size_t) heads, (size_t) rows * HD}, {1, HD}), [=](nd_item<2> it) DF2_SG32 {
            const int hh = (int) it.get_group(0), r = (int) it.get_group(1), d = (int) it.get_local_id(1);
            const float x = in[(size_t) r * in_stride + hh * HD + d];
            const float tot = head_norm(it, red, x, eps);
            const float v = x * sycl::rsqrt(tot / (float) HD + eps) * gamma[d];
            float res = v;
            if (rope_table != nullptr) {
                y[d] = v;
                bar(it);
                const int i = d & 63;
                const float c = rope_table[(r * 2 + 0) * 64 + i], s = rope_table[(r * 2 + 1) * 64 + i];
                res = d < 64 ? v * c - y[d + 64] * s : v * c + y[d - 64] * s;
            }
            const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
            out[slot_mod > 0 ? ((size_t) hh * slot_mod + slot) * HD + d : ((size_t) slot * heads + hh) * HD + d] = res;
        });
    });
}

void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream) {
    const int n = rows * cols;
    strata::q_of(stream)->parallel_for(sycl::nd_range<1>((size_t) ((n + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const int i = (int) it.get_global_id(0);
        if (i >= n) return;
        const int r = i / cols, c = i % cols;
        const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
        out[slot_mod > 0 ? ((size_t) (c / HD) * slot_mod + slot) * HD + c % HD : (size_t) slot * cols + c] = in[i];
    });
}

// ---- attention.  grid (8 K/V heads, kDf2MaxChunks), 128 work-items.  The 32 queries (4 heads x 8 rows) of a K/V head share each key tile;
// S = Q K^T in 4 x 4 register tiles (64 work-items), the online softmax per query, O += P V in 4 x 8 register tiles (128 work-items).
namespace {
constexpr int AS4 = 33;   // local row stride of the Q / K / V tiles in float4 (132 floats: conflict-free for the 4 x 4 tiles)
constexpr int PS4 = 9;    // stride of the transposed probabilities P[key][query] in float4 (36 floats)
}

bool df2_bf16_ring_supported() {
    const char* e = std::getenv("STRATA_DF2_KV_BF16");
    if (e != nullptr && e[0] != '\0') return e[0] == '1';
    try {
        const auto dev = dpct::get_in_order_queue().get_device();
        return strata::intel_gpu_gen(dev) == strata::IntelGpuGen::Battlemage;
    } catch (...) {
        return false;
    }
}

namespace {
inline sycl::float4 load_ring4(const float* p) {
    return *reinterpret_cast<const sycl::float4*>(p);
}
inline sycl::float4 load_ring4(const uint16_t* p) {
    const sycl::ushort4 u = *reinterpret_cast<const sycl::ushort4*>(p);
    return sycl::float4(f32_from_bf16(u.x()), f32_from_bf16(u.y()), f32_from_bf16(u.z()), f32_from_bf16(u.w()));
}

#ifdef STRATA_Q4_LITE
#if defined(STRATA_XMX_SG16)
namespace q4_draft_tiles {
using namespace sycl::ext::intel::esimd;
using Bf = sycl::ext::oneapi::bfloat16;
constexpr int history = 2048, physical = 2064, channels = 128, tokens = 8, heads = 16;
static_assert(physical == history + 16 && tokens == kDf2Rows && channels == HD);
constexpr int tile_keys = 64, tiles = history / tile_keys + 1;
static_assert(tiles == kDf2PartChunks);
struct Data {
    const float* q;
    const uint16_t* k;
    const uint16_t* v;
    const float* kb;
    const float* vb;
    const int* position;
    const int64_t* tag;
    const int* epoch;
    float* part;
};

// Append the eight FP32 block keys to a virtual tile. The second half is
// masked, just as in the causal diagonal of the original attention.
template <bool Low>
SYCL_ESIMD_FUNCTION inline simd<Bf, 256> block_keys(const float* k, int kv, int d) {
    auto f = load_2d<float, 16, 8>(k + kv * channels, channels * 4 - 1, tokens - 1,
                                   2 * channels * 4 - 1, d, 0);
    simd<Bf, 128> b = f;
    if constexpr (Low) b = f - simd<float, 128>(b);
    simd<uint32_t, 64> pairs = b.bit_cast_view<uint32_t>();
    simd<uint32_t, 128> out = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) out.select<8, 1>(j * 16) = pairs.select<8, 8>(j);
    return out.bit_cast_view<Bf>();
}
template <bool Low>
SYCL_ESIMD_FUNCTION inline simd<Bf, 256> block_values(const float* v, int kv, int d) {
    auto f = load_2d<float, 16, 8>(v + kv * channels, channels * 4 - 1, tokens - 1,
                                   2 * channels * 4 - 1, d, 0);
    simd<Bf, 128> b = f;
    if constexpr (Low) b = f - simd<float, 128>(b);
    simd<Bf, 256> out = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) out.select<16, 2>((j / 2) * 32 + j % 2) = b.select<16, 1>(j * 16);
    return out;
}

// Each ESIMD work-item handles all eight queries sharing a KV head.
// The first 32 tiles cover physical slots [0,2048). The last tile
// combines the remaining 16 ring slots with this block's eight causal
// rows. The main model never consumes or writes these proposal scores.
template <bool Tail>
SYCL_ESIMD_FUNCTION inline void partial(const Data& a, int tid, int chunk) {
    constexpr int M = 8;
    constexpr int blocks = Tail ? 2 : 4, cols = blocks * 16;
    const int idx = tid * M, head = idx % heads, kv = head / 8, token = idx / heads;
    const int st = chunk * tile_keys;
    const int pos = *a.position;
    const int kvbase = kv * physical;
    constexpr int pitch = channels * 2 - 1;
    constexpr int height = physical * 2 - 1;
    simd<float, M * 16> score[blocks];
#pragma unroll
    for (int j = 0; j < blocks; ++j) score[j] = 0.f;
    const float* q = a.q + idx * channels;
#pragma unroll
    for (int d = 0; d < channels; d += 16) {
        simd<float, M * 16> query = load_2d<float, 16, M>(q, channels * 4 - 1, M - 1, channels * 4 - 1, d, 0);
        // Split FP32 inputs into a rounded BF16 term and its
        // residual. Past K/V is already stored in BF16.
        simd<Bf, M * 16> lhs = query, rem;
        rem = query - simd<float, M * 16>(lhs);
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            simd<Bf, 256> rhs;
            if (Tail && b == 1) rhs = block_keys<false>(a.kb, kv, d);
            else {
                auto k = load_2d<uint32_t, 8, 16, 1, true>(reinterpret_cast<const uint32_t*>(a.k),
                    pitch, height, pitch, d / 2, kvbase + st + 16 * b);
                rhs = k.bit_cast_view<Bf>();
            }
            score[b] = xmx::dpas<8, M, float, float, Bf, Bf>(score[b], rhs, lhs);
            score[b] = xmx::dpas<8, M, float, float, Bf, Bf>(score[b], rhs, rem);
            if constexpr (Tail) {
                if (b == 1) {
                    auto extra = block_keys<true>(a.kb, kv, d);
                    score[b] = xmx::dpas<8, M, float, float, Bf, Bf>(score[b], extra, lhs);
                    score[b] = xmx::dpas<8, M, float, float, Bf, Bf>(score[b], extra, rem);
                }
            }
        }
    }
    // One tag check per physical slot. The relative distance to the
    // anchor also accounts for the row's moving left edge.
    simd_mask<cols> valid = 0;
    const int here = pos % physical;
    const auto* stamps = reinterpret_cast<const int32_t*>(a.tag + st);
#pragma unroll
    for (int j = 0; j < (Tail ? 1 : blocks); ++j) {
        auto z = block_load<int32_t, 32>(stamps + j * 32);
        simd<int, 16> e = z.select<16, 2>(1);
        simd<int, 16> t = z.select<16, 2>(0);
        simd<int, 16> back = here - simd<int, 16>(st + j * 16, 1);
        back.merge(back + physical, back <= 0);
        valid.template select<16, 1>(j * 16) = (e == *a.epoch) & (t == pos - back)
                                             & (back < history - token) & (back <= pos);
    }
    if constexpr (Tail) valid.template select<16, 1>(16) = simd<int, 16>(0, 1) <= token;
    simd<Bf, M * 16> weights[blocks], residual[blocks];
    float* part = a.part + chunk * tokens * heads * (channels + 2);
    simd<float, M> maxes, sums;
#pragma unroll
    for (int i = 0; i < M; ++i) {
        simd<float, cols> x;
#pragma unroll
        for (int b = 0; b < blocks; ++b) x.template select<16, 1>(16 * b) = score[b].template select<16, 1>(i * 16);
        x *= .08838834764831845f;
        x.merge(-INFINITY, !valid);
        float peak = hmax<float>(x);
        const float shift = peak == -INFINITY ? 0.f : peak;
        simd<float, cols> y = sycl::ext::intel::esimd::exp(x - shift);
        y.merge(0.f, !valid);
        maxes[i] = peak;
        sums[i] = reduce<float>(y, sycl::plus<>());
        simd<Bf, cols> p = y, r;
        r = y - simd<float, cols>(p);
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            weights[b].template select<16, 1>(i * 16) = p.template select<16, 1>(16 * b);
            residual[b].template select<16, 1>(i * 16) = r.template select<16, 1>(16 * b);
        }
    }
#pragma unroll
    for (int d = 0; d < channels; d += 16) {
        simd<float, M * 16> acc = 0.f;
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            simd<Bf, 256> rhs;
            if (Tail && b == 1) rhs = block_values<false>(a.vb, kv, d);
            else {
                auto v = load_2d<uint16_t, 16, 16, 1, false, true>(a.v, pitch, height, pitch, d, kvbase + st + 16 * b);
                rhs = v.bit_cast_view<Bf>();
            }
            acc = xmx::dpas<8, M, float, float, Bf, Bf>(acc, rhs, weights[b]);
            acc = xmx::dpas<8, M, float, float, Bf, Bf>(acc, rhs, residual[b]);
            if constexpr (Tail) {
                if (b == 1) {
                    auto extra = block_values<true>(a.vb, kv, d);
                    acc = xmx::dpas<8, M, float, float, Bf, Bf>(acc, extra, weights[b]);
                    acc = xmx::dpas<8, M, float, float, Bf, Bf>(acc, extra, residual[b]);
                }
            }
        }
        // Keep an entire 8-by-16 DPAS tile contiguous. The old interleaved
        // peak and sum made seven of every eight 64-byte writes unaligned.
#pragma unroll
        for (int group = 0; group < 2; ++group) {
            simd<float, 64> values = acc.template select<64, 1>(group * 64);
            block_store<float, 64>(part + idx * channels + d * M + group * 64, values);
        }
    }
    // The trailing 2 * tokens * heads floats hold (peak, sum) pairs.
    // The total scratch size and FP32 operations are unchanged.
    simd<float, M * 2> terms;
    terms.template select<M, 2>(0) = maxes;
    terms.template select<M, 2>(1) = sums;
    block_store<float, M * 2>(part + tokens * heads * channels + idx * 2, terms);
}

class History;
inline void project(sycl::queue& queue, Data a) {
    constexpr int per = tokens * heads / 8;
    queue.submit([&](sycl::handler& h){
        h.parallel_for<History>(sycl::nd_range<1>{per * tiles, 4},
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int chunk = it.get_global_id(0) / per;
                const int idx = it.get_global_id(0) % per;
                if (chunk == tiles - 1) partial<true>(a, idx, chunk);
                else partial<false>(a, idx, chunk);
            });
    });
}
// One subgroup combines 32 adjacent channels. Share each partial's
// softmax factor across lanes and preserve the original FP32 sum order.
inline void merge(sycl::queue& q, const float* part, int8_t* xq, float* xd) {
    constexpr int stride = tokens * heads * (channels + 2);
    static_assert(tiles == 33);
    q.parallel_for(sycl::nd_range<1>{tokens * heads * channels, channels},
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const auto sg = it.get_sub_group();
            const int lane = sg.get_local_linear_id();
            const int slot = it.get_group_linear_id(), col = it.get_local_linear_id();
            const float* row = part + tokens * heads * channels + slot * 2;
            // Locate one channel in the 8-by-16 tile written above.
            const float* value = part + (slot / 8) * 8 * channels + (col / 16) * 8 * 16 +
                                 (slot % 8) * 16 + col % 16;
            const float* last = row + 32 * stride;
            sycl::float2 first, tail;
            __builtin_memcpy(&first, row + lane * stride, 8);
            __builtin_memcpy(&tail, last, 8);
            const float peak = sycl::fmax(tail[0], sycl::reduce_over_group(sg, first[0], sycl::maximum<float>()));
            const float w = first[0] == -INFINITY ? 0.f : sycl::exp(first[0] - peak);
            float den = 0.f, out = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float scale = sycl::group_broadcast(sg, w, i);
                den += sycl::group_broadcast(sg, float(first[1]), i) * scale;
                out = sycl::fma(value[i * stride], scale, out);
            }
            const float m = tail[0] == -INFINITY ? 0.f : sycl::exp(tail[0] - peak);
            den += tail[1] * m;
            out = sycl::fma(value[32 * stride], m, out);
            const int token = slot / heads, head = slot % heads;
            quant_block(sg, den > 0.f ? out / den : 0.f, 4 * head + col / 32, token, heads * channels, xq, xd);
        });
}
} // namespace q4_draft_tiles
#endif

// Each subgroup consumes the 32 scores of one query, sharing K/V tiles
// across queries. Use the same 64-key partials and the unmodified merge.
static void qwen4_history_attention(sycl::queue* queue, const float* q, const uint16_t* kring, const uint16_t* vring,
                                    const float* kblk, const float* vblk, const int32_t* anchor_pos, float* part,
                                    const int64_t* tag, const int32_t* epoch_ptr) {
    static_assert(kDf2Rows == 8 && HD == 128);
    constexpr int slots = 2064, window = 2048, chunk_size = 64, chunks = kDf2PartChunks;
    constexpr int queries = 8 * 16, group = 16, lanes = 32, stride = 34;
    using F = sycl::float4;
    queue->submit([&](sycl::handler& h) {
        sycl::local_accessor<F, 1> keys(32 * stride, h), values(32 * lanes, h), query(group * lanes, h);
        h.parallel_for(sycl::nd_range<2>{{chunks, queries * lanes}, {1, group * lanes}}, [=](nd_item<2> it) DF2_SG32 {
            const auto sg = it.get_sub_group();
            const int sub = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
            const int chunk = it.get_group(0), slot = it.get_group(1) * group + sub;
            const int row = slot % 32 / 4, head = slot / 32 * 4 + slot % 4, kv = head / 8;
            const int pos = *anchor_pos, lo = sycl::max(0, pos - (window - 1));
            const int history = pos - lo, end = history + kDf2Rows, start = chunk * chunk_size;
            const int64_t epoch = tag ? int64_t(*epoch_ptr) << 32 : 0;
            float* dst = part + (chunk * queries + slot) * (HD + 2);
            const auto* qrow = reinterpret_cast<const F*>(q) + (row * 16 + head) * lanes;
            query[sub * lanes + lane] = qrow[lane] * sycl::rsqrt(float(HD));
            float peak = -INFINITY, denom = 0.f;
            F output(0.f);
            for (int base = start; base < sycl::min(end, start + chunk_size); base += 32) {
                if (base != start) bar(it);
#pragma unroll
                for (int i = 0; i < 32; i += group) {
                    const int key = sub + i, index = base + key;
                    F k(0.f), v(0.f);
                    if (index < history) {
                        const int at = (kv * slots + (lo + index) % slots) * lanes + lane;
                        k = load_ring4(kring + 4 * at);
                        v = load_ring4(vring + 4 * at);
                    } else if (index < end) {
                        const int at = ((index - history) * 2 + kv) * lanes + lane;
                        k = reinterpret_cast<const F*>(kblk)[at];
                        v = reinterpret_cast<const F*>(vblk)[at];
                    }
                    keys[lane * stride + key] = k;
                    values[key * lanes + lane] = v;
                }
                bar(it);
                const int index = base + lane;
                const bool live = index < history
                    ? lo + index > pos + row - window && (!tag || tag[(lo + index) % slots] == (epoch | int64_t(lo + index)))
                    : index < end && index - history <= row;
                float score = 0.f;
#pragma unroll 16
                for (int d = 0; d < lanes; ++d) {
                    const F a = query[sub * lanes + d], b = keys[d * stride + lane];
                    score += a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w();
                }
                if (!live) score = -INFINITY;
                const float next = sycl::fmax(peak, sycl::reduce_over_group(sg, score, sycl::maximum<float>()));
                const float correction = peak == -INFINITY ? 0.f : sycl::exp(peak - next);
                const float weight = score == -INFINITY ? 0.f : sycl::exp(score - next);
                // Match the four adjacent additions and the subsequent
                // butterfly from the original 32-key softmax tile.
                float sum = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) sum += sycl::select_from_group(sg, weight, (lane & ~3) + j);
#pragma unroll
                for (int step = 4; step < lanes; step *= 2) sum += xorf(sg, sum, step);
                denom = denom * correction + sum;
                peak = next;
                output *= correction;
#pragma unroll 16
                for (int j = 0; j < 32; ++j) {
                    F v = values[j * lanes + lane];
                    output = sycl::fma(F(sycl::group_broadcast(sg, weight, j)), v, output);
                }
            }
            if (lane == 0) {
                dst[0] = peak;
                dst[1] = denom;
            }
            // Two metadata floats precede the unaligned payload.
            __builtin_memcpy(dst + 2 + lane * 4, &output, sizeof(output));
        });
    });
}

#endif
template <typename RingT>
void df2_attention_impl(const float* q, const RingT* kring, const RingT* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos, int ring_slots,
                        int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch_ptr, bool causal) {
    if (q_heads < 4 || (q_heads % 4) != 0 || kv_heads < 1 || ((q_heads / 4) % kv_heads) != 0)
        throw std::invalid_argument("df2_attention: unsupported q_heads / kv_heads");
    const int nqg = q_heads / 4;
    const int groups_per_kv = nqg / kv_heads;
    sycl::queue* qu = strata::q_of(stream);
    static const int env_v = [] { const char* e = std::getenv("STRATA_DF2_ATTN"); return e ? std::atoi(e) : 0; }();
    const int av = g_attn_variant != 0 ? g_attn_variant : env_v != 0 ? env_v : DF2_ATTN_AUTO;
    static const int env_ck = [] { const char* e = std::getenv("STRATA_DF2_ATTN_CHUNK"); return e ? std::atoi(e) : 0; }();
    const int CK = g_attn_chunk != 0 ? g_attn_chunk : env_ck == 128 ? 128 : DF2_ATTN_CHUNK_AUTO;   // keys per work-group: 64 (33 chunks) or 128 (17)
    const int nch = CK == 128 ? kDf2MaxChunks : kDf2PartChunks;
#ifdef STRATA_Q4_LITE
    const bool history_path = std::is_same_v<RingT, uint16_t> && av == 2 && CK == 64 &&
        !g_attn_variant && !g_attn_chunk && !env_v && !env_ck && causal &&
        window == 2048 && ring_slots == 2064 && q_heads == 16 && kv_heads == 2 &&
        qwen4_bmg::resident() && qwen4_bmg::verify(qu->get_device()) &&
        strata::kqp_b70::enabled(qu->get_device());
    if (history_path) {
        if constexpr (std::is_same_v<RingT, uint16_t>) {
#if defined(STRATA_XMX_SG16)
            // 2D block loads require 64-byte aligned surfaces. Do not
            // reinterpret an untagged ring as a full physical window.
            const auto surfaces = uintptr_t(q) | uintptr_t(kring) | uintptr_t(vring) | uintptr_t(kblk) | uintptr_t(vblk);
            if (tag && epoch_ptr && !(surfaces & 63)) {
                q4_draft_tiles::project(*qu, {q, kring, vring, kblk, vblk, anchor_pos, tag, epoch_ptr, part});
                q4_draft_tiles::merge(*qu, part, static_cast<int8_t*>(xq), xd);
                return;
            } else
#endif
            {
                qwen4_history_attention(qu, q, kring, vring, kblk, vblk, anchor_pos, part, tag, epoch_ptr);
            }
        }
    } else if (av == 2) {
#else
    if (av == 2) {
#endif
        qu->submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::float4, 1> Qs(32 * AS4, h), Ks(32 * AS4, h), Ps(32 * PS4, h);
            sycl::local_accessor<float, 1> Sc(32 * 33, h), m_s(32, h), l_s(32, h), corr_s(32, h);
            sycl::local_accessor<unsigned char, 1> kvalid(32, h);
            h.parallel_for(sycl::nd_range<2>({(size_t) nch, (size_t) nqg * 256}, {1, 256}), [=](nd_item<2> it) DF2_SG16 {
                const sycl::sub_group sg = it.get_sub_group();
                const int chunk = (int) it.get_group(0), qgrp = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                const int kvh = qgrp / groups_per_kv;
                float* Psf = reinterpret_cast<float*>(&Ps[0]);
                const int s = *anchor_pos;
                const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
                const int nctx = s - lo;
                const int nkeys = nctx + kDf2Rows;
                const int k_begin = chunk * CK;
                const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
                float* const pbase = part + (((size_t) chunk * nqg + qgrp) * 32) * 130;
                if (k_begin >= nkeys) {
                    for (int i = tid; i < 32 * 130; i += 256) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
                    return;
                }
                const float scale = sycl::rsqrt((float) HD);
#pragma unroll
                for (int u = 0; u < 4; ++u) {   // Q: 32 queries x 128, float4
                    const int i = tid + u * 256;
                    const int a = i / (HD / 4), d4 = i % (HD / 4);
                    const int row = a >> 2, g = a & 3;
                    sycl::float4 v = *reinterpret_cast<const sycl::float4*>(q + ((size_t) row * q_heads + qgrp * 4 + g) * HD + d4 * 4);
                    Qs[a * AS4 + d4] = v * scale;
                }
                if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
                float O[2][8];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
                const int qg_pv = tid >> 4, dg_pv = tid & 15;   // PV: queries qg*2, qg*2+1, dims dg*8 .. +7
                const int qg = tid >> 4, kg = tid & 15;         // S: queries qg*2 .. +1, keys kg*2 .. +1
                const int k_end = sycl::min(k_begin + CK, nkeys);
                auto load_tile = [&](int k0, const RingT* ring, const float* blk) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int i = tid + u * 256, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
                        sycl::float4 v(0.f, 0.f, 0.f, 0.f);
                        if (k < nctx) v = load_ring4(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
                        else if (k < nkeys) v = *reinterpret_cast<const sycl::float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
                        Ks[t * AS4 + d4] = v;
                    }
                };
                for (int k0 = k_begin; k0 < k_end; k0 += 32) {
                    bar(it);
                    load_tile(k0, kring, kblk);
                    if (tid < 32) {
                        const int k = k0 + tid;
                        kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
                    }
                    bar(it);
                    {   // S tile: 2 queries x 2 keys per work-item
                        float acc[2][2];
#pragma unroll
                        for (int i = 0; i < 2; ++i)
#pragma unroll
                            for (int j = 0; j < 2; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
                        for (int d4 = 0; d4 < HD / 4; ++d4) {
                            sycl::float4 qv[2], kv[2];
#pragma unroll
                            for (int i = 0; i < 2; ++i) qv[i] = Qs[(qg * 2 + i) * AS4 + d4];
#pragma unroll
                            for (int j = 0; j < 2; ++j) kv[j] = Ks[(kg * 2 + j) * AS4 + d4];
#pragma unroll
                            for (int i = 0; i < 2; ++i)
#pragma unroll
                                for (int j = 0; j < 2; ++j) acc[i][j] += qv[i].x() * kv[j].x() + qv[i].y() * kv[j].y() + qv[i].z() * kv[j].z() + qv[i].w() * kv[j].w();
                        }
#pragma unroll
                        for (int i = 0; i < 2; ++i)
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                const int qi = qg * 2 + i, t = kg * 2 + j, k = k0 + t, row = qi >> 2;
                                bool ok = k < nkeys;
                                if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
                                else if (ok && causal) ok = (k - nctx) <= row;
                                Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                            }
                    }
                    bar(it);
                    {   // online softmax: query = tid / 8, 4 keys each, 8 lanes per query
                        const int qi = tid >> 3, sub = tid & 7;
                        float v[4], tmax = -INFINITY;
#pragma unroll
                        for (int u = 0; u < 4; ++u) { v[u] = Sc[qi * 33 + sub * 4 + u]; tmax = sycl::fmax(tmax, v[u]); }
                        tmax = sycl::fmax(tmax, xorf(sg, tmax, 1));
                        tmax = sycl::fmax(tmax, xorf(sg, tmax, 2));
                        tmax = sycl::fmax(tmax, xorf(sg, tmax, 4));
                        const float m_old = m_s[qi];
                        const float mn = sycl::fmax(m_old, tmax);
                        const float corr = (m_old == -INFINITY) ? 0.0f : sycl::exp(m_old - mn);
                        float psum = 0.0f;
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const float p = v[u] == -INFINITY ? 0.0f : sycl::exp(v[u] - mn);
                            Psf[(sub * 4 + u) * (PS4 * 4) + qi] = p;
                            psum += p;
                        }
                        psum += xorf(sg, psum, 1);
                        psum += xorf(sg, psum, 2);
                        psum += xorf(sg, psum, 4);
                        if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
                    }
                    bar(it);
                    load_tile(k0, vring, vblk);
                    bar(it);
                    {
                        const float cr[2] = {corr_s[qg_pv * 2], corr_s[qg_pv * 2 + 1]};
#pragma unroll
                        for (int i = 0; i < 2; ++i)
#pragma unroll
                            for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
                        for (int t = 0; t < 32; ++t) {
                            const float p0 = Psf[t * (PS4 * 4) + qg_pv * 2], p1 = Psf[t * (PS4 * 4) + qg_pv * 2 + 1];
                            const sycl::float4 va = Ks[t * AS4 + dg_pv * 2], vb = Ks[t * AS4 + dg_pv * 2 + 1];
                            const float vv[8] = {va.x(), va.y(), va.z(), va.w(), vb.x(), vb.y(), vb.z(), vb.w()};
#pragma unroll
                            for (int j = 0; j < 8; ++j) { O[0][j] = sycl::fma(p0, vv[j], O[0][j]); O[1][j] = sycl::fma(p1, vv[j], O[1][j]); }
                        }
                    }
                }
                bar(it);
                if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float* o = pbase + (size_t) (qg_pv * 2 + i) * 130 + 2 + dg_pv * 8;
#pragma unroll
                    for (int j = 0; j < 8; ++j) o[j] = O[i][j];
                }
            });
        });
    } else
    qu->submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> Qs(32 * AS4, h), Ks(32 * AS4, h), Ps(32 * PS4, h);
        sycl::local_accessor<float, 1> Sc(32 * 33, h), m_s(32, h), l_s(32, h), corr_s(32, h);
        sycl::local_accessor<unsigned char, 1> kvalid(32, h);
        h.parallel_for(sycl::nd_range<2>({(size_t) nch, (size_t) nqg * 128}, {1, 128}), [=](nd_item<2> it) DF2_SG16 {
            const sycl::sub_group sg = it.get_sub_group();
            const int chunk = (int) it.get_group(0), qgrp = (int) it.get_group(1), tid = (int) it.get_local_id(1);
            const int kvh = qgrp / groups_per_kv;
            float* Psf = reinterpret_cast<float*>(&Ps[0]);
            const int s = *anchor_pos;
            const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
            const int nctx = s - lo;
            const int nkeys = nctx + kDf2Rows;
            const int k_begin = chunk * CK;
            const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
            float* const pbase = part + (((size_t) chunk * nqg + qgrp) * 32) * 130;
            if (k_begin >= nkeys) {
                for (int i = tid; i < 32 * 130; i += 128) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
                return;
            }
            const float scale = sycl::rsqrt((float) HD);
            for (int i = tid; i < 32 * HD / 4; i += 128) {   // Q: 32 queries x 128, float4
                const int a = i / (HD / 4), d4 = i % (HD / 4);
                const int row = a >> 2, g = a & 3;
                sycl::float4 v = *reinterpret_cast<const sycl::float4*>(q + ((size_t) row * q_heads + qgrp * 4 + g) * HD + d4 * 4);
                Qs[a * AS4 + d4] = v * scale;
            }
            if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
            float O[4][8];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
            const int qg_pv = tid >> 4, dg_pv = tid & 15;   // PV: queries qg*4 .. +3, dims dg*8 .. +7
            const int k_end = sycl::min(k_begin + CK, nkeys);
            // a tile is 32 keys x 128 dims = 1024 float4: eight per work-item
            auto load_tile = [&](int k0, const RingT* ring, const float* blk) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
                    sycl::float4 v(0.f, 0.f, 0.f, 0.f);
                    if (k < nctx) v = load_ring4(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
                    else if (k < nkeys) v = *reinterpret_cast<const sycl::float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
                    Ks[t * AS4 + d4] = v;
                }
            };
            for (int k0 = k_begin; k0 < k_end; k0 += 32) {
                bar(it);   // Ks free (the last tile's V reads done); Qs / m_s written on the first pass
                load_tile(k0, kring, kblk);
                if (tid < 32) {
                    const int k = k0 + tid;
                    kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
                }
                bar(it);
                if (tid < 64) {   // S tile: 4 queries x 4 keys per work-item
                    const int qg = tid >> 3, kg = tid & 7;
                    float acc[4][4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
                    #pragma unroll 4
                    for (int d4 = 0; d4 < HD / 4; ++d4) {
                        sycl::float4 qv[4], kv[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) qv[i] = Qs[(qg * 4 + i) * AS4 + d4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) kv[j] = Ks[(kg * 4 + j) * AS4 + d4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) acc[i][j] += qv[i].x() * kv[j].x() + qv[i].y() * kv[j].y() + qv[i].z() * kv[j].z() + qv[i].w() * kv[j].w();
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = qi >> 2;
                            bool ok = k < nkeys;
                            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];   // s + row - j < window, and the slot holds that row
                            else if (ok && causal) ok = (k - nctx) <= row;
                            Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                        }
                }
                bar(it);
                {   // online softmax: query = tid / 4, 8 keys each, 4 lanes per query
                    const int qi = tid >> 2, sub = tid & 3;
                    float v[8], tmax = -INFINITY;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = sycl::fmax(tmax, v[u]); }
                    tmax = sycl::fmax(tmax, xorf(sg, tmax, 1));
                    tmax = sycl::fmax(tmax, xorf(sg, tmax, 2));
                    const float m_old = m_s[qi];
                    const float mn = sycl::fmax(m_old, tmax);
                    const float corr = (m_old == -INFINITY) ? 0.0f : sycl::exp(m_old - mn);
                    float psum = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float p = v[u] == -INFINITY ? 0.0f : sycl::exp(v[u] - mn);
                        Psf[(sub * 8 + u) * (PS4 * 4) + qi] = p;
                        psum += p;
                    }
                    psum += xorf(sg, psum, 1);
                    psum += xorf(sg, psum, 2);
                    if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
                }
                bar(it);   // Ps, corr_s complete; every read of Ks (the S tile) done
                load_tile(k0, vring, vblk);
                bar(it);
                {
                    const float cr[4] = {corr_s[qg_pv * 4], corr_s[qg_pv * 4 + 1], corr_s[qg_pv * 4 + 2], corr_s[qg_pv * 4 + 3]};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
                    #pragma unroll 4
                    for (int t = 0; t < 32; ++t) {
                        const sycl::float4 p4 = Ps[t * PS4 + qg_pv];
                        const sycl::float4 va = Ks[t * AS4 + dg_pv * 2], vb = Ks[t * AS4 + dg_pv * 2 + 1];
                        const float pv[4] = {p4.x(), p4.y(), p4.z(), p4.w()};
                        const float vv[8] = {va.x(), va.y(), va.z(), va.w(), vb.x(), vb.y(), vb.z(), vb.w()};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) O[i][j] = sycl::fma(pv[i], vv[j], O[i][j]);
                    }
                }
            }
            bar(it);
            if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) o[j] = O[i][j];
            }
        });
    });
    qu->parallel_for(sycl::nd_range<1>((size_t) nqg * 32 * HD, HD), [=](nd_item<1> it) DF2_SG32 {
        const sycl::sub_group sg = it.get_sub_group();
        const int a = (int) it.get_group(0);   // qgrp * 32 + qi
        const int qgrp = a >> 5, qi = a & 31, d = (int) it.get_local_id(0);
        float M = -INFINITY;
        for (int c = 0; c < nch; ++c) M = sycl::fmax(M, part[(((size_t) c * nqg + qgrp) * 32 + qi) * 130]);
        float L = 0.0f, o = 0.0f;
        for (int c = 0; c < nch; ++c) {
            const float* p = part + (((size_t) c * nqg + qgrp) * 32 + qi) * 130;
            const float mc = p[0];
            const float w = (mc == -INFINITY) ? 0.0f : sycl::exp(mc - M);
            L += p[1] * w;
            o = sycl::fma(p[2 + d], w, o);
        }
        const int row = qi >> 2, g = qi & 3;
        quant_block(sg, L > 0.0f ? o / L : 0.0f, (qgrp * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, static_cast<int8_t*>(xq), xd);
    });
}
}  // namespace

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos, int ring_slots,
                   int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch_ptr, bool causal) {
    df2_attention_impl<float>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, part, xq, xd, stream, tag, epoch_ptr, causal);
}

void df2_attention_bf16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos, int ring_slots,
                        int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch_ptr, bool causal, int max_chunks) {
    (void) max_chunks;
    df2_attention_impl<uint16_t>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, part, xq, xd, stream, tag, epoch_ptr, causal);
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos, int ring_slots,
                   int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch_ptr, bool causal) {
    df2_attention(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kDf2Kv * kDf2Gqa, kDf2Kv, part, xq, xd, stream, tag, epoch_ptr, causal);
}

// ---- Q4_0 GEMM for up to 8 activation columns (the drafter's matrices); NC = the columns that are computed (DF-03)
//
// Weights are TILED (df2_q4_tile makes them from ggml Q4_0 blocks): a group of 8 rows is one unit; per 512 values of the reduction axis (a "step", 16
// Q4_0 blocks) the group stores the 8 rows' nibbles one after the other (2 KB), a lane (block * 2 + half) takes 8 bytes = 16 values as two words.  Word 0
// holds values 0-3 in its four low nibbles and 4-7 in its four high nibbles, word 1 holds 8-11 and 12-15, so (w & 0x0F0F0F0F) and ((w >> 4) & 0x0F0F0F0F)
// are the int8 words dp4a wants, as unsigned q = 0..15 (value = (q - 8) * d).  sum((q - 8) x) = sum(q x) - 8 sum(x).  The fp16 block scales follow the
// nibble plane (n_out * n_in / 2 bytes) in the same tile order.  Activations: xq (int8 [col][n_in]) and xd (float [col][n_in / 32]).
namespace {
struct Df2Seg { const int8_t* q; const sycl::half* d; float* y; int n_out; int row0; };
struct Df2Segs { Df2Seg s[3]; int n; };

inline Df2Seg df2_pick(const Df2Segs& segs, int row_g) {
    Df2Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

template <int WARPS, int R, int UNR, int NC>
void gemm4_launch(sycl::queue* q, const Df2Segs& segs, const int8_t* xq, const float* xd, int n_in, int rows) {
    constexpr int SUBS = 8 / R;
    const size_t groups = (size_t) (rows / 8) * SUBS / WARPS;
    q->parallel_for(sycl::nd_range<1>(groups * WARPS * 32, WARPS * 32), [=](nd_item<1> it) DF2_SG32 {
        const sycl::sub_group sg = it.get_sub_group();
        const int warp = (int) (it.get_local_id(0) >> 5), lane = (int) sg.get_local_linear_id();
        const int wi = (int) it.get_group(0) * WARPS + warp;
        const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
        const Df2Seg sgm = df2_pick(segs, row_g);
        const int row0 = row_g - sgm.row0;
        const int nb = n_in / 32, steps = nb / 16;
        const sycl::uint2* wq = reinterpret_cast<const sycl::uint2*>(sgm.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
        const sycl::half* wd = sgm.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
        const sycl::int4* xv = reinterpret_cast<const sycl::int4*>(xq) + lane;
        float acc[R][NC];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
        for (int st = 0; st < steps; ++st) {
            int w[R][4];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const sycl::uint2 raw = wq[(size_t) st * 256 + r * 32];
                // bytewise (q - 8) for q = 0..15: ((q | 0x80) - 8) ^ 0x80, no borrow across bytes; sum((q - 8) x) is the integer the CUDA kernel gets as sum(q x) - 8 sum(x)
                w[r][0] = (int) ((((raw.x() & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                w[r][1] = (int) (((((raw.x() >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                w[r][2] = (int) ((((raw.y() & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                w[r][3] = (int) (((((raw.y() >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                dw[r] = (float) wd[(size_t) st * 128 + r * 16];
            }
            float xs[NC];
            #pragma unroll
            for (int c = 0; c < NC; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                const sycl::int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r][0], x.x(), 0);
                    isum = STRATA_DP4A(w[r][1], x.y(), isum);
                    isum = STRATA_DP4A(w[r][2], x.z(), isum);
                    isum = STRATA_DP4A(w[r][3], x.w(), isum);
                    acc[r][c] = sycl::fma(dw[r] * xs[c], (float) isum, acc[r][c]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = acc[r][c];
                v += xorf(sg, v, 16);
                v += xorf(sg, v, 8);
                v += xorf(sg, v, 4);
                v += xorf(sg, v, 2);
                v += xorf(sg, v, 1);
                if (lane == 0) sgm.y[(size_t) c * sgm.n_out + row0 + sub * R + r] = v;
            }
    });
}

template <int WARPS, int R, int UNR>
void gemm4_nc(sycl::queue* q, const Df2Segs& segs, const int8_t* xq, const float* xd, int n_in, int rows, int ncols) {
    switch (ncols) {
        case 1: gemm4_launch<WARPS, R, UNR, 1>(q, segs, xq, xd, n_in, rows); break;
        case 2: gemm4_launch<WARPS, R, UNR, 2>(q, segs, xq, xd, n_in, rows); break;
        case 3: gemm4_launch<WARPS, R, UNR, 3>(q, segs, xq, xd, n_in, rows); break;
        case 4: gemm4_launch<WARPS, R, UNR, 4>(q, segs, xq, xd, n_in, rows); break;
        case 5: gemm4_launch<WARPS, R, UNR, 5>(q, segs, xq, xd, n_in, rows); break;
        case 6: gemm4_launch<WARPS, R, UNR, 6>(q, segs, xq, xd, n_in, rows); break;
        case 7: gemm4_launch<WARPS, R, UNR, 7>(q, segs, xq, xd, n_in, rows); break;
        default: gemm4_launch<WARPS, R, UNR, 8>(q, segs, xq, xd, n_in, rows); break;
    }
}


// The same GEMM on sub-groups of 16 (SIMD16: a variable takes 2 GRFs, not 4, so R rows a lane fit without spilling): the 32 lanes of the CUDA warp are two
// sub-groups, `half` 0 for lanes 0-15 and `half` 1 for lanes 16-31 of the same row group, each lane doing the work of its virtual lane l = half * 16 + l16 exactly
// (same steps, same fma order).  The xor-16 stage of the shuffle tree is acc[l] + acc[l + 16], an add that commutes, so half 1 hands its sums over through local
// memory and half 0 finishes the tree (8, 4, 2, 1): bitwise the result of gemm4_launch.
template <int R, int NC, int PAIRS, int UNR, bool Panels = false>
void gemm4p_launch(sycl::queue* q, const Df2Segs& segs, const int8_t* xq, const float* xd, int n_in, int rows, int panels = 1) {
    constexpr int SUBS = 8 / R;
    const size_t pairs = (size_t) (rows / 8) * SUBS;
    q->submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> slm((size_t) PAIRS * R * NC * 16, hd);
        hd.parallel_for(sycl::nd_range<1>(size_t(panels) * pairs * 32, PAIRS * 32), [=](nd_item<1> it) DF2_SG16 {
            const sycl::sub_group sg = it.get_sub_group();
            const int l16 = (int) sg.get_local_linear_id();
            const int sgi = (int) (it.get_local_id(0) >> 4);
            const int pair = sgi >> 1, half = sgi & 1;
            const int lane = half * 16 + l16;
            const size_t index = it.get_group(0) * PAIRS + pair;
            const size_t gp = Panels ? index % pairs : index;
            const size_t first = Panels ? index / pairs * NC : 0;
            const int row_g = (int) (gp / SUBS) * 8, sub = (int) (gp % SUBS);
            const Df2Seg sgm = df2_pick(segs, row_g);
            const int row0 = row_g - sgm.row0;
            const int nb = n_in / 32, steps = nb / 16;
            const sycl::uint2* wq = reinterpret_cast<const sycl::uint2*>(sgm.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
            const sycl::half* wd = sgm.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
            const sycl::int4* xv = reinterpret_cast<const sycl::int4*>(xq + first * n_in) + lane;
            float acc[R][NC];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
            for (int st = 0; st < steps; ++st) {
                int w[R][4];
                float dw[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const sycl::uint2 raw = wq[(size_t) st * 256 + r * 32];
                    w[r][0] = (int) ((((raw.x() & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                    w[r][1] = (int) (((((raw.x() >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                    w[r][2] = (int) ((((raw.y() & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                    w[r][3] = (int) (((((raw.y() >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
                    dw[r] = (float) wd[(size_t) st * 128 + r * 16];
                }
                float xs[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) xs[c] = xd[(first + c) * nb + st * 16 + (lane >> 1)];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const sycl::int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = STRATA_DP4A(w[r][0], x.x(), 0);
                        isum = STRATA_DP4A(w[r][1], x.y(), isum);
                        isum = STRATA_DP4A(w[r][2], x.z(), isum);
                        isum = STRATA_DP4A(w[r][3], x.w(), isum);
                        acc[r][c] = sycl::fma(dw[r] * xs[c], (float) isum, acc[r][c]);
                    }
                }
            }
            if (half == 1) {
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c) slm[((pair * R + r) * NC + c) * 16 + l16] = acc[r][c];
            }
            sycl::group_barrier(it.get_group());
            if (half == 0) {
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        float v = acc[r][c] + slm[((pair * R + r) * NC + c) * 16 + l16];   // the xor-16 stage
                        v += xorf(sg, v, 8);
                        v += xorf(sg, v, 4);
                        v += xorf(sg, v, 2);
                        v += xorf(sg, v, 1);
                        if (l16 == 0) sgm.y[(first + c) * sgm.n_out + row0 + sub * R + r] = v;
                    }
            }
        });
    });
}

template <int R, int PAIRS, int UNR>
void gemm4p_nc(sycl::queue* q, const Df2Segs& segs, const int8_t* xq, const float* xd, int n_in, int rows, int ncols) {
    switch (ncols) {
        case 1: gemm4p_launch<R, 1, PAIRS, UNR>(q, segs, xq, xd, n_in, rows); break;
        case 2: gemm4p_launch<R, 2, PAIRS, UNR>(q, segs, xq, xd, n_in, rows); break;
        case 3: gemm4p_launch<R, 3, PAIRS, UNR>(q, segs, xq, xd, n_in, rows); break;
        case 4: gemm4p_launch<R, 4, PAIRS, UNR>(q, segs, xq, xd, n_in, rows); break;
        case 5: gemm4p_launch<R, 5, PAIRS, UNR>(q, segs, xq, xd, n_in, rows); break;
        case 6: gemm4p_launch<R, 6, PAIRS, UNR>(q, segs, xq, xd, n_in, rows); break;
        case 7: gemm4p_launch<R, 7, PAIRS, UNR>(q, segs, xq, xd, n_in, rows); break;
        default: gemm4p_launch<R, 8, PAIRS, UNR>(q, segs, xq, xd, n_in, rows); break;
    }
}

// ---- planar quantization / norm kernels
void quant_rows_launch(sycl::queue* q, const float* x, int K, int ncols, int8_t* xq, float* xd) {
    q->parallel_for(sycl::nd_range<2>({(size_t) ncols, (size_t) ((K / 32 + 7) / 8) * 256}, {1, 256}), [=](nd_item<2> it) DF2_SG32 {
        const sycl::sub_group sg = it.get_sub_group();
        const int col = (int) it.get_group(0), blk = (int) it.get_group(1) * 8 + (int) (it.get_local_id(1) >> 5), lane = (int) sg.get_local_linear_id();
        if (blk * 32 >= K) return;
        quant_block(sg, x[(size_t) col * K + blk * 32 + lane], blk, col, K, xq, xd);
    });
}
}  // namespace

#ifndef DF2_Q4_AUTO
#define DF2_Q4_AUTO(rows) ((rows) <= 1024 ? 40 : 41)   // SIMD16 pair kernels (bitwise the same results): 2 rows a lane for the big matrices, 1 for the 640-row ones
#endif

#if defined(STRATA_XMX_SG16)
// The source is the existing eight-row DP4A tile. Keep it for short tails,
// overrides and multi-slot graphs. Each new panel contains 16 output rows
// and 32 K values, grouped as four signed-nibble VNNI words per row.
void df2_q4_panel(const void* tiled, void* panel, int k, int rows, void* stream) {
    if (k <= 0 || k % 512 || rows <= 0 || rows % 16 || !tiled || !panel)
        throw std::invalid_argument("df2_q4_panel: expected whole Q4_0 tiles");
    const int nb = k / 32;
    const auto* src = static_cast<const uint8_t*>(tiled);
    auto* dst = static_cast<uint8_t*>(panel);
    const size_t count = size_t(rows) * nb;
    strata::q_of(stream)->parallel_for(sycl::range<1>(count), [=](sycl::id<1> index) {
        const size_t i = index[0], block = i / 16, lane = i % 16;
        const size_t row = (block / nb) * 16 + lane, b = block % nb;
        const size_t old = (row / 8) * (8 * nb) + (b / 16) * 128 + (row % 8) * 16 + b % 16;
        auto* scales = reinterpret_cast<uint16_t*>(dst + count * 16);
        scales[i] = reinterpret_cast<const uint16_t*>(src + count * 16)[old];
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const uint8_t* codes = src + old * 16 + part * 4;
            uint32_t word = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                word |= uint32_t(codes[j] & 15u) << (j * 4);
                word |= uint32_t(codes[j] >> 4) << (16 + j * 4);
            }
            reinterpret_cast<uint32_t*>(dst)[block * 64 + part * 16 + lane] = word ^ 0x88888888u;
        }
    });
}

namespace {
#ifdef STRATA_Q4_LITE
template <bool History> class Df2Q4Projection;
#else
class Df2Q4Projection;
#endif
struct Df2Panel {
    const uint8_t* w;
    float* y;
    int rows;
};

#ifdef STRATA_Q4_LITE
template <bool History = false>
void df2_project_panel(sycl::queue* q, Df2Panel a, Df2Panel b, Df2Panel c,
                       const int8_t* xq, const float* xd, int k, int columns,
                       const Df2KvLayerDesc* layers = nullptr) {
#else
void df2_project_panel(sycl::queue* q, Df2Panel a, Df2Panel b,
                       const int8_t* xq, const float* xd, int k, int columns) {
#endif
    using namespace sycl::ext::intel::esimd;
    constexpr int tile = 8, width = 16;
    const int blocks = k / 32, tiles = (columns + tile - 1) / tile;
#ifdef STRATA_Q4_LITE
    // One group per 16 outputs and 8 tokens. Express the tile coordinates
    // directly so the short draft block needs no run-time division.
    const size_t work = History ? 5 * 512 : a.rows + b.rows + c.rows;
    q->parallel_for<Df2Q4Projection<History>>(sycl::nd_range<2>{{work, size_t(tiles)}, {width, 1}},
        [=](nd_item<2> it) SYCL_ESIMD_KERNEL {
#else
    const size_t work = size_t(a.rows + b.rows) * tiles;
    q->parallel_for<Df2Q4Projection>(sycl::nd_range<1>{work, width},
        [=](nd_item<1> it) SYCL_ESIMD_KERNEL {
#endif
            slm_init<width * 2 * tile * width * sizeof(float)>();
#ifdef STRATA_Q4_LITE
            const int lane = it.get_local_id(0);
            const int row = it.get_group(0) * width, col = it.get_group(1) * tile;
#else
            const int group = it.get_group(0), lane = it.get_local_id(0);
            const int row = group / tiles * width, col = group % tiles * tile;
#endif
            // Bound both 2D reads by the remaining activation rows. Inactive
            // rows are zero filled, and never write to the output.
            const int valid = columns - col < tile ? columns - col : tile;
#ifdef STRATA_Q4_LITE
            Df2Panel m;
            int start;
            const uint16_t* scales;
            if constexpr (History) {
                const auto& layer = layers[row / 512];
                const bool key = row % 512 < 256;
                m = {static_cast<const uint8_t*>(key ? layer.kq : layer.vq),
                     key ? layer.kc_scratch : layer.vc_scratch, 256};
                scales = static_cast<const uint16_t*>(key ? layer.kd : layer.vd);
                start = row % 256;
            } else {
                m = row < a.rows ? a : row < a.rows + b.rows ? b : c;
                start = row < a.rows ? row : row < a.rows + b.rows ? row - a.rows : row - a.rows - b.rows;
                scales = reinterpret_cast<const uint16_t*>(m.w + m.rows * (k / 2));
            }
#else
            const Df2Panel m = row < a.rows ? a : b;
            const int start = row < a.rows ? row : row - a.rows;
            const auto* scales = reinterpret_cast<const uint16_t*>(m.w + m.rows * (k / 2));
#endif
            using F = simd<float, width>;
            simd<float, 128> first = 0.f, second = 0.f;
            // Original lanes 2*l and 2*l+1 each accumulate one 16-value
            // dot per 512-wide step. Zero the other half of the DPAS input
            // so both FMAs round independently, including at block boundaries.
#pragma unroll 1
            for (int block = lane; block < blocks; block += width) {
                const int index = (start / width) * blocks + block;
                const auto w = block_load<int, 64>(reinterpret_cast<const int*>(m.w) + index * 64);
                auto halves = block_load<uint16_t, width>(scales + index * width);
                F d = halves.bit_cast_view<sycl::half>().read();
                auto x = load_2d<int, 8, tile>(reinterpret_cast<const int*>(xq + col * k),
                                                k - 1, valid - 1, k - 1, block * 8, 0);
                auto xs = load_2d<float, 1, tile>(xd + col * blocks, blocks * 4 - 1, valid - 1,
                                                  blocks * 4 - 1, block, 0);
                simd<int, 64> lo = 0, hi = 0;
#pragma unroll
                for (int t = 0; t < tile; ++t) {
                    lo.select<4, 1>(t * 8) = x.select<4, 1>(t * 8);
                    hi.select<4, 1>(t * 8 + 4) = x.select<4, 1>(t * 8 + 4);
                }
                constexpr auto s4 = xmx::dpas_argument_type::s4, s8 = xmx::dpas_argument_type::s8;
                auto u = xmx::dpas<8, tile, int, int, int, int, s4, s8>(simd<int, 128>(0), w, lo);
                auto v = xmx::dpas<8, tile, int, int, int, int, s4, s8>(simd<int, 128>(0), w, hi);
#pragma unroll
                for (int t = 0; t < tile; ++t) {
                    const F scale = d * float(xs[t]);
                    const F x0 = convert<float>(simd<int, width>(u.select<width, 1>(t * width)));
                    const F x1 = convert<float>(simd<int, width>(v.select<width, 1>(t * width)));
                    using sycl::ext::intel::experimental::esimd::fma;
                    first.select<width, 1>(t * width) = fma(x0, scale, F(first.select<width, 1>(t * width)));
                    second.select<width, 1>(t * width) = fma(x1, scale, F(second.select<width, 1>(t * width)));
                }
            }
#ifdef STRATA_Q4_LITE
            // Store both partials of a token next to each other. One
            // contiguous read then collects two lanes of the original
            // xor-16,8,4,2,1 butterfly without changing the FP32 order.
            constexpr int pair = 2 * width * sizeof(float), stride = width * pair;
#pragma unroll
            for (int t = 0; t < tile; ++t) {
                simd<float, 32> values;
                values.select<16, 1>(0) = first.select<16, 1>(t * width);
                values.select<16, 1>(16) = second.select<16, 1>(t * width);
                slm_block_store<float, 32>(t * stride + lane * pair, values);
            }
#else
            constexpr int line = width * sizeof(float), plane = tile * line, stride = 2 * plane;
            slm_block_store<float, 128>(lane * stride, first);
            slm_block_store<float, 128>(lane * stride + plane, second);
#endif
            barrier();
            if (lane < valid) {
#ifdef STRATA_Q4_LITE
                simd<float, 64> parts[4];
#else
                // Reproduce the xor-16,8,4,2,1 butterfly of gemm4p_launch.
                F sums[2];
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                for (int j = 0; j < 4; ++j) {
                    const int off = lane * stride + 2 * j * pair;
                    parts[j] = slm_block_load<float, 64>(off) + slm_block_load<float, 64>(off + 8 * pair);
#else
                for (int half = 0; half < 2; ++half) {
                    F p[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int off = i * stride + half * plane + lane * line;
                        p[i] = slm_block_load<float, width>(off) + slm_block_load<float, width>(off + 8 * stride);
                    }
                    sums[half] = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
#endif
                }
#ifdef STRATA_Q4_LITE
                simd<float, 64> sums = (parts[0] + parts[2]) + (parts[1] + parts[3]);
                simd<float, 32> two = sums.select<32, 1>(0) + sums.select<32, 1>(32);
                block_store<float, width>(m.y + (col + lane) * m.rows + start,
                                          F(two.select<16, 1>(0) + two.select<16, 1>(16)));
#else
                block_store<float, width>(m.y + (col + lane) * m.rows + start, F(sums[0] + sums[1]));
#endif
            }
        });
}
}  // namespace

bool df2_q4_panel_gemm(const Df2Mat* mats, const void* const* panels, int n, const void* xq, const float* xd,
                       int k, int columns, void* stream) {
#ifdef STRATA_Q4_LITE
    if (n < 1 || n > 3 || columns < 4 || columns > 64 ||
        (k != 2048 && k != 6144 && k != 10240) || !xq || !xd || !mats || !panels ||
#else
    if (n < 1 || n > 2 || columns <= 16 || columns > 64 ||
        (k != 2048 && k != 10240) || !xq || !xd || !mats || !panels ||
#endif
        (reinterpret_cast<uintptr_t>(xq) | reinterpret_cast<uintptr_t>(xd)) % 64 || g_gemm_variant) return false;
    static const bool overridden = [] {
        const char* v = std::getenv("STRATA_DF2_GEMM4");
        return v && std::atoi(v);
    }();
    auto* q = strata::q_of(stream);
    if (overridden || !qwen4_bmg::supported(q->get_device())) return false;
#ifdef STRATA_Q4_LITE
    Df2Panel p[3]{};
#else
    Df2Panel p[2]{};
#endif
    for (int i = 0; i < n; ++i) {
#ifdef STRATA_Q4_LITE
        if (!mats[i].q4 || !panels[i] || !mats[i].y || mats[i].n_out <= 0 || mats[i].n_out > 6144 ||
#else
        if (!mats[i].q4 || !panels[i] || !mats[i].y || mats[i].n_out <= 0 || mats[i].n_out > 2048 ||
#endif
            mats[i].n_out % 16 || reinterpret_cast<uintptr_t>(panels[i]) % 64) return false;
        p[i] = {static_cast<const uint8_t*>(panels[i]), mats[i].y, mats[i].n_out};
    }
#ifdef STRATA_Q4_LITE
    df2_project_panel(q, p[0], p[1], p[2], static_cast<const int8_t*>(xq), xd, k, columns);
#else
    df2_project_panel(q, p[0], p[1], static_cast<const int8_t*>(xq), xd, k, columns);
#endif
    return true;
}

#endif

void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc) {
    (void) prefer_tc;
    if (n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1) throw std::invalid_argument("df2_gemm: unsupported shape");
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        Df2Segs segs;
        int rows = 0;
        for (int i = 0; i < n; ++i) {
            if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
            if (!mats[i].q4) throw std::invalid_argument("df2_gemm: the SYCL drafter runs the Q4_0 pack only");
            const int8_t* qw = static_cast<const int8_t*>(mats[i].w);
            segs.s[i] = Df2Seg{qw, reinterpret_cast<const sycl::half*>(qw + (size_t) mats[i].n_out * n_in / 2),
                               mats[i].y + (size_t) c0 * mats[i].n_out, mats[i].n_out, rows};
            rows += mats[i].n_out;
        }
        segs.n = n;
        const int8_t* xqp = static_cast<const int8_t*>(xq) + (size_t) c0 * n_in;
        const float* xdp = xd + (size_t) c0 * (n_in / 32);
        sycl::queue* q = strata::q_of(stream);
        static const int env_v = [] { const char* e = std::getenv("STRATA_DF2_GEMM4"); return e ? std::atoi(e) : 0; }();
        const int v = g_gemm_variant != 0 ? g_gemm_variant : env_v != 0 ? env_v : DF2_Q4_AUTO(rows);
#ifdef STRATA_Q4S_BMG_AOT
        // Share one dispatch across full 8-row panels in a native DFlash 2
        // prompt update. Keep the exact SIMD16 pair reduction for each row.
        if (ncols - c0 >= 16 && (v == 40 || v == 41)) {
            const int panels = (ncols - c0) / 8;
            if (v == 40)
                gemm4p_launch<1, 8, 2, 2, true>(q, segs, xqp, xdp, n_in, rows, panels);
            else
                gemm4p_launch<2, 8, 2, 2, true>(q, segs, xqp, xdp, n_in, rows, panels);
            c0 += (panels - 1) * 8;
            continue;
        }
#endif
        switch (v) {   // the ids are the CUDA file's (W warps a block, R rows a warp)
            case 10: gemm4_nc<4, 4, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            case 11: gemm4_nc<4, 2, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            case 12: gemm4_nc<4, 1, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            case 24: gemm4_nc<1, 2, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            case 25: gemm4_nc<1, 4, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            case 28: gemm4_nc<1, 1, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            case 34: gemm4_nc<2, 1, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            case 17: gemm4_nc<2, 2, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            case 40: gemm4p_nc<1, 2, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;   // sub-groups of 16, two per row group (R rows a lane, PAIRS pairs a work-group)
            case 41: gemm4p_nc<2, 2, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            case 42: gemm4p_nc<4, 2, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            case 43: gemm4p_nc<8, 2, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;
            default: gemm4_nc<1, 1, 2>(q, segs, xqp, xdp, n_in, rows, nc); break;   // 28
        }
    }
}

void df2_gemm_variant(int v) { g_gemm_variant = v; }
void df2_attention_variant(int v) { g_attn_variant = v; }
void df2_attention_chunk(int ck) { g_attn_chunk = ck; }

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    quant_rows_launch(strata::q_of(stream), x, K, ncols, static_cast<int8_t*>(xq), xd);
}

// RMS norm of row `col` (N values) then the planar quantization of the normalized values; also writes them when xn != null.  One group of 256 per row.
void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    sycl::queue* q = strata::q_of(stream);
    int8_t* xqi = static_cast<int8_t*>(xq);
    q->submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(8, hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](nd_item<1> it) DF2_SG32 {
            const sycl::sub_group sg = it.get_sub_group();
            const int col = (int) it.get_group(0), tid = (int) it.get_local_id(0), warp = tid >> 5, lane = tid & 31;
            float ss = 0.0f;
            for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
            for (int o = 16; o > 0; o >>= 1) ss += xorf(sg, ss, o);
            if (lane == 0) red[warp] = ss;
            bar(it);
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += red[w];
            const float scale = sycl::rsqrt(tot / (float) N + eps);
            for (int blk = warp; blk * 32 < N; blk += 8) {
                const int i = blk * 32 + lane;
                const float v = h[(size_t) col * N + i] * scale * gamma[i];
                if (xn) xn[(size_t) col * N + i] = v;
                quant_block(sg, v, blk, col, N, xqi, xd);
            }
        });
    });
}

// conv (as df2_conv, no residual) then the planar quantization: grid (ceil(H / 32 / 8), rows), 256 work-items
#ifdef STRATA_Q4_LITE
// 6 MiB of Q4 codes followed by 768 KiB of FP16 scales. Hint every
// 32nd code line and every fourth scale line while quantizing the input.
static inline void prefetch_mlp_panel(const uint8_t* panel, size_t lane) {
    namespace xp = sycl::ext::oneapi::experimental;
    constexpr size_t codes = 2048 * 6144 / 2, scales = codes / 8;
    if (lane < codes / (32 * 64))
        xp::prefetch(reinterpret_cast<const uint32_t*>(panel + lane * 32 * 64), size_t(1),
                     xp::properties{xp::prefetch_hint_L2});
    if (lane < scales / (4 * 64))
        xp::prefetch(reinterpret_cast<const uint32_t*>(panel + codes + lane * 4 * 64), size_t(1),
                     xp::properties{xp::prefetch_hint_L2});
}

template <bool Prefetch>
static void conv_quant_impl(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H,
                            int group, void* xq, float* xd, void* stream, const uint8_t* gate_panel,
                            const uint8_t* up_panel) {
#else
void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream,
                    int block_len) {
    if (block_len != 0) throw std::invalid_argument("df2_conv_quant: block_len (R9700 2-branch drafter) is not on SYCL");
#endif
    int8_t* xqi = static_cast<int8_t*>(xq);
    strata::q_of(stream)->parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) ((H / 32 + 7) / 8) * 256}, {1, 256}), [=](nd_item<2> it) DF2_SG32 {
#ifdef STRATA_Q4_LITE
        if constexpr (Prefetch) {
            prefetch_mlp_panel(gate_panel, it.get_global_linear_id());
            prefetch_mlp_panel(up_panel, it.get_global_linear_id());
        }
#endif
        const sycl::sub_group sg = it.get_sub_group();
        const int b = (int) it.get_group(0), blk = (int) it.get_group(1) * 8 + (int) (it.get_local_id(1) >> 5), lane = (int) sg.get_local_linear_id();
        if (blk * 32 >= H) return;
        const int c = blk * 32 + lane, groups = H / group;
        float acc = 0.0f;
        #pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;
            const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
            acc = sycl::fma(k, x[(size_t) (b - o) * H + c], acc);
        }
        quant_block(sg, acc, blk, b, H, xqi, xd);
    });
}

#ifdef STRATA_Q4_LITE
void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream,
                    int block_len) {
    if (block_len != 0) throw std::invalid_argument("df2_conv_quant: block_len (R9700 2-branch drafter) is not on SYCL");
    conv_quant_impl<false>(x, dyn, dyn_stride, base, rows, H, group, xq, xd, stream, nullptr, nullptr);
}

void df2_mlp_conv_quant(const float* x, const float* dyn, const float* base, const uint8_t* gate_panel,
                        const uint8_t* up_panel, void* xq, float* xd, void* stream) {
    conv_quant_impl<true>(x, dyn, 512, base, 8, 2048, 16, xq, xd, stream, gate_panel, up_panel);
}

// The Qwen4 block has only eight rows. Spread the convolution and
// quantization over 32 subgroups per row, leaving the original eight
// subgroups to accumulate the RMS in exactly the same order.
static void qwen4_conv_rms_quant(sycl::queue* q, const float* x, const float* dyn, const float* base,
                                 float* h, const float* gamma, float* xn, int rows, float eps,
                                 int8_t* codes, float* scales) {
    constexpr int width = 2048, threads = 1024, groups = width / 16;
    q->submit([&](sycl::handler& handler) {
        sycl::local_accessor<float, 1> row(width, handler), partial(8, handler);
        handler.parallel_for(sycl::nd_range<1>{size_t(rows) * threads, threads}, [=](nd_item<1> it) DF2_SG32 {
            const auto sg = it.get_sub_group();
            const int t = it.get_local_linear_id(), b = it.get_group_linear_id();
            float values[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = t + j * threads, offset = b * width + c;
                float sum = 0.f;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    if (b < k) continue;
                    const float coeff = base[k * width + c] + dyn[b * 4 * groups + k * groups + c / 16];
                    sum = sycl::fma(coeff, x[offset - k * width], sum);
                }
                values[j] = h[offset] + sum;
                h[offset] = row[c] = values[j];
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (t < 256) {
                float ss = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = row[256 * j + t];
                    ss += v * v;
                }
                for (int o = 16; o; o >>= 1) ss += sycl::shift_group_left(sg, ss, o);
                if ((t & 31) == 0) partial[t / 32] = ss;
            }
            it.barrier(sycl::access::fence_space::local_space);
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) ss += partial[j];
            const float scale = sycl::rsqrt(ss / float(width) + eps);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = t + j * threads;
                const float y = values[j] * scale * gamma[c];
                if (xn) xn[b * width + c] = y;
                quant_block<true>(sg, y, c / 32, b, width, codes, scales);
            }
        });
    });
}

#endif
// h += conv(x) (the finish convolution with its residual), then RMS norm of the new h with `gamma` -> xn (optional) and the planar quantization.
// One group of 256 per row: a sub-group owns whole 32-blocks (80 of them for 2560, ten each), so the quantization needs no exchange.
void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream, int block_len) {
    if (block_len != 0) throw std::invalid_argument("df2_conv_rms_quant: block_len (R9700 2-branch drafter) is not on SYCL");
    constexpr int MAXJ = 12;   // H <= 3072 -> 96 blocks -> 12 per sub-group
    if (H > 3072) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    sycl::queue* q = strata::q_of(stream);
    int8_t* xqi = static_cast<int8_t*>(xq);
#ifdef STRATA_Q4_LITE
    if (H == 2048 && group == 16 && dyn_stride == 512 && rows == kDf2Rows &&
        qwen4_bmg::resident() && qwen4_bmg::verify(q->get_device()) &&
        strata::kqp_b70::enabled(q->get_device()) && q->get_device().get_info<sycl::info::device::max_work_group_size>() >= 1024) {
        qwen4_conv_rms_quant(q, x, dyn, base, h, gamma, xn, rows, eps, xqi, xd);
        return;
    }
#endif
    q->submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(8, hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](nd_item<1> it) DF2_SG32 {
            const sycl::sub_group sg = it.get_sub_group();
            const int b = (int) it.get_group(0), tid = (int) it.get_local_id(0), warp = tid >> 5, lane = tid & 31;
            const int groups = H / group, nb = H / 32;
            float v[MAXJ];
            float ss = 0.0f;
            #pragma unroll
            for (int j = 0; j < MAXJ; ++j) {
                const int blk = warp + j * 8;
                v[j] = 0.0f;
                if (blk < nb) {
                    const int c = blk * 32 + lane;
                    float acc = 0.0f;
                    #pragma unroll
                    for (int o = 0; o < 2; ++o) {
                        if (b - o < 0) continue;
                        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                        acc = sycl::fma(k, x[(size_t) (b - o) * H + c], acc);
                    }
                    v[j] = h[(size_t) b * H + c] + acc;
                    h[(size_t) b * H + c] = v[j];
                    ss += v[j] * v[j];
                }
            }
            for (int o = 16; o > 0; o >>= 1) ss += xorf(sg, ss, o);
            if (lane == 0) red[warp] = ss;
            bar(it);
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += red[w];
            const float scale = sycl::rsqrt(tot / (float) H + eps);
            #pragma unroll
            for (int j = 0; j < MAXJ; ++j) {
                const int blk = warp + j * 8;
                if (blk < nb) {
                    const int c = blk * 32 + lane;
                    const float y = v[j] * scale * gamma[c];
                    if (xn) xn[(size_t) b * H + c] = y;
                    quant_block(sg, y, blk, b, H, xqi, xd);
                }
            }
        });
    });
}

// q and k of the block: per (row, head) RMS norm and rope; group y < q_heads is a q head (-> qo, row-major rows), the rest k heads (-> ko)
void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    sycl::queue* qu = strata::q_of(stream);
    qu->submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(4, hd), y(HD, hd);
        hd.parallel_for(sycl::nd_range<2>({(size_t) (q_heads + k_heads), (size_t) rows * HD}, {1, HD}), [=](nd_item<2> it) DF2_SG32 {
            const int hh = (int) it.get_group(0), r = (int) it.get_group(1), d = (int) it.get_local_id(1);
            const bool isq = hh < q_heads;
            const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
            const float* in = isq ? q : k;
            const float* gamma = isq ? gq : gk;
            float* out = isq ? qo : ko;
            const float x = in[((size_t) r * heads + h) * HD + d];
            const float tot = head_norm(it, red, x, eps);
            const float v = x * sycl::rsqrt(tot / (float) HD + eps) * gamma[d];
            y[d] = v;
            bar(it);
            const int i = d & 63;
            const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
            out[((size_t) r * heads + h) * HD + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
        });
    });
}

// the context update's ring write: K norm + rope of (row, head) and the V copy, both into the head-major ring slot pos % slots
void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows, int heads,
                 float eps, void* stream, int64_t* tag, const int32_t* epoch_ptr) {
    sycl::queue* qu = strata::q_of(stream);
    qu->submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(4, hd), y(HD, hd);
        hd.parallel_for(sycl::nd_range<2>({(size_t) heads, (size_t) rows * HD}, {1, HD}), [=](nd_item<2> it) DF2_SG32 {
            const int h = (int) it.get_group(0), r = (int) it.get_group(1), d = (int) it.get_local_id(1);
            const float x = kin[((size_t) r * heads + h) * HD + d];
            const float tot = head_norm(it, red, x, eps);
            const float v = x * sycl::rsqrt(tot / (float) HD + eps) * gk[d];
            y[d] = v;
            bar(it);
            const int i = d & 63;
            const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
            const int slot = (int) (pos[r] % slots);
            const size_t at = ((size_t) h * slots + slot) * HD + d;
            kring[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
            vring[at] = vin[((size_t) r * heads + h) * HD + d];
            if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
        });
    });
}

#ifdef STRATA_Q4_LITE
template <int Layers>
static void store_bf16_rings(const float* kin, const float* vin, Df2KvLayerDesc single,
                             const Df2KvLayerDesc* layers, const int32_t* pos, const float* table,
                             int slots, int rows, int heads, float eps, void* stream,
                             int64_t* tag, const int32_t* epoch_ptr) {
#else
void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows, int heads,
                      float eps, void* stream, int64_t* tag, const int32_t* epoch_ptr) {
#endif
    sycl::queue* qu = strata::q_of(stream);
    qu->submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> red(4, hd), y(HD, hd);
#ifdef STRATA_Q4_LITE
        hd.parallel_for(sycl::nd_range<2>({size_t(heads) * Layers, size_t(rows) * HD}, {1, HD}), [=](nd_item<2> it) DF2_SG32 {
            const int group = it.get_group(0), r = it.get_group(1), d = it.get_local_id(1);
            const int h = Layers == 1 ? group : group % 2;
            const auto& bank = Layers == 1 ? single : layers[group / 2];
            const float* k = Layers == 1 ? kin : bank.kc_scratch;
            const float* v_in = Layers == 1 ? vin : bank.vc_scratch;
            auto* kring = static_cast<uint16_t*>(bank.kring);
            auto* vring = static_cast<uint16_t*>(bank.vring);
            const float x = k[((size_t) r * heads + h) * HD + d];
#else
        hd.parallel_for(sycl::nd_range<2>({(size_t) heads, (size_t) rows * HD}, {1, HD}), [=](nd_item<2> it) DF2_SG32 {
            const int h = (int) it.get_group(0), r = (int) it.get_group(1), d = (int) it.get_local_id(1);
            const float x = kin[((size_t) r * heads + h) * HD + d];
#endif
            const float tot = head_norm(it, red, x, eps);
#ifdef STRATA_Q4_LITE
            const float v = x * sycl::rsqrt(tot / (float) HD + eps) * bank.k_norm[d];
#else
            const float v = x * sycl::rsqrt(tot / (float) HD + eps) * gk[d];
#endif
            y[d] = v;
            bar(it);
            const int i = d & 63;
            const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
            const int slot = (int) (pos[r] % slots);
            const size_t at = ((size_t) h * slots + slot) * HD + d;
            kring[at] = bf16_from_f32(d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn);
#ifdef STRATA_Q4_LITE
            vring[at] = bf16_from_f32(v_in[((size_t) r * heads + h) * HD + d]);
            if (tag != nullptr && group == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
#else
            vring[at] = bf16_from_f32(vin[((size_t) r * heads + h) * HD + d]);
            if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
#endif
        });
    });
}

#ifdef STRATA_Q4_LITE
void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows, int heads,
                      float eps, void* stream, int64_t* tag, const int32_t* epoch_ptr) {
    Df2KvLayerDesc single{};
    single.k_norm = gk;
    single.kring = kring;
    single.vring = vring;
    store_bf16_rings<1>(kin, vin, single, nullptr, pos, table, slots, rows, heads, eps, stream, tag, epoch_ptr);
}

#if defined(STRATA_XMX_SG16)
void df2_record_kv_all(const Df2KvLayerDesc* layers, int n_layers, int heads, const void* xq, const float* xd,
                       const int32_t* pos, const float* table, int slots, int n_in, int ncols, float eps,
                       bool q4, bool ring_bf16, void* stream, int64_t* tag, const int32_t* epoch) {
    if (!layers || n_layers != 5 || heads != 2 || n_in != 2048 || ncols < 1 || ncols > 8 ||
        !q4 || !ring_bf16 || slots < ncols || (tag && !epoch))
        throw std::invalid_argument("df2_record_kv_all: unsupported Qwen4 window");
    // One XMX tile per output panel, including 1–3 committed rows. The
    // 2D loads zero-fill inactive rows. Only the first bank writes tags.
    df2_project_panel<true>(strata::q_of(stream), {}, {}, {}, static_cast<const int8_t*>(xq),
                            xd, n_in, ncols, layers);
    store_bf16_rings<5>(nullptr, nullptr, {}, layers, pos, table, slots, ncols, heads, eps, stream, tag, epoch);
}
#endif

#endif
// silu(gate) * up then the planar quantization: grid (ceil(I / 32 / 8), rows), 256 work-items
#ifdef STRATA_Q4_LITE
template <bool Prefetch>
static void swiglu_quant_impl(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream,
                              const uint8_t* down_panel) {
#else
void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
#endif
    int8_t* xqi = static_cast<int8_t*>(xq);
    strata::q_of(stream)->parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) ((I / 32 + 7) / 8) * 256}, {1, 256}), [=](nd_item<2> it) DF2_SG32 {
#ifdef STRATA_Q4_LITE
        if constexpr (Prefetch) prefetch_mlp_panel(down_panel, it.get_global_linear_id());
#endif
        const sycl::sub_group sg = it.get_sub_group();
        const int b = (int) it.get_group(0), blk = (int) it.get_group(1) * 8 + (int) (it.get_local_id(1) >> 5), lane = (int) sg.get_local_linear_id();
        if (blk * 32 >= I) return;
        const size_t i = (size_t) b * I + blk * 32 + lane;
        const float g = gate[i];
        quant_block(sg, g / (1.0f + sycl::exp(-g)) * up[i], blk, b, I, xqi, xd);
    });
#ifdef STRATA_Q4_LITE
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    swiglu_quant_impl<false>(gate, up, rows, I, xq, xd, stream, nullptr);
}

void df2_mlp_swiglu_quant(const float* gate, const float* up, const uint8_t* down_panel,
                          void* xq, float* xd, void* stream) {
    swiglu_quant_impl<true>(gate, up, 8, 6144, xq, xd, stream, down_panel);
#endif
}

// ggml Q4_0 blocks (18 bytes: fp16 d, 16 bytes with value i in the low nibble of byte i and value i + 16 in the high nibble) of a [n_out][n_in] matrix -> the
// nibble plane (n_out * n_in / 2 bytes, the layout above) and the tiled d plane; one work-item per block
void df2_q4_tile(const void* blocks_, void* qs_, void* dpl_, int n_in, int64_t count, void* stream) {
    const uint8_t* blocks = static_cast<const uint8_t*>(blocks_);
    uint8_t* qs = static_cast<uint8_t*>(qs_);
    uint16_t* dpl = static_cast<uint16_t*>(dpl_);
    strata::q_of(stream)->parallel_for(sycl::nd_range<1>((size_t) ((count + 255) / 256) * 256, 256), [=](nd_item<1> it) {
        const int64_t b = (int64_t) it.get_global_id(0);
        if (b >= count) return;
        const int nb = n_in / 32;
        const int64_t row = b / nb;
        const int blk = (int) (b % nb);
        const int64_t g = row / 8;
        const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
        const uint8_t* src = blocks + b * 18;
        dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {   // values half * 16 .. +15 of the block
            uint32_t wd[2];
            #pragma unroll
            for (int w = 0; w < 2; ++w) {   // word w holds values w * 8 .. w * 8 + 7 of the half: byte p = (value w*8+p, value w*8+4+p) as (low, high) nibble
                uint32_t v = 0;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint8_t b_lo = src[2 + w * 8 + p], b_hi = src[2 + w * 8 + 4 + p];
                    const uint32_t q_lo = half == 0 ? (b_lo & 15u) : (b_lo >> 4), q_hi = half == 0 ? (b_hi & 15u) : (b_hi >> 4);
                    v |= (q_lo | (q_hi << 4)) << (p * 8);
                }
                wd[w] = v;
            }
            uint8_t* o = qs + g * 8 * (n_in / 2) + (int64_t) st * 2048 + r * 256 + (bi * 2 + half) * 8;
            reinterpret_cast<sycl::uint2*>(o)[0] = sycl::uint2(wd[0], wd[1]);
        }
    });
}

void df2_q8_tile(const void*, void*, void*, int, int64_t, void*) {
    throw std::invalid_argument("df2_q8_tile: the SYCL drafter runs the Q4_0 pack only");
}

// ---- top-16
namespace {
constexpr int TK_CHUNK_MAX = 4096;
inline bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }
#ifdef STRATA_Q4_LITE

// Merge sorted lists from consecutive vocabulary ranges. For a tied
// score, the earlier list owns the smaller original vocabulary index.
// Only the final merge maps that index to a token ID.
template<int Lists, bool Final>
inline void merge_draft_lists(sycl::sub_group sg, const float* scores, const int32_t* indices, float* values,
                              int32_t* out, const int32_t* map = nullptr, const float* logits = nullptr) {
    constexpr int width = 32, slots = (Lists + width - 1) / width;
    const int lane = sg.get_local_linear_id();
    int cursor[slots]{};
    float current[slots];
#pragma unroll
    for (int i = 0; i < slots; ++i) {
        const int list = i * width + lane;
        current[i] = list < Lists ? scores[list * kDf2TopK] : -INFINITY;
    }
    for (int k = 0; k < kDf2TopK; ++k) {
        float best = current[0];
#pragma unroll
        for (int i = 1; i < slots; ++i) best = sycl::fmax(best, current[i]);
        best = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
        int winner = Lists;
#pragma unroll
        for (int i = slots - 1; i >= 0; --i)
            if (current[i] == best) winner = i * width + lane;
        winner = sycl::reduce_over_group(sg, winner, sycl::minimum<int>());
#pragma unroll
        for (int i = 0; i < slots; ++i) {
            const int list = i * width + lane;
            if (list != winner) continue;
            const int offset = list * kDf2TopK + cursor[i]++;
            const int index = indices[offset];
            if constexpr (Final) {
                // Preserve the winning input's sign when +0 and -0 tie.
                values[k] = best == 0.f ? logits[index] : best;
                out[k] = index < 0 ? 0 : (map ? map[index] : index);
            } else {
                values[k] = best;
                out[k] = index;
            }
            if (k + 1 < kDf2TopK) current[i] = scores[offset + 1];
        }
    }
}

// Four subgroups per vocabulary tile, each selecting from at most 512
// logits in registers. The original two-pass scratch layout is unchanged.
void qwen4_draft_topk(sycl::queue* q, const float* logits, int n, const int32_t* map, int rows,
                      float* partial, int32_t* indices, float* values, int32_t* tokens) {
    constexpr int width = 32, lists = 4, items = 16, threads = width * lists;
    static_assert(kDf2TopK == 16 && kDf2TopBlocks == 64);
    const int size = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    q->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> local_values(lists * kDf2TopK, h);
        sycl::local_accessor<int32_t, 1> local_indices(lists * kDf2TopK, h);
        h.parallel_for(sycl::nd_range<1>{size_t(rows) * kDf2TopBlocks * threads, threads}, [=](nd_item<1> it) DF2_SG32 {
            const auto sg = it.get_sub_group();
            const int group = it.get_group_linear_id(), row = group / kDf2TopBlocks, tile = group % kDf2TopBlocks;
            const int list = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
            const int start = tile * size + list * items * width, end = sycl::min(n, (tile + 1) * size);
            float scores[items];
#pragma unroll
            for (int i = 0; i < items; ++i) {
                const int index = start + i * width + lane;
                const float x = index < end ? logits[row * n + index] : -INFINITY;
                scores[i] = sycl::isnan(x) ? -INFINITY : x;
            }
            for (int k = 0; k < kDf2TopK; ++k) {
                float best = -INFINITY;
#pragma unroll
                for (int i = 0; i < items; ++i) best = sycl::fmax(best, scores[i]);
                best = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
                int pos = items * width;
#pragma unroll
                for (int i = items - 1; i >= 0; --i)
                    if (scores[i] == best) pos = i * width + lane;
                pos = sycl::reduce_over_group(sg, pos, sycl::minimum<int>());
#pragma unroll
                for (int i = 0; i < items; ++i)
                    if (i * width + lane == pos) scores[i] = -INFINITY;
                if (lane == k) {
                    local_values[list * kDf2TopK + k] = best;
                    local_indices[list * kDf2TopK + k] = best == -INFINITY ? -1 : start + pos;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (!list) merge_draft_lists<lists, false>(sg,
                local_values.template get_multi_ptr<sycl::access::decorated::no>().get(),
                local_indices.template get_multi_ptr<sycl::access::decorated::no>().get(),
                partial + group * kDf2TopK, indices + group * kDf2TopK);
        });
    });
    q->parallel_for(sycl::nd_range<1>{size_t(rows) * width, width}, [=](nd_item<1> it) DF2_SG32 {
        const int row = it.get_group_linear_id(), offset = row * kDf2TopBlocks * kDf2TopK;
        merge_draft_lists<kDf2TopBlocks, true>(it.get_sub_group(), partial + offset, indices + offset,
                                               values + row * kDf2TopK, tokens + row * kDf2TopK, map, logits + row * n);
    });
}
#endif
}

#if defined(STRATA_Q4_LITE)
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream, int ld) {
    const int stride = ld > 0 ? ld : n;
#else
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    const int stride = n;
#endif
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    sycl::queue* q = strata::q_of(stream);
#ifdef STRATA_Q4_LITE
    if (stride == n && n >= 32768 && n <= kDf2TopBlocks * 2048 && rows > 0 && rows <= 7 &&
        qwen4_bmg::resident() && qwen4_bmg::verify(q->get_device())) {
        qwen4_draft_topk(q, logits, n, idx_map, rows, cval, cidx, val, tok);
        return;
    }
#endif
    q->submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> vals(TK_CHUNK_MAX, hd), wv(8, hd);
        sycl::local_accessor<int, 1> wi(8, hd);
        hd.parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) kDf2TopBlocks * 256}, {1, 256}), [=](nd_item<2> it) DF2_SG32 {
            const sycl::sub_group sg = it.get_sub_group();
            const int row = (int) it.get_group(0), blk = (int) it.get_group(1), tid = (int) it.get_local_id(1);
            const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
            const int c0 = blk * cs, c1 = sycl::min(c0 + cs, n);
            for (int i = tid; i < cs; i += 256) vals[i] = (c0 + i < c1) ? logits[(size_t) row * stride + c0 + i] : -INFINITY;
            bar(it);
            for (int k = 0; k < kDf2TopK; ++k) {
                float bv = -INFINITY;
                int bi = 0x7fffffff;
                for (int i = tid; i < cs; i += 256)
                    if (better(vals[i], i, bv, bi)) { bv = vals[i]; bi = i; }
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = xorf(sg, bv, o);
                    const int oi = xori(sg, bi, o);
                    if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                }
                if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
                bar(it);
                if (tid == 0) {
                    float v = wv[0];
                    int ix = wi[0];
                    for (int w = 1; w < 8; ++w)
                        if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
                    const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + k;
                    cval[o] = v;
                    cidx[o] = v == -INFINITY ? -1 : c0 + ix;
                    if (v != -INFINITY) vals[ix] = -INFINITY;
                }
                bar(it);
            }
        });
    });
    q->submit([&](sycl::handler& hd) {
        constexpr int NC = kDf2TopBlocks * kDf2TopK;
        sycl::local_accessor<float, 1> sv(NC, hd), wv(8, hd);
        sycl::local_accessor<int, 1> si(NC, hd), wi(8, hd), wp(8, hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) rows * 256, 256), [=](nd_item<1> it) DF2_SG32 {
            const sycl::sub_group sg = it.get_sub_group();
            const int row = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            for (int i = tid; i < NC; i += 256) { sv[i] = cval[(size_t) row * NC + i]; si[i] = cidx[(size_t) row * NC + i]; }
            bar(it);
            for (int k = 0; k < kDf2TopK; ++k) {
                float bv = -INFINITY;
                int bi = 0x7fffffff, bp = -1;
                for (int i = tid; i < NC; i += 256)
                    if (si[i] >= 0 && better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = xorf(sg, bv, o);
                    const int oi = xori(sg, bi, o);
                    const int op = xori(sg, bp, o);
                    if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
                }
                if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
                bar(it);
                if (tid == 0) {
                    float v = wv[0];
                    int ix = wi[0], p = wp[0];
                    for (int w = 1; w < 8; ++w)
                        if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
                    if (p >= 0) si[p] = -1;
                    val[row * kDf2TopK + k] = v;
                    tok[row * kDf2TopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
                }
                bar(it);
            }
        });
    });
}

// ---- the selector's walk: one group of 256 work-items (supports both BF16 and Q4_0 selector codebooks: "selector codebooks: Q4_0 rows")
namespace {
inline float df2_q4row_at(const uint8_t* row, int idx) {
    const uint8_t* b = row + (idx >> 5) * 18;
    uint16_t dh = static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8);
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(dh));
    const int k = idx & 31;
    const uint8_t byte = b[2 + (k & 15)];
    const int q = (k < 16) ? (byte & 0x0f) : (byte >> 4);
    return static_cast<float>(q - 8) * d;
}
}  // namespace

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    sycl::queue* q = strata::q_of(stream);
    const size_t q4_row_bytes = static_cast<size_t>(rank / 32) * 18;
    q->submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> vp(256, hd), sc(kDf2TopK, hd);
        sycl::local_accessor<int, 1> prev(1, hd);
        hd.parallel_for(sycl::nd_range<1>(256, 256), [=](nd_item<1> it) DF2_SG32 {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0), w = tid >> 5, lane = tid & 31;
            if (tid == 0) prev[0] = *anchor_tok;
            bar(it);
            for (int i = 0; i < rows; ++i) {
                if (cb_q4) {
                    const uint8_t* prow = reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev[0] * q4_row_bytes;
                    vp[tid] = df2_q4row_at(prow, tid) * hp[(size_t) i * rank + tid];
                } else {
                    vp[tid] = bf16f(pred_cb[(size_t) prev[0] * rank + tid]) * hp[(size_t) i * rank + tid];
                }
                bar(it);
                for (int j = w * 2; j < w * 2 + 2; ++j) {
                    const int t = tok[i * kDf2TopK + j];
                    float acc = 0.0f;
                    if (cb_q4) {
                        const uint8_t* srow = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * q4_row_bytes;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) acc = sycl::fma(df2_q4row_at(srow, lane * 8 + e), vp[lane * 8 + e], acc);
                    } else {
                        const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                        const uint32_t u[4] = {raw.x(), raw.y(), raw.z(), raw.w()};
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            acc = sycl::fma(sycl::bit_cast<float>(u[e] << 16), vp[lane * 8 + e * 2], acc);
                            acc = sycl::fma(sycl::bit_cast<float>(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                        }
                    }
                    for (int o = 16; o > 0; o >>= 1) acc += xorf(sg, acc, o);
                    if (lane == 0) sc[j] = unary[i * kDf2TopK + j] + acc;
                }
                bar(it);
                if (tid == 0) {
                    int bj = 0;
                    float bv = sc[0];
                    for (int j = 1; j < kDf2TopK; ++j)
                        if (sc[j] > bv) { bv = sc[j]; bj = j; }
                    float z = 0.0f;
                    for (int j = 0; j < kDf2TopK; ++j) z += sycl::exp(sc[j] - bv);
                    out_tok[i] = tok[i * kDf2TopK + bj];
                    out_prob[i] = 1.0f / z;
                    prev[0] = out_tok[i];
                }
                bar(it);
            }
        });
    });
}

#ifdef STRATA_Q4_LITE
// As in the CUDA selector, score all possible edges independently. Row
// zero has only the anchor. Every subsequent row has one predecessor for
// each slot in the preceding shortlist. Preserve the original eight FMAs
// per lane and the five-step butterfly before adding the unary score.
static void df2_bf16_pairs(sycl::queue& q, const float* hp, const float* unary, const int32_t* tok,
                           const uint16_t* pred, const uint16_t* succ, int rows, const int32_t* anchor,
                           int32_t* out_tok, float* out_prob, float* scores) {
    static_assert(kDf2TopK == 16);
    constexpr int rank = 256, width = 32, threads = width * kDf2TopK / 2;
    const int count = 1 + (rows - 1) * kDf2TopK;
    q.parallel_for(sycl::nd_range<1>{size_t(count) * threads, threads},
        [=](nd_item<1> it) DF2_SG32 {
            const auto sg = it.get_sub_group();
            const int b = it.get_group_linear_id();
            const int row = b ? 1 + (b - 1) / kDf2TopK : 0;
            const int prev = b ? tok[b - 1] : *anchor;
            const int d = sg.get_local_linear_id() * 8;
            sycl::ushort8 p;
            sycl::float8 input;
            __builtin_memcpy(&p, pred + size_t(prev) * rank + d, sizeof(p));
            __builtin_memcpy(&input, hp + row * rank + d, sizeof(input));
#pragma unroll
            for (int i = 0; i < 8; ++i) input[i] = bf16f(p[i]) * input[i];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = sg.get_group_linear_id() * 2 + j;
                const int pos = row * kDf2TopK + col;
                sycl::ushort8 s;
                __builtin_memcpy(&s, succ + size_t(tok[pos]) * rank + d, sizeof(s));
                float sum = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum = sycl::fma(bf16f(s[k]), input[k], sum);
#pragma unroll
                for (int step = width / 2; step; step /= 2) sum += xorf(sg, sum, step);
                if (sg.leader()) scores[b * kDf2TopK + col] = unary[pos] + sum;
            }
        });
    // A single subgroup follows only the winning edges. Break ties in
    // shortlist order and add the exponentials in that same serial order.
    q.parallel_for(sycl::nd_range<1>{kDf2TopK, kDf2TopK}, [=](nd_item<1> it) DF2_SG16 {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        int block = 0;
        for (int t = 0; t < rows; ++t) {
            const float x = scores[block * kDf2TopK + lane];
            const float v = sycl::isnan(x) ? -INFINITY : x;
            const float peak = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
            int best = sycl::reduce_over_group(sg, x == peak ? lane : kDf2TopK, sycl::minimum<int>());
            // The scalar comparison starts at entry zero. A NaN there
            // cannot be replaced by a strict greater-than comparison.
            if (sycl::isnan(sycl::group_broadcast(sg, x, 0)) || best == kDf2TopK) best = 0;
            const float e = sycl::exp(x - sycl::select_from_group(sg, x, best));
            float z = 0.f;
#pragma unroll
            for (int j = 0; j < kDf2TopK; ++j) z += sycl::group_broadcast(sg, e, j);
            if (sg.leader()) {
                out_tok[t] = tok[t * kDf2TopK + best];
                out_prob[t] = 1.f / z;
            }
            block = 1 + t * kDf2TopK + best;
        }
    });
}


#endif
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch) {
#ifdef STRATA_Q4_LITE
    if (pair_scratch && !cb_q4 && rank == 256 && rows > 1) {
        auto& q = *strata::q_of(stream);
        if (q.is_in_order() && qwen4_bmg::resident() && qwen4_bmg::verify(q.get_device()) &&
            strata::kqp_b70::enabled(q.get_device())) {
            df2_bf16_pairs(q, hp, unary, tok, pred_cb, succ_cb, rows, anchor_tok, out_tok, out_prob, pair_scratch);
            return;
        }
    }
#else
    (void) pair_scratch;
#endif
    df2_select(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, stream, cb_q4);
}

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    strata::q_of(stream)->parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) ((n_embd + 255) / 256) * 256}, {1, 256}), [=](nd_item<2> it) {
        const int64_t i = (int64_t) it.get_group(1) * 256 + (int64_t) it.get_local_id(1);
        const int r = (int) it.get_group(0);
        if (i >= n_embd) return;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n_embd + i];
        out[(size_t) r * out_stride + i] = s / (float) hc;
    });
}

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride, int rows,
                int64_t n_embd, int hc, void* stream) {
    strata::q_of(stream)->parallel_for(sycl::nd_range<2>({(size_t) rows, (size_t) ((n_embd + 255) / 256) * 256}, {1, 256}), [=](nd_item<2> it) {
        const int64_t i = (int64_t) it.get_group(1) * 256 + (int64_t) it.get_local_id(1);
        const int r = (int) it.get_group(0);
        if (i >= n_embd) return;
        float wsum = 0.0f, rs = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const float x = inject[(size_t) r * inj_stride + c] / (float) hc;
            wsum += 2.0f / (1.0f + sycl::exp(-x));
            rs += R[(size_t) r * R_stride + (size_t) c * n_embd + i];
        }
        out[(size_t) r * out_stride + i] = (rs + bo[(size_t) r * bo_stride + i] * wsum) / (float) hc;
    });
}

}  // namespace strata::kernels
