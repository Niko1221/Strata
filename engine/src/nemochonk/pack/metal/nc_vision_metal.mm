// nc_vision_metal.mm - Native Apple Silicon Metal GPU Pixtral vision encoder for NemoChonk (#12663).
// Runs the 30-layer Pixtral ViT + 2x2 PatchMerger + VisionLanguageAdapter on Metal + MPS.
// Weights (S8_K + FWHT128 and BF16) unpack at load time into row-normalized IEEE FP16 MTLBuffers
// with per-row FP32 scales, preserving FP32 dynamic range and 11-bit significand precision while
// executing all GEMMs and multi-head attention via MPSMatrixMultiplication (FP16 -> FP32 accumulate).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <dispatch/dispatch.h>

#include "nc_vision_metal.hpp"
#include "ncx_pack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ncxv_metal {
namespace {

static inline size_t align256(size_t x) { return (x + 255ull) & ~size_t(255ull); }
static inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline float fp16_bits_to_f32(uint16_t h) {
    __fp16 fh;
    std::memcpy(&fh, &h, 2);
    return float(fh);
}

static NSString* const kVisionMetalSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

inline void fwht128_tg(threadgroup float* base, uint lane16) {
    for (uint len = 1; len < 128; len <<= 1) {
        for (uint idx = lane16; idx < 64; idx += 16) {
            uint j = (idx / len) * (2 * len) + (idx % len);
            float a = base[j], b = base[j + len];
            base[j] = a + b;
            base[j + len] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = lane16; i < 128; i += 16) base[i] *= 0.08838834764831845f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float tg_reduce_sum256(float v, threadgroup float* red, uint tid, uint sl, uint sid) {
    float s = simd_sum(v);
    if (sl == 0) red[sid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((tid < 8) ? red[tid] : 0.0f);
    if (tid == 0) red[0] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

inline float tg_reduce_max256(float v, threadgroup float* red, uint tid, uint sl, uint sid) {
    float m = simd_max(v);
    if (sl == 0) red[sid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = simd_max((tid < 8) ? red[tid] : 0.0f);
    if (tid == 0) red[0] = res;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

inline float safe_tanh(float z) {
    float az = fabs(z);
    if (az >= 12.0f) return (z > 0.0f) ? 1.0f : -1.0f;
    float e2 = exp(-2.0f * az);
    float t = (1.0f - e2) / (1.0f + e2);
    return (z >= 0.0f) ? t : -t;
}

inline ushort f32_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

struct PatchParams { uint h, w, wp, n, kp; };
kernel void k_patch_extract_f16(device const float* chw [[buffer(0)]], device half* out_x [[buffer(1)]],
    device float* out_xs [[buffer(2)]], constant PatchParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]) {
    if (tg >= p.n) return;
    threadgroup float red[8];
    uint py = tg / p.wp, px = tg % p.wp;
    float vals[3], lmax = 0.0f;
    for (uint s = 0; s < 3; ++s) {
        uint idx = tid + s * 256u;
        float v = 0.0f;
        if (idx < 588u) {
            uint c = idx / 196u, rem = idx % 196u;
            v = chw[((c * p.h + (py * 14u + rem / 14u)) * p.w) + (px * 14u + rem % 14u)];
            lmax = fmax(lmax, fabs(v));
        }
        vals[s] = v;
    }
    float rmax = tg_reduce_max256(lmax, red, tid, sl, sid);
    float xs = (rmax > 0.0f) ? (rmax * (1.0f / 32.0f)) : 1.0f, inv_xs = 1.0f / xs;
    if (tid == 0) out_xs[tg] = xs;
    device half* row = out_x + ulong(tg) * p.kp;
    for (uint s = 0; s < 3; ++s) {
        uint idx = tid + s * 256u;
        if (idx < p.kp) row[idx] = (idx < 588u) ? half(vals[s] * inv_xs) : half(0.0h);
    }
}

struct NormParams { uint M, D; float eps; uint do_fwht, has_in_scale; };
kernel void k_rmsnorm_2048(device const float* src [[buffer(0)]], device const float* norm_w [[buffer(1)]],
    device const float* in_xs [[buffer(2)]], device const float* in_ws [[buffer(3)]],
    device float* dst_f32 [[buffer(4)]], device half* dst_f16 [[buffer(5)]],
    device float* out_xs [[buffer(6)]], constant NormParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]) {
    if (tg >= p.M) return;
    threadgroup float sh[2048];
    threadgroup float red[8];
    float ixs = (p.has_in_scale != 0u) ? in_xs[tg] : 1.0f, ss = 0.0f;
    device const float* srow = src + ulong(tg) * 2048ul;
    for (uint i = tid; i < 2048u; i += 256u) {
        float v = srow[i];
        if (p.has_in_scale != 0u) v *= (ixs * in_ws[i]);
        sh[i] = v;
        ss += v * v;
    }
    float inv = rsqrt(tg_reduce_sum256(ss, red, tid, sl, sid) * (1.0f / 2048.0f) + p.eps);
    for (uint i = tid; i < 2048u; i += 256u) sh[i] = sh[i] * inv * norm_w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.has_in_scale != 0u || p.do_fwht == 2u) {
        device float* drow = dst_f32 + ulong(tg) * 2048ul;
        for (uint i = tid; i < 2048u; i += 256u) drow[i] = sh[i];
        return;
    }
    if (p.do_fwht == 1u) fwht128_tg(sh + (tid >> 4) * 128u, tid & 15u);
    float lmax = 0.0f;
    for (uint i = tid; i < 2048u; i += 256u) lmax = fmax(lmax, fabs(sh[i]));
    float rmax = tg_reduce_max256(lmax, red, tid, sl, sid);
    float xs = (rmax > 0.0f) ? (rmax * (1.0f / 32.0f)) : 1.0f, inv_xs = 1.0f / xs;
    if (tid == 0) out_xs[tg] = xs;
    device half* hrow = dst_f16 + ulong(tg) * 2048ul;
    for (uint i = tid; i < 2048u; i += 256u) hrow[i] = half(sh[i] * inv_xs);
}

struct PrepParams { uint M, K, do_fwht; };
kernel void k_prep_f16(device const float* src [[buffer(0)]], device half* dst_f16 [[buffer(1)]],
    device float* out_xs [[buffer(2)]], constant PrepParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]) {
    if (tg >= p.M) return;
    threadgroup float sh[2048];
    threadgroup float red[8];
    float regs[32], lmax = 0.0f;
    uint ntiles = (p.K + 2047u) / 2048u;
    device const float* srow = src + ulong(tg) * p.K;
    for (uint t = 0; t < ntiles; ++t) {
        uint base = t * 2048u, rem = min(2048u, p.K - base);
        for (uint i = tid; i < rem; i += 256u) sh[i] = srow[base + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.do_fwht != 0u && ((tid >> 4) * 128u < rem)) fwht128_tg(sh + (tid >> 4) * 128u, tid & 15u);
        for (uint s = 0; s < 8u; ++s) {
            uint i = tid + s * 256u;
            if (i < rem) { regs[t * 8u + s] = sh[i]; lmax = fmax(lmax, fabs(sh[i])); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rmax = tg_reduce_max256(lmax, red, tid, sl, sid);
    float xs = (rmax > 0.0f) ? (rmax * (1.0f / 32.0f)) : 1.0f, inv_xs = 1.0f / xs;
    if (tid == 0) out_xs[tg] = xs;
    device half* drow = dst_f16 + ulong(tg) * p.K;
    for (uint t = 0; t < ntiles; ++t) {
        uint base = t * 2048u, rem = min(2048u, p.K - base);
        for (uint s = 0; s < 8u; ++s) {
            uint i = tid + s * 256u;
            if (i < rem) drow[base + i] = half(regs[t * 8u + s] * inv_xs);
        }
    }
}

kernel void k_qkv_rope_pack(device const float* raw [[buffer(0)]], device const float* in_xs [[buffer(1)]],
    device const float* in_ws [[buffer(2)]], device const float* rope_cos [[buffer(3)]],
    device const float* rope_sin [[buffer(4)]], device half* out_h [[buffer(5)]],
    device float* out_s [[buffer(6)]], constant uint& n [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]) {
    if (tg >= 16u * n || tid >= 64u) return;
    threadgroup float red[2];
    uint h = tg / n, p = tg % n, col0 = h * 128u + 2u * tid;
    float xs = in_xs[p];
    float t0 = raw[ulong(p) * 2048ul + col0] * (xs * in_ws[col0]);
    float t1 = raw[ulong(p) * 2048ul + col0 + 1u] * (xs * in_ws[col0 + 1u]);
    float c = rope_cos[ulong(p) * 64ul + tid], s = rope_sin[ulong(p) * 64ul + tid];
    float e0 = t0 * c - t1 * s, e1 = t0 * s + t1 * c;
    float m = simd_max(fmax(fabs(e0), fabs(e1)));
    if (sl == 0u) red[sid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = fmax(red[0], red[1]);
    float sc = (rmax > 0.0f) ? (rmax * (1.0f / 32.0f)) : 1.0f, inv_sc = 1.0f / sc;
    if (tid == 0u) out_s[ulong(h) * n + p] = sc;
    device half* dst = out_h + (ulong(h) * n + p) * 128ul;
    dst[2u * tid] = half(e0 * inv_sc);
    dst[2u * tid + 1u] = half(e1 * inv_sc);
}

kernel void k_v_col_pack(device const float* v_raw [[buffer(0)]], device const float* in_xs [[buffer(1)]],
    device const float* in_ws [[buffer(2)]], device half* out_vh [[buffer(3)]],
    device float* out_vcs [[buffer(4)]], constant uint& n [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]) {
    if (tg >= 2048u) return;
    threadgroup float red[8];
    uint h = tg >> 7, d = tg & 127u;
    float ws = in_ws[tg], lmax = 0.0f;
    for (uint p = tid; p < n; p += 256u) lmax = fmax(lmax, fabs(v_raw[ulong(p) * 2048ul + tg] * (in_xs[p] * ws)));
    float cmax = tg_reduce_max256(lmax, red, tid, sl, sid);
    float cs = (cmax > 0.0f) ? (cmax * (1.0f / 32.0f)) : 1.0f, inv_cs = 1.0f / cs;
    if (tid == 0u) out_vcs[tg] = cs;
    device half* hbase = out_vh + ulong(h) * n * 128ul + d;
    for (uint p = tid; p < n; p += 256u) {
        hbase[ulong(p) * 128ul] = half(v_raw[ulong(p) * 2048ul + tg] * (in_xs[p] * ws) * inv_cs);
    }
}

struct SoftmaxParams { uint n, n_pad, q0, qc; };
kernel void k_softmax_scale_f16(device const float* S_raw [[buffer(0)]], device const float* q_scale [[buffer(1)]],
    device const float* k_scale [[buffer(2)]], device half* P_f16 [[buffer(3)]],
    device float* p_scale [[buffer(4)]], constant SoftmaxParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]) {
    if (tg >= 16u * p.qc) return;
    threadgroup float red_max[8];
    threadgroup float red_sum[8];
    uint h = tg / p.qc, qi = tg % p.qc, cidx = 0u;
    float qs = q_scale[ulong(h) * p.n + (p.q0 + qi)] * 0.08838834764831845f;
    device const float* ks = k_scale + ulong(h) * p.n;
    device const float* srow = S_raw + (ulong(h) * p.qc + qi) * p.n_pad;
    device half* prow = P_f16 + (ulong(h) * p.qc + qi) * p.n_pad;
    float s_cache[64], lmax = -INFINITY;
    bool use_cache = (p.n <= 16384u);
    for (uint j = tid; j < p.n; j += 256u, ++cidx) {
        float sv = srow[j] * (qs * ks[j]);
        if (use_cache) s_cache[cidx] = sv;
        lmax = fmax(lmax, sv);
    }
    float sm = simd_max(lmax);
    if (sl == 0u) red_max[sid] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = simd_max((tid < 8u) ? red_max[tid] : -INFINITY);
    if (tid == 0u) red_max[0] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red_max[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lsum = 0.0f;
    cidx = 0u;
    for (uint j = tid; j < p.n; j += 256u, ++cidx) {
        float sv = use_cache ? s_cache[cidx] : (srow[j] * (qs * ks[j]));
        float e = exp(sv - mx);
        lsum += e;
        prow[j] = half(32.0f * e);
    }
    float tot = tg_reduce_sum256(lsum, red_sum, tid, sl, sid);
    if (tid == 0u) p_scale[ulong(h) * p.qc + qi] = (tot > 0.0f) ? (1.0f / (32.0f * tot)) : 0.0f;
}

struct ScatterParams { uint q0, qc; };
kernel void k_attn_out_scatter(device const float* Oh_raw [[buffer(0)]], device const float* p_scale [[buffer(1)]],
    device const float* v_vcs [[buffer(2)]], device float* ao [[buffer(3)]],
    constant ScatterParams& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.qc * 2048u) return;
    uint qi = gid >> 11, col = gid & 2047u, h = col >> 7, d = col & 127u;
    ao[ulong(p.q0 + qi) * 2048ul + col] = Oh_raw[(ulong(h) * p.qc + qi) * 128ul + d] * (p_scale[ulong(h) * p.qc + qi] * v_vcs[col]);
}

struct ResAddParams { uint M, D; };
kernel void k_res_add_unscale(device float* dst [[buffer(0)]], device const float* raw [[buffer(1)]],
    device const float* in_xs [[buffer(2)]], device const float* in_ws [[buffer(3)]],
    constant ResAddParams& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.M * p.D) return;
    dst[gid] += raw[gid] * (in_xs[gid / p.D] * in_ws[gid % p.D]);
}

struct SwigluParams { uint M, do_fwht; };
kernel void k_swiglu_fwht_6144(device const float* a_raw [[buffer(0)]], device const float* b_raw [[buffer(1)]],
    device const float* in_xs [[buffer(2)]], device const float* w1_ws [[buffer(3)]],
    device const float* w3_ws [[buffer(4)]], device half* dst_f16 [[buffer(5)]],
    device float* out_xs [[buffer(6)]], constant SwigluParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]) {
    if (tg >= p.M) return;
    threadgroup float sh[2048];
    threadgroup float red[8];
    float regs[24], ixs = in_xs[tg], lmax = 0.0f;
    device const float* arow = a_raw + ulong(tg) * 6144ul;
    device const float* brow = b_raw + ulong(tg) * 6144ul;
    for (uint t = 0; t < 3u; ++t) {
        uint base = t * 2048u;
        for (uint s = 0; s < 8u; ++s) {
            uint i = tid + s * 256u, col = base + i;
            float x1 = arow[col] * (ixs * w1_ws[col]), x3 = brow[col] * (ixs * w3_ws[col]);
            sh[i] = (x1 / (1.0f + exp(-x1))) * x3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.do_fwht != 0u) fwht128_tg(sh + (tid >> 4) * 128u, tid & 15u);
        for (uint s = 0; s < 8u; ++s) {
            float v = sh[tid + s * 256u];
            regs[t * 8u + s] = v;
            lmax = fmax(lmax, fabs(v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rmax = tg_reduce_max256(lmax, red, tid, sl, sid);
    float xs = (rmax > 0.0f) ? (rmax * (1.0f / 32.0f)) : 1.0f, inv_xs = 1.0f / xs;
    if (tid == 0u) out_xs[tg] = xs;
    device half* drow = dst_f16 + ulong(tg) * 6144ul;
    for (uint t = 0; t < 3u; ++t)
        for (uint s = 0; s < 8u; ++s) drow[t * 2048u + tid + s * 256u] = half(regs[t * 8u + s] * inv_xs);
}

struct UnfoldParams { uint wp, gw, nt; };
kernel void k_unfold_2x2_f16(device const float* xn [[buffer(0)]], device half* dst_f16 [[buffer(1)]],
    device float* out_xs [[buffer(2)]], constant UnfoldParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]) {
    if (tg >= p.nt) return;
    threadgroup float red[8];
    uint i = tg / p.gw, j = tg % p.gw;
    float regs[32], lmax = 0.0f;
    for (uint s = 0; s < 32u; ++s) {
        uint idx = tid + s * 256u, c = idx >> 2, ky = (idx >> 1) & 1u, kx = idx & 1u;
        float v = xn[ulong((2u * i + ky) * p.wp + (2u * j + kx)) * 2048ul + c];
        regs[s] = v;
        lmax = fmax(lmax, fabs(v));
    }
    float rmax = tg_reduce_max256(lmax, red, tid, sl, sid);
    float xs = (rmax > 0.0f) ? (rmax * (1.0f / 32.0f)) : 1.0f, inv_xs = 1.0f / xs;
    if (tid == 0u) out_xs[tg] = xs;
    device half* drow = dst_f16 + ulong(tg) * 8192ul;
    for (uint s = 0; s < 32u; ++s) drow[tid + s * 256u] = half(regs[s] * inv_xs);
}

struct PostGemmParams { uint M, K, apply_gelu; };
kernel void k_unscale_act_f16(device const float* raw [[buffer(0)]], device const float* in_xs [[buffer(1)]],
    device const float* in_ws [[buffer(2)]], device half* dst_f16 [[buffer(3)]],
    device float* out_xs [[buffer(4)]], constant PostGemmParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]) {
    if (tg >= p.M) return;
    threadgroup float red[8];
    float regs[16], ixs = in_xs[tg], lmax = 0.0f;
    device const float* srow = raw + ulong(tg) * p.K;
    for (uint s = 0; s < 16u; ++s) {
        uint col = tid + s * 256u;
        if (col < p.K) {
            float x = srow[col] * (ixs * in_ws[col]);
            if (p.apply_gelu != 0u) x = 0.5f * x * (1.0f + safe_tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
            regs[s] = x;
            lmax = fmax(lmax, fabs(x));
        }
    }
    float rmax = tg_reduce_max256(lmax, red, tid, sl, sid);
    float xs = (rmax > 0.0f) ? (rmax * (1.0f / 32.0f)) : 1.0f, inv_xs = 1.0f / xs;
    if (tid == 0u) out_xs[tg] = xs;
    device half* drow = dst_f16 + ulong(tg) * p.K;
    for (uint s = 0; s < 16u; ++s) {
        uint col = tid + s * 256u;
        if (col < p.K) drow[col] = half(regs[s] * inv_xs);
    }
}

struct OutBf16Params { uint M, D; };
kernel void k_unscale_to_bf16(device const float* raw [[buffer(0)]], device const float* in_xs [[buffer(1)]],
    device const float* in_ws [[buffer(2)]], device ushort* out_bf16 [[buffer(3)]],
    constant OutBf16Params& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.M * p.D) return;
    out_bf16[gid] = f32_to_bf16_rne(raw[gid] * (in_xs[gid / p.D] * in_ws[gid % p.D]));
}
)MSL";

struct PatchParams { uint32_t h, w, wp, n, kp; };
struct NormParams { uint32_t M, D; float eps; uint32_t do_fwht, has_in_scale; };
struct PrepParams { uint32_t M, K, do_fwht; };
struct SoftmaxParams { uint32_t n, n_pad, q0, qc; };
struct ScatterParams { uint32_t q0, qc; };
struct ResAddParams { uint32_t M, D; };
struct SwigluParams { uint32_t M, do_fwht; };
struct UnfoldParams { uint32_t wp, gw, nt; };
struct PostGemmParams { uint32_t M, K, apply_gelu; };
struct OutBf16Params { uint32_t M, D; };

struct GpuMat {
    int N = 0, K = 0, Kp = 0;
    bool fwht = false;
    id<MTLBuffer> w_f16 = nil, w_scale = nil;
    size_t bytes() const { return (w_f16 ? [w_f16 length] : 0) + (w_scale ? [w_scale length] : 0); }
};

struct GpuLayer {
    id<MTLBuffer> attn_norm = nil, ffn_norm = nil;
    GpuMat wq, wk, wv, wo, w1, w2, w3;
};

static const ncx::Tensor* need_tensor(const ncx::Pack& pk, const std::string& name, int code, std::string& err) {
    const ncx::Tensor* t = pk.find(name);
    if (!t) { if (err.empty()) err = "vision pack: missing tensor " + name; return nullptr; }
    if (code >= 0 && t->code != code) { if (err.empty()) err = "vision pack: " + name + " has format " + t->fmt; return nullptr; }
    return t;
}

static inline MPSMatrix* mps_mat(id<MTLBuffer> buf, size_t off, int rows, int cols, size_t row_bytes, MPSDataType dt) {
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:row_bytes dataType:dt];
    return [[MPSMatrix alloc] initWithBuffer:buf offset:off descriptor:d];
}

}  // namespace

struct MetalVisionImpl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLComputePipelineState> pso_patch = nil, pso_rmsnorm = nil, pso_prep = nil, pso_qkv_rope = nil;
    id<MTLComputePipelineState> pso_v_pack = nil, pso_softmax = nil, pso_scatter = nil, pso_res_add = nil;
    id<MTLComputePipelineState> pso_swiglu = nil, pso_unfold = nil, pso_post_gemm = nil, pso_out_bf16 = nil;

    GpuMat patch, merger, w_in, w_out;
    id<MTLBuffer> ln_pre = nil, pre_mm = nil;
    std::vector<GpuLayer> layers;
    size_t total_weight_bytes = 0;
    bool auto_release_scratch = false;

    int rope_hp = 0, rope_wp = 0;
    id<MTLBuffer> b_chw = nil, b_hid = nil, b_big0 = nil, b_big1 = nil, b_x16 = nil, b_xs = nil;
    id<MTLBuffer> b_qh = nil, b_kh = nil, b_vh = nil, b_qs = nil, b_ks = nil, b_vcs = nil;
    id<MTLBuffer> b_ps = nil, b_oh = nil, b_rc = nil, b_rs = nil, b_out = nil;

    id<MTLBuffer> ensure_buf(id<MTLBuffer> __strong& b, size_t need_bytes) {
        need_bytes = std::max<size_t>(256u, align256(need_bytes));
        if (!b || [b length] < need_bytes) b = [dev newBufferWithLength:need_bytes options:MTLResourceStorageModeShared];
        return b;
    }
    void free_scratch() {
        b_chw = b_hid = b_big0 = b_big1 = b_x16 = b_xs = b_qh = b_kh = b_vh = nil;
        b_qs = b_ks = b_vcs = b_ps = b_oh = b_rc = b_rs = b_out = nil;
        rope_hp = rope_wp = 0;
    }
    size_t held_scratch_bytes() const {
        size_t s = 0;
        for (id<MTLBuffer> b : {b_chw, b_hid, b_big0, b_big1, b_x16, b_xs, b_qh, b_kh, b_vh, b_qs, b_ks, b_vcs, b_ps, b_oh, b_rc, b_rs, b_out})
            if (b) s += [b length];
        return s;
    }
};

MetalVision::MetalVision() : impl_(new MetalVisionImpl()) {}
MetalVision::~MetalVision() = default;
void MetalVision::release_scratch() { impl_->free_scratch(); }
size_t MetalVision::weight_bytes() const { return impl_->total_weight_bytes; }
size_t MetalVision::scratch_bytes() const { return impl_->held_scratch_bytes(); }

bool MetalVision::load(void* mtl_device, const ncx::Pack& pk, std::string& err) {
    @autoreleasepool {
        err.clear();
        *impl_ = MetalVisionImpl{};
        struct LoadGuard {
            MetalVisionImpl* impl;
            bool ok = false;
            ~LoadGuard() {
                if (!ok) *impl = MetalVisionImpl{};
            }
        } load_guard{impl_.get()};

        impl_->dev = mtl_device ? (__bridge id<MTLDevice>)mtl_device : MTLCreateSystemDefaultDevice();
        if (!impl_->dev) { err = "Metal device unavailable"; return false; }
        impl_->queue = [impl_->dev newCommandQueue];
        if (!impl_->queue) { err = "failed to create Metal command queue for vision"; return false; }
        impl_->auto_release_scratch = ([NSProcessInfo processInfo].physicalMemory < (64ull << 30));

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError* ns_err = nil;
        impl_->lib = [impl_->dev newLibraryWithSource:kVisionMetalSource options:opts error:&ns_err];
        if (!impl_->lib) {
            err = std::string("Metal vision shader compile failed: ") + (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown");
            return false;
        }
        auto make_pso = [&](NSString* name, id<MTLComputePipelineState> __strong& pso) -> bool {
            id<MTLFunction> fn = [impl_->lib newFunctionWithName:name];
            if (!fn) { err = std::string("missing Metal vision kernel ") + [name UTF8String]; return false; }
            NSError* e = nil;
            pso = [impl_->dev newComputePipelineStateWithFunction:fn error:&e];
            if (!pso) { err = std::string("PSO failed for ") + [name UTF8String]; return false; }
            return true;
        };
        if (!make_pso(@"k_patch_extract_f16", impl_->pso_patch) || !make_pso(@"k_rmsnorm_2048", impl_->pso_rmsnorm) ||
            !make_pso(@"k_prep_f16", impl_->pso_prep) || !make_pso(@"k_qkv_rope_pack", impl_->pso_qkv_rope) ||
            !make_pso(@"k_v_col_pack", impl_->pso_v_pack) || !make_pso(@"k_softmax_scale_f16", impl_->pso_softmax) ||
            !make_pso(@"k_attn_out_scatter", impl_->pso_scatter) || !make_pso(@"k_res_add_unscale", impl_->pso_res_add) ||
            !make_pso(@"k_swiglu_fwht_6144", impl_->pso_swiglu) || !make_pso(@"k_unfold_2x2_f16", impl_->pso_unfold) ||
            !make_pso(@"k_unscale_act_f16", impl_->pso_post_gemm) || !make_pso(@"k_unscale_to_bf16", impl_->pso_out_bf16))
            return false;

        auto load_f32_vec = [&](const std::string& name, id<MTLBuffer> __strong& buf) {
            if (const ncx::Tensor* t = need_tensor(pk, name, ncx::C_F32, err)) {
                buf = [impl_->dev newBufferWithBytes:pk.ptr(*t) length:size_t(t->numel()) * sizeof(float) options:MTLResourceStorageModeShared];
                if (!buf && err.empty()) err = "Metal allocation failed for " + name;
            }
        };
        struct MatJob { const ncx::Tensor* t; GpuMat* m; int N, K, Kp; };
        std::vector<MatJob> jobs;
        auto queue_mat = [&](const std::string& name, GpuMat& m) {
            const ncx::Tensor* t = need_tensor(pk, name, -1, err);
            if (!t) return;
            if (t->code != ncx::C_S8_K && t->code != ncx::C_BF16) { if (err.empty()) err = "unsupported format " + t->fmt; return; }
            int N = int(t->shape[0]), K = int(t->numel() / N), Kp = (K + 15) / 16 * 16;
            if (N % 16 != 0 || (t->code == ncx::C_S8_K && K % 256 != 0)) { if (err.empty()) err = "unexpected shape on " + name; return; }
            m.N = N; m.K = K; m.Kp = Kp; m.fwht = t->fwht;
            m.w_f16 = [impl_->dev newBufferWithLength:size_t(N) * Kp * sizeof(__fp16) options:MTLResourceStorageModeShared];
            m.w_scale = [impl_->dev newBufferWithLength:size_t(N) * sizeof(float) options:MTLResourceStorageModeShared];
            if ((!m.w_f16 || !m.w_scale) && err.empty()) err = "Metal buffer allocation failed for " + name;
            jobs.push_back({t, &m, N, K, Kp});
        };

        queue_mat("vision_encoder.patch_conv.weight", impl_->patch);
        load_f32_vec("vision_encoder.ln_pre.weight", impl_->ln_pre);
        impl_->layers.resize(30);
        for (int l = 0; l < 30; ++l) {
            std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            GpuLayer& L = impl_->layers[size_t(l)];
            load_f32_vec(p + "attention_norm.weight", L.attn_norm);
            load_f32_vec(p + "ffn_norm.weight", L.ffn_norm);
            queue_mat(p + "attention.wq.weight", L.wq); queue_mat(p + "attention.wk.weight", L.wk);
            queue_mat(p + "attention.wv.weight", L.wv); queue_mat(p + "attention.wo.weight", L.wo);
            queue_mat(p + "feed_forward.w1.weight", L.w1); queue_mat(p + "feed_forward.w2.weight", L.w2);
            queue_mat(p + "feed_forward.w3.weight", L.w3);
        }
        load_f32_vec("pre_mm_projector_norm.weight", impl_->pre_mm);
        queue_mat("patch_merger.merging_layer.weight", impl_->merger);
        queue_mat("vision_language_adapter.w_in.weight", impl_->w_in);
        queue_mat("vision_language_adapter.w_out.weight", impl_->w_out);
        if (!err.empty()) return false;

        const MatJob* jobs_ptr = jobs.data();
        const ncx::Pack* pk_ptr = &pk;
        dispatch_apply(jobs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
            const MatJob& j = jobs_ptr[idx];
            const uint8_t* src = pk_ptr->ptr(*j.t);
            __fp16* dst = static_cast<__fp16*>([j.m->w_f16 contents]);
            float* scales = static_cast<float*>([j.m->w_scale contents]);
            std::vector<float> row_tmp(size_t(j.Kp), 0.0f);
            for (int r = 0; r < j.N; ++r) {
                float rmax = 0.0f;
                if (j.t->code == ncx::C_S8_K) {
                    int spr = j.K / 256;
                    for (int b = 0; b < spr; ++b) {
                        const uint8_t* sb = src + (size_t(r) * spr + b) * 262u;
                        float D = fp16_bits_to_f32(uint16_t(sb[0] | (uint16_t(sb[1]) << 8)));
                        for (int g = 0; g < 4; ++g) {
                            float sc = D * (float(sb[2 + g]) * (1.0f / 255.0f));
                            const uint8_t* qs = sb + 6 + g * 64;
                            float* rt = row_tmp.data() + b * 256 + g * 64;
                            for (int k = 0; k < 64; ++k) { float v = float(int8_t(qs[k])) * sc; rt[k] = v; rmax = std::max(rmax, std::fabs(v)); }
                        }
                    }
                } else {
                    const uint16_t* srow = reinterpret_cast<const uint16_t*>(src) + size_t(r) * j.K;
                    for (int k = 0; k < j.K; ++k) { float v = bf16_to_f32(srow[k]); row_tmp[size_t(k)] = v; rmax = std::max(rmax, std::fabs(v)); }
                }
                float ws = (rmax > 0.0f) ? (rmax * (1.0f / 32.0f)) : 1.0f, inv_ws = 1.0f / ws;
                scales[r] = ws;
                __fp16* drow = dst + size_t(r) * j.Kp;
                for (int k = 0; k < j.K; ++k) drow[k] = __fp16(row_tmp[size_t(k)] * inv_ws);
                for (int k = j.K; k < j.Kp; ++k) drow[k] = __fp16(0.0f);
            }
        });

        size_t wb = impl_->patch.bytes() + impl_->merger.bytes() + impl_->w_in.bytes() + impl_->w_out.bytes();
        if (impl_->ln_pre) wb += [impl_->ln_pre length];
        if (impl_->pre_mm) wb += [impl_->pre_mm length];
        for (const auto& L : impl_->layers) {
            wb += L.wq.bytes() + L.wk.bytes() + L.wv.bytes() + L.wo.bytes() + L.w1.bytes() + L.w2.bytes() + L.w3.bytes();
            if (L.attn_norm) wb += [L.attn_norm length];
            if (L.ffn_norm) wb += [L.ffn_norm length];
        }
        impl_->total_weight_bytes = wb;
        load_guard.ok = true;
        return true;
    }
}

bool MetalVision::encode(const float* chw, int h, int w, std::vector<uint16_t>& out_bf16, double ms[4],
                         std::string& err, const std::function<bool()>& cancel_fn) {
    @autoreleasepool {
        err.clear();
        struct ScratchGuard {
            MetalVisionImpl* impl;
            bool release;
            ~ScratchGuard() {
                if (release) impl->free_scratch();
            }
        } scratch_guard{impl_.get(), !keep_scratch || impl_->auto_release_scratch};

        if (h <= 0 || w <= 0 || (h % 28) != 0 || (w % 28) != 0) { err = "image size must be a positive multiple of 28"; return false; }
        if (!impl_->dev || !impl_->queue) { err = "MetalVision is not loaded"; return false; }
        if (!chw) { err = "MetalVision input buffer is null"; return false; }
        if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }

        const double t0 = now_ms();
        const int hp = h / 14, wp = w / 14, n = hp * wp, gh = hp / 2, gw = wp / 2, nt = gh * gw;
        const int D = 2048, FF = 6144, n_pad = (n + 127) / 128 * 128;
        const int QB = std::min(n, impl_->auto_release_scratch ? 512 : 2304);

        const size_t chw_bytes = size_t(3) * h * w * sizeof(float), q_bytes = align256(size_t(n) * D * sizeof(float));
        const size_t s_bytes = 16ull * QB * n_pad * sizeof(float), p_bytes = align256(16ull * QB * n_pad * sizeof(__fp16));
        const size_t ff_bytes = size_t(n) * FF * sizeof(float);

        id<MTLBuffer> b_chw = impl_->ensure_buf(impl_->b_chw, chw_bytes);
        id<MTLBuffer> b_hid = impl_->ensure_buf(impl_->b_hid, size_t(n) * D * sizeof(float));
        id<MTLBuffer> b_big0 = impl_->ensure_buf(impl_->b_big0, std::max<size_t>({ff_bytes, s_bytes, size_t(2) * q_bytes}));
        id<MTLBuffer> b_big1 = impl_->ensure_buf(impl_->b_big1, std::max<size_t>({ff_bytes, p_bytes + q_bytes, size_t(nt) * 3072u * sizeof(float)}));
        id<MTLBuffer> b_x16 = impl_->ensure_buf(impl_->b_x16, std::max(size_t(n) * FF, size_t(nt) * 8192u) * sizeof(__fp16));
        id<MTLBuffer> b_xs = impl_->ensure_buf(impl_->b_xs, size_t(n) * sizeof(float));
        id<MTLBuffer> b_qh = impl_->ensure_buf(impl_->b_qh, 16ull * n * 128u * sizeof(__fp16));
        id<MTLBuffer> b_kh = impl_->ensure_buf(impl_->b_kh, 16ull * n * 128u * sizeof(__fp16));
        id<MTLBuffer> b_vh = impl_->ensure_buf(impl_->b_vh, 16ull * n * 128u * sizeof(__fp16));
        id<MTLBuffer> b_qs = impl_->ensure_buf(impl_->b_qs, 16ull * n * sizeof(float));
        id<MTLBuffer> b_ks = impl_->ensure_buf(impl_->b_ks, 16ull * n * sizeof(float));
        id<MTLBuffer> b_vcs = impl_->ensure_buf(impl_->b_vcs, 2048u * sizeof(float));
        id<MTLBuffer> b_ps = impl_->ensure_buf(impl_->b_ps, 16ull * QB * sizeof(float));
        id<MTLBuffer> b_oh = impl_->ensure_buf(impl_->b_oh, 16ull * QB * 128u * sizeof(float));
        id<MTLBuffer> b_out = impl_->ensure_buf(impl_->b_out, size_t(nt) * 3072u * sizeof(uint16_t));
        if (!b_chw || !b_hid || !b_big0 || !b_big1 || !b_x16 || !b_xs || !b_qh || !b_kh || !b_vh ||
            !b_qs || !b_ks || !b_vcs || !b_ps || !b_oh || !b_out) {
            err = "MetalVision scratch allocation failed";
            return false;
        }
        std::memcpy([b_chw contents], chw, chw_bytes);

        if (impl_->rope_hp != hp || impl_->rope_wp != wp || !impl_->b_rc || !impl_->b_rs) {
            id<MTLBuffer> b_rc = impl_->ensure_buf(impl_->b_rc, size_t(n) * 64u * sizeof(float));
            id<MTLBuffer> b_rs = impl_->ensure_buf(impl_->b_rs, size_t(n) * 64u * sizeof(float));
            if (!b_rc || !b_rs) {
                impl_->rope_hp = impl_->rope_wp = 0;
                err = "MetalVision scratch allocation failed";
                return false;
            }
            float *rc = static_cast<float*>([b_rc contents]), *rs = static_cast<float*>([b_rs contents]), fr[64];
            for (int j = 0; j < 64; ++j) fr[j] = 1.0f / std::pow(10000.0f, float(2 * j) / 128.0f);
            for (int p = 0; p < n; ++p) {
                float gy = float(p / wp), gx = float(p % wp);
                for (int i = 0; i < 64; ++i) {
                    float ang = (i < 32) ? (gy * fr[2 * i]) : (gx * fr[2 * (i - 32) + 1]);
                    rc[size_t(p) * 64u + i] = std::cos(ang);
                    rs[size_t(p) * 64u + i] = std::sin(ang);
                }
            }
            impl_->rope_hp = hp; impl_->rope_wp = wp;
        }

        auto make_mm = [&](bool tl, bool tr, int M, int N, int K) -> MPSMatrixMultiplication* {
            return [[MPSMatrixMultiplication alloc] initWithDevice:impl_->dev transposeLeft:tl transposeRight:tr
                                                        resultRows:M resultColumns:N interiorColumns:K alpha:1.0 beta:0.0];
        };
        auto encode_gemm = [&](id<MTLCommandBuffer> cb, MPSMatrixMultiplication* mm, id<MTLBuffer> xb, size_t xo,
                               const GpuMat& W, id<MTLBuffer> yb, size_t yo, int M) {
            [mm encodeToCommandBuffer:cb
                           leftMatrix:mps_mat(xb, xo, M, W.Kp, size_t(W.Kp) * sizeof(__fp16), MPSDataTypeFloat16)
                          rightMatrix:mps_mat(W.w_f16, 0, W.N, W.Kp, size_t(W.Kp) * sizeof(__fp16), MPSDataTypeFloat16)
                         resultMatrix:mps_mat(yb, yo, M, W.N, size_t(W.N) * sizeof(float), MPSDataTypeFloat32)];
        };

        MPSMatrixMultiplication* mm_patch = make_mm(NO, YES, n, D, impl_->patch.Kp);
        MPSMatrixMultiplication* mm_2048_2048 = make_mm(NO, YES, n, D, D);
        MPSMatrixMultiplication* mm_2048_6144 = make_mm(NO, YES, n, FF, D);
        MPSMatrixMultiplication* mm_6144_2048 = make_mm(NO, YES, n, D, FF);
        MPSMatrixMultiplication* mm_qk_full = make_mm(NO, YES, QB, n, 128);
        MPSMatrixMultiplication* mm_pv_full = make_mm(NO, NO, QB, 128, n);
        const int tail_qc = n % QB;
        MPSMatrixMultiplication* mm_qk_tail = (tail_qc > 0) ? make_mm(NO, YES, tail_qc, n, 128) : nil;
        MPSMatrixMultiplication* mm_pv_tail = (tail_qc > 0) ? make_mm(NO, NO, tail_qc, 128, n) : nil;

        {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            if (!cb) { err = "MetalVision stage 0 command buffer creation failed"; return false; }
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                PatchParams pp{uint32_t(h), uint32_t(w), uint32_t(wp), uint32_t(n), uint32_t(impl_->patch.Kp)};
                [enc setComputePipelineState:impl_->pso_patch];
                [enc setBuffer:b_chw offset:0 atIndex:0]; [enc setBuffer:b_x16 offset:0 atIndex:1];
                [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            encode_gemm(cb, mm_patch, b_x16, 0, impl_->patch, b_big0, 0, n);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                NormParams np{uint32_t(n), uint32_t(D), 1e-5f, 0u, 1u};
                [enc setComputePipelineState:impl_->pso_rmsnorm];
                [enc setBuffer:b_big0 offset:0 atIndex:0]; [enc setBuffer:impl_->ln_pre offset:0 atIndex:1];
                [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBuffer:impl_->patch.w_scale offset:0 atIndex:3];
                [enc setBuffer:b_hid offset:0 atIndex:4]; [enc setBuffer:b_x16 offset:0 atIndex:5];
                [enc setBuffer:b_xs offset:0 atIndex:6]; [enc setBytes:&np length:sizeof(np) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { err = "MetalVision stage 0 error"; return false; }
        }
        const double t1 = now_ms();

        for (int l0 = 0; l0 < 30; l0 += 5) {
            if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                if (!cb) { err = "MetalVision transformer command buffer creation failed"; return false; }
                for (int l = l0; l < l0 + 5; ++l) {
                    const GpuLayer& L = impl_->layers[size_t(l)];
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        NormParams np{uint32_t(n), uint32_t(D), 1e-5f, L.wq.fwht ? 1u : 0u, 0u};
                        [enc setComputePipelineState:impl_->pso_rmsnorm];
                        [enc setBuffer:b_hid offset:0 atIndex:0]; [enc setBuffer:L.attn_norm offset:0 atIndex:1];
                        [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBuffer:b_xs offset:0 atIndex:3];
                        [enc setBuffer:b_hid offset:0 atIndex:4]; [enc setBuffer:b_x16 offset:0 atIndex:5];
                        [enc setBuffer:b_xs offset:0 atIndex:6]; [enc setBytes:&np length:sizeof(np) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    encode_gemm(cb, mm_2048_2048, b_x16, 0, L.wq, b_big0, 0, n);
                    encode_gemm(cb, mm_2048_2048, b_x16, 0, L.wk, b_big0, q_bytes, n);
                    encode_gemm(cb, mm_2048_2048, b_x16, 0, L.wv, b_big1, 0, n);
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        uint32_t un = uint32_t(n);
                        [enc setComputePipelineState:impl_->pso_qkv_rope];
                        [enc setBuffer:b_big0 offset:0 atIndex:0]; [enc setBuffer:b_xs offset:0 atIndex:1];
                        [enc setBuffer:L.wq.w_scale offset:0 atIndex:2]; [enc setBuffer:impl_->b_rc offset:0 atIndex:3];
                        [enc setBuffer:impl_->b_rs offset:0 atIndex:4]; [enc setBuffer:b_qh offset:0 atIndex:5];
                        [enc setBuffer:b_qs offset:0 atIndex:6]; [enc setBytes:&un length:sizeof(un) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(16u * un, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setBuffer:b_big0 offset:q_bytes atIndex:0]; [enc setBuffer:L.wk.w_scale offset:0 atIndex:2];
                        [enc setBuffer:b_kh offset:0 atIndex:5]; [enc setBuffer:b_ks offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(16u * un, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setComputePipelineState:impl_->pso_v_pack];
                        [enc setBuffer:b_big1 offset:0 atIndex:0]; [enc setBuffer:b_xs offset:0 atIndex:1];
                        [enc setBuffer:L.wv.w_scale offset:0 atIndex:2]; [enc setBuffer:b_vh offset:0 atIndex:3];
                        [enc setBuffer:b_vcs offset:0 atIndex:4]; [enc setBytes:&un length:sizeof(un) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }

                    const size_t ao_off = p_bytes;
                    for (int q0 = 0; q0 < n; q0 += QB) {
                        const int qc = std::min(QB, n - q0);
                        MPSMatrixMultiplication* mm_qk = (qc == QB) ? mm_qk_full : mm_qk_tail;
                        MPSMatrixMultiplication* mm_pv = (qc == QB) ? mm_pv_full : mm_pv_tail;
                        for (int hh = 0; hh < 16; ++hh) {
                            [mm_qk encodeToCommandBuffer:cb
                                              leftMatrix:mps_mat(b_qh, (size_t(hh) * n + q0) * 128u * sizeof(__fp16), qc, 128, 128 * sizeof(__fp16), MPSDataTypeFloat16)
                                             rightMatrix:mps_mat(b_kh, size_t(hh) * n * 128u * sizeof(__fp16), n, 128, 128 * sizeof(__fp16), MPSDataTypeFloat16)
                                            resultMatrix:mps_mat(b_big0, size_t(hh) * qc * n_pad * sizeof(float), qc, n, size_t(n_pad) * sizeof(float), MPSDataTypeFloat32)];
                        }
                        {
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            SoftmaxParams sp{uint32_t(n), uint32_t(n_pad), uint32_t(q0), uint32_t(qc)};
                            [enc setComputePipelineState:impl_->pso_softmax];
                            [enc setBuffer:b_big0 offset:0 atIndex:0]; [enc setBuffer:b_qs offset:0 atIndex:1];
                            [enc setBuffer:b_ks offset:0 atIndex:2]; [enc setBuffer:b_big1 offset:0 atIndex:3];
                            [enc setBuffer:b_ps offset:0 atIndex:4]; [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(16u * uint32_t(qc), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding];
                        }
                        for (int hh = 0; hh < 16; ++hh) {
                            [mm_pv encodeToCommandBuffer:cb
                                              leftMatrix:mps_mat(b_big1, size_t(hh) * qc * n_pad * sizeof(__fp16), qc, n, size_t(n_pad) * sizeof(__fp16), MPSDataTypeFloat16)
                                             rightMatrix:mps_mat(b_vh, size_t(hh) * n * 128u * sizeof(__fp16), n, 128, 128 * sizeof(__fp16), MPSDataTypeFloat16)
                                            resultMatrix:mps_mat(b_oh, size_t(hh) * qc * 128u * sizeof(float), qc, 128, 128 * sizeof(float), MPSDataTypeFloat32)];
                        }
                        {
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            ScatterParams scp{uint32_t(q0), uint32_t(qc)};
                            uint32_t tot = uint32_t(qc) * 2048u;
                            [enc setComputePipelineState:impl_->pso_scatter];
                            [enc setBuffer:b_oh offset:0 atIndex:0]; [enc setBuffer:b_ps offset:0 atIndex:1];
                            [enc setBuffer:b_vcs offset:0 atIndex:2]; [enc setBuffer:b_big1 offset:ao_off atIndex:3];
                            [enc setBytes:&scp length:sizeof(scp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding];
                        }
                    }

                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        PrepParams prp{uint32_t(n), uint32_t(D), L.wo.fwht ? 1u : 0u};
                        [enc setComputePipelineState:impl_->pso_prep];
                        [enc setBuffer:b_big1 offset:ao_off atIndex:0]; [enc setBuffer:b_x16 offset:0 atIndex:1];
                        [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBytes:&prp length:sizeof(prp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    encode_gemm(cb, mm_2048_2048, b_x16, 0, L.wo, b_big0, 0, n);
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        ResAddParams rap{uint32_t(n), uint32_t(D)};
                        uint32_t tot = uint32_t(n) * uint32_t(D);
                        [enc setComputePipelineState:impl_->pso_res_add];
                        [enc setBuffer:b_hid offset:0 atIndex:0]; [enc setBuffer:b_big0 offset:0 atIndex:1];
                        [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBuffer:L.wo.w_scale offset:0 atIndex:3];
                        [enc setBytes:&rap length:sizeof(rap) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        NormParams np{uint32_t(n), uint32_t(D), 1e-5f, L.w1.fwht ? 1u : 0u, 0u};
                        [enc setComputePipelineState:impl_->pso_rmsnorm];
                        [enc setBuffer:b_hid offset:0 atIndex:0]; [enc setBuffer:L.ffn_norm offset:0 atIndex:1];
                        [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBuffer:b_xs offset:0 atIndex:3];
                        [enc setBuffer:b_hid offset:0 atIndex:4]; [enc setBuffer:b_x16 offset:0 atIndex:5];
                        [enc setBuffer:b_xs offset:0 atIndex:6]; [enc setBytes:&np length:sizeof(np) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    encode_gemm(cb, mm_2048_6144, b_x16, 0, L.w1, b_big0, 0, n);
                    encode_gemm(cb, mm_2048_6144, b_x16, 0, L.w3, b_big1, 0, n);
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        SwigluParams swp{uint32_t(n), L.w2.fwht ? 1u : 0u};
                        [enc setComputePipelineState:impl_->pso_swiglu];
                        [enc setBuffer:b_big0 offset:0 atIndex:0]; [enc setBuffer:b_big1 offset:0 atIndex:1];
                        [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBuffer:L.w1.w_scale offset:0 atIndex:3];
                        [enc setBuffer:L.w3.w_scale offset:0 atIndex:4]; [enc setBuffer:b_x16 offset:0 atIndex:5];
                        [enc setBuffer:b_xs offset:0 atIndex:6]; [enc setBytes:&swp length:sizeof(swp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                    encode_gemm(cb, mm_6144_2048, b_x16, 0, L.w2, b_big0, 0, n);
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        ResAddParams rap{uint32_t(n), uint32_t(D)};
                        uint32_t tot = uint32_t(n) * uint32_t(D);
                        [enc setComputePipelineState:impl_->pso_res_add];
                        [enc setBuffer:b_hid offset:0 atIndex:0]; [enc setBuffer:b_big0 offset:0 atIndex:1];
                        [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBuffer:L.w2.w_scale offset:0 atIndex:3];
                        [enc setBytes:&rap length:sizeof(rap) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }
                }
                [cb commit]; [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { err = "MetalVision transformer layer error"; return false; }
            }
        }
        const double t2 = now_ms();
        if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }

        {
            MPSMatrixMultiplication* mm_merger = make_mm(NO, YES, nt, D, impl_->merger.Kp);
            MPSMatrixMultiplication* mm_win = make_mm(NO, YES, nt, 3072, D);
            MPSMatrixMultiplication* mm_wout = make_mm(NO, YES, nt, 3072, 3072);
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            if (!cb) { err = "MetalVision stage 2 command buffer creation failed"; return false; }
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                NormParams np{uint32_t(n), uint32_t(D), 1e-5f, 2u, 0u};
                [enc setComputePipelineState:impl_->pso_rmsnorm];
                [enc setBuffer:b_hid offset:0 atIndex:0]; [enc setBuffer:impl_->pre_mm offset:0 atIndex:1];
                [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBuffer:b_xs offset:0 atIndex:3];
                [enc setBuffer:b_big0 offset:0 atIndex:4]; [enc setBuffer:b_x16 offset:0 atIndex:5];
                [enc setBuffer:b_xs offset:0 atIndex:6]; [enc setBytes:&np length:sizeof(np) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                UnfoldParams ufp{uint32_t(wp), uint32_t(gw), uint32_t(nt)};
                [enc setComputePipelineState:impl_->pso_unfold];
                [enc setBuffer:b_big0 offset:0 atIndex:0]; [enc setBuffer:b_x16 offset:0 atIndex:1];
                [enc setBuffer:b_xs offset:0 atIndex:2]; [enc setBytes:&ufp length:sizeof(ufp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            encode_gemm(cb, mm_merger, b_x16, 0, impl_->merger, b_big0, 0, nt);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                PostGemmParams pgp{uint32_t(nt), uint32_t(D), 0u};
                [enc setComputePipelineState:impl_->pso_post_gemm];
                [enc setBuffer:b_big0 offset:0 atIndex:0]; [enc setBuffer:b_xs offset:0 atIndex:1];
                [enc setBuffer:impl_->merger.w_scale offset:0 atIndex:2]; [enc setBuffer:b_x16 offset:0 atIndex:3];
                [enc setBuffer:b_xs offset:0 atIndex:4]; [enc setBytes:&pgp length:sizeof(pgp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            encode_gemm(cb, mm_win, b_x16, 0, impl_->w_in, b_big1, 0, nt);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                PostGemmParams pgp{uint32_t(nt), 3072u, 1u};
                [enc setComputePipelineState:impl_->pso_post_gemm];
                [enc setBuffer:b_big1 offset:0 atIndex:0]; [enc setBuffer:b_xs offset:0 atIndex:1];
                [enc setBuffer:impl_->w_in.w_scale offset:0 atIndex:2]; [enc setBuffer:b_x16 offset:0 atIndex:3];
                [enc setBuffer:b_xs offset:0 atIndex:4]; [enc setBytes:&pgp length:sizeof(pgp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            encode_gemm(cb, mm_wout, b_x16, 0, impl_->w_out, b_big1, 0, nt);
            {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                OutBf16Params obp{uint32_t(nt), 3072u};
                uint32_t tot = uint32_t(nt) * 3072u;
                [enc setComputePipelineState:impl_->pso_out_bf16];
                [enc setBuffer:b_big1 offset:0 atIndex:0]; [enc setBuffer:b_xs offset:0 atIndex:1];
                [enc setBuffer:impl_->w_out.w_scale offset:0 atIndex:2]; [enc setBuffer:b_out offset:0 atIndex:3];
                [enc setBytes:&obp length:sizeof(obp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            [cb commit]; [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { err = "MetalVision stage 2 error"; return false; }
        }

        out_bf16.resize(size_t(nt) * 3072u);
        std::memcpy(out_bf16.data(), [b_out contents], out_bf16.size() * sizeof(uint16_t));
        const double t3 = now_ms();
        if (ms) { ms[0] = t1 - t0; ms[1] = t2 - t1; ms[2] = t3 - t2; ms[3] = t3 - t0; }
        return true;
    }
}

}  // namespace ncxv_metal
