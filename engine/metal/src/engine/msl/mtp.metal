// metal/src/engine/msl/mtp.metal - the small steps of the MTP draft layer's input branches (include/strata/core/mtp.hpp)
// around mac-kern's kernels (GEMVs, the hyper-connection read, QSA, MoE, the head):
//
//   mtp_rms      y[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w        rows of width n (w: (1 + w) folded by the host)
//   mtp_xprep    raw rows for the BF16/Q8_0 fc_embedding and fc_hidden matrices, plus an optional raw FP16 plane
//   mtp_combine  R[t][c][d] = h[c][t][d] + e[t][d]                  the streams of fc_hidden plus fc_embedding
//

#include <metal_stdlib>
using namespace metal;

struct RmsArgs { uint n; float eps; };

// grid (rows), 256 threads
kernel void mtp_rms(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]],
                    constant RmsArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    device const float* xr = x + tg.x * a.n;
    float ss = 0.0f;
    for (uint d = tid; d < a.n; d += 256) ss = fma(xr[d], xr[d], ss);
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(a.n) + a.eps);
    device float* yr = y + tg.x * a.n;
    for (uint d = tid; d < a.n; d += 256) yr[d] = xr[d] * rs * w[d];
}

// mtp_rms with the row's NJ = n / 256 elements a thread loaded up front (the original's second loop stores y between the loads of the
// next elements, so each iteration waited a memory latency): the same sum and the same products, in the same order.
template <int NJ>
kernel void mtp_rms_b(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]],
                      constant RmsArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                      ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    device const float* xr = x + tg.x * a.n;
    float xv[NJ], wv[NJ];
    for (int j = 0; j < NJ; ++j) xv[j] = xr[tid + 256 * j];
    for (int j = 0; j < NJ; ++j) wv[j] = w[tid + 256 * j];
    float ss = 0.0f;
    for (int j = 0; j < NJ; ++j) ss = fma(xv[j], xv[j], ss);
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(a.n) + a.eps);
    device float* yr = y + tg.x * a.n;
    for (int j = 0; j < NJ; ++j) yr[tid + 256 * j] = xv[j] * rs * wv[j];
}
template [[host_name("mtp_rms_b8")]] kernel decltype(mtp_rms_b<8>) mtp_rms_b<8>;
template [[host_name("mtp_rms_b10")]] kernel decltype(mtp_rms_b<10>) mtp_rms_b<10>;
template [[host_name("mtp_rms_b32")]] kernel decltype(mtp_rms_b<32>) mtp_rms_b<32>;
template [[host_name("mtp_rms_b40")]] kernel decltype(mtp_rms_b<40>) mtp_rms_b<40>;

struct XpArgs { uint n; uint n_tok; uint plane_tok; uint stride; uint kind; int k16; };

// one thread per 16 values of one row: write only the format-selected planes (BF16/Q8_0 use raw x only)
kernel void mtp_xprep(device const float* x [[buffer(0)]], device float* xp [[buffer(1)]], constant XpArgs& a [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    const uint per = a.n / 16;
    if (gid >= per * a.n_tok) return;
    const uint t = gid / per, i = gid % per;
    device const float* src = x + t * a.stride + 16 * i;
    const uint plane = a.plane_tok * a.n;
    const uint idx = t * a.n + 16 * i;
    device float* raw = xp + idx;
    float v[16];
    for (int j = 0; j < 16; ++j) v[j] = src[j];
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    float s0 = 0.0f, s1 = 0.0f;
    for (int j = 0; j < 16; ++j) {
        raw[j] = v[j];
        if (a.kind == 1) xp[plane + idx + j] = v[j] * q2s[j & 7];
        else if (a.kind == 2) xp[2 * plane + idx + j] = v[j] * p4s[j & 3];
        else if (a.kind == 3) xp[3 * plane + idx + j] = (j & 1) ? v[j] * 0.00390625f : v[j];
        if (a.kind != 0) {
            if ((j & 1) == 0) s0 += v[j];
            else s1 += v[j];
        }
    }
    if (a.kind != 0) xp[4 * plane + t * (a.n / 16) + i] = s0 + s1;
    if (a.k16 >= 0) {
        device half* x16 = (device half*)(xp + 4 * plane + plane / 16);
        for (int j = 0; j < 16; ++j) {
            const float h = a.k16 == 1 ? v[j] * (j % 4 == 0 ? 1.0f : j % 4 == 1 ? 0.25f : j % 4 == 2 ? 0.0625f : 0.015625f)
                           : a.k16 == 2 ? ((j & 1) ? v[j] * 0.00390625f : v[j]) : v[j];
            const uint plane16 = uint(a.k16) * plane;
            x16[plane16 + idx + j] = half(h);
        }
    }
}

struct CombArgs { uint n; uint hc; uint n_tok; uint h_stride; };   // h_stride=0: token-major [t][c][n]; else stream-major [c][h_stride][n]

kernel void mtp_combine(device const float* h [[buffer(0)]], device const float* e [[buffer(1)]], device float* R [[buffer(2)]],
                        constant CombArgs& a [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint per = a.hc * a.n;
    if (gid >= a.n_tok * per) return;
    const uint t = gid / per, c = (gid % per) / a.n, d = gid % a.n;
    const uint hi = a.h_stride ? c * a.h_stride + t * a.n : (t * a.hc + c) * a.n;
    R[gid] = h[hi + d] + e[t * a.n + d];
}
