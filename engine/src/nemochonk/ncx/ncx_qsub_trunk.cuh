// ncx_qsub_trunk.cuh - Native sub-byte (S4_K, S3_K, MXFP4) trunk QLin kernels for NemoChonk.
// Included by ncx_kernels.cu after ncx_pp_trunk.cuh.
//
// Storage layouts (exact wire bit-width, 16-byte aligned weight arrays):
//   S4_K  (134 B / 256w = 4.1875 bpw): raw = q4[N][K/2], sd = fp16 D[N][K/256], su = u8x4[N][K/256]
//   S3_K  (102 B / 256w = 3.1875 bpw): raw = lo2[N][K/4], hi = hi1[N][K/8], sd = fp16 D[N][K/256], su = u8x4[N][K/256]
//   MXFP4 (136 B / 256w = 4.2500 bpw): raw = nib[N][K/2], hi = ue8m0[N][K/32]
//
// Decode (M <= 8): reuses sm86q::k_dm_prep (16-bit two-plane activation in global memory) and unpacks
// weights in registers into signed int8 (2q-15 for S4_K, 2q-7 for S3_K, 2*E2M1 for MXFP4) for dp4a.
// Prefill (M >= 16, sm_75+): reuses pptrunk::k_pp_xq + 3-stage cp.async pipeline unpacking packed B tiles
// from shared memory directly into mma.sync.m16n8k32 s8 register fragments (zero BF16 weight expansion).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace qsub {

#if defined(STRATA_USE_HIP)
__device__ __forceinline__ uint2 ldcs_u2(const uint2* p) {
#if defined(__GFX12__)
    typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
    const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return make_uint2(v.x, v.y);
#else
    const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
    return make_uint2(__builtin_nontemporal_load(q + 0), __builtin_nontemporal_load(q + 1));
#endif
}
__device__ __forceinline__ uint32_t ldcs_u32(const uint32_t* p) { return __builtin_nontemporal_load(p); }
__device__ __forceinline__ uint16_t ldcs_u16(const uint16_t* p) { return __builtin_nontemporal_load(p); }
#else
__device__ __forceinline__ uint2 ldcs_u2(const uint2* p) { return __ldcs(p); }
__device__ __forceinline__ uint32_t ldcs_u32(const uint32_t* p) { return __ldcs(p); }
__device__ __forceinline__ uint16_t ldcs_u16(const uint16_t* p) { return __ldcs(p); }
#endif

// Half-step effective scale for S4_K / S3_K: 0.5 * D * (u[g] / 255), pairing with signed (2q - 15) / (2q - 7)
__device__ __forceinline__ float sk_half_eff(uint16_t d_bits, uint32_t u4, int g) {
    const float D = __half2float(__ushort_as_half(d_bits));
    const uint32_t u = (u4 >> (8 * g)) & 0xFFu;
    return D * ((float)u * (0.5f / 255.0f));
}

// S4_K: unpack 4 nibbles (bytes 0..1 of p) into 4 signed int8 holding (2*q - 15) in [-15, +15].
// Carry-free SWAR: 2*q in [0..30], +0x71 gives [0x71..0x8F] (never overflows byte), ^0x80 gives [0xF1..0x0F].
__device__ __forceinline__ int s4_unpack4_lo(uint32_t p) {
    const uint32_t dup = __byte_perm(p, 0, 0x1100);
    const uint32_t q2 = ((dup << 1) & 0x001E001Eu) | ((dup >> 3) & 0x1E001E00u);
    return (int)((q2 + 0x71717171u) ^ 0x80808080u);
}
__device__ __forceinline__ int s4_unpack4_hi(uint32_t p) {
    const uint32_t dup = __byte_perm(p, 0, 0x3322);
    const uint32_t q2 = ((dup << 1) & 0x001E001Eu) | ((dup >> 3) & 0x1E001E00u);
    return (int)((q2 + 0x71717171u) ^ 0x80808080u);
}

// S3_K: unpack 1 lo byte (4 x 2-bit) + 1 hi nibble (4 x 1-bit) into 4 signed int8 holding (2*q - 7) in [-7, +7].
// Carry-free SWAR: 2*q in [0..14], +0x79 gives [0x79..0x87], ^0x80 gives [0xF9..0x07].
__device__ __forceinline__ int s3_unpack4(uint32_t lo_b, uint32_t hi_n) {
    const uint32_t e = lo_b & 0x33u;
    const uint32_t o = lo_b & 0xCCu;
    const uint32_t lo2 = ((e * 0x00002002u) & 0x00060006u) | ((o * 0x00080080u) & 0x06000600u);
    const uint32_t hi2 = ((hi_n & 0xFu) * 0x01020408u) & 0x08080808u;
    return (int)(((lo2 | hi2) + 0x79797979u) ^ 0x80808080u);
}

// ------------------------------------------------------------------------------------------------
// One-time load relayout kernels (wire superblocks -> 16-byte aligned weight arrays + D / u4 headers)
// ------------------------------------------------------------------------------------------------
__global__ void k_relayout_s4(const uint8_t* __restrict__ raw, uint8_t* __restrict__ q4, uint16_t* __restrict__ sd, uint32_t* __restrict__ su) {
    const size_t sb = blockIdx.x;
    const int t = threadIdx.x;  // 128
    const uint8_t* p = raw + sb * 134;
    q4[sb * 128 + t] = p[6 + t];
    if (t == 0) {
        sd[sb] = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        su[sb] = (uint32_t)p[2] | ((uint32_t)p[3] << 8) | ((uint32_t)p[4] << 16) | ((uint32_t)p[5] << 24);
    }
}

__global__ void k_relayout_s3(const uint8_t* __restrict__ raw, uint8_t* __restrict__ q3_lo, uint8_t* __restrict__ q3_hi,
                              uint16_t* __restrict__ sd, uint32_t* __restrict__ su) {
    const size_t sb = blockIdx.x;
    const int t = threadIdx.x;  // 64
    const uint8_t* p = raw + sb * 102;
    q3_lo[sb * 64 + t] = p[6 + t];
    if (t < 32) q3_hi[sb * 32 + t] = p[70 + t];
    if (t == 0) {
        sd[sb] = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        su[sb] = (uint32_t)p[2] | ((uint32_t)p[3] << 8) | ((uint32_t)p[4] << 16) | ((uint32_t)p[5] << 24);
    }
}

// ------------------------------------------------------------------------------------------------
// Fallback dequant-to-BF16 / FP16 kernel (for 9 <= M <= 15, pre-sm_75, Volta/Turing FP16 TC, or HIP)
// ------------------------------------------------------------------------------------------------
template <typename OutT> __device__ __forceinline__ OutT qsub_cvt_deq(float v);
template <> __device__ __forceinline__ __nv_bfloat16 qsub_cvt_deq<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
#if !defined(STRATA_USE_HIP)
template <> __device__ __forceinline__ __half qsub_cvt_deq<__half>(float v) { return __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f)); }
#endif

template <int CODE, typename OutT = __nv_bfloat16>
__global__ void k_dequant_qsub(const uint8_t* __restrict__ raw, const uint8_t* __restrict__ hi, const uint16_t* __restrict__ sd,
                               const uint32_t* __restrict__ su, int K, int fwht, OutT* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x, tid = threadIdx.x;
    const size_t row_off = (size_t)row * K;
    for (int cb = 0; cb < K; cb += 128) {
        const int col = cb + tid;
        const size_t idx = row_off + col;
        float v = 0.f;
        if constexpr (CODE == DC_S4) {
            const uint8_t b = raw[idx >> 1];
            const int q = (b >> (4 * (col & 1))) & 0xF;
            const size_t sb = idx >> 8;
            v = sk_half_eff(sd[sb], su[sb], (col >> 6) & 3) * (float)(2 * q - 15);
        } else if constexpr (CODE == DC_S3) {
            const int qlo = (raw[idx >> 2] >> (2 * (col & 3))) & 3;
            const int qhi = (hi[idx >> 3] >> (col & 7)) & 1;
            const int q = qlo | (qhi << 2);
            const size_t sb = idx >> 8;
            v = sk_half_eff(sd[sb], su[sb], (col >> 6) & 3) * (float)(2 * q - 7);
        } else if constexpr (CODE == DC_MX) {
            const uint8_t b = raw[idx >> 1];
            const uint32_t nib = (col & 1) ? (b >> 4) : (b & 15u);
            v = e2m1_val(nib) * ue8m0_f((int)hi[idx >> 5]);
        }
        if (fwht) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[idx] = qsub_cvt_deq<OutT>(v);
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------
// Decode GEMV (M <= 8): dp4a with 16-bit global activation planes (row-invariant across M = 1..8)
// ------------------------------------------------------------------------------------------------
// Specialised fixed-K kernel (K = 1536, 3072, 4096, 6144): pre-issues all weight loads before PDL wait
template <int CODE, int KT, int MT, bool X16, typename OutT>
__global__ void __launch_bounds__(256)
    k_gemv_qsub_dg(const uint8_t* __restrict__ raw, const uint8_t* __restrict__ hi, const uint16_t* __restrict__ sd,
                   const uint32_t* __restrict__ su, const int8_t* __restrict__ xh, const int8_t* __restrict__ xl,
                   const float* __restrict__ xsc, int M, int N, OutT* __restrict__ y) {
    constexpr int K = KT, NC = K / 512, NCH = K / 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;

    uint2 q4[CODE != DC_S3 ? NC : 1];
    uint32_t q3l[CODE == DC_S3 ? NC : 1];
    uint16_t q3h[CODE == DC_S3 ? NC : 1];
    float e[NC];

    if (row < N) {
        const size_t sb_row = (size_t)row * (K >> 8);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int base = c * 512 + lane * 16;
            if constexpr (CODE == DC_S4) {
                q4[c] = ldcs_u2(reinterpret_cast<const uint2*>(raw + (size_t)row * (K >> 1) + (base >> 1)));
                const size_t sb = sb_row + (base >> 8);
                e[c] = sk_half_eff(sd[sb], su[sb], (base >> 6) & 3);
            } else if constexpr (CODE == DC_S3) {
                q3l[c] = ldcs_u32(reinterpret_cast<const uint32_t*>(raw + (size_t)row * (K >> 2) + (base >> 2)));
                q3h[c] = ldcs_u16(reinterpret_cast<const uint16_t*>(hi + (size_t)row * (K >> 3) + (base >> 3)));
                const size_t sb = sb_row + (base >> 8);
                e[c] = sk_half_eff(sd[sb], su[sb], (base >> 6) & 3);
            } else {  // DC_MX
                q4[c] = ldcs_u2(reinterpret_cast<const uint2*>(raw + (size_t)row * (K >> 1) + (base >> 1)));
                e[c] = 0.5f * ue8m0_f((int)hi[(size_t)row * (K >> 5) + (base >> 5)]);
            }
        }
    }
    ncpdl::trigger();
    ncpdl::wait();
    if (row >= N) return;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;

    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        int w0, w1, w2, w3;
        if constexpr (CODE == DC_S4) {
            w0 = s4_unpack4_lo(q4[c].x);
            w1 = s4_unpack4_hi(q4[c].x);
            w2 = s4_unpack4_lo(q4[c].y);
            w3 = s4_unpack4_hi(q4[c].y);
        } else if constexpr (CODE == DC_S3) {
            const uint32_t l = q3l[c], h = (uint32_t)q3h[c];
            w0 = s3_unpack4(l & 0xFFu, h & 0xFu);
            w1 = s3_unpack4((l >> 8) & 0xFFu, (h >> 4) & 0xFu);
            w2 = s3_unpack4((l >> 16) & 0xFFu, (h >> 8) & 0xFu);
            w3 = s3_unpack4((l >> 24) & 0xFFu, (h >> 12) & 0xFu);
        } else {  // DC_MX
            w0 = sm86q::mx4_i8(q4[c].x & 0xFFFFu);
            w1 = sm86q::mx4_i8(q4[c].x >> 16);
            w2 = sm86q::mx4_i8(q4[c].y & 0xFFFFu);
            w3 = sm86q::mx4_i8(q4[c].y >> 16);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(xh + (size_t)m * K + base);
                int sh = __dp4a(w0, (int)h4.x, 0x4B400000);
                sh = __dp4a(w1, (int)h4.y, sh);
                sh = __dp4a(w2, (int)h4.z, sh);
                sh = __dp4a(w3, (int)h4.w, sh);
                float fv = __uint_as_float((uint32_t)sh) - 12582912.0f;
                if constexpr (X16) {
                    const uint4 l4 = *reinterpret_cast<const uint4*>(xl + (size_t)m * K + base);
                    int sl = __dp4a(w0, (int)l4.x, 0x4B400000);
                    sl = __dp4a(w1, (int)l4.y, sl);
                    sl = __dp4a(w2, (int)l4.z, sl);
                    sl = __dp4a(w3, (int)l4.w, sl);
                    fv = fmaf(fv, 256.0f, __uint_as_float((uint32_t)sl) - 12582912.0f);
                }
                acc[m] = fmaf(e[c] * xsc[m * NCH + (base >> 7)], fv, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && m < M) y[(size_t)m * N + row] = cvt_out<OutT>(a);
    }
}

// Streaming general-K kernel (handles K = 12288 and any other K % 512 == 0 without register pressure)
template <int CODE, int MT, bool X16, typename OutT>
__global__ void __launch_bounds__(256)
    k_gemv_qsub_dg_gen(const uint8_t* __restrict__ raw, const uint8_t* __restrict__ hi, const uint16_t* __restrict__ sd,
                       const uint32_t* __restrict__ su, const int8_t* __restrict__ xh, const int8_t* __restrict__ xl,
                       const float* __restrict__ xsc, int M, int N, int K, OutT* __restrict__ y) {
    ncpdl::trigger();
    ncpdl::wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const int NC = K >> 9, NCH = K >> 7;
    const size_t sb_row = (size_t)row * (K >> 8);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;

    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        int w0, w1, w2, w3;
        float ec;
        if constexpr (CODE == DC_S4) {
            const uint2 q = ldcs_u2(reinterpret_cast<const uint2*>(raw + (size_t)row * (K >> 1) + (base >> 1)));
            const size_t sb = sb_row + (base >> 8);
            ec = sk_half_eff(sd[sb], su[sb], (base >> 6) & 3);
            w0 = s4_unpack4_lo(q.x);
            w1 = s4_unpack4_hi(q.x);
            w2 = s4_unpack4_lo(q.y);
            w3 = s4_unpack4_hi(q.y);
        } else if constexpr (CODE == DC_S3) {
            const uint32_t l = ldcs_u32(reinterpret_cast<const uint32_t*>(raw + (size_t)row * (K >> 2) + (base >> 2)));
            const uint32_t h = (uint32_t)ldcs_u16(reinterpret_cast<const uint16_t*>(hi + (size_t)row * (K >> 3) + (base >> 3)));
            const size_t sb = sb_row + (base >> 8);
            ec = sk_half_eff(sd[sb], su[sb], (base >> 6) & 3);
            w0 = s3_unpack4(l & 0xFFu, h & 0xFu);
            w1 = s3_unpack4((l >> 8) & 0xFFu, (h >> 4) & 0xFu);
            w2 = s3_unpack4((l >> 16) & 0xFFu, (h >> 8) & 0xFu);
            w3 = s3_unpack4((l >> 24) & 0xFFu, (h >> 12) & 0xFu);
        } else {  // DC_MX
            const uint2 q = ldcs_u2(reinterpret_cast<const uint2*>(raw + (size_t)row * (K >> 1) + (base >> 1)));
            ec = 0.5f * ue8m0_f((int)hi[(size_t)row * (K >> 5) + (base >> 5)]);
            w0 = sm86q::mx4_i8(q.x & 0xFFFFu);
            w1 = sm86q::mx4_i8(q.x >> 16);
            w2 = sm86q::mx4_i8(q.y & 0xFFFFu);
            w3 = sm86q::mx4_i8(q.y >> 16);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(xh + (size_t)m * K + base);
                int sh = __dp4a(w0, (int)h4.x, 0x4B400000);
                sh = __dp4a(w1, (int)h4.y, sh);
                sh = __dp4a(w2, (int)h4.z, sh);
                sh = __dp4a(w3, (int)h4.w, sh);
                float fv = __uint_as_float((uint32_t)sh) - 12582912.0f;
                if constexpr (X16) {
                    const uint4 l4 = *reinterpret_cast<const uint4*>(xl + (size_t)m * K + base);
                    int sl = __dp4a(w0, (int)l4.x, 0x4B400000);
                    sl = __dp4a(w1, (int)l4.y, sl);
                    sl = __dp4a(w2, (int)l4.z, sl);
                    sl = __dp4a(w3, (int)l4.w, sl);
                    fv = fmaf(fv, 256.0f, __uint_as_float((uint32_t)sl) - 12582912.0f);
                }
                acc[m] = fmaf(ec * xsc[m * NCH + (base >> 7)], fv, acc[m]);
            }
        }
    }
    if ((K & 256) && lane < 16) {  // trailing 256 elements (TP=2 sharded gdp.wo K=768)
        const int base = (NC << 9) + lane * 16;
        int w0, w1, w2, w3;
        float ec;
        if constexpr (CODE == DC_S4) {
            const uint2 q = ldcs_u2(reinterpret_cast<const uint2*>(raw + (size_t)row * (K >> 1) + (base >> 1)));
            const size_t sb = sb_row + (base >> 8);
            ec = sk_half_eff(sd[sb], su[sb], (base >> 6) & 3);
            w0 = s4_unpack4_lo(q.x);
            w1 = s4_unpack4_hi(q.x);
            w2 = s4_unpack4_lo(q.y);
            w3 = s4_unpack4_hi(q.y);
        } else if constexpr (CODE == DC_S3) {
            const uint32_t l = ldcs_u32(reinterpret_cast<const uint32_t*>(raw + (size_t)row * (K >> 2) + (base >> 2)));
            const uint32_t h = (uint32_t)ldcs_u16(reinterpret_cast<const uint16_t*>(hi + (size_t)row * (K >> 3) + (base >> 3)));
            const size_t sb = sb_row + (base >> 8);
            ec = sk_half_eff(sd[sb], su[sb], (base >> 6) & 3);
            w0 = s3_unpack4(l & 0xFFu, h & 0xFu);
            w1 = s3_unpack4((l >> 8) & 0xFFu, (h >> 4) & 0xFu);
            w2 = s3_unpack4((l >> 16) & 0xFFu, (h >> 8) & 0xFu);
            w3 = s3_unpack4((l >> 24) & 0xFFu, (h >> 12) & 0xFu);
        } else {
            const uint2 q = ldcs_u2(reinterpret_cast<const uint2*>(raw + (size_t)row * (K >> 1) + (base >> 1)));
            ec = 0.5f * ue8m0_f((int)hi[(size_t)row * (K >> 5) + (base >> 5)]);
            w0 = sm86q::mx4_i8(q.x & 0xFFFFu);
            w1 = sm86q::mx4_i8(q.x >> 16);
            w2 = sm86q::mx4_i8(q.y & 0xFFFFu);
            w3 = sm86q::mx4_i8(q.y >> 16);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(xh + (size_t)m * K + base);
                int sh = __dp4a(w0, (int)h4.x, 0x4B400000);
                sh = __dp4a(w1, (int)h4.y, sh);
                sh = __dp4a(w2, (int)h4.z, sh);
                sh = __dp4a(w3, (int)h4.w, sh);
                float fv = __uint_as_float((uint32_t)sh) - 12582912.0f;
                if constexpr (X16) {
                    const uint4 l4 = *reinterpret_cast<const uint4*>(xl + (size_t)m * K + base);
                    int sl = __dp4a(w0, (int)l4.x, 0x4B400000);
                    sl = __dp4a(w1, (int)l4.y, sl);
                    sl = __dp4a(w2, (int)l4.z, sl);
                    sl = __dp4a(w3, (int)l4.w, sl);
                    fv = fmaf(fv, 256.0f, __uint_as_float((uint32_t)sl) - 12582912.0f);
                }
                acc[m] = fmaf(ec * xsc[m * NCH + (base >> 7)], fv, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && m < M) y[(size_t)m * N + row] = cvt_out<OutT>(a);
    }
}

template <int CODE, int KT, bool X16, typename OutT>
static void launch_dg_k(const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                        const sm86q::DmSlot& s, int M, int N, OutT* y, cudaStream_t st) {
    const dim3 grid((N + 7) / 8);
    if (M == 1) ncpdl::launch(k_gemv_qsub_dg<CODE, KT, 1, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, y);
    else if (M == 2) ncpdl::launch(k_gemv_qsub_dg<CODE, KT, 2, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, y);
    else if (M == 3) ncpdl::launch(k_gemv_qsub_dg<CODE, KT, 3, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, y);
    else if (M == 4) ncpdl::launch(k_gemv_qsub_dg<CODE, KT, 4, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, y);
    else if (M == 5) ncpdl::launch(k_gemv_qsub_dg<CODE, KT, 5, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, y);
    else if (M == 6) ncpdl::launch(k_gemv_qsub_dg<CODE, KT, 6, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, y);
    else ncpdl::launch(k_gemv_qsub_dg<CODE, KT, 8, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, y);
}

template <int CODE, bool X16, typename OutT>
static void launch_dg_code_m(const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                             const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, OutT* y, cudaStream_t st) {
    if (!sm86q::dm_slots_ready()) dm_init_slots(nullptr);
    sm86q::DmSlot& s = sm86q::dm_slot_for(st);
    if (act) ncpdl::launch(sm86q::k_dm_prep<true, X16>, dim3(K / 128, M), dim3(32), 0, st, x, K, fwht ? 1 : 0, cs, s.xh, s.xl, s.xsc);
    else ncpdl::launch(sm86q::k_dm_prep<false, X16>, dim3(K / 128, M), dim3(32), 0, st, x, K, fwht ? 1 : 0, cs, s.xh, s.xl, s.xsc);
    if constexpr (sizeof(OutT) == 2) {
        switch (K) {
            case 1536: launch_dg_k<CODE, 1536, X16, OutT>(raw, hi, sd, su, s, M, N, y, st); return;
            case 2048: launch_dg_k<CODE, 2048, X16, OutT>(raw, hi, sd, su, s, M, N, y, st); return;
            case 3072: launch_dg_k<CODE, 3072, X16, OutT>(raw, hi, sd, su, s, M, N, y, st); return;
            case 4096: launch_dg_k<CODE, 4096, X16, OutT>(raw, hi, sd, su, s, M, N, y, st); return;
            case 6144: launch_dg_k<CODE, 6144, X16, OutT>(raw, hi, sd, su, s, M, N, y, st); return;
            default: break;
        }
    } else if (K == 2048) {
        launch_dg_k<CODE, 2048, X16, OutT>(raw, hi, sd, su, s, M, N, y, st);
        return;
    } else if (K == 3072) {
        launch_dg_k<CODE, 3072, X16, OutT>(raw, hi, sd, su, s, M, N, y, st);
        return;
    } else if (K == 6144) {
        launch_dg_k<CODE, 6144, X16, OutT>(raw, hi, sd, su, s, M, N, y, st);
        return;
    }
    const dim3 grid((N + 7) / 8);
    if (M == 1) ncpdl::launch(k_gemv_qsub_dg_gen<CODE, 1, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, K, y);
    else if (M == 2) ncpdl::launch(k_gemv_qsub_dg_gen<CODE, 2, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, K, y);
    else if (M == 3) ncpdl::launch(k_gemv_qsub_dg_gen<CODE, 3, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, K, y);
    else if (M == 4) ncpdl::launch(k_gemv_qsub_dg_gen<CODE, 4, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, K, y);
    else if (M == 5) ncpdl::launch(k_gemv_qsub_dg_gen<CODE, 5, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, K, y);
    else if (M == 6) ncpdl::launch(k_gemv_qsub_dg_gen<CODE, 6, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, K, y);
    else ncpdl::launch(k_gemv_qsub_dg_gen<CODE, 8, X16, OutT>, grid, dim3(256), 0, st, raw, hi, sd, su, (const int8_t*)s.xh, (const int8_t*)s.xl, (const float*)s.xsc, M, N, K, y);
}

template <int CODE, typename OutT>
static void launch_dg_code(const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                           const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, OutT* y, cudaStream_t st) {
    launch_dg_code_m<CODE, true, OutT>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
}

// ------------------------------------------------------------------------------------------------
// Direct Quantized Prefill GEMM (M >= 16, sm_75+): mma.sync.m16n8k32 s8
// For S4_K & S3_K: double-buffered register prefetch of packed B -> cooperative block unpack into
// XOR-swizzled int8 PP_TILE shared memory (4x less unpack work, zero bank conflicts, ldmatrix x4).
// For MXFP4: 32-col scale granularity, in-register PRMT unpack per ks step.
// ------------------------------------------------------------------------------------------------
#if !defined(STRATA_USE_HIP)
template <int CODE, bool X16, int PP_STAGES, typename OutT>
__global__ void __launch_bounds__(pptrunk::PP_THREADS, 1)
    k_pp_gemm_qsub(const int8_t* __restrict__ ah, const int8_t* __restrict__ al, const float* __restrict__ xs,
                   const uint8_t* __restrict__ raw, const uint8_t* __restrict__ hi, const uint16_t* __restrict__ sd,
                   const uint32_t* __restrict__ su, int M, int N, int K, OutT* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int NA = X16 ? 2 : 1;
    constexpr int B_BYTES = (CODE == DC_MX) ? 4096 : pptrunk::PP_TILE;
    constexpr int SC_BYTES = (CODE == DC_MX) ? (512 + 1024) : (512 + 512);
    constexpr int STAGE_BYTES = NA * pptrunk::PP_TILE + B_BYTES + SC_BYTES;
    extern __shared__ __align__(128) uint8_t pp_smem[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t4 = lane & 3;
    const int m0 = blockIdx.x * pptrunk::PP_BM, n0 = blockIdx.y * pptrunk::PP_BN;
    const int KB = K >> 6, ldsx = K >> 7;
    const uint32_t sbase0 = pptrunk::smem_u32(pp_smem);

    // Cooperative A + xs cp.async load into stage s for K-block kb
    auto load_a_stage = [&](int s, int kb) {
        const uint32_t sb = sbase0 + s * STAGE_BYTES;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * pptrunk::PP_THREADS, row = idx >> 2, c = idx & 3;
            const uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
            const int gm = m0 + row;
            const bool okm = gm < M;
            const size_t ao = (size_t)(okm ? gm : 0) * K + (size_t)kb * 64 + c * 16;
            pptrunk::cp16(sb + so, ah + ao, okm);
            if constexpr (X16) pptrunk::cp16(sb + pptrunk::PP_TILE + so, al + ao, okm);
        }
        if constexpr (CODE == DC_MX) {
            const uint32_t b_base = sb + NA * pptrunk::PP_TILE;
            const int row = tid >> 1, c = tid & 1;
            const int gn = n0 + row;
            const bool okn = gn < N;
            pptrunk::cp16(b_base + row * 32 + c * 16, raw + (size_t)(okn ? gn : 0) * (K >> 1) + (size_t)kb * 32 + c * 16, okn);
        }
        const uint32_t sc_base = sb + NA * pptrunk::PP_TILE + B_BYTES;
        if (tid < 128) {
            const int gm = m0 + tid;
            const bool ok = gm < M;
            pptrunk::cp4(sc_base + tid * 4, xs + (size_t)(ok ? gm : 0) * ldsx + (kb >> 1), ok);
        } else {
            const int r = tid - 128, gn = n0 + r;
            const bool okn = gn < N;
            float* sws = reinterpret_cast<float*>(pp_smem + s * STAGE_BYTES + NA * pptrunk::PP_TILE + B_BYTES + 512);
            if constexpr (CODE == DC_MX) {
                const uint8_t* sp = hi + (size_t)(okn ? gn : 0) * (K >> 5) + (size_t)kb * 2;
                sws[r * 2 + 0] = okn ? 0.5f * ue8m0_f((int)sp[0]) : 0.f;
                sws[r * 2 + 1] = okn ? 0.5f * ue8m0_f((int)sp[1]) : 0.f;
            } else {
                const size_t sbi = (size_t)(okn ? gn : 0) * (K >> 8) + (kb >> 2);
                sws[r] = okn ? sk_half_eff(sd[sbi], su[sbi], kb & 3) : 0.f;
            }
        }
    };

    // For S4_K & S3_K: each of the 256 threads owns 32 weights (row = tid >> 1, half = tid & 1)
    const int brow = tid >> 1, bhalf = tid & 1;
    const int bgn = n0 + brow;
    const bool bokn = bgn < N;
    const uint32_t bso0 = brow * 64 + (((bhalf * 2 + 0) ^ ((brow >> 1) & 3)) << 4);
    const uint32_t bso1 = brow * 64 + (((bhalf * 2 + 1) ^ ((brow >> 1) & 3)) << 4);

    uint4 s4_reg = make_uint4(0, 0, 0, 0);
    uint2 s3l_reg = make_uint2(0, 0);
    uint32_t s3h_reg = 0;

    auto fetch_b_reg = [&](int kb) {
        if constexpr (CODE == DC_S4) {
            s4_reg = bokn ? *reinterpret_cast<const uint4*>(raw + (size_t)bgn * (K >> 1) + (size_t)kb * 32 + bhalf * 16)
                          : make_uint4(0, 0, 0, 0);
        } else if constexpr (CODE == DC_S3) {
            if (bokn) {
                s3l_reg = *reinterpret_cast<const uint2*>(raw + (size_t)bgn * (K >> 2) + (size_t)kb * 16 + bhalf * 8);
                s3h_reg = *reinterpret_cast<const uint32_t*>(hi + (size_t)bgn * (K >> 3) + (size_t)kb * 8 + bhalf * 4);
            } else {
                s3l_reg = make_uint2(0, 0);
                s3h_reg = 0;
            }
        }
    };
    auto unpack_b_to_smem = [&](int s) {
        uint8_t* bdst = pp_smem + s * STAGE_BYTES + NA * pptrunk::PP_TILE;
        if constexpr (CODE == DC_S4) {
            const uint4 v0 = make_uint4((uint32_t)s4_unpack4_lo(s4_reg.x), (uint32_t)s4_unpack4_hi(s4_reg.x),
                                        (uint32_t)s4_unpack4_lo(s4_reg.y), (uint32_t)s4_unpack4_hi(s4_reg.y));
            const uint4 v1 = make_uint4((uint32_t)s4_unpack4_lo(s4_reg.z), (uint32_t)s4_unpack4_hi(s4_reg.z),
                                        (uint32_t)s4_unpack4_lo(s4_reg.w), (uint32_t)s4_unpack4_hi(s4_reg.w));
            *reinterpret_cast<uint4*>(bdst + bso0) = v0;
            *reinterpret_cast<uint4*>(bdst + bso1) = v1;
        } else if constexpr (CODE == DC_S3) {
            const uint4 v0 = make_uint4(
                (uint32_t)s3_unpack4(s3l_reg.x & 0xFFu, s3h_reg & 0xFu),
                (uint32_t)s3_unpack4((s3l_reg.x >> 8) & 0xFFu, (s3h_reg >> 4) & 0xFu),
                (uint32_t)s3_unpack4((s3l_reg.x >> 16) & 0xFFu, (s3h_reg >> 8) & 0xFu),
                (uint32_t)s3_unpack4((s3l_reg.x >> 24) & 0xFFu, (s3h_reg >> 12) & 0xFu));
            const uint4 v1 = make_uint4(
                (uint32_t)s3_unpack4(s3l_reg.y & 0xFFu, (s3h_reg >> 16) & 0xFu),
                (uint32_t)s3_unpack4((s3l_reg.y >> 8) & 0xFFu, (s3h_reg >> 20) & 0xFu),
                (uint32_t)s3_unpack4((s3l_reg.y >> 16) & 0xFFu, (s3h_reg >> 24) & 0xFu),
                (uint32_t)s3_unpack4((s3l_reg.y >> 24) & 0xFFu, (s3h_reg >> 28) & 0xFu));
            *reinterpret_cast<uint4*>(bdst + bso0) = v0;
            *reinterpret_cast<uint4*>(bdst + bso1) = v1;
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    // Prologue: fill pipeline stages 0 .. PP_STAGES-2
    if constexpr (CODE != DC_MX) {
        if (0 < KB) fetch_b_reg(0);
    }
    #pragma unroll
    for (int s = 0; s < PP_STAGES - 1; ++s) {
        if (s < KB) load_a_stage(s, s);
        pptrunk::cp_commit();
    }
    if constexpr (CODE != DC_MX) {
        if (0 < KB) unpack_b_to_smem(0);
        if (1 < KB) fetch_b_reg(1);
    }

    const int lr = lane & 7, lmi = lane >> 3;
    for (int kb = 0; kb < KB; ++kb) {
        pptrunk::cp_wait<PP_STAGES - 2>();
        __syncthreads();
        {
            const int nk = kb + PP_STAGES - 1;
            if (nk < KB) load_a_stage(nk % PP_STAGES, nk);
            pptrunk::cp_commit();
        }
        if constexpr (CODE != DC_MX) {
            // Unpack kb+1 (already in registers from previous iter) into its free stage, then issue global load for kb+2
            if (kb + 1 < KB) unpack_b_to_smem((kb + 1) % PP_STAGES);
            if (kb + 2 < KB) fetch_b_reg(kb + 2);
        }
        const int stg = kb % PP_STAGES;
        const uint32_t sb = sbase0 + stg * STAGE_BYTES;
        const uint8_t* b_smem = pp_smem + stg * STAGE_BYTES + NA * pptrunk::PP_TILE;
        const float* sxs = reinterpret_cast<const float*>(b_smem + B_BYTES);
        const float* sws = sxs + 128;

        if constexpr (CODE == DC_MX) {
            // MXFP4 has one UE8M0 scale per 32 columns (= one ks step)
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int t[4][4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) t[i][j][e] = 0;

                uint32_t b[4][2];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint8_t* rp = b_smem + (wn * 32 + j * 8 + g) * 32 + ks * 16;
                    const uint16_t u0 = *reinterpret_cast<const uint16_t*>(rp + 2 * t4);
                    const uint16_t u1 = *reinterpret_cast<const uint16_t*>(rp + 8 + 2 * t4);
                    b[j][0] = (uint32_t)sm86q::mx4_i8((uint32_t)u0);
                    b[j][1] = (uint32_t)sm86q::mx4_i8((uint32_t)u1);
                }
                #pragma unroll
                for (int p = 0; p < NA; ++p) {
                    if (p == 1) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                #pragma unroll
                                for (int e = 0; e < 4; ++e) t[i][j][e] <<= 8;
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];
                        const int row = wm * 64 + i * 16 + (lmi & 1) * 8 + lr;
                        const int c = ks * 2 + (lmi >> 1);
                        pptrunk::ldsm_x4(sb + p * pptrunk::PP_TILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4), a[0], a[1], a[2], a[3]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) pptrunk::mma_s8(t[i][j], a, b[j][0], b[j][1]);
                    }
                }
                float swc[4][2];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = wn * 32 + j * 8 + 2 * t4;
                    swc[j][0] = sws[c * 2 + ks];
                    swc[j][1] = sws[(c + 1) * 2 + ks];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = wm * 64 + i * 16 + g;
                    const float s0 = sxs[r], s1 = sxs[r + 8];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j][0] = fmaf((float)t[i][j][0], s0 * swc[j][0], acc[i][j][0]);
                        acc[i][j][1] = fmaf((float)t[i][j][1], s0 * swc[j][1], acc[i][j][1]);
                        acc[i][j][2] = fmaf((float)t[i][j][2], s1 * swc[j][0], acc[i][j][2]);
                        acc[i][j][3] = fmaf((float)t[i][j][3], s1 * swc[j][1], acc[i][j][3]);
                    }
                }
            }
        } else {
            // S4_K and S3_K: unpacked int8 B sits in XOR-swizzled PP_TILE -> identical ldsm_x4 + mma_s8 loop to S8_K
            int t[4][4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) t[i][j][e] = 0;

            uint32_t b[2][4][2];
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                #pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int row = wn * 32 + np * 16 + (lmi >> 1) * 8 + lr;
                    const int c = ks * 2 + (lmi & 1);
                    const uint32_t addr = sb + NA * pptrunk::PP_TILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
                    pptrunk::ldsm_x4(addr, b[ks][2 * np][0], b[ks][2 * np][1], b[ks][2 * np + 1][0], b[ks][2 * np + 1][1]);
                }
            #pragma unroll
            for (int p = 0; p < NA; ++p) {
                if (p == 1) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) t[i][j][e] <<= 8;
                }
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks)
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];
                        const int row = wm * 64 + i * 16 + (lmi & 1) * 8 + lr;
                        const int c = ks * 2 + (lmi >> 1);
                        pptrunk::ldsm_x4(sb + p * pptrunk::PP_TILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4), a[0], a[1], a[2], a[3]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) pptrunk::mma_s8(t[i][j], a, b[ks][j][0], b[ks][j][1]);
                    }
            }
            float swc[4][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = wn * 32 + j * 8 + 2 * t4;
                swc[j][0] = sws[c];
                swc[j][1] = sws[c + 1];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = wm * 64 + i * 16 + g;
                const float s0 = sxs[r], s1 = sxs[r + 8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j][0] = fmaf((float)t[i][j][0], s0 * swc[j][0], acc[i][j][0]);
                    acc[i][j][1] = fmaf((float)t[i][j][1], s0 * swc[j][1], acc[i][j][1]);
                    acc[i][j][2] = fmaf((float)t[i][j][2], s1 * swc[j][0], acc[i][j][2]);
                    acc[i][j][3] = fmaf((float)t[i][j][3], s1 * swc[j][1], acc[i][j][3]);
                }
            }
        }
    }
    pptrunk::cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 64 + i * 16 + g + h * 8;
                if (row < M && col < N) {
                    if constexpr (sizeof(OutT) == 2) {
                        __nv_bfloat162 o;
                        o.x = __float2bfloat16_rn(acc[i][j][2 * h]);
                        o.y = __float2bfloat16_rn(acc[i][j][2 * h + 1]);
                        *reinterpret_cast<__nv_bfloat162*>(y + (size_t)row * N + col) = o;
                    } else {
                        y[(size_t)row * N + col] = acc[i][j][2 * h];
                        if (col + 1 < N) y[(size_t)row * N + col + 1] = acc[i][j][2 * h + 1];
                    }
                }
            }
        }
#endif
}

template <int CODE, bool X16, int NS, typename OutT>
static void pp_qsub_launch_ns(const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                              int M, int N, int K, OutT* y, cudaStream_t st) {
    constexpr int NA = X16 ? 2 : 1;
    constexpr int B_BYTES = (CODE == DC_MX) ? 4096 : pptrunk::PP_TILE;
    constexpr int SC_BYTES = (CODE == DC_MX) ? (512 + 1024) : (512 + 512);
    constexpr int SMEM = NS * (NA * pptrunk::PP_TILE + B_BYTES + SC_BYTES);
    static thread_local bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_pp_gemm_qsub<CODE, X16, NS, OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        attr = true;
    }
    const dim3 grid((M + 127) / 128, (N + 127) / 128);
    k_pp_gemm_qsub<CODE, X16, NS, OutT><<<grid, pptrunk::PP_THREADS, SMEM, st>>>(
        g_pp_ah, g_pp_al, g_pp_xs, raw, hi, sd, su, M, N, K, y);
}

template <int CODE, bool X16, typename OutT>
static void pp_qsub_launch_code(const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                                int M, int N, int K, OutT* y, cudaStream_t st) {
    if (g_pp_major >= 8) pp_qsub_launch_ns<CODE, X16, 3, OutT>(raw, hi, sd, su, M, N, K, y, st);
    else pp_qsub_launch_ns<CODE, X16, 2, OutT>(raw, hi, sd, su, M, N, K, y, st);
}

template <typename OutT>
static void pp_qsub_dispatch(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                             const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, OutT* y, cudaStream_t st) {
    if (!g_pp_ah || g_pp_rows == 0) return;
    const int step = (int)g_pp_rows;
    for (int m0 = 0; m0 < M; m0 += step) {
        const int mc = std::min(step, M - m0);
        const __nv_bfloat16* xm = x + (size_t)m0 * K;
        OutT* ym = y + (size_t)m0 * N;
        const long long items = (long long)mc * (K / 128);
        const unsigned blocks = (unsigned)std::min<long long>((items + 7) / 8, 1 << 20);
        if (g_pp_x16) {
            if (act) pptrunk::k_pp_xq<true, true><<<blocks, 256, 0, st>>>(xm, mc, K, fwht ? 1 : 0, cs, g_pp_ah, g_pp_al, g_pp_xs);
            else pptrunk::k_pp_xq<true, false><<<blocks, 256, 0, st>>>(xm, mc, K, fwht ? 1 : 0, cs, g_pp_ah, g_pp_al, g_pp_xs);
            if (code == DC_S4) pp_qsub_launch_code<DC_S4, true, OutT>(raw, hi, sd, su, mc, N, K, ym, st);
            else if (code == DC_S3) pp_qsub_launch_code<DC_S3, true, OutT>(raw, hi, sd, su, mc, N, K, ym, st);
            else if (code == DC_MX) pp_qsub_launch_code<DC_MX, true, OutT>(raw, hi, sd, su, mc, N, K, ym, st);
        } else {
            if (act) pptrunk::k_pp_xq<false, true><<<blocks, 256, 0, st>>>(xm, mc, K, fwht ? 1 : 0, cs, g_pp_ah, g_pp_al, g_pp_xs);
            else pptrunk::k_pp_xq<false, false><<<blocks, 256, 0, st>>>(xm, mc, K, fwht ? 1 : 0, cs, g_pp_ah, g_pp_al, g_pp_xs);
            if (code == DC_S4) pp_qsub_launch_code<DC_S4, false, OutT>(raw, hi, sd, su, mc, N, K, ym, st);
            else if (code == DC_S3) pp_qsub_launch_code<DC_S3, false, OutT>(raw, hi, sd, su, mc, N, K, ym, st);
            else if (code == DC_MX) pp_qsub_launch_code<DC_MX, false, OutT>(raw, hi, sd, su, mc, N, K, ym, st);
        }
    }
}
#endif

}  // namespace qsub

// ------------------------------------------------------------------------------------------------
// Host launchers (in namespace ncx)
// ------------------------------------------------------------------------------------------------
void launch_relayout_s4(const uint8_t* raw, size_t nsb, uint8_t* q4, uint16_t* sd, uint32_t* su, cudaStream_t st) {
    qsub::k_relayout_s4<<<(unsigned)nsb, 128, 0, st>>>(raw, q4, sd, su);
}
void launch_relayout_s3(const uint8_t* raw, size_t nsb, uint8_t* q3_lo, uint8_t* q3_hi, uint16_t* sd, uint32_t* su, cudaStream_t st) {
    qsub::k_relayout_s3<<<(unsigned)nsb, 64, 0, st>>>(raw, q3_lo, q3_hi, sd, su);
}
void launch_dequant_qsub(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                         int N, int K, bool fwht, __nv_bfloat16* out, cudaStream_t st) {
    if (code == DC_S4) qsub::k_dequant_qsub<DC_S4, __nv_bfloat16><<<N, 128, 0, st>>>(raw, hi, sd, su, K, fwht ? 1 : 0, out);
    else if (code == DC_S3) qsub::k_dequant_qsub<DC_S3, __nv_bfloat16><<<N, 128, 0, st>>>(raw, hi, sd, su, K, fwht ? 1 : 0, out);
    else if (code == DC_MX) qsub::k_dequant_qsub<DC_MX, __nv_bfloat16><<<N, 128, 0, st>>>(raw, hi, sd, su, K, fwht ? 1 : 0, out);
}
#if !defined(STRATA_USE_HIP)
void launch_dequant_qsub_h(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                           int N, int K, bool fwht, __half* out, cudaStream_t st) {
    if (code == DC_S4) qsub::k_dequant_qsub<DC_S4, __half><<<N, 128, 0, st>>>(raw, hi, sd, su, K, fwht ? 1 : 0, out);
    else if (code == DC_S3) qsub::k_dequant_qsub<DC_S3, __half><<<N, 128, 0, st>>>(raw, hi, sd, su, K, fwht ? 1 : 0, out);
    else if (code == DC_MX) qsub::k_dequant_qsub<DC_MX, __half><<<N, 128, 0, st>>>(raw, hi, sd, su, K, fwht ? 1 : 0, out);
}
#endif
void launch_pp_gemm_qsub_bf16(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                              const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st) {
#if !defined(STRATA_USE_HIP)
    qsub::pp_qsub_dispatch<__nv_bfloat16>(code, raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
#else
    (void)code; (void)raw; (void)hi; (void)sd; (void)su; (void)x; (void)M; (void)N; (void)K; (void)fwht; (void)act; (void)cs; (void)y; (void)st;
#endif
}
void launch_pp_gemm_qsub_f32(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                             const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st) {
#if !defined(STRATA_USE_HIP)
    qsub::pp_qsub_dispatch<float>(code, raw, hi, sd, su, x, M, N, K, fwht, false, 0.f, y, st);
#else
    (void)code; (void)raw; (void)hi; (void)sd; (void)su; (void)x; (void)M; (void)N; (void)K; (void)fwht; (void)y; (void)st;
#endif
}
