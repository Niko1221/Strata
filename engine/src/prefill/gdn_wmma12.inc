// Included by kernels.cu right after the gfx11 chunked-GDN kernels (it uses their constants, types and helpers).
//
// STRATA_GDN_CHUNKED=1 on gfx12 (RDNA4: R9700 / 9070 / 9060): the same chunked algorithm as the gfx11 kernels above, on
// the gfx12 matrix cores.  The fragment layout differs from gfx11 (wave32, v_wmma_f32_16x16x16_f16; checked on an R9700 by
// results/gdn/GDN-A/micro/wmma12.cpp): A and B take 8 halves a lane, lane l holding row (A) or column (B) l & 15 and
// k = 8 * (l >> 4) + 0..7; the accumulator lane l holds column l & 15 and rows 8 * (l >> 4) + 0..7.  So an accumulator IS the
// next product's B operand (an FP16 conversion only: no permlane / byte permute as on gfx11), and the row of accumulator
// element v is 8 * hi + v (gfx11: 2 * v + hi).  Everything else (chunk of 16, FP16 operands, FP32 accumulate and state, the
// norm fused, T and P from a prep kernel) is the gfx11 design, so the numerics are the same class (FP16 operands).
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_GDN_WMMA12 1
#endif
__device__ __forceinline__ gw_f8 gw_mma12(gw_h8 a, gw_h8 b, gw_f8 c) {
#if defined(STRATA_GDN_WMMA12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();   // not a gfx12 device pass: the runtime gate never launches it
#endif
}
__device__ __forceinline__ gw_h8 gw_acc_to_b12(gw_f8 x) {
    gw_h8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = (_Float16) x[i];
    return r;
}
// A barrier over LDS only (LB): __syncthreads() is a workgroup fence over all memory, which also waits for the global loads of the
// next chunk that the scan keeps in flight (the same reason gfx11 has gw_lds_barrier).  gfx12: wait for this wave's LDS accesses
// (DScnt), then the barrier; the compiler still waits for each load before its first use.
template<bool LB> __device__ __forceinline__ void gw12_barrier() {
#if defined(STRATA_GDN_WMMA12)
    if (LB) {
        __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
        __builtin_amdgcn_s_barrier();
        __asm__ volatile("" ::: "memory");
    } else {
        __syncthreads();
    }
#else
    __syncthreads();
#endif
}
__device__ __forceinline__ gw_h8 gw_ld8(const _Float16* p) { return *reinterpret_cast<const gw_h8*>(p); }   // 16 bytes of LDS

// The causal conv + SiLU + q/k L2 norm (gdn_conv_l2_kernel's arithmetic) with the result written as FP16: half the traffic of
// the FP32 h in the conv and in both chunked kernels.  One block per (head of 128 channels, tile of 64 tokens).
__global__ void __launch_bounds__(128) gdn_conv_l2_h16_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, _Float16* __restrict__ h, int64_t T,
                                                              float eps, int64_t qkv_ld = C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * qkv_ld + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool norm = blockIdx.x < 2 * HK;   // q and k heads; v channels are not normalised
    __shared__ float part[16][4];
    for (int64_t tb = t0; tb < t1; tb += 16) {
        const int n = (int) (t1 - tb < 16 ? t1 - tb : 16);
        float val[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            val[j] = 0.0f;
            if (j < n) {
                const float x = qkv[(tb + j) * qkv_ld + c];
                const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
                val[j] = s / (1.0f + __expf(-s));
                v0 = v1; v1 = v2; v2 = x;
            }
        }
        if (norm) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float sq = val[j] * val[j];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o);
                if ((threadIdx.x & 31) == 0) part[j][threadIdx.x >> 5] = sq;
            }
            gw12_barrier<true>();
#pragma unroll
            for (int j = 0; j < 16; ++j) val[j] *= rsqrtf(part[j][0] + part[j][1] + part[j][2] + part[j][3] + eps);
            gw12_barrier<true>();
        }
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (j < n) h[(tb + j) * C + c] = (_Float16) val[j];
    }
}


// R9700 Phase 15: 1-wave-per-head (32 lanes x 4 ch = 128 ch) vectorized conv1d + SiLU + L2 norm -> FP16.
// 4 heads per 128-thread CTA, float4 global load, uint2 (4x FP16) global store, ZERO barriers, ZERO LDS!
template <bool IN_BF16 = false>
__global__ void __launch_bounds__(128) gdn_conv_l2_h16_r9700_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                                                    const float* __restrict__ w, _Float16* __restrict__ h,
                                                                    int64_t T, float eps, int64_t qkv_ld = C) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = (int) blockIdx.x * 4 + wave;
    if (head >= C / 128) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    const int c4 = head * 32 + lane;
    const int c0 = c4 * 4;
    const float4 ww0 = reinterpret_cast<const float4*>(w)[c0 + 0];
    const float4 ww1 = reinterpret_cast<const float4*>(w)[c0 + 1];
    const float4 ww2 = reinterpret_cast<const float4*>(w)[c0 + 2];
    const float4 ww3 = reinterpret_cast<const float4*>(w)[c0 + 3];
    auto load_q4 = [&](int64_t t) -> float4 {
        if (t >= 0) {
            if constexpr (IN_BF16) {
                const uint2 u = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(qkv) + t * qkv_ld)[c4];
                return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                                   __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
            }
            return reinterpret_cast<const float4*>(qkv + t * qkv_ld)[c4];
        }
        const int hi = (int) (t + 3);
        return make_float4(hist[(c0 + 0) * 3 + hi], hist[(c0 + 1) * 3 + hi],
                           hist[(c0 + 2) * 3 + hi], hist[(c0 + 3) * 3 + hi]);
    };
    float4 v0 = load_q4(t0 - 3);
    float4 v1 = load_q4(t0 - 2);
    float4 v2 = load_q4(t0 - 1);
    const bool norm = head < 2 * HK;
    for (int64_t t = t0; t < t1; ++t) {
        const float4 x = load_q4(t);
        const float s0 = fmaf(x.x, ww0.w, fmaf(v2.x, ww0.z, fmaf(v1.x, ww0.y, v0.x * ww0.x)));
        const float s1 = fmaf(x.y, ww1.w, fmaf(v2.y, ww1.z, fmaf(v1.y, ww1.y, v0.y * ww1.x)));
        const float s2 = fmaf(x.z, ww2.w, fmaf(v2.z, ww2.z, fmaf(v1.z, ww2.y, v0.z * ww2.x)));
        const float s3 = fmaf(x.w, ww3.w, fmaf(v2.w, ww3.z, fmaf(v1.w, ww3.y, v0.w * ww3.x)));
        float y0 = s0 / (1.0f + __expf(-s0));
        float y1 = s1 / (1.0f + __expf(-s1));
        float y2 = s2 / (1.0f + __expf(-s2));
        float y3 = s3 / (1.0f + __expf(-s3));
        v0 = v1; v1 = v2; v2 = x;
        if (norm) {
            float sq = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o);
            const float inv = rsqrtf(sq + eps);
            y0 *= inv; y1 *= inv; y2 *= inv; y3 *= inv;
        }
        _Float16 h4[4] = {(_Float16) y0, (_Float16) y1, (_Float16) y2, (_Float16) y3};
        uint2 u;
        __builtin_memcpy(&u, h4, 8);
        reinterpret_cast<uint2*>(h + t * C)[c4] = u;
    }
}

// R9700 Phase 15: 1-wave-per-(qh, ch) GDN chunk prep (4 waves/CTA).
// Computes kk = K*K^T and qk = Q*K^T ONCE per (qh, ch) and reuses them for both V-heads (vpk = 0..GW_VPK-1),
// halving DRAM reads and WMMA ops vs stock gdn_w12_prep_kernel with ZERO workgroup barriers and 0-ULP!
template<bool H16>
__global__ void __launch_bounds__(128) gdn_w12_prep_r9700_kernel(const float* __restrict__ hf, const _Float16* __restrict__ hh,
                                                                 const float* __restrict__ gate, const float* __restrict__ beta,
                                                                 _Float16* __restrict__ tp, int64_t T) {
    __shared__ float sa[4][GW_CK * GW_CK], sg[4][GW_CK], sb[4][GW_CK];
    const int qh = (int) blockIdx.x;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    const int64_t ch = (int64_t) blockIdx.y * 4 + w;
    if (ch >= nch) return;
    const int64_t t0 = ch * GW_CK;
    gw_f8 kk = {}, qk = {};
    {
        const bool ok = t0 + c < T;
        const float* ht = hf + (ok ? t0 + c : 0) * C;
        const _Float16* hth = hh + (ok ? t0 + c : 0) * C;
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            gw_h8 ka, qa;
            if (H16) {
                ka = *reinterpret_cast<const gw_h8*>(hth + HK * S + qh * S + 16 * j + 8 * hi);
                qa = *reinterpret_cast<const gw_h8*>(hth + qh * S + 16 * j + 8 * hi);
                if (!ok) { ka = gw_h8{}; qa = gw_h8{}; }
            } else {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const gw_f4 k4 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + 16 * j + 8 * hi + 4 * i);
                    const gw_f4 q4 = *reinterpret_cast<const gw_f4*>(ht + qh * S + 16 * j + 8 * hi + 4 * i);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        ka[4 * i + e] = (_Float16) (ok ? k4[e] : 0.0f);
                        qa[4 * i + e] = (_Float16) (ok ? q4[e] : 0.0f);
                    }
                }
            }
            kk = gw_mma12(ka, ka, kk);
            qk = gw_mma12(qa, ka, qk);
        }
    }
#pragma unroll
    for (int vpk = 0; vpk < GW_VPK; ++vpk) {
        const int vh = qh + vpk * HK;
        if (l < GW_CK) {
            const bool ok = t0 + l < T;
            float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
#pragma unroll
            for (int o = 1; o < GW_CK; o <<= 1) {
                const float u = __shfl_up(g, o, GW_CK);
                if (l >= o) g += u;
            }
            sg[w][l] = g;
            sb[w][l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
        }
#if defined(STRATA_GDN_WMMA12)
        __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
#else
        __syncwarp();
#endif
        _Float16* out = tp + (ch * HV + vh) * (2 * GW_CK * GW_CK);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 8 * hi + v;
            const float eg = __expf(sg[w][t] - sg[w][c]);
            sa[w][t * GW_CK + c] = c < t ? sb[w][t] * eg * kk[v] : 0.0f;
            out[GW_CK * GW_CK + t * GW_CK + c] = (_Float16) (c <= t ? eg * qk[v] : 0.0f);
        }
#if defined(STRATA_GDN_WMMA12)
        __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
#else
        __syncwarp();
#endif
        if (l < GW_CK) {
            float tc[GW_CK];
#pragma unroll
            for (int t = 0; t < GW_CK; ++t) {
                float v = t == c ? 1.0f : 0.0f;
#pragma unroll
                for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * GW_CK + k], tc[k], v);
                tc[t] = v;
                out[t * GW_CK + c] = (_Float16) v;
            }
        }
    }
}

// H16: h is the FP16 conv output of gdn_conv_l2_h16_kernel (the matrix-core operands are FP16 anyway; v keeps 11 bits, the
// same rounding the y operand takes a step later), else the FP32 h of gdn_conv.
template<bool H16>
__global__ void __launch_bounds__(32 * GW_VPK) gdn_w12_prep_kernel(const float* __restrict__ hf, const _Float16* __restrict__ hh,
                                                                const float* __restrict__ gate,
                                                                const float* __restrict__ beta, _Float16* __restrict__ tp,
                                                                int64_t T) {
    __shared__ float sa[GW_VPK][GW_CK * GW_CK], sg[GW_VPK][GW_CK], sb[GW_VPK][GW_CK];
    const int qh = blockIdx.x, ch = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int vh = qh + w * HK;
    const int64_t t0 = (int64_t) ch * GW_CK;
    gw_f8 kk = {}, qk = {};   // k_t.k_i and q_t.k_i (lane: column i = c, rows t = 8 * hi + v)
    {
        const bool ok = t0 + c < T;   // past the end: zero rows
        const float* ht = hf + (ok ? t0 + c : 0) * C;
        const _Float16* hth = hh + (ok ? t0 + c : 0) * C;
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            gw_h8 ka, qa;
            if (H16) {
                ka = *reinterpret_cast<const gw_h8*>(hth + HK * S + qh * S + 16 * j + 8 * hi);
                qa = *reinterpret_cast<const gw_h8*>(hth + qh * S + 16 * j + 8 * hi);
                if (!ok) { ka = gw_h8{}; qa = gw_h8{}; }
            } else {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const gw_f4 k4 = *reinterpret_cast<const gw_f4*>(ht + HK * S + qh * S + 16 * j + 8 * hi + 4 * i);
                    const gw_f4 q4 = *reinterpret_cast<const gw_f4*>(ht + qh * S + 16 * j + 8 * hi + 4 * i);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        ka[4 * i + e] = (_Float16) (ok ? k4[e] : 0.0f);
                        qa[4 * i + e] = (_Float16) (ok ? q4[e] : 0.0f);
                    }
                }
            }
            kk = gw_mma12(ka, ka, kk);   // B = K^T: lane i holds column i of K^T = row i of K, the A operand itself
            qk = gw_mma12(qa, ka, qk);
        }
    }
    if (l < GW_CK) {   // past the end: gate 0, beta 0
        const bool ok = t0 + l < T;
        float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < GW_CK; o <<= 1) {
            const float u = __shfl_up(g, o, GW_CK);
            if (l >= o) g += u;
        }
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
    }
    gw12_barrier<true>();
    _Float16* out = tp + ((int64_t) ch * HV + vh) * (2 * GW_CK * GW_CK);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = 8 * hi + v;
        const float eg = __expf(sg[w][t] - sg[w][c]);
        sa[w][t * GW_CK + c] = c < t ? sb[w][t] * eg * kk[v] : 0.0f;
        out[GW_CK * GW_CK + t * GW_CK + c] = (_Float16) (c <= t ? eg * qk[v] : 0.0f);
    }
    gw12_barrier<true>();
    if (l < GW_CK) {   // lane c: column c of T = (I + A)^-1 by forward substitution
        float tc[GW_CK];
#pragma unroll
        for (int t = 0; t < GW_CK; ++t) {
            float v = t == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * GW_CK + k], tc[k], v);
            tc[t] = v;
            out[t * GW_CK + c] = (_Float16) v;
        }
    }
}

// gw_load / gw_touch for the FP16 h (a thread's 8 channels of k, q, v are one 16-byte load each)
__device__ __forceinline__ void gw12_load16(GwChunk& in, const _Float16* __restrict__ hh, const float* __restrict__ gate,
                                            const float* __restrict__ beta, const unsigned* __restrict__ tp, int64_t t0, int64_t T,
                                            int vh, int qh) {
    const int t = threadIdx.x >> 4, r = (threadIdx.x & 15) * 8;
    const _Float16* ht = hh + std::min<int64_t>(t0 + t, T - 1) * C;
    in.tp = tp[((t0 / GW_CK) * HV + vh) * (GW_CK * GW_CK) + threadIdx.x];
    const gw_h8 k = *reinterpret_cast<const gw_h8*>(ht + HK * S + qh * S + r);
    const gw_h8 q = *reinterpret_cast<const gw_h8*>(ht + qh * S + r);
    const gw_h8 v = *reinterpret_cast<const gw_h8*>(ht + 2 * HK * S + vh * S + r);
    in.k0 = gw_f4{(float) k[0], (float) k[1], (float) k[2], (float) k[3]};
    in.k1 = gw_f4{(float) k[4], (float) k[5], (float) k[6], (float) k[7]};
    in.q0 = gw_f4{(float) q[0], (float) q[1], (float) q[2], (float) q[3]};
    in.q1 = gw_f4{(float) q[4], (float) q[5], (float) q[6], (float) q[7]};
    in.v0 = gw_f4{(float) v[0], (float) v[1], (float) v[2], (float) v[3]};
    in.v1 = gw_f4{(float) v[4], (float) v[5], (float) v[6], (float) v[7]};
    if (threadIdx.x < GW_CK) {
        const int64_t tl = std::min<int64_t>(t0 + threadIdx.x, T - 1);
        in.g = gate[tl * HV + vh];
        in.b = beta[tl * HV + vh];
    }
}
__device__ __forceinline__ unsigned gw12_touch16(const _Float16* __restrict__ hh, const float* __restrict__ z, int64_t t0, int64_t T,
                                                 int vh, int qh) {
    const int t = threadIdx.x >> 4, part = threadIdx.x & 15, kind = part >> 2;
    if (t0 + t >= T) return 0u;
    if (kind == 3) return __float_as_uint((z + (t0 + t) * HV * S + vh * S)[32 * (part & 3)]);
    const _Float16* p = kind == 0 ? hh + (t0 + t) * C + HK * S + qh * S
                      : kind == 1 ? hh + (t0 + t) * C + qh * S
                                  : hh + (t0 + t) * C + 2 * HK * S + vh * S;
    return *reinterpret_cast<const unsigned*>(p + 64 * (part & 1));   // 256 bytes of FP16: two lines
}

template<bool LB, bool H16>
__global__ void __launch_bounds__(GW_NW * 32) gdn_w12_scan_kernel(float* __restrict__ state, const float* __restrict__ hf,
                                                                  const _Float16* __restrict__ hh,
                                                                  const float* __restrict__ gate, const float* __restrict__ beta,
                                                                  const float* __restrict__ z, const float* __restrict__ gamma,
                                                                  const unsigned* __restrict__ tp, float eps,
                                                                  uint16_t* __restrict__ y16, int64_t T, int64_t ld16) {
    __shared__ __attribute__((aligned(16))) _Float16 sk[GW_CK * GW_KP], sq[GW_CK * GW_KP], skt[S * GW_CK],
        stp[2 * GW_CK * GW_CK];
    __shared__ __attribute__((aligned(16))) float sv[GW_CK * S], so[GW_CK * S], sn[GW_CK * GW_NW];
    __shared__ float sg[GW_CK], sb[GW_CK], sgam[S];
    const _Float16 *st_ = stp, *sp_ = stp + GW_CK * GW_CK;   // T, P
    const int vh = blockIdx.x, qh = vh % HK, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;
    const int st = threadIdx.x >> 4, sr = (threadIdx.x & 15) * 8;
    const size_t rs = (size_t) HV * S;
    gw_f8 s[S / 16];   // the state: rows 16j + 8 * hi + v, column col
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = state[(size_t) (16 * j + 8 * hi + v) * rs + (size_t) vh * S + col];
    if (threadIdx.x < S) sgam[threadIdx.x] = gamma[threadIdx.x];
    const float out_scale = rsqrtf((float) S);
    GwChunk cur;
    if (H16) gw12_load16(cur, hh, gate, beta, tp, 0, T, vh, qh); else gw_load(cur, hf, gate, beta, tp, 0, T, vh, qh);
    unsigned touched = 0;
    gw_f4 z0 = {}, z1 = {};
    auto store_rows = [&](int64_t c0) {
        if (c0 + st >= T) return;
        const float* o = &so[st * S + sr];
        gw_h8 r;
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = (_Float16) (o[i] * sigm(i < 4 ? z0[i] : z1[i - 4]));
        *reinterpret_cast<uint4*>(y16 + (c0 + st) * ld16 + vh * S + sr) = __builtin_bit_cast(uint4, r);
    };
    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
        {   // stage this chunk
            gw_h8 kh, qq;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                kh[i] = (_Float16) (i < 4 ? cur.k0[i] : cur.k1[i - 4]);
                qq[i] = (_Float16) (i < 4 ? cur.q0[i] : cur.q1[i - 4]);
                skt[(sr + i) * GW_CK + st] = kh[i];
            }
            *reinterpret_cast<uint4*>(&sk[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh);
            *reinterpret_cast<uint4*>(&sq[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq);
            *reinterpret_cast<gw_f4*>(&sv[st * S + sr]) = cur.v0;
            *reinterpret_cast<gw_f4*>(&sv[st * S + sr + 4]) = cur.v1;
            reinterpret_cast<unsigned*>(stp)[threadIdx.x] = cur.tp;
            if (threadIdx.x < GW_CK) {   // past the end: gate 0, beta 0
                const bool ok = t0 + l < T;
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < GW_CK; o <<= 1) {
                    const float u = __shfl_up(g, o, GW_CK);
                    if (l >= o) g += u;
                }
                sg[l] = g;
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + GW_CK < T) {
            if (H16) gw12_load16(cur, hh, gate, beta, tp, t0 + GW_CK, T, vh, qh);
            else gw_load(cur, hf, gate, beta, tp, t0 + GW_CK, T, vh, qh);
        }
        const unsigned touch_now = H16 ? gw12_touch16(hh, z, t0 + GW_AHEAD * GW_CK, T, vh, qh)
                                       : gw_touch(hf, z, t0 + GW_AHEAD * GW_CK, T, vh, qh);
        gw12_barrier<LB>();   // (1) this chunk staged; the previous chunk's norm in so
        if (t0 > 0) store_rows(t0 - GW_CK);
        __asm__ volatile("" ::"v"(touched));
        touched = touch_now;
        {
            const int64_t tz = std::min<int64_t>(t0 + st, T - 1);
            z0 = *reinterpret_cast<const gw_f4*>(z + tz * HV * S + vh * S + sr);
            z1 = *reinterpret_cast<const gw_f4*>(z + tz * HV * S + vh * S + sr + 4);
        }
        gw_f8 x = {}, qs = {};   // K S0 and Q S0, this wave's columns
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            const gw_h8 b = gw_acc_to_b12(s[j]);
            x = gw_mma12(gw_ld8(sk + c * GW_KP + 16 * j + 8 * hi), b, x);
            qs = gw_mma12(gw_ld8(sq + c * GW_KP + 16 * j + 8 * hi), b, qs);
        }
        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 8 * hi + v;
            y[v] = sb[t] * (sv[t * S + col] - __expf(sg[t]) * x[v]);
        }
        const gw_f8 d = gw_mma12(gw_ld8(st_ + c * GW_CK + 8 * hi), gw_acc_to_b12(y), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sg[8 * hi + v]) * qs[v];
        o = gw_mma12(gw_ld8(sp_ + c * GW_CK + 8 * hi), gw_acc_to_b12(d), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= out_scale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1) p += __shfl_xor(p, m);
            if (c == 0) sn[(8 * hi + v) * GW_NW + w] = p;
        }
        const float gl = sg[GW_CK - 1];
        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sg[8 * hi + v]) * d[v];
        const gw_h8 db = gw_acc_to_b12(dd);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < S / 16; ++j) s[j] = gw_mma12(gw_ld8(skt + (16 * j + c) * GW_CK + 8 * hi), db, s[j] * eg);
        gw12_barrier<LB>();   // (2) the sums of o^2
        const float g_col = sgam[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 8 * hi + v;
            const gw_f4 n0 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW]), n1 = *reinterpret_cast<const gw_f4*>(&sn[t * GW_NW + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            so[t * S + col] = o[v] * rsqrtf(ss * (1.0f / S) + eps) * g_col;
        }
    }
    __asm__ volatile("" ::"v"(touched));
    gw12_barrier<LB>();
    store_rows((T - 1) / GW_CK * GW_CK);
    __asm__ volatile("" : "+s"(state));
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) state[(size_t) (16 * j + 8 * hi + v) * rs + (size_t) vh * S + col] = s[j][v];
}


// STRATA_R9700_Q4 (gfx1201, fast mode): split each head across NBLK (2 -> 64 blocks = all 64 CUs; 4 -> 128 blocks = 2 CTAs/CU)
// with 1 barrier/chunk, ~17-20 KiB LDS, no z reads in scan, compact gw_h8 register staging, followed by zero-LDS warp4 in-place norm!
template<int NBLK>
struct GwSplitChunk {
    gw_h8 k[NBLK], q[NBLK], v;
    unsigned tp[NBLK];
    float g, b;
};

template<int NBLK>
__device__ __forceinline__ void gw12_load16_split(GwSplitChunk<NBLK>& in, const _Float16* __restrict__ hh,
                                                  const float* __restrict__ gate, const float* __restrict__ beta,
                                                  const unsigned* __restrict__ tp, int64_t t0, int64_t T,
                                                  int vh, int qh, int col0) {
    constexpr int NT = (GW_NW / NBLK) * 32;
    constexpr int COLS = S / NBLK;
    constexpr int VSEG = COLS / 8;
    const int tid = threadIdx.x;
#pragma unroll
    for (int rep = 0; rep < NBLK; ++rep) {
        const int idx = tid + rep * NT;
        const int st = idx >> 4, sr = (idx & 15) * 8;
        const _Float16* ht = hh + std::min<int64_t>(t0 + st, T - 1) * C;
        in.tp[rep] = tp[((t0 / GW_CK) * HV + vh) * (GW_CK * GW_CK) + idx];
        in.k[rep] = *reinterpret_cast<const gw_h8*>(ht + HK * S + qh * S + sr);
        in.q[rep] = *reinterpret_cast<const gw_h8*>(ht + qh * S + sr);
    }
    const int vt = tid / VSEG, vr = (tid % VSEG) * 8;
    const _Float16* hv = hh + std::min<int64_t>(t0 + vt, T - 1) * C;
    in.v = *reinterpret_cast<const gw_h8*>(hv + 2 * HK * S + vh * S + col0 + vr);
    if (tid < GW_CK) {
        const int64_t tl = std::min<int64_t>(t0 + tid, T - 1);
        in.g = gate[tl * HV + vh];
        in.b = beta[tl * HV + vh];
    }
}

template<int NBLK, bool LB>
__global__ void __launch_bounds__((GW_NW / NBLK) * 32, 2)
gdn_w12_scan_split_r9700_kernel(float* __restrict__ state, const _Float16* __restrict__ hh,
                                const float* __restrict__ gate, const float* __restrict__ beta,
                                const unsigned* __restrict__ tp, uint16_t* __restrict__ y16,
                                int64_t T, int64_t ld16) {
#if defined(STRATA_GDN_WMMA12)
    constexpr int NW = GW_NW / NBLK;
    constexpr int NT = NW * 32;
    constexpr int COLS = S / NBLK;
    constexpr int VSEG = COLS / 8;
    constexpr int SKT_LD = GW_CK + 8;   // 24 halves (48B = 12 banks) -> 0-way bank conflicts!
    constexpr int SV_LD = COLS + 8;     // 72 halves (144B) -> 0-way bank conflicts & half LDS!
    __shared__ __attribute__((aligned(16))) _Float16 sk[GW_CK * GW_KP], sq[GW_CK * GW_KP], skt[S * SKT_LD],
        stp[2 * GW_CK * GW_CK], so16[2][GW_CK * COLS], sv[GW_CK * SV_LD];
    __shared__ float sg[GW_CK], sb[GW_CK], se[GW_CK], sde[GW_CK];
    const _Float16 *st_ = stp, *sp_ = stp + GW_CK * GW_CK;
    const int vh = blockIdx.x, qh = vh % HK, cb = blockIdx.y, col0 = cb * COLS;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, c = l & 15, hi = l >> 4;
    const int local_col = 16 * w + c;
    const int col = col0 + local_col;
    const int vt = tid / VSEG, vr = (tid % VSEG) * 8;
    const size_t rs = (size_t) HV * S;

    gw_f8 s[S / 16];
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = state[(size_t) (16 * j + 8 * hi + v) * rs + (size_t) vh * S + col];

    const float out_scale = rsqrtf((float) S);
    GwSplitChunk<NBLK> cur;
    gw12_load16_split<NBLK>(cur, hh, gate, beta, tp, 0, T, vh, qh, col0);

    auto store_o_rows = [&](int64_t c0, int bidx) {
        if (c0 + vt >= T) return;
        *reinterpret_cast<uint4*>(y16 + (c0 + vt) * ld16 + vh * S + col0 + vr) =
            *reinterpret_cast<const uint4*>(&so16[bidx][vt * COLS + vr]);
    };

    for (int64_t t0 = 0; t0 < T; t0 += GW_CK) {
        {
#pragma unroll
            for (int rep = 0; rep < NBLK; ++rep) {
                const int idx = tid + rep * NT;
                const int st = idx >> 4, sr = (idx & 15) * 8;
                const gw_h8 kh = cur.k[rep];
                const gw_h8 qq = cur.q[rep];
#pragma unroll
                for (int i = 0; i < 8; ++i) skt[(sr + i) * SKT_LD + st] = kh[i];
                *reinterpret_cast<uint4*>(&sk[st * GW_KP + sr]) = __builtin_bit_cast(uint4, kh);
                *reinterpret_cast<uint4*>(&sq[st * GW_KP + sr]) = __builtin_bit_cast(uint4, qq);
                reinterpret_cast<unsigned*>(stp)[idx] = cur.tp[rep];
            }
            *reinterpret_cast<uint4*>(&sv[vt * SV_LD + vr]) = __builtin_bit_cast(uint4, cur.v);
            if (tid < GW_CK) {
                const bool ok = t0 + l < T;
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < GW_CK; o <<= 1) {
                    const float u = __shfl_up(g, o, GW_CK);
                    if (l >= o) g += u;
                }
                const float gl = __shfl(g, GW_CK - 1, GW_CK);
                sg[l] = g;
                se[l] = __expf(g);
                sde[l] = __expf(gl - g);
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + GW_CK < T)
            gw12_load16_split<NBLK>(cur, hh, gate, beta, tp, t0 + GW_CK, T, vh, qh, col0);
        const int cur_buf = (int) ((t0 / GW_CK) & 1);
        gw12_barrier<LB>();   // SINGLE barrier per chunk! (stages sk/sq/sv/stp AND publishes previous chunk's so16[cur_buf^1]!)
        if (t0 > 0) store_o_rows(t0 - GW_CK, cur_buf ^ 1);

        gw_f8 x = {}, qs = {};
#pragma unroll
        for (int j = 0; j < S / 16; ++j) {
            const gw_h8 b = gw_acc_to_b12(s[j]);
            x = gw_mma12(gw_ld8(sk + c * GW_KP + 16 * j + 8 * hi), b, x);
            qs = gw_mma12(gw_ld8(sq + c * GW_KP + 16 * j + 8 * hi), b, qs);
        }
        gw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 8 * hi + v;
            y[v] = sb[t] * ((float) sv[t * SV_LD + local_col] - se[t] * x[v]);
        }
        const gw_f8 d = gw_mma12(gw_ld8(st_ + c * GW_CK + 8 * hi), gw_acc_to_b12(y), gw_f8{});
        gw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = se[8 * hi + v] * qs[v];
        o = gw_mma12(gw_ld8(sp_ + c * GW_CK + 8 * hi), gw_acc_to_b12(d), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) so16[cur_buf][(8 * hi + v) * COLS + local_col] = (_Float16) (o[v] * out_scale);

        gw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = sde[8 * hi + v] * d[v];
        const gw_h8 db = gw_acc_to_b12(dd);
        const float eg = se[GW_CK - 1];
#pragma unroll
        for (int j = 0; j < S / 16; ++j) s[j] = gw_mma12(gw_ld8(skt + (16 * j + c) * SKT_LD + 8 * hi), db, s[j] * eg);
#if defined(STRATA_Q4_LITE)
        gw12_barrier<LB>();   // #12538: finish reading sk/sq/skt/stp/sv/sg/se/sde/sb before next chunk overwrites LDS
#endif
    }
    gw12_barrier<LB>();
    {
        const int64_t last_c0 = (T - 1) / GW_CK * GW_CK;
        store_o_rows(last_c0, (int) ((last_c0 / GW_CK) & 1));
    }
    __asm__ volatile("" : "+s"(state));
#pragma unroll
    for (int j = 0; j < S / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) state[(size_t) (16 * j + 8 * hi + v) * rs + (size_t) vh * S + col] = s[j][v];
#else
    (void) state; (void) hh; (void) gate; (void) beta; (void) tp; (void) y16; (void) T; (void) ld16;
    __builtin_trap();
#endif
}

__global__ void gdn_conv_hist_bf16_kernel(float* __restrict__ hist, const uint16_t* __restrict__ qkv, int64_t T, int64_t qkv_ld = C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? __uint_as_float((uint32_t) qkv[t * qkv_ld + c] << 16) : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}

template <bool OUT_BF16 = false, bool Z_BF16 = false>
__global__ void __launch_bounds__(256, 4)
gdn_out_norm_warp4_h16_inplace_r9700_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                            float eps, uint16_t* __restrict__ y16, int64_t ld16, int64_t z_ld = HV * S) {
    const int head = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int64_t t = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 4;
    const size_t o16 = (size_t) t * ld16 + (size_t) head * S + c0;
    const size_t oz = (size_t) t * z_ld + (size_t) head * S + c0;
    const uint2 h4 = *reinterpret_cast<const uint2*>(y16 + o16);
    _Float16 hs[4];
    __builtin_memcpy(hs, &h4, 8);
    const float o0 = (float) hs[0], o1 = (float) hs[1], o2 = (float) hs[2], o3 = (float) hs[3];
    float4 zv;
    if constexpr (Z_BF16) {
        const uint2 zu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(z) + oz);
        zv = make_float4(__uint_as_float(zu.x << 16), __uint_as_float(zu.x & 0xffff0000u),
                         __uint_as_float(zu.y << 16), __uint_as_float(zu.y & 0xffff0000u));
    } else {
        zv = *reinterpret_cast<const float4*>(z + oz);
    }
    const float4 gv = *reinterpret_cast<const float4*>(gamma + c0);
    float sq = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m);
    const float rn = rsqrtf(sq * (1.0f / (float) S) + eps);
    const float y0 = o0 * rn * gv.x * sigm(zv.x);
    const float y1 = o1 * rn * gv.y * sigm(zv.y);
    const float y2 = o2 * rn * gv.z * sigm(zv.z);
    const float y3 = o3 * rn * gv.w * sigm(zv.w);
    if constexpr (OUT_BF16) {
        const uint16_t b0 = bf(y0), b1 = bf(y1), b2 = bf(y2), b3 = bf(y3);
        *reinterpret_cast<uint2*>(y16 + o16) = make_uint2((uint32_t) b0 | ((uint32_t) b1 << 16),
                                                          (uint32_t) b2 | ((uint32_t) b3 << 16));
    } else {
        hs[0] = (_Float16) y0; hs[1] = (_Float16) y1; hs[2] = (_Float16) y2; hs[3] = (_Float16) y3;
        uint2 out4;
        __builtin_memcpy(&out4, hs, 8);
        *reinterpret_cast<uint2*>(y16 + o16) = out4;
    }
}
