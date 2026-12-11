// FITQ 1.0 routed experts: table builder, SiLU, scatter, split, and uniform-code grouped kernels (8 codes).
#include "qwen35_inputs.cuh"
#include "fitq_grouped.cuh"
#include "fitq_moe_u1.cuh"
#include "fitq_moe_w3.cuh"

namespace tf_fitq {
constexpr int MOE_TABLE_THREADS = 1024;
}  // namespace tf_fitq

using tf_fitq::MoePlan;
using tf_fitq::MoeSide;

// One block: builds gate_up and down segment tables plus tok and sidx rows from router plan items.
extern "C" __global__ void __launch_bounds__(tf_fitq::MOE_TABLE_THREADS) tf_fitq_moe_table(MoePlan p, MoeSide gu, MoeSide dn) {
    const int live = min(p.counts[0], p.nitems);
    int base_gu = 0, base_dn = 0;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool real = i < live && e >= 0 && e < p.experts && cnt > 0;
        int tot_gu, tot_dn;
        const int u_gu = base_gu + tf_fitq::moe_scan(real ? gu.n128 / 128 : 0, &tot_gu);
        const int u_dn = base_dn + tf_fitq::moe_scan(real ? dn.n128 / 128 : 0, &tot_dn);
        base_gu += tot_gu;
        base_dn += tot_dn;
        if (i >= p.nitems) continue;
        const int n = real ? cnt : 0;
        tf_fitq::moe_seg(gu.segs[i], gu, real ? gu.w + e : nullptr, n, p.tok + first, 0, first, u_gu);
        tf_fitq::moe_seg(dn.segs[i], dn, real ? dn.w + e : nullptr, n, nullptr, first, first, u_dn);
        for (int j = 0; j < cnt; ++j) {
            p.tok[first + j] = real ? p.members[first + j] / p.slots : 0;
            p.sidx[first + j] = real ? e : 0;
        }
    }
}

// bf16(silu(gate) * up) of sorted pair rows: gate = h[r][0, I), up = h[r][I, 2I).
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_act(const __nv_bfloat16* H, int ldh, int I, __nv_bfloat16* OUT, int ldo) {
    const __nv_bfloat16* g = H + size_t(blockIdx.x) * ldh;
    __nv_bfloat16* o = OUT + size_t(blockIdx.x) * ldo;
    for (int c = threadIdx.x * 4; c < I; c += blockDim.x * 4) *reinterpret_cast<uint2*>(o + c) = tf_q35::mlp_act4(g, g + I, c);
}

// Sorted pair bf16 row widened into its pair's fp32 row: y[members[r]] = h[r]; skipped experts untouched.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_out(const uint16_t* H, int ldh, int D, const int* members, const int* picks,
                                                                  int experts, float* Y, int ldy) {
    const int p = members[blockIdx.x];
    const int e = picks[p];
    if (e < 0 || e >= experts) return;
    const uint16_t* h = H + size_t(blockIdx.x) * ldh;
    float* y = Y + size_t(p) * ldy;
    for (int c = threadIdx.x * 4; c < D; c += blockDim.x * 4) {
        const uint2 v = *reinterpret_cast<const uint2*>(h + c);
        *reinterpret_cast<float4*>(y + c) = make_float4(tf_fitq::bf2f_bits(uint16_t(v.x)), tf_fitq::bf2f_bits(uint16_t(v.x >> 16)),
                                                        tf_fitq::bf2f_bits(uint16_t(v.y)), tf_fitq::bf2f_bits(uint16_t(v.y >> 16)));
    }
}

// Mixed-code layer plan split by per-side expert code group (up to MIX_MAX groups per side).
extern "C" __global__ void __launch_bounds__(1024) tf_fitq_moe_split(MoePlan p, const uint8_t* gu_of, int ngu, const uint8_t* dn_of,
                                                                     int ndn, int* out_items, int* out_counts, int stride) {
    const int live = min(p.counts[0], p.nitems);
    for (int sd = 0; sd < 2; ++sd) {
        const uint8_t* of = sd ? dn_of : gu_of;
        const int ng = sd ? ndn : ngu;
        for (int g = 0; g < ng; ++g) {
            int* oi = out_items + size_t(sd * MIX_MAX + g) * stride * 3;
            int base = 0;
            for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
                const int i = i0 + threadIdx.x;
                int e = -1, first = 0, cnt = 0;
                if (i < live) {
                    e = p.items[3 * i];
                    first = p.items[3 * i + 1];
                    cnt = p.items[3 * i + 2];
                }
                const bool take = i < live && e >= 0 && e < p.experts && cnt > 0 && of[e] == g;
                int tot;
                const int before = base + tf_fitq::moe_scan(take ? 1 : 0, &tot);
                base += tot;
                if (take) {
                    oi[3 * before] = e;
                    oi[3 * before + 1] = first;
                    oi[3 * before + 2] = cnt;
                }
            }
            if (threadIdx.x == 0) {
                out_counts[2 * (sd * MIX_MAX + g)] = base;
                out_counts[2 * (sd * MIX_MAX + g) + 1] = 0;
            }
        }
    }
}

#define TF_FITQ_GX_LB __launch_bounds__(32 * tf_fitq::GX_WARPS)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define TF_FITQ_GX_LB_NIB __launch_bounds__(32 * tf_fitq::GX_WARPS)
#else
#define TF_FITQ_GX_LB_NIB __launch_bounds__(32 * tf_fitq::GX_WARPS, tf_fitq::GX_NIB_CTAS)
#endif

#define TF_FITQ_MOE_GX_P(NAME, DEC, LB, PIPE)                                                                          \
    extern "C" __global__ void LB tf_fitq_moe_gu_##NAME(MoePlan p, MoeSide gu) {                                       \
        tf_fitq::gx_body<tf_fitq::DEC, false, 0, false, tf_fitq::GX_WARPS, tf_fitq::GF_ROWS, PIPE>(p, gu, nullptr, 0); \
    }                                                                                                                  \
    extern "C" __global__ void LB tf_fitq_moe_dn_##NAME(MoePlan p, MoeSide dn, float* y, int ldy) {                    \
        tf_fitq::gx_body<tf_fitq::DEC, true, 0, false, tf_fitq::GX_WARPS, tf_fitq::GF_ROWS, PIPE>(p, dn, y, ldy);      \
    }                                                                                                                  \
    extern "C" __global__ void TF_FITQ_GX_LB tf_fitq_moe_gu_##NAME##_f512(MoePlan p, MoeSide gu, tf_fitq::GxFeed f) {  \
        tf_fitq::gx_body<tf_fitq::DEC, false, 512, false>(p, gu, nullptr, 0, f);                                       \
    }                                                                                                                  \
    extern "C" __global__ void TF_FITQ_GX_LB tf_fitq_moe_dn_##NAME##_f128(MoePlan p, MoeSide dn, float* y, int ldy,    \
                                                                          tf_fitq::GxFeed f) {                         \
        tf_fitq::gx_body<tf_fitq::DEC, true, 128, false>(p, dn, y, ldy, f);                                            \
    }
#define TF_FITQ_MOE_GX(NAME, DEC, LB) TF_FITQ_MOE_GX_P(NAME, DEC, LB, false)
TF_FITQ_MOE_GX(t2, SyAv4f4, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(t2p5, SyAvT2p5, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(t3, SyAvT3, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(t3p5, Fq10T3p5Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GX(t4, Fq10T4Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GX(t5, Fq10T5Gx, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(t6, Fq10T6Gx, TF_FITQ_GX_LB)
TF_FITQ_MOE_GX(plain8, T8, TF_FITQ_GX_LB)

#define TF_FITQ_MOE_GXV_P(NAME, DEC, LB, PIPE)                                                                         \
    extern "C" __global__ void LB tf_fitq_moe_guv_##NAME(MoePlan p, MoeSide gu) {                                      \
        tf_fitq::gx_vbody<tf_fitq::DEC, false, tf_fitq::GX_WARPS, PIPE>(p, gu, nullptr, 0);                            \
    }                                                                                                                  \
    extern "C" __global__ void LB tf_fitq_moe_dnv_##NAME(MoePlan p, MoeSide dn, float* y, int ldy) {                   \
        tf_fitq::gx_vbody<tf_fitq::DEC, true, tf_fitq::GX_WARPS, PIPE>(p, dn, y, ldy);                                 \
    }
#define TF_FITQ_MOE_GXV(NAME, DEC, LB) TF_FITQ_MOE_GXV_P(NAME, DEC, LB, false)
TF_FITQ_MOE_GXV(t2, SyAv4f4, TF_FITQ_GX_LB)
TF_FITQ_MOE_GXV(t2p5, SyAvT2p5, TF_FITQ_GX_LB)
TF_FITQ_MOE_GXV(t3, SyAvT3, TF_FITQ_GX_LB)
TF_FITQ_MOE_GXV(t3p5, Fq10T3p5Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GXV(t4, Fq10T4Gx, TF_FITQ_GX_LB_NIB)
TF_FITQ_MOE_GXV_P(t5, Fq10T5Gx, __launch_bounds__(32 * tf_fitq::GX_WARPS, 2), true)
TF_FITQ_MOE_GXV_P(t6, Fq10T6Gx, __launch_bounds__(32 * tf_fitq::GX_WARPS, 2), true)
TF_FITQ_MOE_GXV(plain8, T8, TF_FITQ_GX_LB)

// Plain8 verify instances with two k-tiles in flight per warp.
extern "C" __global__ void TF_FITQ_GX_LB tf_fitq_moe_guvp_plain8(MoePlan p, MoeSide gu) {
    tf_fitq::gx_vbody<tf_fitq::T8, false, tf_fitq::GX_WARPS, true>(p, gu, nullptr, 0);
}
extern "C" __global__ void TF_FITQ_GX_LB tf_fitq_moe_dnvp_plain8(MoePlan p, MoeSide dn, float* y, int ldy) {
    tf_fitq::gx_vbody<tf_fitq::T8, true, tf_fitq::GX_WARPS, true>(p, dn, y, ldy);
}

// 8-warp 1-row fed gate_up for split-trellis codes (t3p5..t6) and 8-warp unfed gate_up for t3.
#define TF_FITQ_MOE_GX8(NAME, DEC)                                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * tf_fitq::GX_WIDE_WARPS)                                          \
        tf_fitq_moe_gu8_##NAME##_f512(MoePlan p, MoeSide gu, tf_fitq::GxFeed f) {                                      \
        tf_fitq::gx_body<tf_fitq::DEC, false, 512, false, tf_fitq::GX_WIDE_WARPS, 1>(p, gu, nullptr, 0, f);            \
    }
TF_FITQ_MOE_GX8(t3p5, Fq10T3p5Gx)
TF_FITQ_MOE_GX8(t4, Fq10T4Gx)
TF_FITQ_MOE_GX8(t5, Fq10T5Gx)
TF_FITQ_MOE_GX8(t6, Fq10T6Gx)

extern "C" __global__ void __launch_bounds__(32 * tf_fitq::GX_WIDE_WARPS, 2) tf_fitq_moe_gu8_t3(MoePlan p, MoeSide gu) {
    tf_fitq::gx_body<tf_fitq::SyAvT3, false, 0, false, tf_fitq::GX_WIDE_WARPS>(p, gu, nullptr, 0);
}

// Parallel multi-CTA uniform-code prefill table builder (grid=18, block=256): 16 CTAs fill tok/sidx, 2 CTAs build gu/dn segs + live_out[2].
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_pre_table_uni(MoePlan p, MoeSide gu, MoeSide dn, int* live_out) {
    using namespace tf_fitq;
    const int live = min(p.counts[0], p.nitems);
    const int b = blockIdx.x;
    if (b < 16) {
        const int wid = b * (blockDim.x >> 5) + (threadIdx.x >> 5);
        const int nwarps = 16 * (blockDim.x >> 5);
        const int lane = threadIdx.x & 31;
        for (int i = wid; i < live; i += nwarps) {
            const int e = p.items[3 * i], first = p.items[3 * i + 1], cnt = p.items[3 * i + 2];
            const bool real = e >= 0 && e < p.experts && cnt > 0;
            for (int j = lane; j < cnt; j += 32) {
                p.tok[first + j] = real ? p.members[first + j] / p.slots : 0;
                p.sidx[first + j] = real ? e : 0;
            }
        }
        return;
    }
    const bool is_dn = (b == 17);
    const MoeSide& sd = is_dn ? dn : gu;
    const int per_u = sd.n128 / 128;
    int base = 0;
    for (int i0 = 0; i0 < p.nitems; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool take = i < live && e >= 0 && e < p.experts && cnt > 0;
        int tot;
        const int before = base + moe_scan(take ? 1 : 0, &tot);
        base += tot;
        if (take) {
            moe_seg(sd.segs[before], sd, sd.w + e, cnt, is_dn ? nullptr : (p.tok + first), is_dn ? first : 0, first, before * per_u);
        }
    }
    if (threadIdx.x == 0) live_out[is_dn ? 1 : 0] = base;
}


// ============================================================================
// Wave 5 MoE kernels: fused M=1 u1_gu_r2048 & u1_dn_kt8_act_r256, TOK=16 pre4
// tables/selfplan/kernels (M=2..256), and direct t6 gate_up (M=2..12).
// ============================================================================

namespace {

__device__ __forceinline__ void w5_rot2048_4w(const uint16_t* __restrict__ src, const uint32_t* __restrict__ isign,
                                              float* __restrict__ sm_f, int8_t* __restrict__ fx,
                                              float* __restrict__ famax, int* __restrict__ fsum,
                                              float* __restrict__ r_mx, int* __restrict__ r_sum) {
    using namespace tf_fitq;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, base = tid * 16;
    float x[16];
    {
        const uint4* p4 = reinterpret_cast<const uint4*>(src + base);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint4 u = __ldg(p4 + k);
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i]));
                x[8 * k + 2 * i + 1] = u2f(ww[i] & 0xFFFF0000u);
            }
        }
    }
    if (isign) {
        const uint32_t sw = __ldg(isign + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
#pragma unroll
    for (int h = 1; h < 16; h <<= 1)
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
            x[j] = fadd(y, fneg_if(x[j], up));
        }
    }
    float4* bsm4 = reinterpret_cast<float4*>(sm_f);
#pragma unroll
    for (int c = 0; c < 4; ++c) bsm4[(w * 4 + c) * 32 + lane] = make_float4(x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]);
    rbar(128);
    const float4 v0 = bsm4[(0 * 4 + w) * 32 + lane], v1 = bsm4[(1 * 4 + w) * 32 + lane];
    const float4 v2 = bsm4[(2 * 4 + w) * 32 + lane], v3 = bsm4[(3 * 4 + w) * 32 + lane];
    const float a0[4] = {v0.x, v0.y, v0.z, v0.w}, a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const float a2[4] = {v2.x, v2.y, v2.z, v2.w}, a3[4] = {v3.x, v3.y, v3.z, v3.w};
    float y0[4], y1[4], y2[4], y3[4], m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float p0 = fadd(a0[i], a1[i]), p1 = fsub(a0[i], a1[i]);
        const float p2 = fadd(a2[i], a3[i]), p3 = fsub(a2[i], a3[i]);
        y0[i] = fadd(p0, p2); y1[i] = fadd(p1, p3); y2[i] = fsub(p0, p2); y3[i] = fsub(p1, p3);
        const float f0 = fabsf(y0[i]), f1 = fabsf(y1[i]), f2 = fabsf(y2[i]), f3 = fabsf(y3[i]);
        m = fmaxf(m, f0 == f0 ? f0 : __int_as_float(0x7F800000));
        m = fmaxf(m, f1 == f1 ? f1 : __int_as_float(0x7F800000));
        m = fmaxf(m, f2 == f2 ? f2 : __int_as_float(0x7F800000));
        m = fmaxf(m, f3 == f3 ? f3 : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    rbar(128);
    const float amax = fmaxf(fmaxf(r_mx[0], r_mx[1]), fmaxf(r_mx[2], r_mx[3]));
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    auto q4 = [&](const float (&yv)[4], int dst_off) {
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            r[q] = f2u(fadd(fmul(bad ? 0.f : yv[q], s), 12582912.f));
            sum += int(int8_t(r[q] & 255u));
        }
        *reinterpret_cast<uint32_t*>(fx + dst_off) =
            __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    };
    const int off = lane * 16 + w * 4;
    q4(y0, 0 * 512 + off); q4(y1, 1 * 512 + off); q4(y2, 2 * 512 + off); q4(y3, 3 * 512 + off);
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(128);
    if (tid == 0) {
        *famax = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *fsum = r_sum[0] + r_sum[1] + r_sum[2] + r_sum[3];
    }
}

// FP32-input twin of w5_rot2048_4w (avoids separate f32->bf16 launch in decode/verify).
__device__ __forceinline__ void w5_rot2048_4w_f32(const float* __restrict__ src, const uint32_t* __restrict__ isign,
                                                  float* __restrict__ sm_f, int8_t* __restrict__ fx,
                                                  float* __restrict__ famax, int* __restrict__ fsum,
                                                  float* __restrict__ r_mx, int* __restrict__ r_sum) {
    using namespace tf_fitq;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, base = tid * 16;
    float x[16];
    {
        const float4* p4 = reinterpret_cast<const float4*>(src + base);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 u = __ldg(p4 + k);
            x[4 * k + 0] = u.x;
            x[4 * k + 1] = u.y;
            x[4 * k + 2] = u.z;
            x[4 * k + 3] = u.w;
        }
    }
    if (isign) {
        const uint32_t sw = __ldg(isign + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
#pragma unroll
    for (int h = 1; h < 16; h <<= 1)
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
            x[j] = fadd(y, fneg_if(x[j], up));
        }
    }
    float4* bsm4 = reinterpret_cast<float4*>(sm_f);
#pragma unroll
    for (int c = 0; c < 4; ++c) bsm4[(w * 4 + c) * 32 + lane] = make_float4(x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]);
    rbar(128);
    const float4 v0 = bsm4[(0 * 4 + w) * 32 + lane], v1 = bsm4[(1 * 4 + w) * 32 + lane];
    const float4 v2 = bsm4[(2 * 4 + w) * 32 + lane], v3 = bsm4[(3 * 4 + w) * 32 + lane];
    const float a0[4] = {v0.x, v0.y, v0.z, v0.w}, a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const float a2[4] = {v2.x, v2.y, v2.z, v2.w}, a3[4] = {v3.x, v3.y, v3.z, v3.w};
    float y0[4], y1[4], y2[4], y3[4], m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float p0 = fadd(a0[i], a1[i]), p1 = fsub(a0[i], a1[i]);
        const float p2 = fadd(a2[i], a3[i]), p3 = fsub(a2[i], a3[i]);
        y0[i] = fadd(p0, p2); y1[i] = fadd(p1, p3); y2[i] = fsub(p0, p2); y3[i] = fsub(p1, p3);
        const float f0 = fabsf(y0[i]), f1 = fabsf(y1[i]), f2 = fabsf(y2[i]), f3 = fabsf(y3[i]);
        m = fmaxf(m, f0 == f0 ? f0 : __int_as_float(0x7F800000));
        m = fmaxf(m, f1 == f1 ? f1 : __int_as_float(0x7F800000));
        m = fmaxf(m, f2 == f2 ? f2 : __int_as_float(0x7F800000));
        m = fmaxf(m, f3 == f3 ? f3 : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    rbar(128);
    const float amax = fmaxf(fmaxf(r_mx[0], r_mx[1]), fmaxf(r_mx[2], r_mx[3]));
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    auto q4 = [&](const float (&yv)[4], int dst_off) {
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            r[q] = f2u(fadd(fmul(bad ? 0.f : yv[q], s), 12582912.f));
            sum += int(int8_t(r[q] & 255u));
        }
        *reinterpret_cast<uint32_t*>(fx + dst_off) =
            __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    };
    const int off = lane * 16 + w * 4;
    q4(y0, 0 * 512 + off); q4(y1, 1 * 512 + off); q4(y2, 2 * 512 + off); q4(y3, 3 * 512 + off);
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(128);
    if (tid == 0) {
        *famax = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *fsum = r_sum[0] + r_sum[1] + r_sum[2] + r_sum[3];
    }
}

__device__ __forceinline__ void w5_act_rot256_2w(const uint16_t* __restrict__ hgu_row, const uint32_t* __restrict__ sg,
                                                 int8_t* __restrict__ fx, float* __restrict__ famax, int* __restrict__ fsum,
                                                 float* __restrict__ r_mx, int* __restrict__ r_sum,
                                                 int dn_rot_in = 256, float* __restrict__ sm_h = nullptr) {
    using namespace tf_fitq;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, base = tid * 8;
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(hgu_row);
    const __nv_bfloat16* u = g + 512;
    float x[8];
#pragma unroll
    for (int k = 0; k < 8; k += 4) {
        const uint2 v = tf_q35::mlp_act4(g, u, base + k);
        x[k] = bf2f_bits(uint16_t(v.x)); x[k + 1] = bf2f_bits(uint16_t(v.x >> 16));
        x[k + 2] = bf2f_bits(uint16_t(v.y)); x[k + 3] = bf2f_bits(uint16_t(v.y >> 16));
    }
    if (sg) {
        const uint32_t sw = __ldg(sg + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
            x[j] = fadd(y, fneg_if(x[j], up));
        }
    }
    if (dn_rot_in == 512) {
#pragma unroll
        for (int j = 0; j < 8; ++j) sm_h[base + j] = x[j];
        rbar(64);
        const int pbase = base ^ 256;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float pv = sm_h[pbase + j];
            x[j] = (w == 0) ? fadd(x[j], pv) : fsub(pv, x[j]);
        }
        rbar(64);
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    rbar(64);
    const float amax = fmaxf(r_mx[0], r_mx[1]);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
#pragma unroll
    for (int k = 0; k < 8; k += 4) {
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            r[q] = f2u(fadd(fmul(bad ? 0.f : x[k + q], s), 12582912.f));
            sum += int(int8_t(r[q] & 255u));
        }
        *reinterpret_cast<uint32_t*>(fx + base + k) =
            __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(64);
    if (tid == 0) {
        *famax = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *fsum = r_sum[0] + r_sum[1];
    }
}

template <class Dec>
__device__ __forceinline__ void w5_dn_kt8_compute_epi(const tf_fitq::MoeSide& m, int pair, int blk, const tf_fitq::MoeW& mw,
                                                      const uint32_t (&wd)[Dec::WORDS], const int8_t* fx, float famax, int fsum,
                                                      float* __restrict__ y, int ldy, int* sm) {
    using namespace tf_fitq;
    constexpr bool USE_U4 = dec_fq10_u4<Dec>();
    constexpr bool TWO_ACC = dec_fq10_u4_twoacc<Dec>();
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int acc[FJ][4];
    int accs[TWO_ACC ? FJ : 1][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[j][r] = 0;
            if constexpr (TWO_ACC) accs[j][r] = 0;
        }
    Seg s0{};
    s0.xq = fx;
    const U4Lane u4l(s0, 1, lane);
    const bool x_act = USE_U4 ? (g < 2) : (g == 0);
    const uint4 b = x_act ? *reinterpret_cast<const uint4*>(fx + 16 * t + w * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
    if constexpr (USE_U4) {
        u4_fq10_tile_x<Dec>(acc, accs, wd, u4l, b);
        if constexpr (TWO_ACC) u4_fq10_fold<Dec>(acc, accs);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int v[2][2];
#pragma unroll
            for (int jj = 0; jj < 2; ++jj)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * q + jj;
                    const int o = __shfl_sync(0xffffffffu, acc[j][2 * h], (lane & ~3) | 3);
                    v[jj][h] = acc[j][2 * h] + (acc[j][2 * h + 1] << 4) - (o << 7);
                }
            if (t == 0) *reinterpret_cast<int4*>(sm + w * 128 + 16 * g + 4 * q) = make_int4(v[0][0], v[0][1], v[1][0], v[1][1]);
        }
    } else {
#pragma unroll
        for (int f = 0; f < FF; ++f)
#pragma unroll
            for (int j = 0; j < FJ; ++j) {
                uint32_t a[4];
                tile_regs<Dec>(wd, j, f, a);
                mma_u8(acc[j], a, f ? b.z : b.x, f ? b.w : b.y);
            }
        if (t == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(sm + w * 128 + 16 * g + 4 * q) =
                    make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
        }
    }
    __syncthreads();
    if (w == 0) {
        int4 v = *reinterpret_cast<const int4*>(sm + 4 * lane);
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            const int4 q = *reinterpret_cast<const int4*>(sm + k * 128 + 4 * lane);
            v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
        }
        const int row0 = blk * 128 + 4 * lane;
        const uint2 sv = row0 < m.n ? *reinterpret_cast<const uint2*>(mw.srow + row0) : make_uint2(0u, 0u);
        const float cx = fmul(mw.c, i2f(fsum)), mg = fmul(famax, mw.g);
        float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                      epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
        fwht_out(z, lane, mw.bo);
        if (row0 < m.n) {
            if (mw.osign) {
                const uint32_t sb = (mw.osign[row0 >> 5] >> (row0 & 31)) & 15u;
#pragma unroll
                for (int q = 0; q < 4; ++q) z[q] = fneg_if(z[q], (sb >> q) & 1u);
            }
            st_cs4(reinterpret_cast<uint4*>(y + size_t(pair) * ldy + row0),
                   make_uint4(f2u(bf2f_bits(f2bf_bits(z[0]))), f2u(bf2f_bits(f2bf_bits(z[1]))),
                              f2u(bf2f_bits(f2bf_bits(z[2]))), f2u(bf2f_bits(f2bf_bits(z[3])))));
        }
    }
}

__device__ __forceinline__ unsigned w6_ld_acq_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}


__device__ __forceinline__ unsigned w7_atom_acqrel_u32(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ void w7_st_cg4(int* p, int4 v) {
    asm volatile("st.global.cg.v4.s32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ int4 w7_ld_cg4(const int* p) {
    int4 v;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void w7_st_cs2(uint2* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void w6_st_rel_u32(unsigned* p, unsigned v) {
    asm volatile("st.global.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint4 w6_ldg_cs4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <class Dec>
__device__ __forceinline__ void w6_burst_kloop_4w(
    const void* wptr, int blk, int kt_tot, int k0, int k1,
    const int8_t* xrow, const unsigned* ready_ptr, int w, int lane, int4* sm) {
    using namespace tf_fitq;
    constexpr int W = Dec::WORDS, WCH = W / 4;
    constexpr bool USE_U4 = dec_fq10_u4<Dec>();
    constexpr bool TWO_ACC = dec_fq10_u4_twoacc<Dec>();
    const int g = lane >> 2, t = lane & 3;
    const uint4* base = reinterpret_cast<const uint4*>(wptr) + size_t(blk) * kt_tot * WCH * 32 + lane;

    uint32_t wd[W];
    if (k0 + w < k1) {
        const uint4* wp = base + size_t(k0 + w) * WCH * 32;
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 v = w6_ldg_cs4(wp + c * 32);
            wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
        }
    }
    if (ready_ptr) {
        if (threadIdx.x == 0) {
            while (w6_ld_acq_u32(ready_ptr) == 0u) {}
        }
        __syncthreads();
    }

    int acc[FJ][4];
    int accs[TWO_ACC ? FJ : 1][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[j][r] = 0;
            if constexpr (TWO_ACC) accs[j][r] = 0;
        }

    Seg s0{};
    s0.xq = xrow;
    const U4Lane u4l(s0, 1, lane);
    const bool x_act = USE_U4 ? (g < 2) : (g == 0);

    if (k0 + w < k1) {
#pragma unroll 1
        for (int kt = k0 + w; kt < k1; kt += 4) {
            const uint4 b = x_act ? __ldg(reinterpret_cast<const uint4*>(xrow + 16 * t + kt * KSPAN))
                                  : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (USE_U4) {
                u4_fq10_tile_x<Dec>(acc, accs, wd, u4l, b);
            } else {
#pragma unroll
                for (int f = 0; f < 2; ++f)
#pragma unroll
                    for (int j = 0; j < FJ; ++j) {
                        uint32_t a4[4];
                        tile_regs<Dec>(wd, j, f, a4);
                        mma_u8(acc[j], a4, f ? b.z : b.x, f ? b.w : b.y);
                    }
            }
            if (kt + 4 < k1) {
                const uint4* wp = base + size_t(kt + 4) * WCH * 32;
#pragma unroll
                for (int c = 0; c < WCH; ++c) {
                    const uint4 v = w6_ldg_cs4(wp + c * 32);
                    wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
                }
            }
        }
    }

    if constexpr (USE_U4) {
        if constexpr (TWO_ACC) u4_fq10_fold<Dec>(acc, accs);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int v[2][2];
#pragma unroll
            for (int jj = 0; jj < 2; ++jj)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * q + jj;
                    const int o = __shfl_sync(0xffffffffu, acc[j][2 * h], (lane & ~3) | 3);
                    v[jj][h] = acc[j][2 * h] + (acc[j][2 * h + 1] << 4) - (o << 7);
                }
            if (t == 0) sm[w * 32 + 4 * g + q] = make_int4(v[0][0], v[0][1], v[1][0], v[1][1]);
        }
    } else {
        if (t == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                sm[w * 32 + 4 * g + q] = make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
        }
    }
}

__device__ __forceinline__ void w6_burst_switch_4w(
    int code, const void* wptr, int blk, int kt_tot, int k0, int k1,
    const int8_t* xrow, const unsigned* ready_ptr, int w, int lane, int4* sm) {
    using namespace tf_fitq;
    switch (code) {
        case 0: w6_burst_kloop_4w<SyAv4f4>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 1: w6_burst_kloop_4w<SyAvT2p5>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 2: w6_burst_kloop_4w<SyAvT3>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 3: w6_burst_kloop_4w<Fq10T3p5Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 4: w6_burst_kloop_4w<Fq10T4Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 5: w6_burst_kloop_4w<Fq10T5Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 6: w6_burst_kloop_4w<Fq10T6Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        default: break;
    }
}

__device__ __forceinline__ int w6_scan256_excl(int v, int* wsum, int* tot_out) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += y;
    }
    if (lane == 31) wsum[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = (lane < 8) ? wsum[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, d);
            if (lane >= d) s += y;
        }
        if (lane < 8) wsum[lane] = s;
    }
    __syncthreads();
    const int wb = (w > 0) ? wsum[w - 1] : 0;
    if (tot_out) *tot_out = wsum[7];
    return wb + x - v;
}

}  // namespace

// Fused M=1 gate_up: inline rot_2048_8 + u1_w8p1_gu (eliminates rot_2048_8 launch; codes t2..t6).
extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_moe_u1_gu_r2048(
    MoePlan p, MoeSide gu, MoeMix mx, const uint16_t* x_in, const uint32_t* isign, int topk, int single_code) {
    __shared__ float sm_f[2048];
    __shared__ int8_t fx[2048];
    __shared__ float famax;
    __shared__ int fsum;
    __shared__ float r_mx[4];
    __shared__ int r_sum[4];
    if (blockIdx.x == 0) mix10::u1_init_pairs(p, topk);
    const int units = gu.n128 / 128;
    const int pair = int(blockIdx.x) / units;
    const int blk = int(blockIdx.x) - pair * units;
    const int e = p.picks[pair];
    if (e < 0 || e >= p.experts) return;
    if (threadIdx.x < 128) w5_rot2048_4w(x_in, isign, sm_f, fx, &famax, &fsum, r_mx, r_sum);
    __syncthreads();
    int* sm = reinterpret_cast<int*>(sm_f);
    const int code = single_code >= 0 ? single_code : int(mx.code[mx.of[e]]);
    const tf_fitq::MoeW mw = gu.w[e];
    switch (code) {
        case 0: mix10::u1_body<tf_fitq::SyAv4f4, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 1: mix10::u1_body<tf_fitq::SyAvT2p5, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 2: mix10::u1_body<tf_fitq::SyAvT3, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 3: mix10::u1_body<tf_fitq::Fq10T3p5Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 4: mix10::u1_body<tf_fitq::Fq10T4Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 5: mix10::u1_body<tf_fitq::Fq10T5Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        case 6: mix10::u1_body<tf_fitq::Fq10T6Gx, false, 8, true, true>(gu, pair, blk, mw, fx, &famax, &fsum, nullptr, 0, sm); break;
        default: break;
    }
}

// Fused M=1 down (kt=8, I=512, rot_in=256): w<2 SiLU*mul+rot256 overlapped with w>=2 cp.async weight prefetch, 0 spills sm_80/86.
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_moe_u1_dn_kt8_act_r256(
    MoePlan p, MoeSide dn, float* y, int ldy, MoeMix mx,
    const uint16_t* hgu, int ldh, const uint32_t* isign, int sstride, int topk, int single_code) {
    using namespace tf_fitq;
    __shared__ uint4 w_smem[6 * 12 * 32];  // 36864 B (reused as sm[8*128] after loads; total 37408 B -> occ=2 sm_86/80)
    __shared__ int8_t fx[512];
    __shared__ float famax;
    __shared__ int fsum;
    __shared__ float r_mx[2];
    __shared__ int r_sum[2];
    const int units = dn.n128 / 128;
    const int pair = int(blockIdx.x) / units;
    const int blk = int(blockIdx.x) - pair * units;
    const int e = p.picks[pair];
    if (e < 0 || e >= p.experts) return;
    const int code = single_code >= 0 ? single_code : int(mx.code[mx.of[e]]);
    const MoeW mw = dn.w[e];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (w < 2) {
        const uint32_t* sg = isign ? (isign + size_t(e) * sstride) : nullptr;
        w5_act_rot256_2w(hgu + size_t(pair) * ldh, sg, fx, &famax, &fsum, r_mx, r_sum);
    } else {
        const int wch = (code == 6) ? 12 : (code == 5) ? 10 : (code == 4) ? 8 : (code == 3) ? 7 : (code == 2) ? 6 : (code == 1) ? 5 : 4;
        const uint4* wp = reinterpret_cast<const uint4*>(mw.w) + (size_t(blk) * 8 + w) * wch * 32 + lane;
        uint4* dst = w_smem + ((w - 2) * 12) * 32 + lane;
        for (int c = 0; c < wch; ++c) cp_async16(dst + c * 32, wp + c * 32, 16);
        cp_async_commit();
    }
    __syncthreads();
    if (w >= 2) cp_async_wait0();
    const float am = famax;
    const int smv = fsum;
    int* sm = reinterpret_cast<int*>(w_smem);
    auto run_code = [&](auto tag) {
        using Dec = typename decltype(tag)::type;
        constexpr int W = Dec::WORDS, WCH = W / 4;
        uint32_t wd[W];
        if (w < 2) {
            const uint4* wp = reinterpret_cast<const uint4*>(mw.w) + (size_t(blk) * 8 + w) * WCH * 32 + lane;
#pragma unroll
            for (int c = 0; c < WCH; ++c) {
                const uint4 v = ldg_stream16(wp + c * 32);
                wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
            }
        } else {
            const uint4* src = w_smem + ((w - 2) * 12) * 32 + lane;
#pragma unroll
            for (int c = 0; c < WCH; ++c) {
                const uint4 v = src[c * 32];
                wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
            }
        }
        __syncthreads();
        w5_dn_kt8_compute_epi<Dec>(dn, pair, blk, mw, wd, fx, am, smv, y, ldy, sm);
    };
    struct Tag0 { using type = SyAv4f4; };
    struct Tag1 { using type = SyAvT2p5; };
    struct Tag2 { using type = SyAvT3; };
    struct Tag3 { using type = Fq10T3p5Gx; };
    struct Tag4 { using type = Fq10T4Gx; };
    struct Tag5 { using type = Fq10T5Gx; };
    struct Tag6 { using type = Fq10T6Gx; };
    switch (code) {
        case 0: run_code(Tag0{}); break;
        case 1: run_code(Tag1{}); break;
        case 2: run_code(Tag2{}); break;
        case 3: run_code(Tag3{}); break;
        case 4: run_code(Tag4{}); break;
        case 5: run_code(Tag5{}); break;
        case 6: run_code(Tag6{}); break;
        default: break;
    }
}

// Parallel multi-CTA TOK=16 table builder (grid=18, block=256): works for both uniform (single>=0) and mixed layers,
// splitting any router item with cnt > 16 into contiguous <= 16-token segments.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_pre_tables_t16(
    MoePlan p, MoeSide gu, MoeSide dn, MoeMix mx_gu, MoeMix mx_dn,
    int single_gu, int single_dn, uint8_t* codes_gu, uint8_t* codes_dn, int* live_out) {
    using namespace tf_fitq;
    const int live = min(p.counts[0], p.nitems);
    const int b = blockIdx.x;
    if (b < 16) {
        const int wid = b * (blockDim.x >> 5) + (threadIdx.x >> 5);
        const int nwarps = 16 * (blockDim.x >> 5);
        const int lane = threadIdx.x & 31;
        for (int i = wid; i < live; i += nwarps) {
            const int e = p.items[3 * i], first = p.items[3 * i + 1], cnt = p.items[3 * i + 2];
            const bool real = e >= 0 && e < p.experts && cnt > 0;
            for (int j = lane; j < cnt; j += 32) {
                p.tok[first + j] = real ? p.members[first + j] / p.slots : 0;
                p.sidx[first + j] = real ? e : 0;
            }
        }
        return;
    }
    const bool is_dn = (b == 17);
    const MoeSide& sd = is_dn ? dn : gu;
    const MoeMix& mx = is_dn ? mx_dn : mx_gu;
    const int sc = is_dn ? single_dn : single_gu;
    uint8_t* codes = is_dn ? codes_dn : codes_gu;
    const int per_u = sd.n128 / 128;
    int base = 0;
    for (int i0 = 0; i0 < live; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = p.items[3 * i];
            first = p.items[3 * i + 1];
            cnt = p.items[3 * i + 2];
        }
        const bool take = i < live && e >= 0 && e < p.experts && cnt > 0;
        const int nchunks = take ? ((cnt + 15) >> 4) : 0;
        int tot;
        const int before = base + moe_scan(nchunks, &tot);
        base += tot;
        if (take) {
            const uint8_t cd = sc >= 0 ? uint8_t(sc) : mx.code[mx.of[e]];
            for (int c = 0; c < nchunks; ++c) {
                const int cf = first + 16 * c;
                const int cc = min(16, cnt - 16 * c);
                moe_seg(sd.segs[before + c], sd, sd.w + e, cc, is_dn ? nullptr : (p.tok + cf), is_dn ? cf : 0, cf, (before + c) * per_u);
                codes[before + c] = cd;
            }
        }
    }
    if (threadIdx.x == 0) live_out[is_dn ? 1 : 0] = base;
}

// Single-CTA self-plan + TOK=16 segs/codes builder (grid=1, block=256) for M=2..12 where plansItself is true.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_selfplan_t16(
    MoePlan p, MoeSide gu, MoeSide dn, MoeMix mx_gu, MoeMix mx_dn,
    int single_gu, int single_dn, uint8_t* codes_gu, uint8_t* codes_dn, int* live_out) {
    using namespace tf_fitq;
    __shared__ int mem[GX_PAIRS];
    __shared__ int tmp[6 * GX_PAIRS];
    const int* items = p.items;
    const int live = min(gx_plan<false>(p, mem, tmp, items), p.nitems);
    gx_pairs(p, items, live, mem);
    const int per_gu = gu.n128 / 128, per_dn = dn.n128 / 128;
    int base = 0;
    for (int i0 = 0; i0 < live; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        int e = -1, first = 0, cnt = 0;
        if (i < live) {
            e = items[3 * i];
            first = items[3 * i + 1];
            cnt = items[3 * i + 2];
        }
        const bool take = i < live && e >= 0 && e < p.experts && cnt > 0;
        int tot;
        const int before = base + moe_scan(take ? 1 : 0, &tot);
        base += tot;
        if (take) {
            moe_seg(gu.segs[before], gu, gu.w + e, cnt, p.tok + first, 0, first, before * per_gu);
            moe_seg(dn.segs[before], dn, dn.w + e, cnt, nullptr, first, first, before * per_dn);
            codes_gu[before] = single_gu >= 0 ? uint8_t(single_gu) : mx_gu.code[mx_gu.of[e]];
            codes_dn[before] = single_dn >= 0 ? uint8_t(single_dn) : mx_dn.code[mx_dn.of[e]];
        }
    }
    if (threadIdx.x == 0) {
        live_out[0] = base;
        live_out[1] = base;
    }
}

// Unified multi-code (t2..t6) TOK=16 STAGES=3 MoE kernels (21648 B SMEM -> occ=6 sm_80 / occ=4 sm_86, 0 spills).
extern "C" __global__ void __launch_bounds__(128, 6) tf_fitq_moe_pre4_t16_rf(
    const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u) {
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const int nth = min(16, segs[si].ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        case 0: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAv4f4, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 1: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAvT2p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 2: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAvT3, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 3: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T3p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 4: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T4, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 5: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 6: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T6, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        default: break;
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) tf_fitq_moe_pre4_t16_out(
    const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u,
    float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) {
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const int nth = min(16, segs[si].ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        case 0: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAv4f4, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 1: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAvT2p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 2: tf_fitq::gpre4_tok16_seg<tf_fitq::SyAvT3, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 3: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T3p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 4: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T4, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 5: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 6: tf_fitq::gpre4_tok16_seg<tf_fitq::Fq10T6, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        default: break;
    }
}

// Direct 1-CTA/unit t6 gate_up for small M (2..12) where avg tokens/expert ~ 1..2 (beats both persistent gu_t6 and pre4_t16_rf).
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_moe_gu_dir_t6(
    const tf_fitq::Seg* __restrict__ segs, const int* __restrict__ live, int per_u) {
    using namespace tf_fitq;
    __shared__ int red[4 * 8 * RSTR];
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const Seg s = segs[si];
    if (s.ntok <= 0) return;
    const int blk = int(blockIdx.x) - si * per_u;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    for (int r0 = 0; r0 < s.ntok; r0 += 8) {
        const int nr = min(8, s.ntok - r0);
        gx_warp<Fq10T6Gx, false>(s, r0, s.ntok, blk, w, s.kt, 4, lane, red + w * 8 * RSTR);
        __syncthreads();
        for (int n = w; n < nr; n += 4) {
            const int row = r0 + n;
            const int off = n * RSTR + ((4 * lane) ^ rsw(n));
            int4 v = *reinterpret_cast<const int4*>(red + off);
#pragma unroll
            for (int k = 1; k < 4; ++k) {
                const int4 q = *reinterpret_cast<const int4*>(red + k * 8 * RSTR + off);
                v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
            }
            gx_epi(s, blk, row, s.tok_in ? s.tok_in[row] : row, lane, v, nullptr);
        }
        if (r0 + 8 < s.ntok) __syncthreads();
    }
}

// Single-launch 128-CTA 2-phase per-expert-pipelined M=1 MoE (rot2048 + gu S=2 + act_rot256 + dn S=1, occ=2, 0 spills sm_80/86).
// Requires co-residency of all 128 CTAs (k.sms * occ >= 128) and topk=8, dims=2048, width=512, gu.kt=32, dn.kt=8.
extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_moe_u1_2phase_128(
    MoePlan p, MoeSide gu, MoeSide dn, float* __restrict__ y, int ldy,
    MoeMix gu_mx, MoeMix dn_mx, const uint16_t* __restrict__ x_in,
    const uint32_t* __restrict__ gu_isign, const uint32_t* __restrict__ dn_isign, int dn_sstride,
    int topk, int gu_sc, int dn_sc, int dn_rot_in) {
    using namespace tf_fitq;
    __shared__ float sm_f[2048];
    __shared__ float r_mx[4];
    __shared__ int r_sum[4];
    __shared__ unsigned s_done;
    __shared__ int s_do_act;
    int4* sm_red = reinterpret_cast<int4*>(sm_f);
    const int tid = int(threadIdx.x), w = tid >> 5, lane = tid & 31;
    const int bid = int(blockIdx.x);
    const int pair = bid >> 4, loc = bid & 15;
    const int gu_blk = loc >> 1, gu_sp = loc & 1, gu_unit = bid >> 1, dn_blk = loc;

    unsigned* cnt_gu = gu.cnt;           // 0..63
    unsigned* rot_rdy = gu.cnt + 128;    // 128B-padded cache-line sync slots (< ks_slots=1024)
    unsigned* k_done_exp = gu.cnt + 160;
    unsigned* exp_gu_dn = gu.cnt + 256;
    unsigned* dn_rdy = gu.cnt + 512;
    unsigned* exp_dn_dn = gu.cnt + 768;

    if (bid == 0) {
        mix10::u1_init_pairs(p, topk);
        w5_rot2048_4w(x_in, gu_isign, sm_f, const_cast<int8_t*>(gu.xq),
                      const_cast<float*>(gu.xamax), const_cast<int*>(gu.xsum), r_mx, r_sum);
        __syncthreads();
        if (tid == 0) w6_st_rel_u32(rot_rdy, 1u);
    }

    const int e = p.picks[pair];
    if (e >= 0 && e < p.experts) {
        {
            const unsigned* rptr = (bid == 0) ? nullptr : rot_rdy;
            const MoeW mw = gu.w[e];
            const int k_per = gu.kt >> 1, k0 = gu_sp * k_per, k1 = gu_sp ? gu.kt : k_per;
            const int code = gu_sc >= 0 ? gu_sc : int(gu_mx.code[gu_mx.of[e]]);
            w6_burst_switch_4w(code, mw.w, gu_blk, gu.kt, k0, k1, gu.xq, rptr, w, lane, sm_red);
            if (tid == 0) s_do_act = 0;
            __syncthreads();
            if (w == 0) {
                int4 v = sm_red[lane];
#pragma unroll
                for (int k = 1; k < 4; ++k) {
                    const int4 q = sm_red[k * 32 + lane];
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                }
                int* sl = gu.acc + size_t(gu_unit * 2 + gu_sp) * 128;
                w7_st_cg4(sl + 4 * lane, v);
                __threadfence();
                __syncwarp();
                if (lane == 0) s_done = w7_atom_acqrel_u32(cnt_gu + gu_unit, 1u);
                __syncwarp();
                if (s_done == 1u) {
                    if (lane == 0) cnt_gu[gu_unit] = 0u;
                    const int4 q = w7_ld_cg4(gu.acc + size_t(gu_unit * 2 + (1 - gu_sp)) * 128 + 4 * lane);
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                    const int row0 = gu_blk * 128 + 4 * lane;
                    const uint2 sv = row0 < gu.n ? *reinterpret_cast<const uint2*>(mw.srow + row0) : make_uint2(0u, 0u);
                    const float cx = fmul(mw.c, i2f(*gu.xsum)), mg = fmul(*gu.xamax, mw.g);
                    float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                                  epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
                    fwht_out(z, lane, mw.bo);
                    if (row0 < gu.n) {
                        if (mw.osign) {
                            const uint32_t sb = (mw.osign[row0 >> 5] >> (row0 & 31)) & 15u;
#pragma unroll
                            for (int q2 = 0; q2 < 4; ++q2) z[q2] = fneg_if(z[q2], (sb >> q2) & 1u);
                        }
                        *reinterpret_cast<uint2*>(gu.out + size_t(pair) * gu.ldo + row0) =
                            make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                                       uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
                    }
                    __threadfence();
                    __syncwarp();
                    if (lane == 0 && w7_atom_acqrel_u32(exp_gu_dn + pair * 32, 1u) == 7u) s_do_act = 1;
                }
            }
            __syncthreads();
            if (s_do_act) {
                if (tid < 64) {
                    const uint32_t* sg = dn_isign ? (dn_isign + size_t(e) * dn_sstride) : nullptr;
                    w5_act_rot256_2w(gu.out + size_t(pair) * gu.ldo, sg,
                                     const_cast<int8_t*>(dn.xq) + size_t(pair) * dn.ldx,
                                     const_cast<float*>(dn.xamax) + pair, const_cast<int*>(dn.xsum) + pair, r_mx, r_sum,
                                     dn_rot_in, sm_f);
                }
                __syncthreads();
                if (tid == 0) w6_st_rel_u32(dn_rdy + pair * 32, 1u);
            }
        }
        {
            const unsigned* rptr = s_do_act ? nullptr : (dn_rdy + pair * 32);
            const MoeW mw = dn.w[e];
            const int8_t* xrow = dn.xq + size_t(pair) * dn.ldx;
            const int code = dn_sc >= 0 ? dn_sc : int(dn_mx.code[dn_mx.of[e]]);
            w6_burst_switch_4w(code, mw.w, dn_blk, dn.kt, 0, dn.kt, xrow, rptr, w, lane, sm_red);
            __syncthreads();
            if (w == 0) {
                int4 v = sm_red[lane];
#pragma unroll
                for (int k = 1; k < 4; ++k) {
                    const int4 q = sm_red[k * 32 + lane];
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                }
                const int row0 = dn_blk * 128 + 4 * lane;
                const uint2 sv = row0 < dn.n ? *reinterpret_cast<const uint2*>(mw.srow + row0) : make_uint2(0u, 0u);
                const float cx = fmul(mw.c, i2f(dn.xsum[pair])), mg = fmul(dn.xamax[pair], mw.g);
                float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                              epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
                fwht_out(z, lane, mw.bo);
                if (row0 < dn.n) {
                    if (mw.osign) {
                        const uint32_t sb = (mw.osign[row0 >> 5] >> (row0 & 31)) & 15u;
#pragma unroll
                        for (int q2 = 0; q2 < 4; ++q2) z[q2] = fneg_if(z[q2], (sb >> q2) & 1u);
                    }
                    *reinterpret_cast<uint4*>(y + size_t(pair) * ldy + row0) =
                        make_uint4(f2u(bf2f_bits(f2bf_bits(z[0]))), f2u(bf2f_bits(f2bf_bits(z[1]))),
                                   f2u(bf2f_bits(f2bf_bits(z[2]))), f2u(bf2f_bits(f2bf_bits(z[3]))));
                }
            }
        }
    }
    if (tid == 0) {
        if (w7_atom_acqrel_u32(exp_dn_dn + pair * 32, 1u) == 15u) {
            exp_dn_dn[pair * 32] = 0u;
            exp_gu_dn[pair * 32] = 0u;
            dn_rdy[pair * 32] = 0u;
            if (w7_atom_acqrel_u32(k_done_exp, 1u) + 1u == unsigned(topk)) {
                rot_rdy[0] = 0u;
                k_done_exp[0] = 0u;
            }
        }
    }
}

// Fast O(P + E) 1-CTA self-plan + TOK=16 segs/codes builder for experts <= 256:
// single picks read via s_picks[1024], single fused packed prefix scan, power-of-2 shift for slots.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_selfplan_t16_fast(
    MoePlan p, MoeSide gu, MoeSide dn, MoeMix mx_gu, MoeMix mx_dn,
    int single_gu, int single_dn, uint8_t* codes_gu, uint8_t* codes_dn, int* live_out) {
    using namespace tf_fitq;
    __shared__ int s_cnt[256];
    __shared__ int s_run[256];
    __shared__ int s_wsum[8];
    __shared__ int s_picks[1024];
    const int tid = int(threadIdx.x);
    const int E = p.experts;
    const int P = p.npairs;
    s_cnt[tid] = 0;
    __syncthreads();
    if (P <= 1024) {
        for (int i = tid; i < P; i += 256) {
            const int e = p.picks[i];
            s_picks[i] = e;
            if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
        }
    } else {
        for (int i = tid; i < P; i += 256) {
            const int e = p.picks[i];
            if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();
    const int c = (tid < E) ? s_cnt[tid] : 0;
    const int nch = (c > 0) ? ((c + 15) >> 4) : 0;
    int first = 0, seg0 = 0, tot_seg = 0;
    if (P < 65536) {
        int tot_pk = 0;
        const int pk_excl = w6_scan256_excl((nch << 16) | c, s_wsum, &tot_pk);
        first = pk_excl & 0xFFFF;
        seg0 = pk_excl >> 16;
        tot_seg = tot_pk >> 16;
    } else {
        int tot_p = 0;
        first = w6_scan256_excl(c, s_wsum, &tot_p);
        __syncthreads();
        seg0 = w6_scan256_excl(nch, s_wsum, &tot_seg);
    }
    s_run[tid] = first;
    __syncthreads();
    const int slots = p.slots;
    const bool p2 = (slots > 0) && ((slots & (slots - 1)) == 0);
    const int sh = p2 ? (__ffs(slots) - 1) : 0;
    if (P <= 1024) {
        for (int i = tid; i < P; i += 256) {
            const int e = s_picks[i];
            if (e >= 0 && e < E) {
                const int pos = atomicAdd(&s_run[e], 1);
                const_cast<int*>(p.members)[pos] = i;
                p.tok[pos] = p2 ? (i >> sh) : (i / slots);
                p.sidx[pos] = e;
            }
        }
    } else {
        for (int i = tid; i < P; i += 256) {
            const int e = p.picks[i];
            if (e >= 0 && e < E) {
                const int pos = atomicAdd(&s_run[e], 1);
                const_cast<int*>(p.members)[pos] = i;
                p.tok[pos] = p2 ? (i >> sh) : (i / slots);
                p.sidx[pos] = e;
            }
        }
    }
    if (c > 0) {
        const int per_gu = gu.n128 >> 7, per_dn = dn.n128 >> 7;
        const uint8_t cd_gu = single_gu >= 0 ? uint8_t(single_gu) : mx_gu.code[mx_gu.of[tid]];
        const uint8_t cd_dn = single_dn >= 0 ? uint8_t(single_dn) : mx_dn.code[mx_dn.of[tid]];
        for (int ch = 0; ch < nch; ++ch) {
            const int si = seg0 + ch;
            if (si < p.nitems) {
                const int cf = first + 16 * ch;
                const int cc = min(16, c - 16 * ch);
                moe_seg(gu.segs[si], gu, gu.w + tid, cc, p.tok + cf, 0, cf, si * per_gu);
                moe_seg(dn.segs[si], dn, dn.w + tid, cc, nullptr, cf, cf, si * per_dn);
                codes_gu[si] = cd_gu;
                codes_dn[si] = cd_dn;
            }
        }
    }
    if (tid == 0) {
        const int live = min(tot_seg, p.nitems);
        live_out[0] = live;
        live_out[1] = live;
    }
}

// Register-only 1-row/CTA (64t) SiLU*mul + FWHT-256 + int8 quant for width=512, rot_in=256:
// vectorized uint4 streaming loads (g, u) + uint2 streaming store (dst), exact mlp_act4 parity, 0 spills.
extern "C" __global__ void __launch_bounds__(64, 8) tf_fitq_moe_act_r256_fast(
    const __nv_bfloat16* __restrict__ H, int ldh,
    const uint32_t* __restrict__ signs, const int* __restrict__ sidx, int sstride,
    int8_t* __restrict__ xq, int ldx, float* __restrict__ amax_out, int* __restrict__ sum_out) {
    using namespace tf_fitq;
    __shared__ float r_mx[2];
    __shared__ int r_sum[2];
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, base = tid * 8;
    const __nv_bfloat16* g = H + size_t(row) * ldh;
    const __nv_bfloat16* u = g + 512;
    const uint4 g8 = w6_ldg_cs4(reinterpret_cast<const uint4*>(g + base));
    const uint4 u8 = w6_ldg_cs4(reinterpret_cast<const uint4*>(u + base));
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&g8);
    const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&u8);
    float x[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float gf = __bfloat162float(gb[k]);
        const __nv_bfloat16 ob = __float2bfloat16_rn(gf / (1.0f + expf(-gf)) * __bfloat162float(ub[k]));
        x[k] = __bfloat162float(ob);
    }
    if (signs) {
        const int si = sidx ? sidx[row] : 0;
        const uint32_t sw = __ldg(signs + size_t(si) * sstride + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fadd(__shfl_xor_sync(0xffffffffu, x[j], dl), fneg_if(x[j], up));
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    const float amax = fmaxf(r_mx[0], r_mx[1]);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t pck[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            r[q] = f2u(fadd(fmul(bad ? 0.f : x[4 * k + q], s), 12582912.f));
            sum += int(int8_t(r[q] & 255u));
        }
        pck[k] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    w7_st_cs2(reinterpret_cast<uint2*>(xq + size_t(row) * ldx + base), make_uint2(pck[0], pck[1]));
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        amax_out[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        sum_out[row] = r_sum[0] + r_sum[1];
    }
}

// Register + 2 KiB smem 1-row/CTA (64t) SiLU*mul + FWHT-512 + int8 quant for width=512, rot_in=512.
extern "C" __global__ void __launch_bounds__(64, 8) tf_fitq_moe_act_r512_fast(
    const __nv_bfloat16* __restrict__ H, int ldh,
    const uint32_t* __restrict__ signs, const int* __restrict__ sidx, int sstride,
    int8_t* __restrict__ xq, int ldx, float* __restrict__ amax_out, int* __restrict__ sum_out) {
    using namespace tf_fitq;
    __shared__ float sm_h[512];
    __shared__ float r_mx[2];
    __shared__ int r_sum[2];
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, base = tid * 8;
    const __nv_bfloat16* g = H + size_t(row) * ldh;
    const __nv_bfloat16* u = g + 512;
    const uint4 g8 = w6_ldg_cs4(reinterpret_cast<const uint4*>(g + base));
    const uint4 u8 = w6_ldg_cs4(reinterpret_cast<const uint4*>(u + base));
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&g8);
    const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&u8);
    float x[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float gf = __bfloat162float(gb[k]);
        const __nv_bfloat16 ob = __float2bfloat16_rn(gf / (1.0f + expf(-gf)) * __bfloat162float(ub[k]));
        x[k] = __bfloat162float(ob);
    }
    if (signs) {
        const int si = sidx ? sidx[row] : 0;
        const uint32_t sw = __ldg(signs + size_t(si) * sstride + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fadd(__shfl_xor_sync(0xffffffffu, x[j], dl), fneg_if(x[j], up));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sm_h[base + j] = x[j];
    __syncthreads();
    const int pbase = base ^ 256;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float pv = sm_h[pbase + j];
        x[j] = (w == 0) ? fadd(x[j], pv) : fsub(pv, x[j]);
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    const float amax = fmaxf(r_mx[0], r_mx[1]);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t pck[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            r[q] = f2u(fadd(fmul(bad ? 0.f : x[4 * k + q], s), 12582912.f));
            sum += int(int8_t(r[q] & 255u));
        }
        pck[k] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    w7_st_cs2(reinterpret_cast<uint2*>(xq + size_t(row) * ldx + base), make_uint2(pck[0], pck[1]));
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        amax_out[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        sum_out[row] = r_sum[0] + r_sum[1];
    }
}

// High-occupancy (128 regs -> occ=4 sm_80 / occ=3 sm_86, 0 spills) mixed-code t2..t6 TOK=64 prefill MoE kernels.

// Fast O(P + E) 1-CTA self-plan + generalized seg_tok (16/64/128) segs/codes builder for experts <= 256.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_selfplan_seg_fast(
    MoePlan p, MoeSide gu, MoeSide dn, MoeMix mx_gu, MoeMix mx_dn,
    int single_gu, int single_dn, uint8_t* codes_gu, uint8_t* codes_dn, int* live_out, int seg_tok) {
    using namespace tf_fitq;
    __shared__ int s_cnt[256];
    __shared__ int s_run[256];
    __shared__ int s_wsum[8];
    const int tid = int(threadIdx.x);
    const int E = p.experts;
    const int P = p.npairs;
    s_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < P; i += 256) {
        const int e = p.picks[i];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    const int c = (tid < E) ? s_cnt[tid] : 0;
    const int nch = (c > 0) ? ((c + seg_tok - 1) / seg_tok) : 0;
    int first = 0, seg0 = 0, tot_seg = 0;
    if (P < 65536) {
        int tot_pk = 0;
        const int pk_excl = w6_scan256_excl((nch << 16) | c, s_wsum, &tot_pk);
        first = pk_excl & 0xFFFF;
        seg0 = pk_excl >> 16;
        tot_seg = tot_pk >> 16;
    } else {
        int tot_p = 0;
        first = w6_scan256_excl(c, s_wsum, &tot_p);
        __syncthreads();
        seg0 = w6_scan256_excl(nch, s_wsum, &tot_seg);
    }
    s_run[tid] = first;
    __syncthreads();
    const int slots = p.slots;
    const bool p2 = (slots > 0) && ((slots & (slots - 1)) == 0);
    const int sh = p2 ? (__ffs(slots) - 1) : 0;
    for (int i = tid; i < P; i += 256) {
        const int e = p.picks[i];
        if (e >= 0 && e < E) {
            const int pos = atomicAdd(&s_run[e], 1);
            const_cast<int*>(p.members)[pos] = i;
            p.tok[pos] = p2 ? (i >> sh) : (i / slots);
            p.sidx[pos] = e;
        }
    }
    if (c > 0) {
        const int per_gu = gu.n128 >> 7, per_dn = dn.n128 >> 7;
        const uint8_t cd_gu = single_gu >= 0 ? uint8_t(single_gu) : mx_gu.code[mx_gu.of[tid]];
        const uint8_t cd_dn = single_dn >= 0 ? uint8_t(single_dn) : mx_dn.code[mx_dn.of[tid]];
        for (int ch = 0; ch < nch; ++ch) {
            const int si = seg0 + ch;
            if (si < p.nitems) {
                const int cf = first + seg_tok * ch;
                const int cc = min(seg_tok, c - seg_tok * ch);
                moe_seg(gu.segs[si], gu, gu.w + tid, cc, p.tok + cf, 0, cf, si * per_gu);
                moe_seg(dn.segs[si], dn, dn.w + tid, cc, nullptr, cf, cf, si * per_dn);
                codes_gu[si] = cd_gu;
                codes_dn[si] = cd_dn;
            }
        }
    }
    if (tid == 0) {
        const int live = min(tot_seg, p.nitems);
        live_out[0] = live;
        live_out[1] = live;
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_moe_pre4_mix_t6_o4_rf(
    const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u) {
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const int nth = min(64, segs[si].ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        case 0: tf_fitq::gpre4_w3_seg<tf_fitq::SyAv4f4, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 1: tf_fitq::gpre4_w3_seg<tf_fitq::SyAvT2p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 2: tf_fitq::gpre4_w3_seg<tf_fitq::SyAvT3, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 3: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T3p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 4: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T4, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 5: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 6: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T6, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        default: break;
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_moe_pre4_mix_t6_o4_out(
    const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u,
    float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) {
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const int nth = min(64, segs[si].ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        case 0: tf_fitq::gpre4_w3_seg<tf_fitq::SyAv4f4, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 1: tf_fitq::gpre4_w3_seg<tf_fitq::SyAvT2p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 2: tf_fitq::gpre4_w3_seg<tf_fitq::SyAvT3, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 3: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T3p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 4: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T4, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 5: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 6: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T6, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        default: break;
    }
}

// 8-warp 4x2 balanced TOK=128 direct-from-sW mixed-code t2..t6 prefill MoE kernels (44544 B SMEM, occ=2 sm_86, 0 spills).
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_moe_pre8_mix_t6_rf(
    const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u) {
    if (per_u <= 0) return;
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const tf_fitq::Seg* sp = segs + si;
    const int blk = int(blockIdx.x) - si * per_u;
    const int nth = min(tf_fitq::Pre8W3::TOK, sp->ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        case 0: tf_fitq::gpre8_w3_seg<tf_fitq::SyAv4f4, false>(sp, blk, nth, nullptr, 0, nullptr, nullptr); break;
        case 1: tf_fitq::gpre8_w3_seg<tf_fitq::SyAvT2p5, false>(sp, blk, nth, nullptr, 0, nullptr, nullptr); break;
        case 2: tf_fitq::gpre8_w3_seg<tf_fitq::SyAvT3, false>(sp, blk, nth, nullptr, 0, nullptr, nullptr); break;
        case 3: tf_fitq::gpre8_w3_seg<tf_fitq::Fq10T3p5, false>(sp, blk, nth, nullptr, 0, nullptr, nullptr); break;
        case 4: tf_fitq::gpre8_w3_seg<tf_fitq::Fq10T4, false>(sp, blk, nth, nullptr, 0, nullptr, nullptr); break;
        case 5: tf_fitq::gpre8_w3_seg<tf_fitq::Fq10T5, false>(sp, blk, nth, nullptr, 0, nullptr, nullptr); break;
        case 6: tf_fitq::gpre8_w3_seg<tf_fitq::Fq10T6, false>(sp, blk, nth, nullptr, 0, nullptr, nullptr); break;
        default: break;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_moe_pre8_mix_t6_out(
    const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u,
    float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) {
    if (per_u <= 0) return;
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const tf_fitq::Seg* sp = segs + si;
    const int blk = int(blockIdx.x) - si * per_u;
    const int nth = min(tf_fitq::Pre8W3::TOK, sp->ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        case 0: tf_fitq::gpre8_w3_seg<tf_fitq::SyAv4f4, true>(sp, blk, nth, y_f32, ldy, members, hdn_base); break;
        case 1: tf_fitq::gpre8_w3_seg<tf_fitq::SyAvT2p5, true>(sp, blk, nth, y_f32, ldy, members, hdn_base); break;
        case 2: tf_fitq::gpre8_w3_seg<tf_fitq::SyAvT3, true>(sp, blk, nth, y_f32, ldy, members, hdn_base); break;
        case 3: tf_fitq::gpre8_w3_seg<tf_fitq::Fq10T3p5, true>(sp, blk, nth, y_f32, ldy, members, hdn_base); break;
        case 4: tf_fitq::gpre8_w3_seg<tf_fitq::Fq10T4, true>(sp, blk, nth, y_f32, ldy, members, hdn_base); break;
        case 5: tf_fitq::gpre8_w3_seg<tf_fitq::Fq10T5, true>(sp, blk, nth, y_f32, ldy, members, hdn_base); break;
        case 6: tf_fitq::gpre8_w3_seg<tf_fitq::Fq10T6, true>(sp, blk, nth, y_f32, ldy, members, hdn_base); break;
        default: break;
    }
}


// ---- Fused T=2..16 MoE plan+rot and single-launch u1f pipeline -------------------------------------------
// Adapted from GPTware TensorFold (Copyright 2026 GPTware / TensorFold contributors, Apache-2.0)
// and Morrowmake FITQ kernels (Copyright 2026 Morrowmake, Apache-2.0).
// Extended for Strata:
//   - CUDA-graph-safe self-resetting sync barriers (zero host-incremented epochs)
//   - Full mixed-width per-expert code dispatch (t2/t2p5/t3/t3p5/t4/t5/t6/plain8)
//   - Both down_proj rot_in=256 and rot_in=512 (FWHT-512)
//   - Direct FP32 or BF16 input rotation without a separate f32->bf16 launch

// Fused selfplan_t16_fast + rot_2048: CTA 0 builds TOK=16 segments/codes, CTAs 1..rows rotate one row each.
// Code-agnostic: supports all mixed-width experts and both dn_rot_in=256 and dn_rot_in=512.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_planrot_t16_fast(
    MoePlan p, MoeSide gu, MoeSide dn, MoeMix mx_gu, MoeMix mx_dn,
    int single_gu, int single_dn, uint8_t* codes_gu, uint8_t* codes_dn, int* live_out,
    const uint16_t* __restrict__ x_bf16, const float* __restrict__ x_f32,
    const uint32_t* __restrict__ gu_isign, int rows) {
    using namespace tf_fitq;
    __shared__ union {
        struct {
            int s_cnt[256];
            int s_run[256];
            int s_wsum[8];
            int s_picks[1024];
        } pl;
        struct {
            float sm_f[2048];
            float r_mx[4];
            int r_sum[4];
        } rt;
    } sh;
    const int tid = int(threadIdx.x);
    if (blockIdx.x == 0) {
        const int E = p.experts;
        const int P = p.npairs;
        sh.pl.s_cnt[tid] = 0;
        __syncthreads();
        if (P <= 1024) {
            for (int i = tid; i < P; i += 256) {
                const int e = p.picks[i];
                sh.pl.s_picks[i] = e;
                if (e >= 0 && e < E) atomicAdd(&sh.pl.s_cnt[e], 1);
            }
        } else {
            for (int i = tid; i < P; i += 256) {
                const int e = p.picks[i];
                if (e >= 0 && e < E) atomicAdd(&sh.pl.s_cnt[e], 1);
            }
        }
        __syncthreads();
        const int c = (tid < E) ? sh.pl.s_cnt[tid] : 0;
        const int nch = (c > 0) ? ((c + 15) >> 4) : 0;
        int first = 0, seg0 = 0, tot_seg = 0;
        if (P < 65536) {
            int tot_pk = 0;
            const int pk_excl = w6_scan256_excl((nch << 16) | c, sh.pl.s_wsum, &tot_pk);
            first = pk_excl & 0xFFFF;
            seg0 = pk_excl >> 16;
            tot_seg = tot_pk >> 16;
        } else {
            int tot_p = 0;
            first = w6_scan256_excl(c, sh.pl.s_wsum, &tot_p);
            __syncthreads();
            seg0 = w6_scan256_excl(nch, sh.pl.s_wsum, &tot_seg);
        }
        sh.pl.s_run[tid] = first;
        __syncthreads();
        const int slots = p.slots;
        const bool p2 = (slots > 0) && ((slots & (slots - 1)) == 0);
        const int shft = p2 ? (__ffs(slots) - 1) : 0;
        if (P <= 1024) {
            for (int i = tid; i < P; i += 256) {
                const int e = sh.pl.s_picks[i];
                if (e >= 0 && e < E) {
                    const int pos = atomicAdd(&sh.pl.s_run[e], 1);
                    const_cast<int*>(p.members)[pos] = i;
                    p.tok[pos] = p2 ? (i >> shft) : (i / slots);
                    p.sidx[pos] = e;
                }
            }
        } else {
            for (int i = tid; i < P; i += 256) {
                const int e = p.picks[i];
                if (e >= 0 && e < E) {
                    const int pos = atomicAdd(&sh.pl.s_run[e], 1);
                    const_cast<int*>(p.members)[pos] = i;
                    p.tok[pos] = p2 ? (i >> shft) : (i / slots);
                    p.sidx[pos] = e;
                }
            }
        }
        if (c > 0) {
            const int per_gu = gu.n128 >> 7, per_dn = dn.n128 >> 7;
            const uint8_t cd_gu = single_gu >= 0 ? uint8_t(single_gu) : mx_gu.code[mx_gu.of[tid]];
            const uint8_t cd_dn = single_dn >= 0 ? uint8_t(single_dn) : mx_dn.code[mx_dn.of[tid]];
            for (int ch = 0; ch < nch; ++ch) {
                const int si = seg0 + ch;
                if (si < p.nitems) {
                    const int cf = first + 16 * ch;
                    const int cc = min(16, c - 16 * ch);
                    moe_seg(gu.segs[si], gu, gu.w + tid, cc, p.tok + cf, 0, cf, si * per_gu);
                    moe_seg(dn.segs[si], dn, dn.w + tid, cc, nullptr, cf, cf, si * per_dn);
                    codes_gu[si] = cd_gu;
                    codes_dn[si] = cd_dn;
                }
            }
        }
        if (tid == 0) {
            const int live = min(tot_seg, p.nitems);
            live_out[0] = live;
            live_out[1] = live;
        }
        return;
    }
    const int row = int(blockIdx.x) - 1;
    if (row < rows && tid < 128) {
        int8_t* fx = const_cast<int8_t*>(gu.xq) + size_t(row) * gu.ldx;
        float* famax = const_cast<float*>(gu.xamax) + row;
        int* fsum = const_cast<int*>(gu.xsum) + row;
        if (x_f32 != nullptr)
            w5_rot2048_4w_f32(x_f32 + size_t(row) * 2048, gu_isign, sh.rt.sm_f, fx, famax, fsum, sh.rt.r_mx, sh.rt.r_sum);
        else
            w5_rot2048_4w(x_bf16 + size_t(row) * 2048, gu_isign, sh.rt.sm_f, fx, famax, fsum, sh.rt.r_mx, sh.rt.r_sum);
    }
}

namespace {

constexpr int U1F_NW = 8;

template <class Dec>
__device__ __forceinline__ void u1f_core128(const void* wblk, int k0, int k1, const int8_t* xrow, int* red, int4& v) {
    using namespace tf_fitq;
    constexpr int W = Dec::WORDS, WCH = W / 4;
    constexpr bool USE_U4 = dec_fq10_u4<Dec>();
    constexpr bool TWO_ACC = dec_fq10_u4_twoacc<Dec>();
    constexpr bool PIPE = W <= 32;
    constexpr int NW = U1F_NW;
    const int tid = int(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int acc[FJ][4];
    int accs[TWO_ACC ? FJ : 1][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[j][r] = 0;
            if constexpr (TWO_ACC) accs[j][r] = 0;
        }
    Seg s0{};
    s0.xq = xrow;
    const U4Lane u4l(s0, 1, lane);
    const bool x_act = USE_U4 ? (g < 2) : (g == 0);
    const uint4* base = reinterpret_cast<const uint4*>(wblk) + lane;
    const int nk = k1 - k0;
    uint32_t wd[PIPE ? 2 : 1][W];
    uint4 bq[PIPE ? 2 : 1];
    auto load = [&](int j, uint32_t (&wv)[W], uint4& b) {
        const uint4* wp = base + size_t(k0 + j) * WCH * 32;
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 q = ldg_stream16(wp + c * 32);
            wv[4 * c] = q.x; wv[4 * c + 1] = q.y; wv[4 * c + 2] = q.z; wv[4 * c + 3] = q.w;
        }
        b = x_act ? ldg_b16(xrow + 16 * t + (k0 + j) * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto comp = [&](const uint32_t (&wv)[W], const uint4& b) {
        if constexpr (USE_U4) {
            u4_fq10_tile_x<Dec>(acc, accs, wv, u4l, b);
        } else {
#pragma unroll
            for (int f = 0; f < FF; ++f)
#pragma unroll
                for (int j = 0; j < FJ; ++j) {
                    uint32_t a[4];
                    tile_regs<Dec>(wv, j, f, a);
                    mma_u8(acc[j], a, f ? b.z : b.x, f ? b.w : b.y);
                }
        }
    };
    if constexpr (PIPE) {
        if (w < nk) load(w, wd[0], bq[0]);
#pragma unroll 1
        for (int j = w; j < nk; j += 2 * NW) {
            const int j2 = j + NW;
            if (j2 < nk) load(j2, wd[1], bq[1]);
            comp(wd[0], bq[0]);
            if (j2 < nk) {
                if (j2 + NW < nk) load(j2 + NW, wd[0], bq[0]);
                comp(wd[1], bq[1]);
            }
        }
    } else {
#pragma unroll 1
        for (int j = w; j < nk; j += NW) {
            load(j, wd[0], bq[0]);
            comp(wd[0], bq[0]);
        }
    }
    if constexpr (USE_U4) {
        if constexpr (TWO_ACC) u4_fq10_fold<Dec>(acc, accs);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int u[2][2];
#pragma unroll
            for (int jj = 0; jj < 2; ++jj)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * q + jj;
                    const int o = __shfl_sync(0xffffffffu, acc[j][2 * h], (lane & ~3) | 3);
                    u[jj][h] = acc[j][2 * h] + (acc[j][2 * h + 1] << 4) - (o << 7);
                }
            if (t == 0)
                *reinterpret_cast<int4*>(red + w * 128 + 16 * g + 4 * q) =
                    make_int4(u[0][0], u[0][1], u[1][0], u[1][1]);
        }
    } else {
        if (t == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(red + w * 128 + 16 * g + 4 * q) =
                    make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
        }
    }
    __syncthreads();
    if (w == 0) {
        int4 q = *reinterpret_cast<const int4*>(red + 4 * lane);
#pragma unroll
        for (int k = 1; k < NW; ++k) {
            const int4 o = *reinterpret_cast<const int4*>(red + k * 128 + 4 * lane);
            q.x += o.x; q.y += o.y; q.z += o.z; q.w += o.w;
        }
        v = q;
    }
}

__device__ __forceinline__ void u1f_epi(const tf_fitq::MoeW& mw, int4 v, int row0, int n, const float* amax_p,
                                        const int* sum_p, int lane, float (&z)[4]) {
    using namespace tf_fitq;
    const uint2 sv = row0 < n ? *reinterpret_cast<const uint2*>(mw.srow + row0) : make_uint2(0u, 0u);
    const float cx = fmul(mw.c, i2f(*sum_p)), mg = fmul(*amax_p, mw.g);
    z[0] = epi_z(v.x, cx, mg, uint16_t(sv.x));
    z[1] = epi_z(v.y, cx, mg, uint16_t(sv.x >> 16));
    z[2] = epi_z(v.z, cx, mg, uint16_t(sv.y));
    z[3] = epi_z(v.w, cx, mg, uint16_t(sv.y >> 16));
    fwht_out(z, lane, mw.bo);
    if (mw.osign && row0 < n) {
        const uint32_t sb = (mw.osign[row0 >> 5] >> (row0 & 31)) & 15u;
#pragma unroll
        for (int q = 0; q < 4; ++q) z[q] = fneg_if(z[q], (sb >> q) & 1u);
    }
}

struct U1F {
    const MoeSide* gu;
    const MoeSide* dn;
    int pair, L, T, e, tok;
    int* red;
    unsigned* hgu_tag;
};

// Whole-block gate_up slice for tpp in {1, 2, 4, 8} (each CTA owns 8 / tpp complete 128-row blocks).
template <class Dec>
__device__ __forceinline__ void u1f_gu(U1F& a) {
    using namespace tf_fitq;
    const MoeSide& m = *a.gu;
    const MoeW mw = m.w[a.e];
    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
    const int b0 = (8 * a.L) / a.T, b1 = (8 * (a.L + 1)) / a.T;
    const float* amax_p = m.xamax + a.tok;
    const int* sum_p = m.xsum + a.tok;
    const int8_t* xrow = m.xq + size_t(a.tok) * m.ldx;
    for (int b = b0; b < b1; ++b) {
        const uint4* wblk = reinterpret_cast<const uint4*>(mw.w) + size_t(b) * m.kt * (Dec::WORDS / 4) * 32;
        int4 v;
        u1f_core128<Dec>(wblk, 0, m.kt, xrow, a.red, v);
        __syncthreads();
        if (w == 0) {
            float z[4];
            const int row0 = b * 128 + 4 * lane;
            u1f_epi(mw, v, row0, m.n, amax_p, sum_p, lane, z);
            if (row0 < m.n)
                *reinterpret_cast<uint2*>(m.out + size_t(a.pair) * m.ldo + row0) =
                    make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                               uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
            if (a.T > 1) {
                __threadfence();
                __syncwarp();
                if (lane == 0) w6_st_rel_u32(a.hgu_tag + size_t(a.pair) * 8 + b, 1u);
            }
        }
        __syncthreads();
    }
}

// Whole-block down slice for tpp in {1, 2, 4, 8} (each CTA owns 16 / tpp complete 128-row blocks).
template <class Dec>
__device__ __forceinline__ void u1f_dn(U1F& a, float* y, int ldy) {
    using namespace tf_fitq;
    const MoeSide& m = *a.dn;
    const MoeW mw = m.w[a.e];
    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
    const int b0 = (16 * a.L) / a.T, b1 = (16 * (a.L + 1)) / a.T;
    const float* amax_p = m.xamax + a.pair;
    const int* sum_p = m.xsum + a.pair;
    const int8_t* xrow = m.xq + size_t(a.pair) * m.ldx;
    for (int b = b0; b < b1; ++b) {
        const uint4* wblk = reinterpret_cast<const uint4*>(mw.w) + size_t(b) * m.kt * (Dec::WORDS / 4) * 32;
        int4 v;
        u1f_core128<Dec>(wblk, 0, m.kt, xrow, a.red, v);
        __syncthreads();
        if (w == 0) {
            float z[4];
            const int row0 = b * 128 + 4 * lane;
            u1f_epi(mw, v, row0, m.n, amax_p, sum_p, lane, z);
            if (row0 < m.n)
                *reinterpret_cast<float4*>(y + size_t(a.pair) * ldy + row0) =
                    make_float4(bf2f_bits(f2bf_bits(z[0])), bf2f_bits(f2bf_bits(z[1])),
                                bf2f_bits(f2bf_bits(z[2])), bf2f_bits(f2bf_bits(z[3])));
        }
        __syncthreads();
    }
}

}  // namespace

// Single-launch T=2..16 MoE pipeline (rot + gate_up + SiLU*up + rot256/512 + down):
//   - grid = pairs * tpp CTAs, tpp in {1, 2, 4, 8}, strictly <= GPU resident CTA capacity (never deadlocks).
//   - Self-resetting sync tags inside gu.cnt (100% CUDA-graph-capture-safe across infinite replays).
//   - Full mixed-width expert dispatch + both dn_rot_in=256 and dn_rot_in=512 + direct FP32/BF16 input.
extern "C" __global__ void __launch_bounds__(32 * U1F_NW, 2) tf_fitq_moe_u1f(
    MoePlan p, MoeSide gu, MoeSide dn, MoeMix gu_mx, MoeMix dn_mx,
    const uint16_t* __restrict__ x_bf16, const float* __restrict__ x_f32,
    const uint32_t* __restrict__ gu_isign, const uint32_t* __restrict__ dn_isign, int dn_sstride,
    int topk, int gu_sc, int dn_sc, int dn_rot_in, int tpp, float* __restrict__ y, int ldy) {
    using namespace tf_fitq;
    __shared__ float sm_rot[2048];
    __shared__ float sm_rmx[4];
    __shared__ int sm_rsum[4];

    const int bid = int(blockIdx.x), tid = int(threadIdx.x);
    const int rows = p.npairs / topk;
    const int pair = bid / tpp;
    const int L = bid - pair * tpp;
    const int tok = pair / topk;

    // Self-resetting sync slots inside gu.cnt (total 1536 u32 words < kKsSlots = 2048):
    unsigned* rot_tag    = gu.cnt;          // 0..15
    unsigned* tok_dn_cnt = gu.cnt + 32;     // 32..47
    unsigned* act_tag    = gu.cnt + 64;     // 64..191
    unsigned* exp_dn_dn  = gu.cnt + 256;    // 256..383
    unsigned* hgu_tag    = gu.cnt + 512;    // 512..1535 (128 pairs * 8 blocks)

    if (bid < rows) {
        if (tid < 128) {
            int8_t* fx = const_cast<int8_t*>(gu.xq) + size_t(bid) * gu.ldx;
            float* famax = const_cast<float*>(gu.xamax) + bid;
            int* fsum = const_cast<int*>(gu.xsum) + bid;
            if (x_f32 != nullptr)
                w5_rot2048_4w_f32(x_f32 + size_t(bid) * 2048, gu_isign, sm_rot, fx, famax, fsum, sm_rmx, sm_rsum);
            else
                w5_rot2048_4w(x_bf16 + size_t(bid) * 2048, gu_isign, sm_rot, fx, famax, fsum, sm_rmx, sm_rsum);
        }
        __syncthreads();
        if (tid == 0) w6_st_rel_u32(rot_tag + bid, 1u);
    }

    if (tid == 0) {
        while (w6_ld_acq_u32(rot_tag + tok) == 0u) __nanosleep(64);
    }
    __syncthreads();

    const int e = p.picks[pair];
    if (e >= 0 && e < p.experts) {
        U1F a{};
        a.gu = &gu;
        a.dn = &dn;
        a.pair = pair;
        a.L = L;
        a.T = tpp;
        a.e = e;
        a.tok = tok;
        a.red = reinterpret_cast<int*>(sm_rot);
        a.hgu_tag = hgu_tag;

        switch (gu_sc >= 0 ? gu_sc : int(gu_mx.code[gu_mx.of[e]])) {
            case 0: u1f_gu<SyAv4f4>(a); break;
            case 1: u1f_gu<SyAvT2p5>(a); break;
            case 2: u1f_gu<SyAvT3>(a); break;
            case 3: u1f_gu<Fq10T3p5Gx>(a); break;
            case 4: u1f_gu<Fq10T4Gx>(a); break;
            case 5: u1f_gu<Fq10T5Gx>(a); break;
            case 6: u1f_gu<Fq10T6Gx>(a); break;
            case 7: u1f_gu<T8>(a); break;
            default: break;
        }

        if (L == 0) {
            if (tpp > 1) {
                if (tid == 0) {
                    for (int b = 0; b < 8; ++b)
                        while (w6_ld_acq_u32(hgu_tag + size_t(pair) * 8 + b) == 0u) __nanosleep(64);
                }
                __syncthreads();
            }
            if (tid < 64) {
                const uint32_t* sg = dn_isign ? (dn_isign + size_t(e) * dn_sstride) : nullptr;
                w5_act_rot256_2w(gu.out + size_t(pair) * gu.ldo, sg,
                                 const_cast<int8_t*>(dn.xq) + size_t(pair) * dn.ldx,
                                 const_cast<float*>(dn.xamax) + pair, const_cast<int*>(dn.xsum) + pair,
                                 sm_rmx, sm_rsum, dn_rot_in, sm_rot);
            }
            __syncthreads();
            if (tpp > 1 && tid == 0) w6_st_rel_u32(act_tag + pair, 1u);
        } else {
            if (tid == 0) {
                while (w6_ld_acq_u32(act_tag + pair) == 0u) __nanosleep(64);
            }
            __syncthreads();
        }

        switch (dn_sc >= 0 ? dn_sc : int(dn_mx.code[dn_mx.of[e]])) {
            case 0: u1f_dn<SyAv4f4>(a, y, ldy); break;
            case 1: u1f_dn<SyAvT2p5>(a, y, ldy); break;
            case 2: u1f_dn<SyAvT3>(a, y, ldy); break;
            case 3: u1f_dn<Fq10T3p5Gx>(a, y, ldy); break;
            case 4: u1f_dn<Fq10T4Gx>(a, y, ldy); break;
            case 5: u1f_dn<Fq10T5Gx>(a, y, ldy); break;
            case 6: u1f_dn<Fq10T6Gx>(a, y, ldy); break;
            case 7: u1f_dn<T8>(a, y, ldy); break;
            default: break;
        }
    }

    __syncthreads();
    if (tid == 0) {
        if (w7_atom_acqrel_u32(exp_dn_dn + pair, 1u) + 1u == unsigned(tpp)) {
            exp_dn_dn[pair] = 0u;
            if (tpp > 1) {
                act_tag[pair] = 0u;
                for (int b = 0; b < 8; ++b) hgu_tag[size_t(pair) * 8 + b] = 0u;
            }
            if (w7_atom_acqrel_u32(tok_dn_cnt + tok, 1u) + 1u == unsigned(topk)) {
                tok_dn_cnt[tok] = 0u;
                rot_tag[tok] = 0u;
            }
        }
    }
}
