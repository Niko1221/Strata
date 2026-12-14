// FITQ 1.0 decode instances (t2, t2p5, t3, t3p5, t4, t5, t6, plain8): 1..128 rows, u4v, table, narrow, 8p, 16k.
#include "fitq_rot.cuh"
#include "fitq_narrow.cuh"
#include "fitq_dec64.cuh"
#include "fitq_sk.cuh"
#include "fitq_t8_u1.cuh"

#define TF_FITQ_DEC(NAME, DEC, NTX, MB)                                                                                \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_##NAME##_##NTX(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_FULL, NTX, 4, 1, NTX == 2 && MB == 4>(segs, nseg, rows);          \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_##NAME##_##NTX##_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_ACC, NTX, 4, 1, NTX == 2 && MB == 4>(segs, nseg, rows);           \
    }

TF_FITQ_DEC(t2, SyAv4f4, 1, 4) TF_FITQ_DEC(t2, SyAv4f4, 2, 4)
TF_FITQ_DEC(t2p5, SyAvT2p5, 1, 4) TF_FITQ_DEC(t2p5, SyAvT2p5, 2, 4)
TF_FITQ_DEC(t3, SyAvT3, 1, 4) TF_FITQ_DEC(t3, SyAvT3, 2, 3)
TF_FITQ_DEC(t3p5, Fq10T3p5, 1, 2) TF_FITQ_DEC(t3p5, Fq10T3p5, 2, 2)
TF_FITQ_DEC(t4, Fq10T4, 1, 2) TF_FITQ_DEC(t4, Fq10T4, 2, 2)
TF_FITQ_DEC(t5, Fq10T5, 1, 2) TF_FITQ_DEC(t5, Fq10T5, 2, 2)
TF_FITQ_DEC(t6, Fq10T6, 1, 2) TF_FITQ_DEC(t6, Fq10T6, 2, 2)
TF_FITQ_DEC(plain8, T8, 1, 2) TF_FITQ_DEC(plain8, T8, 2, 2)

// Split-trellis 8-bit 2-stage PIPE1 instances (_p_1, _p_2).
TF_FITQ_DEC(t3p5_p, Fq10T3p5P, 1, 2) TF_FITQ_DEC(t3p5_p, Fq10T3p5P, 2, 2)
TF_FITQ_DEC(t4_p, Fq10T4P, 1, 2) TF_FITQ_DEC(t4_p, Fq10T4P, 2, 2)
TF_FITQ_DEC(t5_p, Fq10T5P, 1, 2) TF_FITQ_DEC(t5_p, Fq10T5P, 2, 2)
TF_FITQ_DEC(t6_p, Fq10T6P, 1, 2) TF_FITQ_DEC(t6_p, Fq10T6P, 2, 2)

// High-occupancy (MB=3, zero spills) instances for 5..8 rows (t3p5/t4/t5) and 9..16 rows (plain8).
TF_FITQ_DEC(t3p5_p3, Fq10T3p5P, 1, 3)
TF_FITQ_DEC(t4_p3, Fq10T4P, 1, 3)
TF_FITQ_DEC(t5_p3, Fq10T5P, 1, 3)
TF_FITQ_DEC(plain8_p3, T8, 2, 3)

// Half-tile pipelined plain8 decode (zero extra regs, MB=3 for 1..8 rows).
TF_FITQ_DEC(plain8_hp, T8Pipe, 1, 3)

// Split-trellis zero-sum u4v instances: _4v (1..4 rows for t3p5..t6) and _8v (5..8 rows for t3p5/t4).
#define TF_FITQ_DEC_U4V(NAME, DEC, MB)                                                                                 \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_##NAME(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows, const __grid_constant__ tf_fitq::VsTab vs) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_FULL, 1, 4>(segs, nseg, rows, vs);                                \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_##NAME##_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows, const __grid_constant__ tf_fitq::VsTab vs) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_ACC, 1, 4>(segs, nseg, rows, vs);                                 \
    }
TF_FITQ_DEC_U4V(t3p5_4v, Fq10T3p5U4v, 2)
TF_FITQ_DEC_U4V(t3p5_8v, Fq10T3p5U8v, 3)
TF_FITQ_DEC_U4V(t4_4v, Fq10T4U4v, 2)
TF_FITQ_DEC_U4V(t4_8v, Fq10T4U8v, 2)
TF_FITQ_DEC_U4V(t5_4v, Fq10T5U4v, 2)
TF_FITQ_DEC_U4V(t6_4v, Fq10T6U4v, 2)

// 17..32 rows (4 n8 tiles, opt-in shared memory).
TF_FITQ_DEC(t2, SyAv4f4, 4, 1) TF_FITQ_DEC(t2p5, SyAvT2p5, 4, 1) TF_FITQ_DEC(t3, SyAvT3, 4, 1)
TF_FITQ_DEC(t3p5, Fq10T3p5, 4, 1) TF_FITQ_DEC(t4, Fq10T4, 4, 1) TF_FITQ_DEC(t5, Fq10T5, 4, 1)
TF_FITQ_DEC(t6, Fq10T6, 4, 1) TF_FITQ_DEC(plain8, T8, 4, 1)

// Compact 32 KiB 2-half reduction plain8 for 17..32 rows (occ86=2 on 99 KiB GPUs, zero spills).
extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_dec_plain8_4c(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::gdec_plain8_4c_body<tf_fitq::V_FULL>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_dec_plain8_4c_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::gdec_plain8_4c_body<tf_fitq::V_ACC>(segs, nseg, rows);
}

// 33..64 rows (two 32-row halves on neighbouring CTAs).
#define TF_FITQ_DEC64(NAME, DEC)                                                                                       \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_8(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_FULL, 4, 4, 2>(segs, nseg, rows);                                 \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_8_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_ACC, 4, 4, 2>(segs, nseg, rows);                                  \
    }
TF_FITQ_DEC64(t2, SyAv4f4) TF_FITQ_DEC64(t2p5, SyAvT2p5) TF_FITQ_DEC64(t3, SyAvT3)
TF_FITQ_DEC64(t3p5, Fq10T3p5) TF_FITQ_DEC64(t4, Fq10T4) TF_FITQ_DEC64(t5, Fq10T5)
TF_FITQ_DEC64(t6, Fq10T6) TF_FITQ_DEC64(plain8, T8)

// 33..64 rows with each weight tile read once (fitq_dec64.cuh).
#define TF_FITQ_DEC64P(NAME, DEC)                                                                                      \
    extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_dec_##NAME##_8p(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec64_body<tf_fitq::DEC, tf_fitq::V_FULL>(segs, nseg, rows);                                        \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 2) tf_fitq_dec_##NAME##_8p_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec64_body<tf_fitq::DEC, tf_fitq::V_ACC>(segs, nseg, rows);                                         \
    }
TF_FITQ_DEC64P(t2, SyAv4f4) TF_FITQ_DEC64P(t2p5, SyAvT2p5) TF_FITQ_DEC64P(t3, SyAvT3)
TF_FITQ_DEC64P(t3p5, Fq10T3p5) TF_FITQ_DEC64P(t4, Fq10T4) TF_FITQ_DEC64P(t5, Fq10T5)
TF_FITQ_DEC64P(t6, Fq10T6) TF_FITQ_DEC64P(plain8, T8)

// 65..128 rows (four 32-row quarters on neighbouring CTAs).
#define TF_FITQ_DEC128(NAME, DEC)                                                                                      \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_16(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_FULL, 4, 4, 4>(segs, nseg, rows);                                 \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_16_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_ACC, 4, 4, 4>(segs, nseg, rows);                                  \
    }
TF_FITQ_DEC128(t2, SyAv4f4) TF_FITQ_DEC128(t2p5, SyAvT2p5) TF_FITQ_DEC128(t3, SyAvT3)
TF_FITQ_DEC128(t3p5, Fq10T3p5) TF_FITQ_DEC128(t4, Fq10T4) TF_FITQ_DEC128(t5, Fq10T5)
TF_FITQ_DEC128(t6, Fq10T6) TF_FITQ_DEC128(plain8, T8)

// 65..128 rows as stream-K shares (fitq_sk.cuh).
#define TF_FITQ_DEC16K(NAME, DEC)                                                                                      \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_16k(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_sk_body<tf_fitq::DEC, tf_fitq::V_FULL>(segs, nseg, rows);                                        \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128, 1) tf_fitq_dec_##NAME##_16k_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_sk_body<tf_fitq::DEC, tf_fitq::V_ACC>(segs, nseg, rows);                                         \
    }
TF_FITQ_DEC16K(t2, SyAv4f4) TF_FITQ_DEC16K(t2p5, SyAvT2p5) TF_FITQ_DEC16K(t3, SyAvT3)
TF_FITQ_DEC16K(t3p5, Fq10T3p5) TF_FITQ_DEC16K(t4, Fq10T4) TF_FITQ_DEC16K(t5, Fq10T5)
TF_FITQ_DEC16K(t6, Fq10T6) TF_FITQ_DEC16K(plain8, T8)

// Device-built segment tables for routed experts (Kernels.decodeTable).
#define TF_FITQ_DEC_TABLE(NAME, DEC, MB)                                                                               \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_table_##NAME(const tf_fitq::Seg* __restrict__ segs, int nseg, int rows) { \
        tf_fitq::gdec_body<tf_fitq::DEC, tf_fitq::V_FULL, 2, 4, 1, MB == 4>(segs, nseg, rows);                        \
    }
TF_FITQ_DEC_TABLE(t2, SyAv4f4, 4) TF_FITQ_DEC_TABLE(t2p5, SyAvT2p5, 4) TF_FITQ_DEC_TABLE(t3, SyAvT3, 4)
TF_FITQ_DEC_TABLE(t3p5, Fq10T3p5, 2) TF_FITQ_DEC_TABLE(t4, Fq10T4, 2) TF_FITQ_DEC_TABLE(t5, Fq10T5, 2)
TF_FITQ_DEC_TABLE(t6, Fq10T6, 2) TF_FITQ_DEC_TABLE(plain8, T8, 2)

// Narrow one-segment launches of fewer 128-row blocks than SMs (fitq_narrow.cuh).
#define TF_FITQ_NARROW(NAME, DEC, NTX)                                                                                 \
    extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_dec_narrow_##NAME##_##NTX(const tf_fitq::Seg seg, int rows) { \
        tf_fitq::narrow_body<tf_fitq::DEC, tf_fitq::V_FULL, NTX>(seg, rows);                                           \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_dec_narrow_##NAME##_##NTX##_sums(const tf_fitq::Seg seg, int rows) { \
        tf_fitq::narrow_body<tf_fitq::DEC, tf_fitq::V_ACC, NTX>(seg, rows);                                            \
    }
TF_FITQ_NARROW(t2, SyAv4f4, 1) TF_FITQ_NARROW(t2, SyAv4f4, 2)
TF_FITQ_NARROW(t2p5, SyAvT2p5, 1) TF_FITQ_NARROW(t2p5, SyAvT2p5, 2)
TF_FITQ_NARROW(t3, SyAvT3, 1) TF_FITQ_NARROW(t3, SyAvT3, 2)
TF_FITQ_NARROW(t3p5, Fq10T3p5, 1) TF_FITQ_NARROW(t3p5, Fq10T3p5, 2)
TF_FITQ_NARROW(t4, Fq10T4, 1) TF_FITQ_NARROW(t4, Fq10T4, 2)
TF_FITQ_NARROW(t5, Fq10T5, 1) TF_FITQ_NARROW(t5, Fq10T5, 2)
TF_FITQ_NARROW(t6, Fq10T6, 1) TF_FITQ_NARROW(t6, Fq10T6, 2)
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_dec_narrow_plain8_1(const tf_fitq::Seg seg, int rows) {
    tf_fitq::narrow_body<tf_fitq::T8, tf_fitq::V_FULL, 1>(seg, rows);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_dec_narrow_plain8_1_sums(const tf_fitq::Seg seg, int rows) {
    tf_fitq::narrow_body<tf_fitq::T8, tf_fitq::V_ACC, 1>(seg, rows);
}
TF_FITQ_NARROW(plain8, T8, 2)

extern "C" __global__ void __launch_bounds__(256) tf_fitq_dec_narrow_plain8_q16_w8_1(const tf_fitq::Seg seg, int rows) {
    tf_fitq::narrow_plain8_q16_body<8, 1>(seg, rows);
}
extern "C" __global__ void __launch_bounds__(256) tf_fitq_dec_narrow_plain8_q16_w8_2(const tf_fitq::Seg seg, int rows) {
    tf_fitq::narrow_plain8_q16_body<8, 2>(seg, rows);
}
extern "C" __global__ void __launch_bounds__(512) tf_fitq_dec_narrow_plain8_q16_w16_1(const tf_fitq::Seg seg, int rows) {
    tf_fitq::narrow_plain8_q16_body<16, 1>(seg, rows);
}
extern "C" __global__ void __launch_bounds__(512) tf_fitq_dec_narrow_plain8_q16_w16_2(const tf_fitq::Seg seg, int rows) {
    tf_fitq::narrow_plain8_q16_body<16, 2>(seg, rows);
}

// Roofline small-row (1..16 rows) dense decode: t3p5_4v MB=3 + zero-spill Stream-K (fitq_sk.cuh).
TF_FITQ_DEC_U4V(t3p5_4v_mb3, Fq10T3p5U4v, 3)

#define TF_FITQ_DEC_SK_U4V(NAME, DEC, MB)                                                                              \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_sk_##NAME(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows, const __grid_constant__ tf_fitq::VsTab vs) { \
        tf_fitq::gdec_sk_small_body<tf_fitq::DEC, tf_fitq::V_FULL, 1>(segs, nseg, rows, vs);                           \
    }
TF_FITQ_DEC_SK_U4V(t3p5_4v, Fq10T3p5U4v, 3)
TF_FITQ_DEC_SK_U4V(t4_4v, Fq10T4U4v, 3)
TF_FITQ_DEC_SK_U4V(t5_4v, Fq10T5U4v, 2)
TF_FITQ_DEC_SK_U4V(t6_4v, Fq10T6U4v, 2)

#define TF_FITQ_DEC_SK(NAME, DEC, NTX, MB)                                                                             \
    extern "C" __global__ void __launch_bounds__(128, MB) tf_fitq_dec_sk_##NAME(const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gdec_sk_small_body<tf_fitq::DEC, tf_fitq::V_FULL, NTX>(segs, nseg, rows);                             \
    }
TF_FITQ_DEC_SK(t3p5_p3_1, Fq10T3p5P, 1, 3)
TF_FITQ_DEC_SK(t4_p3_1, Fq10T4P, 1, 3)
TF_FITQ_DEC_SK(t5_p3_1, Fq10T5P, 1, 3)
TF_FITQ_DEC_SK(t6_p_1, Fq10T6P, 1, 2)
TF_FITQ_DEC_SK(t3p5_p_2, Fq10T3p5P, 2, 2)
TF_FITQ_DEC_SK(t4_p_2, Fq10T4P, 2, 2)
TF_FITQ_DEC_SK(t5_p_2, Fq10T5P, 2, 2)
TF_FITQ_DEC_SK(t6_p_2, Fq10T6P, 2, 2)
TF_FITQ_DEC_SK(plain8_p3_2, T8, 2, 3)

// Half-tile software-pipelined plain8 at 9..16 rows (T8Pipe, NT=2, MB=2, zero extra registers).
TF_FITQ_DEC(plain8_hp, T8Pipe, 2, 2)

// Compact 1-row (1u) plain8 (4 warps x 4 CTAs/SM = 16 warps/SM, 2 KiB SMEM, 0 spills, exact divisor of kt=32/64).
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_plain8_u1(const __grid_constant__ tf_fitq::SegTab segs, int nseg) {
    tf_fitq::t8_u1_body<4, tf_fitq::V_FULL>(segs, nseg);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_plain8_u1_sums(const __grid_constant__ tf_fitq::SegTab segs, int nseg) {
    tf_fitq::t8_u1_body<4, tf_fitq::V_ACC>(segs, nseg);
}

// ===== Fused M=1 local-SMEM rot_2048 + dense decode kernels (0 global sync, 0 spills sm_80/sm_86) =====
namespace tf_fitq {

// Local-SMEM M=1 fused rot_2048 + Stream-K plain8_u1 (128t, MB=3, 10 KiB SMEM, 0 spills, 0 global xq write/read).
FQ_DEV void rot_sk_t8_u1_body(const SegTab& segs, int nseg, const uint16_t* __restrict__ in, const uint32_t* __restrict__ isign) {
    extern __shared__ int4 dec_sm[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(dec_sm);
    float* tmp = reinterpret_cast<float*>(s_xq + 2048);
    __shared__ float s_amax, r_mx[4];
    __shared__ int s_sum, r_sum[4];
    rot_2048_4w_one<2048>(in, isign, s_xq, &s_amax, &s_sum, tmp, r_mx, r_sum);
    __syncthreads();
    int* sm = reinterpret_cast<int*>(tmp);
    const int w = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31, g = lane >> 2, t = lane & 3;
    const float xamax0 = s_amax;
    const int xsum0 = s_sum;
    int tot = 0;
    for (int i = 0; i < nseg; ++i) tot += (segs.s[i].n128 >> 7) * segs.s[i].kt;
    if (tot <= 0) return;
    const int ctas = int(gridDim.x), me = int(blockIdx.x);
    auto bnd = [&](int idx) {
        if (idx <= 0) return 0;
        if (idx >= ctas) return tot;
        const int raw = int((int64_t(idx) * tot) / ctas);
        const int r = (raw + 2) & ~3;
        return r < tot ? r : tot;
    };
    const int t0 = bnd(me), t1 = bnd(me + 1);
    if (t0 >= t1 || t0 >= tot) return;
    int si = 0, base = 0;
    while (si + 1 < nseg && t0 >= base + (segs.s[si].n128 >> 7) * segs.s[si].kt) {
        base += (segs.s[si].n128 >> 7) * segs.s[si].kt;
        ++si;
    }
    int cur = t0;
    while (cur < t1) {
        const Seg& seg = segs.s[si];
        const int nb = seg.n128 >> 7, kt_n = seg.kt;
        const int seg_end = base + nb * kt_n;
        const int end = t1 < seg_end ? t1 : seg_end;
        while (cur < end) {
            const int lt = cur - base;
            const int blk = lt / kt_n, it0 = blk * kt_n;
            const int a = lt - it0, b = kt_n < end - base - it0 ? kt_n : end - base - it0;
            const bool direct = (a == 0 && b == kt_n);
            int acc[FJ][4];
#pragma unroll
            for (int j = 0; j < FJ; ++j) for (int r = 0; r < 4; ++r) acc[j][r] = 0;
            const int8_t* xp = s_xq + 16 * t;
            const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * kt_n * 16 * 32 + lane;
            auto load_h = [&](int kt, int half, uint32_t (&wh)[32]) {
                const uint4* p = wp + (size_t(kt) * 16 + half * 8) * 32;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const uint4 v = ldg_stream16(p + c * 32);
                    wh[4 * c] = v.x; wh[4 * c + 1] = v.y; wh[4 * c + 2] = v.z; wh[4 * c + 3] = v.w;
                }
            };
            auto load_x = [&](int kt) -> uint4 {
                return (g == 0) ? *reinterpret_cast<const uint4*>(xp + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
            };
            auto comp_h = [&](int j0, const uint32_t (&wh)[32], uint4 bq) {
#pragma unroll
                for (int f = 0; f < 2; ++f)
#pragma unroll
                    for (int dj = 0; dj < 4; ++dj) {
                        uint32_t a4[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) a4[i] = wh[REG(dj, f, i)];
                        mma_u8(acc[j0 + dj], a4, f ? bq.z : bq.x, f ? bq.w : bq.y);
                    }
            };
            uint32_t wh[2][32];
            uint4 bq[2];
            const int kt0 = a + w;
            if (kt0 < b) {
                load_h(kt0, 0, wh[0]);
                bq[0] = load_x(kt0);
#pragma unroll 1
                for (int kt = kt0; kt < b; kt += 4) {
                    load_h(kt, 1, wh[1]);
                    comp_h(0, wh[0], bq[0]);
                    const int kn = kt + 4;
                    if (kn < b) { load_h(kn, 0, wh[0]); bq[1] = load_x(kn); }
                    comp_h(4, wh[1], bq[0]);
                    if (kn < b) bq[0] = bq[1];
                }
            }
            if (t == 0) {
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    *reinterpret_cast<int4*>(sm + w * 128 + 16 * g + 4 * q) =
                        make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
            }
            __syncthreads();
            if (w == 0) {
                int4 v = *reinterpret_cast<const int4*>(sm + 4 * lane);
#pragma unroll
                for (int k = 1; k < 4; ++k) {
                    const int4 q = *reinterpret_cast<const int4*>(sm + k * 128 + 4 * lane);
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                }
                const int row0 = blk * 128 + 4 * lane;
                int* pa = seg.acc + row0;
                if (direct) {
                    const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                    epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
                } else {
                    red_add(pa, v.x); red_add(pa + 1, v.y); red_add(pa + 2, v.z); red_add(pa + 3, v.w);
                    __syncwarp();
                    int done = 0;
                    if (lane == 0) {
                        const unsigned add = unsigned(b - a);
                        done = (arrive_acq_rel(seg.cnt + blk, add) + add == unsigned(kt_n)) ? 1 : 0;
                    }
                    if (__shfl_sync(0xffffffffu, done, 0)) {
                        const int4 totv = ld_cg4(pa);
                        st_cg4(pa, make_int4(0, 0, 0, 0));
                        const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                        epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, totv);
                        if (lane == 0) seg.cnt[blk] = 0;
                    }
                }
            }
            __syncthreads();
            cur = base + it0 + b;
        }
        base = seg_end;
        ++si;
    }
}

// Warp-Partitioned-N global weight slice (4 warps x 32 rows, 0 SMEM staging, 0 __syncthreads in K-loop).
template <class Dec> struct DecW3Global;

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA, bool P1, int U4V_NT4, bool U4V_R2, bool GX_U4>
struct DecW3Global<FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>> {
    using Dec = FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>;
    static constexpr int NF = (F_BITS == 2) ? 4 : (F_BITS == 3) ? 6 : 8;
    uint32_t wc[5];
    uint32_t wf[NF];

    FQ_DEV void load(const uint4* __restrict__ p, int wr) {
        static_assert(KS_C == 8, "DecW3Global requires KS_C == 8");
        const uint4 c = ldg_b16(p + wr * 32);
        const uint32_t pw = __ldg(reinterpret_cast<const uint32_t*>(p + ((wr + 3) & 3) * 32) + 3);
        wc[0] = pw; wc[1] = c.x; wc[2] = c.y; wc[3] = c.z; wc[4] = c.w;
        constexpr int C_CH = Dec::W_C / 4;
        if constexpr (F_BITS == 4) {
            const uint4 f0 = ldg_stream16(p + (C_CH + 2 * wr) * 32);
            const uint4 f1 = ldg_stream16(p + (C_CH + 2 * wr + 1) * 32);
            wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
            wf[4] = f1.x; wf[5] = f1.y; wf[6] = f1.z; wf[7] = f1.w;
        } else if constexpr (F_BITS == 3) {
            const int bch = C_CH + ((3 * wr) >> 1);
            const uint4 f0 = ldg_b16(p + bch * 32);
            const uint4 f1 = ldg_b16(p + (bch + 1) * 32);
            if ((wr & 1) == 0) {
                wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w; wf[4] = f1.x; wf[5] = f1.y;
            } else {
                wf[0] = f0.z; wf[1] = f0.w; wf[2] = f1.x; wf[3] = f1.y; wf[4] = f1.z; wf[5] = f1.w;
            }
        } else {
            const uint4 f0 = ldg_stream16(p + (C_CH + wr) * 32);
            wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
        }
    }

    FQ_DEV void decode(int dj, int f, uint32_t (&a)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tl = REG(dj, f, i);
            const int k_off = (tl + 1) >> 2;
            const int r8 = (tl + 1) & 3;
            uint32_t x = (r8 == 0) ? wc[k_off] : __byte_perm(wc[k_off + 1], wc[k_off], r8 == 1 ? 0x6543 : r8 == 2 ? 0x5432 : 0x4321);
            if constexpr (L_BITS < 32) x &= ((1u << L_BITS) - 1u);
            const uint32_t A = x * fq10_k0(tl & 3);
            uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            if constexpr (N_NIBBLES == 3) c += (x * fq10_k1(tl & 3)) & 0x0F0F0F0Fu;
            uint32_t fv;
            if constexpr (F_BITS == 2) {
                const uint32_t wfv = wf[tl >> 2];
                const int sh = tl & 3;
                fv = (sh == 0) ? (wfv & 0x03030303u) : ((wfv >> (2 * sh)) & 0x03030303u);
            } else if constexpr (F_BITS == 3) {
                const int gg = tl >> 3, sh = tl & 7;
                const uint32_t u0 = wf[3 * gg], u1 = wf[3 * gg + 1], u2 = wf[3 * gg + 2];
                if (sh == 0) fv = u0 & 0x07070707u;
                else if (sh == 1) fv = (u0 >> 3) & 0x07070707u;
                else if (sh == 2) fv = u1 & 0x07070707u;
                else if (sh == 3) fv = (u1 >> 3) & 0x07070707u;
                else if (sh == 4) fv = u2 & 0x07070707u;
                else if (sh == 5) fv = (u2 >> 3) & 0x07070707u;
                else if (sh == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            } else {
                const uint32_t wfv = wf[tl >> 1];
                fv = (tl & 1) ? ((wfv >> 4) & 0x0F0F0F0Fu) : (wfv & 0x0F0F0F0Fu);
            }
            if constexpr (SC == 1) a[i] = c + DELTA * fv;
            else a[i] = SC * c + DELTA * fv;
        }
    }
};

// Local-SMEM M=1 fused rot_2048 + Warp-Partitioned-N Stream-K t5/t6 (128t, MB=4, ~92 regs vs 220, 0 spills).
template <class Dec, int K_DIM>
FQ_DEV void rot_sk_fq10p_m1_body(const SegTab& segs, int nseg, const uint16_t* __restrict__ in, const uint32_t* __restrict__ isign) {
    extern __shared__ int4 dec_sm[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(dec_sm);
    float* tmp = reinterpret_cast<float*>(s_xq + K_DIM);
    __shared__ float s_amax, r_mx[4];
    __shared__ int s_sum, r_sum[4];
    rot_2048_4w_one<K_DIM>(in, isign, s_xq, &s_amax, &s_sum, tmp, r_mx, r_sum);
    __syncthreads();
    int* sm = reinterpret_cast<int*>(tmp);
    const int wr = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31, g = lane >> 2, t = lane & 3;
    const float xamax0 = s_amax;
    const int xsum0 = s_sum;
    constexpr int WCH = Dec::WORDS / 4;
    int tot = 0;
    for (int i = 0; i < nseg; ++i) tot += (segs.s[i].n128 >> 7) * segs.s[i].kt;
    if (tot <= 0) return;
    const int ctas = int(gridDim.x), me = int(blockIdx.x);
    auto bnd = [&](int idx) {
        if (idx <= 0) return 0;
        if (idx >= ctas) return tot;
        return int((int64_t(idx) * tot) / ctas);
    };
    const int t0 = bnd(me), t1 = bnd(me + 1);
    if (t0 >= t1 || t0 >= tot) return;
    int si = 0, base = 0;
    while (si + 1 < nseg && t0 >= base + (segs.s[si].n128 >> 7) * segs.s[si].kt) {
        base += (segs.s[si].n128 >> 7) * segs.s[si].kt;
        ++si;
    }
    int cur = t0;
    while (cur < t1) {
        const Seg& seg = segs.s[si];
        const int nb = seg.n128 >> 7, kt_n = seg.kt;
        const int seg_end = base + nb * kt_n;
        const int end = t1 < seg_end ? t1 : seg_end;
        while (cur < end) {
            const int lt = cur - base;
            const int blk = lt / kt_n, it0 = blk * kt_n;
            const int a = lt - it0, b = kt_n < end - base - it0 ? kt_n : end - base - it0;
            const bool direct = (a == 0 && b == kt_n);
            int acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
            const int8_t* xp = s_xq + 16 * t;
            const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * kt_n * WCH * 32 + lane;
            DecW3Global<Dec> ws[2];
            uint4 bq[2];
            auto load_t = [&](int kt, DecW3Global<Dec>& dst, uint4& bx) {
                dst.load(wp + size_t(kt) * WCH * 32, wr);
                bx = (g == 0) ? *reinterpret_cast<const uint4*>(xp + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
            };
            auto comp_t = [&](const DecW3Global<Dec>& src, uint4 bx) {
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    uint32_t a0[4], a1[4];
                    src.decode(0, f, a0);
                    src.decode(1, f, a1);
                    mma_u8(acc[0], a0, f ? bx.z : bx.x, f ? bx.w : bx.y);
                    mma_u8(acc[1], a1, f ? bx.z : bx.x, f ? bx.w : bx.y);
                }
            };
            if (a < b) {
                load_t(a, ws[0], bq[0]);
#pragma unroll 1
                for (int kt = a; kt < b; kt += 2) {
                    if (kt + 1 < b) load_t(kt + 1, ws[1], bq[1]);
                    comp_t(ws[0], bq[0]);
                    if (kt + 1 < b) {
                        if (kt + 2 < b) load_t(kt + 2, ws[0], bq[0]);
                        comp_t(ws[1], bq[1]);
                    }
                }
            }
            if (t == 0) {
                *reinterpret_cast<int4*>(sm + 16 * g + 4 * wr) = make_int4(acc[0][0], acc[0][2], acc[1][0], acc[1][2]);
            }
            __syncthreads();
            if (wr == 0) {
                const int4 v = *reinterpret_cast<const int4*>(sm + 4 * lane);
                const int row0 = blk * 128 + 4 * lane;
                int* pa = seg.acc + row0;
                if (direct) {
                    const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                    epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
                } else {
                    red_add(pa, v.x); red_add(pa + 1, v.y); red_add(pa + 2, v.z); red_add(pa + 3, v.w);
                    __syncwarp();
                    int done = 0;
                    if (lane == 0) {
                        const unsigned add = unsigned(b - a);
                        done = (arrive_acq_rel(seg.cnt + blk, add) + add == unsigned(kt_n)) ? 1 : 0;
                    }
                    if (__shfl_sync(0xffffffffu, done, 0)) {
                        const int4 totv = ld_cg4(pa);
                        st_cg4(pa, make_int4(0, 0, 0, 0));
                        const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                        epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, totv);
                        if (lane == 0) seg.cnt[blk] = 0;
                    }
                }
            }
            cur = base + it0 + b;
            if (cur < t1) __syncthreads();
        }
        base = seg_end;
        ++si;
    }
}

// Local-SMEM M=1 fused rot_2048 + non-atomic st_cg4 plain8_u1 (128t, MB=4, 10 KiB SMEM, 0 spills, 0 red_add).
FQ_DEV void rot_u1_plain8_2k_body(const SegTab& segs, int nseg, const uint16_t* __restrict__ in, const uint32_t* __restrict__ isign) {
    extern __shared__ int4 dec_sm[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(dec_sm);
    float* tmp = reinterpret_cast<float*>(s_xq + 2048);
    __shared__ float s_amax, r_mx[4];
    __shared__ int s_sum, r_sum[4];
    rot_2048_4w_one<2048>(in, isign, s_xq, &s_amax, &s_sum, tmp, r_mx, r_sum);
    __syncthreads();
    int* sm = reinterpret_cast<int*>(tmp);
    unsigned* flag = reinterpret_cast<unsigned*>(sm + 4 * 128);
    const int tid = int(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const float xamax0 = s_amax;
    const int xsum0 = s_sum;
    const int total = segs.s[nseg - 1].unit0 + segs.s[nseg - 1].units;
    for (int u = int(blockIdx.x); u < total; u += int(gridDim.x)) {
        int si = 0;
        while (si + 1 < nseg && u >= segs.s[si].unit0 + segs.s[si].units) ++si;
        const Seg& seg = segs.s[si];
        const int lu = u - seg.unit0, nks = seg.nks, blk = lu / nks, split = lu - blk * nks;
        const int k_start = (split * seg.kt) / nks, kt1 = ((split + 1) * seg.kt) / nks, kt0 = k_start + w;
        int acc[FJ][4];
#pragma unroll
        for (int j = 0; j < FJ; ++j) for (int r = 0; r < 4; ++r) acc[j][r] = 0;
        const int8_t* xp = s_xq + 16 * t;
        const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * seg.kt * 16 * 32 + lane;
        auto load_h = [&](int kt, int half, uint32_t (&wh)[32]) {
            const uint4* p = wp + (size_t(kt) * 16 + half * 8) * 32;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint4 v = ldg_stream16(p + c * 32);
                wh[4 * c] = v.x; wh[4 * c + 1] = v.y; wh[4 * c + 2] = v.z; wh[4 * c + 3] = v.w;
            }
        };
        auto load_x = [&](int kt) -> uint4 {
            return (g == 0) ? *reinterpret_cast<const uint4*>(xp + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
        };
        auto comp_h = [&](int j0, const uint32_t (&wh)[32], uint4 bq) {
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int dj = 0; dj < 4; ++dj) {
                    uint32_t a4[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a4[i] = wh[REG(dj, f, i)];
                    mma_u8(acc[j0 + dj], a4, f ? bq.z : bq.x, f ? bq.w : bq.y);
                }
        };
        uint32_t wh[2][32];
        uint4 bq[2];
        if (kt0 < kt1) {
            load_h(kt0, 0, wh[0]);
            bq[0] = load_x(kt0);
#pragma unroll 1
            for (int kt = kt0; kt < kt1; kt += 4) {
                load_h(kt, 1, wh[1]);
                comp_h(0, wh[0], bq[0]);
                const int kn = kt + 4;
                if (kn < kt1) { load_h(kn, 0, wh[0]); bq[1] = load_x(kn); }
                comp_h(4, wh[1], bq[0]);
                if (kn < kt1) bq[0] = bq[1];
            }
        }
        if (t == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(sm + w * 128 + 16 * g + 4 * q) =
                    make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
        }
        __syncthreads();
        const int row0 = blk * 128 + 4 * lane;
        const size_t slot = size_t(TOKPAD) * seg.n128;
        if (w == 0) {
            int4 v = *reinterpret_cast<const int4*>(sm + 4 * lane);
#pragma unroll
            for (int k = 1; k < 4; ++k) {
                const int4 q = *reinterpret_cast<const int4*>(sm + k * 128 + 4 * lane);
                v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
            }
            if (nks == 1) {
                const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
            } else {
                st_cg4(seg.acc + split * slot + row0, v);
            }
        }
        if (nks > 1) {
            __syncthreads();
            if (tid == 0) *flag = (arrive_acq_rel(seg.cnt + blk, 1u) == unsigned(nks - 1)) ? 1u : 0u;
            __syncthreads();
            if (*flag && w == 0) {
                int* p0 = seg.acc + row0;
                int4 totv = ld_cg4(p0);
                for (int k = 1; k < nks; ++k) {
                    const int4 r = ld_cg4(p0 + k * slot);
                    totv.x += r.x; totv.y += r.y; totv.z += r.z; totv.w += r.w;
                }
                const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, totv);
                if (lane == 0) seg.cnt[blk] = 0;
            }
        }
        if (u + int(gridDim.x) < total) __syncthreads();
    }
}

// Warp-Partitioned-N non-atomic st_cg4 split-K decode for t5/t6 (128t, MB=4, <=128 regs, 4/8 KiB SMEM, 0 spills).
template <class Dec, int NT>
FQ_DEV void narrow_wn_fq10_body(const SegTab& segs, int nseg, int rows) {
    extern __shared__ int4 dec_sm[];
    int* red = reinterpret_cast<int*>(dec_sm);
    unsigned* flag = reinterpret_cast<unsigned*>(red + 8 * NT * RSTR);
    const int tid = int(threadIdx.x), wr = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nt = rows < 8 * NT ? rows : 8 * NT;
    constexpr int WCH = Dec::WORDS / 4;
    const int total = segs.s[nseg - 1].unit0 + segs.s[nseg - 1].units;
    for (int u = int(blockIdx.x); u < total; u += int(gridDim.x)) {
        int si = 0;
        while (si + 1 < nseg && u >= segs.s[si].unit0 + segs.s[si].units) ++si;
        const Seg& seg = segs.s[si];
        const int lu = u - seg.unit0, nks = seg.nks, blk = lu / nks, ks = lu - blk * nks;
        const int kt0 = (ks * seg.kt) / nks, kt1 = ((ks + 1) * seg.kt) / nks;
        const int8_t* xp[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int slot = 8 * n + g;
            xp[n] = slot < nt ? seg.xq + size_t(seg.tok_in ? seg.tok_in[slot] : slot) * seg.ldx + 16 * t : fq_zero_x + 16 * t;
        }
        int acc[2][NT][4];
#pragma unroll
        for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < NT; ++n) for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;
        const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * seg.kt * WCH * 32 + lane;
        DecW3Global<Dec> ws[2];
        uint4 bq[2][NT];
        auto load_t = [&](int kt, DecW3Global<Dec>& dst, uint4 (&bx)[NT]) {
            dst.load(wp + size_t(kt) * WCH * 32, wr);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int sl = 8 * n + g;
                bx[n] = (sl < nt) ? ldg_b16(xp[n] + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto comp_t = [&](const DecW3Global<Dec>& src, const uint4 (&bx)[NT]) {
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                uint32_t a0[4], a1[4];
                src.decode(0, f, a0);
                src.decode(1, f, a1);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    mma_u8(acc[0][n], a0, f ? bx[n].z : bx[n].x, f ? bx[n].w : bx[n].y);
                    mma_u8(acc[1][n], a1, f ? bx[n].z : bx[n].x, f ? bx[n].w : bx[n].y);
                }
            }
        };
        if (kt0 < kt1) {
            load_t(kt0, ws[0], bq[0]);
#pragma unroll 1
            for (int kt = kt0; kt < kt1; kt += 2) {
                if (kt + 1 < kt1) load_t(kt + 1, ws[1], bq[1]);
                comp_t(ws[0], bq[0]);
                if (kt + 1 < kt1) {
                    if (kt + 2 < kt1) load_t(kt + 2, ws[0], bq[0]);
                    comp_t(ws[1], bq[1]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int col = 8 * n + 2 * t + c;
                if (col < nt) {
                    *reinterpret_cast<int4*>(red + col * RSTR + ((16 * g + 4 * wr) ^ rsw(col))) =
                        make_int4(acc[0][n][c], acc[0][n][2 + c], acc[1][n][c], acc[1][n][2 + c]);
                }
            }
        __syncthreads();
        const int row0 = blk * 128 + 4 * lane;
        const size_t slot = size_t(TOKPAD) * seg.n128;
        if (nks == 1) {
            EpiIn ei;
            epi_in<4>(ei, seg, row0, wr, nt, lane, 0);
#pragma unroll
            for (int i = 0; i < 2 * NT; ++i) {
                const int n = wr + i * 4;
                if (n >= nt) break;
                const int4 v = *reinterpret_cast<const int4*>(red + n * RSTR + ((4 * lane) ^ rsw(n)));
                epi_a8_rows_sb(seg, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2 * NT; ++i) {
                const int n = wr + i * 4;
                if (n >= nt) break;
                const int4 v = *reinterpret_cast<const int4*>(red + n * RSTR + ((4 * lane) ^ rsw(n)));
                st_cg4(seg.acc + ks * slot + size_t(n) * seg.n128 + row0, v);
            }
            __syncthreads();
            if (tid == 0) *flag = (arrive_acq_rel(seg.cnt + blk, 1u) == unsigned(nks - 1)) ? 1u : 0u;
            __syncthreads();
            if (*flag) {
                EpiIn ei;
                epi_in<4>(ei, seg, row0, wr, nt, lane, 0);
#pragma unroll
                for (int i = 0; i < 2 * NT; ++i) {
                    const int n = wr + i * 4;
                    if (n >= nt) break;
                    int* p0 = seg.acc + size_t(n) * seg.n128 + row0;
                    int4 v = ld_cg4(p0);
                    for (int k = 1; k < nks; ++k) {
                        const int4 r = ld_cg4(p0 + k * slot);
                        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
                    }
                    epi_a8_rows_sb(seg, n, row0, ei.sv, ei.sb, __shfl_sync(0xffffffffu, ei.cx, i), __shfl_sync(0xffffffffu, ei.mg, i), lane, v);
                }
                if (tid == 0) seg.cnt[blk] = 0;
            }
        }
        if (u + int(gridDim.x) < total) __syncthreads();
    }
}

// Local-SMEM M=1 fused rot_4096 + narrow_plain8 (256t, MB=1, 20 KiB SMEM, 0 spills, 1.29x faster at nks=4).
FQ_DEV void narrow_rot_plain8_m1_body(const Seg& seg, const uint16_t* __restrict__ in, const uint32_t* __restrict__ isign) {
    extern __shared__ int4 dec_sm[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(dec_sm);
    float* tmp = reinterpret_cast<float*>(s_xq + 4096);
    __shared__ float s_amax, r_mx[8];
    __shared__ int s_sum, r_sum[8];
    rot_4096_8w_one(in, isign, s_xq, &s_amax, &s_sum, tmp, r_mx, r_sum);
    __syncthreads();
    int* red = reinterpret_cast<int*>(tmp);
    unsigned* flag = reinterpret_cast<unsigned*>(red + NARROW_WARPS * RSTR);
    const int tid = int(threadIdx.x), w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const float xamax0 = s_amax;
    const int xsum0 = s_sum;
    const int end = seg.unit0 + seg.units;
    for (int u = dealt(seg.unit0, int(blockIdx.x), int(gridDim.x)); u < end; u += int(gridDim.x)) {
        const int lu = u - seg.unit0;
        const int ks = lu % seg.nks, blk = lu / seg.nks;
        const int kt0 = ks * seg.kts, kt1 = min(seg.kt, kt0 + seg.kts);
        int acc[FJ][4];
#pragma unroll
        for (int j = 0; j < FJ; ++j) for (int r = 0; r < 4; ++r) acc[j][r] = 0;
        const int8_t* xp = s_xq + 16 * t;
        const uint4* wp = reinterpret_cast<const uint4*>(seg.w) + size_t(blk) * seg.kt * 16 * 32 + lane;
        auto load_h = [&](int kt, int half, uint32_t (&wh)[32]) {
            const uint4* p = wp + (size_t(kt) * 16 + half * 8) * 32;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint4 v = ldg_stream16(p + c * 32);
                wh[4 * c] = v.x; wh[4 * c + 1] = v.y; wh[4 * c + 2] = v.z; wh[4 * c + 3] = v.w;
            }
        };
        auto load_x = [&](int kt) -> uint4 {
            return (g == 0) ? *reinterpret_cast<const uint4*>(xp + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
        };
        auto comp_h = [&](int j0, const uint32_t (&wh)[32], uint4 b) {
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int dj = 0; dj < 4; ++dj) {
                    uint32_t a[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = wh[REG(dj, f, i)];
                    mma_u8(acc[j0 + dj], a, f ? b.z : b.x, f ? b.w : b.y);
                }
        };
        uint32_t wh[2][32];
        uint4 bq[2];
        if (kt0 + w < kt1) {
            load_h(kt0 + w, 0, wh[0]);
            bq[0] = load_x(kt0 + w);
#pragma unroll 1
            for (int kt = kt0 + w; kt < kt1; kt += NARROW_WARPS) {
                load_h(kt, 1, wh[1]);
                comp_h(0, wh[0], bq[0]);
                const int kn = kt + NARROW_WARPS;
                if (kn < kt1) { load_h(kn, 0, wh[0]); bq[1] = load_x(kn); }
                comp_h(4, wh[1], bq[0]);
                if (kn < kt1) bq[0] = bq[1];
            }
        }
        if (t == 0) {
            int* r0 = red + w * RSTR;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(r0 + ((16 * g + 4 * q) ^ rsw(0))) =
                    make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
        }
        __syncthreads();
        const int nks = seg.nks;
        const size_t at = size_t(blk) * 128 + 4 * lane, slot = size_t(TOKPAD) * seg.n128;
        if (w == 0) {
            const int4 v = plane_sum<NARROW_WARPS, RSTR>(red, 0, lane);
            if (nks == 1) {
                const int row0 = blk * 128 + 4 * lane;
                const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
            } else {
                st_cg4(seg.acc + ks * slot + at, v);
            }
        }
        if (nks > 1) {
            __syncthreads();
            if (tid == 0) *flag = arrive_acq_rel(seg.cnt + blk, 1u) == unsigned(nks - 1) ? 1u : 0u;
            __syncthreads();
            if (*flag && w == 0) {
                int* p0 = seg.acc + at;
                int4 v = ld_cg4(p0), q = ld_cg4(p0 + slot);
                for (int k = 2; k < nks; ++k) {
                    const int4 r = ld_cg4(p0 + k * slot);
                    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                    q = r;
                }
                v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                const int row0 = blk * 128 + 4 * lane;
                const float cx = fmul(seg.c, i2f(xsum0)), mg = fmul(xamax0, seg.g);
                epi_a8_rows(seg, 0, row0, epi_scales(seg, row0), cx, mg, lane, v);
                if (lane == 0) seg.cnt[blk] = 0;
            }
        }
        __syncthreads();
    }
}

}  // namespace tf_fitq

extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_dec_rot_sk_plain8_u1(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_t8_u1_body(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_sk_t5_m1_2k(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_fq10p_m1_body<tf_fitq::Fq10T5P, 2048>(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_sk_t6_m1_2k(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_fq10p_m1_body<tf_fitq::Fq10T6P, 2048>(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_sk_t6_m1_4k(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_sk_fq10p_m1_body<tf_fitq::Fq10T6P, 4096>(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_rot_u1_plain8_2k(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::rot_u1_plain8_2k_body(segs, nseg, in, isign);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_narrow_wn_t5_1(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::narrow_wn_fq10_body<tf_fitq::Fq10T5, 1>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_narrow_wn_t5_2(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::narrow_wn_fq10_body<tf_fitq::Fq10T5, 2>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_narrow_wn_t6_1(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::narrow_wn_fq10_body<tf_fitq::Fq10T6, 1>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_dec_narrow_wn_t6_2(
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) {
    tf_fitq::narrow_wn_fq10_body<tf_fitq::Fq10T6, 2>(segs, nseg, rows);
}
extern "C" __global__ void __launch_bounds__(256, 1) tf_fitq_dec_rot_narrow_plain8_m1(
        const tf_fitq::Seg seg, const uint16_t* in, const uint32_t* isign) {
    tf_fitq::narrow_rot_plain8_m1_body(seg, in, isign);
}
