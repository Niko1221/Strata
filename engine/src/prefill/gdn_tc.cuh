// src/prefill/gdn_tc.cuh - the chunked DeltaNet recurrence's scan on the tensor cores (STRATA_GDN_TC=1), sm_80+, and
// sm_75 on the one-buffer plan (ONE).
//
// Included inside the anonymous namespace of src/prefill/kernels.cu and of src/prefill/gdn_rec_parity.cu, after
// gdn_chunk_scan_kernel (the harness runs the engine's kernels verbatim: one text, included twice).  It uses S, HK, HV,
// C, VPK, GCH, GSB, GTP, gdn_cp16 / gdn_cp_commit / gdn_cp_wait_all from there and reads no environment.
//
// gdn_chunk_scan_kernel's chunk algebra (kernels.cu, "STRATA_GDN_CHUNKED=1"), every product transposed so that a
// warp's slice of the state is the mma A operand and never leaves its registers: a block per value head, warp w owns
// value columns 16w..16w+15 of S^T (16 columns x 128 rows = 16 m16n8 f32 accumulator tiles, 64 registers a lane) and
// all 32 tokens of a chunk, so not one product couples two warps:
//   X^T  (16c x 32i) = S0^T . K^T        f16x3, k = state row (8 k16-steps), n = token (4 tiles)
//   QS^T (16c x 32t) = S0^T . Q^T        the same A fragments
//   Y^T  (16c x 32i) = beta_i (V^T - e_i X^T)                                     elementwise on the accumulators
//   D^T  (16c x 32i) = Y^T . T^T         f16x3, k = token i' (2 steps), n = token i: T is zero above its diagonal,
//                                        so 6 of 8 tiles (as P below)
//   o^T  (16c x 32t) = e_t QS^T + D^T . P^T   f16x3, k = i (2 steps), n = t: P zero above its diagonal (6 of 8 tiles)
//   Dd^T (16c x 32i) = f_i D^T,  f_i = exp(gL - gamma_i)
//   S^T  (16c x 128r) = eL S0^T + Dd^T . K    f16x3, k = token (2 steps), n = state row (16 tiles)
// 324 mma a warp a chunk; the only shared data are the staged inputs (k, q, T and P as f16 hi / lo images, v, the
// per-token scalars), one barrier a chunk.
//
// Numerics (the harness holds the result within 1e-4 of gdn_rec_kh_kernel, as the FP32 chunked pair): an f16 operand
// is split x = hi + lo, hi = f16(x), lo = f16(x - hi), and a product takes hi.hi + hi.lo + lo.hi, dropping lo.lo: with
// both parts normal that is within 3 x 2^-22 |a||b| of the exact product, the 3xTF32 bound, at half the tensor time.
// For the low part to be normal the operand's largest entry must sit in [2^14, 2^15), which a power of two does
// exactly: k and q (unit vectors after gdn_l2_kernel) carry 2^8, P (|P| <= 1) 2^8, the state 2^es from a warp max
// per chunk, Y^T 2^ey and D^T 2^ed likewise, T = (I + A)^-1 (no a-priori bound) 2^et from the prep's warp max; the
// powers are taken out of the per-token scalars and of the accumulator before and after the mma (one FMUL an
// element, exact).  (D^T = Y^T T^T on tf32x3 with T split at use, the form before this one, cost 30 mma, 32 shuffles
// and 48 tf32 conversions a warp a chunk against 18 mma now; measured in the commit that changed it.)
#if !defined(__HIPCC__)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_GDN_TC_SM80 1
#define STRATA_GDN_TC_SM75 0
#elif __CUDA_ARCH__ == 750
#define STRATA_GDN_TC_SM80 0
#define STRATA_GDN_TC_SM75 1   // Turing: every m16n8k16 is two m16n8k8 (gtc_mma_f16); the 8c scan, single-buffered
#else
#define STRATA_GDN_TC_SM80 0   // device code for older cards: the wrappers trap (gdn_rec_tc never launches there)
#define STRATA_GDN_TC_SM75 0
#endif

constexpr int GTC_KP = S + 8;     // f16 k / q rows: a 272-B stride puts the 8 rows of a ldmatrix 8x8 on 8 distinct 16-B lanes
constexpr int GTC_VP = S + 4;     // f32 v rows: lane (gid, tig) reads word 264 tig + gid, 32 distinct banks
constexpr int GTC_PP = GCH + 8;   // f16 T / P rows: an 80-B stride, 8 rows on distinct 16-B lanes
constexpr int GTC_CW = S / 16;    // consumer warps a block: 16 value columns each
// dynamic shared memory a block, two buffers each: k / q hi / lo, v, (z), T hi / lo, P hi / lo, the token scalars
// (beta, exp(gamma), exp(gL - gamma), gamma) as float4, (the norm's o^2 partials), T's scale 2^-et: 124,944 B
// without the fused norm, 160,784 with it (the 166,912 opt-in of GA100)
template <bool NORM>
constexpr size_t kTcScanSmem = 2 * (4 * GCH * GTC_KP * 2 + GCH * GTC_VP * 4 + (NORM ? GCH * GTC_VP * 4 : 0) +
                                    4 * GCH * GTC_PP * 2 + GCH * 16 + (NORM ? GCH * GTC_CW * 4 : 0)) + 16;
static_assert(kTcScanSmem<false> == 124944 && kTcScanSmem<true> == 160784, "gdn_tc.cuh: the shared-memory plan");
// SPLIT (the 99-KB cards: sm_86 / sm_89 / sm_120): only k / q hi / lo and the token scalars stay double-buffered; v, T and P
// (one buffer) are staged for the next chunk after this chunk's last read of them, so that load overlaps the state update:
// 97,808 B against the 101,376 B opt-in of those cards (the full plan needs 124,944)
constexpr size_t kTcScanSmemSplit = 2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + GCH * GTC_VP * 4 + 4 * GCH * GTC_PP * 2 + 16;
static_assert(kTcScanSmemSplit == 97808, "gdn_tc.cuh: the split shared-memory plan");
// + the fused output norm's partial sums of squares [GTC_CW warps][GCH tokens] (SPLIT only): 98,832 B
constexpr size_t kTcScanSmemSplitNorm = kTcScanSmemSplit + GTC_CW * GCH * 4;
static_assert(kTcScanSmemSplitNorm == 98832, "gdn_tc.cuh: the split + norm shared-memory plan");
// ONE (Turing, sm_75: 64 KB opt-in, no cp.async): every buffer single, the next chunk staged after this chunk's last read
// (the state update), with plain copies: 62,480 B
constexpr size_t kTcScanSmemOne = 4 * GCH * GTC_KP * 2 + GCH * GTC_VP * 4 + 4 * GCH * GTC_PP * 2 + GCH * 16 + 16;
static_assert(kTcScanSmemOne == 62480, "gdn_tc.cuh: the one-buffer shared-memory plan");
// 8-column-per-warp transposed split plan (16 warps a head, NTL tiles of GTC_CW8 / NTL warps): at NTL = 4, 4 x HV blocks
// of 4 warps (128 threads, 32 columns a block) fill all 4 SM sub-partitions on 128 SMs (512 active TC pipes vs 256 for
// NTL = 2 or 2-warp NTL = 4).  v only stages S / NTL columns (+ 8 float pad for 16-B cp.async and 0-conflict LDS.64),
// plus 2 x 3 x (GTC_CW8 / NTL) floats for lockstep warp-pair max reduction (identical es / ey / ed to 16-col warps).
constexpr int GTC_CW8 = S / 8;
template <int NTL>
constexpr int kGtcVp8 = S / NTL + 8;
template <int NTL>
constexpr size_t kTcScan8cSmemSplit =
    2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + GCH * kGtcVp8<NTL> * 4 + 4 * GCH * GTC_PP * 2 + 16 + 2 * 3 * (GTC_CW8 / NTL) * 4;
static_assert(kTcScan8cSmemSplit<4> == 86128, "gdn_tc.cuh: the 8c split shared-memory plan");
// Compact NP=1 SMEM plan: omits unused kl/ql/tl/pl and warp-pair max scratch (46,096 B at NTL=4, 44,048 B at NTL=8 ->
// 2 blocks/SM fit inside 99 KiB on sm_120, allowing 256 CTAs at NTL=8 to execute in a single wave across all 170 SMs).
template <int NTL, int NP>
constexpr size_t kTcScan8cSmem =
    (NP == 1)
        ? (2 * (2 * GCH * GTC_KP * 2 + GCH * 16) + GCH * kGtcVp8<NTL> * 4 + 2 * GCH * GTC_PP * 2 + 16)
        : kTcScan8cSmemSplit<NTL>;
static_assert(kTcScan8cSmem<4, 1> == 46096 && kTcScan8cSmem<8, 1> == 44048, "gdn_tc.cuh: compact NP=1 8c SMEM plan");
// sm_75 (Turing, 64 KB of opt-in shared memory a block): gdn_tc_scan_8c_kernel's chunk algebra with every buffer
// single-buffered (k / q hi / lo, v, T / P hi / lo, the token scalars, T's scale, the warp-pair max).  At NTL = 4:
//   4 * GCH * GTC_KP * 2  = 34,816  (k hi, k lo, q hi, q lo; GTC_KP = 136)
//   GCH * (S / NTL + 4) * 4 = 32 * 36 * 4 = 4,608  (v, the +4 float pad keeps 2 * VP % 32 == 8: 32 banks)
//   4 * GCH * GTC_PP * 2  = 4 * 32 * 40 * 2 = 10,240  (T hi / lo, P hi / lo)
//   GCH * 16              = 512  (the token scalars as float4)
//   16 + 3 * (GTC_CW8 / NTL) * 4 = 16 + 48 = 64  (T's scale + pad, the warp-pair max)
// = 50,240 B = 49.06 KiB, inside the 50 KiB plan (and under Turing's 65,536 B opt-in per block).
template <int NTL>
constexpr size_t kTcScanSmemSm75 = (size_t) 4 * GCH * GTC_KP * 2 + (size_t) GCH * (S / NTL + 4) * 4 +
                                   (size_t) 4 * GCH * GTC_PP * 2 + (size_t) GCH * 16 + 16 + (size_t) 3 * (GTC_CW8 / NTL) * 4;
static_assert(kTcScanSmemSm75<4> == 50240, "gdn_tc.cuh: the sm_75 shared-memory plan");
static_assert(kTcScanSmemSm75<4> <= 51200, "gdn_tc.cuh: the sm_75 plan stays within 50 KiB");
// the prep's scratch for a super-block (gdn_tc_scratch, one a device, 60.3 MB): the T images x 2^et as
// [chunk][vh][2: hi, lo][GCH][GCH] f16 and their scales 2^-et as [chunk][vh], the token scalars as float4
// [chunk][vh][GCH], the k and q images x 2^8 as [chunk][qh][4: k hi, k lo, q hi, q lo][GCH][S] and the P images x 2^8
// as [chunk][vh][2: hi, lo][GCH][GCH] - every row a multiple of 16 B, so the scan stages all of it by cp.async
constexpr int GTC_NB = GSB / GCH;
struct GtcScratch {
    uint16_t* ti;
    float* te;
    float4* sc;
    uint16_t* kq;
    uint16_t* pi;
};
constexpr size_t kTcTiBytes = (size_t) GTC_NB * HV * 2 * GCH * GCH * 2, kTcTeBytes = (size_t) GTC_NB * HV * 4,
                 kTcScBytes = (size_t) GTC_NB * HV * GCH * 16, kTcKqBytes = (size_t) GTC_NB * HK * 4 * GCH * S * 2,
                 kTcPiBytes = (size_t) GTC_NB * HV * 2 * GCH * GCH * 2;
// the frozen total is Flash-Next's (HK 16, HV 48); any other shape is sized by the formulas above
static_assert(HV != 48 || HK != 16 || kTcTiBytes + kTcTeBytes + kTcScBytes + kTcKqBytes + kTcPiBytes == 60305408, "gdn_tc.cuh: the scratch plan");
// allocated on first use and kept, as gdn_chunk_scratch (kernels.cu); ti == nullptr when the card had no room
GtcScratch gdn_tc_scratch() {
    static unsigned char* bufs[64] = {};
    GtcScratch r = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return r; }
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL) && defined(STRATA_SCRATCH_LANE_HPP)   // (a test that includes this file alone has one lane)
    dev = strata::core::scratch_slot(dev);   // STRATA_PP_TWIN: two prompt units on one card, each with a scratch of its own
#endif
    if (bufs[dev] == nullptr && cudaMalloc((void**) &bufs[dev], kTcTiBytes + kTcTeBytes + kTcScBytes + kTcKqBytes + kTcPiBytes) != cudaSuccess) {
        cudaGetLastError();
        bufs[dev] = nullptr;
        return r;
    }
    unsigned char* p = bufs[dev];
    r.ti = reinterpret_cast<uint16_t*>(p);
    r.te = reinterpret_cast<float*>(p + kTcTiBytes);
    r.sc = reinterpret_cast<float4*>(p + kTcTiBytes + kTcTeBytes);
    r.kq = reinterpret_cast<uint16_t*>(p + kTcTiBytes + kTcTeBytes + kTcScBytes);
    r.pi = reinterpret_cast<uint16_t*>(p + kTcTiBytes + kTcTeBytes + kTcScBytes + kTcKqBytes);
    return r;
}

// the warp's largest of non-negative floats: their bits order as unsigned integers, so one redux.sync (sm_80).  Under
// the full mask: __activemask() does not reconverge the warp (CUDA guide), and the first call of the scan follows a
// lane-divergent branch (the L2 prefetch of tokens past the end, in the chunk two before the end whenever
// 0 < T - f_t0 < 32), so with it the lanes could reduce under a partial mask and disagree on es.  The harness build
// happened to close that branch (BSYNC) before the REDUX.MAX; the engine's build is a separate compile that nothing
// checks.  The kernel has no early return, so the full mask costs no reconvergence code.
__device__ __forceinline__ float gtc_warp_max(float v) {
#if STRATA_GDN_TC_SM80
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}
__device__ __forceinline__ float gtc_pow2(int e) { return __int_as_float((e + 127) << 23); }   // 2^e, |e| < 127
// the power of two that puts m = max |x| >= 0 in [2^14, 2^15): f16 hi never overflows (65504) and the low part of
// every entry within 2^-17 of the max stays normal; clamped so that the compensating powers stay far from f32's range
__device__ __forceinline__ int gtc_scale_exp(float m) {
    if (m == 0.0f) return 0;
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}

// ---- the tensor-core wrappers (PTX ISA "Matrix Fragments": lane = 4 gid + tig)
//   m16n8k16 f16: A a0 = (row gid, cols 2tig, 2tig+1) a1 = (gid+8, ..) a2 = (gid, 2tig+8..) a3 = (gid+8, 2tig+8..);
//                 B b0 = (k 2tig, 2tig+1; n gid) b1 = (k 2tig+8..; n gid); C/D c0 = (gid, 2tig) c1 = (gid, 2tig+1)
//                 c2 = (gid+8, 2tig) c3 = (gid+8, 2tig+1) - so two adjacent C tiles ARE the next product's A fragment
//   ldmatrix m8n8.x4.b16: lanes 8m..8m+7 give the row addresses of matrix m; a lane gets (row gid, cols 2tig, 2tig+1)
//                 of each matrix (the lower column in the low half), or with .trans (rows 2tig, 2tig+1; col gid)
__device__ __forceinline__ void gtc_ldsm_x4(uint32_t (&r)[4], const void* smem) {
#if STRATA_GDN_TC_SM80 || STRATA_GDN_TC_SM75
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem; __trap();
#endif
}
__device__ __forceinline__ void gtc_ldsm_x4_trans(uint32_t (&r)[4], const void* smem) {
#if STRATA_GDN_TC_SM80 || STRATA_GDN_TC_SM75
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem; __trap();
#endif
}
__device__ __forceinline__ void gtc_mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if STRATA_GDN_TC_SM80
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif STRATA_GDN_TC_SM75
    // Turing has no m16n8k16 f16 mma: the same product as two m16n8k8, low k half (a0, a1; b0) then high
    // (a2, a3; b1), both accumulating into the same FP32 c.  A's k halves are ldmatrix's matrices 0 / 1 and
    // 2 / 3, B's are b0 / b1 (the m16n8k16 fragment layout), so no fragment changes for any caller.
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1; __trap();
#endif
}
// the three passes of a split product, small terms first (as qsa_select.cu): lo.hi, hi.lo, hi.hi
__device__ __forceinline__ void gtc_mma3_f16(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                             uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gtc_mma_f16(c, al, bh0, bh1);
    gtc_mma_f16(c, ah, bl0, bl1);
    gtc_mma_f16(c, ah, bh0, bh1);
}
__device__ __forceinline__ uint32_t gtc_movm_trans(uint32_t x) {
#if STRATA_GDN_TC_SM80 || STRATA_GDN_TC_SM75
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    (void) x; __trap(); return 0u;
#endif
}
// transposed pass order matching gtc_mma3_f16 bit-for-bit: B_lo.A_hi (= S_lo.K_hi), B_hi.A_lo (= S_hi.K_lo), B_hi.A_hi (= S_hi.K_hi)
__device__ __forceinline__ void gtc_mma3_f16_t(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                               uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gtc_mma_f16(c, ah, bl0, bl1);
    gtc_mma_f16(c, al, bh0, bh1);
    gtc_mma_f16(c, ah, bh0, bh1);
}
// NP (experiment, STRATA_GDN_TC split kernels only): 3 = every product on the three passes above (the default); 2 = only the products
// that reach the OUTPUT alone (q.S and D.P) on one pass, the state's products (k.S, Y.T, the update) on three; 1 = every product on one pass
// (hi.hi, plain f16 operands as the gfx11 WMMA path).  A single-pass product does not read its B operand's lo image.
template <int NP>
__device__ __forceinline__ void gtc_mmaN(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                         uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    if constexpr (NP == 3) {
        gtc_mma_f16(c, al, bh0, bh1);
        gtc_mma_f16(c, ah, bl0, bl1);
    } else if constexpr (NP == 2) {
        gtc_mma_f16(c, al, bh0, bh1);
    }
    gtc_mma_f16(c, ah, bh0, bh1);
}
// x0, x1 -> packed f16 hi (x0 in the low half) and lo = f16(x - hi): x - hi is exact in f32 (hi carries x's exponent)
__device__ __forceinline__ void gtc_split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(x0, x1);
    hi = cv.u;
    const float2 r = __half22float2(cv.h);
    cv.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = cv.u;
}
// four consecutive elements of an f16 hi-only row from a float4 x scale (for NP == 1)
__device__ __forceinline__ void gtc_hi_store4(uint16_t* hi, float4 v, float scale) {
    const __half2 h0 = __floats2half2_rn(v.x * scale, v.y * scale);
    const __half2 h1 = __floats2half2_rn(v.z * scale, v.w * scale);
    *reinterpret_cast<uint2*>(hi) = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                               *reinterpret_cast<const uint32_t*>(&h1));
}
// four consecutive elements of an f16 hi / lo row from a float4 x scale (an 8-byte store each)
__device__ __forceinline__ void gtc_split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    gtc_split_f16x2(v.x * scale, v.y * scale, h0, l0);
    gtc_split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}
// a float4 from shared memory the compiler does not keep: the per-token scalars are read in three phases of a chunk,
// a component each, and kept across them they cost 24 registers a thread
__device__ __forceinline__ float4 gtc_lds128(const float4* p) {
    float4 v;
#if STRATA_GDN_TC_SM80 || STRATA_GDN_TC_SM75
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
#else
    v = *p;
#endif
    return v;
}
// ---- the products of a chunk, a warp each (the self-test of gdn_rec_parity --selftest-frag runs them one by one)
// X^T = S^T K^T and QS^T = S^T Q^T: A = the state fragments x sA (= 2^es) split in f16 hi / lo just in time per k16-step
// (tiles 2kk and 2kk + 1 of S^T are that step's A fragment), B = the f16 hi / lo images of k and q ([GCH][GTC_KP] in
// shared memory, rows = tokens) by ldmatrix: matrices (n-tile 2hf + (lane >> 4), k-half (lane >> 3) & 1), a lane's
// row is token 8 n-tile + (lane & 7).  The accumulators come out as 2^(8 + es) times the products.  2 x 96 mma.
template <int NPK = 3, int NPQ = 3>
__device__ __forceinline__ void gtc_prod_state(const float (&s)[16][4], float sA, const uint16_t* kh, const uint16_t* kl,
                                               const uint16_t* qh, const uint16_t* ql, float (&xt)[4][4], float (&qs)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(s[2 * kk][0] * sA, s[2 * kk][1] * sA, ah[0], al[0]);
        gtc_split_f16x2(s[2 * kk][2] * sA, s[2 * kk][3] * sA, ah[1], al[1]);
        gtc_split_f16x2(s[2 * kk + 1][0] * sA, s[2 * kk + 1][1] * sA, ah[2], al[2]);
        gtc_split_f16x2(s[2 * kk + 1][2] * sA, s[2 * kk + 1][3] * sA, ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int o = off + 16 * hf * GTC_KP + 16 * kk;
            uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
            gtc_ldsm_x4(bh, kh + o);
            if constexpr (NPK == 3) gtc_ldsm_x4(bl, kl + o);
            gtc_mmaN<NPK>(xt[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NPK>(xt[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            gtc_ldsm_x4(bh, qh + o);
            if constexpr (NPQ == 3) gtc_ldsm_x4(bl, ql + o);
            gtc_mmaN<NPQ>(qs[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NPQ>(qs[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}
// o^T += (sD D^T) (2^8 P^T) on f16x3: A = the D^T tiles x sD (= 2^ed) split per k16-step, B = the f16 hi / lo images
// of P x 2^8 ([GCH][GTC_PP], rows = tokens t) by ldmatrix as in gtc_prod_state.  SKIP leaves out the tiles above P's
// diagonal: tokens t < 16 (n-tiles 0, 1) see no i >= 16 (k-step 1).  18 (SKIP) or 24 mma.  D^T += (sY Y^T) (2^et T^T)
// is the same product on the T images (T is zero above its diagonal too), the accumulator x 2^(ey + et).
template <bool SKIP, int NP = 3>
__device__ __forceinline__ void gtc_prod_dt(const float (&dt)[4][4], float sD, const uint16_t* ph, const uint16_t* pl,
                                            float (&ot)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * GTC_PP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(dt[2 * ks][0] * sD, dt[2 * ks][1] * sD, ah[0], al[0]);
        gtc_split_f16x2(dt[2 * ks][2] * sD, dt[2 * ks][3] * sD, ah[1], al[1]);
        gtc_split_f16x2(dt[2 * ks + 1][0] * sD, dt[2 * ks + 1][1] * sD, ah[2], al[2]);
        gtc_split_f16x2(dt[2 * ks + 1][2] * sD, dt[2 * ks + 1][3] * sD, ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            if (SKIP && ks == 1 && hf == 0) continue;
            const int o = off + 16 * hf * GTC_PP + 16 * ks;
            uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
            gtc_ldsm_x4(bh, ph + o);
            if constexpr (NP == 3) gtc_ldsm_x4(bl, pl + o);
            gtc_mmaN<NP>(ot[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NP>(ot[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}
// S^T += Dd^T (2^8 K) on f16x3: A = the (already scaled) Dd^T tiles split per k16-step, B = the same k images read the
// other way by ldmatrix.trans: matrices (n-tile 2hf + (lane >> 4), k-half (lane >> 3) & 1), a lane's row is token
// 16 ks + 8 k-half + (lane & 7), its 16-B piece state rows 8 n-tile..  96 mma.
template <int NP = 3>
__device__ __forceinline__ void gtc_update_state(float (&s)[16][4], const float (&dd)[4][4], const uint16_t* kh,
                                                 const uint16_t* kl) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_KP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(dd[2 * ks][0], dd[2 * ks][1], ah[0], al[0]);
        gtc_split_f16x2(dd[2 * ks][2], dd[2 * ks][3], ah[1], al[1]);
        gtc_split_f16x2(dd[2 * ks + 1][0], dd[2 * ks + 1][1], ah[2], al[2]);
        gtc_split_f16x2(dd[2 * ks + 1][2], dd[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < S / 16; ++hf) {
            const int o = off + 16 * ks * GTC_KP + 16 * hf;
            uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
            gtc_ldsm_x4_trans(bh, kh + o);
            if constexpr (NP == 3) gtc_ldsm_x4_trans(bl, kl + o);
            gtc_mmaN<NP>(s[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NP>(s[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

// ---- the prep: gdn_chunk_prep_kernel (kernels.cu) for the tensor-core scan, a block per (chunk, key head): the same
// A, solve, T and P, but the Gram products k_t.k_i and q_t.k_i on the tensor cores (f16x3 from the k and q hi / lo
// images x 2^8, which the block builds first in shared memory straight from the float4 registers the rows arrive in,
// rows past the chunk's end zero: 48 mma a warp against ~1,150 LDS a thread for the FFMA form, which was LDS-bound at
// 233 us a 2048-token super-block), and it writes what the scan stages by cp.async with no conversion of its own: the
// same k / q images, P as f16 hi / lo images x 2^8 (the split the scan did, element by element) and the token scalars
// (beta, exp(gamma), exp(gL - gamma), gamma) as a float4 a token, T as f16 hi / lo images x 2^et, et from the warp's
// largest |T| (2^-et beside them in te).  The Gram entries are within 3 x 2^-22 of exact (the scan's bound), so T and
// P differ from gdn_chunk_prep_kernel's by that.
constexpr size_t kTcPrepSmem = (size_t) 4 * GCH * GTC_KP * 2 + 2 * GCH * GTP * 4;   // the images, then k_t.k_i and q_t.k_i
static_assert(VPK * GCH * GTP * 4 <= 4 * GCH * GTC_KP * 2, "gdn_tc_prep_kernel: A fits where the images were");
template <bool FUSE_QK, int NP_PREP = 3>
__device__ __forceinline__ void gdn_tc_prep_body(float* gsm, const float* __restrict__ h,
                                                 const float* __restrict__ gate, const float* __restrict__ beta,
                                                 uint16_t* __restrict__ ti, float* __restrict__ te,
                                                 float4* __restrict__ sc, uint16_t* __restrict__ kq,
                                                 uint16_t* __restrict__ pi, int64_t t0, int64_t T,
                                                 const float* __restrict__ qkv, const float* __restrict__ conv_w,
                                                 const float* __restrict__ hist, float l2eps) {
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);   // [4][GCH][GTC_KP]  k hi, k lo, q hi, q lo (x 2^8)
    float* skk = gsm + 4 * GCH * GTC_KP / 2;           // [GCH][GTP]  k_t.k_i
    float* sqk = skk + GCH * GTP;                      // [GCH][GTP]  q_t.k_i
    float* sa = gsm;                                   // [VPK][GCH][GTP]  A, then T below the diagonal (over the
                                                       // images: read by then)
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    // after the Gram: warps j and VPK + j take value head j (lane i: token i), the first A, the solve and T, the
    // second P and the token scalars; their beta and gate (past the end: gate 0, beta 0, no effect on S) are loaded
    // now so that they are in by then
    const int j = warp % VPK, vh = qh + j * HK, i = lane;
    const bool pv = warp < 2 * VPK && i < n;
    const float b = pv ? beta[(tb + i) * HV + vh] : 0.0f;
    float gam = pv ? gate[(tb + i) * HV + vh] : 0.0f;
    uint16_t* img = kq + ((size_t) ch * HK + qh) * 4 * GCH * S;
    if constexpr (FUSE_QK) {
        (void) h;
        static_assert(GCH == 32 && S == 128, "gdn_tc_prep_fused_qk_kernel assumes GCH=32 and S=128");
        // Fuse Q & K 4-tap causal conv + SiLU + L2 norm directly into prep (eliminating m.hbuf Q/K DRAM round-trip).
        // Warps 0..3 process Q (8 consecutive tokens each), warps 4..7 process K (8 consecutive tokens each);
        // exact same arithmetic as gdn_conv_w_kernel.
        const int is_k = warp >> 2;
        const int w_sub = warp & 3;
        const int t_start = w_sub * 8;
        const int c0 = (is_k ? HK * S : 0) + qh * S + lane * 4;
        float wr[4][4];
#pragma unroll
        for (int ii = 0; ii < 4; ++ii)
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) wr[ii][kk] = conv_w[(c0 + ii) * 4 + kk];
        auto input = [&](int64_t gt) -> float4 {
            if (gt >= 0) return *reinterpret_cast<const float4*>(qkv + gt * C + c0);
            return make_float4(hist[(c0 + 0) * 3 + (int) (gt + 3)], hist[(c0 + 1) * 3 + (int) (gt + 3)],
                               hist[(c0 + 2) * 3 + (int) (gt + 3)], hist[(c0 + 3) * 3 + (int) (gt + 3)]);
        };
        float4 p0 = make_float4(0.f, 0.f, 0.f, 0.f), p1 = p0, p2 = p0;
        if (t_start < n) {
            p0 = input(tb + t_start - 3);
            p1 = input(tb + t_start - 2);
            p2 = input(tb + t_start - 1);
        }
        const int im_base = is_k ? 0 : (2 * GCH * GTC_KP);
        const int img_base = is_k ? 0 : (2 * GCH * S);
        const int r = lane * 4;
#pragma unroll 1
        for (int t = t_start; t < t_start + 8; ++t) {
            float4 fv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < n) {
                const float4 x = *reinterpret_cast<const float4*>(qkv + (tb + t) * C + c0);
                const float xv[4] = {x.x, x.y, x.z, x.w};
                const float a0[4] = {p0.x, p0.y, p0.z, p0.w};
                const float a1[4] = {p1.x, p1.y, p1.z, p1.w};
                const float a2[4] = {p2.x, p2.y, p2.z, p2.w};
                float o[4];
                float sq = 0.0f;
#pragma unroll
                for (int ii = 0; ii < 4; ++ii) {
                    const float sv = a0[ii] * wr[ii][0] + a1[ii] * wr[ii][1] + a2[ii] * wr[ii][2] + xv[ii] * wr[ii][3];
                    o[ii] = sv / (1.0f + __expf(-sv));
                    sq = fmaf(o[ii], o[ii], sq);
                }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
                const float rn = rsqrtf(sq + l2eps);
                fv = make_float4(o[0] * rn, o[1] * rn, o[2] * rn, o[3] * rn);
                p0 = p1; p1 = p2; p2 = x;
            }
            const int o_im = im_base + t * GTC_KP + r;
            if constexpr (NP_PREP == 1) {
                gtc_hi_store4(im + o_im, fv, 256.0f);
            } else {
                gtc_split_store4(im + o_im, im + o_im + GCH * GTC_KP, fv, 256.0f);
            }
            const int o_img = img_base + t * S + r;
            if constexpr (NP_PREP == 1) {
                gtc_hi_store4(img + o_img, fv, 256.0f);
            } else if constexpr (NP_PREP == 3) {
                gtc_split_store4(img + o_img, img + o_img + GCH * S, fv, 256.0f);
            } else {
                if (is_k) gtc_split_store4(img + o_img, img + o_img + GCH * S, fv, 256.0f);
                else gtc_hi_store4(img + o_img, fv, 256.0f);
            }
        }
    } else {   // k and q as float4, every load issued before the first store; the images to shared and to global
        (void) qkv; (void) conv_w; (void) hist; (void) l2eps;
        constexpr int NP = GCH * S / 4 / 256;   // float4 a thread, each of k and q
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + HK * S + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            const int o = t * GTC_KP + r;
            if constexpr (NP_PREP == 1) {
                gtc_hi_store4(im + o, kv[m], 256.0f);
                gtc_hi_store4(im + 2 * GCH * GTC_KP + o, qv[m], 256.0f);
                gtc_hi_store4(img + t * S + r, kv[m], 256.0f);
                gtc_hi_store4(img + 2 * GCH * S + t * S + r, qv[m], 256.0f);
            } else {
                gtc_split_store4(im + o, im + GCH * GTC_KP + o, kv[m], 256.0f);
                gtc_split_store4(im + 2 * GCH * GTC_KP + o, im + 3 * GCH * GTC_KP + o, qv[m], 256.0f);
                gtc_split_store4(img + t * S + r, img + GCH * S + t * S + r, kv[m], 256.0f);
                if constexpr (NP_PREP == 3)
                    gtc_split_store4(img + 2 * GCH * S + t * S + r, img + 3 * GCH * S + t * S + r, qv[m], 256.0f);
                else
                    gtc_hi_store4(img + 2 * GCH * S + t * S + r, qv[m], 256.0f);
            }
        }
    }
    __syncthreads();
    {   // the Gram products: warp w takes product w >> 2 (k_t.k_i, q_t.k_i), rows 16 ((w >> 1) & 1).. (the A
        // tile, by ldmatrix as a row-major [t][r] 16 x 16), columns 16 (w & 1).. (two n-tiles: B = k^T, stored
        // [n][k] = the k rows, by ldmatrix as the scan's gtc_prod_state); the accumulators come out x 2^16
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t* ah_ = im + 2 * pr * GCH * GTC_KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * GTC_KP + 8 * (lane >> 4);
        const uint16_t* bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            uint32_t ah[4], bh[4];
            gtc_ldsm_x4(ah, ah_ + 16 * kk);
            gtc_ldsm_x4(bh, bh_ + 16 * kk);
            if constexpr (NP_PREP == 1) {
                gtc_mma_f16(c[0], ah, bh[0], bh[1]);
                gtc_mma_f16(c[1], ah, bh[2], bh[3]);
            } else {
                uint32_t al[4], bl[4];
                gtc_ldsm_x4(al, ah_ + GCH * GTC_KP + 16 * kk);
                gtc_ldsm_x4(bl, bh_ + GCH * GTC_KP + 16 * kk);
                gtc_mma3_f16(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                gtc_mma3_f16(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        float* g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1), i = 16 * np + 8 * j + 2 * tig + (q & 1);
                g[t * GTP + i] = i <= t ? c[j][q] * gtc_pow2(-16) : 0.0f;
            }
    }
    __syncthreads();
    if (warp >= 2 * VPK) return;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    if (warp >= VPK) {   // P = exp(gamma_t - gamma_i) q_t.k_i (i <= t) x 2^8 as f16 hi / lo; the scalars
        uint16_t* Ph = pi + ((int64_t) ch * HV + vh) * 2 * GCH * GCH;
        uint16_t* Pl = Ph + GCH * GCH;
#pragma unroll
        for (int t = 0; t < GCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float p = (i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(p);
            Ph[t * GCH + i] = __half_as_ushort(hi);
            if constexpr (NP_PREP == 3) Pl[t * GCH + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
        }
        const float gL = __shfl_sync(0xffffffffu, gam, GCH - 1);
        sc[((int64_t) ch * HV + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float* a = sa + j * GCH * GTP;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    // T = (I + A)^-1 by forward substitution, row by row: T[t][i] = -sum_{k < t} A[t][k] T[k][i] over the finished
    // rows (diagonal 1, zeros above it: the terms k < i add an exact 0, so the same bits as summing from k = i).
    // Lane i keeps its column T[.][i] in registers, so a row needs only A's row t (a broadcast load a term) and A
    // is never written: no store and no __syncwarp a row
    float tv[GCH];
    tv[0] = i == 0 ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    // T's images x 2^et (its largest entry in [2^14, 2^15), as the scan scales its own operands)
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = gtc_pow2(et);
    uint16_t* Th = ti + ((int64_t) ch * HV + vh) * 2 * GCH * GCH;
    uint16_t* Tl = Th + GCH * GCH;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * GCH + i] = __half_as_ushort(hi);
        if constexpr (NP_PREP >= 2) Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) te[(int64_t) ch * HV + vh] = gtc_pow2(-et);
}

template <int NP_PREP = 3>
__global__ void __launch_bounds__(256) gdn_tc_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                          const float* __restrict__ beta, uint16_t* __restrict__ ti,
                                                          float* __restrict__ te, float4* __restrict__ sc,
                                                          uint16_t* __restrict__ kq, uint16_t* __restrict__ pi,
                                                          int64_t t0, int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    gdn_tc_prep_body<false, NP_PREP>(gsm, h, gate, beta, ti, te, sc, kq, pi, t0, T, nullptr, nullptr, nullptr, 1e-6f);
}

template <int NP_PREP = 3>
__global__ void __launch_bounds__(256) gdn_tc_prep_fused_qk_kernel(const float* __restrict__ gate,
                                                                   const float* __restrict__ beta,
                                                                   uint16_t* __restrict__ ti, float* __restrict__ te,
                                                                   float4* __restrict__ sc, uint16_t* __restrict__ kq,
                                                                   uint16_t* __restrict__ pi, int64_t t0, int64_t T,
                                                                   const float* __restrict__ qkv,
                                                                   const float* __restrict__ conv_w,
                                                                   const float* __restrict__ hist, float l2eps) {
    extern __shared__ __align__(16) float gsm[];
    gdn_tc_prep_body<true, NP_PREP>(gsm, nullptr, gate, beta, ti, te, sc, kq, pi, t0, T, qkv, conv_w, hist, l2eps);
}

// ---- the scan: a block per value head (48 blocks, one wave on 48 of the CMP 170HX's 70 SMs), 8 consumer warps of 16
// value columns each walking every chunk of the super-block with their state slice in registers (written back at the
// end as gdn_chunk_scan_kernel does), the prep's scratch from gdn_tc_prep_kernel.  Everything a chunk needs arrives by
// cp.async, issued for the next chunk right after the one __syncthreads a chunk (which publishes the buffer just
// landed and ends every read of the other one): the k / q and P f16 images, T and the token scalars as the prep
// wrote them, v from h (its rows past the chunk's end zero-filled).  The 256 threads do no conversion of their own.
// Earlier forms, measured on this card: the scan splitting k / q itself after the state update (0.282 us a token;
// ~300 split instructions a warp a chunk and the staging exposed at the chunk's end); two stager warps with named
// barriers (6 % slower: registers are allocated per SM sub-partition, 16K each, and a block of more than 8 warps puts
// 3 on a sub-partition, which caps the kernel at 168 registers a thread; the consumers need about 200 and spilled.
// 8 warps, 2 a sub-partition, may have 255).
// NORM (step 5: the output norm fused, the FP16 output written here) is not implemented yet; oc_out takes the FP32
// output as gdn_chunk_scan_kernel writes it.
// ONE (SPLIT, Turing): the k / q images and the scalars single too (kTcScanSmemOne); the whole next chunk is staged after
// this chunk's state update, so its load does not overlap the products.
template <bool NORM, bool SPLIT = false, int NP = 3, int NTL = 1, bool ONE = false>
__global__ void __launch_bounds__(GTC_CW * 32, 1)
gdn_tc_scan_kernel(float* __restrict__ state, const float* __restrict__ h, const uint16_t* __restrict__ tig_,
                   const float* __restrict__ teg, const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
                   const uint16_t* __restrict__ pig, float* __restrict__ oc_out, int64_t t0, int nch, int64_t T,
                   const float* __restrict__ zg = nullptr, const float* __restrict__ gamma = nullptr, float eps = 0.0f,
                   uint16_t* __restrict__ y16 = nullptr, int64_t ld16 = 0) {
    // NORM (SPLIT only): the output norm of gdn_out_norm_kernel fused: the scan writes the FP16 y16 = o rsqrt(mean(o^2) + eps) gamma
    // sigmoid(z) itself (the sums of squares across the block's 8 warps through shared memory), and not the FP32 o: one pass less
    // over the 24 KB-a-token output.  Another summation order than the kernel's 4 partials (not bitwise).
    static_assert(!NORM || SPLIT, "gdn_tc_scan_kernel: the fused output norm is implemented for the split plan");
    // NTL value tiles a head (a launch of HV x NTL blocks of GTC_CW / NTL warps): block (vh, tile) owns the state columns
    // [tile S / NTL, (tile + 1) S / NTL), so a card with more than 48 SMs keeps more of them busy.  The k / q / T / P images are staged
    // by every tile of the head; v only for its columns.  The fused output norm needs the whole head in one block: NORM => NTL == 1.
    static_assert(!NORM || NTL == 1, "gdn_tc_scan_kernel: the fused output norm needs a whole head in a block");
    static_assert(GTC_CW % NTL == 0, "gdn_tc_scan_kernel: tiles of whole warps");
    static_assert(!ONE || (SPLIT && !NORM && NTL == 1), "gdn_tc_scan_kernel: the one-buffer plan is the split plan's, without the norm");
    constexpr int NT = (GTC_CW / NTL) * 32;
    constexpr int NK = ONE ? 1 : 2;                                     // buffers of the k / q images and the scalars
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh = reinterpret_cast<uint16_t*>(gtc_sm);                 // [NK][GCH][GTC_KP]  f16 of k x 2^8 (hi)
    uint16_t* kl = kh + NK * GCH * GTC_KP;                              // [NK][GCH][GTC_KP]  what hi left out (lo)
    uint16_t* qh = kl + NK * GCH * GTC_KP;                              // q likewise
    uint16_t* ql = qh + NK * GCH * GTC_KP;
    constexpr int NV = SPLIT ? 1 : 2;                                   // buffers of v, T and P
    float* sv = reinterpret_cast<float*>(ql + NK * GCH * GTC_KP);       // [NV][GCH][GTC_VP]  v
    uint16_t* th = reinterpret_cast<uint16_t*>(sv + NV * GCH * GTC_VP); // [NV][GCH][GTC_PP]  T x 2^et hi / lo
    uint16_t* tl = th + NV * GCH * GTC_PP;
    uint16_t* ph = tl + NV * GCH * GTC_PP;                              // [NV][GCH][GTC_PP]  P x 2^8 hi / lo
    uint16_t* pl = ph + NV * GCH * GTC_PP;
    float4* sc = reinterpret_cast<float4*>(pl + NV * GCH * GTC_PP);     // [NK][GCH]  (beta, exp(gamma), exp(gL - gamma), gamma)
    float* ste = reinterpret_cast<float*>(sc + NK * GCH);               // [NK]  2^-et
    float* rss = ste + 2;                                               // NORM: [GTC_CW][GCH]  partial sums of squares
    const int vh = blockIdx.x / NTL, qhd = vh % HK, cb = (blockIdx.x % NTL) * (S / NTL);   // the tile's first column
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) HV * S;
    // chunk ch into buffer b, this thread's 16-B pieces (one cp.async group): the four k / q images (4 x GCH rows of
    // 16 pieces: 8 a thread), v (4 a thread), the two T images (1), the two P images (1), the scalars (warp 0, 1),
    // T's scale (thread 0, 4 B)
    // parts: bit 0 = the k / q images, the scalars and T's scale (buffer b); bit 1 = v, T and P (buffer bv: b, or 0 in SPLIT)
    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const int bv = SPLIT ? 0 : b;
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
#pragma unroll
            for (int m = 0; m < 4 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = (im == 0 ? kh : im == 1 ? kl : im == 2 ? qh : ql) + (b * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + b * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + b, teg + (int64_t) ch * HV + vh);
        }
        if (parts & 2) {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
                float* dst = sv + (bv * GCH + t) * GTC_VP + r;
                if (t < n) gdn_cp16(dst, h + (c_t0 + t) * C + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const int64_t src = ((((int64_t) ch * HV + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = (bv * GCH + t) * GTC_PP + i;
                if (im == 0 || NP >= 2) gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                if (im == 0 || NP == 3) gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };
    const int c0 = 16 * warp;     // the warp's value columns c0 + gid and c0 + gid + 8 of the tile (v in shared memory)
    const int ca = cb + c0;       // the same in the head (state, output)
    // the state slice as S^T fragments: tile j = rows 8j..8j+7; s[j][0] = S[8j + 2tig][c0 + gid], [1] the row after,
    // [2] column + 8, [3] both (64 scalar loads a lane, 32-B runs, once a launch)
    float s[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
        s[j][0] = p[0]; s[j][1] = p[rs]; s[j][2] = p[8]; s[j][3] = p[rs + 8];
    }
    stage(0, 0, 3);
    const float out_scale = rsqrtf((float) S);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ONE ? 0 : ch & 1;
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        gdn_cp_wait_all();   // this thread's pieces of chunk ch
        __syncthreads();     // every thread's: chunk ch's buffer complete; every read of the other one done
        if (!ONE && ch + 1 < nch) stage(ch + 1, b ^ 1, SPLIT ? 1 : 3);
        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = (NP == 1) ? nullptr : (kl + b * GCH * GTC_KP);
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = (NP == 1) ? nullptr : (ql + b * GCH * GTC_KP);
        const int bv = SPLIT ? 0 : b;
        const uint16_t* bth = th + bv * GCH * GTC_PP;
        const uint16_t* btl = tl + bv * GCH * GTC_PP;
        const uint16_t* bph = ph + bv * GCH * GTC_PP;
        const uint16_t* bpl = pl + bv * GCH * GTC_PP;
        const float* bsv = sv + bv * GCH * GTC_VP;
        const float4* bsc = sc + b * GCH;
        // (a) X^T = S0^T K^T and QS^T = S0^T Q^T, the state x 2^es (its largest entry in [2^14, 2^15)).  The lane's
        // maximum over eight chains (nvcc keeps the order written: one chain was 64 dependent FMNMX before the first mma)
        float m8[8] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) m8[(2 * j + (q >> 1)) & 7] = fmaxf(m8[(2 * j + (q >> 1)) & 7], fabsf(s[j][q]));
        const float m = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        const int es = gtc_scale_exp(gtc_warp_max(m));
        float xt[4][4] = {}, qs[4][4] = {};
        gtc_prod_state<(NP == 1 ? 1 : 3), (NP == 3 ? 3 : 1)>(s, gtc_pow2(es), bkh, bkl, bqh, bql, xt, qs);
        // (b) Y^T = beta_i (V^T - e'_i X^T), e'_i = exp(gamma_i) 2^-(8 + es): lane (gid, tig) holds tokens
        // 8nt + 2tig and + 1, columns c0 + gid and + 8
        const float eS = gtc_pow2(-(8 + es));
        float yt[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float4 s0 = gtc_lds128(bsc + 8 * nt + 2 * tig), s1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1);
            const float* v = bsv + (8 * nt + 2 * tig) * GTC_VP + c0 + gid;
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            yt[nt][0] = s0.x * fmaf(-e0, xt[nt][0], v[0]);
            yt[nt][1] = s1.x * fmaf(-e1, xt[nt][1], v[GTC_VP]);
            yt[nt][2] = s0.x * fmaf(-e0, xt[nt][2], v[8]);
            yt[nt][3] = s1.x * fmaf(-e1, xt[nt][3], v[GTC_VP + 8]);
        }
        // (c) D^T = Y^T T^T on f16x3: Y^T x 2^ey (its largest entry in [2^14, 2^15)), T's images x 2^et from the prep;
        // the accumulator comes out x 2^(ey + et) (T above its diagonal skipped)
        float my4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(yt[nt][q]));
        const int ey = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3]))));
        float dt[4][4] = {};
        gtc_prod_dt<true, (NP == 1 ? 1 : 3)>(yt, gtc_pow2(ey), bth, btl, dt);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) dt[nt][q] *= sYT;
        // (d) o^T = e_t QS^T + D^T P^T: the accumulator starts as 2^(ed + 8) e_t QS^T (QS^T came out x 2^(8 + es)),
        // D^T goes in x 2^ed, P x 2^8; the output is the accumulator x 2^-(ed + 8), then rsqrt(S) as gdn_chunk_scan_kernel
        float md4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(dt[nt][q]));
        const int ed = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3]))));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float ot[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float e0 = gtc_lds128(bsc + 8 * nt + 2 * tig).y * eO, e1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1).y * eO;
            ot[nt][0] = qs[nt][0] * e0; ot[nt][1] = qs[nt][1] * e1; ot[nt][2] = qs[nt][2] * e0; ot[nt][3] = qs[nt][3] * e1;
        }
        gtc_prod_dt<true, (NP == 3 ? 3 : 1)>(dt, sD, bph, bpl, ot);
        float zr[4][4] = {}, gm2[2] = {};
        if constexpr (NORM) {
            // the z values and gamma of this lane's elements are loaded now, so that their latency is spent in the barrier below
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int t = 8 * nt + 2 * tig + (q & 1);
                    if (t < n) zr[nt][q] = zg[(c_t0 + t) * rs + (size_t) vh * S + c0 + gid + 8 * (q >> 1)];
                }
            gm2[0] = gamma[c0 + gid]; gm2[1] = gamma[c0 + gid + 8];
            // this lane's two columns of each of its 8 tokens -> partial sums over the warp's 16 columns (the 8 gid lanes), 8 warps in rss
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) ot[nt][q] = (ot[nt][q] * sOi) * out_scale;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float ps = ot[nt][e] * ot[nt][e] + ot[nt][e + 2] * ot[nt][e + 2];
                    ps += __shfl_xor_sync(0xffffffffu, ps, 4);
                    ps += __shfl_xor_sync(0xffffffffu, ps, 8);
                    ps += __shfl_xor_sync(0xffffffffu, ps, 16);
                    if (gid == 0) rss[warp * GCH + 8 * nt + 2 * tig + e] = ps;
                }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int t = 8 * nt + 2 * tig + (q & 1);
                    if (t < n) oc_out[(c_t0 + t) * rs + (size_t) vh * S + ca + gid + 8 * (q >> 1)] = (ot[nt][q] * sOi) * out_scale;
                }
        }
        if (SPLIT && !ONE) {   // v, T and P of this chunk are dead: every warp is past (d); the next chunk's land during (e)
            __syncthreads();
            if (ch + 1 < nch) stage(ch + 1, 0, 2);
        }
        if constexpr (NORM) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int t = 8 * nt + 2 * tig + e;
                    if (t >= n) continue;
                    float ss = 0.0f;
#pragma unroll
                    for (int w = 0; w < GTC_CW; ++w) ss += rss[w * GCH + t];
                    const float rn = rsqrtf(ss / (float) S + eps);
#pragma unroll
                    for (int hc = 0; hc < 2; ++hc) {
                        const int col = c0 + gid + 8 * hc;
                        const float zz = zr[nt][e + 2 * hc];
                        const float v = ot[nt][e + 2 * hc] * rn * gm2[hc] * (1.0f / (1.0f + __expf(-zz)));
                        y16[(c_t0 + t) * ld16 + (size_t) vh * S + col] = __half_as_ushort(__float2half_rn(v));
                    }
                }
        }
        // (e) S^T = eL S0^T + Dd^T K, Dd^T = f_i D^T: the accumulator x (eL 2^(ed + 8)) before (one rounding, as the
        // s *= gL of gdn_chunk_scan_kernel), Dd^T in x 2^ed, K x 2^8, the accumulator x 2^-(ed + 8) after
        const float sPre = gtc_lds128(bsc + GCH - 1).y * sO;   // exp(gL)
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sPre;
        float dd[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float f0 = gtc_lds128(bsc + 8 * nt + 2 * tig).z * sD, f1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1).z * sD;
            dd[nt][0] = dt[nt][0] * f0; dd[nt][1] = dt[nt][1] * f1; dd[nt][2] = dt[nt][2] * f0; dd[nt][3] = dt[nt][3] * f1;
        }
        gtc_update_state<(NP == 1 ? 1 : 3)>(s, dd, bkh, bkl);
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sOi;
        if (ONE && ch + 1 < nch) {   // every buffer of this chunk is dead: every warp is past (e)
            __syncthreads();
            stage(ch + 1, 0, 3);
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
        p[0] = s[j][0]; p[rs] = s[j][1]; p[8] = s[j][2]; p[rs + 8] = s[j][3];
    }
}
// ---- 8-column-per-warp transposed products (A = K / Q / T / P / K^T [16 x 16] via ldmatrix, B = S / Y / D / Dd [16 x 8]
// via f16x2 split + movmatrix.m8n8.trans.b16): half the MMAs and half the state registers per warp, enabling NTL = 4 with
// 4 warps/block (128 threads, all 4 SM sub-partitions busy on 4 x HV SMs = 2x active TC pipes on RTX 5090 q4_lite).
template <int NP_X = 3, int NP_Q = 3>
__device__ __forceinline__ void gtc_prod_state_8c(const float (&s)[8][4], float sA, const uint16_t* kh, const uint16_t* kl,
                                                  const uint16_t* qh, const uint16_t* ql, float (&x)[2][4], float (&qs)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_KP + 8 * (lane >> 4);
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(s[kk][0] * sA, s[kk][1] * sA, h0, l0);
        gtc_split_f16x2(s[kk][2] * sA, s[kk][3] * sA, h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = (NP_X == 3 || NP_Q == 3) ? gtc_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_X == 3 || NP_Q == 3) ? gtc_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int o = a_off + 16 * mt * GTC_KP + 16 * kk;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4(ah, kh + o);
            if constexpr (NP_X == 3) {
                gtc_ldsm_x4(al, kl + o);
                gtc_mma3_f16_t(x[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                gtc_mma_f16(x[mt], ah, bh0, bh1);
            }
            gtc_ldsm_x4(ah, qh + o);
            if constexpr (NP_Q == 3) {
                gtc_ldsm_x4(al, ql + o);
                gtc_mma3_f16_t(qs[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                gtc_mma_f16(qs[mt], ah, bh0, bh1);
            }
        }
    }
}
template <bool SKIP, int NP_P = 3>
__device__ __forceinline__ void gtc_prod_dt_8c(const float (&dt)[2][4], float sD, const uint16_t* ph, const uint16_t* pl,
                                               float (&ot)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_PP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dt[ks][0] * sD, dt[ks][1] * sD, h0, l0);
        gtc_split_f16x2(dt[ks][2] * sD, dt[ks][3] * sD, h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = (NP_P == 3) ? gtc_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_P == 3) ? gtc_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (SKIP && ks == 1 && mt == 0) continue;
            const int o = a_off + 16 * mt * GTC_PP + 16 * ks;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4(ah, ph + o);
            if constexpr (NP_P == 3) {
                gtc_ldsm_x4(al, pl + o);
                gtc_mma3_f16_t(ot[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                gtc_mma_f16(ot[mt], ah, bh0, bh1);
            }
        }
    }
}
template <int NP_S = 3>
__device__ __forceinline__ void gtc_update_state_8c(float (&s)[8][4], const float (&dd)[2][4], const uint16_t* kh,
                                                    const uint16_t* kl) {
    const int lane = threadIdx.x & 31;
    const int at_off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dd[ks][0], dd[ks][1], h0, l0);
        gtc_split_f16x2(dd[ks][2], dd[ks][3], h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = (NP_S == 3) ? gtc_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_S == 3) ? gtc_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < S / 16; ++mt) {
            const int o = at_off + 16 * ks * GTC_KP + 16 * mt;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4_trans(ah, kh + o);
            if constexpr (NP_S == 3) {
                gtc_ldsm_x4_trans(al, kl + o);
                gtc_mma3_f16_t(s[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                gtc_mma_f16(s[mt], ah, bh0, bh1);
            }
        }
    }
}

// Cross-accumulator MMA / ldmatrix ILP variants of the 8-column products (0-ULP bit-exact: every
// accumulator receives the identical sequence of mma.m16n8k16 instructions in the exact same order,
// interleaved across independent accumulators to hide single-warp MMA and ldmatrix latency on sm_120).
template <int NP_X = 3, int NP_Q = 3>
__device__ __forceinline__ void gtc_prod_state_8c_ilp(const float (&s)[8][4], float sA, const uint16_t* kh,
                                                      const uint16_t* kl, const uint16_t* qh, const uint16_t* ql,
                                                      float (&x)[2][4], float (&qs)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_KP + 8 * (lane >> 4);
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(s[kk][0] * sA, s[kk][1] * sA, h0, l0);
        gtc_split_f16x2(s[kk][2] * sA, s[kk][3] * sA, h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = (NP_X == 3 || NP_Q == 3) ? gtc_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_X == 3 || NP_Q == 3) ? gtc_movm_trans(l1) : 0u;
        const int o0 = a_off + 16 * kk;
        const int o1 = o0 + 16 * GTC_KP;
        uint32_t kh0[4], kh1[4], qh0[4], qh1[4];
        gtc_ldsm_x4(kh0, kh + o0);
        gtc_ldsm_x4(kh1, kh + o1);
        gtc_ldsm_x4(qh0, qh + o0);
        gtc_ldsm_x4(qh1, qh + o1);
        if constexpr (NP_X == 3 && NP_Q == 3) {
            uint32_t kl0[4], kl1[4], ql0[4], ql1[4];
            gtc_ldsm_x4(kl0, kl + o0);
            gtc_mma_f16(x[0], kh0, bl0, bl1);
            gtc_ldsm_x4(kl1, kl + o1);
            gtc_mma_f16(x[1], kh1, bl0, bl1);
            gtc_ldsm_x4(ql0, ql + o0);
            gtc_mma_f16(qs[0], qh0, bl0, bl1);
            gtc_ldsm_x4(ql1, ql + o1);
            gtc_mma_f16(qs[1], qh1, bl0, bl1);
            gtc_mma_f16(x[0], kl0, bh0, bh1);
            gtc_mma_f16(x[1], kl1, bh0, bh1);
            gtc_mma_f16(qs[0], ql0, bh0, bh1);
            gtc_mma_f16(qs[1], ql1, bh0, bh1);
            gtc_mma_f16(x[0], kh0, bh0, bh1);
            gtc_mma_f16(x[1], kh1, bh0, bh1);
            gtc_mma_f16(qs[0], qh0, bh0, bh1);
            gtc_mma_f16(qs[1], qh1, bh0, bh1);
        } else if constexpr (NP_X == 3 && NP_Q != 3) {
            uint32_t kl0[4], kl1[4];
            gtc_ldsm_x4(kl0, kl + o0);
            gtc_mma_f16(x[0], kh0, bl0, bl1);
            gtc_ldsm_x4(kl1, kl + o1);
            gtc_mma_f16(x[1], kh1, bl0, bl1);
            gtc_mma_f16(qs[0], qh0, bh0, bh1);
            gtc_mma_f16(qs[1], qh1, bh0, bh1);
            gtc_mma_f16(x[0], kl0, bh0, bh1);
            gtc_mma_f16(x[1], kl1, bh0, bh1);
            gtc_mma_f16(x[0], kh0, bh0, bh1);
            gtc_mma_f16(x[1], kh1, bh0, bh1);
        } else if constexpr (NP_X != 3 && NP_Q == 3) {
            uint32_t ql0[4], ql1[4];
            gtc_ldsm_x4(ql0, ql + o0);
            gtc_mma_f16(qs[0], qh0, bl0, bl1);
            gtc_ldsm_x4(ql1, ql + o1);
            gtc_mma_f16(qs[1], qh1, bl0, bl1);
            gtc_mma_f16(x[0], kh0, bh0, bh1);
            gtc_mma_f16(x[1], kh1, bh0, bh1);
            gtc_mma_f16(qs[0], ql0, bh0, bh1);
            gtc_mma_f16(qs[1], ql1, bh0, bh1);
            gtc_mma_f16(qs[0], qh0, bh0, bh1);
            gtc_mma_f16(qs[1], qh1, bh0, bh1);
        } else {
            gtc_mma_f16(x[0], kh0, bh0, bh1);
            gtc_mma_f16(x[1], kh1, bh0, bh1);
            gtc_mma_f16(qs[0], qh0, bh0, bh1);
            gtc_mma_f16(qs[1], qh1, bh0, bh1);
        }
    }
}
template <bool SKIP, int NP_P = 3>
__device__ __forceinline__ void gtc_prod_dt_8c_ilp(const float (&dt)[2][4], float sD, const uint16_t* ph,
                                                   const uint16_t* pl, float (&ot)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_PP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dt[ks][0] * sD, dt[ks][1] * sD, h0, l0);
        gtc_split_f16x2(dt[ks][2] * sD, dt[ks][3] * sD, h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = (NP_P == 3) ? gtc_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_P == 3) ? gtc_movm_trans(l1) : 0u;
        if (SKIP && ks == 1) {
            const int o1 = a_off + 16 * GTC_PP + 16 * ks;
            uint32_t ah1[4], al1[4];
            gtc_ldsm_x4(ah1, ph + o1);
            if constexpr (NP_P == 3) {
                gtc_ldsm_x4(al1, pl + o1);
                gtc_mma3_f16_t(ot[1], ah1, al1, bh0, bh1, bl0, bl1);
            } else {
                gtc_mma_f16(ot[1], ah1, bh0, bh1);
            }
        } else {
            const int o0 = a_off + 16 * ks;
            const int o1 = o0 + 16 * GTC_PP;
            uint32_t ah0[4], ah1[4];
            gtc_ldsm_x4(ah0, ph + o0);
            gtc_ldsm_x4(ah1, ph + o1);
            if constexpr (NP_P == 3) {
                uint32_t al0[4], al1[4];
                gtc_ldsm_x4(al0, pl + o0);
                gtc_mma_f16(ot[0], ah0, bl0, bl1);
                gtc_ldsm_x4(al1, pl + o1);
                gtc_mma_f16(ot[1], ah1, bl0, bl1);
                gtc_mma_f16(ot[0], al0, bh0, bh1);
                gtc_mma_f16(ot[1], al1, bh0, bh1);
                gtc_mma_f16(ot[0], ah0, bh0, bh1);
                gtc_mma_f16(ot[1], ah1, bh0, bh1);
            } else {
                gtc_mma_f16(ot[0], ah0, bh0, bh1);
                gtc_mma_f16(ot[1], ah1, bh0, bh1);
            }
        }
    }
}
template <int NP_S = 3>
__device__ __forceinline__ void gtc_update_state_8c_ilp(float (&s)[8][4], const float (&dd)[2][4], const uint16_t* kh,
                                                        const uint16_t* kl) {
    const int lane = threadIdx.x & 31;
    const int at_off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dd[ks][0], dd[ks][1], h0, l0);
        gtc_split_f16x2(dd[ks][2], dd[ks][3], h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = (NP_S == 3) ? gtc_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_S == 3) ? gtc_movm_trans(l1) : 0u;
        if constexpr ((S / 16) % 4 == 0) {
#pragma unroll
            for (int mt0 = 0; mt0 < S / 16; mt0 += 4) {
                const int base = at_off + 16 * ks * GTC_KP + 16 * mt0;
                uint32_t ah0[4], ah1[4], ah2[4], ah3[4];
                gtc_ldsm_x4_trans(ah0, kh + base);
                gtc_ldsm_x4_trans(ah1, kh + base + 16);
                gtc_ldsm_x4_trans(ah2, kh + base + 32);
                gtc_ldsm_x4_trans(ah3, kh + base + 48);
                if constexpr (NP_S == 3) {
                    uint32_t al0[4], al1[4], al2[4], al3[4];
                    gtc_ldsm_x4_trans(al0, kl + base);
                    gtc_mma_f16(s[mt0 + 0], ah0, bl0, bl1);
                    gtc_ldsm_x4_trans(al1, kl + base + 16);
                    gtc_mma_f16(s[mt0 + 1], ah1, bl0, bl1);
                    gtc_ldsm_x4_trans(al2, kl + base + 32);
                    gtc_mma_f16(s[mt0 + 2], ah2, bl0, bl1);
                    gtc_ldsm_x4_trans(al3, kl + base + 48);
                    gtc_mma_f16(s[mt0 + 3], ah3, bl0, bl1);
                    gtc_mma_f16(s[mt0 + 0], al0, bh0, bh1);
                    gtc_mma_f16(s[mt0 + 1], al1, bh0, bh1);
                    gtc_mma_f16(s[mt0 + 2], al2, bh0, bh1);
                    gtc_mma_f16(s[mt0 + 3], al3, bh0, bh1);
                    gtc_mma_f16(s[mt0 + 0], ah0, bh0, bh1);
                    gtc_mma_f16(s[mt0 + 1], ah1, bh0, bh1);
                    gtc_mma_f16(s[mt0 + 2], ah2, bh0, bh1);
                    gtc_mma_f16(s[mt0 + 3], ah3, bh0, bh1);
                } else {
                    gtc_mma_f16(s[mt0 + 0], ah0, bh0, bh1);
                    gtc_mma_f16(s[mt0 + 1], ah1, bh0, bh1);
                    gtc_mma_f16(s[mt0 + 2], ah2, bh0, bh1);
                    gtc_mma_f16(s[mt0 + 3], ah3, bh0, bh1);
                }
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < S / 16; ++mt) {
                const int o = at_off + 16 * ks * GTC_KP + 16 * mt;
                uint32_t ah[4], al[4];
                gtc_ldsm_x4_trans(ah, kh + o);
                if constexpr (NP_S == 3) {
                    gtc_ldsm_x4_trans(al, kl + o);
                    gtc_mma3_f16_t(s[mt], ah, al, bh0, bh1, bl0, bl1);
                } else {
                    gtc_mma_f16(s[mt], ah, bh0, bh1);
                }
            }
        }
    }
}

template <int NTL = 4, int NP = 3>
__global__ void __launch_bounds__((GTC_CW8 / NTL) * 32, (NP == 1 && NTL >= 8) ? 2 : 1)
gdn_tc_scan_8c_kernel(float* __restrict__ state, const float* __restrict__ h, const uint16_t* __restrict__ tig_,
                      const float* __restrict__ teg, const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
                      const uint16_t* __restrict__ pig, float* __restrict__ oc_out, int64_t t0, int nch, int64_t T) {
    static_assert(GTC_CW8 % NTL == 0, "gdn_tc_scan_8c_kernel: tiles of whole warps");
    constexpr int NW = GTC_CW8 / NTL;
    static_assert(NW >= 2 && (NW % 2) == 0, "gdn_tc_scan_8c_kernel: paired warps for 16-column scale parity");
    constexpr int NT = NW * 32;
    constexpr int VP = kGtcVp8<NTL>;
    static_assert((4 * GCH * S / 8) % NT == 0 && (GCH * (S / NTL) / 4) % NT == 0 && (2 * GCH * GCH / 8) % NT == 0,
                  "gdn_tc_scan_8c_kernel: even cp.async staging");
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh = reinterpret_cast<uint16_t*>(gtc_sm);                 // [2][GCH][GTC_KP]
    uint16_t* kl = (NP == 1) ? nullptr : (kh + 2 * GCH * GTC_KP);
    uint16_t* qh = (NP == 1) ? (kh + 2 * GCH * GTC_KP) : (kl + 2 * GCH * GTC_KP);
    uint16_t* ql = (NP == 1) ? nullptr : (qh + 2 * GCH * GTC_KP);
    float* sv = reinterpret_cast<float*>((NP == 1 ? qh : ql) + 2 * GCH * GTC_KP);   // [GCH][VP]  v (single-buffered, SPLIT)
    uint16_t* th = reinterpret_cast<uint16_t*>(sv + GCH * VP);          // [GCH][GTC_PP]
    uint16_t* tl = (NP == 1) ? nullptr : (th + GCH * GTC_PP);
    uint16_t* ph = (NP == 1) ? (th + GCH * GTC_PP) : (tl + GCH * GTC_PP);
    uint16_t* pl = (NP == 1) ? nullptr : (ph + GCH * GTC_PP);
    float4* sc = reinterpret_cast<float4*>((NP == 1 ? ph : pl) + GCH * GTC_PP);     // [2][GCH]
    float* ste = reinterpret_cast<float*>(sc + 2 * GCH);                // [2] (+ 2 pad floats for 16-B align)
    float* smax = (NP == 1) ? nullptr : (ste + 4);                      // [2][3][NW]  warp-pair max scratch (es, ey, ed)
    const int vh = blockIdx.x / NTL, qhd = vh % HK, cb = (blockIdx.x % NTL) * (S / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) HV * S;
    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
            constexpr int kPerImg = GCH * S / 8 / NT;
            constexpr int kRowStep = NT / (S / 8);
            static_assert((GCH * S / 8) % NT == 0 && (NT % (S / 8)) == 0, "gdn_tc_scan_8c_kernel: kq rows per image");
            const int m_t0 = tid / (S / 8), m_r = (tid % (S / 8)) * 8;
            if constexpr (NP == 1) {
                int n_im = 2;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    uint16_t* dst_im = (im == 0 ? kh : qh) + b * GCH * GTC_KP + m_r;
                    const uint16_t* src_im = img + (size_t) (im * 2) * GCH * S + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        gdn_cp16(reinterpret_cast<float*>(dst_im + t * GTC_KP), reinterpret_cast<const float*>(src_im + t * S));
                    }
                }
            } else {
                int n_im = 4;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    if constexpr (NP == 2) { if (im == 3) continue; }
                    uint16_t* dst_im = kh + (im * 2 + b) * GCH * GTC_KP + m_r;
                    const uint16_t* src_im = img + (size_t) im * GCH * S + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        gdn_cp16(reinterpret_cast<float*>(dst_im + t * GTC_KP), reinterpret_cast<const float*>(src_im + t * S));
                    }
                }
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + b * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + b, teg + (int64_t) ch * HV + vh);
        }
        if (parts & 2) {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
                float* dst = sv + t * VP + r;
                if (t < n) gdn_cp16(dst, h + (c_t0 + t) * C + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if constexpr (NP == 1) {
#pragma unroll
                for (int m = 0; m < GCH * GCH / 8 / NT; ++m) {
                    const int pc = tid + NT * m, t = pc / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                    const int64_t src = (((int64_t) ch * HV + vh) * 2 * GCH + t) * GCH + i;
                    const int dst = t * GTC_PP + i;
                    gdn_cp16(reinterpret_cast<float*>(th + dst), reinterpret_cast<const float*>(tig_ + src));
                    gdn_cp16(reinterpret_cast<float*>(ph + dst), reinterpret_cast<const float*>(pig + src));
                }
            } else {
#pragma unroll
                for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                    const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                    const int64_t src = ((((int64_t) ch * HV + vh) * 2 + im) * GCH + t) * GCH + i;
                    const int dst = t * GTC_PP + i;
                    if (im == 0 || NP >= 2) gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                    if (im == 0 || NP == 3) gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
                }
            }
        }
        gdn_cp_commit();
    };
    const int c0 = 8 * warp;      // warp's 8 columns inside this tile
    const int ca = cb + c0;       // warp's 8 columns inside this value head
    // state slice S[128][8] as 8 m16n8 C-tiles: kk = rows 16*kk..16*kk+15
    float s[8][4];
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        const float* p0 = state + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
        const float* p1 = p0 + (size_t) 8 * rs;
        s[kk][0] = p0[0]; s[kk][1] = p0[1];
        s[kk][2] = p1[0]; s[kk][3] = p1[1];
    }
    stage(0, 0, 3);
    const float out_scale = rsqrtf((float) S);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        auto pair_max = [&](int slot, float wmax) {
            if constexpr (NP == 1) {
                (void) slot;
                return wmax;
            } else {
                float* row = smax + (b * 3 + slot) * NW;
                if (lane == 0) row[warp] = wmax;
                __syncthreads();
                return fmaxf(row[warp & ~1], row[warp | 1]);
            }
        };
        gdn_cp_wait_all();
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, 1);
        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = (NP == 1) ? nullptr : (kl + b * GCH * GTC_KP);
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = (NP == 1) ? nullptr : (ql + b * GCH * GTC_KP);
        const float4* bsc = sc + b * GCH;
        // (a) X = K . S and QS = Q . S (pair_max matches 16-col warp max bit-for-bit)
        float m4[4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) m4[q] = fmaxf(m4[q], fabsf(s[kk][q]));
        const float ms = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
        const int es = gtc_scale_exp(pair_max(0, gtc_warp_max(ms)));
        float x[2][4] = {}, qs[2][4] = {};
        gtc_prod_state_8c<(NP == 1 ? 1 : 3), (NP == 3 ? 3 : 1)>(s, gtc_pow2(es), bkh, bkl, bqh, bql, x, qs);
        // (b) Y = beta_i (V - e'_i X), 0-conflict LDS.64 on sv[GCH][VP]
        const float eS = gtc_pow2(-(8 + es));
        float y[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid, t1_ = t0_ + 8;
            const float4 s0 = gtc_lds128(bsc + t0_), s1 = gtc_lds128(bsc + t1_);
            const float2 v0 = *reinterpret_cast<const float2*>(sv + t0_ * VP + c0 + 2 * tig);
            const float2 v1 = *reinterpret_cast<const float2*>(sv + t1_ * VP + c0 + 2 * tig);
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            y[mt][0] = s0.x * fmaf(-e0, x[mt][0], v0.x);
            y[mt][1] = s0.x * fmaf(-e0, x[mt][1], v0.y);
            y[mt][2] = s1.x * fmaf(-e1, x[mt][2], v1.x);
            y[mt][3] = s1.x * fmaf(-e1, x[mt][3], v1.y);
        }
        // (c) D = T . Y
        float my4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(y[mt][q]));
        const int ey = gtc_scale_exp(pair_max(1, gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3])))));
        float d[2][4] = {};
        gtc_prod_dt_8c<true, (NP == 1 ? 1 : 3)>(y, gtc_pow2(ey), th, tl, d);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[mt][q] *= sYT;
        // (d) o = e_t QS + P . D, coalesced float2 stores (4 STG.E.64 per warp, 128-B full-line merge across 4 warps)
        float md4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(d[mt][q]));
        const int ed = gtc_scale_exp(pair_max(2, gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3])))));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float o[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float e0 = gtc_lds128(bsc + 16 * mt + gid).y * eO;
            const float e1 = gtc_lds128(bsc + 16 * mt + gid + 8).y * eO;
            o[mt][0] = qs[mt][0] * e0; o[mt][1] = qs[mt][1] * e0;
            o[mt][2] = qs[mt][2] * e1; o[mt][3] = qs[mt][3] * e1;
        }
        gtc_prod_dt_8c<true, (NP == 3 ? 3 : 1)>(d, sD, ph, pl, o);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid;
            if (t0_ < n) {
                *reinterpret_cast<float2*>(oc_out + (c_t0 + t0_) * rs + (size_t) vh * S + ca + 2 * tig) =
                    make_float2((o[mt][0] * sOi) * out_scale, (o[mt][1] * sOi) * out_scale);
            }
            const int t1_ = t0_ + 8;
            if (t1_ < n) {
                *reinterpret_cast<float2*>(oc_out + (c_t0 + t1_) * rs + (size_t) vh * S + ca + 2 * tig) =
                    make_float2((o[mt][2] * sOi) * out_scale, (o[mt][3] * sOi) * out_scale);
            }
        }
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, 0, 2);
        // (e) S = eL S0 + K^T . Dd
        const float sPre = gtc_lds128(bsc + GCH - 1).y * sO;
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sPre;
        float dd[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float f0 = gtc_lds128(bsc + 16 * mt + gid).z * sD;
            const float f1 = gtc_lds128(bsc + 16 * mt + gid + 8).z * sD;
            dd[mt][0] = d[mt][0] * f0; dd[mt][1] = d[mt][1] * f0;
            dd[mt][2] = d[mt][2] * f1; dd[mt][3] = d[mt][3] * f1;
        }
        gtc_update_state_8c<(NP == 1 ? 1 : 3)>(s, dd, bkh, bkl);
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sOi;
    }
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        float* p0 = state + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
        float* p1 = p0 + (size_t) 8 * rs;
        p0[0] = s[kk][0]; p0[1] = s[kk][1];
        p1[0] = s[kk][2]; p1[1] = s[kk][3];
    }
}

// ---- the sm_75 (Turing) scan: gdn_tc_scan_8c_kernel's chunk algebra and products (the 8-column transposed form, all
// m16n8k16 through gtc_mma_f16 = two m16n8k8), with a SINGLE-BUFFERED shared-memory plan (kTcScanSmemSm75) so a
// 50 KiB block fits a Turing card's 64 KiB opt-in.  Every buffer is staged for the next chunk only after this chunk's
// last read of it (the state update, (e)); the plain loads of a Turing build (gdn_cp16) are ordered by the two barriers
// a chunk.  NTL = 4: 4 x HV blocks of GTC_CW8 / 4 = 4 warps (128 threads), the same pair-max as the 8c kernel so es /
// ey / ed stay bit-identical.  Only compiled for __CUDA_ARCH__ == 750 (any other device pass traps; gdn_rec_tc launches
// it only for a raw cc 7.5 card with STRATA_GDN_TC75 set).
template <int NP = 3, int NTL = 4>
__global__ void __launch_bounds__((GTC_CW8 / NTL) * 32, 1)
gdn_tc_scan_sm75_kernel(float* __restrict__ state, const float* __restrict__ h, const uint16_t* __restrict__ tig_,
                        const float* __restrict__ teg, const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
                        const uint16_t* __restrict__ pig, float* __restrict__ oc_out, int64_t t0, int nch, int64_t T) {
#if STRATA_GDN_TC_SM75
    static_assert(NP == 1 || NP == 3, "gdn_tc_scan_sm75_kernel: NP must be 1 or 3");
    static_assert(GTC_CW8 % NTL == 0 && ((GTC_CW8 / NTL) % 2) == 0, "gdn_tc_scan_sm75_kernel: paired warps");
    constexpr int NW = GTC_CW8 / NTL, NT = NW * 32, VP = S / NTL + 4;
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh = reinterpret_cast<uint16_t*>(gtc_sm);                 // [GCH][GTC_KP]
    uint16_t* kl = kh + GCH * GTC_KP;
    uint16_t* qh = kl + GCH * GTC_KP;
    uint16_t* ql = qh + GCH * GTC_KP;
    float* sv = reinterpret_cast<float*>(ql + GCH * GTC_KP);            // [GCH][VP]
    uint16_t* th = reinterpret_cast<uint16_t*>(sv + GCH * VP);          // [GCH][GTC_PP]
    uint16_t* tl = th + GCH * GTC_PP;
    uint16_t* ph = tl + GCH * GTC_PP;
    uint16_t* pl = ph + GCH * GTC_PP;
    float4* sc = reinterpret_cast<float4*>(pl + GCH * GTC_PP);          // [GCH] (beta, exp(gamma), exp(gL - gamma), gamma)
    float* ste = reinterpret_cast<float*>(sc + GCH);                    // [4] T's scale 2^-et (+ 2 pad floats)
    float* smax = ste + 4;                                              // [3][NW] warp-pair max scratch (es, ey, ed)
    const int vh = blockIdx.x / NTL, qhd = vh % HK, cb = (blockIdx.x % NTL) * (S / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) HV * S;
    auto stage = [&](int ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
#pragma unroll
        for (int m = 0; m < 4 * GCH * S / 8 / NT; ++m) {
            const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
            uint16_t* dst = (im == 0 ? kh : im == 1 ? kl : im == 2 ? qh : ql) + t * GTC_KP + r;
            gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
        }
#pragma unroll
        for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
            const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
            float* dst = sv + t * VP + r;
            if (t < n) gdn_cp16(dst, h + (c_t0 + t) * C + 2 * HK * S + vh * S + cb + r);
            else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
            const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
            const int64_t src = ((((int64_t) ch * HV + vh) * 2 + im) * GCH + t) * GCH + i;
            const int dst = t * GTC_PP + i;
            gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
            gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
        }
        if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV + vh) * GCH + tid));
        if (tid == 0) gdn_cp4(ste, teg + (int64_t) ch * HV + vh);
        gdn_cp_commit();
    };
    const int c0 = 8 * warp, ca = cb + c0;   // warp's 8 columns inside this value head
    // state slice S[128][8] as 8 m16n8 C-tiles: kk = rows 16*kk..16*kk+15
    float s[8][4];
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        const float* p0 = state + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
        const float* p1 = p0 + (size_t) 8 * rs;
        s[kk][0] = p0[0]; s[kk][1] = p0[1]; s[kk][2] = p1[0]; s[kk][3] = p1[1];
    }
    stage(0);
    const float out_scale = rsqrtf((float) S);
    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        auto pair_max = [&](int slot, float wmax) {
            float* row = smax + slot * NW;
            if (lane == 0) row[warp] = wmax;
            __syncthreads();
            return fmaxf(row[warp & ~1], row[warp | 1]);
        };
        gdn_cp_wait_all();
        __syncthreads();
        // (a) X = K . S and QS = Q . S (pair_max matches the 16-col warp max bit-for-bit)
        float m4[4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) m4[q] = fmaxf(m4[q], fabsf(s[kk][q]));
        const float ms = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
        const int es = gtc_scale_exp(pair_max(0, gtc_warp_max(ms)));
        float x[2][4] = {}, qs[2][4] = {};
        gtc_prod_state_8c(s, gtc_pow2(es), kh, kl, qh, ql, x, qs);
        // (b) Y = beta_i (V - e'_i X), 0-conflict LDS.64 on sv[GCH][VP]
        const float eS = gtc_pow2(-(8 + es));
        float y[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid, t1_ = t0_ + 8;
            const float4 s0 = gtc_lds128(sc + t0_), s1 = gtc_lds128(sc + t1_);
            const float2 v0 = *reinterpret_cast<const float2*>(sv + t0_ * VP + c0 + 2 * tig);
            const float2 v1 = *reinterpret_cast<const float2*>(sv + t1_ * VP + c0 + 2 * tig);
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            y[mt][0] = s0.x * fmaf(-e0, x[mt][0], v0.x);
            y[mt][1] = s0.x * fmaf(-e0, x[mt][1], v0.y);
            y[mt][2] = s1.x * fmaf(-e1, x[mt][2], v1.x);
            y[mt][3] = s1.x * fmaf(-e1, x[mt][3], v1.y);
        }
        // (c) D = T . Y
        float my4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(y[mt][q]));
        const int ey = gtc_scale_exp(pair_max(1, gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3])))));
        float d[2][4] = {};
        gtc_prod_dt_8c<true>(y, gtc_pow2(ey), th, tl, d);
        const float sYT = gtc_pow2(-ey) * ste[0];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[mt][q] *= sYT;
        // (d) o = e_t QS + P . D, coalesced float2 stores
        float md4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(d[mt][q]));
        const int ed = gtc_scale_exp(pair_max(2, gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3])))));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float o[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float e0 = gtc_lds128(sc + 16 * mt + gid).y * eO;
            const float e1 = gtc_lds128(sc + 16 * mt + gid + 8).y * eO;
            o[mt][0] = qs[mt][0] * e0; o[mt][1] = qs[mt][1] * e0;
            o[mt][2] = qs[mt][2] * e1; o[mt][3] = qs[mt][3] * e1;
        }
        gtc_prod_dt_8c<true>(d, sD, ph, pl, o);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid;
            if (t0_ < n) {
                *reinterpret_cast<float2*>(oc_out + (c_t0 + t0_) * rs + (size_t) vh * S + ca + 2 * tig) =
                    make_float2((o[mt][0] * sOi) * out_scale, (o[mt][1] * sOi) * out_scale);
            }
            const int t1_ = t0_ + 8;
            if (t1_ < n) {
                *reinterpret_cast<float2*>(oc_out + (c_t0 + t1_) * rs + (size_t) vh * S + ca + 2 * tig) =
                    make_float2((o[mt][2] * sOi) * out_scale, (o[mt][3] * sOi) * out_scale);
            }
        }
        // (e) S = eL S0 + K^T . Dd; this is the chunk's last read of the k / q, v, T and P buffers
        const float sPre = gtc_lds128(sc + GCH - 1).y * sO;
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sPre;
        float dd[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float f0 = gtc_lds128(sc + 16 * mt + gid).z * sD;
            const float f1 = gtc_lds128(sc + 16 * mt + gid + 8).z * sD;
            dd[mt][0] = d[mt][0] * f0; dd[mt][1] = d[mt][1] * f0;
            dd[mt][2] = d[mt][2] * f1; dd[mt][3] = d[mt][3] * f1;
        }
        gtc_update_state_8c(s, dd, kh, kl);
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sOi;
        // single buffer: every warp is past (e); the next chunk lands now and is published by the barrier a chunk
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1);
    }
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        float* p0 = state + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
        float* p1 = p0 + (size_t) 8 * rs;
        p0[0] = s[kk][0]; p0[1] = s[kk][1];
        p1[0] = s[kk][2]; p1[1] = s[kk][3];
    }
#else
    (void) state; (void) h; (void) tig_; (void) teg; (void) scg; (void) kqg; (void) pig; (void) oc_out;
    (void) t0; (void) nch; (void) T;
    __trap();
#endif
}
#endif   // !__HIPCC__
