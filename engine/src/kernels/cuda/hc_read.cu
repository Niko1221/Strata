// src/kernels/cuda/hc_read.cu - the hyper-connection read with Q8_0 weights in one or two launches, 1 to 32 tokens in one pass over the weights.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Every number is the one of the engine's chain gr_down_q8_q4_kernel -> gr_mid_q8_tc_q4_fast_kernel -> gr_up_q8_tc_q4_fast_kernel, bit for bit.  That chain
// is made for 8 tokens; 32 tokens run it four times (12 launches, about 44 us on an RTX 5090).  Compile like fused_gr.cu, without --use_fast_math.
//
// Switches (all off when unset):
//   STRATA_HC_WIDE   9..32 tokens.  1: `down` in clusters of 8 blocks that finish the low-rank values among themselves, then `up` (2 where no cluster fits).
//                                   2: `down` without clusters, a small `mid` kernel, then `up`.
//                                   3: cards with 100 units and more (2 on others): hc_read_big.cuh, the normed input made once by a kernel in front, no clusters.
//                                   4: as 3, with clusters instead of the mid kernel.
//   STRATA_HC_FAST   1..8 tokens.   3: as WIDE = 1 (the engine's own kernels where no cluster fits).  Cards with 100 units and more (3 on others): 4: as 3, built
//                                   for up to 128 registers a thread; 5: as 4, the tokens in two groups side by side, on twice as many blocks.
//                                   1 and 2 are gone (they hung in the engine's self-check) and mean "off".
//   STRATA_HC_ROWS   16 or 32 matrix rows a `down` block, for WIDE = 2 (0: 32 on cards with 100 units and more).   STRATA_HC_NZ  1, 2 or 4 groups of tokens side by side
//   (0: 2 on cards with 140 units and more).   STRATA_HC_TRIGGER  late (default), early, never: see Trigger in hc_read.cuh.   STRATA_HC_CARVE=1  asks for
//   the largest shared memory split.
//
// Where the time went, and what is different here (RTX 5090, 5.4 TB/s from the L2 cache, 128 bytes of shared memory a clock and unit):
//  - Every `down` block reads its 1024 columns of the residual and of the pending write for every token, 8 KB a token.  136 blocks of 16 rows make that 9 MB
//    for 8 tokens, twice the weights.  Blocks of 32 rows halve it.
//  - One matrix row at a time, each activation is loaded from shared memory again for each row: 4 bytes a multiply-add, a quarter of what the unit can
//    compute.  Here a warp works on four rows at once and loads each activation once.
//  - The up blocks own 32 columns, a whole q8_1 block of the result: no atomic counter, no fence, no reading back.  Each lane holds all four streams of
//    a column for its two tokens, so nothing changes hands between the tensor core and the gate.
//
// The order of the sums, which must not change:
//  down: 1024 columns (half a stream) are 32 chains, one a lane; lane l takes the columns 128 s + 4 l .. + 3 for s = 0..7 with one FMA each, then the xor
//        butterfly 16, 8, 4, 2, 1 (s26ts::tsum is that butterfly for several sums at once).  Weight = scale * code, exact in FP32.
//  mid:  p[c] = (0 + half 0) + half 1;  sum = fma(rs[c], p[c], sum) for c = 0..3;  silu(sum / 4);  int8 with one scale per 32 values.
//  up:   integer dot products of 32 values;  a[k] = fma(dw dx, dot(2k + 1), fma(dw dx, dot(2k), 0));  (a0 + a1) + (a2 + a3).  The four streams' products are
//        rounded, then added.  (The compiler makes an FMA of a product and a sum where it can: __fmul_rn stands where the engine rounds in between.)
#include "hc_read.cuh"
#include "strata/kernels/hc_read.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace strata::kernels {
namespace {
int g_fast = -1, g_wide = -1, g_rows = -1, g_nz = -1, g_last = 0;
}
void hc_read_force(int fast, int wide, int rows, int split) { g_fast = fast; g_wide = wide; g_rows = rows; g_nz = split; }
int hc_read_last() { return g_last; }

#if STRATA_HC_READ_BUILD
namespace hcr {

Card card_of_current_device() {
    static Card card[64];
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return {}; }
    if (known[dev].load(std::memory_order_acquire) == 0) {
        Card c;
        int major = 0, cluster = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9 &&
                        cudaDeviceGetAttribute(&cluster, cudaDevAttrClusterLaunch, dev) == cudaSuccess && cluster != 0 &&
                        cudaDeviceGetAttribute(&c.sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&c.smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        c.state = ok ? 2 : 1;
        card[dev] = c;   // (two threads at once write the same values)
        known[dev].store(1, std::memory_order_release);
    }
    return card[dev];
}

bool pack_args(const FusedGrArgs* a, int n, float* scratch, HcArgs& h, bool& q8) {
    if (!kShape || a == nullptr || scratch == nullptr || n < 1) return false;
    bool ok = true;
    auto step = [&](auto get) -> int {   // the distance between two tokens' vectors, in elements
        using P = decltype(get(a[0]));
        const P p0 = get(a[0]);
        if (n == 1) return 0;
        if (p0 == nullptr) {
            for (int t = 1; t < n; ++t) ok = ok && get(a[t]) == nullptr;
            return 0;
        }
        const std::uintptr_t b0 = reinterpret_cast<std::uintptr_t>(p0);
        const long long d = (long long) (reinterpret_cast<std::uintptr_t>(get(a[1])) - b0), e = (long long) sizeof(*p0);
        if (d % e != 0 || d / e > 0x7fffffffLL || d / e < -0x7fffffffLL) { ok = false; return 0; }
        for (int t = 1; t < n; ++t) ok = ok && reinterpret_cast<std::uintptr_t>(get(a[t])) == b0 + (std::uintptr_t) (d * t);
        return (int) (d / e);
    };
    q8 = a[0].q8_cnt != nullptr;   // as fused_gr_read_multi: the images only with the caller's counters
    for (int t = 0; t < n; ++t) {
        const FusedGrArgs& x = a[t];
        q8 = q8 && x.q8_mixed != nullptr;
        ok = ok && x.R && x.w_norm && x.rs && x.mixed && x.apply == a[0].apply && x.eps == a[0].eps && x.w_norm == a[0].w_norm && x.w_down == a[0].w_down &&
             x.w_up == a[0].w_up && x.w_inject == a[0].w_inject && x.q8_down == a[0].q8_down && x.q8_up == a[0].q8_up && x.q8_inject == a[0].q8_inject &&
             (!x.apply || (x.bo_prev && x.inj_prev && x.R_out)) && ((x.w_inject == nullptr && x.q8_inject == nullptr) || x.inject_out);
    }
    if (!ok) return false;
    h = HcArgs{};
    h.R = a[0].R; h.sR = step([](const FusedGrArgs& x) { return x.R; });
    h.rs = a[0].rs; h.srs = step([](const FusedGrArgs& x) { return x.rs; });
    h.mixed = a[0].mixed; h.smx = step([](const FusedGrArgs& x) { return x.mixed; });
    h.apply = a[0].apply;
    if (h.apply) {
        h.R_out = a[0].R_out; h.sRo = step([](const FusedGrArgs& x) { return x.R_out; });
        h.bo = a[0].bo_prev; h.sbo = step([](const FusedGrArgs& x) { return x.bo_prev; });
        h.inj = a[0].inj_prev; h.sinj = step([](const FusedGrArgs& x) { return x.inj_prev; });
    }
    h.has_inj = a[0].w_inject != nullptr || a[0].q8_inject != nullptr;
    if (h.has_inj) { h.inj_out = a[0].inject_out; h.sio = step([](const FusedGrArgs& x) { return x.inject_out; }); }
    if (q8) { h.q8 = a[0].q8_mixed; h.sq8 = step([](const FusedGrArgs& x) { return x.q8_mixed; }); }
    h.wn = a[0].w_norm;
    h.eps = a[0].eps;
    h.T = n;
    // the 16-byte copies: bases and strides
    const bool lined = al16(h.R) && h.sR % 4 == 0 && (!h.apply || (al16(h.bo) && h.sbo % 4 == 0 && al16(h.inj) && h.sinj % 4 == 0)) && al16(h.wn) && al16(scratch);
    const char* trig = std::getenv("STRATA_HC_TRIGGER");
    h.trig = trig != nullptr && std::strcmp(trig, "early") == 0 ? kEarly : trig != nullptr && std::strcmp(trig, "never") == 0 ? kNever : kLate;
    return ok && lined;
}

namespace {

// ============================================================ down
constexpr int kFinBytes = 2 * (8 * 32 + 8) * 4;   // two rounds of: 8 column chunks x 32 rows, 8 sums of squares
__host__ __device__ constexpr int down_bytes(int tg, int rows, bool cl) {
    return tg * 4096 + 4096 + tg * 32 + (cl ? kFinBytes : 0) + (rows * 1088 > 8192 ? rows * 1088 : 8192);   // x, norm weights, partial squares, (sums), matrix rows
}

#if STRATA_HC_READ_BODY
using s26ts::pow2_ceil;
using s26ts::tsum;
using s26ts::tsum_lane;
using s26ts::tsum_token;

template <int CH>
struct Held { float4 r[CH], b[CH]; float in[CH]; };   // four columns of the residual and of the pending write for CH tokens, on their way

template <int TG, int CH>
__device__ __forceinline__ void held_load(Held<CH>& h, const HcArgs& a, int half, int col, int base, int nt) {
#pragma unroll
    for (int j = 0; j < CH; ++j) {
        const int k = half * 4 + j;
        if (k < nt) {
            const int tok = base + k;
            h.r[j] = *reinterpret_cast<const float4*>(a.R + (long long) tok * a.sR + col);
            if (a.apply) {
                h.b[j] = *reinterpret_cast<const float4*>(a.bo + (long long) tok * a.sbo + (col & (N - 1)));
                h.in[j] = a.inj[(long long) tok * a.sinj + col / N];
            }
        }
    }
}
// R' = R + bo * 2 sigmoid(inj / 4), its squares, and x = R' * w_norm to shared memory
template <int TG, int CH>
__device__ __forceinline__ void held_store(const Held<CH>& h, const HcArgs& a, float4* xs, float* red, int half, int ct, int nt, bool need) {
    constexpr int P = pow2_ceil(CH);
    const int lane = ct & 31;
    const float4 gn = xs[TG * 256 + ct];
    float sp[P];
#pragma unroll
    for (int j = 0; j < P; ++j) sp[j] = 0.0f;
#pragma unroll
    for (int j = 0; j < CH; ++j) {
        const int k = half * 4 + j;
        if (k < nt) {
            float4 r = h.r[j];
            if (a.apply) {
                const float gw = 2.0f * sigmoid_f(h.in[j] / (float) HC);
                const float4 b = h.b[j];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            if (need) sp[j] = ssp4(r);
            xs[k * 256 + ct] = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
        }
    }
    if (need) {
        const float v = tsum<P>(sp, lane);
        const int j = tsum_token<P>(lane);
        if (lane == tsum_lane<P>(j) && j < CH && half * 4 + j < nt) red[(half * 4 + j) * 8 + (ct >> 5)] = v;
    }
}

// Four matrix rows times TG tokens over 1024 columns.  Returns this lane's finished sum and says in `idx` which one it is (token * 4 + row, negative: none).
template <int TG, bool BF>
__device__ __forceinline__ float rows4(const uint8_t* w, const float4* xs, int lane, int& idx) {
    constexpr int NV = 4 * TG, P = pow2_ceil(NV);
    float acc[P];
#pragma unroll
    for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        float4 wv[4];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            if constexpr (BF) {
                const uint2 b = *reinterpret_cast<const uint2*>(w + f * 2048 + 256 * s + 8 * lane);
                wv[f] = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                const uint32_t q = *reinterpret_cast<const uint32_t*>(w + f * 1088 + 128 * s + 4 * lane);
                const float d = half_f(*reinterpret_cast<const uint16_t*>(w + f * 1088 + 1024 + 2 * (4 * s + (lane >> 3))));
                wv[f] = make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u), d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
            }
        }
#pragma unroll
        for (int k = 0; k < TG; ++k) {
            const float4 x = xs[k * 256 + 32 * s + lane];
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                float z = acc[k * 4 + f];
                z = fmaf(wv[f].x, x.x, z); z = fmaf(wv[f].y, x.y, z);
                z = fmaf(wv[f].z, x.z, z); z = fmaf(wv[f].w, x.w, z);
                acc[k * 4 + f] = z;
            }
        }
    }
    const float v = tsum<P>(acc, lane);
    const int i = tsum_token<P>(lane);
    idx = lane == tsum_lane<P>(i) && i < NV ? i : -1;
    return v;
}

// One `down` block: `rows` matrix rows (or the four inject rows) times 1024 columns of one stream half.  TG tokens a round.
//  MULTI: several rounds.  Warps 0..7 compute, 16 more keep the next round's residual on its way meanwhile, one more does the small sums.  Otherwise all
//  warps stage, then compute.
//  CL: the 8 column chunks of a row group are a cluster; block k of it finishes token k of the round.  Otherwise the sums go to the scratch.
template <int TG, bool MULTI, bool CL>
__device__ __forceinline__ void down_body(const HcArgs& a, uint8_t* sm, int bx, int z) {
    constexpr int CH = TG < 4 ? TG : 4, SW = TG > 4 ? 16 : 8;
    float4* const xs = reinterpret_cast<float4*>(sm);
    float* const red = reinterpret_cast<float*>(sm + TG * 4096 + 4096);
    float* const fin = reinterpret_cast<float*>(sm + TG * 4096 + 4096 + TG * 32);
    float* const fss = fin + 2 * 8 * 32;
    uint8_t* const wm = sm + TG * 4096 + 4096 + TG * 32 + (CL ? kFinBytes : 0);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int kc = bx & 7, rg = bx >> 3, c = kc >> 1;
    const bool inj = rg == a.nrg, bf = inj && a.inj_bf;
    const bool worker = warp < (inj ? 1 : a.rows >> 2);
    const int row0 = inj ? 0 : rg * a.rows + warp * 4;
    const int sw = MULTI ? warp - 8 : warp;
    const bool stager = sw >= 0 && sw < SW;
    const int half = sw >> 3, ct = (sw & 7) * 32 + lane, col = kc * 1024 + 4 * ct;
    const bool need = CL || rg == 0;   // the sums of squares: every cluster its own, else one row group for all
    uint8_t* const mine = wm + warp * 4 * 1088;

    // before the wait: constants only
    if (worker) {
        if (bf) {
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint8_t* src = a.wi + (size_t) f * (D * 2) + kc * 2048;
#pragma unroll
                for (int u = 0; u < 4; ++u) cp16(wm + f * 2048 + (u * 32 + lane) * 16, src + (u * 32 + lane) * 16);
            }
        } else {
            const uint8_t* m = inj ? a.wi : a.wd;
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint8_t* src = m + (size_t) (row0 + f) * (D / 32 * 34) + kc * 1088;
                cp16(mine + f * 1088 + lane * 16, src + lane * 16);
                cp16(mine + f * 1088 + (lane + 32) * 16, src + (lane + 32) * 16);
                if (lane < 4) cp16(mine + f * 1088 + (lane + 64) * 16, src + (lane + 64) * 16);
            }
        }
    }
    if (stager && half == 0) cp16(&xs[TG * 256 + ct], a.wn + col);
    cp_commit();
    if constexpr (CL) cl_arrive();   // every block of the cluster is there before one writes into another
    wait_then_trigger(a.trig);

    auto weights_ready = [&]() {
        cp_wait<0>();
        __syncwarp();
        if (!bf) {
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                uint8_t* const r = mine + f * 1088;
                spread32(r, r + 32 * lane, r + 1024 + 2 * lane, lane);
            }
            __syncwarp();
        }
    };
    auto base_of = [&](int r) { return (z + a.nz * r) * a.tgr; };
    auto count_of = [&](int base) { return min(a.tgr, a.T - base); };
    // the sums of squares of this chunk, warp sums added in warp order
    auto squares = [&](int r) {
        const int k = again_t() & 31, tok = (again_by() + a.nz * r) * a.tgr + k, kc = again_bx() & 7;
        if (k >= a.tgr || tok >= a.T) return;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[k * 8 + w];
        if constexpr (CL) *cl_at(&fss[(r & 1) * 8 + kc], (unsigned) k) = s;
        else a.ssg[(size_t) tok * 8 + kc] = s;
    };
    // round r's products of this warp
    auto compute = [&](int r) {
        int i;
        float v;
        if (a.inj_bf && again_bx() >> 3 == a.nrg) v = rows4<TG, true>(wm, xs, again_t() & 31, i);   // (one warp)
        else v = rows4<TG, false>(wm + (again_t() >> 5) * 4 * 1088, xs, again_t() & 31, i);
        const int bx2 = again_bx(), kc2 = bx2 & 7, rg2 = bx2 >> 3, wp2 = again_t() >> 5, base2 = (again_by() + a.nz * r) * a.tgr;
        const int k = i >> 2, f = i & 3;
        if (i < 0 || base2 + k >= a.T || k >= a.tgr) return;
        const int in_group = (rg2 == a.nrg ? 0 : wp2 * 4) + f;
        if constexpr (CL) *cl_at(&fin[((r & 1) * 8 + kc2) * 32 + in_group], (unsigned) k) = v;
        else a.part[((size_t) (base2 + k) * 8 + kc2) * PR + (rg2 == a.nrg ? LR : rg2 * a.rows) + in_group] = v;
    };
    // CL: token base + kc of round r, all 8 chunks of this row group are in this block's shared memory
    auto finish = [&](int r0) {   // (one warp)
        const int bx2 = again_bx(), kc = bx2 & 7, rg = bx2 >> 3, slot = r0 & 1, tok = (again_by() + a.nz * r0) * a.tgr + kc, lane = again_t() & 31;
        const bool inj = rg == a.nrg;
        if (kc >= a.tgr || tok >= a.T) return;
        const float *sq = fss + slot * 8, *p = fin + slot * 8 * 32;
        float rsv[HC], sum = 0.0f;
#pragma unroll
        for (int cs = 0; cs < HC; ++cs) {
            float ss = 0.0f, pv = 0.0f;
            ss += sq[2 * cs]; ss += sq[2 * cs + 1];
            rsv[cs] = rms_inv(ss, a.eps);
            pv += p[(2 * cs) * 32 + lane]; pv += p[(2 * cs + 1) * 32 + lane];
            sum = fmaf(rsv[cs], pv, sum);
        }
        if (inj) {
            if (lane < HC) a.inj_out[(long long) tok * a.sio + lane] = sum;
            return;
        }
        float dx;
        const int qv = lo_quant(sum, dx);
        a.mlq[(size_t) tok * LR + rg * 32 + lane] = (int8_t) qv;
        if (lane == 0) a.mld[(size_t) tok * 8 + rg] = dx;
        if (rg == 0 && lane < HC) {
            const float r = lane == 0 ? rsv[0] : lane == 1 ? rsv[1] : lane == 2 ? rsv[2] : rsv[3];
            a.rs[(long long) tok * a.srs + lane] = r;
            a.mrs[(size_t) tok * HC + lane] = r;
        }
    };

    if constexpr (!MULTI) {
        const int base = base_of(0), nt = count_of(base);
        Held<CH> h;
        if (stager) held_load<TG, CH>(h, a, half, col, base, nt);
        if (worker) weights_ready();   // (while the residual is on its way)
        else cp_wait<0>();
        __syncthreads();               // the norm weights
        if (stager) held_store<TG, CH>(h, a, xs, red, half, ct, nt, need);
        __syncthreads();
        if constexpr (CL) cl_wait();
        if (need && warp == 7) squares(0);
        if (worker) compute(0);
        if constexpr (CL) {
            cl_arrive();
            cl_wait();
            if (again_t() < 32) finish(0);
        }
    } else if (warp < 8) {
        if (worker) weights_ready();
        __syncthreads();   // the norm weights
        if constexpr (CL) cl_wait();
        for (int r = 0; r < a.rounds; ++r) {
            __syncthreads();   // round r's x is staged
            if (again_t() >> 5 < (again_bx() >> 3 == a.nrg ? 1 : a.rows >> 2)) compute(r);
            if constexpr (CL) {
                cl_arrive();
                cl_wait();
            } else {
                __syncthreads();   // round r's x may go
            }
        }
    } else if (warp == 8 + SW) {   // the small sums, beside the others
        cp_wait<0>();
        __syncthreads();
        if constexpr (CL) cl_wait();
        for (int r = 0; r < a.rounds; ++r) {
            __syncthreads();
            if (CL || again_bx() >> 3 == 0) squares(r);
            if constexpr (CL) {
                cl_arrive();
                cl_wait();
                finish(r);
            } else {
                __syncthreads();
            }
        }
    } else {
        Held<CH> h;
        if (stager) held_load<TG, CH>(h, a, half, col, base_of(0), count_of(base_of(0)));
        cp_wait<0>();
        __syncthreads();   // the norm weights
        if constexpr (CL) cl_wait();
        for (int r = 0; r < a.rounds; ++r) {
            const int base = base_of(r), nt = count_of(base);
            if (stager) {
                held_store<TG, CH>(h, a, xs, red, half, ct, nt, need);
                if (r + 1 < a.rounds) held_load<TG, CH>(h, a, half, col, base_of(r + 1), count_of(base_of(r + 1)));
            }
            __syncthreads();
            if constexpr (CL) {
                cl_arrive();
                cl_wait();
            } else {
                __syncthreads();
            }
        }
    }
}
#endif

template <int TG, bool MULTI, bool CL, bool BIG = false>   // BIG: up to 128 registers a thread instead of 64
__global__ void __launch_bounds__(BIG ? 512 : 1024, 1) hc_down_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    extern __shared__ __align__(16) uint8_t sm[];
    down_body<TG, MULTI, CL>(a, sm, (int) blockIdx.x, (int) blockIdx.y);
    done_trigger(a.trig);
#else
    (void) a;
#endif
}

// ============================================================ mid (STRATA_HC_WIDE=2): one block a token
__global__ void __launch_bounds__(256) hc_mid_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    __shared__ float rsv[HC];
    wait_then_trigger(a.trig);
    const int t = threadIdx.x, lane = t & 31, b = t >> 5, k = blockIdx.x;
    const float* const p = a.part + (size_t) k * 8 * PR;
    float v[8], w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = p[j * PR + t];
    if (t < HC) {
        const float* const sq = a.ssg + (size_t) k * 8 + 2 * t;
        float ss = 0.0f;
        ss += sq[0]; ss += sq[1];
        const float r = rms_inv(ss, a.eps);
        if (a.has_inj) {
#pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = p[j * PR + LR + t];
        }
        rsv[t] = r;
        a.rs[(long long) k * a.srs + t] = r;
        a.mrs[(size_t) k * HC + t] = r;
    }
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float pv = 0.0f;
        pv += v[2 * c]; pv += v[2 * c + 1];
        sum = fmaf(rsv[c], pv, sum);
    }
    float dx;
    const int qv = lo_quant(sum, dx);
    a.mlq[(size_t) k * LR + t] = (int8_t) qv;
    if (lane == 0) a.mld[(size_t) k * 8 + b] = dx;
    if (a.has_inj && t < HC) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
            pv += w[2 * c]; pv += w[2 * c + 1];
            s = fmaf(rsv[c], pv, s);
        }
        a.inj_out[(long long) k * a.sio + t] = s;
    }
    done_trigger(a.trig);
#else
    (void) a;
#endif
}

// ============================================================ up
// Shared memory: the block's 128 matrix rows (4 streams x 32 columns, 272 bytes each: 256 codes, 8 scales), its norm weights, then per token the residual, the pending
// write, the low-rank codes and scales, rs, the gate of the pending write, the result.  The odd strides keep the lanes of a warp in different banks.
constexpr int kUpW = 128 * 272, kUpConst = kUpW + 512;
constexpr int kStR = 132, kStB = 36, kStQ = 272, kStD = 12, kStM = 36;   // floats (q: bytes) from token to token
__host__ __device__ constexpr int up_bytes(int T) { return kUpConst + T * ((kStR + kStB + kStD + HC + HC + kStM) * 4 + kStQ); }

#if STRATA_HC_READ_BODY
__device__ __forceinline__ void gr_mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// the b-th of the 8 scales of a row
template <int B>
__device__ __forceinline__ float scale_of(const uint4 d) {
    const uint32_t w = B < 2 ? d.x : B < 4 ? d.y : B < 6 ? d.z : d.w;
    return half_f(B & 1 ? w >> 16 : w & 0xffffu);
}

// the b-th of the 8 scales of a row, b a constant after unrolling
__device__ __forceinline__ float scale_at(const uint4 d, int b) {
    const uint32_t w = b < 2 ? d.x : b < 4 ? d.y : b < 6 ? d.z : d.w;
    return half_f(b & 1 ? w >> 16 : w & 0xffffu);
}

struct UpMem { uint8_t* w; float* wn; float* r; float* b; uint8_t* q; float* d; float* rs; float* gw; float* mix; };
__device__ __forceinline__ UpMem up_mem(uint8_t* sm, int T) {
    UpMem m;
    m.w = sm;
    m.wn = reinterpret_cast<float*>(sm + kUpW);
    m.r = reinterpret_cast<float*>(sm + kUpConst);
    m.b = m.r + T * kStR;
    m.q = reinterpret_cast<uint8_t*>(m.b + T * kStB);
    m.d = reinterpret_cast<float*>(m.q + T * kStQ);
    m.rs = m.d + T * kStD;
    m.gw = m.rs + T * HC;
    m.mix = m.gw + T * HC;
    return m;
}

// One lane of the product: column `cg * 8 + lane / 4` of all four streams for tokens t0 and t0 + 1, the pair of 32-blocks 2 KH, 2 KH + 1.
template <int KH>
__device__ __forceinline__ void up_pair(float (&cur)[HC][2], const uint8_t* const (&row)[HC], const uint4 (&dh)[HC], const UpMem& m, int n, int t0, int tig, int T) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int off = (2 * KH + j) * 32 + 4 * tig;
        const uint32_t b0 = n < T ? *reinterpret_cast<const uint32_t*>(m.q + n * kStQ + off) : 0u;
        const uint32_t b1 = n < T ? *reinterpret_cast<const uint32_t*>(m.q + n * kStQ + off + 16) : 0u;
        const float dx0 = t0 < T ? m.d[t0 * kStD + 2 * KH + j] : 0.0f, dx1 = t0 + 1 < T ? m.d[(t0 + 1) * kStD + 2 * KH + j] : 0.0f;
#pragma unroll
        for (int s = 0; s < HC; s += 2) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(row[s] + off), a2 = *reinterpret_cast<const uint32_t*>(row[s] + off + 16);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(row[s + 1] + off), a3 = *reinterpret_cast<const uint32_t*>(row[s + 1] + off + 16);
            int d[4] = {0, 0, 0, 0};
            gr_mma_s8(d, a0, a1, a2, a3, b0, b1);
            const float dw0 = j == 0 ? scale_of<2 * KH>(dh[s]) : scale_of<2 * KH + 1>(dh[s]);
            const float dw1 = j == 0 ? scale_of<2 * KH>(dh[s + 1]) : scale_of<2 * KH + 1>(dh[s + 1]);
            const float w00 = dw0 * dx0, w01 = dw0 * dx1, w10 = dw1 * dx0, w11 = dw1 * dx1;
            cur[s][0] = fmaf(w00, (float) d[0], j == 0 ? 0.0f : cur[s][0]);
            cur[s][1] = fmaf(w01, (float) d[1], j == 0 ? 0.0f : cur[s][1]);
            cur[s + 1][0] = fmaf(w10, (float) d[2], j == 0 ? 0.0f : cur[s + 1][0]);
            cur[s + 1][1] = fmaf(w11, (float) d[3], j == 0 ? 0.0f : cur[s + 1][1]);
        }
    }
}

__device__ __forceinline__ void up_body(const HcArgs& a, uint8_t* sm, int ub) {
    const int T = a.T, t = threadIdx.x, lane = t & 31, warp = t >> 5, NT = blockDim.x, NW = NT >> 5, d0 = ub * 32;
    const UpMem m = up_mem(sm, T);
    // before the wait: constants only.  Chunk i = four matrix rows = 32 Q8_0 blocks, stream i / 8, columns 4 (i % 8) ..
    for (int i = warp; i < 32; i += NW) {
        const uint8_t* src = a.wu + (size_t) ((i >> 3) * N + d0 + (i & 7) * 4) * 272;
        uint8_t* dst = m.w + i * 1088;
        cp16(dst + lane * 16, src + lane * 16);
        cp16(dst + (lane + 32) * 16, src + (lane + 32) * 16);
        if (lane < 4) cp16(dst + (lane + 64) * 16, src + (lane + 64) * 16);
    }
    if (t < 32) cp16(m.wn + t * 4, a.wn + (t >> 3) * N + d0 + (t & 7) * 4);
    cp_commit();
    wait_then_trigger(a.trig);

    // the second group of copies: the tokens' own data
    for (int i = t; i < T * 32; i += NT) cp16(m.r + (i >> 5) * kStR + (i & 31) * 4, a.R + (long long) (i >> 5) * a.sR + ((i >> 3) & 3) * N + d0 + (i & 7) * 4);
    if (a.apply)
        for (int i = t; i < T * 8; i += NT) cp16(m.b + (i >> 3) * kStB + (i & 7) * 4, a.bo + (long long) (i >> 3) * a.sbo + d0 + (i & 7) * 4);
    for (int i = t; i < T * 16; i += NT) cp16(m.q + (i >> 4) * kStQ + (i & 15) * 16, a.mlq + (size_t) i * 16);
    if (t < T * 2) cp16(m.d + (t >> 1) * kStD + (t & 1) * 4, a.mld + t * 4);
    if (t < T) cp16(m.rs + t * HC, a.mrs + t * HC);
    cp_commit();
    float gin = 0.0f;
    if (a.apply && t < T * HC) gin = a.inj[(long long) (t >> 2) * a.sinj + (t & 3)];

    auto weights_ready = [&]() {
        cp_wait<1>();
        __syncwarp();
        for (int i = warp; i < 32; i += NW) {
            uint8_t* const r = m.w + i * 1088 + (lane >> 3) * 272;
            spread32(m.w + i * 1088, r + (lane & 7) * 32, r + 256 + 2 * (lane & 7), lane);
            __syncwarp();
        }
    };
    weights_ready();
    if (a.apply && t < T * HC) m.gw[t] = 2.0f * sigmoid_f(gin / (float) HC);
    cp_wait<0>();
    __syncthreads();
    const int tg = warp >> 2, cg = warp & 3;
    if (tg * 8 < T) {
        const int g = lane >> 2, tig = lane & 3, col = cg * 8 + g, t0 = tg * 8 + 2 * tig, n = tg * 8 + g;
        const uint8_t* row[HC];
        uint4 dh[HC];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            row[s] = m.w + (s * 32 + col) * 272;
            dh[s] = *reinterpret_cast<const uint4*>(row[s] + 256);
        }
        float p0[HC][2], p1[HC][2], p2[HC][2], p3[HC][2], dot[HC][2];   // (each lane: column cg * 8 + g of the four streams, tokens t0 and t0 + 1)
        up_pair<0>(p0, row, dh, m, n, t0, tig, T);
        up_pair<1>(p1, row, dh, m, n, t0, tig, T);
        up_pair<2>(p2, row, dh, m, n, t0, tig, T);
        up_pair<3>(p3, row, dh, m, n, t0, tig, T);
#pragma unroll
        for (int s = 0; s < HC; ++s)
#pragma unroll
            for (int j = 0; j < 2; ++j) dot[s][j] = (p0[s][j] + p1[s][j]) + (p2[s][j] + p3[s][j]);
        const int d0 = again_bx() * 32;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tok = t0 + j;
            if (tok < T) {
                const float bv = a.apply ? m.b[tok * kStB + col] : 0.0f;
                float sum = 0.0f;
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    float rv = m.r[tok * kStR + s * 32 + col];
                    if (a.apply) {
                        rv = fmaf(bv, m.gw[tok * HC + s], rv);
                        a.R_out[(long long) tok * a.sRo + s * N + d0 + col] = rv;
                    }
                    sum += __fmul_rn(rv * m.wn[s * 32 + col] * m.rs[tok * HC + s], sigmoid_f(dot[s][j]));   // rounded before the sum, never one FMA
                }
                m.mix[tok * kStM + col] = sum / (float) HC;
            }
        }
    }
    __syncthreads();
    const int ub2 = again_bx(), lane2 = again_t() & 31;
    for (int tok = again_t() >> 5; tok < T; tok += NW) {
        const float xi = m.mix[tok * kStM + lane2];
        a.mixed[(long long) tok * a.smx + ub2 * 32 + lane2] = xi;
        if (a.q8 != nullptr) q81_store(xi, reinterpret_cast<Q81Out*>(a.q8 + (long long) tok * a.sq8) + ub2, lane2);
    }
}
#endif

template <bool BIG>
__global__ void __launch_bounds__(BIG ? 512 : 1024, 1) hc_up_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    extern __shared__ __align__(16) uint8_t sm[];
    up_body(a, sm, (int) blockIdx.x);
    done_trigger(a.trig);
#else
    (void) a;
#endif
}

#include "hc_read_big.cuh"

// ============================================================ launches
void scratch_layout(HcArgs& h, float* scratch) {   // 2164 floats a token of the 8192 the caller gives; everything a multiple of 16 bytes
    h.part = scratch;
    h.ssg = h.part + (size_t) h.T * 8 * PR;
    h.mrs = h.ssg + (size_t) h.T * 8;
    h.mld = h.mrs + (size_t) h.T * HC;
    h.mlq = reinterpret_cast<int8_t*>(h.mld + (size_t) h.T * 8);
}

template <int TG, bool MULTI, bool CL, bool BIG = false>
bool launch_down(const HcArgs& h, const Card& card, cudaStream_t s) {
    constexpr int kMax = down_bytes(TG, 32, CL);
    static bool done[64] = {};
    const auto k = hc_down_kernel<TG, MULTI, CL, BIG>;
    if (kMax > card.smem || !allow_smem(k, kMax, done)) return false;
    const int threads = MULTI ? 800 : TG > 4 ? 512 : 256;
    const dim3 grid((unsigned) (8 * (h.nrg + (h.has_inj ? 1 : 0))), (unsigned) h.nz);
    const size_t bytes = (size_t) down_bytes(TG, h.rows, CL);
    if constexpr (CL) {   // is there a group of units that holds 8 such blocks?
        cudaLaunchAttribute at[1]{};
        at[0].id = cudaLaunchAttributeClusterDimension;
        at[0].val.clusterDim.x = 8;
        at[0].val.clusterDim.y = 1;
        at[0].val.clusterDim.z = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3((unsigned) threads);
        cfg.dynamicSmemBytes = bytes;
        cfg.stream = s;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        int clusters = 0;
        if (cudaOccupancyMaxActiveClusters(&clusters, k, &cfg) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        if (clusters < 1) return false;
    }
    return launch(k, grid, threads, bytes, CL ? 8 : 1, s, h);
}
template <bool CL>
bool launch_down_any(const HcArgs& h, const Card& card, cudaStream_t s) {
    if (h.rounds > 1) {
        if constexpr (!CL) { if (h.tgr <= 6) return launch_down<6, true, false>(h, card, s); }   // (the 6-token forms with clusters would spill a register or two: 8 there)
        return launch_down<8, true, CL>(h, card, s);
    }
    switch (h.tgr) {
        case 1: return launch_down<1, false, CL>(h, card, s);
        case 2: return launch_down<2, false, CL>(h, card, s);
        case 3: return launch_down<3, false, CL>(h, card, s);
        case 4: return launch_down<4, false, CL>(h, card, s);
        case 5: case 6: return launch_down<CL ? 8 : 6, false, CL>(h, card, s);
        default: return launch_down<8, false, CL>(h, card, s);
    }
}
bool launch_down_128(const HcArgs& h, const Card& card, cudaStream_t s) {   // STRATA_HC_FAST=4, 5: one round of up to 8 tokens, clusters
    switch (h.tgr) {
        case 1: return launch_down<1, false, true, true>(h, card, s);
        case 2: return launch_down<2, false, true, true>(h, card, s);
        case 3: return launch_down<3, false, true, true>(h, card, s);
        case 4: return launch_down<4, false, true, true>(h, card, s);
        case 5: case 6: return launch_down<6, false, true, true>(h, card, s);
        default: return launch_down<8, false, true, true>(h, card, s);
    }
}
template <bool BIG>
bool launch_up(const HcArgs& h, const Card& card, cudaStream_t s) {
    constexpr int kMax = up_bytes(BIG ? 8 : 32);   // (BIG: 1 to 8 tokens only)
    static bool done[64] = {};
    const auto k = hc_up_kernel<BIG>;
    if (kMax > card.smem || !allow_smem(k, kMax, done)) return false;
    return launch(k, dim3((unsigned) UP_BLOCKS), h.T <= 4 ? 256 : 512, (size_t) up_bytes(h.T), 1, s, h);
}
}  // namespace
}  // namespace hcr

bool hc_read_q8(const FusedGrArgs* a, int n_tok, float* scratch, void* stream, bool* q8) {
    using namespace hcr;
    g_last = 0;
    static const int env_fast = env_int("STRATA_HC_FAST", 0), env_wide = env_int("STRATA_HC_WIDE", 0), env_rows = env_int("STRATA_HC_ROWS", 0), env_nz = env_int("STRATA_HC_NZ", 0);
    const int fast = g_fast >= 0 ? g_fast : env_fast, wide = g_wide >= 0 ? g_wide : env_wide;
    const int mode = n_tok < 1 || n_tok > 32 ? 0 : n_tok <= 8 ? fast : wide;
    if (mode < 1 || (n_tok <= 8 && mode < 3) || a == nullptr || a[0].q8_down == nullptr || a[0].q8_up == nullptr) return false;
    const Card card = card_of_current_device();
    if (card.state != 2) return false;
    HcArgs h;
    bool images = false;
    if (!pack_args(a, n_tok, scratch, h, images)) return false;   // (from here on h says what the read is)
    h.wd = a[0].q8_down;
    h.wu = a[0].q8_up;
    h.inj_bf = a[0].q8_inject == nullptr;
    h.wi = h.inj_bf ? reinterpret_cast<const uint8_t*>(a[0].w_inject) : a[0].q8_inject;
    if (!al16(h.wd) || !al16(h.wu) || !al16(h.wi)) return false;
    scratch_layout(h, scratch);
    const int want_rows = g_rows > 0 ? g_rows : env_rows, want_nz = g_nz > 0 ? g_nz : env_nz;
    const bool cluster = n_tok <= 8 || mode == 1;
    h.rows = cluster ? 32 : want_rows == 16 || want_rows == 32 ? want_rows : card.sms >= 100 ? 32 : 16;   // (a cluster finishes whole blocks of 32 low-rank values)
    h.nrg = LR / h.rows;
    h.nz = n_tok <= 8 ? 1 : want_nz == 1 || want_nz == 2 || want_nz == 4 ? want_nz : card.sms >= 140 ? 2 : 1;
    h.rounds = (n_tok + 8 * h.nz - 1) / (8 * h.nz);
    if (n_tok > 8 && h.nz * h.rounds > n_tok / 5) {   // 4 groups for 9 or 12 tokens would be too small to be worth it (and the kernels start at 5 a group)
        h.nz = std::min(h.nz, 2);
        h.rounds = (n_tok + 8 * h.nz - 1) / (8 * h.nz);
    }
    h.tgr = (n_tok + h.nz * h.rounds - 1) / (h.nz * h.rounds);
    const auto s = static_cast<cudaStream_t>(stream);
    if (n_tok <= 8) {
        // (no cluster fits: nothing was launched.  A failure behind the first launch has only written the scratch and rs, inject_out, which the engine writes again)
        bool ok = false;
        if (mode >= 4 && card.sms >= 100) {
            HcArgs b = h;
            if (mode >= 5 && n_tok >= 2) { b.nz = 2; b.tgr = (n_tok + 1) / 2; }
            ok = launch_down_128(b, card, s) && launch_up<true>(b, card, s);
            if (ok) g_last = mode >= 5 ? 5 : 4;
        }
        if (!ok) {
            ok = launch_down_any<true>(h, card, s) && launch_up<false>(h, card, s);
            if (ok) g_last = 3;
        }
        if (ok) *q8 = images;
        return ok;
    }
    const bool cl = cluster && launch_down_any<true>(h, card, s);
    bool ok = cl;
    if (mode >= 3 && launch_big_any(h, a, scratch, card, s, mode == 4)) { *q8 = images; g_last = mode == 4 ? 14 : 13; return true; }
    if (!ok) ok = launch_down_any<false>(h, card, s) && launch(hc_mid_kernel, dim3((unsigned) n_tok), 256, 0, 1, s, h);
    ok = ok && launch_up<false>(h, card, s);
    if (ok) { *q8 = images; g_last = cl ? 11 : 12; }
    return ok;
}
#else   // no CUDA, or one older than 12.3
bool hc_read_q8(const FusedGrArgs*, int, float*, void*, bool*) { return false; }
#endif

}  // namespace strata::kernels
