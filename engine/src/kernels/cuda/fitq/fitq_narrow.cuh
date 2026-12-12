// FITQ narrow decode driver (1-16 token rows): one-segment launches of fewer 128-row blocks than SMs, every code's ti
#pragma once
#include "fitq_gemv.cuh"

namespace tf_fitq {

constexpr int NARROW_WARPS = 8;     // warps a CTA (fitq_plan.zig narrow_warps)
constexpr int NARROW_CTA_KTS = 16;  // k-tiles a split at least for a whole-CTA unit (fitq_plan.zig narrow_cta_kts)
constexpr int NARROW_RING = 2;      // k-tiles a warp keeps in flight

struct HalfScope {
    static FQ_DEV int tid() { return threadIdx.x & 127; }
    static FQ_DEV void sync(int h) {
        if (h) asm volatile("bar.sync 2, 128;" ::: "memory");
        else asm volatile("bar.sync 1, 128;" ::: "memory");
    }
};

FQ_DEV int dealt(int at, int slot, int n) { return at + ((slot - at % n) % n + n) % n; }

// Timing hooks (a bench defines NARROW_PROBE(i) before including this header; engine builds compile them away): 0 CTA
#ifndef NARROW_PROBE
#define NARROW_PROBE(i)
#endif

// The driver's shared bytes: [8 warps][8 NT token rows][RSTR] int32 partials, then 3 flags (fitq.zig narrowShared).
__host__ __device__ constexpr int narrow_smem(int nt) { return NARROW_WARPS * 8 * nt * RSTR * 4 + 16; }

// One warp: block blk's k-tiles kt0, kt0 + kstep, .. < kt1 for NT n8 token tiles, P tiles in flight (register ring);
template <class Dec, int NT, int P>
FQ_DEV void narrow_warp(const Seg& s, int nt, int blk, int kt0, int kt1, int kstep, int lane, int* red) {
    constexpr int W = Dec::WORDS, WCH = W / 4;
    const int g = lane >> 2, t = lane & 3;
    int acc[FJ][NT][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[j][n][r] = 0;
    const int8_t* xp[NT];   // empty token slots read the zero row (unconditional loads)
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int slot = 8 * n + g;
        xp[n] = slot < nt ? s.xq + size_t(s.tok_in ? s.tok_in[slot] : slot) * s.ldx + 16 * t : fq_zero_x + 16 * t;
    }
    const uint4* wp = reinterpret_cast<const uint4*>(s.w) + size_t(blk) * s.kt * WCH * 32 + lane;
    if constexpr (std::is_same_v<Dec, T8>) {
        // Half-tile software-pipelined T8 (wh[2][32] = 64 regs instead of wd[2][64] = 128 regs -> 2x occupancy, 0 spills!)
        auto load_h = [&](int kt, int half, uint32_t (&wh)[32]) {
            const uint4* p = wp + (size_t(kt) * 16 + half * 8) * 32;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint4 v = ldg_stream16(p + c * 32);
                wh[4 * c] = v.x; wh[4 * c + 1] = v.y; wh[4 * c + 2] = v.z; wh[4 * c + 3] = v.w;
            }
        };
        auto load_x = [&](int kt, uint4 (&b)[NT]) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int slot = 8 * n + g;
                b[n] = (slot < nt) ? ldg_b16(xp[n] + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto comp_h = [&](int j0, const uint32_t (&wh)[32], const uint4 (&b)[NT]) {
#pragma unroll
            for (int f = 0; f < FF; ++f)
#pragma unroll
                for (int dj = 0; dj < 4; ++dj) {
                    uint32_t a[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = wh[REG(dj, f, i)];
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma_u8(acc[j0 + dj][n], a, f ? b[n].z : b[n].x, f ? b[n].w : b[n].y);
                }
        };
        uint32_t wh[2][32];
        uint4 bq[2][NT];
        if (kt0 < kt1) {
            load_h(kt0, 0, wh[0]);
            load_x(kt0, bq[0]);
#pragma unroll 1
            for (int kt = kt0; kt < kt1; kt += kstep) {
                load_h(kt, 1, wh[1]);
                comp_h(0, wh[0], bq[0]);
                const int kn = kt + kstep;
                if (kn < kt1) {
                    load_h(kn, 0, wh[0]);
                    load_x(kn, bq[1]);
                }
                comp_h(4, wh[1], bq[0]);
                if (kn < kt1) {
#pragma unroll
                    for (int n = 0; n < NT; ++n) bq[0][n] = bq[1][n];
                }
            }
        }
    } else {
        uint32_t wd[P][W];
        uint4 bq[P][NT];
        auto load = [&](int kt, uint32_t (&w)[W], uint4 (&b)[NT]) {
            const uint4* p = wp + size_t(kt) * WCH * 32;
#pragma unroll
            for (int c = 0; c < WCH; ++c) {
                const uint4 v = ldg_stream16(p + c * 32);
                w[4 * c] = v.x; w[4 * c + 1] = v.y; w[4 * c + 2] = v.z; w[4 * c + 3] = v.w;
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) b[n] = ldg_b16(xp[n] + kt * KSPAN);
        };
        auto compute = [&](const uint32_t (&w)[W], const uint4 (&b)[NT]) {
#pragma unroll
            for (int f = 0; f < FF; ++f)
#pragma unroll
                for (int j = 0; j < FJ; ++j) {
                    uint32_t a[4];
                    tile_regs<Dec>(w, j, f, a);
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma_u8(acc[j][n], a, f ? b[n].z : b[n].x, f ? b[n].w : b[n].y);
                }
        };
#pragma unroll
        for (int i = 0; i + 1 < P; ++i)
            if (kt0 + i * kstep < kt1) load(kt0 + i * kstep, wd[i], bq[i]);
#pragma unroll 1
        for (int kt = kt0; kt < kt1; kt += P * kstep) {
#pragma unroll
            for (int i = 0; i < P; ++i) {
                const int k = kt + i * kstep;
                if (k < kt1) {
                    const int kn = k + (P - 1) * kstep;
                    if (kn < kt1) load(kn, wd[(i + P - 1) % P], bq[(i + P - 1) % P]);
                    compute(wd[i], bq[i]);
                }
            }
        }
    }
    // lane's sums of token column 8 n + 2 t + c: matrix rows 16 g + 2 j + b = acc[j][n][2 b + c]; columns >= nt unrea
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c;
            if (col >= nt) continue;
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(red + col * RSTR + ((16 * g + 4 * q) ^ rsw(col))) =
                    make_int4(acc[2 * q][n][c], acc[2 * q][n][2 + c], acc[2 * q + 1][n][c], acc[2 * q + 1][n][2 + c]);
        }
}

// Lane's int32 sums of token row n (rows 4 lane .. 4 lane + 3 of the block) over the unit's WPC warp planes, in order
template <int WPC, int PL> FQ_DEV int4 plane_sum(const int* red, int n, int lane) {
    int4 v = make_int4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < WPC; ++k) {
        const int4 p = *reinterpret_cast<const int4*>(red + k * PL + n * RSTR + ((4 * lane) ^ rsw(n)));
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }
    return v;
}

// A unit's sums done: the scope's WPC warp planes summed in order, then (one split) the epilogue, or (nks splits) thi
template <int VAR, int NT, int WPC, class Scope>
FQ_DEV void narrow_end(const Seg& s, int nt, int blk, int ks, const int* red, unsigned* flag, int h) {
    constexpr int PL = 8 * NT * RSTR;
    const auto tid = Scope::tid();
    const int w = tid >> 5, lane = tid & 31, nks = s.nks;
    const size_t at = size_t(blk) * 128 + 4 * lane, slot = size_t(TOKPAD) * s.n128;
    if (nks == 1) {
        for (int n = w; n < nt; n += WPC) {
            const int4 v = plane_sum<WPC, PL>(red, n, lane);
            if constexpr (VAR == V_ACC) *reinterpret_cast<int4*>(s.acc + size_t(n) * s.n128 + at) = v;
            else epi_a8(s, blk, n, s.tok_in ? s.tok_in[n] : n, lane, v);
        }
        return;
    }
    for (int n = w; n < nt; n += WPC) st_cg4(s.acc + ks * slot + size_t(n) * s.n128 + at, plane_sum<WPC, PL>(red, n, lane));
    Scope::sync(h);
    NARROW_PROBE(3);
    if (tid == 0) *flag = arrive_acq_rel(s.cnt + blk, 1u) == unsigned(nks - 1) ? 1u : 0u;
    Scope::sync(h);
    NARROW_PROBE(4);
    if (*flag) {
        for (int n = w; n < nt; n += WPC) {
            int* p0 = s.acc + size_t(n) * s.n128 + at;
            int4 v = ld_cg4(p0), q = ld_cg4(p0 + slot);
            for (int k = 2; k < nks; ++k) {
                const int4 r = ld_cg4(p0 + k * slot);
                v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
                q = r;
            }
            v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
            if constexpr (VAR == V_ACC) st_cg4(p0, v);
            else epi_a8(s, blk, n, s.tok_in ? s.tok_in[n] : n, lane, v);
        }
        if (tid == 0) s.cnt[blk] = 0;
        NARROW_PROBE(5);
    }
}

// One unit (128-row block x K split ks of nks) by the scope's WPC warps.
template <class Dec, int VAR, int NT, int WPC, class Scope>
FQ_DEV void narrow_unit(const Seg& s, int nt, int lu, int* red, unsigned* flag, int h) {
    constexpr int PL = 8 * NT * RSTR;
    const auto tid = Scope::tid();
    const int w = tid >> 5, lane = tid & 31;
    const int ks = lu % s.nks, blk = lu / s.nks;
    const int kt0 = ks * s.kts, kt1 = min(s.kt, kt0 + s.kts);
    NARROW_PROBE(1);
    narrow_warp<Dec, NT, NARROW_RING>(s, nt, blk, kt0 + w, kt1, WPC, lane, red + w * PL);
    Scope::sync(h);
    NARROW_PROBE(2);
    narrow_end<VAR, NT, WPC, Scope>(s, nt, blk, ks, red, flag, h);
    Scope::sync(h);   // red and flag are reused by the scope's next unit
}

// The segment's units on the persistent 8-warp CTAs, in the mode of its own split: dealt round-robin over CTAs, or ov
template <class Dec, int VAR, int NT>
FQ_DEV void narrow_walk(const Seg& g, int rows, int* red, unsigned* flag, int h) {
    const int nt = rows > 0 ? rows : g.ntok, end = g.unit0 + g.units;
    if (g.kts >= NARROW_CTA_KTS) {
        for (int u = dealt(g.unit0, blockIdx.x, gridDim.x); u < end; u += gridDim.x)
            narrow_unit<Dec, VAR, NT, NARROW_WARPS, CtaScope>(g, nt, u - g.unit0, red, flag, 0);
    } else {
        for (int u = dealt(g.unit0, blockIdx.x + h * gridDim.x, 2 * gridDim.x); u < end; u += 2 * gridDim.x)
            narrow_unit<Dec, VAR, NT, NARROW_WARPS / 2, HalfScope>(g, nt, u - g.unit0, red + h * (NARROW_WARPS / 2) * 8 * NT * RSTR, flag + 1 + h, h);
    }
}

// The launch's one segment's units; rows > 0 overrides ntok; NT 1 (<= 8 rows) or 2. The segment is the kernel's param
template <class Dec, int VAR, int NT>
FQ_DEV void narrow_body(const Seg& seg, int rows) {
    extern __shared__ int4 dec_sm[];
    int* red = reinterpret_cast<int*>(dec_sm);
    unsigned* flag = reinterpret_cast<unsigned*>(red + NARROW_WARPS * 8 * NT * RSTR);
    NARROW_PROBE(0);
    narrow_walk<Dec, VAR, NT>(seg, rows, red, flag, threadIdx.x >> 7);
    NARROW_PROBE(7);
}

// 16-row eighth-block plain8 narrow decode (always nks=1: zero global Split-K, zero atomics, 0-bit exact!).
// Grid: (8 * (n128 / 128), 1, 1), Block: WPC * 32 (256 or 512), SMEM: WPC * 8 * NT * 20 * 4 bytes.
// Requires s.bo <= 1 && s.osign == nullptr (no output Hadamard rotation).
template <int WPC, int NT>
FQ_DEV void narrow_plain8_q16_body(const Seg& s, int rows) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int nt = rows > 0 ? rows : s.ntok;
    const int eb = blockIdx.x;
    const int blk = eb >> 3;
    const int j = eb & 7;

    int acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0;

    const int8_t* xp[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int slot = 8 * n + g;
        xp[n] = (slot < nt) ? (s.xq + size_t(s.tok_in ? s.tok_in[slot] : slot) * s.ldx + 16 * t) : (fq_zero_x + 16 * t);
    }
    const uint4* wp = reinterpret_cast<const uint4*>(s.w) + size_t(blk) * s.kt * 16 * 32 + j * 2 * 32 + lane;

    auto load_w = [&](int kt, uint32_t (&we)[8]) {
        const uint4* p = wp + size_t(kt) * 16 * 32;
        const uint4 v0 = ldg_stream16(p);
        const uint4 v1 = ldg_stream16(p + 32);
        we[0] = v0.x; we[1] = v0.y; we[2] = v0.z; we[3] = v0.w;
        we[4] = v1.x; we[5] = v1.y; we[6] = v1.z; we[7] = v1.w;
    };
    auto load_x = [&](int kt, uint4 (&b)[NT]) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int slot = 8 * n + g;
            b[n] = (slot < nt) ? ldg_b16(xp[n] + kt * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto comp = [&](const uint32_t (&we)[8], const uint4 (&b)[NT]) {
#pragma unroll
        for (int f = 0; f < FF; ++f) {
            uint32_t a[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = we[REG(0, f, i)];
#pragma unroll
            for (int n = 0; n < NT; ++n) mma_u8(acc[n], a, f ? b[n].z : b[n].x, f ? b[n].w : b[n].y);
        }
    };

    uint32_t we0[8], we1[8];
    uint4 b0[NT], b1[NT];
    int kt = w;
    if (kt < s.kt) {
        load_w(kt, we0);
        load_x(kt, b0);
#pragma unroll 1
        while (kt < s.kt) {
            const int kn1 = kt + WPC;
            if (kn1 < s.kt) { load_w(kn1, we1); load_x(kn1, b1); }
            comp(we0, b0);
            if (kn1 >= s.kt) break;
            const int kn2 = kn1 + WPC;
            if (kn2 < s.kt) { load_w(kn2, we0); load_x(kn2, b0); }
            comp(we1, b1);
            kt = kn2;
        }
    }

    extern __shared__ int q16_sm[];
    constexpr int STR = 20;
    constexpr int PL = 8 * NT * STR;
    int* my_red = q16_sm + w * PL;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = 8 * n + 2 * t + c;
            if (col >= nt) continue;
            *reinterpret_cast<int2*>(my_red + col * STR + 2 * g) = make_int2(acc[n][c], acc[n][2 + c]);
        }
    __syncthreads();

    for (int n = w; n < nt; n += WPC) {
        if (lane < 8) {
            int2 v = make_int2(0, 0);
#pragma unroll
            for (int k = 0; k < WPC; ++k) {
                const int2 p = *reinterpret_cast<const int2*>(q16_sm + k * PL + n * STR + 2 * lane);
                v.x += p.x;
                v.y += p.y;
            }
            const int r0 = blk * 128 + 16 * lane + 2 * j;
            if (r0 < s.N) {
                const int xr = s.tok_in ? s.tok_in[n] : n;
                const float cx = fmul(s.c, i2f(s.xsum[xr]));
                const float mg = fmul(s.xamax[xr], s.g);
                const uint32_t sv = *reinterpret_cast<const uint32_t*>(s.srow + r0);
                const float z0 = epi_z(v.x, cx, mg, uint16_t(sv));
                const float z1 = epi_z(v.y, cx, mg, uint16_t(sv >> 16));
                *reinterpret_cast<uint32_t*>(s.out + size_t(n) * s.ldo + r0) =
                    uint32_t(f2bf_bits(z0)) | (uint32_t(f2bf_bits(z1)) << 16);
            }
        }
    }
}

}  // namespace tf_fitq
