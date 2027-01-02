// src/prefill/moe_pp890_gen.inc - the tile-configurable form of iq3s_kernel (included at the end of moe_pp890.cuh, inside namespace pp890).
//
// Cfg<WM, WN, TM, TN, BK, NBUF>: WM x WN waves, a wave owns TM x TN WMMA tiles (16 weight rows x 16 routed rows each), so a block is
// BM = 16 WM TM weight rows x TP = 16 WN TN routed rows; K in stages of BK (32 or 64) with NBUF LDS buffers (2: one barrier a stage,
// the next stage's decode overlaps the matrix products).  A unit = one 32-weight sub-block of one row: each thread decodes one unit
// (or a part of it when there are more threads than units, Dec::CAN_SPLIT).
//
// Dec = the weight format's policy (a 256-value superblock of BS bytes, 8 sub-blocks of 32):
//   TAB_BYTES                        bytes of the LDS tables (grid, signs)
//   static void setup(uint8_t* tab, int tid, int nt)         fill them (all threads, before the first barrier)
//   struct Raw; static Raw load(const uint8_t* block, int ib)  the sub-block's raw words (global loads)
//   template <int NLG> static void decode(const Raw&, int l0, const uint8_t* tab, uint32_t (&hw)[4 NLG])   8-weight groups [l0, l0 + NLG) as FP16 pairs
//   CAN_SPLIT: decode() takes NLG < 4 (the sub-block shared by threads)
struct Iq3sDec {
    static constexpr int BS = 110, TAB_BYTES = 512 * 8 + 16 * 8;
    static constexpr bool CAN_SPLIT = true;
    struct Raw { uint32_t w0, w1, w2, d, qh, sc; };
    static __device__ __forceinline__ void setup(uint8_t* tab, int tid, int nt) {
        uint2* sgrid = reinterpret_cast<uint2*>(tab);
        uint2* ssign = sgrid + 512;
        const uint32_t* gs = (const uint32_t*) PP890_IQ3S_GRID;
        for (int i = tid; i < 512; i += nt) {
            const uint32_t g = gs[i];
            const h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
            const h2 hi2 = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
            sgrid[i] = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi2));
        }
        if (tid < 16) ssign[tid] = make_uint2((tid & 1) * 0x8000u | ((tid >> 1) & 1) * 0x80000000u, ((tid >> 2) & 1) * 0x8000u | ((tid >> 3) & 1) * 0x80000000u);
    }
    static __device__ __forceinline__ Raw load(const uint8_t* bp, int ib) {
        Raw r;
        r.w0 = ld32(bp + 2 + 8 * ib);
        r.w1 = ld32(bp + 6 + 8 * ib);
        r.w2 = ld32(bp + 74 + 4 * ib);
        r.d = ld16(bp);
        r.qh = bp[66 + ib];
        r.sc = (bp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
        return r;
    }
    template <int NLG>
    static __device__ __forceinline__ void decode(const Raw& r, int l0, const uint8_t* tab, uint32_t (&hw)[4 * NLG]) {
        const uint2* sgrid = reinterpret_cast<const uint2*>(tab);
        const uint2* ssign = sgrid + 512;
        const float s = (float) __builtin_bit_cast(_Float16, (unsigned short) r.d) * (float) (1 + 2 * r.sc);
        const h2 sc = {(_Float16) s, (_Float16) s};
        const h2 z2 = {(_Float16) 0.0f, (_Float16) 0.0f};
#pragma unroll
        for (int j = 0; j < NLG; ++j) {
            const int l = l0 + j;
            const uint32_t wq = (l >> 1) ? r.w1 : r.w0;
            const int sh = 16 * (l & 1);
            const uint32_t i0 = ((wq >> sh) & 255u) | ((r.qh << (8 - 2 * l)) & 256u);
            const uint32_t i1 = ((wq >> (sh + 8)) & 255u) | ((r.qh << (7 - 2 * l)) & 256u);
            const uint32_t sg = (r.w2 >> (8 * l)) & 255u;
            const uint2 a = sgrid[i0], b = sgrid[i1];
            const uint2 sa = ssign[sg & 15u], sb = ssign[sg >> 4];
            hw[4 * j + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, a.x ^ sa.x) * sc + z2);
            hw[4 * j + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, a.y ^ sa.y) * sc + z2);
            hw[4 * j + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, b.x ^ sb.x) * sc + z2);
            hw[4 * j + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, b.y ^ sb.y) * sc + z2);
        }
    }
};

template <int WM_, int WN_, int TM_, int TN_, int BK_, int NBUF_>
struct Cfg {
    static constexpr int WM = WM_, WN = WN_, TM = TM_, TN = TN_, BK = BK_, NBUF = NBUF_;
    static constexpr int NT = WM * WN * 32;
    static constexpr int BMr = WM * TM * 16;          // weight rows of a block
    static constexpr int TPr = WN * TN * 16;          // routed rows of a block
    static constexpr int LDK = BK + 8;                // halves a LDS row
    static constexpr int TPI = TPr / kTileRows;       // 64-row tiles an item takes
    static constexpr int NSUB = BK / 32;              // sub-blocks of a row in a stage
    static constexpr int UNITS = BMr * NSUB;          // decode units of a stage
    static constexpr int SPLIT = NT >= UNITS ? NT / UNITS : 1;   // threads on a unit
    static constexpr int UPT = NT >= UNITS ? 1 : UNITS / NT;     // units of a thread
    static constexpr int NLG = 4 / SPLIT;             // 8-weight groups of a thread in its unit
    static constexpr int BQ = BK / 8;                 // uint4 of a token row in a stage
    static constexpr int BPT = TPr * BQ / NT;         // activation uint4 a thread copies a stage
    static constexpr int TILE_HALVES = (BMr + TPr) * LDK;
    static constexpr int LDS_BYTES = NBUF * TILE_HALVES * 2;
    static_assert(TPr % kTileRows == 0 && BK % 32 == 0 && (BK == 32 || BK == 64), "tile shape");
    static_assert(NT >= UNITS ? NT % UNITS == 0 && (SPLIT == 1 || SPLIT == 2 || SPLIT == 4) : UNITS % NT == 0, "decode units");
    static_assert(TPr * BQ % NT == 0, "activation copy");
    static_assert(NBUF == 1 || NBUF == 2, "buffers");
};

// DIAG (microbench only): 1 = no weight decode (the matrix products read whatever the weight tile holds), 2 = no matrix products, 3 = no activation loads, 4 = no epilogue
template <class C, class Dec, bool GU, bool D16, int DIAG = 0>
__global__ void __launch_bounds__(C::NT) gen_kernel(const Batch b, const NativeGeom geo, const Tables tb, const _Float16* __restrict__ act,
                                                          const int32_t* __restrict__ src, _Float16* __restrict__ out, float* __restrict__ dm) {
#if PP890_W11
    constexpr int NT = C::NT, BM_ = C::BMr, TP_ = C::TPr, LDK = C::LDK, BK = C::BK, NBUF = C::NBUF;
    constexpr int KD = GU ? kMoeEmbd : kMoeFF;
    constexpr int NS = KD / BK;
    constexpr int NFB = (GU ? GU_ROWS : D_ROWS) / BM_;
    constexpr int SUBS_PER_BLOCK = 256 / BK;   // stages of one 256-value block
    __shared__ __align__(32) _Float16 smem[NBUF * C::TILE_HALVES];
    __shared__ __align__(16) uint8_t stab[Dec::TAB_BYTES];
    __shared__ int srow[TP_];
    __shared__ int spp[kMaxBatch + 1];
    static_assert(C::LDS_BYTES + Dec::TAB_BYTES + 4 * TP_ + 4 * (kMaxBatch + 1) <= 65536, "LDS of a block");
    static_assert(Dec::CAN_SPLIT || C::SPLIT == 1, "this format decodes a whole sub-block a thread");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % C::WM, wn = wave / C::WM, l16 = lane & 15, hi = lane >> 4;
    Dec::setup(stab, tid, NT);
    const int ne = b.e1 - b.e0;
    for (int i = tid; i < ne; i += NT) spp[i + 1] = (tb.ts[b.e0 + i + 1] - tb.ts[b.e0 + i] + C::TPI - 1) / C::TPI;
    bar();
    if (tid == 0) {
        spp[0] = 0;
        for (int i = 1; i <= ne; ++i) spp[i] += spp[i - 1];
    }
    bar();
    const int nwork = spp[ne] * NFB;
    // the decode units of this thread
    const int upos = tid / C::SPLIT, part = tid % C::SPLIT;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int p = w / NFB, fb = w % NFB;
        int lo = 0, hi2 = ne - 1;
        while (lo < hi2) {
            const int mid = (lo + hi2 + 1) >> 1;
            if (spp[mid] <= p) lo = mid; else hi2 = mid - 1;
        }
        const int t = tb.ts[b.e0 + lo] + C::TPI * (p - spp[lo]);
        const int2 tl = tb.tiles[t];
        const int e = tl.x, row0 = tl.y, nrows = min(TP_, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        bar();
        for (int i = tid; i < TP_; i += NT) {
            const int r = row0 + min(i, nrows - 1);
            srow[i] = GU ? src[r] : r;
        }
        bar();
        // weight rows of this thread's units
        const uint8_t* wrow[C::UPT];
        int usub[C::UPT], urow[C::UPT];
#pragma unroll
        for (int i = 0; i < C::UPT; ++i) {
            const int u = upos + i * (NT / C::SPLIT);
            const int row = u / C::NSUB;
            urow[i] = row;
            usub[i] = u % C::NSUB;
            wrow[i] = GU ? blob + ((row & 1) ? geo.up_off : 0) + (size_t) (fb * (BM_ / 2) + (row >> 1)) * geo.gu_row
                         : blob + geo.down_off + (size_t) (fb * BM_ + row) * geo.d_row;
        }
        // activation copy: thread copies BPT uint4 of the stage: token row ar, uint4 column ac
        const uint4* bsrc[C::BPT];
        int bdst_off[C::BPT];
#pragma unroll
        for (int i = 0; i < C::BPT; ++i) {
            const int idx = tid + i * NT;
            const int ar = idx / C::BQ, ac = idx % C::BQ;
            bsrc[i] = reinterpret_cast<const uint4*>(act + (size_t) srow[ar] * KD) + ac;
            bdst_off[i] = ar * LDK + 8 * ac;
        }
        typename Dec::Raw raw[C::UPT];
        uint4 bv[C::BPT];
        auto issue = [&](int s) {
            const int ibase = (s % SUBS_PER_BLOCK) * C::NSUB;
#pragma unroll
            for (int i = 0; i < C::UPT; ++i) raw[i] = Dec::load(wrow[i] + (s / SUBS_PER_BLOCK) * Dec::BS, ibase + usub[i]);
#pragma unroll
            for (int i = 0; i < C::BPT; ++i) { if constexpr (DIAG == 3) bv[i] = make_uint4(0u, 0u, 0u, 0u); else bv[i] = bsrc[i][(size_t) s * (BK / 8)]; }
        };
        auto commit = [&](int buf) {
            _Float16* wt = smem + buf * C::TILE_HALVES;
            _Float16* bt = wt + BM_ * LDK;
#pragma unroll
            for (int i = 0; i < C::UPT; ++i) {
                if constexpr (DIAG != 1) {
                    uint32_t hw[4 * C::NLG];
                    Dec::template decode<C::NLG>(raw[i], part * C::NLG, stab, hw);
                    uint4* d = reinterpret_cast<uint4*>(wt + urow[i] * LDK + usub[i] * 32 + part * C::NLG * 8);
#pragma unroll
                    for (int k = 0; k < C::NLG; ++k) d[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
                }
            }
#pragma unroll
            for (int i = 0; i < C::BPT; ++i) *reinterpret_cast<uint4*>(bt + bdst_off[i]) = bv[i];
        };
        f8 acc[C::TM][C::TN];
#pragma unroll
        for (int mt = 0; mt < C::TM; ++mt)
#pragma unroll
            for (int nt = 0; nt < C::TN; ++nt) acc[mt][nt] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        const int ncol_all = (nrows - C::TN * 16 * wn + 15) >> 4;   // 16-row groups of this wave's tokens in use
        const bool on = ncol_all > 0;
        const int ncol = min(C::TN, ncol_all);
        auto compute = [&](int buf) {
            if constexpr (DIAG == 2) return;
            if (!on) return;
            const _Float16* wt = smem + buf * C::TILE_HALVES;
            const _Float16* bt = wt + BM_ * LDK;
#pragma unroll
            for (int q = 0; q < BK / 16; ++q) {
                h16x16 A[C::TM];
#pragma unroll
                for (int mt = 0; mt < C::TM; ++mt) A[mt] = ld_frag(wt + (C::TM * 16 * wm + 16 * mt + l16) * LDK + 16 * q);
                if (ncol == C::TN) {
#pragma unroll
                    for (int nt = 0; nt < C::TN; ++nt) {
                        const h16x16 B = ld_frag(bt + (C::TN * 16 * wn + 16 * nt + l16) * LDK + 16 * q);
#pragma unroll
                        for (int mt = 0; mt < C::TM; ++mt) acc[mt][nt] = wmma(A[mt], B, acc[mt][nt]);
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < C::TN; ++nt) {
                        if (nt < ncol) {
                            const h16x16 B = ld_frag(bt + (C::TN * 16 * wn + 16 * nt + l16) * LDK + 16 * q);
#pragma unroll
                            for (int mt = 0; mt < C::TM; ++mt) acc[mt][nt] = wmma(A[mt], B, acc[mt][nt]);
                        }
                    }
                }
            }
        };
        issue(0);
        commit(0);
        if constexpr (NBUF == 2) {
            bar();
#pragma unroll 1
            for (int s = 0; s < NS; ++s) {
                if (s + 1 < NS) issue(s + 1);
                compute(s & 1);
                if (s + 1 < NS) commit((s + 1) & 1);
                bar();
            }
        } else {
            if (NS > 1) issue(1);
#pragma unroll 1
            for (int s = 0; s < NS; ++s) {
                bar();
                compute(0);
                if (s + 1 < NS) {
                    bar();
                    commit(0);
                    if (s + 2 < NS) issue(s + 2);
                }
            }
        }
        if (!on) continue;
        if constexpr (DIAG == 4) {   // no epilogue: keep the products alive with one conditional store
            float sdiag = 0.f;
#pragma unroll
            for (int mt = 0; mt < C::TM; ++mt)
#pragma unroll
                for (int nt = 0; nt < C::TN; ++nt) sdiag += acc[mt][nt][0] + acc[mt][nt][7];
            if (sdiag == 12345.678f) out[0] = (_Float16) sdiag;
            continue;
        }
        if constexpr (GU) {
#pragma unroll
            for (int mt = 0; mt < C::TM; ++mt)
#pragma unroll
                for (int nt = 0; nt < C::TN; ++nt) {
                    float hv[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float up = __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(acc[mt][nt][i]), __float_as_int(acc[mt][nt][i]),
                                                                                   0x76543210u, 0xfedcba98u, false, false));
                        const float gt = acc[mt][nt][i];
                        hv[i] = gt / (1.0f + __expf(-gt)) * up;
                    }
                    const int r = C::TN * 16 * wn + 16 * nt + l16;
                    if (hi == 0 && r < nrows) {
                        uint32_t hw[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) hw[j] = pack_h2(fminf(fmaxf(hv[2 * j], -65504.0f), 65504.0f), fminf(fmaxf(hv[2 * j + 1], -65504.0f), 65504.0f));
                        *reinterpret_cast<uint4*>(out + (size_t) (row0 + r) * kMoeFF + fb * (BM_ / 2) + C::TM * 8 * wm + 8 * mt) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
                    }
                }
        } else {
#pragma unroll
            for (int mt = 0; mt < C::TM; ++mt)
#pragma unroll
                for (int nt = 0; nt < C::TN; ++nt) {
                    const int r = C::TN * 16 * wn + 16 * nt + l16;
                    if (r < nrows) {
                        const size_t col = (size_t) fb * BM_ + C::TM * 16 * wm + 16 * mt + hi;
                        if constexpr (D16) {
                            _Float16* d16p = reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + col;
#pragma unroll
                            for (int i = 0; i < 8; ++i) d16p[2 * i] = (_Float16) fminf(fmaxf(acc[mt][nt][i], -65504.0f), 65504.0f);
                        } else {
                            float* d = dm + (size_t) (row0 + r) * kMoeEmbd + col;
#pragma unroll
                            for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
                        }
                    }
                }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}
