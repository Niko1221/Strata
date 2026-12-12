// src/q4lite/q4_moe_i8_dev.inc - int8 tensor-core tile body of the prefill kernels (lane Q4-PREFILL, 0.2.27).  Included by q4_moe.cu inside its anonymous namespace, right after k_tc_dense.
//
// The same tile as tc_body (64 weight rows x TN tokens, one 64-weight group per step, scale per group in fp32), with the arithmetic on the INTEGER tensor cores:
//   weights    decoded to int8 in shared memory.  Codes 1, 7, 8 are signed bytes already (unpack8); the unsigned-bit codes 3..6 become the doubled odd integers 2q - (2^b - 1) (|.| <= 63), the group scale
//              carries the 1/2 (kHalfScale), exactly like decode8_int did for fp16.  So the weights are exact in int8 and the codec is not approximated at all.
//   activations the float activation of a 64-group is cut into NS int8 slices (k_split_act_i8): u = x * 127 / amax, q1 = rint(u), q2 = rint((u - q1) * 254);  x ~ amax * (q1 * 254 + q2) / (127 * 254)
//              (NS = 2, about 15 bits of the group maximum; NS = 1 keeps q1 only: 7 bits).
//   mma.sync.m16n8k32 s8 x s8 -> s32 (sm_80+): the int32 group sum of slice 1 is multiplied by 254 in the accumulator and slice 2 is added, so one I2F + the two scale multiplies per output and group.
//   |dot| <= 64 * 127 * 128 * 254 < 2^31 for every code, so the int32 combination cannot overflow.
// CUDA below sm_80: not launched.  HIP (gfx11 / gfx12 wave32): the same tile on v_wmma_i32_16x16x16_iu8 (tc8_body, HIP branch below): one 16 x 16 x 16 step a k16 slice of the group, int32 accumulators
// (accumulator element i of a lane = row dk::wmma_row_of(i, lane), token lane & 15), the activation slices as int8 tiles in LDS, the weights decoded straight from global memory like the fp16 HIP tile.
constexpr int kI8Ld = 80;   // bytes per row of the int8 weight / activation tiles (64 values + 16 pad: ldmatrix rows 80 B apart are bank-conflict free)
// Q4I8_NST is the default template argument of the CUDA and the HIP k_tc8 / k_tc8_dense (only the CUDA tile reads it), so it is defined for both builds.
#ifndef Q4I8_NST
#define Q4I8_NST 1   // staging buffers of the weight superblock: 1 = single (the S8_K dense tile 50 -> 33 KB, so 3 resident blocks an SM on a 100 KB card instead of 2; the experts 3-4 instead of 2-3), 2 = double buffered (the next superblock's cp.async overlaps the tile).  Bit-identical results; Ultra, 5090: +14 % prompt speed with 1
#endif

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ void mma16832_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#endif

// 8 weights of unpack8 (bytes: signed ints for codes 1, 7, 8; unsigned bit patterns q for 3..6) -> 8 int8 weights: q for the signed codes, 2q - (2^b - 1) for 3..6 (borrow-free: 2q + 128 - M stays below 256)
template <int C>
__device__ __forceinline__ uint2 i8_decode8(uint32_t w0, uint32_t w1) {
    if constexpr (code_signed(C)) {
        return make_uint2(w0, w1);
    } else {
        constexpr uint32_t M = C == 2 ? 3u : C == 3 ? 7u : C == 4 ? 15u : C == 5 ? 31u : 63u;
        constexpr uint32_t Kc = (0x80u - M) * 0x01010101u;
        return make_uint2(((w0 << 1) + Kc) ^ 0x80808080u, ((w1 << 1) + Kc) ^ 0x80808080u);
    }
}

#ifndef Q4I8_SKIP
#define Q4I8_SKIP 0   // development: bit 0 no mma, 1 no decode, 2 no scale step, 3 no activation loads (timing experiments: the results are wrong)
#endif
#ifdef Q4I8_PROF   // development only: per-phase cycle counters of thread 0 of every block (printed by dense_release)
__device__ unsigned long long g_i8prof[32];
#define P_INIT() long long p_t = clock64(); const long long p_t0 = p_t; const int p_b = pairs ? 0 : 16
#define P_MARK(i) do { if (threadIdx.x == 0) { const long long n_ = clock64(); atomicAdd(&g_i8prof[p_b + (i)], (unsigned long long)(n_ - p_t)); p_t = n_; } } while (0)
#define P_END() do { if (threadIdx.x == 0) { atomicAdd(&g_i8prof[p_b + 8], 1ull); atomicAdd(&g_i8prof[p_b + 9], (unsigned long long)(clock64() - p_t0)); } } while (0)
#else
#define P_INIT()
#define P_MARK(i)
#define P_END()
#endif

constexpr int tc8_ns(int mode) { return mode == 1 ? 1 : 2; }   // mode (g_pf_i8_*): 1 = one int8 slice, 2 = two slices (the default of the flag)

#if !defined(STRATA_USE_HIP)
// The staged superblock of 64 rows, like TcStage / tc_stage_issue / tc_stage_row of the fp16 kernels but with an ODD row stride in words: the decode reads one byte a lane from 16 rows, and S1.5's 16-word rows
// (58 B + 6) put all of them on two shared-memory banks (an 8-way conflict on every decode load).
template <int C, bool CP16 = false>
struct Tc8Stage {
    static constexpr int kB = sb_bytes(C);
    static constexpr int kNwReal = (kB + 3 + 3) / 4;
    static constexpr int kNw = kNwReal | 1;   // row stride in words (odd: the 32 lanes of a decode load fall on distinct banks)
    static constexpr int kN16 = (kB + 15 + 15) / 16;
    static constexpr int kN16Stride = kN16 | 1;   // odd multiple of 16B: 16B aligned for cp.async.cg 16 + spread across banks
    static constexpr int kRowBytes = CP16 ? (kN16Stride * 16) : (kNw * 4);
    static constexpr int kBytes = ((64 * kRowBytes) + 127) / 128 * 128;
};
__device__ __forceinline__ void tc8_cp16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<unsigned>(__cvta_generic_to_shared(smem_dst))), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}
template <int C, bool CP16 = false>
__device__ __forceinline__ void tc8_stage_issue(uint8_t* stage, const uint8_t* wbase, int row0, int rows, int nsb, int sb, int tid) {
    constexpr int B = Tc8Stage<C, CP16>::kB;
    if constexpr (CP16) {
        constexpr int N16 = Tc8Stage<C, true>::kN16, STR = Tc8Stage<C, true>::kN16Stride;
        for (int i = tid; i < 64 * N16; i += 128) {
            const int r = i / N16, w = i - r * N16;
            const int gr = row0 + r < rows ? row0 + r : row0;
            const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(gr) * nsb * B + static_cast<size_t>(sb) * B);
            if (w * 16 < static_cast<int>(ua & 15) + B) tc8_cp16(stage + (r * STR + w) * 16, reinterpret_cast<const void*>((ua & ~15ull) + 16u * w));
        }
    } else {
        constexpr int NWR = Tc8Stage<C, false>::kNwReal, NW = Tc8Stage<C, false>::kNw;
        for (int i = tid; i < 64 * NWR; i += 128) {
            const int r = i / NWR, w = i - r * NWR;
            const int gr = row0 + r < rows ? row0 + r : row0;
            const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(gr) * nsb * B + static_cast<size_t>(sb) * B);
            if (w * 4 < static_cast<int>(ua & 3) + B) dk::cp_async4(stage + (r * NW + w) * 4, reinterpret_cast<const void*>((ua & ~3ull) + 4u * w));
        }
    }
}
template <int C, bool CP16 = false>
__device__ __forceinline__ const uint8_t* tc8_stage_row(const uint8_t* stage, const uint8_t* wbase, int row, int r, int nsb, int sb) {
    const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(row) * nsb * Tc8Stage<C, CP16>::kB + static_cast<size_t>(sb) * Tc8Stage<C, CP16>::kB);
    if constexpr (CP16) return stage + r * Tc8Stage<C, true>::kN16Stride * 16 + (ua & 15);
    return stage + r * Tc8Stage<C, false>::kNw * 4 + (ua & 3);
}
template <int C, int NST = Q4I8_NST, bool CP16 = false>
constexpr size_t tc8_smem_bytes(int ns, int tn) {
    return NST * Tc8Stage<C, CP16>::kBytes + kTcM * kI8Ld + static_cast<size_t>(ns) * tn * kI8Ld + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4;
}

// x [n_groups * 64] floats -> NS int8 slices q1 / q2 [n_groups * 64] and sc [n_groups] (x ~ sc * (q1 * 254 + q2), or sc * q1).  One warp per 64-group.
#else   // HIP: no staging buffers (the weights are decoded from global memory); the epilogue tile Cb aliases the start of the area
template <int C>
constexpr size_t tc8_smem_bytes(int ns, int tn) {
    const size_t main = kTcM * kI8Ld + static_cast<size_t>(ns) * tn * kI8Ld + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4;
    const size_t cb = static_cast<size_t>(tn) * kTcCl * 4;
    return main > cb ? main : cb;
}
#endif   // !STRATA_USE_HIP: Tc8Stage
template <int NS>
__global__ void __launch_bounds__(256) k_split_act_i8(const float* __restrict__ x, size_t n_groups, int8_t* __restrict__ q1, int8_t* __restrict__ q2, float* __restrict__ sc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    const float u0 = v.x * inv, u1 = v.y * inv;
    const float r0 = rintf(u0), r1 = rintf(u1);
    const uint32_t h = (static_cast<uint32_t>(static_cast<int>(r0)) & 0xFFu) | ((static_cast<uint32_t>(static_cast<int>(r1)) & 0xFFu) << 8);
    *reinterpret_cast<uint16_t*>(q1 + gi * 64 + lane * 2) = static_cast<uint16_t>(h);
    if constexpr (NS >= 2) {
        const float d0 = rintf((u0 - r0) * 254.0f), d1 = rintf((u1 - r1) * 254.0f);
        const uint32_t l = (static_cast<uint32_t>(static_cast<int>(d0)) & 0xFFu) | ((static_cast<uint32_t>(static_cast<int>(d1)) & 0xFFu) << 8);
        *reinterpret_cast<uint16_t*>(q2 + gi * 64 + lane * 2) = static_cast<uint16_t>(l);
    }
    if (lane == 0) sc_out[gi] = NS >= 2 ? am / (127.0f * 254.0f) : am / 127.0f;
}

// grid (row blocks of 64, tiles), block 128 = 4 warps x 16 weight rows; same contract as tc_body (pairs null: dense tokens tok0 ..; K range = superblocks [sb0, sb1); out[row * out_stride + r])
#if !defined(STRATA_USE_HIP)
template <int C, bool DN, int NS, int TN, int NST = Q4I8_NST, bool CP16 = false, int L = 0>
__device__ __forceinline__ void tc8_body(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const int8_t* __restrict__ x1,
                                         const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    constexpr int SB = Tc8Stage<C, CP16>::kBytes, NQ = TN / 16;
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    uint8_t* stg[2] = {smem, smem + (NST >= 2 ? SB : 0)};
    uint8_t* Ws = smem + NST * SB;
    uint8_t* X1 = Ws + kTcM * kI8Ld;
    uint8_t* X2 = X1 + TN * kI8Ld;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(X1 + NS * TN * kI8Ld);
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);   // the staging area and the weight tile again, after the last group
    P_INIT();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;
    const int wr = tid >> 1;
    const bool row_ok = row0 + wr < rows;
    const int grow = row_ok ? row0 + wr : row0;
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = warp * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;   // activation tile: thread = (row phase, 8-byte chunk of the 64-byte group row)
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C, L>(s_tab, e8p, tid, 128);   // block-uniform: contains a __syncthreads
    float tot[TN / 8][4];
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;
    uint2 r1[NQ], r2[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                r1[q] = *reinterpret_cast<const uint2*>(x1 + o);
                if (NS >= 2) r2[q] = *reinterpret_cast<const uint2*>(x2 + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint2*>(X1 + tk * kI8Ld + xc8) = r1[q];
                if (NS >= 2) *reinterpret_cast<uint2*>(X2 + tk * kI8Ld + xc8) = r2[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    if (NST >= 2) {
        tc8_stage_issue<C, CP16>(stg[0], wbase, row0, rows, nsb, sb0, tid);
        dk::cp_async_commit();
    }
    fetch_x(sb0 * 4);
    store_x();
    P_MARK(0);
    for (int sb = sb0; sb < sb1; ++sb) {
        if (NST >= 2) {
            if (sb + 1 < sb1) {
                tc8_stage_issue<C, CP16>(stg[(sb - sb0 + 1) & 1], wbase, row0, rows, nsb, sb + 1, tid);
                dk::cp_async_commit();
                dk::cp_async_wait<1>();
            } else {
                dk::cp_async_wait<0>();
            }
        } else {   // one buffer: the __syncthreads that ends the last group of the previous superblock has released it
            tc8_stage_issue<C, CP16>(stg[0], wbase, row0, rows, nsb, sb, tid);
            dk::cp_async_commit();
            dk::cp_async_wait<0>();
        }
        __syncthreads();   // the staged superblock (and the first activation tile) is visible
        P_MARK(1);
        const uint8_t* cur = stg[NST >= 2 ? ((sb - sb0) & 1) : 0];
        const uint8_t* blk = tc8_stage_row<C, CP16>(cur, wbase, grow, wr, nsb, sb);
        const uint8_t* blkA = tc8_stage_row<C, CP16>(cur, wbase, row0 + rA < rows ? row0 + rA : row0, rA, nsb, sb);
        const uint8_t* blkB = tc8_stage_row<C, CP16>(cur, wbase, row0 + rB < rows ? row0 + rB : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkA)))), DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkB))));
        constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (!(Q4I8_SKIP & 8) && gi + 1 < sb1 * 4) fetch_x(gi + 1);
            uint2* wd = reinterpret_cast<uint2*>(Ws + wr * kI8Ld + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                if (Q4I8_SKIP & 2) { w0 = 0x01010101u * (g + c); w1 = w0; }   // development: no decode
                else unpack8<C, L>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = i8_decode8<C>(w0, w1);
            }
            P_MARK(2);
            __syncthreads();   // the weight tile of the group is complete
            P_MARK(3);
            uint32_t a[2][4];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) dk::ldsm_x4(a[ks], Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kI8Ld + ks * 32 + (lane >> 4) * 16);
            int cg[TN / 8][4];
            int cg1[TN / 8][4];
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) {
                cg[jj][0] = cg[jj][1] = cg[jj][2] = cg[jj][3] = 0;
                if constexpr (NST >= 2 && NS >= 2) {
                    cg1[jj][0] = cg1[jj][1] = cg1[jj][2] = cg1[jj][3] = 0;
                }
            }
#pragma unroll
            for (int sl = 0; sl < NS; ++sl) {
                if (sl == 1 && !(NST >= 2 && NS >= 2)) {
#pragma unroll
                    for (int jj = 0; jj < TN / 8; ++jj) {
                        cg[jj][0] *= 254; cg[jj][1] *= 254; cg[jj][2] *= 254; cg[jj][3] *= 254;
                    }
                }
                const uint8_t* Xs = sl == 0 ? X1 : X2;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        if (q * 16 < nt) {   // block-uniform: 16-token groups beyond the tile's tokens are skipped
                            uint32_t b[4];
                            dk::ldsm_x4(b, Xs + (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kI8Ld + ks * 32 + ((lane >> 3) & 1) * 16);
                            if (Q4I8_SKIP & 1) {   // development: no mma (the ldsm results still feed the accumulators)
                                cg[2 * q][0] += b[0] ^ a[ks][0]; cg[2 * q + 1][1] += b[2] ^ a[ks][2];
                            } else if constexpr (NST >= 2 && NS >= 2) {
                                if (sl == 0) {
                                    mma16832_s8(cg[2 * q], a[ks], b[0], b[1]);
                                    mma16832_s8(cg[2 * q + 1], a[ks], b[2], b[3]);
                                } else {
                                    mma16832_s8(cg1[2 * q], a[ks], b[0], b[1]);
                                    mma16832_s8(cg1[2 * q + 1], a[ks], b[2], b[3]);
                                }
                            } else {
                                mma16832_s8(cg[2 * q], a[ks], b[0], b[1]);
                                mma16832_s8(cg[2 * q + 1], a[ks], b[2], b[3]);
                            }
                        }
                    }
                }
            }
            P_MARK(4);
            const float effA = okA ? DhA * (div255(blkA[2 + g])) * kHalfScale : 0.0f, effB = okB ? DhB * (div255(blkB[2 + g])) * kHalfScale : 0.0f;
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) if (Q4I8_SKIP & 4) {   // development: no scale step
                tot[jj][0] += cg[jj][0]; tot[jj][1] += cg[jj][1]; tot[jj][2] += cg[jj][2]; tot[jj][3] += cg[jj][3];
            } else if (jj * 8 < nt) {   // block-uniform: 8-token columns beyond the tile are skipped
                const float c0 = Sx[jj * 8 + 2 * tq], c1 = Sx[jj * 8 + 2 * tq + 1];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                if constexpr (NST >= 2 && NS >= 2) {
                    // Blackwell 0x4B400000 fast exact I2F on BOTH slices (each |cg| <= 1,040,384 < 2^22): 0.0 ULP error, 4x I2F rate!
                    tot[jj][0] += (effA * c0) * fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(cg[jj][0]), bw::i32_to_f32_fast_0x4B400000(cg1[jj][0]));
                    tot[jj][1] += (effA * c1) * fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(cg[jj][1]), bw::i32_to_f32_fast_0x4B400000(cg1[jj][1]));
                    tot[jj][2] += (effB * c0) * fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(cg[jj][2]), bw::i32_to_f32_fast_0x4B400000(cg1[jj][2]));
                    tot[jj][3] += (effB * c1) * fmaf(254.0f, bw::i32_to_f32_fast_0x4B400000(cg[jj][3]), bw::i32_to_f32_fast_0x4B400000(cg1[jj][3]));
                } else if constexpr (NS == 1) {
                    // Exact IEEE-754 0x4B400000 fast I2F (|cg| <= 64*127*128 = 1,040,384 < 2^22): 0.0 ULP error, 4x GeForce sm_120 I2F rate
                    tot[jj][0] += (effA * c0) * bw::i32_to_f32_fast_0x4B400000(cg[jj][0]);
                    tot[jj][1] += (effA * c1) * bw::i32_to_f32_fast_0x4B400000(cg[jj][1]);
                    tot[jj][2] += (effB * c0) * bw::i32_to_f32_fast_0x4B400000(cg[jj][2]);
                    tot[jj][3] += (effB * c1) * bw::i32_to_f32_fast_0x4B400000(cg[jj][3]);
                } else
#endif
                {
                    if constexpr (NST >= 2 && NS >= 2) {
                        tot[jj][0] += (effA * c0) * fmaf(254.0f, __int2float_rn(cg[jj][0]), __int2float_rn(cg1[jj][0]));
                        tot[jj][1] += (effA * c1) * fmaf(254.0f, __int2float_rn(cg[jj][1]), __int2float_rn(cg1[jj][1]));
                        tot[jj][2] += (effB * c0) * fmaf(254.0f, __int2float_rn(cg[jj][2]), __int2float_rn(cg1[jj][2]));
                        tot[jj][3] += (effB * c1) * fmaf(254.0f, __int2float_rn(cg[jj][3]), __int2float_rn(cg1[jj][3]));
                    } else {
                        tot[jj][0] += (effA * c0) * __int2float_rn(cg[jj][0]);
                        tot[jj][1] += (effA * c1) * __int2float_rn(cg[jj][1]);
                        tot[jj][2] += (effB * c0) * __int2float_rn(cg[jj][2]);
                        tot[jj][3] += (effB * c1) * __int2float_rn(cg[jj][3]);
                    }
                }
            }
            P_MARK(5);
            __syncthreads();   // the weight and activation tiles are free again
            if (!(Q4I8_SKIP & 8) && gi + 1 < sb1 * 4) store_x();
            P_MARK(6);
        }
    }
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) {
        Cb[(jj * 8 + 2 * tq) * kTcCl + rA] = tot[jj][0];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rA] = tot[jj][1];
        Cb[(jj * 8 + 2 * tq) * kTcCl + rB] = tot[jj][2];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rB] = tot[jj][3];
    }
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pair_of(c)) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
    P_MARK(7);
    P_END();
}
#else   // STRATA_USE_HIP: tc8_body for gfx11 / gfx12
#if defined(__GFX12__)
typedef int iu8frag_t __attribute__((ext_vector_type(2)));   // gfx12: 8 int8 a lane (row l % 16, k = 8 (l / 16) .. +7)
#else
typedef int iu8frag_t __attribute__((ext_vector_type(4)));   // gfx11: 16 int8 a lane (row l % 16, all 16 k; lanes 16..31 repeat lanes 0..15)
#endif
typedef int iacc_t __attribute__((ext_vector_type(8)));
// the fragment of one tile row (a weight row or a token; int8, k contiguous): row_k0 points at its first k of this 16-k step
__device__ __forceinline__ iu8frag_t iu8_load(const uint8_t* row_k0, int lane) {
    iu8frag_t f;
#if defined(__GFX12__)
    const uint2 v = *reinterpret_cast<const uint2*>(row_k0 + (lane >> 4) * 8);
    __builtin_memcpy(&f, &v, 8);
#else
    (void) lane;
    const uint4 v = *reinterpret_cast<const uint4*>(row_k0);
    __builtin_memcpy(&f, &v, 16);
#endif
    return f;
}
__device__ __forceinline__ iacc_t wmma_iu8(const iu8frag_t& a, const iu8frag_t& b, const iacc_t& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void) a; (void) b;
    return c;   // host pass / non-WMMA targets: never run
#endif
}

template <int C, bool DN, int NS, int TN, int L = 0>
__device__ __forceinline__ void tc8_body(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const int8_t* __restrict__ x1,
                                         const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    constexpr int NQ = TN / 16, SBB = sb_bytes(C);
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    uint8_t* Ws = smem;
    uint8_t* X1 = Ws + kTcM * kI8Ld;
    uint8_t* X2 = X1 + TN * kI8Ld;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(X1 + NS * TN * kI8Ld);
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);   // the weight tile again, after the last group
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;
    const int wr = tid >> 1;
    const int grow = row0 + wr < rows ? row0 + wr : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * nsb * SBB;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;   // activation tile: thread = (row phase, 8-byte chunk of the 64-byte group row)
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C, L>(s_tab, e8p, tid, 128);   // block-uniform: contains a __syncthreads
    // accumulator rows of this lane (the same for every token tile)
    int arow[8];
    bool aok[8];
    const uint8_t* abase[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        arow[i] = warp * 16 + dk::wmma_row_of(i, lane);
        aok[i] = row0 + arow[i] < rows;
        abase[i] = wbase + static_cast<size_t>(aok[i] ? row0 + arow[i] : row0) * nsb * SBB;
    }
    float tot[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[q][i] = 0.0f;
    uint2 r1[NQ], r2[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                r1[q] = *reinterpret_cast<const uint2*>(x1 + o);
                if (NS >= 2) r2[q] = *reinterpret_cast<const uint2*>(x2 + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint2*>(X1 + tk * kI8Ld + xc8) = r1[q];
                if (NS >= 2) *reinterpret_cast<uint2*>(X2 + tk * kI8Ld + xc8) = r2[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(sb0 * 4);
    store_x();
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
    for (int sb = sb0; sb < sb1; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        float Dh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) Dh[i] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(abase[i] + static_cast<size_t>(sb) * SBB))));
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (!(Q4I8_SKIP & 8) && gi + 1 < sb1 * 4) fetch_x(gi + 1);
            uint2* wd = reinterpret_cast<uint2*>(Ws + wr * kI8Ld + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                if (Q4I8_SKIP & 2) { w0 = 0x01010101u * (g + c); w1 = w0; }   // development: no decode
                else unpack8<C, L>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = i8_decode8<C>(w0, w1);
            }
            __syncthreads();   // the weight tile of the group and the activation tiles are complete
            iacc_t cg[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) cg[q] = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sl = 0; sl < NS; ++sl) {
                if (sl == 1) {
#pragma unroll
                    for (int q = 0; q < NQ; ++q) cg[q] = cg[q] * 254;
                }
                const uint8_t* Xs = sl == 0 ? X1 : X2;
#pragma unroll
                for (int k16 = 0; k16 < 4; ++k16) {
                    const iu8frag_t a = iu8_load(Ws + (warp * 16 + (lane & 15)) * kI8Ld + k16 * 16, lane);
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        if (q * 16 < nt) {   // block-uniform: 16-token groups beyond the tile's tokens are skipped
                            const iu8frag_t bq = iu8_load(Xs + (q * 16 + (lane & 15)) * kI8Ld + k16 * 16, lane);
                            if (Q4I8_SKIP & 1) cg[q][0] += a[0] ^ bq[0];   // development: no wmma (the LDS reads still feed the accumulator)
                            else cg[q] = wmma_iu8(a, bq, cg[q]);
                        }
                    }
                }
            }
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = (Q4I8_SKIP & 16) ? 1.0f : aok[i] ? Dh[i] * div255(abase[i][static_cast<size_t>(sb) * SBB + 2 + g]) * kHalfScale : 0.0f;   // 16: development, no scale loads
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float c0 = Sx[q * 16 + (lane & 15)];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (Q4I8_SKIP & 4) tot[q][i] += static_cast<float>(cg[q][i]);   // development: no scale step
                    else tot[q][i] += (eff[i] * c0) * static_cast<float>(cg[q][i]);
                }
            }
            __syncthreads();   // the weight and activation tiles are free again
            if (!(Q4I8_SKIP & 8) && gi + 1 < sb1 * 4) store_x();
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) Cb[(q * 16 + (lane & 15)) * kTcCl + arow[i]] = tot[q][i];
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pair_of(c)) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
}
#endif   // tc8_body

template <int C, bool DN, int NS, int TN, int NST = Q4I8_NST, bool CP16 = false, int L = 0>
__global__ void __launch_bounds__(128) k_tc8(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                             const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                             const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                             const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return;   // the host launches this on sm_80+ only
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    const int first = exp_start[e] + j * TN, nt = min(TN, exp_cnt[e] - j * TN);
#if !defined(STRATA_USE_HIP)
    tc8_body<C, DN, NS, TN, NST, CP16, L>(smem, slab + (DN ? d.dn_off : 2 * I), rows, K, 0, K >> 8, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p);
#else
    tc8_body<C, DN, NS, TN, L>(smem, slab + (DN ? d.dn_off : 2 * I), rows, K, 0, K >> 8, perm + first, 0, nt, top_k, x1, x2, xs, out, rows, e8p);
#endif
#endif
}

#if !defined(STRATA_USE_HIP)
// Packed S8_K dense Tensor Core body (qp int8 [rows][K], ep fp32 [rows][K / 64]): no 262-byte superblock staging needed (10 KiB smem vs 33 KiB).
template <int NS, int TN>
__global__ void __launch_bounds__(128) k_tc8_dense_p(const int8_t* __restrict__ qp, const float* __restrict__ ep, int rows, int K, int N, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                     const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return;
#else
    constexpr int NQ = TN / 16;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* Ws = smem;
    uint8_t* X1 = Ws + kTcM * kI8Ld;
    uint8_t* X2 = X1 + TN * kI8Ld;
    float* Sx = reinterpret_cast<float*>(X1 + NS * TN * kI8Ld);
    float* Cb = reinterpret_cast<float*>(smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM, tok0 = blockIdx.y * TN;
    const int nt = min(TN, N - tok0);
    const int nsb = K >> 8, ngr = K >> 6, per = nsb / gridDim.z;
    const int gi0 = blockIdx.z * per * 4, gi1 = (blockIdx.z + 1) * per * 4;
    const int wr = tid >> 1, wh = (tid & 1) * 32;
    const int grow = row0 + wr < rows ? row0 + wr : row0;
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = warp * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) xrow[q] = (xr0 + 16 * q < nt) ? (tok0 + xr0 + 16 * q) : -1;
    const int sxrow = tid < nt ? (tok0 + tid) : -1;
    float tot[TN / 8][4];
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;
    uint2 r1[NQ], r2[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                r1[q] = *reinterpret_cast<const uint2*>(x1 + o);
                if (NS >= 2) r2[q] = *reinterpret_cast<const uint2*>(x2 + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint2*>(X1 + tk * kI8Ld + xc8) = r1[q];
                if (NS >= 2) *reinterpret_cast<uint2*>(X2 + tk * kI8Ld + xc8) = r2[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(gi0);
    store_x();
    __syncthreads();
    for (int gi = gi0; gi < gi1; ++gi) {
        if (gi + 1 < gi1) fetch_x(gi + 1);
        *reinterpret_cast<uint4*>(Ws + wr * kI8Ld + wh) = *reinterpret_cast<const uint4*>(qp + static_cast<size_t>(grow) * K + static_cast<size_t>(gi) * 64 + wh);
        *reinterpret_cast<uint4*>(Ws + wr * kI8Ld + wh + 16) = *reinterpret_cast<const uint4*>(qp + static_cast<size_t>(grow) * K + static_cast<size_t>(gi) * 64 + wh + 16);
        __syncthreads();
        uint32_t a[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) dk::ldsm_x4(a[ks], Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kI8Ld + ks * 32 + (lane >> 4) * 16);
        int cg[TN / 8][4];
#pragma unroll
        for (int jj = 0; jj < TN / 8; ++jj) cg[jj][0] = cg[jj][1] = cg[jj][2] = cg[jj][3] = 0;
#pragma unroll
        for (int sl = 0; sl < NS; ++sl) {
            if (sl == 1) {
#pragma unroll
                for (int jj = 0; jj < TN / 8; ++jj) { cg[jj][0] *= 254; cg[jj][1] *= 254; cg[jj][2] *= 254; cg[jj][3] *= 254; }
            }
            const uint8_t* Xs = sl == 0 ? X1 : X2;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q * 16 < nt) {
                        uint32_t b[4];
                        dk::ldsm_x4(b, Xs + (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kI8Ld + ks * 32 + ((lane >> 3) & 1) * 16);
                        mma16832_s8(cg[2 * q], a[ks], b[0], b[1]);
                        mma16832_s8(cg[2 * q + 1], a[ks], b[2], b[3]);
                    }
                }
            }
        }
        const float effA = okA ? ep[static_cast<size_t>(row0 + rA) * ngr + gi] : 0.0f;
        const float effB = okB ? ep[static_cast<size_t>(row0 + rB) * ngr + gi] : 0.0f;
#pragma unroll
        for (int jj = 0; jj < TN / 8; ++jj)
            if (jj * 8 < nt) {
                const float c0 = Sx[jj * 8 + 2 * tq], c1 = Sx[jj * 8 + 2 * tq + 1];
                tot[jj][0] += (effA * c0) * __int2float_rn(cg[jj][0]);
                tot[jj][1] += (effA * c1) * __int2float_rn(cg[jj][1]);
                tot[jj][2] += (effB * c0) * __int2float_rn(cg[jj][2]);
                tot[jj][3] += (effB * c1) * __int2float_rn(cg[jj][3]);
            }
        __syncthreads();
        if (gi + 1 < gi1) store_x();
    }
    float* out_z = out + blockIdx.z * zstride;
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) {
        Cb[(jj * 8 + 2 * tq) * kTcCl + rA] = tot[jj][0];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rA] = tot[jj][1];
        Cb[(jj * 8 + 2 * tq) * kTcCl + rB] = tot[jj][2];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rB] = tot[jj][3];
    }
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out_z[static_cast<size_t>(tok0 + c) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
#endif
}
#endif

template <int C, int NS, int TN, int NST = Q4I8_NST, int L = 0>
__global__ void __launch_bounds__(128) k_tc8_dense(const uint8_t* __restrict__ W, int rows, int K, int N, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const float* __restrict__ xs,
                                                   float* __restrict__ out, int out_stride, size_t zstride, const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return;
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int nsb = K >> 8, per = nsb / gridDim.z;
    const int tok0 = blockIdx.y * TN;
#if !defined(STRATA_USE_HIP)
    tc8_body<C, true, NS, TN, NST, false, L>(smem, W, rows, K, blockIdx.z * per, (blockIdx.z + 1) * per, nullptr, tok0, min(TN, N - tok0), 1, x1, x2, xs, out + blockIdx.z * zstride, out_stride, e8p);
#else
    tc8_body<C, true, NS, TN, L>(smem, W, rows, K, blockIdx.z * per, (blockIdx.z + 1) * per, nullptr, tok0, min(TN, N - tok0), 1, x1, x2, xs, out + blockIdx.z * zstride, out_stride, e8p);
#endif
#endif
}
