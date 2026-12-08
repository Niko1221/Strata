// src/q4lite/q4_moe_i8_direct.inc - HIP (gfx11 / gfx12): the dense trunk projections of prompt batches as a register-direct int8 WMMA GEMM (lane Q4-PREFILL, 0.2.28).  Included by q4_moe.cu inside the
// anonymous namespace of the HIP dense GEMM host code, after q4_moe_i8_dense.inc.
//
// Why: on the R9700 the trunk went through Ling's fp16 WMMA GEMM (gemm_sk_w2p + split_x: 42 % of the Ultra prompt kernel time), and the LDS tile of q4_moe_i8_dev.inc (decode from global memory, two barriers
// a 64-weight group) ran at ~6 % of the iu8 WMMA peak.  The measured WMMA rates on one R9700 (wmma_bench): iu8 16x16x16 = 2.05 x the f16 instruction rate, so two int8 slices cost the time of ONE f16 WMMA where
// Ling's hi / lo activations cost two.  This kernel has no LDS and no barrier (Ling's kernel shape): one wave = 32 weight rows x NQ * 16 tokens, the A fragments are loaded straight from a planar int8 copy of the
// weights and the B fragments straight from the int8 activation slices (k_split_act_i8).
//
// k permutation: the 64 k of a group are walked as (step j = 0..3, half h = lane / 16, i = 0..7) <-> k = 32 h + 8 j + i (gfx12; gfx11: k = 16 j + i, no half).  A and B use the same map, so the integer sums are
// the same ones as in q4_moe_i8_dev.inc (exact), and a lane reads 32 contiguous bytes of a row a group (two 16-byte loads) instead of 8 bytes at 4 places.
//
// Weights: qp int8 [rows][K] and ep fp32 [rows][K / 64] (the group scale D * u / 255 [* 1/2]): the packed copies of GpuModel::build_packed_s8 when the matrix has them, else decoded into a scratch per call
// (k_i8_decq / k_i8_deceff, codes 4, 5, 6, 8: the same unpack8 / i8_decode8 of the LDS tile).
#if defined(__GFX12__)
constexpr int kDirNV = 2;   // 16-byte loads of a lane a group (32 bytes: its half of the group)
#else
constexpr int kDirNV = 4;   // gfx11: the 16 k of a step in every lane (64 bytes)
#endif
__device__ __forceinline__ iu8frag_t dir_frag(const uint4* v, int j) {
    iu8frag_t f;
#if defined(__GFX12__)
    const uint4 w = v[j >> 1];
    const uint2 p = (j & 1) ? make_uint2(w.z, w.w) : make_uint2(w.x, w.y);
    __builtin_memcpy(&f, &p, 8);
#else
    __builtin_memcpy(&f, &v[j], 16);
#endif
    return f;
}

template <int NQ, int NS>
__global__ void __launch_bounds__(128) k_i8_dir(const int8_t* __restrict__ qp, const float* __restrict__ ep, int rows, int K, int N, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__GFX11__) || defined(__GFX12__)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // L2-swizzled 2D grid (groups of 4 M-blocks = 512 weight rows = 1 MiB at K=2048, keeping weight strips hot in a 2 MiB L2 while token tiles stream past)
    constexpr int kSwizM = 4;
    int bx = static_cast<int>(blockIdx.x), by = static_cast<int>(blockIdx.y);
    if (static_cast<int>(gridDim.x) > kSwizM && static_cast<int>(gridDim.y) > 1) {
        const int gx = static_cast<int>(gridDim.x), gy = static_cast<int>(gridDim.y);
        const int pid = by * gx + bx;
        const int grp_sz = kSwizM * gy;
        const int grp = pid / grp_sz;
        const int first_m = grp * kSwizM;
        const int cur_gm = min(kSwizM, gx - first_m);
        const int rem = pid - grp * grp_sz;
        bx = first_m + (rem % cur_gm);
        by = rem / cur_gm;
    }
    const int row0 = (bx * 4 + warp) * 32;
    if (row0 >= rows) return;   // whole wave
    const int tok0 = by * (NQ * 16);
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int ngr = K >> 6, nsb = K >> 8, per = nsb / static_cast<int>(gridDim.z);
    const int g0 = static_cast<int>(blockIdx.z) * per * 4, g1 = g0 + per * 4;
    const int l16 = lane & 15;
#if defined(__GFX12__)
    const int boff = (lane >> 4) * 32;
#else
    const int boff = 0;
#endif
    const int8_t* ap[2];
    const float* ep_r[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        const int rc = r < rows ? r : rows - 1;
        ap[t] = qp + static_cast<size_t>(rc) * K + boff;
        ep_r[t] = ep + static_cast<size_t>(rc) * ngr;
    }
#if defined(__GFX11__)
    const int r0_base = lane >> 4;
#endif
    const ptrdiff_t x2_delta = NS >= 2 ? (x2 - x1) : 0;
    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;
#pragma unroll 1
    for (int g = g0; g < g1; ++g) {
        uint4 va[2][kDirNV];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int v = 0; v < kDirNV; ++v) va[t][v] = *reinterpret_cast<const uint4*>(ap[t] + g * 64 + v * 16);
        const float eown[2] = {ep_r[0][g], ep_r[1][g]};
        float eff[2][8];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__GFX11__)
                eff[t][i] = __shfl(eown[t], 2 * i + r0_base);
#else
                eff[t][i] = __shfl(eown[t], dk::wmma_row_of(i, lane));
#endif
            }
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (q < ntv) {   // wave-uniform: 16-token tiles beyond the batch are skipped; 1 q-tile at a time cuts cg from 64 -> 16 VGPRs (zero scratch spill)
                int tk = tok0 + 16 * q + l16;
                tk = tk < N ? tk : N - 1;
                const int8_t* b1 = x1 + static_cast<size_t>(tk) * K + boff + g * 64;
                const float is_q = xs[static_cast<size_t>(tk) * ngr + g];
                iacc_t cg0 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                iacc_t cg1 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                {
                    uint4 vb[kDirNV];
#pragma unroll
                    for (int v = 0; v < kDirNV; ++v) vb[v] = *reinterpret_cast<const uint4*>(b1 + v * 16);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const iu8frag_t b = dir_frag(vb, j);
                        cg0 = wmma_iu8(dir_frag(va[0], j), b, cg0);
                        cg1 = wmma_iu8(dir_frag(va[1], j), b, cg1);
                    }
                }
                if constexpr (NS >= 2) {
                    cg0 = cg0 * 254;
                    cg1 = cg1 * 254;
                    uint4 vb[kDirNV];
                    const int8_t* b2 = b1 + x2_delta;
#pragma unroll
                    for (int v = 0; v < kDirNV; ++v) vb[v] = *reinterpret_cast<const uint4*>(b2 + v * 16);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const iu8frag_t b = dir_frag(vb, j);
                        cg0 = wmma_iu8(dir_frag(va[0], j), b, cg0);
                        cg1 = wmma_iu8(dir_frag(va[1], j), b, cg1);
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tot[0][q][i] += (eff[0][i] * is_q) * static_cast<float>(cg0[i]);
                    tot[1][q][i] += (eff[1][i] * is_q) * static_cast<float>(cg1[i]);
                }
            }
        }
    }
    out += static_cast<size_t>(blockIdx.z) * zstride;
    // Coalesced epilogue store: transpose each 16-token x 32-row tile through LDS (bank-conflict-free stride 33)
    // so lanes 0..31 write 32 contiguous rows (128 B cache line) per token instead of 16 strided 4-byte scatters.
    __shared__ float sout[4][16][33];
    const int out_r = row0 + lane;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        if (q < ntv) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__GFX11__)
                    sout[warp][l16][16 * t + (2 * i + r0_base)] = tot[t][q][i];
#else
                    sout[warp][l16][16 * t + dk::wmma_row_of(i, lane)] = tot[t][q][i];
#endif
                }
            __builtin_amdgcn_wave_barrier();
            if (out_r < rows) {
                const int t_end = min(16, N - (tok0 + 16 * q));
                for (int ti = 0; ti < t_end; ++ti) {
                    out[static_cast<size_t>(tok0 + 16 * q + ti) * out_stride + out_r] = sout[warp][ti][lane];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
#endif
}

// planar int8 weights of a wire-format matrix: one thread = 8 weights (the index c of unpack8), eff: one thread = one group scale
template <int C>
__global__ void __launch_bounds__(256) k_i8_decq(const uint8_t* __restrict__ W, int rows, int nsb, int8_t* __restrict__ q) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gid >= static_cast<size_t>(rows) * nsb * 32) return;
    const int c = static_cast<int>(gid & 31);
    const size_t blk = gid >> 5;
    const int sb = static_cast<int>(blk % nsb);
    const size_t row = blk / nsb;
    uint32_t w0, w1;
    unpack8<C>(W + (row * nsb + sb) * sb_bytes(C), c, nullptr, w0, w1);
    *reinterpret_cast<uint2*>(q + row * nsb * 256 + sb * 256 + c * 8) = i8_decode8<C>(w0, w1);
}
template <int C>
__global__ void __launch_bounds__(256) k_i8_deceff(const uint8_t* __restrict__ W, int rows, int nsb, float* __restrict__ ep) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gid >= static_cast<size_t>(rows) * nsb * 4) return;
    const int g = static_cast<int>(gid & 3);
    const size_t blk = gid >> 2;
    const int sb = static_cast<int>(blk % nsb);
    const size_t row = blk / nsb;
    const uint8_t* b = W + (row * nsb + sb) * sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
    ep[gid] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(b)))) * div255(b[2 + g]) * kHalfScale;
}
template <int C>
void dir_decode(const uint8_t* W, int rows, int K, int8_t* q, float* ep, cudaStream_t s) {
    const int nsb = K >> 8;
    k_i8_decq<C><<<static_cast<unsigned>((static_cast<size_t>(rows) * nsb * 32 + 255) / 256), 256, 0, s>>>(W, rows, nsb, q);
    k_i8_deceff<C><<<static_cast<unsigned>((static_cast<size_t>(rows) * nsb * 4 + 255) / 256), 256, 0, s>>>(W, rows, nsb, ep);
}

template <int NQ, int NS>
void dir_run(const int8_t* qp, const float* ep, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 127) / 128), static_cast<unsigned>((N + NQ * 16 - 1) / (NQ * 16)), static_cast<unsigned>(nz));
    k_i8_dir<NQ, NS><<<grid, 128, 0, s>>>(qp, ep, rows, K, N, reinterpret_cast<const int8_t*>(g.xh), reinterpret_cast<const int8_t*>(g.xl), g.xs, out, out_stride, zstride);
}
template <int NS>
void dir_nq(int nq, const int8_t* qp, const float* ep, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (nq == 4) dir_run<4, NS>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
    else if (nq == 2) dir_run<2, NS>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
    else dir_run<1, NS>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
}

// STRATA_RDNA23: direct wire-format S8_K dense GEMM (reads raw int8_t[256] payload and eff from 262-byte superblocks in registers via aligned dword loads + __builtin_amdgcn_alignbyte; 0 extra VRAM)
template <int NQ, int NS>
__global__ void __launch_bounds__(128) k_i8_dir_s8(const uint8_t* __restrict__ W, int rows, int K, int N, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                   const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__GFX11__) || defined(__GFX12__)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 32;
    if (row0 >= rows) return;
    const int tok0 = blockIdx.y * (NQ * 16);
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int ngr = K >> 6, nsb = K >> 8, per = nsb / static_cast<int>(gridDim.z);
    const int sb0 = static_cast<int>(blockIdx.z) * per, sb1 = sb0 + per;
    const int l16 = lane & 15;
#if defined(__GFX12__)
    const int boff = (lane >> 4) * 32;
#else
    const int boff = 0;
#endif
    const uint8_t* wr[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        wr[t] = W + static_cast<size_t>(r < rows ? r : rows - 1) * nsb * 262;
    }
    const int8_t* b1p[NQ];
    const int8_t* b2p[NQ];
    const float* xsr[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        int tk = tok0 + 16 * q + l16;
        tk = tk < N ? tk : N - 1;
        b1p[q] = x1 + static_cast<size_t>(tk) * K + boff;
        b2p[q] = NS >= 2 ? x2 + static_cast<size_t>(tk) * K + boff : nullptr;
        xsr[q] = xs + static_cast<size_t>(tk) * ngr;
    }
    int srow[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) srow[i] = dk::wmma_row_of(i, lane);
    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;
#pragma unroll 1
    for (int sb = sb0; sb < sb1; ++sb) {
        const uint8_t* sbp[2] = {wr[0] + static_cast<size_t>(sb) * 262, wr[1] + static_cast<size_t>(sb) * 262};
        const float Dh[2] = {__half2float(__ushort_as_half(static_cast<unsigned short>(ld16(sbp[0])))),
                             __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(sbp[1]))))};
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            const float eown[2] = {Dh[0] * div255(sbp[0][2 + g]), Dh[1] * div255(sbp[1][2 + g])};
            uint4 va[2][kDirNV];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(sbp[t] + 6 + g * 64 + boff);
                const uint32_t shift = static_cast<uint32_t>(addr & 3u);
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(addr & ~static_cast<uintptr_t>(3u));
                uint32_t tmp[kDirNV * 4 + 1];
#pragma unroll
                for (int k = 0; k < kDirNV * 4; ++k) tmp[k] = wp[k];
                if (shift) {
                    tmp[kDirNV * 4] = wp[kDirNV * 4];
#pragma unroll
                    for (int k = 0; k < kDirNV * 4; ++k) tmp[k] = __builtin_amdgcn_alignbyte(tmp[k + 1], tmp[k], shift);
                }
#pragma unroll
                for (int v = 0; v < kDirNV; ++v) va[t][v] = make_uint4(tmp[v * 4], tmp[v * 4 + 1], tmp[v * 4 + 2], tmp[v * 4 + 3]);
            }
            float is[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) is[q] = xsr[q][gi];
            iacc_t cg[2][NQ];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int q = 0; q < NQ; ++q) cg[t][q] = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sl = 0; sl < NS; ++sl) {
                if (sl == 1) {
#pragma unroll
                    for (int t = 0; t < 2; ++t)
#pragma unroll
                        for (int q = 0; q < NQ; ++q) cg[t][q] = cg[t][q] * 254;
                }
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q < ntv) {
                        uint4 vb[kDirNV];
                        const int8_t* bp = (sl == 0 ? b1p[q] : b2p[q]) + gi * 64;
#pragma unroll
                        for (int v = 0; v < kDirNV; ++v) vb[v] = *reinterpret_cast<const uint4*>(bp + v * 16);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const iu8frag_t b = dir_frag(vb, j);
#pragma unroll
                            for (int t = 0; t < 2; ++t) cg[t][q] = wmma_iu8(dir_frag(va[t], j), b, cg[t][q]);
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                float eff[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) eff[i] = __shfl(eown[t], srow[i]);
#pragma unroll
                for (int q = 0; q < NQ; ++q)
#pragma unroll
                    for (int i = 0; i < 8; ++i) tot[t][q][i] += (eff[i] * is[q]) * static_cast<float>(cg[t][q][i]);
            }
        }
    }
    out += static_cast<size_t>(blockIdx.z) * zstride;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = tok0 + 16 * q + l16;
        if (q < ntv && tk < N) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + 16 * t + srow[i];
                    if (r < rows) out[static_cast<size_t>(tk) * out_stride + r] = tot[t][q][i];
                }
        }
    }
#endif
}

template <int NQ, int NS>
void dir_s8_run(const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 127) / 128), static_cast<unsigned>((N + NQ * 16 - 1) / (NQ * 16)), static_cast<unsigned>(nz));
    k_i8_dir_s8<NQ, NS><<<grid, 128, 0, s>>>(W, rows, K, N, reinterpret_cast<const int8_t*>(g.xh), reinterpret_cast<const int8_t*>(g.xl), g.xs, out, out_stride, zstride);
}
template <int NS>
void dir_s8_nq(int nq, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (nq == 4) dir_s8_run<4, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else if (nq == 2) dir_s8_run<2, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else dir_s8_run<1, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- the routed experts (wire format A operand)
// One tile = one expert, up to NQ * 16 pairs; the A fragments are decoded straight from the slab's wire format into registers (unpack8 + i8_decode8: one 8-weight chunk is exactly one gfx12
// fragment of the permuted k order), the B fragments are gathered from the int8 activation slices by the pair's row.  No LDS (except the 2 KiB table of codes 1 / 7), no barrier in the loop.
// The group scale of an accumulator row is computed by the lane that holds that row as its A row and moved with a shuffle.
typedef uint32_t dirx_u32_a2_t __attribute__((aligned(2)));
typedef uint2 dirx_u64_a2_t __attribute__((aligned(2)));
typedef uint4 dirx_u128_a2_t __attribute__((aligned(2)));

template <int C>
__device__ __forceinline__ iu8frag_t dirx_afrag(const uint8_t* blk, int g, int h, int j, const uint32_t* s_tab) {
    iu8frag_t f;
#if defined(__GFX12__)
    uint32_t w0, w1;
    unpack8<C>(blk, g * 8 + h * 4 + j, s_tab, w0, w1);
    const uint2 p = i8_decode8<C>(w0, w1);
    __builtin_memcpy(&f, &p, 8);
#elif defined(__GFX11__)
    (void) h;
    if constexpr (C == 8) {
        const uint4 v = *reinterpret_cast<const dirx_u128_a2_t*>(blk + 6 + g * 64 + j * 16);
        __builtin_memcpy(&f, &v, 16);
    } else if constexpr (C == 4) {
        const uint2 p = *reinterpret_cast<const dirx_u64_a2_t*>(blk + 6 + g * 32 + j * 8);
        auto unpack4 = [](uint32_t pk, uint32_t& o0, uint32_t& o1) {
            const uint32_t b0 = pk & 0xFFu, b1 = (pk >> 8) & 0xFFu, b2 = (pk >> 16) & 0xFFu, b3 = (pk >> 24) & 0xFFu;
            const uint32_t w0 = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
            const uint32_t w1 = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
            constexpr uint32_t Kc = (0x80u - 15u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        unpack4(p.x, u[0], u[1]);
        unpack4(p.y, u[2], u[3]);
        __builtin_memcpy(&f, u, 16);
    } else if constexpr (C == 6) {
        const uint8_t* pl = blk + 6;
        const int idx0 = g * 64 + j * 16;
        const uint2 p = *reinterpret_cast<const dirx_u64_a2_t*>(pl + (idx0 >> 1));
        const uint32_t ph = *reinterpret_cast<const dirx_u32_a2_t*>(pl + 128 + (idx0 >> 2));
        auto unpack6 = [](uint32_t pk, uint32_t h16, uint32_t& o0, uint32_t& o1) {
            const uint32_t b0 = pk & 0xFFu, b1 = (pk >> 8) & 0xFFu, b2 = (pk >> 16) & 0xFFu, b3 = (pk >> 24) & 0xFFu;
            const uint32_t h0 = h16 & 0xFFu, h1 = (h16 >> 8) & 0xFFu;
            uint32_t w0 = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
            uint32_t w1 = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
            w0 |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
            w1 |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
            constexpr uint32_t Kc = (0x80u - 63u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        unpack6(p.x, ph & 0xFFFFu, u[0], u[1]);
        unpack6(p.y, ph >> 16, u[2], u[3]);
        __builtin_memcpy(&f, u, 16);
    } else {
        uint32_t w0, w1, w2, w3;
        unpack8<C>(blk, g * 8 + 2 * j, s_tab, w0, w1);
        unpack8<C>(blk, g * 8 + 2 * j + 1, s_tab, w2, w3);
        const uint2 p = i8_decode8<C>(w0, w1), q = i8_decode8<C>(w2, w3);
        const uint4 u = make_uint4(p.x, p.y, q.x, q.y);
        __builtin_memcpy(&f, &u, 16);
    }
#else
    (void) h;
    uint32_t w0, w1, w2, w3;
    unpack8<C>(blk, g * 8 + 2 * j, s_tab, w0, w1);
    unpack8<C>(blk, g * 8 + 2 * j + 1, s_tab, w2, w3);
    const uint2 p = i8_decode8<C>(w0, w1), q = i8_decode8<C>(w2, w3);
    const uint4 u = make_uint4(p.x, p.y, q.x, q.y);
    __builtin_memcpy(&f, &u, 16);
#endif
    return f;
}

template <int C, bool DN, int NS, int NQ>
__device__ __forceinline__ void dirx_body(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                          const int* __restrict__ perm, int e, int jt, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, int top_k, int rows, int K,
                                          int I, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out,
                                          const uint32_t* __restrict__ e8p, uint16_t* __restrict__ out_h16 = nullptr) {
#if defined(__GFX11__) || defined(__GFX12__)
    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    fill_tab<C>(s_tab, e8p, threadIdx.x, 128);   // block-uniform; contains the __syncthreads of the table codes
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 32;
    if (row0 >= rows) return;   // whole wave, after the table barrier
    const int first = exp_start[e] + jt * (NQ * 16), nt = min(NQ * 16, exp_cnt[e] - jt * (NQ * 16));
    const int ntv = (nt + 15) >> 4;
    const int nsb = K >> 8, ngr = K >> 6;
    const int l16 = lane & 15;
#if defined(__GFX12__)
    const int h = lane >> 4;
    const int boff = h * 32;
#else
    const int h = 0;
    const int boff = 0;
#endif
    constexpr int SBB = sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
    const uint8_t* blk[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        blk[t] = wbase + static_cast<size_t>(r < rows ? r : rows - 1) * nsb * SBB;
    }
    const ptrdiff_t x2_delta = NS >= 2 ? (x2 - x1) : 0;
    const int* pairs = perm + first;
    int trow[NQ];
    int opair[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int ix = 16 * q + l16;
        const int p = pairs[ix < nt ? ix : nt - 1];
        opair[q] = ix < nt ? p : -1;
        trow[q] = DN ? p : p / top_k;
    }
#if defined(__GFX11__)
    const int r0_base = lane >> 4;
#else
    int srow[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) srow[i] = dk::wmma_row_of(i, lane);
#endif
    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;
#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb, blk[0] += SBB, blk[1] += SBB) {
        const float Dh[2] = {__half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[0])))), __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[1]))))};
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            const float eown[2] = {Dh[0] * div255(blk[0][2 + g]) * kHalfScale, Dh[1] * div255(blk[1][2 + g]) * kHalfScale};
            float eff[2][8];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__GFX11__)
                    eff[t][i] = __shfl(eown[t], 2 * i + r0_base);
#else
                    eff[t][i] = __shfl(eown[t], srow[i]);
#endif
                }
            iu8frag_t af[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) af[t][j] = dirx_afrag<C>(blk[t], g, h, j, s_tab);
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q < ntv) {
                    const size_t tr = static_cast<size_t>(trow[q]);
                    const float isq = xs[tr * ngr + gi];
                    const int8_t* b1 = x1 + tr * K + gi * 64 + boff;
                    iacc_t cg0 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                    iacc_t cg1 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                    {
                        uint4 vb[kDirNV];
#pragma unroll
                        for (int v = 0; v < kDirNV; ++v) vb[v] = *reinterpret_cast<const uint4*>(b1 + v * 16);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const iu8frag_t b = dir_frag(vb, j);
                            cg0 = wmma_iu8(af[0][j], b, cg0);
                            cg1 = wmma_iu8(af[1][j], b, cg1);
                        }
                    }
                    if constexpr (NS >= 2) {
                        cg0 = cg0 * 254;
                        cg1 = cg1 * 254;
                        uint4 vb[kDirNV];
                        const int8_t* b2 = b1 + x2_delta;
#pragma unroll
                        for (int v = 0; v < kDirNV; ++v) vb[v] = *reinterpret_cast<const uint4*>(b2 + v * 16);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const iu8frag_t b = dir_frag(vb, j);
                            cg0 = wmma_iu8(af[0][j], b, cg0);
                            cg1 = wmma_iu8(af[1][j], b, cg1);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tot[0][q][i] += (eff[0][i] * isq) * static_cast<float>(cg0[i]);
                        tot[1][q][i] += (eff[1][i] * isq) * static_cast<float>(cg1[i]);
                    }
                }
            }
        }
    }
    // Coalesced epilogue store: transpose each 16-pair x 32-row tile through LDS (bank-conflict-free stride 33)
    // so all 32 lanes write 32 contiguous rows (128 B cache line) per pair instead of 16 random-pair 4-byte scatters.
    __shared__ float sout[4][16][33];
    const int out_r = row0 + lane;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        if (q < ntv) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__GFX11__)
                    sout[warp][l16][16 * t + (2 * i + r0_base)] = tot[t][q][i];
#else
                    sout[warp][l16][16 * t + srow[i]] = tot[t][q][i];
#endif
                }
            __builtin_amdgcn_wave_barrier();
            const int t_end = min(16, nt - 16 * q);
            for (int ti = 0; ti < t_end; ++ti) {
                const int op = __shfl(opair[q], ti);
                if (out_r < rows) {
                    if (out_h16) out_h16[static_cast<size_t>(op) * rows + out_r] = __half_as_ushort(__float2half_rn(sout[warp][ti][lane]));
                    else out[static_cast<size_t>(op) * rows + out_r] = sout[warp][ti][lane];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
#endif
}

template <int C, bool DN, int NS, int NQ>
__global__ void __launch_bounds__(128) k_i8_dirx(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                 const int* __restrict__ perm, const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start,
                                                 const int* __restrict__ exp_cnt, const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const int8_t* __restrict__ x1,
                                                 const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p,
                                                 uint16_t* __restrict__ out_h16 = nullptr) {
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    dirx_body<C, DN, NS, NQ>(sec4, desc, layer_base, slab_ptrs, perm, tile_e[tile], tile_j[tile], exp_start, exp_cnt, top_k, rows, K, I, x1, x2, xs, out, e8p, out_h16);
}

// STRATA_RDNA23: compacted per-code tile launch (zero wasted empty blocks for non-matching codes)
template <int C, bool DN, int NS, int NQ>
__global__ void __launch_bounds__(128) k_i8_dirx_c(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                   const int* __restrict__ perm, const int* __restrict__ code_tile_e, const int* __restrict__ code_tile_j, int code_stride,
                                                   const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, const int* __restrict__ code_ntiles, int top_k, int rows, int K, int I,
                                                   const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p,
                                                   uint16_t* __restrict__ out_h16 = nullptr) {
    const int tile = blockIdx.y;
    if (tile >= code_ntiles[C]) return;
    const int off = C * code_stride + tile;
    dirx_body<C, DN, NS, NQ>(sec4, desc, layer_base, slab_ptrs, perm, code_tile_e[off], code_tile_j[off], exp_start, exp_cnt, top_k, rows, K, I, x1, x2, xs, out, e8p, out_h16);
}
