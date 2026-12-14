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

template <int NQ, int NS, bool SHARE_SCALE = false, bool COALESCED_OUT = false>
__global__ void __launch_bounds__(128) k_i8_dir(const int8_t* __restrict__ qp, const float* __restrict__ ep, int rows, int K, int N, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__GFX11__) || defined(__GFX12__)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 32;
    if (row0 >= rows) return;   // whole wave
    const int tok0 = blockIdx.y * (NQ * 16);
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
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        ap[t] = qp + static_cast<size_t>(r < rows ? r : rows - 1) * K + boff;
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
    const float* epr[2][SHARE_SCALE ? 1 : 8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int i = 0; i < (SHARE_SCALE ? 1 : 8); ++i) {
            const int r = row0 + 16 * t + (SHARE_SCALE ? l16 : dk::wmma_row_of(i, lane));
            epr[t][i] = ep + static_cast<size_t>(r < rows ? r : rows - 1) * ngr;
        }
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
        float eff[2][8];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            if constexpr (SHARE_SCALE) {
                // The first 16 lanes already cover these rows; broadcast the identical float bits.
                const float own = epr[t][0][g];
#pragma unroll
                for (int i = 0; i < 8; ++i) eff[t][i] = __shfl(own, dk::wmma_row_of(i, lane));
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) eff[t][i] = epr[t][i][g];
            }
        }
        float is[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) is[q] = xsr[q][g];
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
                if (q < ntv) {   // wave-uniform: 16-token tiles beyond the batch are skipped
                    uint4 vb[kDirNV];
                    const int8_t* bp = (sl == 0 ? b1p[q] : b2p[q]) + g * 64;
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
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int q = 0; q < NQ; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) tot[t][q][i] += (eff[t][i] * is[q]) * static_cast<float>(cg[t][q][i]);
    }
    out += static_cast<size_t>(blockIdx.z) * zstride;
    if constexpr (COALESCED_OUT) {
        // The caller requires full 128-row blocks so every wave reaches the barrier.
        __shared__ float tile[4][16][33];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) tile[warp][l16][16*t + dk::wmma_row_of(i, lane)] = tot[t][q][i];
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int tok = tok0 + 16*q + i;
                if (tok < N) out[static_cast<size_t>(tok) * out_stride + row0 + lane] = tile[warp][i][lane];
            }
            if (q + 1 < NQ) __syncthreads();
        }
        return;
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = tok0 + 16 * q + l16;
        if (q < ntv && tk < N) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + 16 * t + dk::wmma_row_of(i, lane);
                    if (r < rows) out[static_cast<size_t>(tk) * out_stride + r] = tot[t][q][i];
                }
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

template <int NQ, int NS, bool SHARE_SCALE = false, bool COALESCED_OUT = false>
void dir_run(const int8_t* qp, const float* ep, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 127) / 128), static_cast<unsigned>((N + NQ * 16 - 1) / (NQ * 16)), static_cast<unsigned>(nz));
    k_i8_dir<NQ, NS, SHARE_SCALE, COALESCED_OUT><<<grid, 128, 0, s>>>(qp, ep, rows, K, N, reinterpret_cast<const int8_t*>(g.xh), reinterpret_cast<const int8_t*>(g.xl), g.xs, out, out_stride, zstride);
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
template <int C, int L = 0>
__device__ __forceinline__ iu8frag_t dirx_afrag(const uint8_t* blk, int g, int h, int j, const uint32_t* s_tab) {
    iu8frag_t f;
#if defined(__GFX12__)
    uint32_t w0, w1;
    unpack8<C, L>(blk, g * 8 + h * 4 + j, s_tab, w0, w1);
    const uint2 p = i8_decode8<C>(w0, w1);
    __builtin_memcpy(&f, &p, 8);
#else
    (void) h;
    uint32_t w0, w1, w2, w3;
    unpack8<C, L>(blk, g * 8 + 2 * j, s_tab, w0, w1);
    unpack8<C, L>(blk, g * 8 + 2 * j + 1, s_tab, w2, w3);
    const uint2 p = i8_decode8<C>(w0, w1), q = i8_decode8<C>(w2, w3);
    const uint4 u = make_uint4(p.x, p.y, q.x, q.y);
    __builtin_memcpy(&f, &u, 16);
#endif
    return f;
}

template <int C, bool DN, int NS, int NQ, int L = 0, bool COALESCED_OUT = false>
__device__ __forceinline__ void dirx_body(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                          const int* __restrict__ perm, int e, int jt, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, int top_k, int rows, int K,
                                          int I, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out,
                                          const uint32_t* __restrict__ e8p) {
#if defined(__GFX11__) || defined(__GFX12__)
    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    fill_tab<C, L>(s_tab, e8p, threadIdx.x, 128);   // block-uniform; contains the __syncthreads of the table codes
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
    const uint8_t* wrow[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        wrow[t] = wbase + static_cast<size_t>(r < rows ? r : rows - 1) * nsb * SBB;
    }
    const int* pairs = perm + first;
    const int8_t* b1p[NQ];
    const int8_t* b2p[NQ];
    const float* xsr[NQ];
    int opair[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int ix = 16 * q + l16;
        const int p = pairs[ix < nt ? ix : nt - 1];
        opair[q] = ix < nt ? p : -1;
        const size_t tr = static_cast<size_t>(DN ? p : p / top_k);
        b1p[q] = x1 + tr * K + boff;
        b2p[q] = NS >= 2 ? x2 + tr * K + boff : nullptr;
        xsr[q] = xs + tr * ngr;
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
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk[2] = {wrow[0] + static_cast<size_t>(sb) * SBB, wrow[1] + static_cast<size_t>(sb) * SBB};
        const float Dh[2] = {__half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[0])))), __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[1]))))};
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            const float eown[2] = {Dh[0] * div255(blk[0][2 + g]) * kHalfScale, Dh[1] * div255(blk[1][2 + g]) * kHalfScale};
            iu8frag_t af[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) af[t][j] = dirx_afrag<C, L>(blk[t], g, h, j, s_tab);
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
                            for (int t = 0; t < 2; ++t) cg[t][q] = wmma_iu8(af[t][j], b, cg[t][q]);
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
    if constexpr (COALESCED_OUT) {
        // Caller guarantees rows % 128 == 0 so all 4 warps reach the barrier.
        __shared__ float tile[4][16][33];
        __shared__ int spair[4][16];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (lane < 16) spair[warp][lane] = opair[q];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) tile[warp][l16][16 * t + srow[i]] = tot[t][q][i];
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int p = spair[warp][i];
                if (p >= 0) out[static_cast<size_t>(p) * rows + row0 + lane] = tile[warp][i][lane];
            }
            if (q + 1 < NQ) __syncthreads();
        }
        return;
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        if (opair[q] >= 0) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + 16 * t + srow[i];
                    if (r < rows) out[static_cast<size_t>(opair[q]) * rows + r] = tot[t][q][i];
                }
        }
    }
#endif
}

template <int C, bool DN, int NS, int NQ, int L = 0>
__global__ void __launch_bounds__(128) k_i8_dirx(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                 const int* __restrict__ perm, const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start,
                                                 const int* __restrict__ exp_cnt, const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const int8_t* __restrict__ x1,
                                                 const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    dirx_body<C, DN, NS, NQ, L>(sec4, desc, layer_base, slab_ptrs, perm, tile_e[tile], tile_j[tile], exp_start, exp_cnt, top_k, rows, K, I, x1, x2, xs, out, e8p);
}

// STRATA_RDNA23: compacted per-code tile launch (zero wasted empty blocks for non-matching codes)
template <int C, bool DN, int NS, int NQ, int L = 0, bool COALESCED_OUT = false>
__global__ void __launch_bounds__(128) k_i8_dirx_c(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                   const int* __restrict__ perm, const int* __restrict__ code_tile_e, const int* __restrict__ code_tile_j, int code_stride,
                                                   const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, const int* __restrict__ code_ntiles, int top_k, int rows, int K, int I,
                                                   const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    const int tile = blockIdx.y;
    if (tile >= code_ntiles[C]) return;
    const int off = C * code_stride + tile;
    dirx_body<C, DN, NS, NQ, L, COALESCED_OUT>(sec4, desc, layer_base, slab_ptrs, perm, code_tile_e[off], code_tile_j[off], exp_start, exp_cnt, top_k, rows, K, I, x1, x2, xs, out, e8p);
}
