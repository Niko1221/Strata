// src/kernels/cuda/q4s_expert_hip_wmma.inc - HIP only (included by q4s_expert.cu under STRATA_USE_HIP / __HIPCC__).
//
// The Q4S prompt-expert tile on AMD wave32 WMMA (gfx11: RDNA3 / 3.5, gfx12: RDNA4): the same arithmetic as the CUDA sm_70+
// Tensor-Core kernel k_q4s_tc (64 weight rows x 32 entries per block, weights as exact small integers in fp16, the float
// activations split per 64-group into a power-of-two scaled hi + lo fp16 pair, fp32 group sums scaled by
// D * u / 255 (x 1/2 for the odd-integer codes) and by the group's inverse activation scale).  Like the CUDA kernel it is
// NOT bit-identical to the 0-ULP scalar tile (the group sums are accumulated in a different order); STRATA_Q4S_EXACT=1
// (or STRATA_Q4S_WMMA=0) keeps the scalar tile.  Code 2 (S2_K) always stays on the scalar tile, as on CUDA.
//
// WMMA layout (16x16x16 f16 -> f32, A = the weight tile rows, B = the activation tile tokens):
//   gfx11: a fragment is 16 halves per lane, lane l holds row / token l % 16 (lanes 16..31 repeat 0..15); accumulator
//          element i of lane l is (row 2 i + l / 16, token l % 16).
//   gfx12: a fragment is 8 halves per lane, lane l holds row / token l % 16 and k = 8 (l / 16) .. + 7; accumulator element
//          i of lane l is (row 8 (l / 16) + i, token l % 16).

#if defined(__gfx1200__) || defined(__gfx1201__)
#define Q4S_HW_GFX12 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define Q4S_HW_GFX11 1
#endif

#if defined(Q4S_HW_GFX12)
typedef _Float16 q4s_wfrag_t __attribute__((ext_vector_type(8)));
#else
typedef _Float16 q4s_wfrag_t __attribute__((ext_vector_type(16)));
#endif
typedef float q4s_wacc_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ q4s_wfrag_t q4s_hw_load(const __half* row_k0, int lane) {
    q4s_wfrag_t f;
#if defined(Q4S_HW_GFX12)
    const uint4 v = *reinterpret_cast<const uint4*>(row_k0 + (lane >> 4) * 8);
    __builtin_memcpy(&f, &v, 16);
#else
    (void) lane;
    const uint4 v0 = *reinterpret_cast<const uint4*>(row_k0);
    const uint4 v1 = *reinterpret_cast<const uint4*>(row_k0 + 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f), &v0, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v1, 16);
#endif
    return f;
}

__device__ __forceinline__ q4s_wacc_t q4s_hw_mma(const q4s_wfrag_t& a, const q4s_wfrag_t& b, const q4s_wacc_t& c) {
#if defined(Q4S_HW_GFX12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(Q4S_HW_GFX11)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    return c;   // host pass / targets without WMMA: never launched (q4s_prefill_tc_available is false there)
#endif
}

__device__ __forceinline__ int q4s_hw_row_of(int i, int lane) {
#if defined(Q4S_HW_GFX12)
    return 8 * (lane >> 4) + i;
#else
    return 2 * i + (lane >> 4);
#endif
}

__device__ __forceinline__ uint32_t q4s_hw_pk(float a, float b) {
    const __half2 p = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

// 8 weights (w0, w1) -> 8 exact integers as fp16: signed codes q, the others 2 u - (2^bits - 1) (the half offset doubled).
template <int C>
__device__ __forceinline__ uint4 q4s_hw_decode8(uint32_t w0, uint32_t w1) {
    float q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t byte = ((j < 4 ? w0 : w1) >> (8 * (j & 3))) & 0xFFu;
        if constexpr (code_signed(C)) {
            q[j] = static_cast<float>(static_cast<int8_t>(byte));
        } else {
            constexpr float kC = (C == 2) ? 3.0f : (C == 3) ? 7.0f : (C == 4) ? 15.0f : (C == 5) ? 31.0f : 63.0f;
            q[j] = 2.0f * static_cast<float>(byte) - kC;
        }
    }
    return make_uint4(q4s_hw_pk(q[0], q[1]), q4s_hw_pk(q[2], q[3]), q4s_hw_pk(q[4], q[5]), q4s_hw_pk(q[6], q[7]));
}

// The activation split (the same numbers as the CUDA k_q4s_split_act): per 64-group, a power of two brings the group
// maximum to [2^10, 2^11); hi = fp16(x sc), lo = fp16(x sc - hi), isc = 1 / sc.  One wave32 per group.
__global__ void __launch_bounds__(256)
k_q4s_hw_split_act(const float* __restrict__ x, size_t n_groups,
                   __half* __restrict__ xh, __half* __restrict__ xl, float* __restrict__ isc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5) +
                      static_cast<size_t>(threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
    }
    int e = static_cast<int>((__float_as_uint(am) >> 23) & 255u) - 127;
    e = min(max(e, -100), 100);
    const float sc = __uint_as_float(static_cast<unsigned>(127 + 10 - e) << 23);
    const float isc = __uint_as_float(static_cast<unsigned>(127 + e - 10) << 23);
    const float vx = v.x * sc;
    const float vy = v.y * sc;
    const __half h0 = __float2half_rn(vx);
    const __half h1 = __float2half_rn(vy);
    const __half l0 = __float2half_rn(vx - __half2float(h0));
    const __half l1 = __float2half_rn(vy - __half2float(h1));
    const __half2 hh = __halves2half2(h0, h1);
    const __half2 ll = __halves2half2(l0, l1);
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&hh);
    *reinterpret_cast<uint32_t*>(xl + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&ll);
    if (lane == 0) isc_out[gi] = isc;
}

constexpr int kHwNQ = kTcN / 16;   // 16-token WMMA column blocks per tile (2)
constexpr size_t kHwWsBytes = static_cast<size_t>(kTcM) * kTcLd * 2;          // weight tile, fp16
constexpr size_t kHwXBytes = static_cast<size_t>(kTcN) * kTcLd * 2;            // one activation tile, fp16
constexpr size_t kHwSmemBytes = kHwWsBytes + 2 * kHwXBytes + 2048 + kTcN * 4;  // + s_tab (codes 1, 7) + Sx
static_assert(static_cast<size_t>(kTcN) * kTcCl * 4 <= kHwWsBytes, "the epilogue tile Cb must fit in the weight tile");

// grid (ceil(rows / 64), tiles of code C), block 128 = 4 waves x 16 weight rows.  The weights are decoded straight from
// global memory (no staging); the activation tile of the next 64-group is prefetched into registers.
template <int C, bool DN>
__global__ void __launch_bounds__(128)
k_q4s_hw(const unsigned long long* __restrict__ grp_ptr,
         const int32_t* __restrict__ grp_start,
         const int32_t* __restrict__ tile_g,
         const int32_t* __restrict__ tile_j,
         const int32_t* __restrict__ ntiles_ptr,
         const int32_t* __restrict__ ent_dst,
         const int32_t* __restrict__ ent_tok,
         const __half* __restrict__ xh,
         const __half* __restrict__ xl,
         const float* __restrict__ xs,
         float* __restrict__ out,
         int rows,
         int K,
         const uint32_t* __restrict__ e8p,
         const uint32_t* __restrict__ trit) {
    __shared__ __align__(16) uint8_t smem[kHwSmemBytes];
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;
    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * kTcN;
    const int nt = min(kTcN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
    constexpr int SBB = sb_bytes(C);

    __half* Ws = reinterpret_cast<__half*>(smem);
    __half* Xh = reinterpret_cast<__half*>(smem + kHwWsBytes);
    __half* Xl = reinterpret_cast<__half*>(smem + kHwWsBytes + kHwXBytes);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kHwWsBytes + 2 * kHwXBytes);
    float* Sx = reinterpret_cast<float*>(smem + kHwWsBytes + 2 * kHwXBytes + 2048);
    float* Cb = reinterpret_cast<float*>(smem);   // the weight tile again, after the last group

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kTcM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int wr = tid >> 1;
    const int grow = (row0 + wr < rows) ? (row0 + wr) : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * static_cast<size_t>(nsb) * SBB;

    const int xc8 = (tid & 7) * 8;
    const int xr0 = tid >> 3;  // 0..15
    const int xrow0 = (xr0 < nt) ? (DN ? (first + xr0) : ent_tok[first + xr0]) : -1;
    const int xrow1 = (xr0 + 16 < nt) ? (DN ? (first + xr0 + 16) : ent_tok[first + xr0 + 16]) : -1;
    const int sxrow = (tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    int arow[8];
    bool aok[8];
    const uint8_t* abase[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        arow[i] = warp * 16 + q4s_hw_row_of(i, lane);
        aok[i] = row0 + arow[i] < rows;
        abase[i] = wbase + static_cast<size_t>(aok[i] ? row0 + arow[i] : row0) * static_cast<size_t>(nsb) * SBB;
    }
    float tot[kHwNQ][8];
#pragma unroll
    for (int q = 0; q < kHwNQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[q][i] = 0.0f;

    uint4 rh0 = make_uint4(0, 0, 0, 0), rh1 = make_uint4(0, 0, 0, 0);
    uint4 rl0 = make_uint4(0, 0, 0, 0), rl1 = make_uint4(0, 0, 0, 0);
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
        if (xrow0 >= 0) {
            const size_t o = static_cast<size_t>(xrow0) * static_cast<size_t>(K) + static_cast<size_t>(gi) * 64 + xc8;
            rh0 = *reinterpret_cast<const uint4*>(xh + o);
            rl0 = *reinterpret_cast<const uint4*>(xl + o);
        }
        if (xrow1 >= 0) {
            const size_t o = static_cast<size_t>(xrow1) * static_cast<size_t>(K) + static_cast<size_t>(gi) * 64 + xc8;
            rh1 = *reinterpret_cast<const uint4*>(xh + o);
            rl1 = *reinterpret_cast<const uint4*>(xl + o);
        }
        if (tid < kTcN) {
            rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * static_cast<size_t>(ngr) + gi] : 1.0f;
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(Xh + xr0 * kTcLd + xc8) = rh0;
        *reinterpret_cast<uint4*>(Xl + xr0 * kTcLd + xc8) = rl0;
        *reinterpret_cast<uint4*>(Xh + (xr0 + 16) * kTcLd + xc8) = rh1;
        *reinterpret_cast<uint4*>(Xl + (xr0 + 16) * kTcLd + xc8) = rl1;
        if (tid < kTcN) Sx[tid] = rs;
    };
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        float Dh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            Dh[i] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(abase[i] + static_cast<size_t>(sb) * SBB))));
        }
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = q4s_hw_decode8<C>(w0, w1);
            }
            __syncthreads();   // the group's weight tile and activation tile are complete

            q4s_wacc_t cg[kHwNQ];
#pragma unroll
            for (int q = 0; q < kHwNQ; ++q) cg[q] = q4s_wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const q4s_wfrag_t a = q4s_hw_load(Ws + (warp * 16 + (lane & 15)) * kTcLd + k16 * 16, lane);
#pragma unroll
                for (int q = 0; q < kHwNQ; ++q) {
                    if (q * 16 < nt) {   // block-uniform
                        const int off = (q * 16 + (lane & 15)) * kTcLd + k16 * 16;
                        cg[q] = q4s_hw_mma(a, q4s_hw_load(Xh + off, lane), cg[q]);
                        cg[q] = q4s_hw_mma(a, q4s_hw_load(Xl + off, lane), cg[q]);
                    }
                }
            }
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                eff[i] = aok[i] ? (Dh[i] * div255(abase[i][static_cast<size_t>(sb) * SBB + 2 + g]) * kHalfScale) : 0.0f;
            }
#pragma unroll
            for (int q = 0; q < kHwNQ; ++q) {
                const float sx = Sx[q * 16 + (lane & 15)];
#pragma unroll
                for (int i = 0; i < 8; ++i) tot[q][i] += (eff[i] * sx) * cg[q][i];
            }
            __syncthreads();   // the weight and activation tiles are free again
            if (gi + 1 < nsb * 4) store_x();
        }
    }

#pragma unroll
    for (int q = 0; q < kHwNQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) Cb[(q * 16 + (lane & 15)) * kTcCl + arow[i]] = tot[q][i];
    __syncthreads();

    for (int i = tid; i < kTcN * kTcM; i += 128) {
        const int c = i / kTcM;
        const int r = i - c * kTcM;
        if (c < nt && row0 + r < rows) {
            const int e = first + c;
            const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
            out[dst_row * static_cast<size_t>(rows) + row0 + r] = Cb[c * kTcCl + r];
        }
    }
}

template <int C, bool DN>
void launch_hw_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                    int tile_stride, int max_tiles_tc,
                    const int32_t* ent_dst, const int32_t* ent_tok,
                    const __half* xh, const __half* xl, const float* xs,
                    float* out, int rows, int K,
                    const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    k_q4s_hw<C, DN><<<grid, 128, 0, s>>>(
        grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
        ent_dst, ent_tok, xh, xl, xs, out, rows, K, e8p, trit);
}

// The runtime gate: gfx11 / gfx12 Wave32 INT8 WMMA (or FP16 split if STRATA_Q4S_I8_WMMA=0), and gfx1030/1031/1032
// RDNA2 zero-spill fdot2 prefill. STRATA_Q4S_EXACT=1 or STRATA_Q4S_WMMA=0 keep the scalar tile.

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
#define Q4S_HW_RDNA2 1
#endif

typedef int32_t q4s_i2_t __attribute__((ext_vector_type(2)));
typedef int32_t q4s_i4_t __attribute__((ext_vector_type(4)));
typedef int32_t q4s_i8_t __attribute__((ext_vector_type(8)));
typedef _Float16 q4s_h2_t __attribute__((ext_vector_type(2)));

// Carry-free SWAR decode of 8 weights -> 2 packed uint32 words of signed int8_t.
// Signed codes (1, 7, 8) are already exact signed int8 in w0, w1.
// Unsigned codes (3..6): 2*u - (2^C - 1) fits in [-63, +63]; adding (128 - kC) stays in [65, 191] (zero carry),
// then XOR 0x80 produces exact two's complement signed int8.
template <int C>
__device__ __forceinline__ uint2 q4s_hw_decode8_i8(uint32_t w0, uint32_t w1) {
    if constexpr (code_signed(C)) {
        return make_uint2(w0, w1);
    } else {
        constexpr uint32_t kC = (C == 2) ? 3u : (C == 3) ? 7u : (C == 4) ? 15u : (C == 5) ? 31u : 63u;
        constexpr uint32_t kBias = (128u - kC) * 0x01010101u;
        return make_uint2((((w0 << 1) + kBias) ^ 0x80808080u),
                          (((w1 << 1) + kBias) ^ 0x80808080u));
    }
}

// Fused Stage-2 prefill for HIP INT8 WMMA / RDNA2 sdot4: SwiGLU / S_xd -> FWHT-128 -> in-register per-64 INT8 quant
// directly into (xq_dn, xqs_dn), eliminating the FP32 act_scratch round-trip and separate k_q4s_hw_quant_i8 launch.
__global__ void __launch_bounds__(256)
k_q4s_prefill_act_i8(const unsigned long long* __restrict__ grp_ptr,
                     const int32_t* __restrict__ ent_grp,
                     int n_entries,
                     const float* __restrict__ gu_scratch,
                     int8_t* __restrict__ xq_dn,
                     float* __restrict__ xqs_dn,
                     int n_ff) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_entries) return;
    const int g = ent_grp[e];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
    const __half* sxd = has_sxd ? reinterpret_cast<const __half*>(blob + kQ4sHeaderBytes + hdr->sxd_off) : nullptr;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int n128 = n_ff >> 7;
    const int ngr = n_ff >> 6;
    const float* g_row = gu_scratch + static_cast<size_t>(e) * static_cast<size_t>(2 * n_ff);
    int8_t* xq_row = xq_dn + static_cast<size_t>(e) * static_cast<size_t>(n_ff);
    float* xs_row = xqs_dn + static_cast<size_t>(e) * static_cast<size_t>(ngr);

    for (int b = warp; b < n128; b += nwarps) {
        const int idx = b * 128 + lane * 4;
        float v0 = q4_silu(g_row[idx + 0]) * g_row[n_ff + idx + 0];
        float v1 = q4_silu(g_row[idx + 1]) * g_row[n_ff + idx + 1];
        float v2 = q4_silu(g_row[idx + 2]) * g_row[n_ff + idx + 2];
        float v3 = q4_silu(g_row[idx + 3]) * g_row[n_ff + idx + 3];
        if (sxd != nullptr) {
            v0 /= __half2float(sxd[idx + 0]);
            v1 /= __half2float(sxd[idx + 1]);
            v2 /= __half2float(sxd[idx + 2]);
            v3 /= __half2float(sxd[idx + 3]);
        }
        fwht128_warp(v0, v1, v2, v3, lane);
        // 16 consecutive lanes x 4 floats = 64 floats = 1 quantization group (half-warp reduce).
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
        const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv)))));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv)))));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v2 * inv)))));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v3 * inv)))));
        *reinterpret_cast<uint32_t*>(xq_row + idx) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if ((lane & 15) == 0) xs_row[b * 2 + (lane >> 4)] = sc;
    }
}

// Symmetric per-64-group activation quantizer for Wave32 INT8 WMMA: 1 wave32 per 64 floats -> int8[64] + float scale.
__global__ void __launch_bounds__(256)
k_q4s_hw_quant_i8(const float* __restrict__ x, size_t n_groups,
                  int8_t* __restrict__ xq, float* __restrict__ xqs) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5) +
                      static_cast<size_t>(threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
    }
    const float sc = am * (1.0f / 127.0f);
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv_sc)));
    const int q1 = max(-127, min(127, __float2int_rn(v.y * inv_sc)));
    int8_t* dst = xq + gi * 64 + lane * 2;
    dst[0] = static_cast<int8_t>(q0);
    dst[1] = static_cast<int8_t>(q1);
    if (lane == 0) xqs[gi] = sc;
}

#if defined(Q4S_HW_GFX12)
constexpr int kHwI8Ld = 72;   // 18 banks: zero bank conflicts on ds_read_b64 (v2i32) across 16 rows on RDNA4
#else
constexpr int kHwI8Ld = 80;   // 20 banks: zero bank conflicts on ds_read_b128 (v4i32) across 8 rows on RDNA3/3.5
#endif

// 1-pass Wave32 INT8 WMMA Q4S grouped prefill (RDNA4 gfx120x & RDNA3/3.5 gfx11xx):
// TN=64 for large prompts (2x weight/unpack/barrier reuse, 4 WMMAs per weight load) and TN=32 for small prompts.
// Caches per-superblock row scales s_eff[64][4] in LDS (zero global scale loads inside the inner group loop).
template <int C, bool DN, int TN>
__global__ void __launch_bounds__(128, TN == 64 ? 2 : 4)
k_q4s_hw_i8(const unsigned long long* __restrict__ grp_ptr,
            const int32_t* __restrict__ grp_start,
            const int32_t* __restrict__ tile_g,
            const int32_t* __restrict__ tile_j,
            const int32_t* __restrict__ ntiles_ptr,
            const int32_t* __restrict__ ent_dst,
            const int32_t* __restrict__ ent_tok,
            const int8_t* __restrict__ xq,
            const float* __restrict__ xs,
            float* __restrict__ out,
            int rows,
            int K,
            const uint32_t* __restrict__ e8p,
            const uint32_t* __restrict__ trit) {
#if defined(Q4S_HW_GFX12) || defined(Q4S_HW_GFX11)
    constexpr int NQ = TN / 16;   // 2 (TN=32) or 4 (TN=64)
    constexpr size_t kWsB = static_cast<size_t>(kTcM) * kHwI8Ld;
    constexpr size_t kXsB = static_cast<size_t>(TN) * kHwI8Ld;
    constexpr size_t kWorkB = kWsB + kXsB + 2048 + static_cast<size_t>(kTcM) * 4 * 4 + static_cast<size_t>(TN) * 4;
    constexpr size_t kCbB = static_cast<size_t>(32) * kTcCl * 4;   // 32-col output flush chunk (8.3 KiB)
    constexpr size_t kSmemB = (kWorkB > kCbB) ? kWorkB : kCbB;
    __shared__ __align__(16) uint8_t smem[kSmemB];

    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;
    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * TN;
    const int nt = min(TN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
    constexpr int SBB = sb_bytes(C);

    int8_t* Ws = reinterpret_cast<int8_t*>(smem);
    int8_t* Xs = reinterpret_cast<int8_t*>(smem + kWsB);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kWsB + kXsB);
    float* s_eff = reinterpret_cast<float*>(smem + kWsB + kXsB + 2048);   // [64][4]
    float* Sx = s_eff + kTcM * 4;
    float* Cb = reinterpret_cast<float*>(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int row0 = static_cast<int>(blockIdx.x) * kTcM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int wr = tid >> 1;
    const bool wok = (row0 + wr < rows);
    const int grow = wok ? (row0 + wr) : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * static_cast<size_t>(nsb) * SBB;

    // 128 threads load TN token rows x 64 bytes: 1 uint4/thread for TN=32, 2 uint4/thread for TN=64
    const int xr0 = tid >> 2;        // 0..31
    const int xc16 = (tid & 3) * 16;
    const int xrow0 = (xr0 < nt) ? (DN ? (first + xr0) : ent_tok[first + xr0]) : -1;
    const int xrow1 = (TN == 64 && xr0 + 32 < nt) ? (DN ? (first + xr0 + 32) : ent_tok[first + xr0 + 32]) : -1;
    const int sxrow = (tid < TN && tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    int arow[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        arow[i] = warp * 16 + q4s_hw_row_of(i, lane);
    }
    float tot[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[q][i] = 0.0f;

    uint4 rx0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rx1 = make_uint4(0u, 0u, 0u, 0u);
    float rs = 0.0f;
    auto fetch_x = [&](int gi) {
        if (xrow0 >= 0) {
            rx0 = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(xrow0) * static_cast<size_t>(K) +
                                                  static_cast<size_t>(gi) * 64 + xc16);
        }
        if constexpr (TN == 64) {
            if (xrow1 >= 0) {
                rx1 = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(xrow1) * static_cast<size_t>(K) +
                                                      static_cast<size_t>(gi) * 64 + xc16);
            }
        }
        if (tid < TN) {
            rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * static_cast<size_t>(ngr) + gi] : 0.0f;
        }
    };
    auto store_x = [&]() {
        int8_t* dst0 = Xs + xr0 * kHwI8Ld + xc16;
        *reinterpret_cast<uint2*>(dst0) = make_uint2(rx0.x, rx0.y);
        *reinterpret_cast<uint2*>(dst0 + 8) = make_uint2(rx0.z, rx0.w);
        if constexpr (TN == 64) {
            int8_t* dst1 = Xs + (xr0 + 32) * kHwI8Ld + xc16;
            *reinterpret_cast<uint2*>(dst1) = make_uint2(rx1.x, rx1.y);
            *reinterpret_cast<uint2*>(dst1 + 8) = make_uint2(rx1.z, rx1.w);
        }
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
#if defined(Q4S_HW_GFX12)
    const int l_hk = (lane >> 4) * 8;
#endif

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        // One thread per weight row populates all 4 group effective scales in LDS (zero redundant global loads!)
        if ((tid & 1) == 0) {
            const float dh = wok ? (__half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk)))) * kHalfScale) : 0.0f;
            const uint32_t u4 = static_cast<uint32_t>(blk[2]) |
                                (static_cast<uint32_t>(blk[3]) << 8) |
                                (static_cast<uint32_t>(blk[4]) << 16) |
                                (static_cast<uint32_t>(blk[5]) << 24);
            s_eff[wr * 4 + 0] = dh * div255(u4 & 0xFFu);
            s_eff[wr * 4 + 1] = dh * div255((u4 >> 8) & 0xFFu);
            s_eff[wr * 4 + 2] = dh * div255((u4 >> 16) & 0xFFu);
            s_eff[wr * 4 + 3] = dh * div255((u4 >> 24) & 0xFFu);
        }
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint2* wd = reinterpret_cast<uint2*>(Ws + wr * kHwI8Ld + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = q4s_hw_decode8_i8<C>(w0, w1);
            }
            __syncthreads();

            q4s_i8_t ig[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) ig[q] = q4s_i8_t{0, 0, 0, 0, 0, 0, 0, 0};

#if defined(Q4S_HW_GFX12)
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const q4s_i2_t a = *reinterpret_cast<const q4s_i2_t*>(
                    Ws + (warp * 16 + l16) * kHwI8Ld + k16 * 16 + l_hk);
                const q4s_i2_t b0 = *reinterpret_cast<const q4s_i2_t*>(
                    Xs + l16 * kHwI8Ld + k16 * 16 + l_hk);
                __builtin_amdgcn_s_setprio(1);
                ig[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b0, ig[0], false);
                if (16 < nt) {
                    const q4s_i2_t b1 = *reinterpret_cast<const q4s_i2_t*>(
                        Xs + (16 + l16) * kHwI8Ld + k16 * 16 + l_hk);
                    ig[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b1, ig[1], false);
                }
                if constexpr (NQ == 4) {
                    if (32 < nt) {
                        const q4s_i2_t b2 = *reinterpret_cast<const q4s_i2_t*>(
                            Xs + (32 + l16) * kHwI8Ld + k16 * 16 + l_hk);
                        ig[2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b2, ig[2], false);
                    }
                    if (48 < nt) {
                        const q4s_i2_t b3 = *reinterpret_cast<const q4s_i2_t*>(
                            Xs + (48 + l16) * kHwI8Ld + k16 * 16 + l_hk);
                        ig[3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b3, ig[3], false);
                    }
                }
                __builtin_amdgcn_s_setprio(0);
            }
#else
#pragma unroll 2
            for (int k16 = 0; k16 < 4; ++k16) {
                const q4s_i4_t a = *reinterpret_cast<const q4s_i4_t*>(
                    Ws + (warp * 16 + l16) * kHwI8Ld + k16 * 16);
                const q4s_i4_t b0 = *reinterpret_cast<const q4s_i4_t*>(
                    Xs + l16 * kHwI8Ld + k16 * 16);
                ig[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b0, ig[0], false);
                if (16 < nt) {
                    const q4s_i4_t b1 = *reinterpret_cast<const q4s_i4_t*>(
                        Xs + (16 + l16) * kHwI8Ld + k16 * 16);
                    ig[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b1, ig[1], false);
                }
                if constexpr (NQ == 4) {
                    if (32 < nt) {
                        const q4s_i4_t b2 = *reinterpret_cast<const q4s_i4_t*>(
                            Xs + (32 + l16) * kHwI8Ld + k16 * 16);
                        ig[2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b2, ig[2], false);
                    }
                    if (48 < nt) {
                        const q4s_i4_t b3 = *reinterpret_cast<const q4s_i4_t*>(
                            Xs + (48 + l16) * kHwI8Ld + k16 * 16);
                        ig[3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b3, ig[3], false);
                    }
                }
            }
#endif
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = s_eff[arow[i] * 4 + g];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q * 16 < nt) {
                    const float sx = Sx[q * 16 + l16];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tot[q][i] = fmaf(eff[i] * sx, static_cast<float>(ig[q][i]), tot[q][i]);
                    }
                }
            }
            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

    // Flush output via 32-col Cb staging buffer (keeps LDS <= 12.8 KiB even for TN=64)
#pragma unroll
    for (int half_q = 0; half_q < NQ; half_q += 2) {
        if (half_q * 16 >= nt) break;
        if (half_q > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) Cb[(q * 16 + l16) * kTcCl + arow[i]] = tot[half_q + q][i];
        __syncthreads();
        const int c_base = half_q * 16;
        const int c_lim = min(32, nt - c_base);
        for (int i = tid; i < c_lim * kTcM; i += 128) {
            const int c = i / kTcM;
            const int r = i - c * kTcM;
            if (row0 + r < rows) {
                const int e = first + c_base + c;
                const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
                out[dst_row * static_cast<size_t>(rows) + row0 + r] = Cb[c * kTcCl + r];
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles_ptr;
    (void) ent_dst; (void) ent_tok; (void) xq; (void) xs; (void) out;
    (void) rows; (void) K; (void) e8p; (void) trit;
#endif
}

template <int C, bool DN>
void launch_hw_i8_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                       const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                       int tile_stride, int max_tiles_tc, int tn,
                       const int32_t* ent_dst, const int32_t* ent_tok,
                       const int8_t* xq, const float* xs,
                       float* out, int rows, int K,
                       const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    if (tn == 64) {
        k_q4s_hw_i8<C, DN, 64><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    } else {
        k_q4s_hw_i8<C, DN, 32><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    }
}

// ------------------------------------------------------------------------------------------------
// RDNA4 (gfx1200 / gfx1201) dedicated 128x64 Wave32 INT8 WMMA Q4S grouped prefill:
//   - 256 threads = 8 waves (4 M-warps x 2 N-warps), each warp computes 32x32 (2x2 WMMA tiles)
//   - 2x activation LDS reuse & 2x fewer codebook/activation loads vs 64x64
//   - kHwI8Ld = 72 (18 banks -> 0 bank conflicts on ds_read_b64), s_setprio(1/0) around full k16 loop
//   - Zero-LDS direct coalesced float4 epilogue stores (gfx12 accumulator rows are 8-contiguous!)
// ------------------------------------------------------------------------------------------------
template <int C, bool DN>
__global__ void __launch_bounds__(256, 2)
k_q4s_hw_i8_r97_128x64(const unsigned long long* __restrict__ grp_ptr,
                       const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ tile_g,
                       const int32_t* __restrict__ tile_j,
                       const int32_t* __restrict__ ntiles_ptr,
                       const int32_t* __restrict__ ent_dst,
                       const int32_t* __restrict__ ent_tok,
                       const int8_t* __restrict__ xq,
                       const float* __restrict__ xs,
                       float* __restrict__ out,
                       int rows,
                       int K,
                       const uint32_t* __restrict__ e8p,
                       const uint32_t* __restrict__ trit) {
#if defined(Q4S_HW_GFX12)
    constexpr int TM = 128;
    constexpr int TN = 64;
    constexpr size_t kWsB = static_cast<size_t>(TM) * kHwI8Ld;
    constexpr size_t kXsB = static_cast<size_t>(TN) * kHwI8Ld;
    constexpr size_t kSmemB = kWsB + kXsB + 2048 + static_cast<size_t>(TM) * 4 * 4 + static_cast<size_t>(TN) * 4;
    __shared__ __align__(16) uint8_t smem[kSmemB];

    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;
    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * TN;
    const int nt = min(TN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
    constexpr int SBB = sb_bytes(C);

    int8_t* Ws = reinterpret_cast<int8_t*>(smem);
    int8_t* Xs = reinterpret_cast<int8_t*>(smem + kWsB);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kWsB + kXsB);
    float* s_eff = reinterpret_cast<float*>(smem + kWsB + kXsB + 2048);   // [128][4]
    float* Sx = s_eff + TM * 4;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int l_hk = (lane >> 4) * 8;
    const int wm = warp >> 1;    // 0..3 -> 32 rows each
    const int wn = warp & 1;     // 0..1 -> 32 cols each
    const int row0 = static_cast<int>(blockIdx.x) * TM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;

    // 256 threads cooperatively unpack 128 weight rows x 64 bytes (2 threads/row)
    const int wr = tid >> 1;
    const int wh = tid & 1;
    const bool wok = (row0 + wr < rows);
    const int grow = wok ? (row0 + wr) : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * static_cast<size_t>(nsb) * SBB;

    // 256 threads cooperatively load 64 token rows x 64 bytes (1 uint4/thread!)
    const int xr = tid >> 2;
    const int xc16 = (tid & 3) * 16;
    const int xrow = (xr < nt) ? (DN ? (first + xr) : ent_tok[first + xr]) : -1;
    const int sxrow = (tid < TN && tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 256);

    float tot[2][2][8];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[m][n][i] = 0.0f;

    uint4 rx = make_uint4(0u, 0u, 0u, 0u);
    float rs = 0.0f;
    auto fetch_x = [&](int gi) {
        if (xrow >= 0) {
            rx = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(xrow) * static_cast<size_t>(K) +
                                                 static_cast<size_t>(gi) * 64 + xc16);
        }
        if (tid < TN) {
            rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * static_cast<size_t>(ngr) + gi] : 0.0f;
        }
    };
    auto store_x = [&]() {
        int8_t* dst = Xs + xr * kHwI8Ld + xc16;
        *reinterpret_cast<uint2*>(dst) = make_uint2(rx.x, rx.y);
        *reinterpret_cast<uint2*>(dst + 8) = make_uint2(rx.z, rx.w);
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
    const bool has_n0 = (wn * 32 < nt);
    const bool has_n1 = (wn * 32 + 16 < nt);
    const int ar0_base = wm * 32 + l_hk;
    const int ar1_base = wm * 32 + 16 + l_hk;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        if (wh == 0) {
            const float dh = wok ? (__half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk)))) * kHalfScale) : 0.0f;
            const uint32_t u4 = static_cast<uint32_t>(blk[2]) |
                                (static_cast<uint32_t>(blk[3]) << 8) |
                                (static_cast<uint32_t>(blk[4]) << 16) |
                                (static_cast<uint32_t>(blk[5]) << 24);
            s_eff[wr * 4 + 0] = dh * div255(u4 & 0xFFu);
            s_eff[wr * 4 + 1] = dh * div255((u4 >> 8) & 0xFFu);
            s_eff[wr * 4 + 2] = dh * div255((u4 >> 16) & 0xFFu);
            s_eff[wr * 4 + 3] = dh * div255((u4 >> 24) & 0xFFu);
        }
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint2* wd = reinterpret_cast<uint2*>(Ws + wr * kHwI8Ld + wh * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + wh * 4 + c, s_tab, w0, w1);
                wd[c] = q4s_hw_decode8_i8<C>(w0, w1);
            }
            __syncthreads();

            if (has_n0) {
                q4s_i8_t ig00 = {0, 0, 0, 0, 0, 0, 0, 0};
                q4s_i8_t ig10 = {0, 0, 0, 0, 0, 0, 0, 0};
                q4s_i8_t ig01 = {0, 0, 0, 0, 0, 0, 0, 0};
                q4s_i8_t ig11 = {0, 0, 0, 0, 0, 0, 0, 0};

                __builtin_amdgcn_s_setprio(1);
#pragma unroll
                for (int k16 = 0; k16 < 4; ++k16) {
                    const int koff = k16 * 16 + l_hk;
                    const q4s_i2_t a0 = *reinterpret_cast<const q4s_i2_t*>(Ws + (wm * 32 + l16) * kHwI8Ld + koff);
                    const q4s_i2_t a1 = *reinterpret_cast<const q4s_i2_t*>(Ws + (wm * 32 + 16 + l16) * kHwI8Ld + koff);
                    const q4s_i2_t b0 = *reinterpret_cast<const q4s_i2_t*>(Xs + (wn * 32 + l16) * kHwI8Ld + koff);
                    ig00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, ig00, false);
                    ig10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, ig10, false);
                    if (has_n1) {
                        const q4s_i2_t b1 = *reinterpret_cast<const q4s_i2_t*>(Xs + (wn * 32 + 16 + l16) * kHwI8Ld + koff);
                        ig01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, ig01, false);
                        ig11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, ig11, false);
                    }
                }
                __builtin_amdgcn_s_setprio(0);

                float eff0[8], eff1[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    eff0[i] = s_eff[(ar0_base + i) * 4 + g];
                    eff1[i] = s_eff[(ar1_base + i) * 4 + g];
                }
                const float sx0 = Sx[wn * 32 + l16];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tot[0][0][i] = fmaf(eff0[i] * sx0, static_cast<float>(ig00[i]), tot[0][0][i]);
                    tot[1][0][i] = fmaf(eff1[i] * sx0, static_cast<float>(ig10[i]), tot[1][0][i]);
                }
                if (has_n1) {
                    const float sx1 = Sx[wn * 32 + 16 + l16];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tot[0][1][i] = fmaf(eff0[i] * sx1, static_cast<float>(ig01[i]), tot[0][1][i]);
                        tot[1][1][i] = fmaf(eff1[i] * sx1, static_cast<float>(ig11[i]), tot[1][1][i]);
                    }
                }
            }
            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

    // Zero-LDS direct coalesced float4 epilogue: gfx12 accumulator i=0..7 is 8 contiguous output rows!
    auto store8 = [&](int lc, int r_local, const float v[8]) {
        if (lc >= nt) return;
        const int gr = row0 + r_local;
        if (gr >= rows) return;
        const int e = first + lc;
        const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
        float* dst = out + dst_row * static_cast<size_t>(rows) + gr;
        if (gr + 7 < rows && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (gr + i < rows) dst[i] = v[i];
            }
        }
    };
    if (has_n0) {
        const int lc0 = wn * 32 + l16;
        store8(lc0, ar0_base, tot[0][0]);
        store8(lc0, ar1_base, tot[1][0]);
    }
    if (has_n1) {
        const int lc1 = wn * 32 + 16 + l16;
        store8(lc1, ar0_base, tot[0][1]);
        store8(lc1, ar1_base, tot[1][1]);
    }
#else
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles_ptr;
    (void) ent_dst; (void) ent_tok; (void) xq; (void) xs; (void) out;
    (void) rows; (void) K; (void) e8p; (void) trit;
#endif
}

template <int C, bool DN>
void launch_hw_i8_r97_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                           int tile_stride, int max_tiles_tc, int tn,
                           const int32_t* ent_dst, const int32_t* ent_tok,
                           const int8_t* xq, const float* xs,
                           float* out, int rows, int K,
                           const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    if (tn == 64) {
        const dim3 grid((rows + 127) / 128, max_tiles_tc);
        k_q4s_hw_i8_r97_128x64<C, DN><<<grid, 256, 0, s>>>(
            grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    } else {
        const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
        k_q4s_hw_i8<C, DN, 32><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    }
}

// ------------------------------------------------------------------------------------------------
// RDNA4 (gfx1200 / gfx1201) dedicated HIP-Graph-capturable Q4S Decode / Verify Kernels:
//   - TB=8 LDS sdot4 (8 entries staged in 19 KiB LDS, 2 rows/warp = 8 rows/CTA, 128 threads)
//   - Specialized cnt==1 / cnt<=4 / cnt<=8 loops: minimal VGPRs at T=1, 8x weight reuse at T=9..32 & C8..C64
//   - Fused Stage-2 SwiGLU / S_xd -> FWHT-128 -> in-register INT8 quant directly into act_scratch
// ------------------------------------------------------------------------------------------------
template <bool DN>
__global__ void __launch_bounds__(128, 3)
k_q4s_grouped_sdot4_r97(const unsigned long long* __restrict__ grp_ptr,
                        const int32_t* __restrict__ grp_start,
                        const int32_t* __restrict__ n_groups_dev,
                        int cap_groups,
                        const int32_t* __restrict__ ent_dst,
                        const int32_t* __restrict__ ent_tok,
                        const void* __restrict__ act_in,
                        size_t dn_xs_byte_off,
                        float* __restrict__ out,
                        int rows,
                        int K,
                        const uint32_t* __restrict__ e8p,
                        const uint32_t* __restrict__ trit) {
#if defined(Q4S_HW_GFX12)
    constexpr int kTB = 8;
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ __align__(16) uint32_t s_xq[kTB][512];   // up to 8 entries x 2048 int8 (16 KiB)
    __shared__ __align__(16) float s_xs[kTB][32];       // up to 8 entries x 32 64-elem scales (1 KiB)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 8 + warp * 2;
    const int r1 = r0 + 1;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int nw_row = K >> 2;
    const int g_sub = lane >> 3;
    int tab_kind = 0;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
        const int sbb = sb_bytes(code);
        if (sbb == 0) continue;

        ensure_tab_dyn(code, tab_kind, s_tab, e8p, trit, tid, 128);

        const uint8_t* body = blob + kQ4sHeaderBytes;
        const uint8_t* wbase = body + (DN ? hdr->dn_off : hdr->gu_off);
        const int sr0 = (r0 < rows) ? r0 : (rows - 1);
        const int sr1 = (r1 < rows) ? r1 : (rows - 1);
        const size_t row_stride = static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
        const uint8_t* rowp0 = wbase + static_cast<size_t>(sr0) * row_stride;
        const uint8_t* rowp1 = wbase + static_cast<size_t>(sr1) * row_stride;
        const bool is_sgn = code_signed(code);
        const uint32_t kC = is_sgn ? 0u : ((1u << code) - 1u);
        const uint32_t kBias = is_sgn ? 0u : ((128u - kC) * 0x01010101u);
        const float hscale = is_sgn ? 1.0f : 0.5f;

        for (int e0 = s0; e0 < s1; e0 += kTB) {
            const int cnt = min(kTB, s1 - e0);
            if constexpr (!DN) {
                const float* xr = reinterpret_cast<const float*>(act_in);
                const int total_g = cnt * ngr;
                for (int idx = warp; idx < total_g; idx += 4) {
                    const int j = idx / ngr;
                    const int gi = idx - j * ngr;
                    const int tok = ent_tok[e0 + j];
                    const float2 v = *reinterpret_cast<const float2*>(
                        xr + static_cast<size_t>(tok) * static_cast<size_t>(K) + gi * 64 + lane * 2);
                    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
                    const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
                    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
                    const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
                    const uint32_t lo16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
                    const uint32_t hi16 = __shfl_xor_sync(kFullMask, lo16, 1);
                    if ((lane & 1) == 0) s_xq[j][gi * 16 + (lane >> 1)] = lo16 | (hi16 << 16);
                    if (lane == 0) s_xs[j][gi] = sc;
                }
            } else {
                const uint32_t* xq_all = reinterpret_cast<const uint32_t*>(act_in);
                const float* xs_all = reinterpret_cast<const float*>(
                    reinterpret_cast<const uint8_t*>(act_in) + dn_xs_byte_off);
                const int total_w = cnt * nw_row;
                for (int idx = tid; idx < total_w; idx += 128) {
                    const int j = idx / nw_row;
                    const int wi = idx - j * nw_row;
                    s_xq[j][wi] = xq_all[static_cast<size_t>(e0 + j) * static_cast<size_t>(nw_row) + wi];
                }
                const int total_g = cnt * ngr;
                for (int idx = tid; idx < total_g; idx += 128) {
                    const int j = idx / ngr;
                    const int gi = idx - j * ngr;
                    s_xs[j][gi] = xs_all[static_cast<size_t>(e0 + j) * static_cast<size_t>(ngr) + gi];
                }
            }
            __syncthreads();

            auto store_pair = [&](int j, float v0, float v1) {
                if (lane == 0 && r0 < rows) {
                    const size_t dr = DN ? static_cast<size_t>(ent_dst ? ent_dst[e0 + j] : (e0 + j))
                                         : static_cast<size_t>(e0 + j);
                    const size_t base = dr * static_cast<size_t>(rows);
                    out[base + r0] = v0;
                    if (r1 < rows) out[base + r1] = v1;
                }
            };

            if (cnt == 1) {
                float a0 = 0.0f, a1 = 0.0f;
                if (r0 < rows) {
#pragma unroll 1
                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint8_t* blk0 = rowp0 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const uint8_t* blk1 = rowp1 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const float eff0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk0)))) * div255(blk0[2 + g_sub]) * hscale;
                        const float eff1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk1)))) * div255(blk1[2 + g_sub]) * hscale;
                        uint32_t w0a, w1a, w0b, w1b;
                        unpack8_dyn(code, blk0, lane, s_tab, w0a, w1a);
                        unpack8_dyn(code, blk1, lane, s_tab, w0b, w1b);
                        if (!is_sgn) {
                            w0a = ((w0a << 1) + kBias) ^ 0x80808080u;
                            w1a = ((w1a << 1) + kBias) ^ 0x80808080u;
                            w0b = ((w0b << 1) + kBias) ^ 0x80808080u;
                            w1b = ((w1b << 1) + kBias) ^ 0x80808080u;
                        }
                        const int gi = sb * 4 + g_sub;
                        const int wi = sb * 64 + lane * 2;
                        const int32_t x0 = static_cast<int32_t>(s_xq[0][wi]);
                        const int32_t x1 = static_cast<int32_t>(s_xq[0][wi + 1]);
                        const float xs = s_xs[0][gi];
                        int32_t da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0a), true, x0, 0, false);
                        da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1a), true, x1, da, false);
                        a0 = fmaf(eff0 * xs, static_cast<float>(da), a0);
                        int32_t db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0b), true, x0, 0, false);
                        db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1b), true, x1, db, false);
                        a1 = fmaf(eff1 * xs, static_cast<float>(db), a1);
                    }
                }
                store_pair(0, warp_sum(a0), warp_sum(a1));
            } else if (cnt <= 4) {
                float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (r0 < rows) {
#pragma unroll 1
                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint8_t* blk0 = rowp0 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const uint8_t* blk1 = rowp1 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const float eff0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk0)))) * div255(blk0[2 + g_sub]) * hscale;
                        const float eff1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk1)))) * div255(blk1[2 + g_sub]) * hscale;
                        uint32_t w0a, w1a, w0b, w1b;
                        unpack8_dyn(code, blk0, lane, s_tab, w0a, w1a);
                        unpack8_dyn(code, blk1, lane, s_tab, w0b, w1b);
                        if (!is_sgn) {
                            w0a = ((w0a << 1) + kBias) ^ 0x80808080u;
                            w1a = ((w1a << 1) + kBias) ^ 0x80808080u;
                            w0b = ((w0b << 1) + kBias) ^ 0x80808080u;
                            w1b = ((w1b << 1) + kBias) ^ 0x80808080u;
                        }
                        const int gi = sb * 4 + g_sub;
                        const int wi = sb * 64 + lane * 2;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (j < cnt) {
                                const int32_t x0 = static_cast<int32_t>(s_xq[j][wi]);
                                const int32_t x1 = static_cast<int32_t>(s_xq[j][wi + 1]);
                                const float xs = s_xs[j][gi];
                                int32_t da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0a), true, x0, 0, false);
                                da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1a), true, x1, da, false);
                                a0[j] = fmaf(eff0 * xs, static_cast<float>(da), a0[j]);
                                int32_t db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0b), true, x0, 0, false);
                                db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1b), true, x1, db, false);
                                a1[j] = fmaf(eff1 * xs, static_cast<float>(db), a1[j]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < cnt) store_pair(j, warp_sum(a0[j]), warp_sum(a1[j]));
                }
            } else {
                float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (r0 < rows) {
#pragma unroll 1
                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint8_t* blk0 = rowp0 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const uint8_t* blk1 = rowp1 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const float eff0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk0)))) * div255(blk0[2 + g_sub]) * hscale;
                        const float eff1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk1)))) * div255(blk1[2 + g_sub]) * hscale;
                        uint32_t w0a, w1a, w0b, w1b;
                        unpack8_dyn(code, blk0, lane, s_tab, w0a, w1a);
                        unpack8_dyn(code, blk1, lane, s_tab, w0b, w1b);
                        if (!is_sgn) {
                            w0a = ((w0a << 1) + kBias) ^ 0x80808080u;
                            w1a = ((w1a << 1) + kBias) ^ 0x80808080u;
                            w0b = ((w0b << 1) + kBias) ^ 0x80808080u;
                            w1b = ((w1b << 1) + kBias) ^ 0x80808080u;
                        }
                        const int gi = sb * 4 + g_sub;
                        const int wi = sb * 64 + lane * 2;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < cnt) {
                                const int32_t x0 = static_cast<int32_t>(s_xq[j][wi]);
                                const int32_t x1 = static_cast<int32_t>(s_xq[j][wi + 1]);
                                const float xs = s_xs[j][gi];
                                int32_t da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0a), true, x0, 0, false);
                                da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1a), true, x1, da, false);
                                a0[j] = fmaf(eff0 * xs, static_cast<float>(da), a0[j]);
                                int32_t db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0b), true, x0, 0, false);
                                db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1b), true, x1, db, false);
                                a1[j] = fmaf(eff1 * xs, static_cast<float>(db), a1[j]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < cnt) store_pair(j, warp_sum(a0[j]), warp_sum(a1[j]));
                }
            }
            __syncthreads();
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups_dev; (void) cap_groups;
    (void) ent_dst; (void) ent_tok; (void) act_in; (void) dn_xs_byte_off;
    (void) out; (void) rows; (void) K; (void) e8p; (void) trit;
#endif
}

// Fused Stage-2 for RDNA4 sdot4 decode/verify: SwiGLU / S_xd -> FWHT-128 -> in-register per-64 INT8 quant into act_scratch.
__global__ void __launch_bounds__(256)
k_q4s_grouped_act_i8_r97(const unsigned long long* __restrict__ grp_ptr,
                         const int32_t* __restrict__ grp_start,
                         const int32_t* __restrict__ n_groups_dev,
                         int cap_groups,
                         const float* __restrict__ gu_scratch,
                         void* __restrict__ act_scratch,
                         size_t dn_xs_byte_off,
                         int n_ff) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int n128 = n_ff >> 7;
    const int ngr = n_ff >> 6;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;
    uint8_t* xq_base = reinterpret_cast<uint8_t*>(act_scratch);
    float* xs_base = reinterpret_cast<float*>(xq_base + dn_xs_byte_off);

    for (int g = static_cast<int>(blockIdx.x); g < ng; g += static_cast<int>(gridDim.x)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
        const __half* sxd = has_sxd ? reinterpret_cast<const __half*>(blob + kQ4sHeaderBytes + hdr->sxd_off) : nullptr;

        for (int e = s0; e < s1; ++e) {
            const float* g_row = gu_scratch + static_cast<size_t>(e) * static_cast<size_t>(2 * n_ff);
            uint8_t* xq_row = xq_base + static_cast<size_t>(e) * static_cast<size_t>(n_ff);
            float* xs_row = xs_base + static_cast<size_t>(e) * static_cast<size_t>(ngr);
            for (int b = warp; b < n128; b += nwarps) {
                const int idx = b * 128 + lane * 4;
                float v0 = q4_silu(g_row[idx + 0]) * g_row[n_ff + idx + 0];
                float v1 = q4_silu(g_row[idx + 1]) * g_row[n_ff + idx + 1];
                float v2 = q4_silu(g_row[idx + 2]) * g_row[n_ff + idx + 2];
                float v3 = q4_silu(g_row[idx + 3]) * g_row[n_ff + idx + 3];
                if (sxd != nullptr) {
                    v0 /= __half2float(sxd[idx + 0]);
                    v1 /= __half2float(sxd[idx + 1]);
                    v2 /= __half2float(sxd[idx + 2]);
                    v3 /= __half2float(sxd[idx + 3]);
                }
                fwht128_warp(v0, v1, v2, v3, lane);
                float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
                const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
                const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
                const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv)))));
                const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv)))));
                const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v2 * inv)))));
                const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v3 * inv)))));
                *reinterpret_cast<uint32_t*>(xq_row + idx) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if ((lane & 15) == 0) xs_row[b * 2 + (lane >> 4)] = sc;
            }
        }
    }
}

inline bool q4s_r97_sdot4_env_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_R97_SDOT4");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// ------------------------------------------------------------------------------------------------
// RDNA2 (gfx1030 / gfx1031 / gfx1032) zero-spill INT8 sdot4 Q4S grouped prefill (64x32 tile, 128 threads, 4x4 reg tile)
// Uses __builtin_amdgcn_sdot4 (4 INT8 MACs/clk = 2x fdot2 throughput, 4x smaller activation buffers, LDS s_eff cache).
// ------------------------------------------------------------------------------------------------
constexpr int kRdna2I8Ld = 68;   // 17 banks (68 bytes = 17 dwords): zero bank conflicts on ds_read_b32 across 16 rows
constexpr size_t kRdna2I8WsB = static_cast<size_t>(kTcM) * kRdna2I8Ld;
constexpr size_t kRdna2I8XsB = static_cast<size_t>(kTcN) * kRdna2I8Ld;
constexpr size_t kRdna2I8SmemB = kRdna2I8WsB + kRdna2I8XsB + 2048 + static_cast<size_t>(kTcM) * 4 * 4 + kTcN * 4;

template <int C, bool DN>
__global__ void __launch_bounds__(128, 4)
k_q4s_rdna2_sdot4(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ tile_g,
                  const int32_t* __restrict__ tile_j,
                  const int32_t* __restrict__ ntiles_ptr,
                  const int32_t* __restrict__ ent_dst,
                  const int32_t* __restrict__ ent_tok,
                  const int8_t* __restrict__ xq,
                  const float* __restrict__ xs,
                  float* __restrict__ out,
                  int rows,
                  int K,
                  const uint32_t* __restrict__ e8p,
                  const uint32_t* __restrict__ trit) {
#if defined(Q4S_HW_RDNA2)
    __shared__ __align__(16) uint8_t smem[kRdna2I8SmemB];
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;
    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * kTcN;
    const int nt = min(kTcN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
    constexpr int SBB = sb_bytes(C);

    int8_t* Ws = reinterpret_cast<int8_t*>(smem);
    int8_t* Xs = reinterpret_cast<int8_t*>(smem + kRdna2I8WsB);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kRdna2I8WsB + kRdna2I8XsB);
    float* s_eff = reinterpret_cast<float*>(smem + kRdna2I8WsB + kRdna2I8XsB + 2048);
    float* Sx = s_eff + kTcM * 4;

    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.x) * kTcM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int wr = tid >> 1;
    const bool wok = (row0 + wr < rows);
    const int grow = wok ? (row0 + wr) : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * static_cast<size_t>(nsb) * SBB;

    const int xr = tid >> 2;
    const int xc16 = (tid & 3) * 16;
    const int xrow = (xr < nt) ? (DN ? (first + xr) : ent_tok[first + xr]) : -1;
    const int sxrow = (tid < kTcN && tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    const int tr = tid >> 3;  // 0..15 -> rows tr*4 + 0..3
    const int tc = tid & 7;   // 0..7  -> cols tc*4 + 0..3

    float tot[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) tot[r][c] = 0.0f;

    uint4 rx = make_uint4(0u, 0u, 0u, 0u);
    float rs = 0.0f;
    auto fetch_x = [&](int gi) {
        if (xrow >= 0) rx = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(xrow) * K + static_cast<size_t>(gi) * 64 + xc16);
        if (tid < kTcN) rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 0.0f;
    };
    auto store_x = [&]() {
        uint32_t* dst = reinterpret_cast<uint32_t*>(Xs + xr * kRdna2I8Ld + xc16);
        dst[0] = rx.x; dst[1] = rx.y; dst[2] = rx.z; dst[3] = rx.w;
        if (tid < kTcN) Sx[tid] = rs;
    };
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        if ((tid & 1) == 0) {
            const float dh = wok ? (__half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk)))) * kHalfScale) : 0.0f;
            const uint32_t u4 = static_cast<uint32_t>(blk[2]) |
                                (static_cast<uint32_t>(blk[3]) << 8) |
                                (static_cast<uint32_t>(blk[4]) << 16) |
                                (static_cast<uint32_t>(blk[5]) << 24);
            s_eff[wr * 4 + 0] = dh * div255(u4 & 0xFFu);
            s_eff[wr * 4 + 1] = dh * div255((u4 >> 8) & 0xFFu);
            s_eff[wr * 4 + 2] = dh * div255((u4 >> 16) & 0xFFu);
            s_eff[wr * 4 + 3] = dh * div255((u4 >> 24) & 0xFFu);
        }
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint32_t* wd = reinterpret_cast<uint32_t*>(Ws + wr * kRdna2I8Ld + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                const uint2 p = q4s_hw_decode8_i8<C>(w0, w1);
                wd[c * 2 + 0] = p.x;
                wd[c * 2 + 1] = p.y;
            }
            __syncthreads();

            int32_t ig[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) ig[r][c] = 0;

#pragma unroll 4
            for (int k4 = 0; k4 < 64; k4 += 4) {
                int32_t wv[4], xv[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) wv[r] = *reinterpret_cast<const int32_t*>(Ws + (tr * 4 + r) * kRdna2I8Ld + k4);
#pragma unroll
                for (int c = 0; c < 4; ++c) xv[c] = *reinterpret_cast<const int32_t*>(Xs + (tc * 4 + c) * kRdna2I8Ld + k4);
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        ig[r][c] = __builtin_amdgcn_sdot4(wv[r], xv[c], ig[r][c], false);
            }

            float eff[4], sx[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) eff[r] = s_eff[(tr * 4 + r) * 4 + g];
#pragma unroll
            for (int c = 0; c < 4; ++c) sx[c] = Sx[tc * 4 + c];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) tot[r][c] = fmaf(eff[r] * sx[c], static_cast<float>(ig[r][c]), tot[r][c]);

            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int lc = tc * 4 + c;
        if (lc < nt) {
            const int e = first + lc;
            const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int gr = row0 + tr * 4 + r;
                if (gr < rows) out[dst_row * static_cast<size_t>(rows) + gr] = tot[r][c];
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles_ptr;
    (void) ent_dst; (void) ent_tok; (void) xq; (void) xs; (void) out;
    (void) rows; (void) K; (void) e8p; (void) trit;
#endif
}

template <int C, bool DN>
void launch_rdna2_sdot4_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                             const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                             int tile_stride, int max_tiles_tc,
                             const int32_t* ent_dst, const int32_t* ent_tok,
                             const int8_t* xq, const float* xs,
                             float* out, int rows, int K,
                             const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    k_q4s_rdna2_sdot4<C, DN><<<grid, 128, 0, s>>>(
        grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
        ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
}

inline bool q4s_rdna2_sdot4_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_RDNA2_SDOT4");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// ------------------------------------------------------------------------------------------------
// RDNA2 (gfx1030 / gfx1031 / gfx1032) zero-spill fdot2 Q4S grouped prefill (64x32 tile, 128 threads, 4x4 reg tile)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
k_q4s_rdna2_act_f16(const float* __restrict__ x, size_t n_groups,
                    __half* __restrict__ xh, float* __restrict__ isc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5) +
                      static_cast<size_t>(threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
    }
    int e = static_cast<int>((__float_as_uint(am) >> 23) & 255u) - 127;
    e = min(max(e, -100), 100);
    const float sc = __uint_as_float(static_cast<unsigned>(127 + 10 - e) << 23);
    const float isc = __uint_as_float(static_cast<unsigned>(127 + e - 10) << 23);
    const __half2 hh = __floats2half2_rn(v.x * sc, v.y * sc);
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&hh);
    if (lane == 0) isc_out[gi] = isc;
}

constexpr int kRdna2Ld = 72;   // 144 bytes = 16-byte aligned, bank-conflict-free for fdot2 LDS reads
constexpr size_t kRdna2WsBytes = static_cast<size_t>(kTcM) * kRdna2Ld * 2;
constexpr size_t kRdna2XsBytes = static_cast<size_t>(kTcN) * kRdna2Ld * 2;
constexpr size_t kRdna2SmemBytes = kRdna2WsBytes + kRdna2XsBytes + 2048 + kTcN * 4;

template <int C, bool DN>
__global__ void __launch_bounds__(128, 4)
k_q4s_rdna2_fdot2(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ tile_g,
                  const int32_t* __restrict__ tile_j,
                  const int32_t* __restrict__ ntiles_ptr,
                  const int32_t* __restrict__ ent_dst,
                  const int32_t* __restrict__ ent_tok,
                  const __half* __restrict__ xh,
                  const float* __restrict__ xs,
                  float* __restrict__ out,
                  int rows,
                  int K,
                  const uint32_t* __restrict__ e8p,
                  const uint32_t* __restrict__ trit) {
#if defined(Q4S_HW_RDNA2)
    __shared__ __align__(16) uint8_t smem[kRdna2SmemBytes];
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;
    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * kTcN;
    const int nt = min(kTcN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
    constexpr int SBB = sb_bytes(C);

    _Float16* Ws = reinterpret_cast<_Float16*>(smem);
    _Float16* Xs = reinterpret_cast<_Float16*>(smem + kRdna2WsBytes);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kRdna2WsBytes + kRdna2XsBytes);
    float* Sx = reinterpret_cast<float*>(smem + kRdna2WsBytes + kRdna2XsBytes + 2048);

    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.x) * kTcM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int wr = tid >> 1;
    const int grow = (row0 + wr < rows) ? (row0 + wr) : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * static_cast<size_t>(nsb) * SBB;

    const int xc8 = (tid & 7) * 8;
    const int xr0 = tid >> 3;  // 0..15
    const int xrow0 = (xr0 < nt) ? (DN ? (first + xr0) : ent_tok[first + xr0]) : -1;
    const int xrow1 = (xr0 + 16 < nt) ? (DN ? (first + xr0 + 16) : ent_tok[first + xr0 + 16]) : -1;
    const int sxrow = (tid < kTcN && tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    const int tr = tid >> 3;  // 0..15 -> rows tr*4 + 0..3
    const int tc = tid & 7;   // 0..7  -> cols tc*4 + 0..3
    bool aok[4];
    const uint8_t* abase[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int gr = row0 + tr * 4 + r;
        aok[r] = gr < rows;
        abase[r] = wbase + static_cast<size_t>(aok[r] ? gr : row0) * static_cast<size_t>(nsb) * SBB;
    }

    float tot[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) tot[r][c] = 0.0f;

    uint4 rh0 = make_uint4(0, 0, 0, 0), rh1 = make_uint4(0, 0, 0, 0);
    float rs = 0.0f;
    auto fetch_x = [&](int gi) {
        if (xrow0 >= 0) rh0 = *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(xrow0) * K + static_cast<size_t>(gi) * 64 + xc8);
        if (xrow1 >= 0) rh1 = *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(xrow1) * K + static_cast<size_t>(gi) * 64 + xc8);
        if (tid < kTcN) rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 0.0f;
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(Xs + xr0 * kRdna2Ld + xc8) = rh0;
        *reinterpret_cast<uint4*>(Xs + (xr0 + 16) * kRdna2Ld + xc8) = rh1;
        if (tid < kTcN) Sx[tid] = rs;
    };
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        float Dh[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            Dh[r] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(abase[r] + static_cast<size_t>(sb) * SBB))));
        }
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kRdna2Ld + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = q4s_hw_decode8<C>(w0, w1);
            }
            __syncthreads();

            float gacc[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) gacc[r][c] = 0.0f;

#pragma unroll 2
            for (int k2 = 0; k2 < 64; k2 += 2) {
                q4s_h2_t wv[4], xv[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) wv[r] = *reinterpret_cast<const q4s_h2_t*>(Ws + (tr * 4 + r) * kRdna2Ld + k2);
#pragma unroll
                for (int c = 0; c < 4; ++c) xv[c] = *reinterpret_cast<const q4s_h2_t*>(Xs + (tc * 4 + c) * kRdna2Ld + k2);
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        gacc[r][c] = __builtin_amdgcn_fdot2(wv[r], xv[c], gacc[r][c], false);
            }

            float eff[4], sx[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) eff[r] = aok[r] ? (Dh[r] * div255(abase[r][static_cast<size_t>(sb) * SBB + 2 + g]) * kHalfScale) : 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) sx[c] = Sx[tc * 4 + c];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) tot[r][c] = fmaf(eff[r] * sx[c], gacc[r][c], tot[r][c]);

            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int lc = tc * 4 + c;
        if (lc < nt) {
            const int e = first + lc;
            const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int gr = row0 + tr * 4 + r;
                if (gr < rows) out[dst_row * static_cast<size_t>(rows) + gr] = tot[r][c];
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles_ptr;
    (void) ent_dst; (void) ent_tok; (void) xh; (void) xs; (void) out;
    (void) rows; (void) K; (void) e8p; (void) trit;
#endif
}

template <int C, bool DN>
void launch_rdna2_fdot2_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                             const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                             int tile_stride, int max_tiles_tc,
                             const int32_t* ent_dst, const int32_t* ent_tok,
                             const __half* xh, const float* xs,
                             float* out, int rows, int K,
                             const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    k_q4s_rdna2_fdot2<C, DN><<<grid, 128, 0, s>>>(
        grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
        ent_dst, ent_tok, xh, xs, out, rows, K, e8p, trit);
}

bool q4s_hw_env_off() {
    static const bool off = [] {
        const char* v = std::getenv("STRATA_Q4S_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    return off;
}

bool q4s_hw_i8_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_I8_WMMA");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Returns: 0 = scalar fallback, 1 = gfx11 (RDNA3/3.5) Wave32 WMMA, 2 = gfx1030/1031/1032 RDNA2, 3 = gfx12 (RDNA4) Wave32 WMMA
int q4s_hw_arch_mode(int dev) {
    static std::atomic<int> cached[kMaxDevices] = {};   // 0 unknown, 1 none, 2 gfx11, 3 rdna2, 4 gfx12
    const int slot = dev & (kMaxDevices - 1);
    int v = cached[slot].load(std::memory_order_acquire);
    if (v == 0) {
        cudaDeviceProp p{};
        int mode = 1;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            if (strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName)) {
                mode = 4;
            } else if (strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName)) {
                mode = 2;
            } else if (strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1030") ||
                       strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1031") ||
                       strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1032")) {
                mode = 3;
            }
        } else {
            (void) cudaGetLastError();
        }
        v = mode;
        cached[slot].store(v, std::memory_order_release);
    }
    return v - 1;
}

bool q4s_hw_arch_ok(int dev) {
    return q4s_hw_arch_mode(dev) != 0;
}
