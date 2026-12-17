// STRATA_R9700_Q4 (gfx1201, RDNA 4, wave32): Custom 128x128 BK=64 swizzled FP16/BF16 WMMA Dense GEMM.
// Computes Y[T, ldy] = beta * Y[T, ldy] + X[T, ldx] @ W[N, K]^T (FP32 accumulation, deterministic K order).
// Geometry: 256 threads (8 waves = 4 M-waves x 2 N-waves), each wave computes 2x4 = 8 16x16 tiles (32x64).
// LDS: sA[128][64] (16,384 B) + sB[128][64] (16,384 B) = 32,768 B exact -> 2 CTAs/CU, 0 bank conflicts!
// Software-pipelined global->reg loads overlapped with 32 WMMAs/stage + 2D L2-grouped CTA swizzle.

#if defined(__HIPCC__)
namespace r9700_gemm {

using h8_t = _Float16 __attribute__((ext_vector_type(8)));
using b8_t = short __attribute__((ext_vector_type(8)));
using f8_t = float __attribute__((ext_vector_type(8)));

template <bool IS_BF16, bool HAS_BETA>
__global__ void __launch_bounds__(256, 2) gemm_128x128_bk64_r9700_kernel(
    const uint16_t* __restrict__ X, int64_t ldx,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y, int64_t ldy,
    int64_t T, int64_t N, int64_t K, float beta,
    int grid_m, int grid_n) {
#if defined(__GFX12__)
    constexpr int BM = 128, BN = 128, BK = 64;
    __shared__ __align__(16) uint16_t sA[BM][BK];   // 16,384 B
    __shared__ __align__(16) uint16_t sB[BN][BK];   // 16,384 B

    // 2D L2-grouped CTA swizzle: 8 consecutive M-tiles share the same W tile across N
    constexpr int GROUP = 8;
    const int pid = (int) blockIdx.x;
    const int tiles_per_grp = GROUP * grid_n;
    const int grp_id = pid / tiles_per_grp;
    const int first_m = grp_id * GROUP;
    const int grp_m = (first_m + GROUP <= grid_m) ? GROUP : (grid_m - first_m);
    const int rem = pid - grp_id * tiles_per_grp;
    const int bm = first_m + (rem % grp_m);
    const int bn = rem / grp_m;

    const int64_t m0 = (int64_t) bm * BM;
    const int64_t n0 = (int64_t) bn * BN;

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;   // 4 M-waves (32 rows each) x 2 N-waves (64 cols each)
    const int l16 = lane & 15, hi = lane >> 4;
    const int l16_swz = l16 & 7;

    // 8 threads per row (128 B coalesced!), 4 rows per thread (r0, r0+32, r0+64, r0+96)
    const int r0 = tid >> 3;           // 0..31
    const int c8 = tid & 7;            // 0..7 (uint4 index = 8 uint16 elems)
    const int store_c8 = (c8 ^ (r0 & 7)) * 8;   // constant across r0, r0+32, r0+64, r0+96!

    const int64_t gm0 = m0 + r0;
    const int64_t gm1 = gm0 + 32;
    const int64_t gm2 = gm0 + 64;
    const int64_t gm3 = gm0 + 96;
    const bool vm0 = gm0 < T, vm1 = gm1 < T, vm2 = gm2 < T, vm3 = gm3 < T;

    const uint16_t* pA0 = X + (vm0 ? gm0 * ldx : 0) + c8 * 8;
    const uint16_t* pA1 = X + (vm1 ? gm1 * ldx : 0) + c8 * 8;
    const uint16_t* pA2 = X + (vm2 ? gm2 * ldx : 0) + c8 * 8;
    const uint16_t* pA3 = X + (vm3 ? gm3 * ldx : 0) + c8 * 8;

    const uint16_t* pB0 = W + (n0 + r0 +  0) * K + c8 * 8;
    const uint16_t* pB1 = W + (n0 + r0 + 32) * K + c8 * 8;
    const uint16_t* pB2 = W + (n0 + r0 + 64) * K + c8 * 8;
    const uint16_t* pB3 = W + (n0 + r0 + 96) * K + c8 * 8;

    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int br0 = 64 * wn + l16, br1 = br0 + 16, br2 = br0 + 32, br3 = br0 + 48;

    f8_t acc[2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[m][n] = f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a_reg[4], b_reg[4];

    // Prologue: load ks = 0 directly into LDS
    a_reg[0] = vm0 ? *reinterpret_cast<const uint4*>(pA0) : z4;
    a_reg[1] = vm1 ? *reinterpret_cast<const uint4*>(pA1) : z4;
    a_reg[2] = vm2 ? *reinterpret_cast<const uint4*>(pA2) : z4;
    a_reg[3] = vm3 ? *reinterpret_cast<const uint4*>(pA3) : z4;
    b_reg[0] = *reinterpret_cast<const uint4*>(pB0);
    b_reg[1] = *reinterpret_cast<const uint4*>(pB1);
    b_reg[2] = *reinterpret_cast<const uint4*>(pB2);
    b_reg[3] = *reinterpret_cast<const uint4*>(pB3);

    *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a_reg[0];
    *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a_reg[1];
    *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a_reg[2];
    *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a_reg[3];
    *reinterpret_cast<uint4*>(&sB[r0 +  0][store_c8]) = b_reg[0];
    *reinterpret_cast<uint4*>(&sB[r0 + 32][store_c8]) = b_reg[1];
    *reinterpret_cast<uint4*>(&sB[r0 + 64][store_c8]) = b_reg[2];
    *reinterpret_cast<uint4*>(&sB[r0 + 96][store_c8]) = b_reg[3];
    __syncthreads();

#pragma unroll 1
    for (int64_t ks = 0; ks < K; ks += BK) {
        const int64_t kn = ks + BK;
        const bool has_next = kn < K;
        if (has_next) {
            a_reg[0] = vm0 ? *reinterpret_cast<const uint4*>(pA0 + kn) : z4;
            a_reg[1] = vm1 ? *reinterpret_cast<const uint4*>(pA1 + kn) : z4;
            a_reg[2] = vm2 ? *reinterpret_cast<const uint4*>(pA2 + kn) : z4;
            a_reg[3] = vm3 ? *reinterpret_cast<const uint4*>(pA3 + kn) : z4;
            b_reg[0] = *reinterpret_cast<const uint4*>(pB0 + kn);
            b_reg[1] = *reinterpret_cast<const uint4*>(pB1 + kn);
            b_reg[2] = *reinterpret_cast<const uint4*>(pB2 + kn);
            b_reg[3] = *reinterpret_cast<const uint4*>(pB3 + kn);
        }

#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int koff = ((2 * q + hi) ^ l16_swz) * 8;
            if constexpr (IS_BF16) {
                const b8_t A0 = *reinterpret_cast<const b8_t*>(&sA[ar0][koff]);
                const b8_t A1 = *reinterpret_cast<const b8_t*>(&sA[ar1][koff]);
                const b8_t B0 = *reinterpret_cast<const b8_t*>(&sB[br0][koff]);
                const b8_t B1 = *reinterpret_cast<const b8_t*>(&sB[br1][koff]);
                const b8_t B2 = *reinterpret_cast<const b8_t*>(&sB[br2][koff]);
                const b8_t B3 = *reinterpret_cast<const b8_t*>(&sB[br3][koff]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A0, B0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A0, B1, acc[0][1]);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A0, B2, acc[0][2]);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A0, B3, acc[0][3]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A1, B0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A1, B1, acc[1][1]);
                acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A1, B2, acc[1][2]);
                acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A1, B3, acc[1][3]);
            } else {
                const h8_t A0 = *reinterpret_cast<const h8_t*>(&sA[ar0][koff]);
                const h8_t A1 = *reinterpret_cast<const h8_t*>(&sA[ar1][koff]);
                const h8_t B0 = *reinterpret_cast<const h8_t*>(&sB[br0][koff]);
                const h8_t B1 = *reinterpret_cast<const h8_t*>(&sB[br1][koff]);
                const h8_t B2 = *reinterpret_cast<const h8_t*>(&sB[br2][koff]);
                const h8_t B3 = *reinterpret_cast<const h8_t*>(&sB[br3][koff]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, acc[0][1]);
                acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B2, acc[0][2]);
                acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B3, acc[0][3]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, acc[1][1]);
                acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B2, acc[1][2]);
                acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B3, acc[1][3]);
            }
        }

        if (has_next) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sA[r0 +  0][store_c8]) = a_reg[0];
            *reinterpret_cast<uint4*>(&sA[r0 + 32][store_c8]) = a_reg[1];
            *reinterpret_cast<uint4*>(&sA[r0 + 64][store_c8]) = a_reg[2];
            *reinterpret_cast<uint4*>(&sA[r0 + 96][store_c8]) = a_reg[3];
            *reinterpret_cast<uint4*>(&sB[r0 +  0][store_c8]) = b_reg[0];
            *reinterpret_cast<uint4*>(&sB[r0 + 32][store_c8]) = b_reg[1];
            *reinterpret_cast<uint4*>(&sB[r0 + 64][store_c8]) = b_reg[2];
            *reinterpret_cast<uint4*>(&sB[r0 + 96][store_c8]) = b_reg[3];
            __syncthreads();
        }
    }

    // Coalesced FP32 epilogue: acc[m][n][i] -> row = m0 + 32*wm + 16*m + 8*hi + i, col = n0 + 64*wn + 16*n + l16
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_base = m0 + 32 * wm + 16 * m + 8 * hi;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int64_t col = n0 + 64 * wn + 16 * n + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t row = row_base + i;
                if (row < T) {
                    float* dst = Y + row * ldy + col;
                    if constexpr (HAS_BETA) *dst = fmaf(beta, *dst, acc[m][n][i]);
                    else *dst = acc[m][n][i];
                }
            }
        }
    }
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) ldy; (void) T; (void) N; (void) K; (void) beta; (void) grid_m; (void) grid_n;
#endif
}

template <bool IS_BF16>
bool try_launch(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t ldy,
                int64_t T, int64_t N, int64_t K, float beta, void* stream) {
    if (T < 256 || N < 256 || K < 64 || (K & 63) != 0 || (N & 127) != 0 || (ldx & 7) != 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (!strata::core::r9700_pf_fast(dev) || !strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_GEMM", false)) return false;
    const int grid_m = (int) ((T + 127) / 128);
    const int grid_n = (int) (N / 128);
    const unsigned blocks = (unsigned) (grid_m * grid_n);
    if (beta == 0.0f) {
        gemm_128x128_bk64_r9700_kernel<IS_BF16, false><<<blocks, 256, 0, (cudaStream_t) stream>>>(
            X, ldx, W, Y, ldy, T, N, K, 0.0f, grid_m, grid_n);
    } else {
        gemm_128x128_bk64_r9700_kernel<IS_BF16, true><<<blocks, 256, 0, (cudaStream_t) stream>>>(
            X, ldx, W, Y, ldy, T, N, K, beta, grid_m, grid_n);
    }
    return true;
}

}  // namespace r9700_gemm
#endif
