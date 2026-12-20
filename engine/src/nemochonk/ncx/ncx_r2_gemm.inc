// ncx_r2_gemm.inc - RDNA2 (gfx103x) prefill GEMM of the S8_K trunk on sdot4 (v_dot4_i32_i8). Included by ncx_hip_gemm.cuh.
//
// y[M, N] = W x[M, K]: W = int8 q[N][K] with one float scale per 64 weights (stored FWHT-rotated, so x gets the 128-block Walsh-Hadamard transform first).
// RDNA2 has no WMMA, so the upstream path dequantises the matrix to bf16 for every chunk and runs a hipBLAS bf16 GEMM. Here the activations are
// quantised once per call to two int8 planes (hi * 256 + lo, one scale per 128 values: the experts' quant128<true>, ~15 bits), the weights stay int8,
// and the products run on __dp4a with int32 accumulators per 64-weight scale group.
//   block = 8 waves; a wave owns 16 weight rows (lane (g = lane >> 2, t = lane & 3): rows g and g + 8, the 8-weight chunks t, t + 4, ... of each
//   256-wide K tile), the block 128 rows x R2T_MT tokens; the token planes go through LDS in K tiles of 256; the 4 t lanes are summed at the end.
#pragma once
#define R2T_KT 256
#define R2T_XS (R2T_KT + 16)

// x (bf16 [M][K]) -> xq ([M][hi K | lo K] int8) + xs ([M][K / 128] scales); grid (K / 512, M), 128 threads (a warp per 128 values)
__global__ void __launch_bounds__(128) k_r2t_xq(const __nv_bfloat16* __restrict__ x, int K, int fwht, int8_t* __restrict__ xq, float* __restrict__ xs) {
    const int m = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cb = (blockIdx.x * 4 + warp) * 128;
    if (cb >= K) return;
    float v[4];
    const __nv_bfloat16* xr = x + (size_t)m * K + cb + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(xr[i]);
    if (fwht) warp_fwht128(v, lane);
    float sc;
    uint32_t wh, wl;
    sm86q::quant128<true>(v, sc, wh, wl);
    int8_t* o = xq + (size_t)m * 2 * K;
    *reinterpret_cast<uint32_t*>(o + cb + lane * 4) = wh;
    *reinterpret_cast<uint32_t*>(o + K + cb + lane * 4) = wl;
    if (lane == 0) xs[(size_t)m * (K >> 7) + (cb >> 7)] = sc;
}

template <typename OutT, int R2T_MT>
__global__ void __launch_bounds__(256) k_r2t_gemm(const int8_t* __restrict__ q, const float* __restrict__ sc, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                                  int M, int N, int K, OutT* __restrict__ y) {
    __shared__ __align__(16) int8_t sh[R2T_MT * R2T_XS];
    __shared__ __align__(16) int8_t sl[R2T_MT * R2T_XS];
    __shared__ float ss[R2T_MT * 2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.y * R2T_MT;
    const int cnt = min(R2T_MT, M - m0);
    const int r0 = blockIdx.x * 128 + warp * 16;
    const bool live = r0 < N;  // N % 16 == 0: a wave is live or not as a whole
    const int ra = live ? r0 + g : 0, rb = live ? r0 + g + 8 : 0;
    const int8_t* qa = q + (size_t)ra * K;
    const int8_t* qb = q + (size_t)rb * K;
    const float* sa = sc + (size_t)ra * (K >> 6);
    const float* sb = sc + (size_t)rb * (K >> 6);
    const int KB = K >> 7;
    float acc[2][R2T_MT];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < R2T_MT; ++j) acc[i][j] = 0.f;
    #pragma unroll 1
    for (int kt = 0; kt < K; kt += R2T_KT) {
        __syncthreads();
        for (int i = threadIdx.x; i < R2T_MT * (R2T_KT / 16); i += 256) {  // R2T_MT rows x 16 uint4 per plane
            const int mm = i >> 4, c16 = i & 15;
            uint4 vh = make_uint4(0, 0, 0, 0), vl = vh;
            if (mm < cnt) {
                const int8_t* xp = xq + (size_t)(m0 + mm) * 2 * K + kt + c16 * 16;
                vh = *reinterpret_cast<const uint4*>(xp);
                vl = *reinterpret_cast<const uint4*>(xp + K);
            }
            *reinterpret_cast<uint4*>(&sh[mm * R2T_XS + c16 * 16]) = vh;
            *reinterpret_cast<uint4*>(&sl[mm * R2T_XS + c16 * 16]) = vl;
        }
        for (int i = threadIdx.x; i < R2T_MT * 2; i += 256) {
            const int mm = i >> 1, j = i & 1;
            ss[i] = mm < cnt ? xs[(size_t)(m0 + mm) * KB + (kt >> 7) + j] : 0.f;
        }
        __syncthreads();
        if (!live) continue;
        // this lane's weights of the tile: steps r = 0..7, chunk t + 4r = k offset 32r + 8t
        int2 wa[8], wb[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            wa[r] = *reinterpret_cast<const int2*>(qa + kt + 32 * r + 8 * t);
            wb[r] = *reinterpret_cast<const int2*>(qb + kt + 32 * r + 8 * t);
        }
        #pragma unroll
        for (int gq = 0; gq < 4; ++gq) {  // 64-weight scale groups = steps 2gq, 2gq + 1
            const float ea = sa[(kt >> 6) + gq], eb = sb[(kt >> 6) + gq];
            #pragma unroll
            for (int mm = 0; mm < R2T_MT; ++mm) {
                if (mm < cnt) {
                    int cha = 0, cla = 0, chb = 0, clb = 0;
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int r = 2 * gq + s;
                        const int off = mm * R2T_XS + 32 * r + 8 * t;
                        const int2 hv = *reinterpret_cast<const int2*>(&sh[off]);
                        const int2 lv = *reinterpret_cast<const int2*>(&sl[off]);
                        cha = __dp4a(wa[r].x, hv.x, cha); cha = __dp4a(wa[r].y, hv.y, cha);
                        cla = __dp4a(wa[r].x, lv.x, cla); cla = __dp4a(wa[r].y, lv.y, cla);
                        chb = __dp4a(wb[r].x, hv.x, chb); chb = __dp4a(wb[r].y, hv.y, chb);
                        clb = __dp4a(wb[r].x, lv.x, clb); clb = __dp4a(wb[r].y, lv.y, clb);
                    }
                    const float as = ss[mm * 2 + (gq >> 1)];
                    acc[0][mm] = fmaf((float)(cha * 256 + cla), ea * as, acc[0][mm]);
                    acc[1][mm] = fmaf((float)(chb * 256 + clb), eb * as, acc[1][mm]);
                }
            }
        }
    }
    if (!live) return;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int mm = 0; mm < R2T_MT; ++mm) {
            float v = acc[i][mm];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            acc[i][mm] = v;
        }
    #pragma unroll
    for (int mm = 0; mm < R2T_MT; ++mm) {
        if ((mm & 3) == t && mm < cnt) {
            OutT* o = y + (size_t)(m0 + mm) * N;
            o[r0 + g] = cvt_out<OutT>(acc[0][mm]);
            o[r0 + g + 8] = cvt_out<OutT>(acc[1][mm]);
        }
    }
}

static int8_t* g_r2t_xq = nullptr;
static float* g_r2t_xs = nullptr;
static size_t g_r2t_cap = 0;
static int g_r2t_on = -1;

template <typename OutT>
static bool r2t_gemm_launch(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, OutT* y, cudaStream_t st) {
    if (g_r2t_on < 0) g_r2t_on = (r2_enabled() && !(std::getenv("NCX_R2_GEMM") && std::atoi(std::getenv("NCX_R2_GEMM")) == 0)) ? 1 : 0;
    if (!g_r2t_on || M <= 8 || (K % R2T_KT) != 0 || (N % 16) != 0) return false;
    const size_t need = (size_t)M * K * 2;
    if (need > g_r2t_cap) {
        if (g_r2t_xq) { cudaFree(g_r2t_xq); cudaFree(g_r2t_xs); }
        g_r2t_xq = nullptr; g_r2t_xs = nullptr; g_r2t_cap = 0;
        if (cudaMalloc(&g_r2t_xq, need) != cudaSuccess || cudaMalloc(&g_r2t_xs, (size_t)M * (K / 128) * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        g_r2t_cap = need;
    }
    k_r2t_xq<<<dim3((K + 511) / 512, M), 128, 0, st>>>(x, K, fwht ? 1 : 0, g_r2t_xq, g_r2t_xs);
    k_r2t_gemm<OutT, 32><<<dim3((N + 127) / 128, (M + 31) / 32), 256, 0, st>>>(q, sc, g_r2t_xq, g_r2t_xs, M, N, K, y);
    return true;
}
