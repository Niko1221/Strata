// Qwen4 prompt W8A8, adapted from Vop3p/Strata 03636ff4.
// 128x128 product adapted from unixyo/rdna2-diffusion-sage-hip (MIT, see LICENSE.unixyo-int8-gemm).
// Both operands use the same normalized Hadamard blocks before row-wise max-abs quantization.
namespace {
constexpr int kLdsPad = 4;
__attribute__((amdgpu_waves_per_eu(6, 8))) __launch_bounds__(256) __global__
void i8_gemm_f16o(const int8_t* __restrict__ A, int64_t lda16, const int8_t* __restrict__ B, int64_t ldb16,
                  float* __restrict__ Cv, int64_t ldc, const float* __restrict__ scale_a,
                  const float* __restrict__ scale_b, int M, int N, int K) {
    constexpr int BK = 64, BM = 128, BN = 128, BK4 = BK / 4, K_CHUNKS = BK / 16;
    constexpr int STRIDE_A = BM + kLdsPad, STRIDE_B = BN + kLdsPad;
    constexpr int GROUP_M = 8;
    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int pid = blockIdx.x;
    const int num_in_group = GROUP_M * num_n;
    const int group_id = pid / num_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
    const int in_group = pid % num_in_group;
    const int bm = first_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;
    const int block_m = bm * BM, block_n = bn * BN;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int4* A4 = reinterpret_cast<const int4*>(A);
    const int4* B4 = reinterpret_cast<const int4*>(B);

    __shared__ int32_t As[2][BK4][STRIDE_A];
    __shared__ int32_t Bs[2][BK4][STRIDE_B];
    int32_t acc[8][8] = {};
    constexpr int LOADS_PER_THR = (BM * K_CHUNKS) / 256;
    const int load_row_base = tid / K_CHUNKS;
    const int load_kc = tid % K_CHUNKS;
    const int load_k4 = load_kc * 4;
    constexpr int ROW_STRIDE_LOAD = 256 / K_CHUNKS;
    int4 pa[LOADS_PER_THR], pb[LOADS_PER_THR];

    auto load_gmem = [&](int ks) {
        const int k16 = ks * K_CHUNKS + load_kc;
#pragma unroll
        for (int l = 0; l < LOADS_PER_THR; ++l) {
            const int r = load_row_base + l * ROW_STRIDE_LOAD;
            const int ga = block_m + r, gb = block_n + r;
            pa[l] = (ga < M) ? A4[(int64_t) ga * lda16 + k16] : make_int4(0, 0, 0, 0);
            pb[l] = (gb < N) ? B4[(int64_t) gb * ldb16 + k16] : make_int4(0, 0, 0, 0);
        }
    };
    auto store_lds = [&](int buf) {
#pragma unroll
        for (int l = 0; l < LOADS_PER_THR; ++l) {
            const int r = load_row_base + l * ROW_STRIDE_LOAD;
            As[buf][load_k4 + 0][r] = pa[l].x;
            As[buf][load_k4 + 1][r] = pa[l].y;
            As[buf][load_k4 + 2][r] = pa[l].z;
            As[buf][load_k4 + 3][r] = pa[l].w;
            Bs[buf][load_k4 + 0][r] = pb[l].x;
            Bs[buf][load_k4 + 1][r] = pb[l].y;
            Bs[buf][load_k4 + 2][r] = pb[l].z;
            Bs[buf][load_k4 + 3][r] = pb[l].w;
        }
    };

    const int num_k = K / BK;
    load_gmem(0);
    store_lds(0);
    __syncthreads();
    const int a_off0 = ty * 4, a_off1 = ty * 4 + 64;
    const int b_off0 = tx * 4, b_off1 = tx * 4 + 64;
    int buf = 0;
    for (int ks = 0; ks < num_k; ++ks) {
        const int next_buf = buf ^ 1;
        if (ks + 1 < num_k) load_gmem(ks + 1);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
        for (int kk = 0; kk < BK4; ++kk) {
            const int4 av0 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off0]);
            const int4 av1 = *reinterpret_cast<const int4*>(&As[buf][kk][a_off1]);
            const int4 bv0 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off0]);
            const int4 bv1 = *reinterpret_cast<const int4*>(&Bs[buf][kk][b_off1]);
            const int32_t a[8] = {av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w};
            const int32_t b[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = strata::hip_compat::dp4a(a[i], b[j], acc[i][j]);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (ks + 1 < num_k) {
            store_lds(next_buf);
            __syncthreads();
            buf = next_buf;
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = block_m + (i < 4 ? a_off0 : a_off1) + i % 4;
        if (row >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = block_n + (j < 4 ? b_off0 : b_off1) + j % 4;
            if (col >= N) continue;
            const float v = (float) acc[i][j] * (scale_a[row] * scale_b[col]);
            Cv[(int64_t) row * ldc + col] = __half2float(__float2half(v));
        }
    }
}

__device__ __forceinline__ int32_t pack4(float a, float b, float c, float d, float inv) {
    auto q = [inv](float v) {
        int x = __float2int_rn(v * inv);
        x = x > 127 ? 127 : (x < -127 ? -127 : x);
        return (uint32_t) (x & 0xff);
    };
    return (int32_t) (q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24));
}

template <int HB>
__device__ __forceinline__ void rot_block(const __half* s, int b, int lane, float (&v)[HB / 32]) {
    constexpr int E = HB / 32;
    const __half* p = s + (int64_t) b * HB + lane * E;
#pragma unroll
    for (int j = 0; j < E; ++j) v[j] = __half2float(p[j]);
#pragma unroll
    for (int h = 1; h < E; h <<= 1)
#pragma unroll
        for (int j = 0; j < E; ++j)
            if (!(j & h)) {
                const float a = v[j], c = v[j + h];
                v[j] = a + c;
                v[j + h] = a - c;
            }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool up = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < E; ++j) {
            const float p2 = __shfl_xor(v[j], m, 32);
            v[j] = up ? (p2 - v[j]) : (v[j] + p2);
        }
    }
    const float nrm = rsqrtf((float) HB);
#pragma unroll
    for (int j = 0; j < E; ++j) v[j] *= nrm;
}
// One wave per row. Finish the reduction before compacting each scratch row in place.
template <int HB>
__global__ __launch_bounds__(256) void quant_rows_v2(const __half* src, int64_t lds, int8_t* dst, int64_t ldd, float* scale, int K, int rows) {
    constexpr int E = HB / 32;
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const __half* s = src + r * lds;
    const int nb = K / HB;
    float v[E];
    float m = 0.0f;
    for (int b = 0; b < nb; ++b) {
        rot_block<HB>(s, b, lane, v);
#pragma unroll
        for (int j = 0; j < E; ++j) m = fmaxf(m, fabsf(v[j]));
    }
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) m = fmaxf(m, __shfl_xor(m, i, 32));
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    if (lane == 0) scale[r] = m / 127.0f;
    int8_t* d = dst + r * ldd;
    for (int b = 0; b < nb; ++b) {
        rot_block<HB>(s, b, lane, v);
        int32_t q[E / 4];
#pragma unroll
        for (int j = 0; j < E / 4; ++j) q[j] = pack4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3], inv);
        int8_t* o = d + (int64_t) b * HB + lane * E;
        if constexpr (E == 16) *reinterpret_cast<int4*>(o) = make_int4(q[0], q[1], q[2], q[3]);
        else if constexpr (E == 8) *reinterpret_cast<int2*>(o) = make_int2(q[0], q[1]);
        else *reinterpret_cast<int32_t*>(o) = q[0];
    }
}

bool prompt_w8a8(const uint16_t* X, uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                 void*& buf, size_t& capacity, hipStream_t stream) {
    if (!Gemm::rdna2_prompt() || T < 128 || N < 257 || K <= 0 || K > 12288 || K % 128 || ((uintptr_t) W & 15)) return false;
    // Keep at most 16 MiB of quantized activations, plus one scale per row of each operand.
    const int64_t R = std::min<int64_t>(T, (16LL << 20) / K / 128 * 128);
    const size_t bytes = R * K + (R + N) * sizeof(float);
    if (bytes > capacity) {
        void* next = nullptr;
        if (hipMalloc(&next, bytes) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        if (buf) (void) hipFree(buf);
        buf = next;
        capacity = bytes;
    }
    auto* xq = static_cast<int8_t*>(buf);
    auto* sx = reinterpret_cast<float*>(xq + R * K);
    auto* sw = sx + R;
    auto quant = [&](const uint16_t* src, int8_t* dst, int stride, float* scales, int rows) {
        const auto kernel = K % 512 == 0 ? quant_rows_v2<512> : K % 256 == 0 ? quant_rows_v2<256> : quant_rows_v2<128>;
        hipLaunchKernelGGL(kernel, dim3((rows + 7) / 8), dim3(256), 0, stream,
                           (const __half*) src, K, dst, stride, scales, (int) K, rows);
    };
    // Only the freshly dequantized W is disposable. Each row keeps its original 2*K byte stride.
    auto* wq = reinterpret_cast<int8_t*>(W);
    quant(W, wq, 2 * K, sw, N);
    for (int64_t t = 0; t < T; t += R) {
        const int m = (int) std::min(R, T - t);
        quant(X + t * K, xq, K, sx, m);
        const int grid = ((m + 127) / 128) * ((N + 127) / 128);
        i8_gemm_f16o<<<grid, 256, 0, stream>>>(xq, K / 16, wq, K / 8, Y + t * ldy, ldy, sx, sw, m, N, K);
    }
    return true;
}
}  // namespace
