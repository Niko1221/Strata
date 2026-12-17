// src/kernels/cuda/i8_dense2.cuh - STRATA_DENSE_I8=2: the second-generation int8 kernel for Gemm::native's dense projections on gfx1030 (the first one,
// i8d_kernel in i8_dense.cuh, stays the STRATA_DENSE_I8=1 route and the =2 route's kernel for the formats this one does not cover: Q5_1, Q6_K).  Included by
// iq_kernels.cu right after i8_dense.cuh, inside its anonymous namespace (it reuses I8P / i8_ldw / i8_half / i8_dot0 / kvalues_iq4nl of
// i8_expert.cuh and i8d_v4 / i8d_lds16 of i8_dense.cuh); the public entry points sit at the end between a close and a reopen of the namespace.
//
// The shape of hix2's prefill A8 GEMM (hix2_v5_gemm_a8_bm64): only the activations go through shared memory, the weights go from global memory straight into
// registers and each decoded word is reused across the 64 tokens of the tile.
//   * Block = 128 threads (4 waves) = 256 weight rows x 64 tokens.  Lane l of wave w owns rows r0 + 64 w + l and + 32 and all 64 tokens: 128 FP32 accumulators.
//   * Activations: per 128-value chunk of K, 64 tokens x 128 int8 (8 KB) + their scales (2 KB) in shared memory, double-buffered (20,480 bytes); the next chunk
//     is fetched at the top of the current one, one barrier per chunk.  Every lane reads the same address (the token m of the unrolled loop): each read is a
//     ds_read_b128 broadcast - per token and 64 values, four 16-byte code words and one {d0, d0 sum0, d1, d1 sum1} word.
//   * Weights: read in their GGUF layout (no copy, no VRAM).  A lane loads its own row's bytes of a 64-value step (two 32-value sub-blocks) with 16-byte
//     global loads at 4-byte alignment - Q8_0: 68 bytes (two 34-byte blocks, 17 dwords, the first block's codes realigned by 2 bytes with v_alignbyte), IQ4_NL:
//     36 bytes (9 dwords), IQ4_XS: 32 code bytes + 8 header bytes of the super-block (10 dwords), Q5_K: 32 code bytes + 32 qh bytes + 16 header bytes (20).
//     The next step's words are loaded right after the current step's decode (one-step prefetch, as hix2).  The decode runs once per (row, step) and serves 64
//     tokens: of a step's VALU (gfx1030 disassembly) the part beyond the dot products and the folds is 106 of 2922 (Q8_0), 194 of 3116 (IQ4_XS, hix2's
//     three-v_perm table lookup), 168 of 3090 (IQ4_NL), 296 of 3368 (Q5_K).
//   * Arithmetic, per (row, token, 32 values): 8 v_dot4 (the first the three-operand v_dot4_i32_i8 from 0) into an int32, then v_cvt_f32_i32 + v_mul (weight
//     scale x activation scale) + v_fma into the FP32 accumulator; Q5_K one v_fma more for the minimum (min x d_x sum(q_x)).  hix2 keeps int32 over the whole
//     K because its weights have one scale per row and its activations one per token; GGUF and our activation image have one scale per 32 values on both
//     sides, so the int32 has to be folded every 32 values.  The fold order (fma of the code sum, then fma of the minimum, sub-block by sub-block in K order) and
//     the scale products are the ones of i8d_kernel, and integer sums are exact: the two kernels give the same bits.
//
// Activations: i8e_quant_f16_kernel writes the image in two planes - codes [T][K] int8, then scales [T][K / 32] float2 {d, d * sum(q)} - so that a token's
// 128-value chunk is eight 16-byte words.  The numbers are those of i8d_quant_f16_kernel (d_inv = 127 / amax, q = roundf(x d_inv), d = 1 / d_inv, an all-zero
// block d = 0; d * sum as i8d_kernel's staging computes it).  K + K / 4 bytes per token, in the Gemm's dequant scratch, written right before the product.
//
// Shapes: K a multiple of 128 (of 256 for IQ4_XS / Q5_K), any N (rows past N are read as row 0 and not stored), any T (tokens past T are zeros and not
// stored), ldy >= N, W 4-byte aligned, a matrix under 4 GiB (32-bit row offsets).
constexpr int I8E_NT = 128;   // threads per block (4 waves)
constexpr int I8E_NR = 256;   // weight rows per block (64 per wave, 2 per lane)
constexpr int I8E_BM = 64;    // tokens per block
constexpr int I8E_CK = 128;   // values of K per shared-memory chunk (two 64-value steps)
__host__ __device__ constexpr bool i8e_type(int t) { return t == 8 || t == 23 || t == 20 || t == 13; }
template <int T> constexpr int I8E_NW = T == 8 ? 17 : T == 20 ? 9 : T == 23 ? 10 : 20;   // raw dwords a lane loads per row and step
// a 16-byte global load at 4-byte alignment (one global_load_dwordx4 on gfx10, whose global memory accepts dword-aligned wide loads)
typedef uint32_t i8e_g4 __attribute__((ext_vector_type(4), aligned(4)));
using I8PG4 = const I8_AS i8e_g4*;
using I8PV4 = const I8_AS i8d_v4*;   // 16-byte aligned (the activation planes)

// 8 nibbles through the 16-entry int8 table t (4 words): lo = the values of the low nibbles of bytes 0..3, hi = of the high nibbles (as i8_table16, same
// bytes).  hix2's form (hix2_v5_unpack_i4_2): per output word one v_perm into entries 0-7, one into 8-15, one v_perm picking per byte by the nibble's bit 3.
__device__ __forceinline__ void i8e_table16(uint32_t w, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    const uint32_t i0 = w & 0x07070707u;
    lo = __builtin_amdgcn_perm(__builtin_amdgcn_perm(t[3], t[2], i0), __builtin_amdgcn_perm(t[1], t[0], i0), ((w >> 1) & 0x04040404u) | 0x03020100u);
    const uint32_t z = w >> 4, i1 = z & 0x07070707u;
    hi = __builtin_amdgcn_perm(__builtin_amdgcn_perm(t[3], t[2], i1), __builtin_amdgcn_perm(t[1], t[0], i1), ((z >> 1) & 0x04040404u) | 0x03020100u);
}

template <int T>
__device__ __forceinline__ void i8e_load(I8P row, int s, uint32_t (&r)[I8E_NW<T>]) {
    auto ld4 = [&](I8P p, int o) {
        const i8e_g4 v = *(I8PG4) p;
        r[o] = v.x; r[o + 1] = v.y; r[o + 2] = v.z; r[o + 3] = v.w;
    };
    const uint32_t us = (uint32_t) s;
    if constexpr (T == 8) {   // Q8_0: blocks 2 s and 2 s + 1 (68 bytes from a 4-byte boundary: d0 | q0 at +2 | d1 at +34 | q1 at +36)
        I8P a = row + 68u * us;
        ld4(a, 0); ld4(a + 16, 4); ld4(a + 32, 8); ld4(a + 48, 12);
        r[16] = i8_ldw(a + 64);
    } else if constexpr (T == 20) {   // IQ4_NL: blocks 2 s and 2 s + 1 (36 bytes: d0 | 16 nibble bytes at +2 | d1 at +18 | 16 at +20)
        I8P a = row + 36u * us;
        ld4(a, 0); ld4(a + 16, 4);
        r[8] = i8_ldw(a + 32);
    } else if constexpr (T == 23) {   // IQ4_XS: super-block s / 4 (136 bytes: d | scales_h, scales_l, 128 code bytes), sub-blocks 2 (s % 4) and + 1
        I8P b = row + 136u * (us >> 2);
        ld4(b + 8 + 32u * (us & 3u), 0); ld4(b + 24 + 32u * (us & 3u), 4);
        r[8] = i8_ldw(b); r[9] = i8_ldw(b + 4);
    } else {   // Q5_K: super-block s / 4 (176 bytes: d | dmin, 12 scale bytes, 32 qh bytes, 128 code bytes), sub-blocks 2 (s % 4) and + 1
        I8P b = row + 176u * (us >> 2);
        ld4(b + 48 + 32u * (us & 3u), 0); ld4(b + 64 + 32u * (us & 3u), 4);
        ld4(b + 16, 8); ld4(b + 32, 12);
        ld4(b, 16);
    }
}

// the step's two sub-blocks as 8 words of 4 int8 each (natural order), their scales sA (base x integer scale, as i8d_kernel's store_w forms them) and, Q5_K,
// their minimums sB (-dmin x m)
template <int T>
__device__ __forceinline__ void i8e_decode(const uint32_t (&r)[I8E_NW<T>], int s, const uint32_t (&kv)[4], uint32_t (&q)[2][8], float (&sA)[2], float (&sB)[2]) {
    if constexpr (T == 8) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q[0][k] = __builtin_amdgcn_alignbyte(r[k + 1], r[k], 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) q[1][k] = r[9 + k];
        sA[0] = i8_half(r[0]) * 1.0f;
        sA[1] = i8_half(r[8] >> 16) * 1.0f;
        sB[0] = sB[1] = 0.0f;
    } else if constexpr (T == 20) {
#pragma unroll
        for (int k = 0; k < 4; ++k) i8e_table16(__builtin_amdgcn_alignbyte(r[k + 1], r[k], 2), kv, q[0][k], q[0][4 + k]);
#pragma unroll
        for (int k = 0; k < 4; ++k) i8e_table16(r[5 + k], kv, q[1][k], q[1][4 + k]);
        sA[0] = i8_half(r[0]) * 1.0f;
        sA[1] = i8_half(r[4] >> 16) * 1.0f;
        sB[0] = sB[1] = 0.0f;
    } else if constexpr (T == 23) {
        const int il = s & 3;
        const float base = i8_half(r[8]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ib = 2 * il + j;
            const uint32_t ls = ((r[9] >> (4 * (ib & 1) + 8 * (ib >> 1))) & 15u) | (((r[8] >> (16 + 2 * ib)) & 3u) << 4);
            sA[j] = base * (float) ((int) ls - 32);
            sB[j] = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) i8e_table16(r[4 * j + k], kv, q[j][k], q[j][4 + k]);
        }
    } else {   // Q5_K
        const int il = s & 3;
        const float d = i8_half(r[16]), dmin = i8_half(r[16] >> 16);
        auto sb = [&](int jj) -> uint32_t {   // scale byte jj of 12 (a select over the three words, not a dynamic register index)
            const int jw = jj >> 2;
            return ((jw == 0 ? r[17] : jw == 1 ? r[18] : r[19]) >> (8 * (jj & 3))) & 255u;
        };
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ib = 2 * il + j;
            uint32_t sc, m;   // get_scale_min_k4
            if (ib < 4) { sc = sb(ib) & 63u; m = sb(ib + 4) & 63u; }
            else { sc = (sb(ib + 4) & 15u) | ((sb(ib - 4) >> 6) << 4); m = (sb(ib + 4) >> 4) | ((sb(ib) >> 6) << 4); }
#pragma unroll
            for (int k = 0; k < 8; ++k) q[j][k] = ((r[k] >> (4 * j)) & 0x0F0F0F0Fu) | (((r[8 + k] >> ib) & 0x01010101u) << 4);
            sA[j] = d * (float) (int) sc;
            sB[j] = -dmin * (float) m;
        }
    }
}

// X (FP16, rows of stride ldx) -> the two-plane image: codes Q [T][K], scales S [T][K / 32] float2 {d, d sum(q)}; one thread per 32-value block
__global__ void __launch_bounds__(256) i8e_quant_f16_kernel(const uint16_t* __restrict__ X, long long ldx, int nb_row, long long nblocks, long long K,
                                                            uint8_t* __restrict__ Q, float2* __restrict__ S) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblocks) return;
    const long long r = i / nb_row, b = i - r * nb_row;
    const uint4* src = reinterpret_cast<const uint4*>(X + r * ldx + b * 32);
    uint32_t h[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 v = src[k];
        h[4 * k] = v.x; h[4 * k + 1] = v.y; h[4 * k + 2] = v.z; h[4 * k + 3] = v.w;
    }
    float x[32];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        x[2 * k] = i8_half(h[k]);
        x[2 * k + 1] = i8_half(h[k] >> 16);
        amax = fmaxf(amax, fmaxf(fabsf(x[2 * k]), fabsf(x[2 * k + 1])));
    }
    const float d_inv = 127.0f / amax;
    uint32_t w[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        w[k] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) w[k] |= (uint32_t) (uint8_t) i8_code(x[4 * k + j], d_inv, amax) << (8 * j);
    }
    int sum = ggml_cuda_dp4a((int) w[0], 0x01010101, 0);
#pragma unroll
    for (int k = 1; k < 8; ++k) sum = ggml_cuda_dp4a((int) w[k], 0x01010101, sum);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;
    uint4* dst = reinterpret_cast<uint4*>(Q + r * K + b * 32);
    dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
    dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
    S[i] = make_float2(d, d * (float) sum);
}

template <int T>
__global__ void __launch_bounds__(I8E_NT)
i8e_kernel(const uint8_t* __restrict__ Wp, uint32_t row_bytes, const uint8_t* __restrict__ Xq, const uint8_t* __restrict__ Xs, float* __restrict__ Y, int nt,
           int N, int K, long long ldy) {
    __shared__ __attribute__((aligned(16))) uint32_t s_q[2][I8E_BM * I8E_CK / 4];   // [buf][token][32 code words of the chunk]
    __shared__ __attribute__((aligned(16))) uint32_t s_s[2][I8E_BM * 8];            // [buf][token][4 blocks x {d, d sum}]
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int e0 = blockIdx.x * I8E_BM;
    const int ra = blockIdx.y * I8E_NR + wave * 64 + lane, rb = ra + 32;
    const bool va = ra < N, vb = rb < N;
    const int nck = K / I8E_CK;
    const int nv = min(I8E_BM, nt - e0);   // tokens of this tile (uniform)
    I8P const blob = i8_uniform(I8_GPTR(Wp));
    I8P const wa = blob + (uint32_t) (va ? ra : 0) * row_bytes;
    I8P const wb = blob + (uint32_t) (vb ? rb : 0) * row_bytes;
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    I8P const xq = I8_GPTR(Xq);
    I8P const xs = I8_GPTR(Xs);
    // chunk ck -> buffer buf: thread = 4 code words (token idx / 8, word idx % 8 of the token's 8) + 1 scale word (token tid / 2, half tid % 2)
    auto load_tile = [&](int ck, int buf) {
        i8d_v4 v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + I8E_NT * i, e = idx >> 3, ch = idx & 7;
            v[i] = e < nv ? *(I8PV4) (xq + (size_t) (e0 + e) * (size_t) K + (size_t) ck * I8E_CK + ch * 16) : i8d_v4{0u, 0u, 0u, 0u};
        }
        const int es = tid >> 1, hs = tid & 1;
        const i8d_v4 sv = es < nv ? *(I8PV4) (xs + ((size_t) (e0 + es) * (size_t) (K / 32) + (size_t) ck * 4) * 8 + hs * 16) : i8d_v4{0u, 0u, 0u, 0u};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + I8E_NT * i;
            *(i8d_v4*) (&s_q[buf][(idx >> 3) * 32 + (idx & 7) * 4]) = v[i];
        }
        *(i8d_v4*) (&s_s[buf][es * 8 + hs * 4]) = sv;
    };

    float acc[I8E_BM][2];
#pragma unroll
    for (int m = 0; m < I8E_BM; ++m) acc[m][0] = acc[m][1] = 0.0f;
    uint32_t raw[2][I8E_NW<T>];
    i8e_load<T>(wa, 0, raw[0]);
    i8e_load<T>(wb, 0, raw[1]);
    load_tile(0, 0);
    __syncthreads();
    const int ng = (nv + 7) >> 3;   // groups of 8 tokens holding a real token
    const int ns = 2 * nck;
    for (int ck = 0; ck < nck; ++ck) {
        const int buf = ck & 1;
        if (ck + 1 < nck) load_tile(ck + 1, buf ^ 1);
#pragma unroll 1
        for (int st = 0; st < 2; ++st) {
            const int s = 2 * ck + st;
            uint32_t q[2][2][8];   // [row][sub-block][word]
            float sA[2][2], sB[2][2];
            i8e_decode<T>(raw[0], s, kv, q[0], sA[0], sB[0]);
            i8e_decode<T>(raw[1], s, kv, q[1], sA[1], sB[1]);
            if (s + 1 < ns) {
                i8e_load<T>(wa, s + 1, raw[0]);
                i8e_load<T>(wb, s + 1, raw[1]);
            }
            const uint32_t* const aq = &s_q[buf][st * 16];
            const uint32_t* const as = &s_s[buf][st * 4];
#pragma unroll
            for (int g = 0; g < I8E_BM / 8; ++g) {
                if (g < ng) {
#pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const int m = 8 * g + mi;
                        const i8d_v4 a0 = i8d_lds16(aq + m * 32), a1 = i8d_lds16(aq + m * 32 + 4);
                        const i8d_v4 a2 = i8d_lds16(aq + m * 32 + 8), a3 = i8d_lds16(aq + m * 32 + 12);
                        const i8d_v4 sx = i8d_lds16(as + m * 8);   // d0, d0 sum0, d1, d1 sum1
                        const float d0 = __uint_as_float(sx.x), x0 = __uint_as_float(sx.y), d1 = __uint_as_float(sx.z), x1 = __uint_as_float(sx.w);
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            int s0 = i8_dot0((int) q[r][0][0], (int) a0.x);
                            s0 = ggml_cuda_dp4a((int) q[r][0][1], (int) a0.y, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][2], (int) a0.z, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][3], (int) a0.w, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][4], (int) a1.x, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][5], (int) a1.y, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][6], (int) a1.z, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][7], (int) a1.w, s0);
                            int s1 = i8_dot0((int) q[r][1][0], (int) a2.x);
                            s1 = ggml_cuda_dp4a((int) q[r][1][1], (int) a2.y, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][2], (int) a2.z, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][3], (int) a2.w, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][4], (int) a3.x, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][5], (int) a3.y, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][6], (int) a3.z, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][7], (int) a3.w, s1);
                            float a = acc[m][r];
                            a = fmaf((float) s0, sA[r][0] * d0, a);
                            if constexpr (i8_min_type(T)) a = fmaf(sB[r][0], x0, a);
                            a = fmaf((float) s1, sA[r][1] * d1, a);
                            if constexpr (i8_min_type(T)) a = fmaf(sB[r][1], x1, a);
                            acc[m][r] = a;
                        }
                        (void) x0; (void) x1;
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < I8E_BM; ++m)
        if (m < nv) {
            float* o = Y + (size_t) (e0 + m) * (size_t) ldy;
            if (va) o[ra] = acc[m][0];
            if (vb) o[rb] = acc[m][1];
        }
}

template <int T>
void i8e_launch(const void* W, uint32_t row_bytes, const void* xq, float* Y, int nt, int N, int K, long long ldy, cudaStream_t s) {
    const dim3 grid((unsigned) ((nt + I8E_BM - 1) / I8E_BM), (unsigned) ((N + I8E_NR - 1) / I8E_NR));
    const uint8_t* q = (const uint8_t*) xq;
    i8e_kernel<T><<<grid, I8E_NT, 0, s>>>((const uint8_t*) W, row_bytes, q, q + (size_t) nt * (size_t) K, Y, nt, N, K, ldy);
}

}  // namespace (reopened below)

// ------------------------------------------------------------------------------------------------ public entry points (include/strata/kernels/dense_i8.hpp)
bool native_dense_i8_gen2_takes(int type, int64_t N, int64_t K, const void* W) noexcept {
    if (!i8e_type(type) || native_dense_i8_refusal(type, N, K) != nullptr) return false;
    if (K % I8E_CK != 0) return false;
    return ((uintptr_t) W & 3) == 0;
}

size_t native_dense_i8_x2_row_bytes(int64_t K) noexcept { return (size_t) K + (size_t) (K / 32) * 8; }

void native_dense_i8_quantize2_f16(const uint16_t* X, int64_t ldx, int64_t T, int64_t K, void* xq, void* stream) {
    const long long nb = (long long) T * (K / 32);
    if (nb <= 0) return;
    uint8_t* q = (uint8_t*) xq;
    i8e_quant_f16_kernel<<<(unsigned) ((nb + 255) / 256), 256, 0, (cudaStream_t) stream>>>(X, (long long) ldx, (int) (K / 32), nb, (long long) K, q,
                                                                                            (float2*) (q + (size_t) T * (size_t) K));
    check("native_dense_i8_quantize2_f16");
}

void native_dense_i8_gen2(int type, const void* W, const void* xq, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream) {
    if (T <= 0) return;
    if (!native_dense_i8_gen2_takes(type, N, K, W)) {
        std::fprintf(stderr, "native_dense_i8_gen2: type %d at %lld x %lld is not taken by the second kernel\n", type, (long long) N, (long long) K);
        std::exit(1);
    }
    const uint32_t rb = (uint32_t) ((K / i8_block_vals(type)) * i8_block_bytes(type));
    cudaStream_t s = (cudaStream_t) stream;
    switch (type) {
        case 8: i8e_launch<8>(W, rb, xq, Y, (int) T, (int) N, (int) K, (long long) ldy, s); break;
        case 23: i8e_launch<23>(W, rb, xq, Y, (int) T, (int) N, (int) K, (long long) ldy, s); break;
        case 20: i8e_launch<20>(W, rb, xq, Y, (int) T, (int) N, (int) K, (long long) ldy, s); break;
        default: i8e_launch<13>(W, rb, xq, Y, (int) T, (int) N, (int) K, (long long) ldy, s); break;
    }
    check("native_dense_i8_gen2");
}

namespace {   // (iq_kernels.cu's anonymous namespace continues after the include)
