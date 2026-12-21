// ncx_dflash2.inc - Turing sm_75-optimized DFlash-2 speculative drafter for ncx (included by ncx_main.cu
// right after ncx_dmtp.inc, inside the anonymous namespace).
//
// Targets NemoChonk-Nano-95B-A7B-Compact.strata on RTX 2080 Ti (sm_75, 11 GiB VRAM) + Ryzen 9 3900X (AVX2):
//   - Binary DF2P v1 loader (both text index and JSON index): Section A GPU weights (47 q4_0 + 32 f32, ~423.4 MiB)
//     tiled on GPU via df2_q4_tile_kernel; Section B CandidateSelector BF16 codebooks (256 MiB) mmap'd on host RAM
//     (0 MiB VRAM); 32K draft head loaded raw as MXFP4 (51.00 MiB VRAM, zero BF16 expansion) from pack Section 2.
//   - 5-layer per-head-row symmetric Q8 KV ring (4096 slots x 8 KV heads x 132 B = 41.25 MiB VRAM) + aliased
//     B=16 working scratch (~5.0 MiB VRAM) -> Total VRAM ~520.6 MiB (<= 530 MiB).
//   - 100% Turing sm_75 CUDA kernels (zero sm_80+ PTX, zero cp.async, zero bf16 MMA):
//       * df2_q4_tile_kernel, df2_quant_rows_kernel (with precomputed 32-block xsum),
//       * df2_gemm4_kernel<WARPS, C=16, R=4> (layers 0..3) & <WARPS, C=8, R=8> (layer 4 prefix & ctx ingest),
//       * df2_conv_prepare_quant_kernel & df2_conv_finish_residual_rms_quant_kernel (general conv_k = 2 or 4),
//       * df2_norm_rope_head_kernel (NeoX split-half double-precision RoPE, skippable per no_rope_mask),
//       * df2_kv_write_q8_kernel & df2_attn_splitk_q8_kernel + df2_attn_merge_quant_kernel (GQA any ratio,
//         non-causal/causal block attention, sliding window + full attention mask),
//       * df2_head_mxfp4_kernel (direct dp4a MXFP4 [32768, 3072] GEMV using PTX prmt+lop3 nibble decode),
//       * df2_topk32_part_kernel + df2_topk32_merge_kernel (~9 KiB D2H),
//       * Host AVX2/FMA CandidateSelector walk (runtime-dispatched with scalar fallback).

// Temporarily leave ncx_main.cu's anonymous namespace so system headers & kernels sit at clean global scope.
}  // namespace

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if !defined(__CUDA_ARCH__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define NCX_DF2_HAVE_AVX2_TARGET 1
#else
#define NCX_DF2_HAVE_AVX2_TARGET 0
#endif

namespace ncx_df2 {

static constexpr int kMaxLayers = 8;
static constexpr int kMaxTaps = 8;
static constexpr int kMaxBlock = 16;
static constexpr int kMaxTopK = 32;
static constexpr int kTopPartBlocks = 32;
static constexpr int kAttnMaxChunks = 16;
static constexpr int kHeadDim = 128;

// ------------------------------------------------------------------------------------------------
// Device helpers (100% sm_75 Turing compatible)
// ------------------------------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

// Quantize one 32-element block (owned by one warp, lane = element 0..31) into:
//   xq[col, blk*32 + lane] (int8), xd[col, blk] (float), xsum[col, blk] (int32 = sum_k xq)
__device__ __forceinline__ void df2_quant_block(float v, int blk, int col, int K,
                                                int8_t* __restrict__ xq,
                                                float* __restrict__ xd,
                                                int32_t* __restrict__ xsum) {
    const int lane = threadIdx.x & 31;
    const float amax = warp_max(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    xq[(size_t)col * (size_t)K + (size_t)blk * 32 + lane] = (int8_t)q;
    const int s = warp_sum_i32(q);
    if (lane == 0) {
        const size_t idx = (size_t)col * (size_t)(K >> 5) + (size_t)blk;
        xd[idx] = d;
        xsum[idx] = s;
    }
}

// 4 E2M1 nibbles (low 16 bits of x) -> 4 packed signed int8 holding 2 * E2M1 value.
// Reuses ncx_sm86_experts.cuh sm86q::mx4_i8 PTX prmt.b32 + lop3.b32 (native on sm_50+ / sm_75).
__device__ __forceinline__ int df2_mx4_i8(uint32_t x) {
    uint32_t d;
    asm("{ .reg .b32 p,n,c,y,z; xor.b32 c,%1,0x8888;"
        " prmt.b32 p,0x03020100,0x0c080604,%1; prmt.b32 n,0x7d7e7f00,0x74787a7c,c;"
        " or.b32 y,p,n; shl.b32 z,y,1; lop3.b32 %0,y,z,0x80808080,0xf8; }"
        : "=r"(d)
        : "r"(x));
    return (int)d;
}

// ------------------------------------------------------------------------------------------------
// 1. Q4_0 Weight Tiling Kernel (run once at load_dflash2)
// ------------------------------------------------------------------------------------------------
// ggml Q4_0 blocks (18 B: fp16 d, 16 B nibbles: lo=el i, hi=el i+16) of [n_out, n_in] ->
//   qs:  n_out * (n_in / 2) bytes (8-row groups x 512-el steps x 8 rows x 32 lanes x 8 B)
//   dpl: n_out * (n_in / 32) halfs (8-row groups x 512-el steps x 8 rows x 16 blocks)
__global__ void df2_q4_tile_kernel(const uint8_t* __restrict__ blocks,
                                   uint8_t* __restrict__ qs,
                                   __half* __restrict__ dpl,
                                   int n_in, int64_t count) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in >> 5;
    const int64_t row = b / nb;
    const int blk = (int)(b % nb);
    const int64_t g = row >> 3;
    const int r = (int)(row & 7);
    const int st = blk >> 4;
    const int bi = blk & 15;
    const uint8_t* src = blocks + b * 18;
    const uint16_t dh = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
    dpl[g * 8 * nb + (int64_t)st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t wd[2];
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t v = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint8_t b_lo = src[2 + w * 8 + p];
                const uint8_t b_hi = src[2 + w * 8 + 4 + p];
                const uint32_t q_lo = (half == 0) ? (b_lo & 15u) : (b_lo >> 4);
                const uint32_t q_hi = (half == 0) ? (b_hi & 15u) : (b_hi >> 4);
                v |= (q_lo | (q_hi << 4)) << (p * 8);
            }
            wd[w] = v;
        }
        uint8_t* o = qs + g * 8 * (n_in >> 1) + (int64_t)st * 2048 + r * 256 + (bi * 2 + half) * 8;
        *reinterpret_cast<uint2*>(o) = make_uint2(wd[0], wd[1]);
    }
}

// ------------------------------------------------------------------------------------------------
// 2. Row Quantization & Tap Gather+Quantization Kernels
// ------------------------------------------------------------------------------------------------
// Quantize [M, K] float32 -> (xq, xd, xsum); grid (ceil(K/256), M), block 256 (8 warps = 8 32-blocks).
__global__ void df2_quant_rows_kernel(const float* __restrict__ x, int K,
                                      int8_t* __restrict__ xq,
                                      float* __restrict__ xd,
                                      int32_t* __restrict__ xsum) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int col = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if ((blk << 5) >= K) return;
    const float v = x[(size_t)col * (size_t)K + (size_t)(blk << 5) + lane];
    df2_quant_block(v, blk, col, K, xq, xd, xsum);
}

// Gather bf16 taps from slot-major d_tap_gpu[slot][row][H] (row stride = tap_row_stride) into
// quantized [n_rows, n_taps * H] (xq, xd, xsum). Grid (ceil(n_taps*H/256), n_rows), block 256.
__global__ void df2_gather_quant_taps_bf16_kernel(const uint16_t* __restrict__ tap_gpu,
                                                  int tap_row_stride, int n_taps, int H,
                                                  int8_t* __restrict__ xq,
                                                  float* __restrict__ xd,
                                                  int32_t* __restrict__ xsum) {
    const int K = n_taps * H;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int col_idx = (blk << 5) + lane;
    if (col_idx >= K) return;
    const int slot = col_idx / H;
    const int h = col_idx - slot * H;
    const uint16_t bits = tap_gpu[((size_t)slot * (size_t)tap_row_stride + (size_t)row) * (size_t)H + (size_t)h];
    df2_quant_block(bf16_bits_to_f32(bits), blk, row, K, xq, xd, xsum);
}

// Convert bf16 vector [H] -> f32 [H] (used once at load to cache mask_token embedding).
__global__ void df2_bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_bits_to_f32(src[i]);
}

// Initialize block hidden state d_h[0..B-1, H]: row 0 from anchor bf16 d_emb, rows 1..B-1 from d_mask_emb,
// AND fuse layer 0 input_layernorm -> d_xn + quantized (xq, xd, xsum). Grid B, block 256.
__global__ void df2_init_block_rms_quant_kernel(const uint16_t* __restrict__ anchor_bf16,
                                                const float* __restrict__ mask_f32,
                                                const float* __restrict__ gamma,
                                                float* __restrict__ h_out,
                                                float* __restrict__ xn_out,
                                                int8_t* __restrict__ xq,
                                                float* __restrict__ xd,
                                                int32_t* __restrict__ xsum,
                                                int H, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = (row == 0) ? bf16_bits_to_f32(anchor_bf16[i]) : mask_f32[i];
        h_out[(size_t)row * (size_t)H + i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float sc = rsqrtf(tot / (float)H + eps);
    const int nb = H >> 5;
    for (int blk = warp; blk < nb; blk += 8) {
        const int i = (blk << 5) + lane;
        const float y = h_out[(size_t)row * (size_t)H + i] * sc * gamma[i];
        xn_out[(size_t)row * (size_t)H + i] = y;
        df2_quant_block(y, blk, row, H, xq, xd, xsum);
    }
}

// ------------------------------------------------------------------------------------------------
// 3. Fast Turing sm_75 Q4_0 dp4a GEMM Kernel (fused up to 3 matrices, C=16/R=4 and C=8/R=8)
// ------------------------------------------------------------------------------------------------
struct Df2GemmSeg {
    const uint8_t* q;
    const __half* d;
    float* y;
    int row0;
    int n_out;
};

struct Df2GemmSegs {
    Df2GemmSeg s[3];
    int n;
    int total_rows;
};

__device__ __forceinline__ Df2GemmSeg df2_pick_seg(const Df2GemmSegs& segs, int row_g) {
    if (segs.n > 2 && row_g >= segs.s[2].row0) return segs.s[2];
    if (segs.n > 1 && row_g >= segs.s[1].row0) return segs.s[1];
    return segs.s[0];
}

// Butterfly warp reduction for R rows (R=4 or R=8) -> lanes 0..R-1 hold total sums for rows 0..R-1
// and issue a single coalesced store into sg.y[c * sg.n_out + row_out + lane].
template <int R>
__device__ __forceinline__ void df2_reduce_store_col(const float (&v)[R], int lane,
                                                     float* __restrict__ dst) {
    if constexpr (R == 4) {
        const float p0 = (lane & 1) ? v[1] : v[0];
        const float q0 = (lane & 1) ? v[0] : v[1];
        const float a0 = p0 + __shfl_xor_sync(0xffffffffu, q0, 1);
        const float p1 = (lane & 1) ? v[3] : v[2];
        const float q1 = (lane & 1) ? v[2] : v[3];
        const float a1 = p1 + __shfl_xor_sync(0xffffffffu, q1, 1);
        const float p2 = (lane & 2) ? a1 : a0;
        const float q2 = (lane & 2) ? a0 : a1;
        float s = p2 + __shfl_xor_sync(0xffffffffu, q2, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        if (lane < 4) dst[lane] = s;
    } else if constexpr (R == 8) {
        const float a0 = ((lane & 1) ? v[1] : v[0]) + __shfl_xor_sync(0xffffffffu, (lane & 1) ? v[0] : v[1], 1);
        const float a1 = ((lane & 1) ? v[3] : v[2]) + __shfl_xor_sync(0xffffffffu, (lane & 1) ? v[2] : v[3], 1);
        const float a2 = ((lane & 1) ? v[5] : v[4]) + __shfl_xor_sync(0xffffffffu, (lane & 1) ? v[4] : v[5], 1);
        const float a3 = ((lane & 1) ? v[7] : v[6]) + __shfl_xor_sync(0xffffffffu, (lane & 1) ? v[6] : v[7], 1);
        const float b0 = ((lane & 2) ? a1 : a0) + __shfl_xor_sync(0xffffffffu, (lane & 2) ? a0 : a1, 2);
        const float b1 = ((lane & 2) ? a3 : a2) + __shfl_xor_sync(0xffffffffu, (lane & 2) ? a2 : a3, 2);
        float s = ((lane & 4) ? b1 : b0) + __shfl_xor_sync(0xffffffffu, (lane & 4) ? b0 : b1, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        if (lane < 8) dst[lane] = s;
    }
}

template <int WARPS, int C_MAX, int R>
__global__ void __launch_bounds__(WARPS * 32, 2)
df2_gemm4_kernel(Df2GemmSegs segs,
                 const int8_t* __restrict__ xq,
                 const float* __restrict__ xd,
                 const int32_t* __restrict__ xsum,
                 int n_in, int ncols) {
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8;
    const int sub = wi % SUBS;
    if (row_g >= segs.total_rows) return;

    const Df2GemmSeg sg = df2_pick_seg(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5;
    const int steps = nb >> 4;
    const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t)row0 * (size_t)(n_in >> 1))
                                   + lane + sub * R * 32;
    const __half* __restrict__ wd = sg.d + (size_t)row0 * (size_t)nb + (lane >> 1) + sub * R * 16;
    const int4* __restrict__ xv = reinterpret_cast<const int4*>(xq) + lane;
    const bool is_even_lane = ((lane & 1) == 0);

    float acc[R][C_MAX];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int c = 0; c < C_MAX; ++c) acc[r][c] = 0.0f;
    }

    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t)st * 256 + r * 32];
            w[r] = make_int4(
                (int)(raw.x & 0x0F0F0F0Fu),
                (int)((raw.x >> 4) & 0x0F0F0F0Fu),
                (int)(raw.y & 0x0F0F0F0Fu),
                (int)((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t)st * 128 + r * 16]);
        }
        #pragma unroll
        for (int c = 0; c < C_MAX; ++c) {
            if (c < ncols) {
                const int4 x = xv[(size_t)c * (size_t)(n_in >> 4) + st * 32];
                const size_t bidx = (size_t)c * (size_t)nb + st * 16 + (lane >> 1);
                const float xs = xd[bidx];
                const int xb = is_even_lane ? (xsum[bidx] << 3) : 0;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = __dp4a(w[r].x, x.x, 0);
                    isum = __dp4a(w[r].y, x.y, isum);
                    isum = __dp4a(w[r].z, x.z, isum);
                    isum = __dp4a(w[r].w, x.w, isum);
                    acc[r][c] = fmaf(dw[r] * xs, (float)(isum - xb), acc[r][c]);
                }
            }
        }
    }

    const int row_out = row0 + sub * R;
    #pragma unroll
    for (int c = 0; c < C_MAX; ++c) {
        if (c < ncols) {
            float col_v[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) col_v[r] = acc[r][c];
            df2_reduce_store_col<R>(col_v, lane, sg.y + (size_t)c * (size_t)sg.n_out + row_out);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 4. RMSNorm + Quantization, Dynamic Grouped Conv (general conv_k = 2 or 4), and SiLU*Up
// ------------------------------------------------------------------------------------------------
// RMSNorm(h, gamma) -> optional xn + quantized (xq, xd, xsum). Grid M, block 256.
__global__ void df2_rms_quant_kernel(const float* __restrict__ h,
                                     const float* __restrict__ gamma,
                                     float* __restrict__ xn,
                                     int N, float eps,
                                     int8_t* __restrict__ xq,
                                     float* __restrict__ xd,
                                     int32_t* __restrict__ xsum) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = h[(size_t)row * (size_t)N + i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float sc = rsqrtf(tot / (float)N + eps);
    const int nb = N >> 5;
    for (int blk = warp; blk < nb; blk += 8) {
        const int i = (blk << 5) + lane;
        const float y = h[(size_t)row * (size_t)N + i] * sc * gamma[i];
        if (xn) xn[(size_t)row * (size_t)N + i] = y;
        df2_quant_block(y, blk, row, N, xq, xd, xsum);
    }
}

// Dynamic grouped causal conv (prepare phase: phase 0 of base & dyn) + quantize (xq, xd, xsum).
// Supports general conv_k (2 or 4) and conv_g (16). Grid (ceil(H/256), M), block 256.
__global__ void df2_conv_prepare_quant_kernel(const float* __restrict__ x,
                                              const float* __restrict__ dyn,
                                              int dyn_stride,
                                              const float* __restrict__ base,
                                              int H, int conv_k, int conv_g,
                                              int8_t* __restrict__ xq,
                                              float* __restrict__ xd,
                                              int32_t* __restrict__ xsum) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int b = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int c = (blk << 5) + lane;
    if (c >= H) return;
    const int groups = H / conv_g;
    const int grp = c / conv_g;
    const float* dyn_row = dyn + (size_t)b * (size_t)dyn_stride;
    float acc = 0.0f;
    for (int o = 0; o < conv_k; ++o) {
        if (b - o < 0) break;
        const float k = base[(size_t)o * (size_t)H + c] + dyn_row[(size_t)o * (size_t)groups + grp];
        acc = fmaf(k, x[(size_t)(b - o) * (size_t)H + c], acc);
    }
    df2_quant_block(acc, blk, b, H, xq, xd, xsum);
}

// Dynamic grouped causal conv (finish phase: phase 1 of base & dyn) + residual add into h +
// RMSNorm with gamma -> optional xn + quantized (xq, xd, xsum). Grid M, block 256.
__global__ void df2_conv_finish_residual_rms_quant_kernel(const float* __restrict__ x,
                                                          const float* __restrict__ dyn_p1,
                                                          int dyn_stride,
                                                          const float* __restrict__ base_p1,
                                                          float* __restrict__ h,
                                                          const float* __restrict__ gamma,
                                                          float* __restrict__ xn,
                                                          int H, int conv_k, int conv_g, float eps,
                                                          int8_t* __restrict__ xq,
                                                          float* __restrict__ xd,
                                                          int32_t* __restrict__ xsum) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groups = H / conv_g;
    const float* dyn_row = dyn_p1 + (size_t)b * (size_t)dyn_stride;
    __shared__ float red[8];

    float ss = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const int grp = c / conv_g;
        float acc = 0.0f;
        for (int o = 0; o < conv_k; ++o) {
            if (b - o < 0) break;
            const float k = base_p1[(size_t)o * (size_t)H + c] + dyn_row[(size_t)o * (size_t)groups + grp];
            acc = fmaf(k, x[(size_t)(b - o) * (size_t)H + c], acc);
        }
        const float nh = h[(size_t)b * (size_t)H + c] + acc;
        h[(size_t)b * (size_t)H + c] = nh;
        ss = fmaf(nh, nh, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float sc = rsqrtf(tot / (float)H + eps);
    const int nb = H >> 5;
    for (int blk = warp; blk < nb; blk += 8) {
        const int c = (blk << 5) + lane;
        const float y = h[(size_t)b * (size_t)H + c] * sc * gamma[c];
        if (xn) xn[(size_t)b * (size_t)H + c] = y;
        df2_quant_block(y, blk, b, H, xq, xd, xsum);
    }
}

// SiLU(gate) * up + quantize (xq, xd, xsum). Grid (ceil(I/256), M), block 256.
__global__ void df2_silu_mul_quant_kernel(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          int I,
                                          int8_t* __restrict__ xq,
                                          float* __restrict__ xd,
                                          int32_t* __restrict__ xsum) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int b = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int c = (blk << 5) + lane;
    if (c >= I) return;
    const size_t idx = (size_t)b * (size_t)I + c;
    const float g = gate[idx];
    const float silu = (g > -80.0f) ? (g / (1.0f + __expf(-g))) : 0.0f;
    df2_quant_block(silu * up[idx], blk, b, I, xq, xd, xsum);
}

// ------------------------------------------------------------------------------------------------
// 5. Per-Head RMSNorm + Optional NeoX Split-Half RoPE & Q8 KV Ring Write
// ------------------------------------------------------------------------------------------------
__global__ void df2_rope_inv_kernel(float theta, double* __restrict__ inv_tab) {
    const int i = threadIdx.x;  // 64 threads
    if (i < 64) inv_tab[i] = pow((double)theta, -(double)(2 * i) / (double)kHeadDim);
}

// Per-head RMSNorm (+ optional NeoX split-half double-precision RoPE when apply_rope != 0).
// Grid (M, heads), block 128.
__global__ void df2_norm_rope_head_kernel(const float* __restrict__ in,
                                          const float* __restrict__ gamma,
                                          const double* __restrict__ inv_tab,
                                          int pos0, int apply_rope,
                                          float* __restrict__ out,
                                          int heads, float eps) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[kHeadDim];

    const size_t off = ((size_t)r * (size_t)heads + (size_t)h) * kHeadDim + d;
    const float x = in[off];
    float ss = warp_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float tot = red[0] + red[1] + red[2] + red[3];
    const float v = x * rsqrtf(tot * (1.0f / (float)kHeadDim) + eps) * gamma[d];

    float res = v;
    if (apply_rope) {
        y[d] = v;
        __syncthreads();
        const int i = d & 63;
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        double ang = (double)(pos0 + r) * inv_tab[i];
        ang -= kTwoPi * rint(ang / kTwoPi);
        float sn, cs;
        sincosf((float)ang, &sn, &cs);
        res = (d < 64) ? (v * cs - y[d + 64] * sn) : (v * cs + y[d - 64] * sn);
    }
    out[off] = res;
}

// Context ingest KV write: K per-head RMSNorm (+ optional NeoX RoPE) + symmetric per-head-row Q8
// quantization of K and V into ring slot ((pos0 + r) % ring_cap).
// Separate planes: kring_q[h, slot, 128] int8 + kring_s[h, slot] float (132 B/head/tok, 16-B aligned!).
// Grid (n_rows, nkv), block 128.
__global__ void df2_kv_write_q8_kernel(const float* __restrict__ kin,
                                       const float* __restrict__ vin,
                                       const float* __restrict__ k_norm,
                                       const double* __restrict__ inv_tab,
                                       int pos0, int apply_rope, int ring_cap, int nkv, float eps,
                                       int8_t* __restrict__ kring_q, float* __restrict__ kring_s,
                                       int8_t* __restrict__ vring_q, float* __restrict__ vring_s,
                                       int64_t* __restrict__ ring_tag, int32_t epoch) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    __shared__ float red_ss[4];
    __shared__ float red_k[4];
    __shared__ float red_v[4];
    __shared__ float yk[kHeadDim];

    const size_t in_off = ((size_t)r * (size_t)nkv + (size_t)h) * kHeadDim + d;
    const float xk = kin[in_off];
    float ss = warp_sum(xk * xk);
    if ((d & 31) == 0) red_ss[d >> 5] = ss;
    __syncthreads();
    const float tot = red_ss[0] + red_ss[1] + red_ss[2] + red_ss[3];
    const float vk = xk * rsqrtf(tot * (1.0f / (float)kHeadDim) + eps) * k_norm[d];

    float kv = vk;
    if (apply_rope) {
        yk[d] = vk;
        __syncthreads();
        const int i = d & 63;
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        double ang = (double)(pos0 + r) * inv_tab[i];
        ang -= kTwoPi * rint(ang / kTwoPi);
        float sn, cs;
        sincosf((float)ang, &sn, &cs);
        kv = (d < 64) ? (vk * cs - yk[d + 64] * sn) : (vk * cs + yk[d - 64] * sn);
    }

    const float vv = vin[in_off];
    const float wk = warp_max(fabsf(kv));
    const float wv = warp_max(fabsf(vv));
    if ((d & 31) == 0) {
        red_k[d >> 5] = wk;
        red_v[d >> 5] = wv;
    }
    __syncthreads();

    const float amk = fmaxf(fmaxf(red_k[0], red_k[1]), fmaxf(red_k[2], red_k[3]));
    const float amv = fmaxf(fmaxf(red_v[0], red_v[1]), fmaxf(red_v[2], red_v[3]));
    const float sk = amk * (1.0f / 127.0f);
    const float sv = amv * (1.0f / 127.0f);
    const float invk = amk > 0.0f ? (127.0f / amk) : 0.0f;
    const float invv = amv > 0.0f ? (127.0f / amv) : 0.0f;
    const int qk = max(-127, min(127, __float2int_rn(kv * invk)));
    const int qv = max(-127, min(127, __float2int_rn(vv * invv)));

    const int pos = pos0 + r;
    const int slot = pos % ring_cap;
    const size_t s_off = (size_t)h * (size_t)ring_cap + (size_t)slot;
    kring_q[s_off * kHeadDim + d] = (int8_t)qk;
    vring_q[s_off * kHeadDim + d] = (int8_t)qv;
    if (d == 0) {
        kring_s[s_off] = sk;
        vring_s[s_off] = sv;
        if (ring_tag != nullptr && h == 0) {
            ring_tag[slot] = ((int64_t)epoch << 32) | (int64_t)pos;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 6. Split-K Flash Attention over Q8 KV Ring + FP32 Block KV (sm_75, arbitrary GQA ratio)
// ------------------------------------------------------------------------------------------------
// Each CTA owns (kvh, qtile, chunk): up to 32 queries belonging to the SAME KV head kvh, attending
// over key chunk [k_begin, k_end) of length <= chunk_size (32-key tiles in smem).
// Static smem: Qs[32*132] + Ks[32*132] + Sc[32*33] + Ps[32*36] + meta = 43,040 B (<= 48 KiB sm_75!).
constexpr int kAttnAS = 132;
constexpr int kAttnPS = 36;

__device__ __forceinline__ void df2_dequant_16_to_smem(const int4& packed, float sc, float* __restrict__ dst) {
    const uint32_t w[4] = {(uint32_t)packed.x, (uint32_t)packed.y, (uint32_t)packed.z, (uint32_t)packed.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int8_t b0 = (int8_t)(w[i] & 0xFFu);
        const int8_t b1 = (int8_t)((w[i] >> 8) & 0xFFu);
        const int8_t b2 = (int8_t)((w[i] >> 16) & 0xFFu);
        const int8_t b3 = (int8_t)((w[i] >> 24) & 0xFFu);
        *reinterpret_cast<float4*>(dst + i * 4) = make_float4(
            (float)b0 * sc, (float)b1 * sc, (float)b2 * sc, (float)b3 * sc);
    }
}

__global__ void __launch_bounds__(128)
df2_attn_splitk_q8_kernel(const float* __restrict__ q,
                          const int8_t* __restrict__ kring_q, const float* __restrict__ kring_s,
                          const int8_t* __restrict__ vring_q, const float* __restrict__ vring_s,
                          const float* __restrict__ kblk, const float* __restrict__ vblk,
                          const int64_t* __restrict__ ring_tag, int32_t epoch,
                          int anchor_pos, int lo, int nctx, int M_q, int M_blk,
                          int ring_cap, int window, int is_full, int is_causal,
                          int nh, int nkv, int gqa, int n_qtiles, int chunk_size,
                          float* __restrict__ part) {
    __shared__ __align__(16) float Qs[32 * kAttnAS];
    __shared__ __align__(16) float Ks[32 * kAttnAS];
    __shared__ __align__(16) float Ps[32 * kAttnPS];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ uint8_t kvalid[32];

    const int kvh = blockIdx.x / n_qtiles;
    const int qtile = blockIdx.x - kvh * n_qtiles;
    const int chunk = blockIdx.y;
    const int tid = threadIdx.x;

    const int q_total = M_q * gqa;
    const int q_base = qtile * 32;
    const int nq = min(32, q_total - q_base);
    const int nkeys = nctx + M_blk;
    const int k_begin = chunk * chunk_size;
    const int k_end = min(k_begin + chunk_size, nkeys);
    const int64_t ep_hi = (int64_t)epoch << 32;
    const float scale = rsqrtf((float)kHeadDim);

    // Load up to 32 scaled query vectors into Qs[qi][0..127] (4 threads per query, 32 dims/thread)
    {
        const int qi = tid >> 2;
        const int seg = tid & 3;
        const int d0 = seg * 32;
        if (qi < nq) {
            const int q_idx = q_base + qi;
            const int row = q_idx / gqa;
            const int g = q_idx - row * gqa;
            const int qh = kvh * gqa + g;
            const float* qsrc = q + ((size_t)row * (size_t)nh + (size_t)qh) * kHeadDim + d0;
            float* qdst = &Qs[qi * kAttnAS + d0];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float4 v = *reinterpret_cast<const float4*>(qsrc + u * 4);
                v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
                *reinterpret_cast<float4*>(qdst + u * 4) = v;
            }
        } else {
            float* qdst = &Qs[qi * kAttnAS + d0];
            #pragma unroll
            for (int u = 0; u < 8; ++u) *reinterpret_cast<float4*>(qdst + u * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    if (tid < 32) {
        m_s[tid] = -INFINITY;
        l_s[tid] = 0.0f;
    }

    float O[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;

    // 4 threads per key tile row (t = tid >> 2, seg = tid & 3 -> 32 dims/thread, coalesced 128B line/key)
    const int t_ld = tid >> 2;
    const int seg_ld = tid & 3;
    const int d_ld = seg_ld * 32;

    auto load_kv_tile = [&](int k0, const int8_t* rq, const float* rs, const float* blk) {
        const int k = k0 + t_ld;
        float* dst = &Ks[t_ld * kAttnAS + d_ld];
        if (k < nctx) {
            const int slot = (lo + k) % ring_cap;
            const size_t s_off = (size_t)kvh * (size_t)ring_cap + (size_t)slot;
            const float sc = rs[s_off];
            const int4* qptr = reinterpret_cast<const int4*>(rq + s_off * kHeadDim + d_ld);
            df2_dequant_16_to_smem(qptr[0], sc, dst);
            df2_dequant_16_to_smem(qptr[1], sc, dst + 16);
        } else if (k < nkeys) {
            const int kb = k - nctx;
            const float* src = blk + ((size_t)kb * (size_t)nkv + (size_t)kvh) * kHeadDim + d_ld;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                *reinterpret_cast<float4*>(dst + u * 4) = *reinterpret_cast<const float4*>(src + u * 4);
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                *reinterpret_cast<float4*>(dst + u * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };

    const int qg_s = tid >> 4;   // 0..7 -> 4 queries
    const int kg_s = tid & 15;   // 0..15 -> 2 keys (all 128 threads active!)
    const int qg_pv = tid >> 4;  // 0..7 -> 4 queries
    const int dg_pv = tid & 15;  // 0..15 -> 8 dims

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        load_kv_tile(k0, kring_q, kring_s, kblk);
        if (tid < 32) {
            const int k = k0 + tid;
            uint8_t ok = 1;
            if (k < nctx && ring_tag != nullptr) {
                const int pos_k = lo + k;
                ok = (ring_tag[pos_k % ring_cap] == (ep_hi | (int64_t)pos_k)) ? 1 : 0;
            }
            kvalid[tid] = ok;
        }
        __syncthreads();

        // S = Q * K^T (all 128 threads compute 4 queries x 2 keys)
        {
            float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
            #pragma unroll 4
            for (int d = 0; d < kHeadDim; d += 4) {
                float4 qv[4], kv[2];
                #pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg_s * 4 + i) * kAttnAS + d]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg_s * 2 + j) * kAttnAS + d]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        acc[i][j] = fmaf(qv[i].x, kv[j].x, acc[i][j]);
                        acc[i][j] = fmaf(qv[i].y, kv[j].y, acc[i][j]);
                        acc[i][j] = fmaf(qv[i].z, kv[j].z, acc[i][j]);
                        acc[i][j] = fmaf(qv[i].w, kv[j].w, acc[i][j]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int qi = qg_s * 4 + i;
                const int row = (qi < nq) ? ((q_base + qi) / gqa) : 0;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int t = kg_s * 2 + j;
                    const int k = k0 + t;
                    bool ok = (qi < nq) && (k < nkeys);
                    if (ok && k < nctx) {
                        const int pos_k = lo + k;
                        const bool win_ok = (is_full != 0) || ((anchor_pos + row - pos_k) < window);
                        ok = win_ok && (kvalid[t] != 0);
                    } else if (ok) {
                        const int kb = k - nctx;
                        ok = (is_causal == 0) || (kb <= row);
                    }
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
            }
        }
        __syncthreads();

        // Online softmax: 4 threads per query, 8 keys per thread
        {
            const int qi = tid >> 2;
            const int sub = tid & 3;
            float v[8];
            float tmax = -INFINITY;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                v[u] = Sc[qi * 33 + sub * 8 + u];
                tmax = fmaxf(tmax, v[u]);
            }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * kAttnPS + qi] = p;
                psum += p;
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) {
                l_s[qi] = l_s[qi] * corr + psum;
                m_s[qi] = mn;
                corr_s[qi] = corr;
            }
        }
        __syncthreads();

        // Load V tile into Ks, then O = corr * O + P * V
        load_kv_tile(k0, vring_q, vring_s, vblk);
        __syncthreads();

        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
            #pragma unroll 4
            for (int t = 0; t < 32; ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * kAttnPS + qg_pv * 4]);
                const float4 va = *reinterpret_cast<const float4*>(&Ks[t * kAttnAS + dg_pv * 8]);
                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * kAttnAS + dg_pv * 8 + 4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }

    __syncthreads();
    const size_t chunk_stride = (size_t)M_q * (size_t)nh;
    if (tid < nq) {
        const int q_idx = q_base + tid;
        const int row = q_idx / gqa;
        const int qh = kvh * gqa + (q_idx - row * gqa);
        float* pb = part + ((size_t)chunk * chunk_stride + (size_t)row * (size_t)nh + (size_t)qh) * 130;
        pb[0] = m_s[tid];
        pb[1] = l_s[tid];
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int qi = qg_pv * 4 + i;
        if (qi < nq) {
            const int q_idx = q_base + qi;
            const int row = q_idx / gqa;
            const int qh = kvh * gqa + (q_idx - row * gqa);
            float* o = part + ((size_t)chunk * chunk_stride + (size_t)row * (size_t)nh + (size_t)qh) * 130 + 2 + dg_pv * 8;
            *reinterpret_cast<float2*>(o + 0) = make_float2(O[i][0], O[i][1]);
            *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
            *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
            *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
        }
    }
}

// Merge Split-K attention partials AND fuse quantization directly for o_proj!
// Grid (M_q * nh), block 128 (4 warps = 4 32-element blocks of head_dim 128).
__global__ void df2_attn_merge_quant_kernel(const float* __restrict__ part,
                                            int nchunks, int M_q, int nh,
                                            int8_t* __restrict__ xq,
                                            float* __restrict__ xd,
                                            int32_t* __restrict__ xsum) {
    const int a = blockIdx.x;  // row * nh + qh
    const int d = threadIdx.x;
    const size_t chunk_stride = (size_t)M_q * (size_t)nh;

    float M = -INFINITY;
    for (int c = 0; c < nchunks; ++c) {
        M = fmaxf(M, part[((size_t)c * chunk_stride + (size_t)a) * 130]);
    }
    float L = 0.0f;
    float o = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* p = part + ((size_t)c * chunk_stride + (size_t)a) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L = fmaf(p[1], w, L);
        o = fmaf(p[2 + d], w, o);
    }
    const int row = a / nh;
    const int qh = a - row * nh;
    const float val = (L > 0.0f) ? (o / L) : 0.0f;
    df2_quant_block(val, qh * 4 + (d >> 5), row, nh * kHeadDim, xq, xd, xsum);
}

// ------------------------------------------------------------------------------------------------
// 7. Direct dp4a MXFP4 32K Draft Head GEMV (51 MiB slab read ONCE for all M rows!)
// ------------------------------------------------------------------------------------------------
// Grid (V32 / 8 = 4096), block 256 (8 warps, 1 warp per vocab row).
template <int MAX_M>
__global__ void __launch_bounds__(256)
df2_head_mxfp4_kernel(const uint8_t* __restrict__ head_mx,
                      const int8_t* __restrict__ xq,
                      const float* __restrict__ xd,
                      int V32, int K, int M,
                      float* __restrict__ logits) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= V32) return;

    const uint8_t* wb = head_mx + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sb = head_mx + (size_t)V32 * (size_t)(K >> 1) + (size_t)row * (size_t)(K >> 5);
    const int nb = K >> 5;
    const int iters = K >> 8;  // 3072 / 256 = 12

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int it = 0; it < iters; ++it) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(wb + it * 128 + lane * 4);
        const int m0 = df2_mx4_i8(w);
        const int m1 = df2_mx4_i8(w >> 16);
        const int blk = it * 8 + (lane >> 2);
        const uint32_t e = sb[blk];
        // UE8M0: e == 255 -> 0 (pack spec); 0.5f cancels the 2x scale in df2_mx4_i8.
        const float ws = (e == 255u) ? 0.0f : (0.5f * __uint_as_float(e << 23));

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const int2 xv = *reinterpret_cast<const int2*>(xq + (size_t)m * (size_t)K + it * 256 + lane * 8);
                const float xs = xd[(size_t)m * (size_t)nb + blk];
                int dp = __dp4a(m0, xv.x, 0);
                dp = __dp4a(m1, xv.y, dp);
                acc[m] = fmaf(ws * xs, (float)dp, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float s = warp_sum(acc[m]);
            if (lane == 0) logits[(size_t)m * (size_t)V32 + row] = s;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 8. Two-Stage GPU Top-K (top_k <= 32) over [M, V32] Logits
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ bool df2_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

__device__ __forceinline__ void df2_warp_argmax2(float& bv, int& bi) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (df2_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
}

__device__ __forceinline__ void df2_warp_argmax3(float& bv, int& bi, int& bp) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        const int op = __shfl_xor_sync(0xffffffffu, bp, o);
        if (df2_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
    }
}

// Stage 1: grid (M, kTopPartBlocks=32), block 256. Chunk size = ceil(V32/32) <= 2048 (8 KiB smem).
__global__ void df2_topk32_part_kernel(const float* __restrict__ logits, int V32, int top_k,
                                       float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ float vals[2048];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int win;

    const int row = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int cs = (V32 + kTopPartBlocks - 1) / kTopPartBlocks;
    const int c0 = blk * cs;
    const int c1 = min(c0 + cs, V32);

    float my_v = -INFINITY;
    int my_i = 0x7fffffff;
    for (int i = tid; i < cs; i += 256) {
        const float lv = (c0 + i < c1) ? logits[(size_t)row * (size_t)V32 + c0 + i] : -INFINITY;
        vals[i] = lv;
        if (df2_better(lv, i, my_v, my_i)) { my_v = lv; my_i = i; }
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        if (k > 0 && win >= 0 && (win & 255) == tid) {
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            for (int i = tid; i < cs; i += 256) {
                if (df2_better(vals[i], i, my_v, my_i)) { my_v = vals[i]; my_i = i; }
            }
        }
        float bv = my_v;
        int bi = my_i;
        df2_warp_argmax2(bv, bi);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 8; ++w) {
                if (df2_better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            }
            const size_t o = ((size_t)row * kTopPartBlocks + blk) * (size_t)top_k + k;
            cval[o] = v;
            cidx[o] = (v == -INFINITY) ? -1 : (c0 + ix);
            win = (v != -INFINITY) ? ix : -1;
            if (v != -INFINITY) vals[ix] = -INFINITY;
        }
        __syncthreads();
    }
}

// Stage 2: grid (M), block 256. Merges kTopPartBlocks * top_k <= 1024 candidates per row.
__global__ void df2_topk32_merge_kernel(const float* __restrict__ cval,
                                        const int32_t* __restrict__ cidx,
                                        int top_k,
                                        float* __restrict__ out_val,
                                        int32_t* __restrict__ out_idx32) {
    __shared__ float sv[kTopPartBlocks * kMaxTopK];
    __shared__ int si[kTopPartBlocks * kMaxTopK];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    __shared__ int win_p;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nc = kTopPartBlocks * top_k;

    float my_v = -INFINITY;
    int my_i = 0x7fffffff;
    int my_p = -1;
    for (int i = tid; i < nc; i += 256) {
        const float lv = cval[(size_t)row * (size_t)nc + i];
        const int li = cidx[(size_t)row * (size_t)nc + i];
        sv[i] = lv;
        si[i] = li;
        if (li >= 0 && df2_better(lv, li, my_v, my_i)) { my_v = lv; my_i = li; my_p = i; }
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        if (k > 0 && win_p >= 0 && (win_p & 255) == tid) {
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            my_p = -1;
            for (int i = tid; i < nc; i += 256) {
                if (si[i] >= 0 && df2_better(sv[i], si[i], my_v, my_i)) {
                    my_v = sv[i]; my_i = si[i]; my_p = i;
                }
            }
        }
        float bv = my_v;
        int bi = my_i;
        int bp = my_p;
        df2_warp_argmax3(bv, bi, bp);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (df2_better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            }
            win_p = p;
            if (p >= 0) si[p] = -1;
            out_val[(size_t)row * (size_t)top_k + k] = v;
            out_idx32[(size_t)row * (size_t)top_k + k] = (p >= 0) ? ix : 0;
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------
// 9. Host AVX2/FMA CandidateSelector Math (runtime-dispatched, zero -mavx2 flag required!)
// ------------------------------------------------------------------------------------------------
static inline float h_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float h_fp16_to_f32(uint16_t h) {
    const uint32_t sgn = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 31u;
    const uint32_t m = h & 1023u;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = sgn;
        else {
            float f = std::ldexp((float)m, -24);
            std::memcpy(&bits, &f, 4);
            bits |= sgn;
        }
    } else if (e == 31) {
        bits = sgn | 0x7F800000u | (m << 13);
    } else {
        bits = sgn | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

static inline void h_dequant_q4_row(const uint8_t* row, int rank, float* out) {
    const int nb = rank >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t)b * 18;
        const uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        const float d = h_fp16_to_f32(dh);
        float* o = out + b * 32;
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = blk[2 + i];
            o[i]      = (float)((int)(byte & 0x0Fu) - 8) * d;
            o[i + 16] = (float)((int)(byte >> 4) - 8) * d;
        }
    }
}

#if NCX_DF2_HAVE_AVX2_TARGET
__attribute__((target("avx2,fma")))
static void h_mul_bf16_f32_avx2(const uint16_t* __restrict__ a_bf16,
                                const float* __restrict__ hp,
                                float* __restrict__ vp, int rank) {
    int d = 0;
    for (; d + 8 <= rank; d += 8) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_bf16 + d));
        const __m256 a32 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16));
        const __m256 h32 = _mm256_loadu_ps(hp + d);
        _mm256_storeu_ps(vp + d, _mm256_mul_ps(a32, h32));
    }
    for (; d < rank; ++d) vp[d] = h_bf16_to_f32(a_bf16[d]) * hp[d];
}

__attribute__((target("avx2,fma")))
static float h_dot_bf16_f32_avx2(const uint16_t* __restrict__ b_bf16,
                                 const float* __restrict__ vp, int rank) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 16 <= rank; d += 16) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_bf16 + d));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_bf16 + d + 8));
        const __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        const __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(vp + d), acc0);
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(vp + d + 8), acc1);
    }
    __m256 s = _mm256_add_ps(acc0, acc1);
    const __m128 lo = _mm256_castps256_ps128(s);
    const __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    float sum = _mm_cvtss_f32(r);
    for (; d < rank; ++d) sum += h_bf16_to_f32(b_bf16[d]) * vp[d];
    return sum;
}
#endif

static inline bool h_cpu_has_avx2_fma() {
#if NCX_DF2_HAVE_AVX2_TARGET
    static const bool ok = (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
    return ok;
#else
    return false;
#endif
}

static inline void h_selector_walk_bf16(const uint16_t* pred_cb, const uint16_t* succ_cb,
                                        const float* hp, const float* unary,
                                        const int32_t* cand_tok,
                                        int rank, int top_k, int n_steps, int vocab,
                                        int anchor_tok,
                                        std::vector<int>& chain, std::vector<float>& probs) {
    chain.resize((size_t)n_steps);
    probs.resize((size_t)n_steps);
    alignas(32) float vp_stack[512];
    std::vector<float> vp_heap;
    float* vp = vp_stack;
    if (rank > 512) { vp_heap.resize((size_t)rank); vp = vp_heap.data(); }
    float sc[kMaxTopK];
    const bool use_avx2 = h_cpu_has_avx2_fma();

    int prev = (anchor_tok >= 0 && anchor_tok < vocab) ? anchor_tok : 0;
    for (int i = 0; i < n_steps; ++i) {
        const uint16_t* a_row = pred_cb + (size_t)prev * (size_t)rank;
        const float* hp_row = hp + (size_t)i * (size_t)rank;
#if NCX_DF2_HAVE_AVX2_TARGET
        if (use_avx2) {
            h_mul_bf16_f32_avx2(a_row, hp_row, vp, rank);
        } else
#endif
        {
            for (int d = 0; d < rank; ++d) vp[d] = h_bf16_to_f32(a_row[d]) * hp_row[d];
        }
        int bj = 0;
        float bv = -INFINITY;
        for (int j = 0; j < top_k; ++j) {
            const int tok = cand_tok[(size_t)i * (size_t)top_k + j];
            const int safe_tok = (tok >= 0 && tok < vocab) ? tok : 0;
            const uint16_t* b_row = succ_cb + (size_t)safe_tok * (size_t)rank;
            float dot = 0.0f;
#if NCX_DF2_HAVE_AVX2_TARGET
            if (use_avx2) {
                dot = h_dot_bf16_f32_avx2(b_row, vp, rank);
            } else
#endif
            {
                for (int d = 0; d < rank; ++d) dot += h_bf16_to_f32(b_row[d]) * vp[d];
            }
            const float s = unary[(size_t)i * (size_t)top_k + j] + dot;
            sc[j] = s;
            if (j == 0 || s > bv) { bv = s; bj = j; }
        }
        float z = 0.0f;
        for (int j = 0; j < top_k; ++j) z += std::exp(sc[j] - bv);
        const int pick = cand_tok[(size_t)i * (size_t)top_k + bj];
        chain[(size_t)i] = pick;
        probs[(size_t)i] = (z > 0.0f) ? (1.0f / z) : 1.0f;
        prev = (pick >= 0 && pick < vocab) ? pick : 0;
    }
}

static inline void h_selector_walk_q4(const uint8_t* pred_cb, const uint8_t* succ_cb,
                                      const float* hp, const float* unary,
                                      const int32_t* cand_tok,
                                      int rank, int top_k, int n_steps, int vocab,
                                      int anchor_tok,
                                      std::vector<int>& chain, std::vector<float>& probs) {
    chain.resize((size_t)n_steps);
    probs.resize((size_t)n_steps);
    const size_t row_bytes = (size_t)(rank >> 5) * 18;
    std::vector<float> vp((size_t)rank), tmp((size_t)rank);
    float sc[kMaxTopK];

    int prev = (anchor_tok >= 0 && anchor_tok < vocab) ? anchor_tok : 0;
    for (int i = 0; i < n_steps; ++i) {
        h_dequant_q4_row(pred_cb + (size_t)prev * row_bytes, rank, tmp.data());
        const float* hp_row = hp + (size_t)i * (size_t)rank;
        for (int d = 0; d < rank; ++d) vp[(size_t)d] = tmp[(size_t)d] * hp_row[d];
        int bj = 0;
        float bv = -INFINITY;
        for (int j = 0; j < top_k; ++j) {
            const int tok = cand_tok[(size_t)i * (size_t)top_k + j];
            const int safe_tok = (tok >= 0 && tok < vocab) ? tok : 0;
            h_dequant_q4_row(succ_cb + (size_t)safe_tok * row_bytes, rank, tmp.data());
            float dot = 0.0f;
            for (int d = 0; d < rank; ++d) dot += tmp[(size_t)d] * vp[(size_t)d];
            const float s = unary[(size_t)i * (size_t)top_k + j] + dot;
            sc[j] = s;
            if (j == 0 || s > bv) { bv = s; bj = j; }
        }
        float z = 0.0f;
        for (int j = 0; j < top_k; ++j) z += std::exp(sc[j] - bv);
        const int pick = cand_tok[(size_t)i * (size_t)top_k + bj];
        chain[(size_t)i] = pick;
        probs[(size_t)i] = (z > 0.0f) ? (1.0f / z) : 1.0f;
        prev = (pick >= 0 && pick < vocab) ? pick : 0;
    }
}

// ------------------------------------------------------------------------------------------------
// 10. Small Utilities (CSV parsing, file pread)
// ------------------------------------------------------------------------------------------------
static inline std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    if (s.empty() || s == "none") return out;
    const char* p = s.c_str();
    char* ep = nullptr;
    while (*p) {
        long v = std::strtol(p, &ep, 10);
        if (ep == p) { ++p; continue; }
        out.push_back((int)v);
        p = ep;
        if (*p == ',') ++p;
    }
    return out;
}

static inline bool read_file_at(std::FILE* fp, uint64_t off, void* dst, size_t n) {
#if defined(_WIN32)
    if (_fseeki64(fp, (long long)off, SEEK_SET) != 0) return false;
#else
    if (fseeko(fp, (off_t)off, SEEK_SET) != 0) return false;
#endif
    return std::fread(dst, 1, n, fp) == n;
}

}  // namespace ncx_df2

// Reopen ncx_main.cu's anonymous namespace to define Engine::DFlash2 and Engine::df2_* methods.
namespace {

struct Engine::DFlash2 {
    struct MatQ4 {
        const uint8_t* q = nullptr;
        const __half* d = nullptr;
        int rows = 0;
        int cols = 0;
    };

    struct LayerW {
        MatQ4 q_proj, k_proj, v_proj, o_proj;
        MatQ4 gate_proj, up_proj, down_proj;
        MatQ4 attn_conv_kp, mlp_conv_kp;
        const float* input_ln = nullptr;
        const float* post_attn_ln = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* attn_conv_base = nullptr;  // [2, conv_k, H]
        const float* mlp_conv_base = nullptr;   // [2, conv_k, H]
    };

    // Parsed DF2P configuration (TensorFold defaults; overridden from DF2P cfg)
    int hidden = 3072;
    int layers = 5;
    int heads = 24;
    int kv_heads = 8;
    int head_dim = 128;
    int inter = 12288;
    int window = 4096;
    int ring_cap = 4096;
    float rope_theta = 10000.0f;
    float eps = 1e-6f;
    int block_size = 16;
    int conv_group = 16;
    int conv_kernel = 4;
    int mask_token = 999;
    bool has_mask_emb = false;
    int rank = 256;
    int top_k = 32;
    uint32_t no_rope_mask = 0;
    uint32_t full_attn_mask = 0;
    bool is_causal = false;
    int vocab = VOCAB;
    int n_taps = 5;
    std::vector<int> tap_lids;          // e.g. {2, 20, 36, 54, 72}
    int lid_to_slot[128] = {};          // maps Megatron lid -> tap slot 0..n_taps-2 (-1 if not a tap)

    // Section A: GPU-resident tiled weights (~423.4 MiB)
    uint8_t* d_blob = nullptr;
    size_t blob_bytes = 0;
    MatQ4 fc_w;
    MatQ4 hp_w;
    const float* hidden_norm_w = nullptr;
    const float* final_norm_w = nullptr;
    float* d_mask_emb = nullptr;        // [H] f32 (owned if !has_mask_emb; else alias into d_blob)
    bool mask_emb_owned = false;
    LayerW lw[ncx_df2::kMaxLayers];

    // Section B: Host-mappable CandidateSelector codebooks (256 MiB host RAM, 0 MiB VRAM!)
    int cb_fd = -1;
    void* cb_mmap = nullptr;
    size_t cb_mmap_len = 0;
    std::vector<uint8_t> cb_fallback;   // used only if POSIX mmap unavailable/fails
    bool cb_is_q4 = false;
    const uint8_t* pred_cb = nullptr;   // [vocab, rank] bf16 (or q4_0)
    const uint8_t* succ_cb = nullptr;   // [vocab, rank] bf16 (or q4_0)

    // 32K MXFP4 draft head from trunk pack Section 2 (51.00 MiB raw MXFP4 on GPU!)
    int head_v32 = 32768;
    std::vector<int32_t> ids32k;        // host copy [32768]
    uint8_t* d_head_mx = nullptr;       // raw MXFP4 [32768, H]

    // 5-layer per-head-row symmetric Q8 KV ring (41.25 MiB VRAM) + ring tags
    int8_t* kring_q[ncx_df2::kMaxLayers] = {};
    float* kring_s[ncx_df2::kMaxLayers] = {};
    int8_t* vring_q[ncx_df2::kMaxLayers] = {};
    float* vring_s[ncx_df2::kMaxLayers] = {};
    int64_t* d_ring_tag = nullptr;
    double* d_rope_inv = nullptr;

    // Tap capture buffers:
    //   - T <= 8 (decode/verify): direct D2D into d_tap_gpu[n_taps, 16, H] bf16 (0.47 MiB)
    //   - T > 8  (prefill):       pinned host staging h_tap_slot[slot][keep, H] bf16
    uint16_t* d_tap_gpu = nullptr;
    uint16_t* h_tap_slot[ncx_df2::kMaxTaps] = {};
    int h_tap_cap[ncx_df2::kMaxTaps] = {};
    bool h_tap_pinned[ncx_df2::kMaxTaps] = {};
    bool last_cap_on_gpu = true;
    int last_cap_T = 0;
    int last_cap_skip = 0;
    int last_cap_keep = 0;

    // Persistent scratch buffers across layers (~0.76 MiB)
    float* d_h = nullptr;               // [B, H]
    float* d_xn = nullptr;              // [B, H]
    float* d_dyn = nullptr;             // [B, 2 * conv_k * (H / conv_g)]
    int8_t* d_xq = nullptr;             // [B, max(n_taps*H, I, NH*HD)]
    float* d_xd = nullptr;              // [B, max_K / 32]
    int32_t* d_xsum = nullptr;          // [B, max_K / 32]

    // Aliased working slab d_work (~3.62 MiB) for mutually exclusive phases:
    //   Attn:   q, k, v, qn, kblk, part (o aliases q after attn_merge)
    //   MLP:    gate, up (mlp aliases gate after silu_mul)
    //   Head:   logits, top_cval, top_cidx, cand_val, cand_idx, hp
    //   Ingest: fc_out, kc, vc
    uint8_t* d_work = nullptr;
    size_t work_bytes = 0;
    float *w_q = nullptr, *w_k = nullptr, *w_v = nullptr, *w_qn = nullptr, *w_kblk = nullptr, *w_part = nullptr;
    float *w_o = nullptr;
    float *w_gate = nullptr, *w_up = nullptr, *w_mlp = nullptr;
    float *w_logits = nullptr, *w_top_cval = nullptr, *w_cand_val = nullptr, *w_hp = nullptr;
    int32_t *w_top_cidx = nullptr, *w_cand_idx = nullptr;
    float *w_fc_out = nullptr, *w_kc = nullptr, *w_vc = nullptr;

    // Pinned host D2H readout buffer (~9 KiB for top-32 + hp[M, 256])
    int32_t* h_cand_idx = nullptr;
    float* h_cand_val = nullptr;
    float* h_hp = nullptr;

    // Runtime state & counters
    int ctx_pos = 0;
    int32_t epoch = 1;
    size_t vram_bytes = 0;
    size_t host_bytes = 0;
    uint64_t cycles = 0, drafted = 0, accepted = 0, ingested = 0;
    double t_draft = 0.0, t_ingest = 0.0;

    DFlash2() {
        for (int i = 0; i < 128; ++i) lid_to_slot[i] = -1;
    }

    ~DFlash2() {
        auto fr = [](void* p) { if (p) cudaFree(p); };
        fr(d_blob);
        if (mask_emb_owned) fr(d_mask_emb);
        fr(d_head_mx);
        for (int l = 0; l < ncx_df2::kMaxLayers; ++l) {
            fr(kring_q[l]); fr(kring_s[l]);
            fr(vring_q[l]); fr(vring_s[l]);
        }
        fr(d_ring_tag);
        fr(d_rope_inv);
        fr(d_tap_gpu);
        fr(d_h); fr(d_xn); fr(d_dyn);
        fr(d_xq); fr(d_xd); fr(d_xsum);
        fr(d_work);
        for (int s = 0; s < ncx_df2::kMaxTaps; ++s) {
            if (h_tap_slot[s]) {
                if (h_tap_pinned[s]) cudaFreeHost(h_tap_slot[s]);
                else std::free(h_tap_slot[s]);
            }
        }
        if (h_cand_idx) cudaFreeHost(h_cand_idx);
        if (h_cand_val) cudaFreeHost(h_cand_val);
        if (h_hp) cudaFreeHost(h_hp);
#if !defined(_WIN32)
        if (cb_mmap) munmap(cb_mmap, cb_mmap_len);
        if (cb_fd >= 0) ::close(cb_fd);
#endif
    }

    int dyn_stride() const { return 2 * conv_kernel * (hidden / conv_group); }

    bool ensure_host_tap_slot(int slot, int need_rows, cudaStream_t stream) {
        if (h_tap_cap[slot] >= need_rows) return true;
        const int alloc_rows = std::min(ring_cap, std::max(need_rows, 512));
        if (h_tap_slot[slot]) {
            // Wait for any in-flight async H2D from the previous chunk before freeing pinned host staging.
            CK(cudaStreamSynchronize(stream));
            if (h_tap_pinned[slot]) cudaFreeHost(h_tap_slot[slot]);
            else std::free(h_tap_slot[slot]);
            h_tap_slot[slot] = nullptr;
            h_tap_cap[slot] = 0;
            h_tap_pinned[slot] = false;
        }
        const size_t bytes = (size_t)alloc_rows * (size_t)hidden * sizeof(uint16_t);
        uint16_t* p = nullptr;
        if (cudaMallocHost(&p, bytes) == cudaSuccess) {
            h_tap_slot[slot] = p;
            h_tap_cap[slot] = alloc_rows;
            h_tap_pinned[slot] = true;
            return true;
        }
        (void)cudaGetLastError();
        p = static_cast<uint16_t*>(std::malloc(bytes));
        if (!p) return false;
        h_tap_slot[slot] = p;
        h_tap_cap[slot] = alloc_rows;
        h_tap_pinned[slot] = false;
        return true;
    }

    void launch_gemm4(const MatQ4* mats, float* const* outs, int n_mats, int ncols,
                      const int8_t* xq_ptr, const float* xd_ptr, const int32_t* xsum_ptr,
                      cudaStream_t stream) const {
        if (ncols <= 0 || n_mats <= 0) return;
        const int n_in = mats[0].cols;
        ncx_df2::Df2GemmSegs segs{};
        segs.n = n_mats;
        int row0 = 0;
        for (int i = 0; i < n_mats; ++i) {
            segs.s[i] = {mats[i].q, mats[i].d, outs[i], row0, mats[i].rows};
            row0 += mats[i].rows;
        }
        segs.total_rows = row0;
        const int nb = n_in >> 5;
        for (int c0 = 0; c0 < ncols; c0 += 16) {
            const int nc = std::min(16, ncols - c0);
            ncx_df2::Df2GemmSegs sl = segs;
            if (c0 > 0) {
                for (int i = 0; i < n_mats; ++i) sl.s[i].y += (size_t)c0 * (size_t)sl.s[i].n_out;
            }
            const int8_t* xqc = xq_ptr + (size_t)c0 * (size_t)n_in;
            const float* xdc = xd_ptr + (size_t)c0 * (size_t)nb;
            const int32_t* xsc = xsum_ptr + (size_t)c0 * (size_t)nb;
            if (nc <= 8) {
                // C=8, R=8: 1 warp per 8-row group, 4 warps/block
                const int n_warps = (segs.total_rows + 7) / 8;
                const int grid = (n_warps + 3) / 4;
                ncx_df2::df2_gemm4_kernel<4, 8, 8><<<grid, 128, 0, stream>>>(sl, xqc, xdc, xsc, n_in, nc);
            } else {
                // C=16, R=4: 2 warps per 8-row group, 4 warps/block
                const int n_warps = (segs.total_rows + 3) / 4;
                const int grid = (n_warps + 3) / 4;
                ncx_df2::df2_gemm4_kernel<4, 16, 4><<<grid, 128, 0, stream>>>(sl, xqc, xdc, xsc, n_in, nc);
            }
        }
    }

    // Ingest n_rows (1 <= n_rows <= 16) already staged in d_tap_gpu[slot][0..n_rows-1] at positions pos0..pos0+n_rows-1.
    void ingest_gpu_batch(int pos0, int n_rows, cudaStream_t stream) {
        if (n_rows <= 0) return;
        const int K_taps = n_taps * hidden;
        const dim3 gq((unsigned)((K_taps + 255) / 256), (unsigned)n_rows);
        ncx_df2::df2_gather_quant_taps_bf16_kernel<<<gq, 256, 0, stream>>>(
            d_tap_gpu, ncx_df2::kMaxBlock, n_taps, hidden, d_xq, d_xd, d_xsum);

        // fc_out [n_rows, H] = fc_w * taps
        float* fc_outs[1] = {w_fc_out};
        launch_gemm4(&fc_w, fc_outs, 1, n_rows, d_xq, d_xd, d_xsum, stream);

        // hidden_norm(fc_out) -> quantized (d_xq, d_xd, d_xsum) [n_rows, H]
        ncx_df2::df2_rms_quant_kernel<<<n_rows, 256, 0, stream>>>(
            w_fc_out, hidden_norm_w, nullptr, hidden, eps, d_xq, d_xd, d_xsum);

        // Per-layer K/V projections + K-norm + optional RoPE + symmetric Q8 ring write
        for (int l = 0; l < layers; ++l) {
            const MatQ4 kv_mats[2] = {lw[l].k_proj, lw[l].v_proj};
            float* kv_outs[2] = {w_kc, w_vc};
            launch_gemm4(kv_mats, kv_outs, 2, n_rows, d_xq, d_xd, d_xsum, stream);
            const int apply_rope = (((no_rope_mask >> l) & 1u) == 0u) ? 1 : 0;
            const dim3 gkv((unsigned)n_rows, (unsigned)kv_heads);
            ncx_df2::df2_kv_write_q8_kernel<<<gkv, 128, 0, stream>>>(
                w_kc, w_vc, lw[l].k_norm, d_rope_inv, pos0, apply_rope, ring_cap, kv_heads, eps,
                kring_q[l], kring_s[l], vring_q[l], vring_s[l],
                (l == 0) ? d_ring_tag : nullptr, epoch);
        }
        ctx_pos = pos0 + n_rows;
        ingested += (uint64_t)n_rows;
    }
};

// ------------------------------------------------------------------------------------------------
// Engine::load_dflash2 - DF2P v1 loader (Section A GPU q4_0 + Section B host mmap + Section 2 MXFP4 head)
// ------------------------------------------------------------------------------------------------
bool Engine::load_dflash2(const std::string& path) {
    const double t0 = now_s();
    if (df2) {
        delete df2;
        df2 = nullptr;
        df2_loaded = false;
    }

    struct RawTensor {
        std::string name, dtype;
        int rows = 0, cols = 0;
        uint64_t off = 0, bytes = 0;
    };

    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "[ncx] dflash2: cannot open %s\n", path.c_str());
        return false;
    }
    struct FileGuard { std::FILE* f; ~FileGuard() { if (f) std::fclose(f); } } fg{fp};

    uint8_t hdr_raw[12];
    if (std::fread(hdr_raw, 1, 12, fp) != 12 || std::memcmp(hdr_raw, "DF2P", 4) != 0) {
        std::fprintf(stderr, "[ncx] dflash2: %s is not a DF2P file\n", path.c_str());
        return false;
    }
    uint32_t ver = 0, ilen = 0;
    std::memcpy(&ver, hdr_raw + 4, 4);
    std::memcpy(&ilen, hdr_raw + 8, 4);
    if (ver != 1 || ilen == 0 || ilen > (64u << 20)) {
        std::fprintf(stderr, "[ncx] dflash2: unsupported DF2P version=%u index_len=%u\n", ver, ilen);
        return false;
    }
    std::string idx_txt(ilen, '\0');
    if (std::fread(&idx_txt[0], 1, ilen, fp) != ilen) {
        std::fprintf(stderr, "[ncx] dflash2: truncated DF2P index\n");
        return false;
    }
    const uint64_t data_base = 12ull + (uint64_t)ilen;

    std::unique_ptr<DFlash2> d(new DFlash2());
    std::vector<RawTensor> tensors;
    std::unordered_map<std::string, size_t> tmap;
    std::string cfg_taps, cfg_tap_lids, cfg_no_rope, cfg_layer_types;
    bool have_no_rope_mask = false, have_full_attn_mask = false;

    auto apply_cfg_kv = [&](const std::string& k, const std::string& v) {
        if (k == "hidden" || k == "hidden_size") d->hidden = std::atoi(v.c_str());
        else if (k == "layers" || k == "num_hidden_layers") d->layers = std::atoi(v.c_str());
        else if (k == "heads" || k == "num_attention_heads") d->heads = std::atoi(v.c_str());
        else if (k == "kv_heads" || k == "num_key_value_heads") d->kv_heads = std::atoi(v.c_str());
        else if (k == "head_dim") d->head_dim = std::atoi(v.c_str());
        else if (k == "inter" || k == "intermediate_size") d->inter = std::atoi(v.c_str());
        else if (k == "window" || k == "sliding_window") d->window = std::atoi(v.c_str());
        else if (k == "rope_theta") d->rope_theta = (float)std::atof(v.c_str());
        else if (k == "eps" || k == "rms_norm_eps") d->eps = (float)std::atof(v.c_str());
        else if (k == "block" || k == "block_size") d->block_size = std::atoi(v.c_str());
        else if (k == "conv_group" || k == "conv_group_size") d->conv_group = std::atoi(v.c_str());
        else if (k == "conv_kernel" || k == "conv_kernel_size") d->conv_kernel = std::atoi(v.c_str());
        else if (k == "mask_token" || k == "mask_token_id") d->mask_token = std::atoi(v.c_str());
        else if (k == "has_mask_embedding") d->has_mask_emb = (std::atoi(v.c_str()) != 0);
        else if (k == "rank" || k == "selector_rank") d->rank = std::atoi(v.c_str());
        else if (k == "top_k" || k == "selector_top_k") d->top_k = std::atoi(v.c_str());
        else if (k == "no_rope_mask") { d->no_rope_mask = (uint32_t)std::strtoul(v.c_str(), nullptr, 10); have_no_rope_mask = true; }
        else if (k == "full_attn_mask") { d->full_attn_mask = (uint32_t)std::strtoul(v.c_str(), nullptr, 10); have_full_attn_mask = true; }
        else if (k == "no_rope_layers") cfg_no_rope = v;
        else if (k == "layer_types") cfg_layer_types = v;
        else if (k == "is_causal") d->is_causal = (v == "1" || v == "true");
        else if (k == "vocab" || k == "vocab_size") d->vocab = std::atoi(v.c_str());
        else if (k == "taps") cfg_taps = v;
        else if (k == "tap_ncx_lids") cfg_tap_lids = v;
    };

    // Detect index format: JSON object '{...}' (ncx::json_parse) OR standard DF2P v1 text index ('cfg'/'t'/'end').
    size_t first_nw = 0;
    while (first_nw < idx_txt.size() && std::isspace((unsigned char)idx_txt[first_nw])) ++first_nw;
    if (first_nw < idx_txt.size() && idx_txt[first_nw] == '{') {
        ncx::Json root;
        std::string jerr;
        if (!ncx::json_parse(idx_txt.data() + first_nw, idx_txt.size() - first_nw, root, jerr)) {
            std::fprintf(stderr, "[ncx] dflash2: JSON index parse error: %s\n", jerr.c_str());
            return false;
        }
        const ncx::Json* jc = root.get("cfg");
        if (!jc) jc = root.get("config");
        if (jc && jc->type == ncx::Json::Obj) {
            for (const auto& kv : jc->obj) {
                if (kv.second.type == ncx::Json::Str) apply_cfg_kv(kv.first, kv.second.str);
                else if (kv.second.type == ncx::Json::Num) {
                    char buf[64];
                    std::snprintf(buf, sizeof buf, "%.17g", kv.second.num);
                    apply_cfg_kv(kv.first, buf);
                } else if (kv.second.type == ncx::Json::Bool) {
                    apply_cfg_kv(kv.first, kv.second.b ? "1" : "0");
                }
            }
        }
        const ncx::Json* jt = root.get("tensors");
        if (jt && jt->type == ncx::Json::Arr) {
            for (const auto& e : jt->arr) {
                RawTensor rt;
                if (const ncx::Json* v = e.get("name")) rt.name = v->str;
                if (const ncx::Json* v = e.get("dtype")) rt.dtype = v->str;
                if (const ncx::Json* v = e.get("rows")) rt.rows = (int)v->i64();
                if (const ncx::Json* v = e.get("cols")) rt.cols = (int)v->i64();
                if (const ncx::Json* v = e.get("offset")) rt.off = (uint64_t)v->i64();
                if (const ncx::Json* v = e.get("bytes")) rt.bytes = (uint64_t)v->i64();
                if ((rt.rows == 0 || rt.cols == 0) && e.get("shape") && !e.get("shape")->arr.empty()) {
                    const auto& sh = e.get("shape")->arr;
                    if (sh.size() == 1) { rt.rows = 1; rt.cols = (int)sh[0].i64(); }
                    else {
                        int64_t r = 1;
                        for (size_t k = 0; k + 1 < sh.size(); ++k) r *= sh[k].i64();
                        rt.rows = (int)r;
                        rt.cols = (int)sh.back().i64();
                    }
                }
                if (!rt.name.empty()) {
                    tmap[rt.name] = tensors.size();
                    tensors.push_back(std::move(rt));
                }
            }
        }
    } else {
        std::istringstream iss(idx_txt);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            if (line.rfind("end", 0) == 0) break;
            char a[256], b[64], c[512];
            long long v1 = 0, v2 = 0, v3 = 0, v4 = 0;
            if (std::sscanf(line.c_str(), "cfg %63s %511s", b, c) == 2) {
                apply_cfg_kv(b, c);
            } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
                RawTensor rt;
                rt.name = a; rt.dtype = b;
                rt.rows = (int)v1; rt.cols = (int)v2;
                rt.off = (uint64_t)v3; rt.bytes = (uint64_t)v4;
                tmap[rt.name] = tensors.size();
                tensors.push_back(std::move(rt));
            }
        }
    }

    // Derive masks from string lists if bitmasks were omitted
    if (!have_no_rope_mask && !cfg_no_rope.empty()) {
        for (int idx : ncx_df2::parse_csv_ints(cfg_no_rope)) {
            if (idx >= 0 && idx < 32) d->no_rope_mask |= (1u << idx);
        }
    }
    if (!have_full_attn_mask && !cfg_layer_types.empty()) {
        std::stringstream ss(cfg_layer_types);
        std::string tok;
        int idx = 0;
        while (std::getline(ss, tok, ',')) {
            if (tok == "full_attention" && idx < 32) d->full_attn_mask |= (1u << idx);
            ++idx;
        }
    }

    // Resolve tap Megatron layer IDs (slots 0..n_taps-2 captured on d_normed in mixer_body; last slot = d_final_h)
    std::vector<int> parsed_lids = ncx_df2::parse_csv_ints(cfg_tap_lids);
    std::vector<int> parsed_taps = ncx_df2::parse_csv_ints(cfg_taps);
    if (!parsed_lids.empty()) {
        d->tap_lids = parsed_lids;
    } else if (parsed_taps == std::vector<int>{0, 10, 19, 29, 39}) {
        d->tap_lids = {2, 20, 36, 54, 72};
    } else if (parsed_taps == std::vector<int>{5, 21, 39, 57, 72}) {
        d->tap_lids = {5, 21, 39, 57, 72};
    } else if (!parsed_taps.empty()) {
        d->tap_lids = parsed_taps;
    } else {
        d->tap_lids = {2, 20, 36, 54, 72};
    }
    d->n_taps = (int)d->tap_lids.size();
    for (int s = 0; s + 1 < d->n_taps; ++s) {
        const int lid = d->tap_lids[(size_t)s];
        if (lid >= 0 && lid < 128) d->lid_to_slot[lid] = s;
    }

    // Geometry validation
    d->ring_cap = std::max(64, d->window);
    if (tensors.empty() || d->hidden != H || d->layers < 1 || d->layers > ncx_df2::kMaxLayers ||
        d->head_dim != ncx_df2::kHeadDim || d->heads < 1 || d->kv_heads < 1 || (d->heads % d->kv_heads) != 0 ||
        d->block_size < 2 || d->block_size > ncx_df2::kMaxBlock ||
        d->conv_kernel < 1 || d->conv_kernel > 8 || d->conv_group < 1 || (d->hidden % d->conv_group) != 0 ||
        d->top_k < 1 || d->top_k > ncx_df2::kMaxTopK || d->rank < 32 || (d->rank % 32) != 0 ||
        d->n_taps < 1 || d->n_taps > ncx_df2::kMaxTaps || (d->inter % 512) != 0 || (d->hidden % 512) != 0) {
        std::fprintf(stderr, "[ncx] dflash2: unsupported geometry H=%d L=%d NH=%d NKV=%d HD=%d I=%d B=%d K=%d G=%d topk=%d rank=%d taps=%d\n",
                     d->hidden, d->layers, d->heads, d->kv_heads, d->head_dim, d->inter,
                     d->block_size, d->conv_kernel, d->conv_group, d->top_k, d->rank, d->n_taps);
        return false;
    }

    auto find_t = [&](const std::string& name) -> const RawTensor* {
        auto it = tmap.find(name);
        return (it == tmap.end()) ? nullptr : &tensors[it->second];
    };
    auto is_host_cb = [](const std::string& name) {
        return name == "candidate_selector.predecessor_codebook" ||
               name == "candidate_selector.successor_codebook";
    };

    // Determine Section A (GPU) span and largest tensor staging size
    uint64_t gpu_span = 0;
    uint64_t max_gpu_tbytes = 0;
    int n_q4 = 0, n_f32 = 0;
    for (const auto& rt : tensors) {
        if (is_host_cb(rt.name)) continue;
        if (rt.dtype == "q4_0") {
            if ((rt.rows % 8) != 0 || (rt.cols % 512) != 0 ||
                rt.bytes != (uint64_t)rt.rows * (uint64_t)(rt.cols / 32) * 18ull) {
                std::fprintf(stderr, "[ncx] dflash2: bad q4_0 tensor %s [%d,%d] bytes=%llu\n",
                             rt.name.c_str(), rt.rows, rt.cols, (unsigned long long)rt.bytes);
                return false;
            }
            ++n_q4;
        } else if (rt.dtype == "f32") {
            if (rt.bytes != (uint64_t)rt.rows * (uint64_t)rt.cols * 4ull) {
                std::fprintf(stderr, "[ncx] dflash2: bad f32 tensor %s\n", rt.name.c_str());
                return false;
            }
            ++n_f32;
        } else {
            std::fprintf(stderr, "[ncx] dflash2: unsupported GPU tensor dtype '%s' on %s\n",
                         rt.dtype.c_str(), rt.name.c_str());
            return false;
        }
        gpu_span = std::max(gpu_span, rt.off + rt.bytes);
        max_gpu_tbytes = std::max(max_gpu_tbytes, rt.bytes);
    }

    // Allocate Section A GPU blob and upload + tile all 47 q4_0 matrices
    d->blob_bytes = (size_t)gpu_span;
    d->d_blob = dalloc<uint8_t>(d->blob_bytes, &d->vram_bytes);
    uint8_t* d_tmp = nullptr;
    CK(cudaMalloc(&d_tmp, (size_t)max_gpu_tbytes));
    std::vector<uint8_t> h_stage((size_t)max_gpu_tbytes);
    for (const auto& rt : tensors) {
        if (is_host_cb(rt.name)) continue;
        if (!ncx_df2::read_file_at(fp, data_base + rt.off, h_stage.data(), (size_t)rt.bytes)) {
            CK(cudaFree(d_tmp));
            std::fprintf(stderr, "[ncx] dflash2: read failed for %s\n", rt.name.c_str());
            return false;
        }
        if (rt.dtype == "q4_0") {
            CK(cudaMemcpy(d_tmp, h_stage.data(), (size_t)rt.bytes, cudaMemcpyHostToDevice));
            uint8_t* qs = d->d_blob + rt.off;
            __half* dpl = reinterpret_cast<__half*>(qs + (size_t)rt.rows * (size_t)(rt.cols >> 1));
            const int64_t nblk = (int64_t)rt.rows * (int64_t)(rt.cols >> 5);
            const int grid = (int)((nblk + 255) / 256);
            ncx_df2::df2_q4_tile_kernel<<<grid, 256, 0, st>>>(d_tmp, qs, dpl, rt.cols, nblk);
        } else {
            CK(cudaMemcpy(d->d_blob + rt.off, h_stage.data(), (size_t)rt.bytes, cudaMemcpyHostToDevice));
        }
    }
    CK(cudaStreamSynchronize(st));
    CK(cudaFree(d_tmp));
    h_stage.clear();
    h_stage.shrink_to_fit();

    // Bind typed weight pointers and validate shapes
    auto bind_q4 = [&](const std::string& name, int exp_r, int exp_c, DFlash2::MatQ4& out) -> bool {
        const RawTensor* rt = find_t(name);
        if (!rt || rt->dtype != "q4_0" || rt->rows != exp_r || rt->cols != exp_c) {
            std::fprintf(stderr, "[ncx] dflash2: missing/mismatched q4_0 %s (want %dx%d)\n", name.c_str(), exp_r, exp_c);
            return false;
        }
        out.q = d->d_blob + rt->off;
        out.d = reinterpret_cast<const __half*>(out.q + (size_t)rt->rows * (size_t)(rt->cols >> 1));
        out.rows = rt->rows;
        out.cols = rt->cols;
        return true;
    };
    auto bind_f32 = [&](const std::string& name, int exp_elems, const float*& out) -> bool {
        const RawTensor* rt = find_t(name);
        if (!rt || rt->dtype != "f32" || (int64_t)rt->rows * (int64_t)rt->cols != (int64_t)exp_elems) {
            std::fprintf(stderr, "[ncx] dflash2: missing/mismatched f32 %s (want %d elems)\n", name.c_str(), exp_elems);
            return false;
        }
        out = reinterpret_cast<const float*>(d->d_blob + rt->off);
        return true;
    };

    const int q_dim = d->heads * d->head_dim;
    const int kv_dim = d->kv_heads * d->head_dim;
    const int d_stride = d->dyn_stride();
    bool ok = true;
    ok = ok && bind_q4("fc.weight", d->hidden, d->n_taps * d->hidden, d->fc_w);
    ok = ok && bind_f32("hidden_norm.weight", d->hidden, d->hidden_norm_w);
    ok = ok && bind_f32("norm.weight", d->hidden, d->final_norm_w);
    ok = ok && bind_q4("candidate_selector.hidden_projection.weight", d->rank, d->hidden, d->hp_w);
    for (int l = 0; l < d->layers && ok; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        DFlash2::LayerW& lw = d->lw[l];
        ok = ok && bind_q4(p + "self_attn.q_proj.weight", q_dim, d->hidden, lw.q_proj);
        ok = ok && bind_q4(p + "self_attn.k_proj.weight", kv_dim, d->hidden, lw.k_proj);
        ok = ok && bind_q4(p + "self_attn.v_proj.weight", kv_dim, d->hidden, lw.v_proj);
        ok = ok && bind_q4(p + "self_attn.o_proj.weight", d->hidden, q_dim, lw.o_proj);
        ok = ok && bind_q4(p + "mlp.gate_proj.weight", d->inter, d->hidden, lw.gate_proj);
        ok = ok && bind_q4(p + "mlp.up_proj.weight", d->inter, d->hidden, lw.up_proj);
        ok = ok && bind_q4(p + "mlp.down_proj.weight", d->hidden, d->inter, lw.down_proj);
        ok = ok && bind_q4(p + "attention_conv.kernel_projection.weight", d_stride, d->hidden, lw.attn_conv_kp);
        ok = ok && bind_q4(p + "mlp_conv.kernel_projection.weight", d_stride, d->hidden, lw.mlp_conv_kp);
        ok = ok && bind_f32(p + "input_layernorm.weight", d->hidden, lw.input_ln);
        ok = ok && bind_f32(p + "post_attention_layernorm.weight", d->hidden, lw.post_attn_ln);
        ok = ok && bind_f32(p + "self_attn.q_norm.weight", d->head_dim, lw.q_norm);
        ok = ok && bind_f32(p + "self_attn.k_norm.weight", d->head_dim, lw.k_norm);
        ok = ok && bind_f32(p + "attention_conv.base_kernel", 2 * d->conv_kernel * d->hidden, lw.attn_conv_base);
        ok = ok && bind_f32(p + "mlp_conv.base_kernel", 2 * d->conv_kernel * d->hidden, lw.mlp_conv_base);
    }
    if (!ok) return false;

    // Mask embedding: either loaded from DF2P mask_embedding tensor or pre-decoded once from trunk embed_t
    if (d->has_mask_emb) {
        const float* mp = nullptr;
        if (!bind_f32("mask_embedding", d->hidden, mp)) return false;
        d->d_mask_emb = const_cast<float*>(mp);
        d->mask_emb_owned = false;
    } else {
        d->d_mask_emb = dalloc<float>((size_t)d->hidden, &d->vram_bytes);
        d->mask_emb_owned = true;
        if (d->mask_token < 0 || d->mask_token >= VOCAB) {
            std::fprintf(stderr, "[ncx] dflash2: invalid mask_token=%d\n", d->mask_token);
            return false;
        }
        if (emb_inflight && ev_emb_done) { CK(cudaEventSynchronize(ev_emb_done)); emb_inflight = false; }
        std::memcpy(h_emb_raw, emb_host.data() + (size_t)d->mask_token * emb_row_bytes, emb_row_bytes);
        CK(cudaMemcpyAsync(d_emb_raw, h_emb_raw, emb_row_bytes, cudaMemcpyHostToDevice, st));
        ncx::launch_decode_bf16(embed_t->code, d_emb_raw, 1, H, embed_t->fwht, d_e8p, d_emb, st);
        ncx_df2::df2_bf16_to_f32_kernel<<<(H + 255) / 256, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(d_emb), d->d_mask_emb, H);
        CK(cudaStreamSynchronize(st));
    }

    // Section B: Host-mmap CandidateSelector codebooks (256 MiB host RAM, 0 MiB VRAM!)
    const RawTensor* pred_t = find_t("candidate_selector.predecessor_codebook");
    const RawTensor* succ_t = find_t("candidate_selector.successor_codebook");
    if (!pred_t || !succ_t || pred_t->dtype != succ_t->dtype ||
        (pred_t->dtype != "bf16" && pred_t->dtype != "q4_0") ||
        pred_t->rows != d->vocab || succ_t->rows != d->vocab ||
        pred_t->cols != d->rank || succ_t->cols != d->rank) {
        std::fprintf(stderr, "[ncx] dflash2: invalid or missing selector codebooks\n");
        return false;
    }
    d->cb_is_q4 = (pred_t->dtype == "q4_0");
    const uint64_t pred_foff = data_base + pred_t->off;
    const uint64_t succ_foff = data_base + succ_t->off;
    const uint64_t cb_lo = std::min(pred_foff, succ_foff);
    const uint64_t cb_hi = std::max(pred_foff + pred_t->bytes, succ_foff + succ_t->bytes);
    bool mmap_ok = false;
#if !defined(_WIN32)
    {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            const long pg = sysconf(_SC_PAGESIZE);
            const uint64_t page = (pg > 0) ? (uint64_t)pg : 4096ull;
            const uint64_t map_off = cb_lo & ~(page - 1ull);
            const size_t map_len = (size_t)(cb_hi - map_off);
            void* m = mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, (off_t)map_off);
            if (m != MAP_FAILED) {
                (void)madvise(m, map_len, MADV_RANDOM);
                d->cb_fd = fd;
                d->cb_mmap = m;
                d->cb_mmap_len = map_len;
                d->pred_cb = static_cast<const uint8_t*>(m) + (size_t)(pred_foff - map_off);
                d->succ_cb = static_cast<const uint8_t*>(m) + (size_t)(succ_foff - map_off);
                d->host_bytes += map_len;
                mmap_ok = true;
            } else {
                ::close(fd);
            }
        }
    }
#endif
    if (!mmap_ok) {
        const size_t span = (size_t)(cb_hi - cb_lo);
        d->cb_fallback.resize(span);
        if (!ncx_df2::read_file_at(fp, cb_lo, d->cb_fallback.data(), span)) {
            std::fprintf(stderr, "[ncx] dflash2: codebook pread fallback failed\n");
            return false;
        }
        d->pred_cb = d->cb_fallback.data() + (size_t)(pred_foff - cb_lo);
        d->succ_cb = d->cb_fallback.data() + (size_t)(succ_foff - cb_lo);
        d->host_bytes += span;
    }

    // 32K raw MXFP4 draft head from trunk pack Section 2 (51.00 MiB VRAM, NO BF16 expansion!)
    {
        const ncx::Json* lay = pack.manifest.get("section2_layout");
        const ncx::Json* ji = lay ? lay->get("draft32k_ids_i32") : nullptr;
        const ncx::Json* js = lay ? lay->get("draft32k_mxfp4_slab") : nullptr;
        if (!ji || !js) {
            std::fprintf(stderr, "[ncx] dflash2: trunk pack Section 2 has no draft32k_ids_i32 / draft32k_mxfp4_slab\n");
            return false;
        }
        const uint64_t oi = pack.sec_off[2] + (uint64_t)ji->get("offset")->i64();
        const uint64_t bi = (uint64_t)ji->get("bytes")->i64();
        const uint64_t os = pack.sec_off[2] + (uint64_t)js->get("offset")->i64();
        const uint64_t bs = (uint64_t)js->get("bytes")->i64();
        const int v32 = (int)(bi / 4ull);
        const uint64_t exp_bs = (uint64_t)v32 * (uint64_t)(H / 2 + H / 32);
        if (v32 <= 0 || (v32 % 8) != 0 || v32 > 65536 || bs != exp_bs) {
            std::fprintf(stderr, "[ncx] dflash2: bad draft32k slab v32=%d bytes=%llu (want %llu)\n",
                         v32, (unsigned long long)bs, (unsigned long long)exp_bs);
            return false;
        }
        d->head_v32 = v32;
        d->ids32k.resize((size_t)v32);
        if (!pack.pread_all(d->ids32k.data(), oi, bi)) {
            std::fprintf(stderr, "[ncx] dflash2: failed reading draft32k_ids_i32\n");
            return false;
        }
        std::vector<uint8_t> hb((size_t)bs);
        if (!pack.pread_all(hb.data(), os, bs)) {
            std::fprintf(stderr, "[ncx] dflash2: failed reading draft32k_mxfp4_slab\n");
            return false;
        }
        d->d_head_mx = dalloc<uint8_t>((size_t)bs, &d->vram_bytes);
        CK(cudaMemcpy(d->d_head_mx, hb.data(), (size_t)bs, cudaMemcpyHostToDevice));
    }

    // 5-layer symmetric per-head Q8 KV ring (41.25 MiB) + tags + RoPE inv_freq
    for (int l = 0; l < d->layers; ++l) {
        const size_t q_elems = (size_t)d->kv_heads * (size_t)d->ring_cap * (size_t)d->head_dim;
        const size_t s_elems = (size_t)d->kv_heads * (size_t)d->ring_cap;
        d->kring_q[l] = dalloc<int8_t>(q_elems, &d->vram_bytes);
        d->kring_s[l] = dalloc<float>(s_elems, &d->vram_bytes);
        d->vring_q[l] = dalloc<int8_t>(q_elems, &d->vram_bytes);
        d->vring_s[l] = dalloc<float>(s_elems, &d->vram_bytes);
    }
    d->d_ring_tag = dalloc<int64_t>((size_t)d->ring_cap, &d->vram_bytes);
    CK(cudaMemset(d->d_ring_tag, 0xff, (size_t)d->ring_cap * sizeof(int64_t)));
    d->d_rope_inv = dalloc<double>(64, &d->vram_bytes);
    ncx_df2::df2_rope_inv_kernel<<<1, 64, 0, st>>>(d->rope_theta, d->d_rope_inv);

    // GPU tap staging buffer [n_taps, 16, H] bf16 (0.47 MiB)
    d->d_tap_gpu = dalloc<uint16_t>((size_t)d->n_taps * (size_t)ncx_df2::kMaxBlock * (size_t)d->hidden, &d->vram_bytes);

    // Persistent scratch buffers
    const size_t B = (size_t)d->block_size;
    const size_t max_k = (size_t)std::max({d->n_taps * d->hidden, d->inter, q_dim});
    d->d_h    = dalloc<float>(B * (size_t)d->hidden, &d->vram_bytes);
    d->d_xn   = dalloc<float>(B * (size_t)d->hidden, &d->vram_bytes);
    d->d_dyn  = dalloc<float>(B * (size_t)d_stride, &d->vram_bytes);
    d->d_xq   = dalloc<int8_t>(B * max_k, &d->vram_bytes);
    d->d_xd   = dalloc<float>(B * (max_k >> 5), &d->vram_bytes);
    d->d_xsum = dalloc<int32_t>(B * (max_k >> 5), &d->vram_bytes);

    // Aliased working slab d_work (4 mutually exclusive phases, 256-byte aligned sub-buffers)
    auto align256 = [](size_t x) { return (x + 255ull) & ~255ull; };
    const size_t sz_q    = align256(B * (size_t)q_dim * sizeof(float));
    const size_t sz_k    = align256(B * (size_t)kv_dim * sizeof(float));
    const size_t sz_v    = align256(B * (size_t)kv_dim * sizeof(float));
    const size_t sz_qn   = align256(B * (size_t)q_dim * sizeof(float));
    const size_t sz_kblk = align256(B * (size_t)kv_dim * sizeof(float));
    const size_t sz_part = align256((size_t)ncx_df2::kAttnMaxChunks * B * (size_t)d->heads * 130ull * sizeof(float));
    const size_t phase_attn = sz_q + sz_k + sz_v + sz_qn + sz_kblk + sz_part;

    const size_t sz_gate = align256(B * (size_t)d->inter * sizeof(float));
    const size_t sz_up   = align256(B * (size_t)d->inter * sizeof(float));
    const size_t phase_mlp = sz_gate + sz_up;

    const size_t max_drafts = (size_t)(d->block_size - 1);
    const size_t sz_logits   = align256(max_drafts * (size_t)d->head_v32 * sizeof(float));
    const size_t sz_top_cval = align256(max_drafts * (size_t)ncx_df2::kTopPartBlocks * (size_t)d->top_k * sizeof(float));
    const size_t sz_top_cidx = align256(max_drafts * (size_t)ncx_df2::kTopPartBlocks * (size_t)d->top_k * sizeof(int32_t));
    const size_t sz_cand_val = align256(max_drafts * (size_t)d->top_k * sizeof(float));
    const size_t sz_cand_idx = align256(max_drafts * (size_t)d->top_k * sizeof(int32_t));
    const size_t sz_hp       = align256(max_drafts * (size_t)d->rank * sizeof(float));
    const size_t phase_head = sz_logits + sz_top_cval + sz_top_cidx + sz_cand_val + sz_cand_idx + sz_hp;

    const size_t sz_fc_out = align256((size_t)ncx_df2::kMaxBlock * (size_t)d->hidden * sizeof(float));
    const size_t sz_kc     = align256((size_t)ncx_df2::kMaxBlock * (size_t)kv_dim * sizeof(float));
    const size_t sz_vc     = align256((size_t)ncx_df2::kMaxBlock * (size_t)kv_dim * sizeof(float));
    const size_t phase_ingest = sz_fc_out + sz_kc + sz_vc;

    d->work_bytes = std::max({phase_attn, phase_mlp, phase_head, phase_ingest});
    d->d_work = dalloc<uint8_t>(d->work_bytes, &d->vram_bytes);

    // Bind phase pointers
    uint8_t* p = d->d_work;
    d->w_q    = reinterpret_cast<float*>(p); p += sz_q;
    d->w_k    = reinterpret_cast<float*>(p); p += sz_k;
    d->w_v    = reinterpret_cast<float*>(p); p += sz_v;
    d->w_qn   = reinterpret_cast<float*>(p); p += sz_qn;
    d->w_kblk = reinterpret_cast<float*>(p); p += sz_kblk;
    d->w_part = reinterpret_cast<float*>(p);
    d->w_o    = d->w_q;

    p = d->d_work;
    d->w_gate = reinterpret_cast<float*>(p); p += sz_gate;
    d->w_up   = reinterpret_cast<float*>(p);
    d->w_mlp  = d->w_gate;

    p = d->d_work;
    d->w_logits   = reinterpret_cast<float*>(p); p += sz_logits;
    d->w_top_cval = reinterpret_cast<float*>(p); p += sz_top_cval;
    d->w_top_cidx = reinterpret_cast<int32_t*>(p); p += sz_top_cidx;
    d->w_cand_val = reinterpret_cast<float*>(p); p += sz_cand_val;
    d->w_cand_idx = reinterpret_cast<int32_t*>(p); p += sz_cand_idx;
    d->w_hp       = reinterpret_cast<float*>(p);

    p = d->d_work;
    d->w_fc_out = reinterpret_cast<float*>(p); p += sz_fc_out;
    d->w_kc     = reinterpret_cast<float*>(p); p += sz_kc;
    d->w_vc     = reinterpret_cast<float*>(p);

    // Pinned host D2H readout buffers (~9 KiB)
    CK(cudaMallocHost(&d->h_cand_idx, max_drafts * (size_t)d->top_k * sizeof(int32_t)));
    CK(cudaMallocHost(&d->h_cand_val, max_drafts * (size_t)d->top_k * sizeof(float)));
    CK(cudaMallocHost(&d->h_hp, max_drafts * (size_t)d->rank * sizeof(float)));

    // Ensure verify argmax buffers exist
    if (!d_amax_id) { d_amax_id = dalloc<int32_t>(64); d_amax_val = dalloc<float>(64); }
    CK(cudaStreamSynchronize(st));

    df2 = d.release();
    df2_loaded = true;
    std::fprintf(stderr,
                 "[ncx] DFlash-2 loaded in %.2fs: %d q4_0 + %d f32 (%.2f MiB), MXFP4 %dK head (%.2f MiB), "
                 "Q8 KV ring %dx%d (%.2f MiB), scratch %.2f MiB -> TOTAL VRAM %.2f MiB | host %s codebooks %.1f MiB (%s, AVX2=%s)\n",
                 now_s() - t0, n_q4, n_f32, df2->blob_bytes / 1048576.0,
                 df2->head_v32 / 1024, (double)df2->head_v32 * (H / 2 + H / 32) / 1048576.0,
                 df2->layers, df2->ring_cap,
                 (double)df2->layers * 2.0 * (double)df2->kv_heads * (double)df2->ring_cap * 132.0 / 1048576.0,
                 (df2->vram_bytes - df2->blob_bytes - (size_t)df2->head_v32 * (H / 2 + H / 32) -
                  (size_t)df2->layers * 2u * (size_t)df2->kv_heads * (size_t)df2->ring_cap * 132u) / 1048576.0,
                 df2->vram_bytes / 1048576.0,
                 mmap_ok ? "mmap" : "ram",
                 df2->host_bytes / 1048576.0,
                 df2->cb_is_q4 ? "q4_0" : "bf16",
                 ncx_df2::h_cpu_has_avx2_fma() ? "on" : "off");
    return true;
}

// ------------------------------------------------------------------------------------------------
// Engine::df2_capture_tap_by_lid & Engine::df2_capture_tap_slot
// ------------------------------------------------------------------------------------------------
void Engine::df2_capture_tap_slot(int slot, const bf16* src, int T, cudaStream_t stream) {
    if (!df2_loaded || !df2 || !src || T <= 0) return;
    if (slot == -1) slot = df2->n_taps - 1;
    if (slot < 0 || slot >= df2->n_taps) return;
    if (T <= 8) {
        // Decode / verify path: direct D2D into slot-major d_tap_gpu[slot][0..T-1] (CUDA-graph safe!)
        CK(cudaMemcpyAsync(df2->d_tap_gpu + (size_t)slot * (size_t)ncx_df2::kMaxBlock * (size_t)df2->hidden,
                           src, (size_t)T * (size_t)df2->hidden * sizeof(uint16_t),
                           cudaMemcpyDeviceToDevice, stream));
        df2->last_cap_on_gpu = true;
        df2->last_cap_T = T;
        df2->last_cap_skip = 0;
        df2->last_cap_keep = T;
    } else {
        // Prefill chunk path: copy tail min(T, ring_cap) rows into pinned host staging
        const int keep = std::min(T, df2->ring_cap);
        const int skip = T - keep;
        if (!df2->ensure_host_tap_slot(slot, keep, stream)) {
            std::fprintf(stderr, "[ncx] dflash2: host tap staging alloc failed (%d rows)\n", keep);
            return;
        }
        CK(cudaMemcpyAsync(df2->h_tap_slot[slot],
                           reinterpret_cast<const uint16_t*>(src) + (size_t)skip * (size_t)df2->hidden,
                           (size_t)keep * (size_t)df2->hidden * sizeof(uint16_t),
                           cudaMemcpyDeviceToHost, stream));
        df2->last_cap_on_gpu = false;
        df2->last_cap_T = T;
        df2->last_cap_skip = skip;
        df2->last_cap_keep = keep;
    }
}

void Engine::df2_capture_tap_by_lid(int lid, const bf16* src_normed, int T, cudaStream_t stream) {
    if (!df2_loaded || !df2 || lid < 0 || lid >= 128) return;
    const int slot = df2->lid_to_slot[lid];
    if (slot < 0) return;
    df2_capture_tap_slot(slot, src_normed, T, stream);
}

// ------------------------------------------------------------------------------------------------
// Engine::df2_ingest_gpu & Engine::df2_ingest_host_tail
// ------------------------------------------------------------------------------------------------
void Engine::df2_ingest_gpu(int pos0, int n_rows) {
    if (!df2_loaded || !df2 || n_rows <= 0) return;
    if (!df2->last_cap_on_gpu || n_rows > 8) {
        df2_ingest_host_tail(pos0, n_rows);
        return;
    }
    const double t0 = now_s();
    df2->ingest_gpu_batch(pos0, n_rows, st);
    df2->t_ingest += now_s() - t0;
}

void Engine::df2_ingest_host_tail(int pos0, int n_rows) {
    if (!df2_loaded || !df2 || n_rows <= 0) return;
    if (df2->last_cap_on_gpu && n_rows <= 8) {
        df2_ingest_gpu(pos0, n_rows);
        return;
    }
    const double t0 = now_s();
    // Ensure all async D2H tap copies from the prefill forward() have landed in pinned host staging
    CK(cudaStreamSynchronize(st));
    const int keep = std::min(n_rows, df2->ring_cap);
    const int r_begin = std::max(df2->last_cap_skip, n_rows - keep);
    const int r_end = std::min(n_rows, df2->last_cap_skip + df2->last_cap_keep);
    for (int r = r_begin; r < r_end; r += ncx_df2::kMaxBlock) {
        const int mb = std::min(ncx_df2::kMaxBlock, r_end - r);
        const int h_off = r - df2->last_cap_skip;
        for (int s = 0; s < df2->n_taps; ++s) {
            if (!df2->h_tap_slot[s]) continue;
            CK(cudaMemcpyAsync(df2->d_tap_gpu + (size_t)s * (size_t)ncx_df2::kMaxBlock * (size_t)df2->hidden,
                               df2->h_tap_slot[s] + (size_t)h_off * (size_t)df2->hidden,
                               (size_t)mb * (size_t)df2->hidden * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, st));
        }
        df2->ingest_gpu_batch(pos0 + r, mb, st);
    }
    df2->ctx_pos = pos0 + n_rows;
    df2->t_ingest += now_s() - t0;
}

// ------------------------------------------------------------------------------------------------
// Engine::df2_reset
// ------------------------------------------------------------------------------------------------
void Engine::df2_reset() {
    if (!df2_loaded || !df2) return;
    df2->ctx_pos = 0;
    ++df2->epoch;
    if (df2->epoch <= 0) {
        df2->epoch = 1;
        CK(cudaMemsetAsync(df2->d_ring_tag, 0xff, (size_t)df2->ring_cap * sizeof(int64_t), st));
    }
}

// ------------------------------------------------------------------------------------------------
// Engine::df2_draft - 5-layer DFlash-2 forward + direct MXFP4 32K head + host AVX2 CandidateSelector
// ------------------------------------------------------------------------------------------------
void Engine::df2_draft(int anchor_pos, int anchor_tok, int want_drafts,
                       std::vector<int>& chain, std::vector<float>& probs) {
    chain.clear();
    probs.clear();
    if (!df2_loaded || !df2) return;

    const double t0 = now_s();
    DFlash2& d = *df2;
    const int B = d.block_size;
    const int M_sel = std::max(1, std::min(want_drafts, B - 1));
    const int M_last = std::min(B, M_sel + 1);  // rows 0..M_sel (row 0 needed for causal finish conv!)
    const int gqa = d.heads / d.kv_heads;
    const int d_stride = d.dyn_stride();
    const int safe_anchor = (anchor_tok >= 0 && anchor_tok < VOCAB) ? anchor_tok : 0;

    // 1. Decode ONLY the single anchor token embedding (rows 1..B-1 reuse cached d_mask_emb)
    if (emb_inflight && ev_emb_done) { CK(cudaEventSynchronize(ev_emb_done)); emb_inflight = false; }
    std::memcpy(h_emb_raw, emb_host.data() + (size_t)safe_anchor * emb_row_bytes, emb_row_bytes);
    CK(cudaMemcpyAsync(d_emb_raw, h_emb_raw, emb_row_bytes, cudaMemcpyHostToDevice, st));
    if (ev_emb_done) { CK(cudaEventRecord(ev_emb_done, st)); emb_inflight = true; }
    ncx::launch_decode_bf16(embed_t->code, d_emb_raw, 1, H, embed_t->fwht, d_e8p, d_emb, st);

    // Initialize d_h[0..B-1], fuse layer 0 input_layernorm -> d_xn + (d_xq, d_xd, d_xsum)
    ncx_df2::df2_init_block_rms_quant_kernel<<<B, 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(d_emb), d.d_mask_emb, d.lw[0].input_ln,
        d.d_h, d.d_xn, d.d_xq, d.d_xd, d.d_xsum, d.hidden, d.eps);

    // 2. Run 5 DFlash-2 transformer layers (layer 4 prefix optimization: M_last <= 8 uses C=8, R=8!)
    for (int l = 0; l < d.layers; ++l) {
        const DFlash2::LayerW& lw = d.lw[l];
        const bool is_last = (l == d.layers - 1);
        const int M_q = is_last ? M_last : B;
        const int M_kv = (is_last && d.is_causal) ? M_q : B;
        const int M_prep = std::max(M_q, M_kv);
        const int apply_rope = (((d.no_rope_mask >> l) & 1u) == 0u) ? 1 : 0;
        const int is_full = (((d.full_attn_mask >> l) & 1u) != 0u) ? 1 : 0;

        // 2a. Attention dynamic conv prepare
        {
            float* dyn_out[1] = {d.d_dyn};
            d.launch_gemm4(&lw.attn_conv_kp, dyn_out, 1, M_prep, d.d_xq, d.d_xd, d.d_xsum, st);
            const dim3 gc((unsigned)((d.hidden + 255) / 256), (unsigned)M_prep);
            ncx_df2::df2_conv_prepare_quant_kernel<<<gc, 256, 0, st>>>(
                d.d_xn, d.d_dyn, d_stride, lw.attn_conv_base,
                d.hidden, d.conv_kernel, d.conv_group, d.d_xq, d.d_xd, d.d_xsum);
        }

        // 2b. Q, K, V projections
        if (M_q == M_kv) {
            const DFlash2::MatQ4 qkv_m[3] = {lw.q_proj, lw.k_proj, lw.v_proj};
            float* qkv_o[3] = {d.w_q, d.w_k, d.w_v};
            d.launch_gemm4(qkv_m, qkv_o, 3, M_prep, d.d_xq, d.d_xd, d.d_xsum, st);
        } else {
            // Layer 4 non-causal prefix: full B rows for K/V (bidirectional keys), prefix M_q <= 8 for Q!
            const DFlash2::MatQ4 kv_m[2] = {lw.k_proj, lw.v_proj};
            float* kv_o[2] = {d.w_k, d.w_v};
            d.launch_gemm4(kv_m, kv_o, 2, M_kv, d.d_xq, d.d_xd, d.d_xsum, st);
            float* q_o[1] = {d.w_q};
            d.launch_gemm4(&lw.q_proj, q_o, 1, M_q, d.d_xq, d.d_xd, d.d_xsum, st);
        }

        // 2c. Per-head Q/K RMSNorm + optional NeoX RoPE
        ncx_df2::df2_norm_rope_head_kernel<<<dim3((unsigned)M_q, (unsigned)d.heads), 128, 0, st>>>(
            d.w_q, lw.q_norm, d.d_rope_inv, anchor_pos, apply_rope, d.w_qn, d.heads, d.eps);
        ncx_df2::df2_norm_rope_head_kernel<<<dim3((unsigned)M_kv, (unsigned)d.kv_heads), 128, 0, st>>>(
            d.w_k, lw.k_norm, d.d_rope_inv, anchor_pos, apply_rope, d.w_kblk, d.kv_heads, d.eps);

        // 2d. Split-K Flash Attention over Q8 KV ring + block KV -> fused quantization for o_proj
        {
            const int ctx_hi = std::max(0, std::min(anchor_pos, d.ctx_pos));
            const int ring_lo = std::max(0, ctx_hi - d.ring_cap);
            const int win_lo = is_full ? 0 : std::max(0, anchor_pos - (d.window - 1));
            const int lo = std::max(ring_lo, win_lo);
            const int nctx = std::max(0, ctx_hi - lo);
            const int nkeys = nctx + M_kv;
            int chunk_size = ((nkeys + ncx_df2::kAttnMaxChunks - 1) / ncx_df2::kAttnMaxChunks + 31) & ~31;
            if (chunk_size < 32) chunk_size = 32;
            const int nchunks = std::max(1, std::min(ncx_df2::kAttnMaxChunks, (nkeys + chunk_size - 1) / chunk_size));
            const int n_qtiles = (M_q * gqa + 31) / 32;

            ncx_df2::df2_attn_splitk_q8_kernel<<<dim3((unsigned)(d.kv_heads * n_qtiles), (unsigned)nchunks), 128, 0, st>>>(
                d.w_qn, d.kring_q[l], d.kring_s[l], d.vring_q[l], d.vring_s[l],
                d.w_kblk, d.w_v, d.d_ring_tag, d.epoch,
                anchor_pos, lo, nctx, M_q, M_kv, d.ring_cap, d.window, is_full, d.is_causal ? 1 : 0,
                d.heads, d.kv_heads, gqa, n_qtiles, chunk_size, d.w_part);
            ncx_df2::df2_attn_merge_quant_kernel<<<M_q * d.heads, 128, 0, st>>>(
                d.w_part, nchunks, M_q, d.heads, d.d_xq, d.d_xd, d.d_xsum);
        }

        // 2e. Output projection + attention conv finish + residual + post_attention_layernorm + quant
        {
            float* o_out[1] = {d.w_o};
            d.launch_gemm4(&lw.o_proj, o_out, 1, M_q, d.d_xq, d.d_xd, d.d_xsum, st);
            ncx_df2::df2_conv_finish_residual_rms_quant_kernel<<<M_q, 256, 0, st>>>(
                d.w_o, d.d_dyn + (size_t)(d_stride >> 1), d_stride,
                lw.attn_conv_base + (size_t)d.conv_kernel * (size_t)d.hidden,
                d.d_h, lw.post_attn_ln, d.d_xn,
                d.hidden, d.conv_kernel, d.conv_group, d.eps, d.d_xq, d.d_xd, d.d_xsum);
        }

        // 2f. MLP dynamic conv prepare + SwiGLU MLP + finish + residual + next norm + quant (M_q rows!)
        {
            float* dyn_out[1] = {d.d_dyn};
            d.launch_gemm4(&lw.mlp_conv_kp, dyn_out, 1, M_q, d.d_xq, d.d_xd, d.d_xsum, st);
            const dim3 gc((unsigned)((d.hidden + 255) / 256), (unsigned)M_q);
            ncx_df2::df2_conv_prepare_quant_kernel<<<gc, 256, 0, st>>>(
                d.d_xn, d.d_dyn, d_stride, lw.mlp_conv_base,
                d.hidden, d.conv_kernel, d.conv_group, d.d_xq, d.d_xd, d.d_xsum);

            const DFlash2::MatQ4 gu_m[2] = {lw.gate_proj, lw.up_proj};
            float* gu_o[2] = {d.w_gate, d.w_up};
            d.launch_gemm4(gu_m, gu_o, 2, M_q, d.d_xq, d.d_xd, d.d_xsum, st);

            const dim3 gs((unsigned)((d.inter + 255) / 256), (unsigned)M_q);
            ncx_df2::df2_silu_mul_quant_kernel<<<gs, 256, 0, st>>>(
                d.w_gate, d.w_up, d.inter, d.d_xq, d.d_xd, d.d_xsum);

            float* m_out[1] = {d.w_mlp};
            d.launch_gemm4(&lw.down_proj, m_out, 1, M_q, d.d_xq, d.d_xd, d.d_xsum, st);

            const float* next_gamma = (l + 1 < d.layers) ? d.lw[l + 1].input_ln : d.final_norm_w;
            ncx_df2::df2_conv_finish_residual_rms_quant_kernel<<<M_q, 256, 0, st>>>(
                d.w_mlp, d.d_dyn + (size_t)(d_stride >> 1), d_stride,
                lw.mlp_conv_base + (size_t)d.conv_kernel * (size_t)d.hidden,
                d.d_h, next_gamma, (l + 1 < d.layers) ? d.d_xn : nullptr,
                d.hidden, d.conv_kernel, d.conv_group, d.eps, d.d_xq, d.d_xd, d.d_xsum);
        }
    }

    // 3. Direct dp4a MXFP4 32K head + 2-stage top-32 + selector hidden_projection on rows 1..M_sel
    // (Layer L-1 already quantized rows 0..M_sel into d_xq/d_xd/d_xsum; rows 1..M_sel start at +H / +(H/32)!)
    const int8_t* xq_sel = d.d_xq + (size_t)d.hidden;
    const float* xd_sel = d.d_xd + (size_t)(d.hidden >> 5);
    const int32_t* xsum_sel = d.d_xsum + (size_t)(d.hidden >> 5);

    const int head_grid = (d.head_v32 + 7) / 8;
    if (M_sel <= 8) {
        ncx_df2::df2_head_mxfp4_kernel<8><<<head_grid, 256, 0, st>>>(
            d.d_head_mx, xq_sel, xd_sel, d.head_v32, d.hidden, M_sel, d.w_logits);
    } else {
        ncx_df2::df2_head_mxfp4_kernel<16><<<head_grid, 256, 0, st>>>(
            d.d_head_mx, xq_sel, xd_sel, d.head_v32, d.hidden, M_sel, d.w_logits);
    }

    ncx_df2::df2_topk32_part_kernel<<<dim3((unsigned)M_sel, (unsigned)ncx_df2::kTopPartBlocks), 256, 0, st>>>(
        d.w_logits, d.head_v32, d.top_k, d.w_top_cval, d.w_top_cidx);
    ncx_df2::df2_topk32_merge_kernel<<<M_sel, 256, 0, st>>>(
        d.w_top_cval, d.w_top_cidx, d.top_k, d.w_cand_val, d.w_cand_idx);

    {
        float* hp_out[1] = {d.w_hp};
        d.launch_gemm4(&d.hp_w, hp_out, 1, M_sel, xq_sel, xd_sel, xsum_sel, st);
    }

    // ~9 KiB D2H readout for CandidateSelector walk on host
    CK(cudaMemcpyAsync(d.h_cand_idx, d.w_cand_idx, (size_t)M_sel * (size_t)d.top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(d.h_cand_val, d.w_cand_val, (size_t)M_sel * (size_t)d.top_k * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(d.h_hp, d.w_hp, (size_t)M_sel * (size_t)d.rank * sizeof(float), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));

    // 4. Host AVX2/FMA CandidateSelector walk over host-mmap'd codebooks
    int32_t cand_tok[ncx_df2::kMaxBlock * ncx_df2::kMaxTopK];
    for (int i = 0; i < M_sel * d.top_k; ++i) {
        const int idx32 = d.h_cand_idx[i];
        cand_tok[i] = (idx32 >= 0 && idx32 < d.head_v32) ? d.ids32k[(size_t)idx32] : 0;
    }
    if (d.cb_is_q4) {
        ncx_df2::h_selector_walk_q4(d.pred_cb, d.succ_cb, d.h_hp, d.h_cand_val, cand_tok,
                                    d.rank, d.top_k, M_sel, d.vocab, safe_anchor, chain, probs);
    } else {
        ncx_df2::h_selector_walk_bf16(reinterpret_cast<const uint16_t*>(d.pred_cb),
                                      reinterpret_cast<const uint16_t*>(d.succ_cb),
                                      d.h_hp, d.h_cand_val, cand_tok,
                                      d.rank, d.top_k, M_sel, d.vocab, safe_anchor, chain, probs);
    }

    ++d.cycles;
    d.drafted += (uint64_t)chain.size();
    d.t_draft += now_s() - t0;
}
