// ncx_hip_idx_r2.cuh - the DSA indexer's scores for a prompt chunk on RDNA2 (gfx103x: packed FP16 dot products, no matrix cores).
// One wave32 per 32 keys, lane = key; the layout follows the one-wave kernel of upstream PR #10118 (WhatIsMyOldUserName).
// NCX_IDX_R2=1 turns it on (prompt chunks of more than 8 rows, 4 index heads of 128 dims, gfx103x); everything else keeps its path.
#pragma once
#if defined(STRATA_USE_HIP)

namespace ncx {
namespace idxr2 {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
#define NCX_IDX_R2_DEV 1
#else
#define NCX_IDX_R2_DEV 0
#endif

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float dot2(uint32_t a, h2 b, float c) {
#if NCX_IDX_R2_DEV
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), b, c, false);
#else
    (void) a; (void) b; return c;
#endif
}
inline bool device_ok(int d) {   // gfx103x
    hipDeviceProp_t p{};
    return hipGetDeviceProperties(&p, d) == hipSuccess && std::strncmp(p.gcnArchName, "gfx103", 6) == 0;
}

// The DSA indexer's scores for a prompt chunk on RDNA2: score[t][j] = sum_h w[t][h] * relu(q[t][h] . k[j]), 4 heads of 128 dims.
// The portable kernel (k_dsa_indexer_scores_vec) reads the whole key cache once per query, so a deep prompt is bound by memory traffic
// (upstream #11642). Here a wave takes 32 keys (lane = key) and keeps them in registers as FP16 pairs for a run of queries; a query's
// four heads come in as scalar operands of v_dot2_f32_f16 (16 dwords a scalar load), so there is no LDS and no barrier at all.
// The same job as the LDS-tile scorers (k_dsa_indexer_scores_fdot2_r2 in unixyo's research branch, #11490, 64x64; k_dsa_idx_scores_fdot2_r2 in #11928, 32x64),
// laid out differently: no key or query is staged in LDS.
// Numerics: bf16 -> FP16 is exact after the per-query / per-key power-of-two scaling (8-bit mantissas), the sums are FP32 in another order
// than the portable kernel's: scores agree to rounding, so a key at the edge of the top-2048 can differ.
constexpr int IH = 4, IDIM = 128, IRB = 64;   // queries a wave runs over its 32 keys
typedef uint32_t u16x __attribute__((ext_vector_type(16)));

// q_idx [T][4][128] bf16 -> qx [T][64 dim pairs][4 heads] FP16 pairs, times 2^(14 - e); qw [T][4] = w * w_scale * 2^(e - 14)
__global__ void __launch_bounds__(128) k_idx_r2_q(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ w, uint32_t* __restrict__ qx,
                                                  float* __restrict__ qw, float w_scale) {
    const int t = threadIdx.x;
    const size_t row = blockIdx.x;
    q += row * IH * IDIM;
    float v[IH];
    __shared__ float sm[4];
    float m = 0.0f;
#pragma unroll
    for (int h = 0; h < IH; ++h) { v[h] = __bfloat162float(q[h * IDIM + t]); m = fmaxf(m, fabsf(v[h])); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((t & 31) == 0) sm[t >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) m = fmaxf(m, sm[i]);
    int e = 0;
    if (m > 0.0f) frexpf(m, &e);
    const float up = ldexpf(1.0f, 14 - e);
    _Float16* o = reinterpret_cast<_Float16*>(qx + row * (IDIM / 2) * IH);
#pragma unroll
    for (int h = 0; h < IH; ++h) o[((t >> 1) * IH + h) * 2 + (t & 1)] = (_Float16) (v[h] * up);
    if (t < IH) qw[row * IH + t] = __bfloat162float(w[row * IH + t]) * w_scale * ldexpf(1.0f, e - 14);
}

// grid (ceil(stride / 32), ceil(T / IRB)); scores [T][stride], stride = pos_start + T; a score is written where the key is not after the query
__global__ void __launch_bounds__(32) k_idx_r2(const uint32_t* __restrict__ qx, const float* __restrict__ qw, const __nv_bfloat16* __restrict__ kc,
                                               float* __restrict__ scores, int pos_start, int T, int stride) {
#if NCX_IDX_R2_DEV
    const int lane = threadIdx.x, t0 = blockIdx.y * IRB;
    const int tc = min(IRB, T - t0);
    if ((int) blockIdx.x * 32 > pos_start + t0 + tc - 1) return;   // every key of this wave is after every query of this run
    const int j = blockIdx.x * 32 + lane;
    const uint4* kp = reinterpret_cast<const uint4*>(kc + (size_t) (j < stride ? j : stride - 1) * IDIM);
    uint4 raw[IDIM / 8];
#pragma unroll
    for (int i = 0; i < IDIM / 8; ++i) raw[i] = kp[i];
    // the key's largest exponent, from the bf16 bits (sign 1, exponent 8, mantissa 7)
    uint32_t mx = 0;
#pragma unroll
    for (int i = 0; i < IDIM / 8; ++i) {
        const uint32_t d[4] = {raw[i].x, raw[i].y, raw[i].z, raw[i].w};
#pragma unroll
        for (int c = 0; c < 4; ++c) { mx = max(mx, d[c] & 0x7fffu); mx = max(mx, (d[c] >> 16) & 0x7fffu); }
    }
    const uint32_t ex = min(max(mx >> 7, 30u), 220u);                       // biased; a key of zeros or denormals keeps a finite scale
    const float kup = __builtin_bit_cast(float, (267u - ex) << 23);         // 2^(13 - (ex - 127)): the largest value lands in [2^13, 2^14)
    const float kdown = __builtin_bit_cast(float, (ex - 13u) << 23);
    h2 key[IDIM / 2];
#pragma unroll
    for (int i = 0; i < IDIM / 8; ++i) {
        const uint32_t d[4] = {raw[i].x, raw[i].y, raw[i].z, raw[i].w};
#pragma unroll
        for (int c = 0; c < 4; ++c)
            key[i * 4 + c] = h2{(_Float16) (__builtin_bit_cast(float, d[c] << 16) * kup), (_Float16) (__builtin_bit_cast(float, d[c] & 0xffff0000u) * kup)};
    }
#pragma unroll 1
    for (int t = 0; t < tc; ++t) {
        const u16x* qr = reinterpret_cast<const u16x*>(qx + (size_t) (t0 + t) * (IDIM / 2) * IH);
        float d[IH] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int g = 0; g < IDIM / 8; ++g) {
            const u16x qv = qr[g];   // 4 dim pairs x 4 heads, the same for the whole wave
#pragma unroll
            for (int p = 0; p < 4; ++p)
#pragma unroll
                for (int h = 0; h < IH; ++h) d[h] = dot2(qv[p * IH + h], key[g * 4 + p], d[h]);
        }
        const float* wq = qw + (size_t) (t0 + t) * IH;
        float tot = 0.0f;
#pragma unroll
        for (int h = 0; h < IH; ++h) tot = fmaf(wq[h], fmaxf(0.0f, d[h]), tot);
        if (j <= pos_start + t0 + t) scores[(size_t) (t0 + t) * stride + j] = tot * kdown;
    }
#else
    (void) qx; (void) qw; (void) kc; (void) scores; (void) pos_start; (void) T; (void) stride;
#endif
}

struct IdxScratch { uint32_t* qx = nullptr; float* qw = nullptr; int cap = 0, ok = -1; };
inline IdxScratch& idx_scratch(int dev) { static IdxScratch s[16]; return s[dev & 15]; }

static bool launch_idx_impl(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache, float* scores, int pos_start, int T,
                            int idx_heads, int idx_dim, cudaStream_t st) {
    if (T <= 8 || idx_heads != IH || idx_dim != IDIM) return false;
    hipPointerAttribute_t at{};
    if (hipPointerGetAttributes(&at, idx_k_cache) != hipSuccess) { (void) hipGetLastError(); return false; }
    const int dev = at.device;
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess || dev < 0 || dev > 15) return false;
    IdxScratch& s = idx_scratch(dev);
    if (s.ok < 0) s.ok = device_ok(dev) ? 1 : 0;
    if (s.ok != 1) return false;
    if (T > s.cap) {
        if (cur != dev) (void) hipSetDevice(dev);
        if (s.qx) cudaFree(s.qx);
        if (s.qw) cudaFree(s.qw);
        s.qx = nullptr; s.qw = nullptr; s.cap = 0;
        const int cap = (T + 255) & ~255;
        void *a = nullptr, *b = nullptr;
        const bool got = cudaMalloc(&a, (size_t) cap * (IDIM / 2) * IH * 4) == cudaSuccess && cudaMalloc(&b, (size_t) cap * IH * 4) == cudaSuccess;
        if (!got && a) cudaFree(a);
        if (cur != dev) (void) hipSetDevice(cur);
        if (!got) {
            (void) cudaGetLastError();
            s.ok = 0;
            std::fprintf(stderr, "[ncx] NCX_IDX_R2: no memory for the query scratch (%d rows) on GPU %d, the indexer keeps the portable kernel\n", cap, dev);
            return false;
        }
        s.qx = static_cast<uint32_t*>(a); s.qw = static_cast<float*>(b); s.cap = cap;
        std::fprintf(stderr, "[ncx] NCX_IDX_R2: the prompt indexer scores run the RDNA2 one-wave kernel on GPU %d (up to %d rows a launch)\n", dev, cap);
    }
    const int stride = pos_start + T;
    k_idx_r2_q<<<T, 128, 0, st>>>(q_idx, w_idx, s.qx, s.qw, 1.0f / sqrtf((float) (idx_dim * idx_heads)));
    k_idx_r2<<<dim3((stride + 31) / 32, (T + IRB - 1) / IRB), 32, 0, st>>>(s.qx, s.qw, idx_k_cache, scores, pos_start, T, stride);
    return true;
}

}  // namespace idxr2
}  // namespace ncx
#endif  // STRATA_USE_HIP
