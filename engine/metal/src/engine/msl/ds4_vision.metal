// engine/metal/src/engine/msl/ds4_vision.metal
// 100% Cleanroom Apple Silicon Metal kernels for DeepSeek-V4.1 Vision Tower (mmproj).
// Implements patchify, RMSNorm, 2D RoPE QKV, bidirectional attention, SwiGLU MLP,
// 3x3 patch unfold, GELU aligner, and tiled BF16 GEMM (FP32 accumulation).
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include <metal_stdlib>
using namespace metal;

static inline float dv_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

static inline ushort dv_f32_to_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

// Fast accurate erf approximation (Abramowitz & Stegun 7.1.26, max err < 1.5e-7)
static inline float dv_erf(float x) {
    const float s = x < 0.0f ? -1.0f : 1.0f;
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return s * (1.0f - poly * exp(-ax * ax));
}

static inline float dv_tg_sum(float v, threadgroup float* scratch, uint tid, uint nthreads) {
    v = simd_sum(v);
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = (nthreads + 31u) >> 5;
    float tot = 0.0f;
    if (sg == 0u) {
        tot = (lane < nsg) ? scratch[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) scratch[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

// 1. Patchify: RGB u8 [H, W, 3] -> BF16 [N, 3 * P * P], channel-major, normalized to [-1, 1]
struct DvPatchifyArgs {
    device const uchar* rgb;
    device ushort* out;
    int width;
    int gw;
    int patch;
};

kernel void dv_patchify(constant DvPatchifyArgs& a [[buffer(0)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    const int pp = a.patch * a.patch;
    const int dim = 3 * pp;
    const int i = int(tg);
    for (int e = int(tid); e < dim; e += int(nt)) {
        const int c = e / pp;
        const int r = e % pp;
        const int y = (i / a.gw) * a.patch + (r / a.patch);
        const int x = (i % a.gw) * a.patch + (r % a.patch);
        const float u = float(a.rgb[((size_t) y * (size_t) a.width + (size_t) x) * 3u + (size_t) c]);
        const float norm = (u / 255.0f - 0.5f) / 0.5f;
        a.out[(size_t) i * (size_t) dim + (size_t) e] = dv_f32_to_bf16(norm);
    }
}

// 2. Add residual rows + optional BF16 bias: x[r, e] = (init ? 0 : x[r, e]) + y[r, e] + bias[e]
struct DvAddArgs {
    device float* x;
    device const float* y;
    device const ushort* bias;
    int ldy;
    int dim;
    int overwrite;
};

kernel void dv_add_rows(constant DvAddArgs& a [[buffer(0)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    const int r = int(tg);
    for (int e = int(tid); e < a.dim; e += int(nt)) {
        float v = a.overwrite ? 0.0f : a.x[(size_t) r * (size_t) a.dim + (size_t) e];
        if (a.y != nullptr) v += a.y[(size_t) r * (size_t) a.ldy + (size_t) e];
        if (a.bias != nullptr) v += dv_bf16_to_f32(a.bias[e]);
        a.x[(size_t) r * (size_t) a.dim + (size_t) e] = v;
    }
}

// 3. RMSNorm: FP32 [N, dim] * BF16 w[dim] -> BF16 [N, dim]
struct DvNormArgs {
    device const float* x;
    device const ushort* w;
    device ushort* out;
    int dim;
    float eps;
};

kernel void dv_rmsnorm(constant DvNormArgs& a [[buffer(0)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint nt [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    const int r = int(tg);
    device const float* xr = a.x + (size_t) r * (size_t) a.dim;
    float ss = 0.0f;
    for (int e = int(tid); e < a.dim; e += int(nt)) ss += xr[e] * xr[e];
    ss = dv_tg_sum(ss, red, tid, nt);
    const float rs = rsqrt(ss / float(a.dim) + a.eps);
    device ushort* o = a.out + (size_t) r * (size_t) a.dim;
    for (int e = int(tid); e < a.dim; e += int(nt)) {
        o[e] = dv_f32_to_bf16(dv_bf16_to_f32(a.w[e]) * (xr[e] * rs));
    }
}

// 4. QKV bias + 2D RoPE on Q and K, pass V through (all rounded to BF16)
struct DvQkvRopeArgs {
    device const float* y;
    device const ushort* bias;
    device const float* inv_freq;
    device ushort* qkv;
    int r0;
    int gw;
    int heads;
    int hd;
};

kernel void dv_qkv_rope(constant DvQkvRopeArgs& a [[buffer(0)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    const int r = int(tg);
    const int gr = a.r0 + r;
    const int dim = a.heads * a.hd;
    const int half_d = a.hd / 2;
    const int nf = a.hd / 4;
    const int row = gr / a.gw;
    const int col = gr % a.gw;
    device const float* yr = a.y + (size_t) r * (size_t) (3 * dim);
    device ushort* o = a.qkv + (size_t) gr * (size_t) (3 * dim);
    for (int i = int(tid); i < 2 * a.heads * half_d; i += int(nt)) {
        const int base = (i / half_d) * a.hd;
        const int d = i % half_d;
        const float x1 = dv_bf16_to_f32(dv_f32_to_bf16(yr[base + d] + dv_bf16_to_f32(a.bias[base + d])));
        const float x2 = dv_bf16_to_f32(dv_f32_to_bf16(yr[base + d + half_d] + dv_bf16_to_f32(a.bias[base + d + half_d])));
        const float ang = float(d < nf ? row : col) * a.inv_freq[d % nf];
        const float sn = sin(ang), cs = cos(ang);
        o[base + d] = dv_f32_to_bf16(x1 * cs - x2 * sn);
        o[base + d + half_d] = dv_f32_to_bf16(x2 * cs + x1 * sn);
    }
    for (int e = 2 * dim + int(tid); e < 3 * dim; e += int(nt)) {
        o[e] = dv_f32_to_bf16(yr[e] + dv_bf16_to_f32(a.bias[e]));
    }
}

// 5. Bidirectional self-attention per (head, query): online softmax directly from QKV [N, 3*D] BF16 -> O [N, D] BF16
struct DvAttnArgs {
    device const ushort* qkv;
    device ushort* out;
    int N;
    int heads;
    int hd;
    float scale;
};

kernel void dv_attn(constant DvAttnArgs& a [[buffer(0)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    // One threadgroup (64 threads = hd) per (query q, head h)
    const int q = int(tg.x);
    const int h = int(tg.y);
    const int dim = a.heads * a.hd;
    const int d = int(tid);
    if (q >= a.N || h >= a.heads || d >= a.hd) return;

    threadgroup float qvec[128];
    threadgroup float score_red[4];
    const device ushort* qrow = a.qkv + (size_t) q * (size_t) (3 * dim) + (size_t) (h * a.hd);
    qvec[d] = dv_bf16_to_f32(qrow[d]) * a.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint nsg = uint((a.hd + 31) >> 5);

    for (int k = 0; k < a.N; ++k) {
        const device ushort* krow = a.qkv + (size_t) k * (size_t) (3 * dim) + (size_t) (dim + h * a.hd);
        const device ushort* vrow = a.qkv + (size_t) k * (size_t) (3 * dim) + (size_t) (2 * dim + h * a.hd);
        float prod = qvec[d] * dv_bf16_to_f32(krow[d]);
        prod = simd_sum(prod);
        if (lane == 0u) score_red[sg] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = 0.0f;
        for (uint g = 0u; g < nsg; ++g) s += score_red[g];
        const float m_new = fmax(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        const float p = exp(s - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * dv_bf16_to_f32(vrow[d]);
        m = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    a.out[(size_t) q * (size_t) dim + (size_t) (h * a.hd + d)] = dv_f32_to_bf16(acc * inv_l);
}

// 6. SwiGLU: mid[r, e] = bf16(bf16(silu(gate)) * up)
struct DvSiluArgs {
    device const float* y;
    device ushort* mid;
    int inter;
};

kernel void dv_silu_mul(constant DvSiluArgs& a [[buffer(0)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const int r = int(tg.y);
    const int e = int(tg.x) * 256 + int(tid);
    if (e >= a.inter) return;
    const float gt = dv_bf16_to_f32(dv_f32_to_bf16(a.y[(size_t) r * (size_t) (2 * a.inter) + (size_t) e]));
    const float up = dv_bf16_to_f32(dv_f32_to_bf16(a.y[(size_t) r * (size_t) (2 * a.inter) + (size_t) (a.inter + e)]));
    const float sg = dv_bf16_to_f32(dv_f32_to_bf16(gt / (1.0f + exp(-gt))));
    a.mid[(size_t) r * (size_t) a.inter + (size_t) e] = dv_f32_to_bf16(sg * up);
}

// 7. 3x3 patch unfold for aligner: un[l, c*M*M + kh*M + kw] = xn[(bi*M+kh, bj*M+kw), c] or 0
struct DvUnfoldArgs {
    device const ushort* xn;
    device ushort* un;
    int gh;
    int gw;
    int m;
    int dim;
    int lw;
};

kernel void dv_unfold(constant DvUnfoldArgs& a [[buffer(0)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
    const int l = int(tg);
    const int bi = l / a.lw, bj = l % a.lw;
    const int mm = a.m * a.m;
    const int total = a.dim * mm;
    for (int f = int(tid); f < total; f += int(nt)) {
        const int c = f / mm, k = f % mm;
        const int y = bi * a.m + (k / a.m);
        const int x = bj * a.m + (k % a.m);
        a.un[(size_t) l * (size_t) total + (size_t) f] =
            (y < a.gh && x < a.gw) ? a.xn[((size_t) y * (size_t) a.gw + (size_t) x) * (size_t) a.dim + (size_t) c] : ushort(0);
    }
}

// 8. Bias + optional GELU -> BF16
struct DvBiasActArgs {
    device const float* y;
    device const ushort* bias;
    device ushort* out;
    int n;
    int gelu;
};

kernel void dv_bias_act(constant DvBiasActArgs& a [[buffer(0)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const int r = int(tg.y);
    const int e = int(tg.x) * 256 + int(tid);
    if (e >= a.n) return;
    float v = dv_bf16_to_f32(dv_f32_to_bf16(a.y[(size_t) r * (size_t) a.n + (size_t) e] + dv_bf16_to_f32(a.bias[e])));
    if (a.gelu) v = 0.5f * v * (1.0f + dv_erf(v * 0.70710678118654752f));
    a.out[(size_t) r * (size_t) a.n + (size_t) e] = dv_f32_to_bf16(v);
}

// 9. Tiled BF16 GEMM (FP32 accum): C[M, N] = A[M, K] @ B[N, K]^T (A, B BF16 row-major; C FP32 row-major)
// 16x16 threadgroup computing 32x32 output tile (2x2 per thread), tiled K=16 in threadgroup memory.
struct DvGemmArgs {
    device const ushort* A;  // [M, K] BF16
    device const ushort* B;  // [N, K] BF16
    device float* C;         // [M, ldc] FP32
    int M;
    int N;
    int K;
    int ldc;
};

kernel void dv_bf16_gemm(constant DvGemmArgs& a [[buffer(0)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup float As[32][16];
    threadgroup float Bs[32][16];
    const int row0 = int(tg.y) * 32;
    const int col0 = int(tg.x) * 32;
    const int ty = int(tid.y);  // 0..15
    const int tx = int(tid.x);  // 0..15

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k0 = 0; k0 < a.K; k0 += 16) {
        const int r0 = row0 + ty * 2;
        const int c0 = col0 + ty * 2;
        const int k = k0 + tx;
        As[ty * 2 + 0][tx] = (r0 + 0 < a.M && k < a.K) ? dv_bf16_to_f32(a.A[(size_t) (r0 + 0) * (size_t) a.K + (size_t) k]) : 0.0f;
        As[ty * 2 + 1][tx] = (r0 + 1 < a.M && k < a.K) ? dv_bf16_to_f32(a.A[(size_t) (r0 + 1) * (size_t) a.K + (size_t) k]) : 0.0f;
        Bs[ty * 2 + 0][tx] = (c0 + 0 < a.N && k < a.K) ? dv_bf16_to_f32(a.B[(size_t) (c0 + 0) * (size_t) a.K + (size_t) k]) : 0.0f;
        Bs[ty * 2 + 1][tx] = (c0 + 1 < a.N && k < a.K) ? dv_bf16_to_f32(a.B[(size_t) (c0 + 1) * (size_t) a.K + (size_t) k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 16; ++kk) {
            const float a0 = As[ty * 2 + 0][kk];
            const float a1 = As[ty * 2 + 1][kk];
            const float b0 = Bs[tx * 2 + 0][kk];
            const float b1 = Bs[tx * 2 + 1][kk];
            c00 = fma(a0, b0, c00);
            c01 = fma(a0, b1, c01);
            c10 = fma(a1, b0, c10);
            c11 = fma(a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int rr = row0 + ty * 2;
    const int cc = col0 + tx * 2;
    if (rr + 0 < a.M && cc + 0 < a.N) a.C[(size_t) (rr + 0) * (size_t) a.ldc + (size_t) (cc + 0)] = c00;
    if (rr + 0 < a.M && cc + 1 < a.N) a.C[(size_t) (rr + 0) * (size_t) a.ldc + (size_t) (cc + 1)] = c01;
    if (rr + 1 < a.M && cc + 0 < a.N) a.C[(size_t) (rr + 1) * (size_t) a.ldc + (size_t) (cc + 0)] = c10;
    if (rr + 1 < a.M && cc + 1 < a.N) a.C[(size_t) (rr + 1) * (size_t) a.ldc + (size_t) (cc + 1)] = c11;
}
