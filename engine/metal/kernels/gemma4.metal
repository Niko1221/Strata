// metal/kernels/gemma4.metal - Gemma-4-only elementwise operators.
//
// The quantized matrix work reuses kernels/quant.metal (dequant dtypes), gemv.metal
// and dense_mm.metal; the Qwen SwiGLU kernels are untouched.  This file holds only
// the ops Gemma needs beyond those: FP32 RMSNorm (weighted and plain), the
// GELU-tanh gated product (GEGLU, not SwiGLU), NEOX half-split RoPE application,
// causal GQA attention over F16 KV rows, residual add/scale, and the final-logit
// softcapping.  All math is precise (no fast-math); reductions accumulate in FP32.
#include <metal_stdlib>
using namespace metal;

// y[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i].  n <= 8192, one threadgroup of 256.
kernel void g4_rms_norm(device const float* x [[buffer(0)]],
                        device const float* w [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        constant uint& n [[buffer(3)]],
                        constant float& eps [[buffer(4)]],
                        threadgroup float* sh [[threadgroup(0)]],
                        uint3 lid [[thread_position_in_threadgroup]]) {
    // One threadgroup of 256 threads; dispatch with grid {1,1,1}.
    const uint tix = lid.x;
    float v = 0.0f;
    for (uint i = tix; i < n; i += 256u) v += x[i] * x[i];
    sh[tix] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tix < stride) sh[tix] += sh[tix + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float s = rsqrt(sh[0] / (float)n + eps);
    for (uint i = tix; i < n; i += 256u) y[i] = x[i] * s * w[i];
}

// y[i] = x[i] * rsqrt(mean(x^2) + eps).  The router input and the V norm.
kernel void g4_rms_plain(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         constant uint& n [[buffer(2)]],
                         constant float& eps [[buffer(3)]],
                         threadgroup float* sh [[threadgroup(0)]],
                         uint3 lid [[thread_position_in_threadgroup]]) {
    const uint tix = lid.x;
    float v = 0.0f;
    for (uint i = tix; i < n; i += 256u) v += x[i] * x[i];
    sh[tix] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tix < stride) sh[tix] += sh[tix + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float s = rsqrt(sh[0] / (float)n + eps);
    for (uint i = tix; i < n; i += 256u) y[i] = x[i] * s;
}

// h[i] = gelu_tanh(g[i]) * u[i]; gelu_tanh(x) = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))).
// The tanh argument is clamped to [-10, 10]: Metal's tanh overflows to NaN past
// ~+/-45 (exp(inf)/exp(inf)), while the CPU libm saturates to +/-1.  tanh(10) is
// already 1.0 in float, so the clamp only removes the NaN, never a value.
kernel void g4_geglu(device const float* g [[buffer(0)]],
                     device const float* u [[buffer(1)]],
                     device float* h [[buffer(2)]],
                     constant uint& n [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    const float x = g[tid];
    const float x3 = x * x * x;
    const float c = 0.7978845608028654f * (x + 0.044715f * x3);
    const float t = c > 10.0f ? 1.0f : (c < -10.0f ? -1.0f : tanh(c));
    h[tid] = 0.5f * x * (1.0f + t) * u[tid];
}

// NEOX half-split RoPE on the first n_rot dims: pairs (x[j], x[j+n_rot/2]) rotate
// by angle[j] = pos * base^(-2j/n_rot) / factors[j] (factors null: /1).  The rest
// of the head passes through.  One thread per element.
kernel void g4_rope_neox(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         constant uint& head_dim [[buffer(2)]],
                         constant uint& n_rot [[buffer(3)]],
                         constant float& base [[buffer(4)]],
                         constant int& pos [[buffer(5)]],
                         constant uint& has_factors [[buffer(6)]],
                         device const float* factors [[buffer(7)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid >= head_dim) return;
    const uint hh = n_rot / 2u;
    if (tid >= n_rot) { y[tid] = x[tid]; return; }
    const bool lo = tid < hh;
    const uint j = lo ? tid : tid - hh;
    const float ff = has_factors ? factors[j] : 1.0f;
    const float ang = (float)pos * powr(base, -2.0f * (float)j / (float)n_rot) / ff;
    const float c = cos(ang), s = sin(ang);
    const float a = x[j], b = x[j + hh];
    y[tid] = lo ? a * c - b * s : a * s + b * c;
}

// Causal GQA attention for one query head position over cached F16 keys/values in
// [k0, k1): g4_attn_max, then g4_attn_sum, then this kernel (three passes; the
// normalizer is passed in).  scale is 1.0 for Gemma (no 1/sqrt(d)).
// out[tid] = sum_s w_s * v_s / sm_sum with w_s = exp(score_s*scale - sm_max).
kernel void g4_attn_head(device const float* q [[buffer(0)]],
                         device const half* kcache [[buffer(1)]],
                         device const half* vcache [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         constant uint& head_dim [[buffer(4)]],
                         constant uint& kv_stride [[buffer(5)]],
                         constant int& k0 [[buffer(6)]],
                         constant int& k1 [[buffer(7)]],
                         constant float& scale [[buffer(8)]],
                         constant float& sm_max [[buffer(9)]],
                         constant float& sm_sum [[buffer(10)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid >= head_dim) return;
    float acc = 0.0f;
    for (int s = k0; s < k1; ++s) {
        float dot = 0.0f;
        device const half* krow = kcache + (ulong)s * kv_stride;
        for (uint d = 0; d < head_dim; ++d) dot += q[d] * (float)krow[d];
        // NOTE: two-pass softmax needs the max first; this kernel is entered with
        // sm_max precomputed by g4_attn_max.  Weight then accumulate.
        const float w = exp(dot * scale - sm_max);
        device const half* vrow = vcache + (ulong)s * kv_stride;
        acc += w * (float)vrow[tid];
    }
    out[tid] = acc / sm_sum;
}

// Denominator pass for g4_attn_head: sum_out[0] = sum_s exp(score_s*scale - sm_max).
kernel void g4_attn_sum(device const float* q [[buffer(0)]],
                        device const half* kcache [[buffer(1)]],
                        device float* sum_out [[buffer(2)]],
                        constant uint& head_dim [[buffer(3)]],
                        constant uint& kv_stride [[buffer(4)]],
                        constant int& k0 [[buffer(5)]],
                        constant int& k1 [[buffer(6)]],
                        constant float& scale [[buffer(7)]],
                        constant float& sm_max [[buffer(8)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    float s = 0.0f;
    for (int k = k0; k < k1; ++k) {
        device const half* krow = kcache + (ulong)k * kv_stride;
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; ++d) dot += q[d] * (float)krow[d];
        s += exp(dot * scale - sm_max);
    }
    sum_out[0] = s;
}

// Max score pass for g4_attn_head.
kernel void g4_attn_max(device const float* q [[buffer(0)]],
                        device const half* kcache [[buffer(1)]],
                        device float* max_out [[buffer(2)]],
                        constant uint& head_dim [[buffer(3)]],
                        constant uint& kv_stride [[buffer(4)]],
                        constant int& k0 [[buffer(5)]],
                        constant int& k1 [[buffer(6)]],
                        constant float& scale [[buffer(7)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    float m = -INFINITY;
    for (int s = k0; s < k1; ++s) {
        device const half* krow = kcache + (ulong)s * kv_stride;
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; ++d) dot += q[d] * (float)krow[d];
        m = max(m, dot * scale);
    }
    max_out[0] = m;
}

// y[i] = a[i] + s * b[i].
kernel void g4_add_scaled(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant float& s [[buffer(3)]],
                         constant uint& n [[buffer(4)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    y[tid] = a[tid] + s * b[tid];
}

// y[i] = cap * tanh(x[i] / cap), the final-logit softcapping (cap 30).
kernel void g4_logit_cap(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         constant float& cap [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    y[tid] = cap * tanh(x[tid] / cap);
}
// ---- forward glue (the Metal resident/stream path) ---------------------------------
// The single-row elementwise kernels above (g4_rms_norm, g4_rms_plain, g4_rope_neox,
// g4_geglu, g4_add_scaled, g4_logit_cap) are reused one row/head at a time; the 3-pass
// g4_attn_max/sum/head is the op-level golden.  What follows exists only because no
// counterpart exists: attn_batch (long-context batched attention), topk8, and the
// trivial copy/cvt/rscale/wadd/scale glue.  Grids:
//   attn_batch:  grid {T*H}, tg {32} (one simdgroup per (token, head), no barriers;
//                each lane holds 16 head elements, simd_sum broadcasts the dots).
//   topk8:       grid {T}, tg {32}, lane 0 runs (the rest idle).
//   elementwise (copy, cvt, rscale, wadd, scale): grid {(n+255)/256}, tg {256}.

struct G4AttnBatch {
    uint T;
    uint H;
    uint Hkv;
    uint hd;
    int p0;
    uint swa;        // 0: full ([0, pos]), 1: sliding ([pos-1023, pos])
    uint ring_rows;  // 1024 (sliding) or ctx (full)
    uint k_stride;   // floats per KV row (Hkv * hd)
};

// Online-softmax causal GQA over F16 KV: history in the ring, the chunk's own new
// rows in staging (s < p0 reads the ring, s >= p0 reads staging).  Scale is 1.0.
kernel void g4_attn_batch(device const float* q [[buffer(0)]],
                          device const half* ks [[buffer(1)]],
                          device const half* vs [[buffer(2)]],
                          device const half* kring [[buffer(3)]],
                          device const half* vring [[buffer(4)]],
                          device float* out [[buffer(5)]],
                          constant G4AttnBatch& a [[buffer(6)]],
                          uint3 tpg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint g = tpg.x;
    if (g >= a.T * a.H) return;
    const uint t = g / a.H;
    const uint h = g % a.H;
    const uint kh = h * a.Hkv / a.H;
    const int pos = a.p0 + (int)t;
    const int klo = a.swa ? max(0, pos - 1023) : 0;
    device const float* qr = q + (ulong)g * a.hd;
    device float* orow = out + (ulong)g * a.hd;
    const uint hd = a.hd;
    float qv[16];
    for (uint j = 0u; j < 16u; ++j) {
        const uint e = lane + 32u * j;
        qv[j] = e < hd ? qr[e] : 0.0f;
    }
    float acc[16];
    for (uint j = 0u; j < 16u; ++j) acc[j] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int s = klo; s <= pos; ++s) {
        device const half* kr;
        device const half* vr;
        if (s < a.p0) {
            const ulong slot = (ulong)((uint)s % a.ring_rows) * a.k_stride + (ulong)kh * hd;
            kr = kring + slot;
            vr = vring + slot;
        } else {
            const ulong slot = (ulong)((uint)(s - a.p0)) * a.k_stride + (ulong)kh * hd;
            kr = ks + slot;
            vr = vs + slot;
        }
        float partial = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            const uint e = lane + 32u * j;
            if (e < hd) partial += qv[j] * (float)kr[e];
        }
        const float dot = simd_sum(partial);
        const float nm = max(m, dot);
        const float rs = exp(m - nm);
        const float w = exp(dot - nm);
        l = l * rs + w;
        for (uint j = 0u; j < 16u; ++j) {
            const uint e = lane + 32u * j;
            acc[j] = acc[j] * rs + (e < hd ? w * (float)vr[e] : 0.0f);
        }
        m = nm;
    }
    const float inv = 1.0f / l;
    for (uint j = 0u; j < 16u; ++j) {
        const uint e = lane + 32u * j;
        if (e < hd) orow[e] = acc[j] * inv;
    }
}

struct G4Topk {
    uint T;
    uint N;
    uint K;
};

// Top-K of 128 router logits per token with the renormalizing softmax over the
// selected (insertion order, float exp, double sum: the CPU reference's order).
kernel void g4_topk8(device const float* logits [[buffer(0)]],
                     device int* ids [[buffer(1)]],
                     device float* w [[buffer(2)]],
                     constant G4Topk& a [[buffer(3)]],
                     uint3 tpg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    if (lane != 0u) return;
    const uint t = tpg.x;
    if (t >= a.T) return;
    device const float* rl = logits + (ulong)t * a.N;
    device int* top = ids + (ulong)t * a.K;
    device float* wgt = w + (ulong)t * a.K;
    for (uint j = 0u; j < a.K; ++j) { top[j] = -1; wgt[j] = -1e30f; }
    for (uint e = 0u; e < a.N; ++e) {
        uint at = 0u;
        while (at < a.K && rl[e] <= wgt[at]) ++at;
        if (at == a.K) continue;
        for (uint j = a.K - 1u; j > at; --j) { wgt[j] = wgt[j - 1u]; top[j] = top[j - 1u]; }
        wgt[at] = rl[e];
        top[at] = (int)e;
    }
    float mx = wgt[0];
    for (uint j = 1u; j < a.K; ++j) mx = max(mx, wgt[j]);
    float s = 0.0f;
    for (uint j = 0u; j < a.K; ++j) { wgt[j] = exp(wgt[j] - mx); s += wgt[j]; }
    const float inv = 1.0f / s;
    for (uint j = 0u; j < a.K; ++j) wgt[j] *= inv;
}

kernel void g4_copy(device const float* x [[buffer(0)]],
                    device float* y [[buffer(1)]],
                    constant uint& n [[buffer(2)]],
                    uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    y[tid] = x[tid];
}

kernel void g4_cvt_f16(device const float* x [[buffer(0)]],
                       device half* y [[buffer(1)]],
                       constant uint& n [[buffer(2)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    y[tid] = half(x[tid]);
}

// y[t][i] = x[t][i] * g[i] * r (the router's unweighted-RMS + gate_inp scale).
kernel void g4_router_scale(device const float* x [[buffer(0)]],
                           device const float* g [[buffer(1)]],
                           device float* y [[buffer(2)]],
                           constant uint& T [[buffer(3)]],
                           constant uint& n [[buffer(4)]],
                           constant float& r [[buffer(5)]],
                           uint tid [[thread_position_in_grid]]) {
    const ulong total = (ulong)T * n;
    if (tid >= total) return;
    y[tid] = x[tid] * g[tid % n] * r;
}

// y[t][i] += w[t] * d[t][i] (the routed experts' weighted accumulation).
kernel void g4_weighted_add(device float* y [[buffer(0)]],
                            device const float* d [[buffer(1)]],
                            device const float* w [[buffer(2)]],
                            constant uint& T [[buffer(3)]],
                            constant uint& n [[buffer(4)]],
                            uint tid [[thread_position_in_grid]]) {
    const ulong total = (ulong)T * n;
    if (tid >= total) return;
    y[tid] += w[tid / n] * d[tid];
}

kernel void g4_scale(device const float* x [[buffer(0)]],
                     device float* y [[buffer(1)]],
                     constant float& s [[buffer(2)]],
                     constant uint& n [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid >= n) return;
    y[tid] = x[tid] * s;
}
