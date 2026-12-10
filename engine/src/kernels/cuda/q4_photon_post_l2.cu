// q4_photon_post_l2.cu - PHOTON v3 post-L2 compression: .hfp adapter loader + C=8 context chunker.
//
// Ported from nefon's csrc/photon/post_l2_chunker.cu (sections 1-2). The binary format, the blob
// order and the zero-inspection that selects the fused fast path are byte-for-byte the nefon
// loader's; the chunker kernel is verbatim (plain CUDA, sm_70-clean).
//
// Differences from nefon, all deliberate:
//   - the loader owns its device blocks (cudaMalloc + free_all) instead of borrowing a
//     StaticGpuArena, so it is self-contained on this branch;
//   - the header is validated against the q4_lite shape constants (a wrong-model .hfp throws
//     instead of silently mis-shaping tensors);
//   - only the fused (fast_rmspool) chunker path is ported: the production HFP5 v3 adapter uses
//     it. An adapter carrying the gate/refine MLPs throws until the full path is ported.

#include "strata/kernels/q4_photon_post_l2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace strata::kernels {
namespace {

#define PHOTON_CUDA_CHECK(call)                                                    \
    do {                                                                           \
        cudaError_t err__ = (call);                                               \
        if (err__ != cudaSuccess) {                                               \
            throw std::runtime_error(std::string("PHOTON CUDA error: ") +        \
                                     cudaGetErrorString(err__) + " at " +        \
                                     __FILE__ + ":" + std::to_string(__LINE__)); \
        }                                                                         \
    } while (0)

// ----------------------------------------------------------------------------
// The fused chunker: one block per C=8 chunk, 256 threads x 8 dims = 2048 dims.
// Per chunk it (1) writes the exact 1x h_bar (collapse_w . streams, FP16) and
// (2) builds the content-gated coarse pool: softmax weights over the 8 chunk
// positions from gate_pos_bias, an alpha-weighted per-stream accumulation, and
// an RMS-energy-preserving gain (clamped [1.0, 2.2]) so the coarse stream keeps
// the scale the GDN/QSA coarse paths expect. Verbatim from nefon.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void photon_collapse_and_rmspool_c8_fused_kernel(
    const float* __restrict__ streams_in, // [8*M_c, 4, 2048] FP32
    const float* __restrict__ collapse_w, // [4]
    const float* __restrict__ gate_pbias, // [4, 8]
    half* __restrict__ h_bar_out,         // [8*M_c, 2048] FP16
    float* __restrict__ coarse_out,       // [M_c, 4, 2048] FP32
    int M_c
) {
    constexpr int D = 2048;
    const int m = blockIdx.x;
    if (m >= M_c) return;
    const int tid = threadIdx.x; // 0..255 -> 8 dims/thread
    const int d0 = tid * 8;

    const float cw0 = collapse_w[0], cw1 = collapse_w[1], cw2 = collapse_w[2], cw3 = collapse_w[3];

    __shared__ float s_alpha[4][8];
    if (tid < 4) {
        const int s = tid;
        float g[8];
        float mx = -1e30f;
        for (int r = 0; r < 8; ++r) {
            g[r] = gate_pbias[s * 8 + r];
            if (g[r] > mx) mx = g[r];
        }
        float sm = 0.0f;
        for (int r = 0; r < 8; ++r) { g[r] = expf(g[r] - mx); sm += g[r]; }
        const float inv_s = 1.0f / fmaxf(sm, 1e-12f);
        for (int r = 0; r < 8; ++r) s_alpha[s][r] = g[r] * inv_s;
    }
    __syncthreads();

    // 1. Write exact 1x h_bar_out[8*m + r] while accumulating Stream 0..3 in registers!
    float acc0[8] = {0}, acc1[8] = {0}, acc2[8] = {0}, acc3[8] = {0};
    float tsq0 = 0.0f, tsq1 = 0.0f, tsq2 = 0.0f, tsq3 = 0.0f;

    for (int r = 0; r < 8; ++r) {
        const int t = m * 8 + r;
        const float* base = streams_in + static_cast<size_t>(t) * 4 * D + d0;
        const float4 s0a = *reinterpret_cast<const float4*>(base + 0 * D);
        const float4 s0b = *reinterpret_cast<const float4*>(base + 0 * D + 4);
        const float4 s1a = *reinterpret_cast<const float4*>(base + 1 * D);
        const float4 s1b = *reinterpret_cast<const float4*>(base + 1 * D + 4);
        const float4 s2a = *reinterpret_cast<const float4*>(base + 2 * D);
        const float4 s2b = *reinterpret_cast<const float4*>(base + 2 * D + 4);
        const float4 s3a = *reinterpret_cast<const float4*>(base + 3 * D);
        const float4 s3b = *reinterpret_cast<const float4*>(base + 3 * D + 4);

        half* hd = h_bar_out + static_cast<size_t>(t) * D + d0;
        hd[0] = __float2half(cw0*s0a.x + cw1*s1a.x + cw2*s2a.x + cw3*s3a.x);
        hd[1] = __float2half(cw0*s0a.y + cw1*s1a.y + cw2*s2a.y + cw3*s3a.y);
        hd[2] = __float2half(cw0*s0a.z + cw1*s1a.z + cw2*s2a.z + cw3*s3a.z);
        hd[3] = __float2half(cw0*s0a.w + cw1*s1a.w + cw2*s2a.w + cw3*s3a.w);
        hd[4] = __float2half(cw0*s0b.x + cw1*s1b.x + cw2*s2b.x + cw3*s3b.x);
        hd[5] = __float2half(cw0*s0b.y + cw1*s1b.y + cw2*s2b.y + cw3*s3b.y);
        hd[6] = __float2half(cw0*s0b.z + cw1*s1b.z + cw2*s2b.z + cw3*s3b.z);
        hd[7] = __float2half(cw0*s0b.w + cw1*s1b.w + cw2*s2b.w + cw3*s3b.w);

        const float a0 = s_alpha[0][r], a1 = s_alpha[1][r], a2 = s_alpha[2][r], a3 = s_alpha[3][r];
        tsq0 += a0 * (s0a.x*s0a.x + s0a.y*s0a.y + s0a.z*s0a.z + s0a.w*s0a.w + s0b.x*s0b.x + s0b.y*s0b.y + s0b.z*s0b.z + s0b.w*s0b.w);
        tsq1 += a1 * (s1a.x*s1a.x + s1a.y*s1a.y + s1a.z*s1a.z + s1a.w*s1a.w + s1b.x*s1b.x + s1b.y*s1b.y + s1b.z*s1b.z + s1b.w*s1b.w);
        tsq2 += a2 * (s2a.x*s2a.x + s2a.y*s2a.y + s2a.z*s2a.z + s2a.w*s2a.w + s2b.x*s2b.x + s2b.y*s2b.y + s2b.z*s2b.z + s2b.w*s2b.w);
        tsq3 += a3 * (s3a.x*s3a.x + s3a.y*s3a.y + s3a.z*s3a.z + s3a.w*s3a.w + s3b.x*s3b.x + s3b.y*s3b.y + s3b.z*s3b.z + s3b.w*s3b.w);

        acc0[0]=fmaf(a0,s0a.x,acc0[0]); acc0[1]=fmaf(a0,s0a.y,acc0[1]); acc0[2]=fmaf(a0,s0a.z,acc0[2]); acc0[3]=fmaf(a0,s0a.w,acc0[3]);
        acc0[4]=fmaf(a0,s0b.x,acc0[4]); acc0[5]=fmaf(a0,s0b.y,acc0[5]); acc0[6]=fmaf(a0,s0b.z,acc0[6]); acc0[7]=fmaf(a0,s0b.w,acc0[7]);
        acc1[0]=fmaf(a1,s1a.x,acc1[0]); acc1[1]=fmaf(a1,s1a.y,acc1[1]); acc1[2]=fmaf(a1,s1a.z,acc1[2]); acc1[3]=fmaf(a1,s1a.w,acc1[3]);
        acc1[4]=fmaf(a1,s1b.x,acc1[4]); acc1[5]=fmaf(a1,s1b.y,acc1[5]); acc1[6]=fmaf(a1,s1b.z,acc1[6]); acc1[7]=fmaf(a1,s1b.w,acc1[7]);
        acc2[0]=fmaf(a2,s2a.x,acc2[0]); acc2[1]=fmaf(a2,s2a.y,acc2[1]); acc2[2]=fmaf(a2,s2a.z,acc2[2]); acc2[3]=fmaf(a2,s2a.w,acc2[3]);
        acc2[4]=fmaf(a2,s2b.x,acc2[4]); acc2[5]=fmaf(a2,s2b.y,acc2[5]); acc2[6]=fmaf(a2,s2b.z,acc2[6]); acc2[7]=fmaf(a2,s2b.w,acc2[7]);
        acc3[0]=fmaf(a3,s3a.x,acc3[0]); acc3[1]=fmaf(a3,s3a.y,acc3[1]); acc3[2]=fmaf(a3,s3a.z,acc3[2]); acc3[3]=fmaf(a3,s3a.w,acc3[3]);
        acc3[4]=fmaf(a3,s3b.x,acc3[4]); acc3[5]=fmaf(a3,s3b.y,acc3[5]); acc3[6]=fmaf(a3,s3b.z,acc3[6]); acc3[7]=fmaf(a3,s3b.w,acc3[7]);
    }

    __shared__ float s_tsq[4][8], s_msq[4][8], s_gain[4];
    auto reduce_gain = [&](int s, const float (&ac)[8], float tsq) {
        float msq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) msq += ac[i] * ac[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tsq += __shfl_down_sync(0xFFFFFFFFu, tsq, off);
            msq += __shfl_down_sync(0xFFFFFFFFu, msq, off);
        }
        if ((tid & 31) == 0) {
            s_tsq[s][tid >> 5] = tsq;
            s_msq[s][tid >> 5] = msq;
        }
    };
    reduce_gain(0, acc0, tsq0);
    reduce_gain(1, acc1, tsq1);
    reduce_gain(2, acc2, tsq2);
    reduce_gain(3, acc3, tsq3);
    __syncthreads();
    if (tid < 4) {
        float tt = 0.0f, mt = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tt += s_tsq[tid][w]; mt += s_msq[tid][w]; }
        const float g = sqrtf(fmaxf(tt, 1e-12f) / fmaxf(mt, 1e-12f));
        s_gain[tid] = fminf(fmaxf(g, 1.0f), 2.2f);
    }
    __syncthreads();

    auto write_stream = [&](int s, const float (&ac)[8]) {
        const float g = s_gain[s];
        float* dst = coarse_out + (static_cast<size_t>(m) * 4 + s) * D + d0;
        *reinterpret_cast<float4*>(dst)     = make_float4(ac[0]*g, ac[1]*g, ac[2]*g, ac[3]*g);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(ac[4]*g, ac[5]*g, ac[6]*g, ac[7]*g);
    };
    write_stream(0, acc0);
    write_stream(1, acc1);
    write_stream(2, acc2);
    write_stream(3, acc3);
}

// ----------------------------------------------------------------------------
// Model constants the store kernels bake in, verbatim from nefon's ModelConfig
// (include/hyperfold_config.hpp): the Skip-KV writer must apply the same norms and
// RoPE base the adapter was trained against.
// ----------------------------------------------------------------------------
constexpr float kPhotonRmsNormEps    = 1e-6f;        // ModelConfig::RMS_NORM_EPS
constexpr float kPhotonQsaRopeTheta  = 10000000.0f; // ModelConfig::QSA_ROPE_THETA (NEOX, 1e7)
constexpr int   kPhotonQsaIdxOutDim  = 640;         // ModelConfig::QSA_IDX_OUT_DIM (raw K at cols 512..639)

#define PHOTON_CUBLAS_CHECK(call)                                                   \
    do {                                                                            \
        cublasStatus_t st__ = (call);                                              \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                       \
            throw std::runtime_error(std::string("PHOTON cuBLAS error ") +         \
                                     std::to_string(static_cast<int>(st__)) +      \
                                     " at " + __FILE__ + ":" +                      \
                                     std::to_string(__LINE__));                    \
        }                                                                           \
    } while (0)

// SiLU over FP16, in place -- the activation between the Skip-KV GEMMs (and the
// full chunker path's gate MLP). Verbatim from nefon.
__global__ __launch_bounds__(256)
void photon_silu_f16_inplace_kernel(half* __restrict__ x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __half2float(x[i]);
    x[i] = __float2half(v / (1.0f + __expf(-v)));
}

// GDN coarse jump-step gates -- Strata's stock formula with the adapter's
// corrections on top. Strata's stock gate (gdn_gates_kernel) is
// softplus(a + dt)[h] * ssm_a[h], and the GGUF weights are calibrated for it;
// nefon's formula (-exp(a_log) * softplus(a + dt_bias)) computes the same
// underlying gate from a differently-encoded weight, so the adapter's
// multiplicative jump-step correction applies to Strata's stock value directly:
//   gate = softplus(a + dt)[h] * ssm_a[h] * decay_mult[h]
//   beta = 1 - (1 - sigmoid(b + beta_bias[h])) ^ c_eff[h]
// (beta has no convention gap: sigmoid is sigmoid in both engines.) `ab` is
// Strata's interleaved [T, 2*HV] projection layout -- alpha at t*2*HV+h, beta at
// t*2*HV+HV+h, the same bytes the stock kernel reads.
__global__ __launch_bounds__(256)
void photon_gdn_gates_kernel(
    const float* __restrict__ ab,          // [T, 2*HV] interleaved alpha|beta
    const float* __restrict__ dt,          // [HV] ssm_dt.bias
    const float* __restrict__ ssm_a,       // [HV] ssm_a (gate scale; negative in the GGUF)
    const float* __restrict__ decay_mult,  // [HV] PHOTON coarse jump-step multiplier
    const float* __restrict__ beta_bias,   // [HV] PHOTON coarse write bias
    const float* __restrict__ c_eff,       // [HV] PHOTON closed-form multi-step exponent
    float* __restrict__ gate,              // [T, HV]
    float* __restrict__ beta,              // [T, HV]
    int64_t T, int64_t HV
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h] * decay_mult[h];
    const float bv = ab[t * 2 * HV + HV + h] + beta_bias[h];
    const float b1 = 1.0f / (1.0f + __expf(-bv));
    beta[i] = 1.0f - powf(fmaxf(1.0f - b1, 1e-6f), c_eff[h]);
}

// V write scale (nefon's gdn_scale_v_photon_kernel): post-conv, pre-sweep, each
// V head's v_head_dim columns scaled by v_scale[head]. V occupies the last
// C - v_start columns of the [M, C] post-conv buffer ([Q|K|V]).
__global__ __launch_bounds__(256)
void photon_gdn_scale_v_kernel(
    float* __restrict__ qkv_conv,        // [M, C]
    const float* __restrict__ v_scale,   // [HV]
    int64_t M, int64_t C, int64_t v_start, int64_t v_head_dim
) {
    const int64_t vdim = C - v_start;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * vdim) return;
    const int64_t t = idx / vdim, c = idx % vdim;
    const int64_t vh = c / v_head_dim;
    qkv_conv[t * C + v_start + c] *= v_scale[vh];
}

// The coarse C=8 GDN conv -- a drop-in for the stock gdn_conv (same buffer roles,
// FP32, one thread per channel walking the sequence), with the analytical
// chunk-averaged 2-tap causal convolution that replaces the 4-tap conv when
// sweeping coarse chunks (nefon's photon_coarse_c8 derivation):
//   (1/8) sum_{r=0..7} (w0 x_{8m+r-3} + w1 x_{8m+r-2} + w2 x_{8m+r-1} + w3 x_{8m+r})
//     = ((3 w0 + 2 w1 + w2)/8) * x_{m-1} + ((5 w0 + 6 w1 + 7 w2 + 8 w3)/8) * x_m
// where x_m is the coarse (already chunk-pooled) QKV value of chunk m. The first
// coarse chunk has no predecessor: its x_{m-1} is the exact pass's conv history
// (the mean of its three taps) -- the exact->coarse handoff. Like the stock kernel
// the 3-deep history is rolled and written back (the last three coarse qkv values),
// so the next window's chunk 0 seeds from this window's end. SiLU after, as stock.
__global__ __launch_bounds__(256)
void photon_gdn_coarse_conv_kernel(
    float* __restrict__ hist,       // [C, 3] conv history: in = exact-pass state (seeds chunk 0)
    const float* __restrict__ qkv,  // [T, C] coarse QKV projection (FP32)
    const float* __restrict__ w,    // [C, 4] model causal conv1d weights
    float* __restrict__ h,          // [T, C] post-conv+SiLU output (FP32)
    int64_t T, int64_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const float a_prev = (3.0f * w0 + 2.0f * w1 + w2) * 0.125f;
    const float a_curr = (5.0f * w0 + 6.0f * w1 + 7.0f * w2 + 8.0f * w3) * 0.125f;
    float v0 = hist[c * 3 + 0], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C + c];
        const float prev = (t > 0) ? qkv[(t - 1) * C + c] : (v0 + v1 + v2) * (1.0f / 3.0f);
        const float s = a_prev * prev + a_curr * x;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    hist[c * 3 + 0] = v0; hist[c * 3 + 1] = v1; hist[c * 3 + 2] = v2;
}

// HFP5 v3 Skip-KV prep (nefon photon_skip_v3_conv_diff_rmsnorm_kernel, verbatim):
// per exact token t of the window -- 4-tap causal conv over h_bar_2 + intra-chunk
// mean-differential + RMSNorm + phase-r (t & 7) norm/bias -- the Skip-KV MLP input.
__global__ __launch_bounds__(256)
void photon_skip_v3_conv_diff_rmsnorm_kernel(
    const half* __restrict__ h_bar_full, // [N_tok, 2048] FP16 full window
    const float* __restrict__ conv_w,    // [4, 2048] FP32 (t-3, t-2, t-1, t)
    const float* __restrict__ diff_w,    // [2048] FP32
    const float* __restrict__ norm_w8,   // [8, 2048] FP32
    const float* __restrict__ pos_b8,    // [8, 2048] FP32
    half* __restrict__ x_out,            // [T_tile, 2048] FP16
    int tile_offset,
    int T_tile
) {
    constexpr int D = 2048;
    const int lt = blockIdx.x;
    if (lt >= T_tile) return;
    const int tid = threadIdx.x;
    const int d0  = tid * 8;

    const int t  = tile_offset + lt;
    const int c0 = t & ~7;
    const int r  = t & 7;

    auto load8 = [&](int pos, float (&dst)[8]) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(h_bar_full + static_cast<size_t>(pos) * D + d0));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
        dst[0]=f0.x; dst[1]=f0.y; dst[2]=f1.x; dst[3]=f1.y;
        dst[4]=f2.x; dst[5]=f2.y; dst[6]=f3.x; dst[7]=f3.y;
    };

    float cmean[8] = {0,0,0,0,0,0,0,0};
    float cur_h[8];
    for (int j = 0; j < 8; ++j) {
        float tmp[8];
        load8(c0 + j, tmp);
        if (j == r) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) cur_h[i] = tmp[i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) cmean[i] += tmp[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) cmean[i] *= 0.125f;

    float hm3[8], hm2[8], hm1[8];
    load8((t >= 3) ? (t - 3) : 0, hm3);
    load8((t >= 2) ? (t - 2) : 0, hm2);
    load8((t >= 1) ? (t - 1) : 0, hm1);

    float u[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = d0 + i;
        const float cv = conv_w[0 * D + d] * hm3[i]
                       + conv_w[1 * D + d] * hm2[i]
                       + conv_w[2 * D + d] * hm1[i]
                       + conv_w[3 * D + d] * cur_h[i];
        const float val = cur_h[i] + diff_w[d] * (cur_h[i] - cmean[i]) + cv;
        u[i] = val;
        sq += val * val;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + kPhotonRmsNormEps);
    }
    __syncthreads();
    const float inv = s_red[0];

    const float* nw = norm_w8 + static_cast<size_t>(r) * D + d0;
    const float* pb = pos_b8  + static_cast<size_t>(r) * D + d0;
    half* dst = x_out + static_cast<size_t>(lt) * D + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = __float2half(u[i] * inv * nw[i] + pb[i]);
    }
}

// Fuse causally-interpolated K_coarse_raw + dK[t], apply the EXACT k_norm_p1 and
// exact position-(base+t) NEOX RoPE-64, quantize per-32-group INT8 K & V, and write
// into VRAM or Tier-2 cold KV (nefon photon_skip_kv_fuse_quant_store_kernel, verbatim
// except the ModelConfig constants moved to the kPhoton* names above).
// Grid: (T_tile, 2 KV-heads), 256 threads/CTA.
__global__ __launch_bounds__(256)
void photon_skip_kv_fuse_quant_store_kernel(
    const float* __restrict__ k_coarse_raw, // [M_c, 512]
    const float* __restrict__ v_coarse,     // [M_c, 512]
    const float* __restrict__ skip_out,     // [T_tile, 1152] (0..511 dK, 512..1023 dV, 1024..1151 dIdxK)
    const float* __restrict__ k_norm_p1,    // [256]
    const float* __restrict__ coarse_alpha, // optional [8, 3] causal left-chunk interp weights (K, V, IdxK)
    int8_t* __restrict__ vram_k,            // [vram_cap, 2, 256]
    int8_t* __restrict__ vram_v,            // [vram_cap, 2, 256]
    half* __restrict__ vram_ks,             // [vram_cap, 2, 8]
    half* __restrict__ vram_vs,             // [vram_cap, 2, 8]
    int vram_cap,
    int8_t* __restrict__ t2_k,              // optional Tier-2 mapped [cold_max, 2, 256]
    int8_t* __restrict__ t2_v,
    half* __restrict__ t2_ks,
    half* __restrict__ t2_vs,
    int t2_cap,
    int base_token_pos,
    int tile_token_offset,
    int T_tile
) {
    constexpr int D = 256;
    constexpr int R = 64;
    constexpr int HALF_R = 32;
    const int lt = blockIdx.x; // 0..T_tile-1
    const int h  = blockIdx.y; // 0..1
    if (lt >= T_tile) return;
    const int d   = threadIdx.x; // 0..255
    const int grp = d >> 5;
    const int lane = d & 31;

    const int rel_t  = tile_token_offset + lt;
    const int m      = rel_t >> 3; // chunk index in 0..M_c-1
    const int m_prev = (m > 0) ? (m - 1) : 0;
    const int r      = rel_t & 7;
    const int pos    = base_token_pos + rel_t;

    const float ak = coarse_alpha ? coarse_alpha[r * 3 + 0] : 1.0f;
    const float av = coarse_alpha ? coarse_alpha[r * 3 + 1] : 1.0f;
    const float kc = (1.0f - ak) * k_coarse_raw[static_cast<size_t>(m_prev) * 512 + h * D + d]
                   + ak          * k_coarse_raw[static_cast<size_t>(m)      * 512 + h * D + d];
    const float vc = (1.0f - av) * v_coarse[static_cast<size_t>(m_prev) * 512 + h * D + d]
                   + av          * v_coarse[static_cast<size_t>(m)      * 512 + h * D + d];

    const float kv = kc + skip_out[static_cast<size_t>(lt) * 1152 + h * D + d];
    const float vv = vc + skip_out[static_cast<size_t>(lt) * 1152 + 512 + h * D + d];

    // Exact k_norm (+1.0)
    float sq = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    __shared__ float s_k[R];
    if (lane == 0) s_red[grp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + kPhotonRmsNormEps);
    }
    __syncthreads();

    float kn = kv * s_red[0] * k_norm_p1[d];
    if (d < R) s_k[d] = kn;
    __syncthreads();
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float inv_freq = powf(kPhotonQsaRopeTheta, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(float(pos) * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }

    float k_amax = fabsf(kn);
    float v_amax = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0xFFFFFFFFu, k_amax, off));
        v_amax = fmaxf(v_amax, __shfl_xor_sync(0xFFFFFFFFu, v_amax, off));
    }
    const float ks = fmaxf(k_amax / 127.0f, 1e-8f);
    const float vs = fmaxf(v_amax / 127.0f, 1e-8f);
    const int8_t kq = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kn / ks, -127.0f), 127.0f)));
    const int8_t vq = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / vs, -127.0f), 127.0f)));

    if (pos < vram_cap) {
        const size_t dst = (static_cast<size_t>(pos) * 2 + h) * D + d;
        vram_k[dst] = kq;
        vram_v[dst] = vq;
        if (lane == 0) {
            const size_t sc = (static_cast<size_t>(pos) * 2 + h) * 8 + grp;
            vram_ks[sc] = __float2half(ks);
            vram_vs[sc] = __float2half(vs);
        }
    } else if (t2_k != nullptr && (pos - vram_cap) < t2_cap) {
        const int cpos = pos - vram_cap;
        const size_t dst = (static_cast<size_t>(cpos) * 2 + h) * D + d;
        t2_k[dst] = kq;
        t2_v[dst] = vq;
        if (lane == 0) {
            const size_t sc = (static_cast<size_t>(cpos) * 2 + h) * 8 + grp;
            t2_ks[sc] = __float2half(ks);
            t2_vs[sc] = __float2half(vs);
        }
    }
}

// Pool every 4 consecutive exact tokens' idx_k_raw = idx_k_coarse[t/8] + dIdxK[t],
// apply the exact idx_k_norm_p1 + NEOX RoPE at the block-start position 4*b, and
// write FP16 to idx_pool[b] (nefon photon_skip_idx_pool_store_kernel, verbatim
// except the ModelConfig constants). Grid: T_tile / 4 blocks, 128 threads/CTA.
__global__ __launch_bounds__(128)
void photon_skip_idx_pool_store_kernel(
    const float* __restrict__ idx_qk_coarse, // [M_c, 640] (raw K at cols 512..639)
    const float* __restrict__ skip_out,      // [T_tile, 1152] (dIdxK at cols 1024..1151)
    const float* __restrict__ idx_k_norm_p1, // [128]
    const float* __restrict__ coarse_alpha,  // optional [8, 3] causal left-chunk interp weights
    half* __restrict__ vram_idx_pool,        // [vram_blocks, 128]
    int vram_blocks,
    half* __restrict__ t2_idx_pool,          // optional [t2_blocks, 128]
    int t2_blocks,
    int base_token_pos,
    int tile_token_offset,
    int num_tile_blocks
) {
    constexpr int D = 128;
    constexpr int R = 64;
    constexpr int HALF_R = 32;
    const int lb = blockIdx.x;
    if (lb >= num_tile_blocks) return;
    const int d = threadIdx.x; // 0..127

    const int lt0    = lb * 4;
    const int rel_t  = tile_token_offset + lt0;
    const int m      = rel_t >> 3; // all 4 tokens belong to the same 8-token chunk m!
    const int m_prev = (m > 0) ? (m - 1) : 0;
    const int r0     = rel_t & 7;  // 0 or 4
    const int blk    = (base_token_pos + rel_t) >> 2;

    const float ai = coarse_alpha
        ? 0.25f * (coarse_alpha[(r0 + 0) * 3 + 2] + coarse_alpha[(r0 + 1) * 3 + 2]
                 + coarse_alpha[(r0 + 2) * 3 + 2] + coarse_alpha[(r0 + 3) * 3 + 2])
        : 1.0f;
    const float base_k = (1.0f - ai) * idx_qk_coarse[static_cast<size_t>(m_prev) * kPhotonQsaIdxOutDim + 512 + d]
                       + ai          * idx_qk_coarse[static_cast<size_t>(m)      * kPhotonQsaIdxOutDim + 512 + d];
    float avg = base_k + 0.25f * (
        skip_out[static_cast<size_t>(lt0 + 0) * 1152 + 1024 + d] +
        skip_out[static_cast<size_t>(lt0 + 1) * 1152 + 1024 + d] +
        skip_out[static_cast<size_t>(lt0 + 2) * 1152 + 1024 + d] +
        skip_out[static_cast<size_t>(lt0 + 3) * 1152 + 1024 + d]);

    float sq = avg * avg;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[4];
    __shared__ float s_k[R];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + kPhotonRmsNormEps);
    }
    __syncthreads();

    float kn = avg * s_red[0] * idx_k_norm_p1[d];
    if (d < R) s_k[d] = kn;
    __syncthreads();
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float start_pos = float(blk * 4);
        const float inv_freq = powf(kPhotonQsaRopeTheta, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(start_pos * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }

    if (blk < vram_blocks) {
        vram_idx_pool[static_cast<size_t>(blk) * D + d] = __float2half(kn);
    } else if (t2_idx_pool != nullptr && (blk - vram_blocks) < t2_blocks) {
        t2_idx_pool[static_cast<size_t>(blk - vram_blocks) * D + d] = __float2half(kn);
    }
}
}  // namespace

// ----------------------------------------------------------------------------
// .hfp loader. Blob order and sizes are the file format -- do not reorder.
// ----------------------------------------------------------------------------
void PhotonAdapterWeights::load(const std::string& hfp_path, cudaStream_t stream) {
    std::ifstream f(hfp_path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open PHOTON adapter file: " + hfp_path);

    f.read(reinterpret_cast<char*>(&hdr), sizeof(PhotonHeader));
    if (!f) throw std::runtime_error("Truncated .hfp header in " + hfp_path);
    const bool is_hfp4 = (std::memcmp(hdr.magic, "HFP4", 4) == 0 && hdr.version == 1);
    const bool is_hfp5 = (std::memcmp(hdr.magic, "HFP5", 4) == 0 && hdr.version == 2);
    if (!is_hfp4 && !is_hfp5) {
        throw std::runtime_error("Invalid PHOTON .hfp header in " + hfp_path);
    }
    // The format is built for the q4_lite shape; refuse a file that disagrees (the arrays below
    // are sized by the constants, and a wrong-model adapter would silently mis-shape tensors).
    auto require = [&](uint32_t got, uint32_t want, const char* what) {
        if (got != want) {
            throw std::runtime_error(std::string("PHOTON .hfp shape mismatch (") + what + ": file " +
                                     std::to_string(got) + ", q4_lite needs " + std::to_string(want) + ")");
        }
    };
    require(hdr.hidden_size, 2048, "hidden_size");
    require(hdr.num_streams, 4, "num_streams");
    require(hdr.compress_factor, 8, "compress_factor");
    require(hdr.chunk_gate_dim, 256, "chunk_gate_dim");
    require(hdr.chunk_refine_dim, 512, "chunk_refine_dim");
    require(hdr.skip_out_dim, 1152, "skip_out_dim");
    require(hdr.num_gdn_layers, static_cast<uint32_t>(kPhotonNumGdnLayers), "num_gdn_layers");
    require(hdr.num_qsa_layers, static_cast<uint32_t>(kPhotonNumQsaLayers), "num_qsa_layers");
    if (hdr.skip_hidden_dim != 1024 && hdr.skip_hidden_dim != 1536 && hdr.skip_hidden_dim != 2048) {
        throw std::runtime_error("PHOTON .hfp skip_hidden_dim " + std::to_string(hdr.skip_hidden_dim) +
                                 " not in {1024, 1536, 2048}");
    }

    std::vector<uint8_t> tmp;
    bool any_nonzero_chunker_mlp = false;
    auto check_nonzero = [&](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (p[i] != 0) { any_nonzero_chunker_mlp = true; return; }
        }
    };
    auto read_gpu = [&](size_t bytes, const char* tag, bool inspect_zero = false) -> void* {
        tmp.resize(bytes);
        f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(bytes));
        if (!f) throw std::runtime_error(std::string("Truncated .hfp file reading ") + tag);
        if (inspect_zero && !any_nonzero_chunker_mlp) check_nonzero(tmp.data(), bytes);
        void* d_ptr = nullptr;
        PHOTON_CUDA_CHECK(cudaMalloc(&d_ptr, bytes));
        owned_.push_back(d_ptr);
        PHOTON_CUDA_CHECK(cudaMemcpyAsync(d_ptr, tmp.data(), bytes, cudaMemcpyHostToDevice, stream));
        total_vram_bytes += bytes;
        return d_ptr;
    };
    auto load_f32 = [&](size_t n, const char* tag) -> const float* {
        return static_cast<const float*>(read_gpu(n * sizeof(float), tag, false));
    };
    auto load_f16 = [&](size_t n, const char* tag, bool inspect_zero = false) -> const half* {
        return static_cast<const half*>(read_gpu(n * sizeof(half), tag, inspect_zero));
    };
    auto alloc_const_f32 = [&](const std::vector<float>& vals, const char* tag) -> const float* {
        const size_t bytes = vals.size() * sizeof(float);
        void* d_ptr = nullptr;
        PHOTON_CUDA_CHECK(cudaMalloc(&d_ptr, bytes));
        owned_.push_back(d_ptr);
        PHOTON_CUDA_CHECK(cudaMemcpyAsync(d_ptr, vals.data(), bytes, cudaMemcpyHostToDevice, stream));
        total_vram_bytes += bytes;
        return static_cast<const float*>(d_ptr);
    };

    const size_t H  = hdr.hidden_size;      // 2048
    const size_t S  = hdr.num_streams;      // 4
    const size_t C  = hdr.compress_factor;  // 8
    const size_t GD = hdr.chunk_gate_dim;   // 256
    const size_t RD = hdr.chunk_refine_dim; // 512
    const size_t SH = hdr.skip_hidden_dim;  // 1024 or 1536
    const size_t SO = hdr.skip_out_dim;     // 1152

    // 1. Post-L2 Chunker
    collapse_w    = load_f32(S, "ph_collapse_w");
    gate_norm_w   = load_f32(H, "ph_gate_norm");
    gate_w1       = load_f16(GD * H, "ph_gate_w1", true);
    gate_w2       = load_f16(S * GD, "ph_gate_w2", true);
    gate_pos_bias = load_f32(S * C, "ph_gate_pbias");
    for (int s = 0; s < 4; ++s) {
        refine_norm_w[s] = load_f32(H, "ph_ref_norm");
        refine_down[s]   = load_f16(RD * H, "ph_ref_down", true);
        refine_up[s]     = load_f16(H * RD, "ph_ref_up", true);
    }
    chunker_fast_rmspool = !any_nonzero_chunker_mlp;

    // 2. 30x GDN Coarse Jump-Step Gates (entries 0..2 unused: L0..L2 are exact 1x!)
    const std::vector<float> default_ceff_one(kPhotonGdnVHeads, 1.0f);
    const std::vector<float> default_ceff_c8(kPhotonGdnVHeads, 4.4f);
    for (int l = 0; l < kPhotonNumGdnLayers; ++l) {
        gdn_gates[l].decay_mult = load_f32(kPhotonGdnVHeads, "ph_gdn_dmult");
        gdn_gates[l].beta_bias  = load_f32(kPhotonGdnVHeads, "ph_gdn_bbias");
        gdn_gates[l].v_scale    = load_f32(kPhotonGdnVHeads, "ph_gdn_vsc");
        if (is_hfp5) {
            gdn_gates[l].c_eff  = load_f32(kPhotonGdnVHeads, "ph_gdn_ceff");
        } else {
            gdn_gates[l].c_eff  = alloc_const_f32((l < 3) ? default_ceff_one : default_ceff_c8, "ph_gdn_ceff");
        }
    }

    // 3. 10x QSA Layer-2 Skip-KV MLPs (HFP4 pointwise or HFP5 Causal-Conv + Chunk-Diff + Causal-Interp!)
    for (int q = 0; q < kPhotonNumQsaLayers; ++q) {
        if (is_hfp5) {
            qsa_skip[q].norm_w       = load_f32(C * H, "ph_skip_norm8");
            qsa_skip[q].pos_bias     = load_f32(C * H, "ph_skip_pbias8");
            qsa_skip[q].conv_w       = load_f32(4 * H, "ph_skip_conv4");
            qsa_skip[q].diff_w       = load_f32(H,     "ph_skip_diffw");
            qsa_skip[q].coarse_alpha = load_f32(C * 3, "ph_skip_calpha");
            qsa_skip[q].w1           = load_f16(SH * H,  "ph_skip_w1");
            qsa_skip[q].w2           = load_f16(SO * SH, "ph_skip_w2");
            qsa_skip[q].skip_hidden  = static_cast<int>(SH);
            qsa_skip[q].is_v3        = true;
        } else {
            qsa_skip[q].norm_w       = load_f32(H, "ph_skip_norm");
            qsa_skip[q].w1           = load_f16(SH * H,  "ph_skip_w1");
            qsa_skip[q].w2           = load_f16(SO * SH, "ph_skip_w2");
            qsa_skip[q].skip_hidden  = static_cast<int>(SH);
            qsa_skip[q].is_v3        = false;
        }
    }

    PHOTON_CUDA_CHECK(cudaStreamSynchronize(stream));
    loaded = true;

    std::fprintf(stderr,
                 "[PHOTON] Loaded Post-L2 %s C=%u adapter from %s: %.2f MiB VRAM (fast_rmspool=%d)\n",
                 is_hfp5 ? "v3 (HFP5)" : "v2 (HFP4)",
                 hdr.compress_factor, hfp_path.c_str(),
                 double(total_vram_bytes) / (1024.0 * 1024.0),
                 chunker_fast_rmspool ? 1 : 0);
}

void PhotonAdapterWeights::free_all() {
    for (void* p : owned_) {
        if (p) cudaFree(p);
    }
    owned_.clear();
    loaded = false;
    chunker_fast_rmspool = false;
    collapse_w = gate_norm_w = nullptr;
    gate_w1 = gate_w2 = nullptr;
    gate_pos_bias = nullptr;
    for (int s = 0; s < 4; ++s) { refine_norm_w[s] = nullptr; refine_down[s] = nullptr; refine_up[s] = nullptr; }
    for (int l = 0; l < kPhotonNumGdnLayers; ++l) gdn_gates[l] = PhotonGdnLayerGate{};
    for (int q = 0; q < kPhotonNumQsaLayers; ++q) qsa_skip[q] = PhotonQsaSkipLayer{};
    hdr = PhotonHeader{};
    total_vram_bytes = 0;
}

// ----------------------------------------------------------------------------
// Chunker launcher (fused fast path only on this branch).
// ----------------------------------------------------------------------------
void launch_photon_chunk_post_l2(
    const float* d_streams_in,
    const PhotonAdapterWeights& ph,
    half* d_h_bar_out,
    float* d_coarse_streams_out,
    void* d_scratch,
    cublasHandle_t cublas,
    int N_sub,
    cudaStream_t stream)
{
    (void)d_scratch;   // the fused path needs no scratch; kept for the full path
    (void)cublas;      // the fused path runs no GEMMs; kept for the full path
    if (!ph.loaded) throw std::runtime_error("launch_photon_chunk_post_l2: adapter not loaded");
    if (N_sub <= 0 || (N_sub % 8) != 0) {
        throw std::runtime_error("launch_photon_chunk_post_l2: N_sub must be a positive multiple of 8");
    }
    if (!ph.chunker_fast_rmspool) {
        throw std::runtime_error(
            "launch_photon_chunk_post_l2: this adapter carries the gate/refine MLPs; the full "
            "chunker path is not ported on this branch (the production HFP5 v3 adapter is "
            "fast_rmspool=1 and uses the fused kernel)");
    }
    const int M_c = N_sub / 8;
    photon_collapse_and_rmspool_c8_fused_kernel<<<M_c, 256, 0, stream>>>(
        d_streams_in, ph.collapse_w, ph.gate_pos_bias, d_h_bar_out, d_coarse_streams_out, M_c);
    PHOTON_CUDA_CHECK(cudaPeekAtLastError());
}

// ----------------------------------------------------------------------------
// GDN coarse-sweep launchers (the call sites of nefon's gated_deltanet_verify.cu,
// adapted to Strata's GDN buffers: FP32, the interleaved [T, 2*HV] a/b projection
// layout, and the geometry passed in from the loaded model). The coarse sweep runs
// L3..L39's GDN layers on M_c coarse chunks.
// ----------------------------------------------------------------------------

// One coarse GDN step's decay/write gates: Strata's stock formula (softplus(a + dt)
// * ssm_a -- the GGUF weights are calibrated for it) with the adapter's per-head
// multiplicative jump-step correction on top, and beta = 1 - (1 - sigmoid(b +
// beta_bias)) ^ c_eff.
void launch_photon_gdn_gates(
    const float* ab, const float* dt, const float* ssm_a,
    const PhotonGdnLayerGate& gate,
    float* gate_out, float* beta_out,
    int64_t T, int64_t hv, cudaStream_t stream)
{
    if (T <= 0) return;
    photon_gdn_gates_kernel<<<static_cast<int>((T * hv + 255) / 256), 256, 0, stream>>>(
        ab, dt, ssm_a, gate.decay_mult, gate.beta_bias, gate.c_eff, gate_out, beta_out, T, hv);
    PHOTON_CUDA_CHECK(cudaPeekAtLastError());
}

// Post-conv, pre-sweep per-V-head value write scale (the last C - v_start columns).
void launch_photon_gdn_scale_v(
    float* qkv_conv, const float* v_scale, int64_t M,
    int64_t c_channels, int64_t v_start, int64_t v_head_dim, cudaStream_t stream)
{
    if (M <= 0) return;
    const int64_t vdim = c_channels - v_start;
    photon_gdn_scale_v_kernel<<<static_cast<int>((M * vdim + 255) / 256), 256, 0, stream>>>(
        qkv_conv, v_scale, M, c_channels, v_start, v_head_dim);
    PHOTON_CUDA_CHECK(cudaPeekAtLastError());
}

// The analytical chunk-averaged 2-tap causal conv over the coarse QKV sequence: a
// drop-in for the stock gdn_conv (same buffer roles, FP32); hist seeds coarse chunk
// 0 from the exact pass's conv state and carries to the next window in place.
void launch_photon_coarse_conv(
    float* hist, const float* qkv, const float* conv_w, float* h,
    int64_t T, int64_t c_channels, cudaStream_t stream)
{
    if (T <= 0) return;
    photon_gdn_coarse_conv_kernel<<<static_cast<int>((c_channels + 127) / 128), 128, 0, stream>>>(
        hist, qkv, conv_w, h, T, c_channels);
    PHOTON_CUDA_CHECK(cudaPeekAtLastError());
}

// ----------------------------------------------------------------------------
// Mode A Skip-KV writer (nefon launch_photon_skip_kv_write_mode_a). Strata
// adaptation: the destination pools come in as a plain description (PhotonSkipKvPool)
// instead of nefon's QsaPagedKvCache/Tier2ColdKvPool types -- WP2 fills it from
// Strata's QSA state. Per-layer carving and the tiling (T_TILE keeps scratch at or
// under 48 MiB) are nefon's.
// ----------------------------------------------------------------------------
void launch_photon_skip_kv_write_mode_a(
    const float* k_coarse_raw,      // [M_c, 512] FP32
    const float* v_coarse,          // [M_c, 512] FP32
    const float* idx_qk_coarse,     // [M_c, 640] FP32 (raw K at cols 512..639)
    const half* h_bar_2,            // [8*M_c, 2048] FP16
    const PhotonQsaSkipLayer& skip,
    const float* k_norm_p1,         // [256] model QSA K-norm weights (exact form)
    const float* idx_k_norm_p1,     // [128] model QSA indexer K-norm weights
    const PhotonSkipKvPool& pool,
    int qsa_ord,
    int base_token_pos,             // exact starting token position (multiple of 8)
    int M_c,
    void* d_scratch,                // >= 48 MiB
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (!skip.is_v3) {
        throw std::runtime_error(
            "launch_photon_skip_kv_write_mode_a: this branch ports the HFP5 (v3) prep only");
    }
    const int N_tok = M_c * 8;
    const int SH = skip.skip_hidden;
    const int T_TILE = (SH > 1024) ? 1024 : 2048; // multiple of 8 & 4; stays <= 24 MiB per buffer!
    // Bump offsets into d_scratch (nefon's ScratchBumpAllocator, inlined; every offset
    // is a whole-MiB multiple, so the float buffer lands 256-aligned like nefon's).
    half*  d_xn       = reinterpret_cast<half*>(d_scratch);
    half*  d_mid      = d_xn + static_cast<size_t>(T_TILE) * 2048;
    float* d_skip_out = reinterpret_cast<float*>(d_mid + static_cast<size_t>(T_TILE) * SH);

    int8_t* vram_k   = pool.k_int8  + static_cast<size_t>(qsa_ord) * pool.l_kv_stride;
    int8_t* vram_v   = pool.v_int8  + static_cast<size_t>(qsa_ord) * pool.l_kv_stride;
    half*   vram_ks  = pool.k_scale + static_cast<size_t>(qsa_ord) * pool.l_sc_stride;
    half*   vram_vs  = pool.v_scale + static_cast<size_t>(qsa_ord) * pool.l_sc_stride;
    half*   vram_idx = pool.idx_pool + static_cast<size_t>(qsa_ord) * pool.l_idx_stride;

    const bool has_t2 = (pool.t2_k != nullptr) && (pool.t2_cap > 0);
    int8_t* t2_k   = has_t2 ? pool.t2_k  + static_cast<size_t>(qsa_ord) * pool.t2_cap * 2 * 256 : nullptr;
    int8_t* t2_v   = has_t2 ? pool.t2_v  + static_cast<size_t>(qsa_ord) * pool.t2_cap * 2 * 256 : nullptr;
    half*   t2_ks  = has_t2 ? pool.t2_ks + static_cast<size_t>(qsa_ord) * pool.t2_cap * 2 * 8 : nullptr;
    half*   t2_vs  = has_t2 ? pool.t2_vs + static_cast<size_t>(qsa_ord) * pool.t2_cap * 2 * 8 : nullptr;
    half*   t2_idx = has_t2 ? pool.t2_idx + static_cast<size_t>(qsa_ord) * pool.t2_blocks * 128 : nullptr;
    const int t2_cap = has_t2 ? pool.t2_cap : 0;
    const int t2_blocks = has_t2 ? pool.t2_blocks : 0;

    cublasSetStream(cublas, stream);
    const float one = 1.0f, zero = 0.0f;

    for (int off = 0; off < N_tok; off += T_TILE) {
        const int cur = std::min(T_TILE, N_tok - off);

        // HFP5 prep: 4-tap causal conv + intra-chunk mean-differential + phase-r RMSNorm.
        photon_skip_v3_conv_diff_rmsnorm_kernel<<<cur, 256, 0, stream>>>(
            h_bar_2, skip.conv_w, skip.diff_w, skip.norm_w, skip.pos_bias, d_xn, off, cur);

        PHOTON_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     SH, cur, 2048,
                     &one, skip.w1, CUDA_R_16F, 2048,
                     d_xn, CUDA_R_16F, 2048,
                     &zero, d_mid, CUDA_R_16F, SH,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        const size_t mid_n = static_cast<size_t>(cur) * SH;
        photon_silu_f16_inplace_kernel<<<(mid_n + 255) / 256, 256, 0, stream>>>(d_mid, mid_n);

        PHOTON_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     1152, cur, SH,
                     &one, skip.w2, CUDA_R_16F, SH,
                     d_mid, CUDA_R_16F, SH,
                     &zero, d_skip_out, CUDA_R_32F, 1152,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        const float* c_alpha = skip.coarse_alpha;
        photon_skip_kv_fuse_quant_store_kernel<<<dim3(cur, 2), 256, 0, stream>>>(
            k_coarse_raw, v_coarse, d_skip_out, k_norm_p1, c_alpha,
            vram_k, vram_v, vram_ks, vram_vs, pool.max_tokens,
            t2_k, t2_v, t2_ks, t2_vs, t2_cap,
            base_token_pos, off, cur);

        photon_skip_idx_pool_store_kernel<<<cur / 4, 128, 0, stream>>>(
            idx_qk_coarse, d_skip_out, idx_k_norm_p1, c_alpha,
            vram_idx, pool.vram_blocks, t2_idx, t2_blocks,
            base_token_pos, off, cur / 4);
    }
    PHOTON_CUDA_CHECK(cudaPeekAtLastError());
}
}  // namespace strata::kernels