// src/q4lite/q4_batch_bw.cu - Blackwell sm_120 Single-Stream Graph-Capturable Batched Serving (Defect B8 Fix).
#include "q4_batch_bw.hpp"
#include "q4_qsa_bw.hpp"
#include "q4_sealkv_bw.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#else
#include <hip/hip_fp16.h>
#endif

namespace strata::q4lite::gpu {
namespace K = strata::kernels;
namespace {

constexpr int kS = 128;
constexpr int kRG = 4;
constexpr int kRPG = kS / kRG;  // 32 rows per thread
constexpr float kEps = 1e-6f;

// =====================================================================================================================
// 1. Single-Launch Batched GDN (Replaces 3 * B launches + 8-thread fork/join per GDN layer!)
//    Bit-for-bit identical arithmetic to fused_gdn.cu + q4_gdn.cu gates_kernel.
// =====================================================================================================================

// Grid: (B, C / 128 + 1), Block: 128.
// blockIdx.y < C / 128: conv4 + silu + L2-norm + in-place hist shift for slot d_slot_idx[r].
// blockIdx.y == C / 128: gate & beta for all HV heads of row r.
__global__ void __launch_bounds__(kS)
k_bw_gdn_batch_conv_gates(float* const* __restrict__ d_hist_tab, const int32_t* __restrict__ d_slot_idx,
                          const float* __restrict__ qkv, const float* __restrict__ conv_w,
                          const float* __restrict__ a, const float* __restrict__ b,
                          const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                          float* __restrict__ h_out, float* __restrict__ gate_out, float* __restrict__ beta_out,
                          int C, int qk_heads, int hv, float eps) {
    const int r = static_cast<int>(blockIdx.x);
    const int blk = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int n_conv_blks = C / kS;

    if (blk == n_conv_blks) {
        if (tid < hv) {
            const size_t idx = static_cast<size_t>(r) * hv + tid;
            const float v = a[idx] + dt_bias[tid];
            const float sp = v > 20.0f ? v : log1pf(expf(v));
            gate_out[idx] = sp * ssm_a[tid];
            beta_out[idx] = 1.0f / (1.0f + expf(-b[idx]));
        }
        return;
    }

    __shared__ float part[kS / 32];
    const int slot = d_slot_idx[r];
    float* hist = d_hist_tab[slot];
    const int c = blk * kS + tid;
    const float* qkv_r = qkv + static_cast<size_t>(r) * C;
    const float v0 = hist[c * 3 + 0];
    const float v1 = hist[c * 3 + 1];
    const float v2 = hist[c * 3 + 2];
    const float x  = qkv_r[c];
    const float sum = v0 * conv_w[c * 4 + 0] + v1 * conv_w[c * 4 + 1] + v2 * conv_w[c * 4 + 2] + x * conv_w[c * 4 + 3];
    hist[c * 3 + 0] = v1;
    hist[c * 3 + 1] = v2;
    hist[c * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if (blk < qk_heads) {
        float sq = y * y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((tid & 31) == 0) part[tid >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h_out[static_cast<size_t>(r) * C + c] = y;
}

// Grid: (HV, B), Block: (128, 4) = 512 threads.
// Bit-for-bit identical recurrence & RMSNorm+sigmoid(z) to strata::kernels::fused_gdn_step_norm!
__global__ void __launch_bounds__(kS * kRG)
k_bw_gdn_batch_step_norm(float* const* __restrict__ d_S_tab, const int32_t* __restrict__ d_slot_idx,
                         const float* __restrict__ h_all, const float* __restrict__ gate_all,
                         const float* __restrict__ beta_all, const float* __restrict__ z_all,
                         const float* __restrict__ gamma, float eps, float* __restrict__ y_all,
                         int C, int h_k, int h_v) {
    __shared__ float sk[kS], sq[kS];
    __shared__ float red_kv[kRG][kS];
    __shared__ float red_o[kRG][kS];
    __shared__ float wsum[kS * kRG / 32];

    const int head = static_cast<int>(blockIdx.x);
    const int row  = static_cast<int>(blockIdx.y);
    const int col  = threadIdx.x;   // 0..127
    const int rg   = threadIdx.y;   // 0..3
    const int tid  = rg * kS + col;
    const int qh   = STRATA_GDN_QH(head, h_k, h_v);

    const int slot = d_slot_idx[row];
    float* state = d_S_tab[slot];
    const float* hr = h_all + static_cast<size_t>(row) * C;
    const float* q  = hr;
    const float* k  = hr + static_cast<size_t>(h_k) * kS;
    const float* v  = hr + static_cast<size_t>(2 * h_k) * kS;
    const float* gate = gate_all + static_cast<size_t>(row) * h_v;
    const float* beta = beta_all + static_cast<size_t>(row) * h_v;
    const float* z    = z_all + static_cast<size_t>(row) * h_v * kS;
    float* y          = y_all + static_cast<size_t>(row) * h_v * kS;

    if (tid < kS) { sk[tid] = k[qh * kS + tid]; sq[tid] = q[qh * kS + tid]; }
    float s[kRPG];
    float* base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
#pragma unroll
    for (int r = 0; r < kRPG; ++r) s[r] = base[r * row_stride];
    __syncthreads();

    const float raw_g = gate[head];
    const float g = isfinite(raw_g) ? expf(raw_g > 0.0f ? 0.0f : raw_g) : 0.0f;
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[rg * kRPG + r], kv);
    red_kv[rg][col] = kv;
    __syncthreads();

    const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
    const float delta = (v[head * kS + col] - g * kv_col) * beta[head];
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < kRPG; ++r) {
        const float s_next = fmaf(g, s[r], sk[rg * kRPG + r] * delta);
        s[r] = isfinite(s_next) ? s_next : 0.0f;
        o = fmaf(s[r], sq[rg * kRPG + r], o);
        base[r * row_stride] = s[r];
    }
    red_o[rg][col] = o;
    __syncthreads();

    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf(static_cast<float>(kS));
        sq_part = oc * oc;
    }
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();

    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
        const float zz = z[head * kS + col];
        y[head * kS + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
}

// =====================================================================================================================
// 2. Single-Launch Batched PLE Conv + History Update (Replaces B launches!)
// =====================================================================================================================

__global__ void __launch_bounds__(256)
k_bw_ple_conv_batch(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn,
                    const float* __restrict__ w, float* const* __restrict__ d_hist_tab,
                    const int32_t* __restrict__ d_slot_idx, int ch, int K, int dil) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r = static_cast<int>(blockIdx.y);
    if (c >= ch) return;
    const int H = (K - 1) * dil;
    float* hist = d_hist_tab[d_slot_idx[r]];
    const size_t at = static_cast<size_t>(r) * ch + c;
    const float cur_gvn = gvn[at];

    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = -(K - 1 - j) * dil;
        const float x = (src == 0) ? cur_gvn : hist[static_cast<size_t>(c) * H + (H + src)];
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const float silu = acc / (1.0f + expf(-acc));
    h[at] += gv[at] + silu;

    // Shift history left by 1 and append cur_gvn (in place, distinct slots per row!)
    for (int k = 0; k + 1 < H; ++k) {
        hist[static_cast<size_t>(c) * H + k] = hist[static_cast<size_t>(c) * H + k + 1];
    }
    if (H > 0) hist[static_cast<size_t>(c) * H + (H - 1)] = cur_gvn;
}

// =====================================================================================================================
// 3. Single-Stream Graph-Capturable Batched QSA Attention (Replaces 11 * B launches + 8-thread fork/join!)
// =====================================================================================================================

// Expand d_slot_pos[0..B-1] into per-row RoPE positions and step records [B][4]
__global__ void k_bw_attn_batch_prep_pos(const int32_t* __restrict__ d_slot_pos, int B,
                                         int nh, int nkv, int ixh, int budget, int ixb,
                                         int32_t* __restrict__ pos_q, int32_t* __restrict__ pos_k,
                                         int32_t* __restrict__ pos_i, int32_t* __restrict__ steps) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < B * nh)  pos_q[i] = d_slot_pos[i / nh];
    if (i < B * nkv) pos_k[i] = d_slot_pos[i / nkv];
    if (i < B * ixh) pos_i[i] = d_slot_pos[i / ixh];
    if (i < B) {
        const int p = d_slot_pos[i];
        const int n_kv = p + 1;
        int32_t* st = steps + static_cast<size_t>(i) * K::kStepCount;
        st[K::kStepPos]   = p;
        st[K::kStepNKv]   = n_kv;
        st[K::kStepNBid]  = n_kv / ixb;
        st[K::kStepWidth] = min(n_kv, budget + n_kv % ixb);
    }
}

__global__ void k_bw_split_idx(const float* __restrict__ idx, float* __restrict__ qi, float* __restrict__ raw,
                               int B, int qw, int kw) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(B) * (qw + kw);
    if (i >= total) return;
    const size_t t = i / (qw + kw);
    const int c = static_cast<int>(i % (qw + kw));
    const float v = idx[i];
    if (c < qw) qi[t * qw + c] = v;
    else raw[t * kw + (c - qw)] = v;
}

// Batched FP16 KV append across B slots (1 launch)
__global__ void k_bw_kv_append_fp16_batch(const AttnState* __restrict__ d_st_tab,
                                          const int32_t* __restrict__ d_slot_idx,
                                          const int32_t* __restrict__ d_slot_pos,
                                          const float* __restrict__ k, const float* __restrict__ v,
                                          int B, int nkv, int hd) {
    const size_t total = static_cast<size_t>(B) * nkv * hd;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t w = static_cast<size_t>(nkv) * hd;
    const int r = static_cast<int>(i / w);
    const int rem = static_cast<int>(i - static_cast<size_t>(r) * w);
    const int h = rem / hd, d = rem - h * hd;
    const AttnState& st = d_st_tab[d_slot_idx[r]];
    const size_t cell = static_cast<size_t>(d_slot_pos[r]);
    const size_t row = ((cell / 4) * nkv + h) * 4 + (cell % 4);
    st.k_pool[row * hd + d] = K::f16_from_f32(k[i]);
    st.v_pool[row * hd + d] = K::f16_from_f32(v[i]);
}

// Batched INT8 / FP8 KV append across B slots (1 launch; Grid: (nkv, hd/64, 2*B), Block: 64)
template <bool FP8>
__global__ void __launch_bounds__(64)
k_bw_kv_append_q8_batch(const AttnState* __restrict__ d_st_tab,
                        const int32_t* __restrict__ d_slot_idx,
                        const int32_t* __restrict__ d_slot_pos,
                        const float* __restrict__ k, const float* __restrict__ v,
                        int nkv, int hd) {
    const int h = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int bz = static_cast<int>(blockIdx.z);
    const int r = bz >> 1;
    const bool is_v = (bz & 1) != 0;
    const int t = threadIdx.x;
    const int groups = hd / 64;

    const float* src = (is_v ? v : k) + static_cast<size_t>(r) * nkv * hd + h * hd + g * 64;
    const float x = src[t];
    float a = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float wm[2];
    if ((t & 31) == 0) wm[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(wm[0], wm[1]);
    const uint16_t sbits = K::f16_from_f32(amax / (FP8 ? K::kKvFp8Max : 127.0f));
    const float sf = K::f32_from_f16(sbits);
    int q = 0;
    if constexpr (FP8) {
#if defined(STRATA_KV_FP8)
        if (sf > 0.0f) q = static_cast<int>(static_cast<int8_t>(K::kv_fp8_from_f32(x / sf)));
#endif
    } else {
        if (sf > 0.0f) {
            q = __float2int_rn(x / sf);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
        }
    }
    const AttnState& st = d_st_tab[d_slot_idx[r]];
    const size_t pos = static_cast<size_t>(d_slot_pos[r]);
    const size_t row = ((pos / 4) * nkv + h) * 4 + (pos % 4);
    (is_v ? st.v_q : st.k_q)[row * hd + g * 64 + t] = static_cast<int8_t>(q);
    if (t == 0) (is_v ? st.v_scale : st.k_scale)[row * groups + g] = sbits;
}

// Batched QSA Indexer key append across B slots (1 launch, Grid: B, Block: 256; bit-exact with native_qsa_indexer.cu)
__global__ void __launch_bounds__(256)
k_bw_attn_batch_ix_append(const AttnState* __restrict__ d_st_tab,
                          const int32_t* __restrict__ d_slot_idx,
                          const int32_t* __restrict__ d_slot_pos,
                          const float* __restrict__ raw_all,
                          const float* __restrict__ gamma, float eps, int max_cells,
                          float theta_scale, float freq_scale, float corr_low, float corr_high,
                          float ext_factor, float mscale, K::RopeTab rt) {
    constexpr int D = 128, R = 4, ROT = 64;
    __shared__ float values[D];
    __shared__ float partials[32];

    const int r = static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;
    const int pos = d_slot_pos[r];
    if (pos < 0 || pos >= max_cells) return;

    const AttnState& st = d_st_tab[d_slot_idx[r]];
    const float* raw_step = raw_all + static_cast<size_t>(r) * D;
    const int slot = pos % R;
    float incoming = 0.0f;
    if (d < D) {
        incoming = __half2float(__float2half_rn(raw_step[d]));
        if (slot < R - 1) st.ix_tail[slot * D + d] = incoming;
    }
    if (pos == 0 || slot == R - 1) {
        float mean = 0.0f;
        if (d < D) {
            float sum = pos == 0 ? incoming : st.ix_tail[d];
#pragma unroll
            for (int j = 1; j < R; ++j)
                sum = __fadd_rn(sum, (pos == 0 || j == R - 1) ? incoming : st.ix_tail[j * D + d]);
            mean = __fmaf_rn(0.25f, sum, 0.0f);
        }
        float sq = (d < D) ? mean * mean : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        const int lane = d & 31;
        if (lane == 0) partials[d >> 5] = sq;
        __syncthreads();
        sq = (lane < 8) ? partials[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        const float scale = rsqrtf(sq / D + eps);
        if (d < D) values[d] = scale * mean * gamma[d];
        __syncthreads();
        if (d < D) {
            const int b = pos / R;
            const int rope_pos = (pos == 0) ? 0 : R * b;
            float y = values[d];
            if (d < ROT) {
                const int pair = d % (ROT / 2);
                float c, s;
                if (!(rt.cos != nullptr && K::rope_tab_cs(rt, pos == 0 ? 0 : rope_pos, pair, c, s))) {
                    const float theta_extrap = (pos == 0 ? 0 : rope_pos) * powf(theta_scale, static_cast<float>(pair));
                    K::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
                }
                const float a = values[pair], z = values[pair + ROT / 2];
                y = (d < ROT / 2) ? (a * c - z * s) : (a * s + z * c);
            }
            st.ix_pooled[static_cast<size_t>(b) * D + d] = y;
            if (pos == 0) st.ix_dead[d] = y;
            else st.ix_pooled[static_cast<size_t>(b + 1) * D + d] = st.ix_dead[d];
            if (d == 0 && pos != 0) *st.ix_block_pos = rope_pos;
        }
    }
}

// Batched QSA Block Scores across B slots (1 launch; Grid: (ceil(max_blocks / 8), B), Block: 256 = 8 warps = 8 blocks/CTA)
__global__ void __launch_bounds__(256)
k_bw_attn_batch_scores(const AttnState* __restrict__ d_st_tab,
                       const int32_t* __restrict__ d_slot_idx,
                       const float* __restrict__ qi_all,
                       const int32_t* __restrict__ steps,
                       int64_t max_blocks, float* __restrict__ out_scores) {
    constexpr int D = 128, H = 4;
    const int r = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + warp;

    const int32_t* st_rec = steps + static_cast<size_t>(r) * K::kStepCount;
    const int64_t n_kv  = st_rec[K::kStepNKv];
    const int64_t n_bid = st_rec[K::kStepNBid];
    if (b > n_bid || b >= max_blocks) return;

    const AttnState& st = d_st_tab[d_slot_idx[r]];
    const float* k_ptr = (b == n_bid) ? st.ix_dead : (st.ix_pooled + static_cast<size_t>(b) * D);
    const float4 kv = *reinterpret_cast<const float4*>(k_ptr + lane * 4);

    const float* q_base = qi_all + static_cast<size_t>(r) * H * D;
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(q_base + h * D + lane * 4);
        float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if (lane == 0) total += fmaxf(dot, 0.0f);
    }
    if (lane == 0) {
        if (b == n_bid && (n_kv & 3) != 0) total += 1.0e9f;
        out_scores[static_cast<size_t>(r) * max_blocks + b] = total;
    }
}

// Batched QSA Decode Attention across B slots (1 launch; Grid: (nh, B), Block: 128 = 4 warps cooperating on width <= 2051).
// Supports FP16 (FMT=0), INT8 (FMT=1), FP8 (FMT=2). Exact FP32 online Flash-softmax!
template <int FMT>
__global__ void __launch_bounds__(128)
k_bw_attn_batch_decode_256(const AttnState* __restrict__ d_st_tab,
                           const int32_t* __restrict__ d_slot_idx,
                           const float* __restrict__ q_all,
                           const int32_t* __restrict__ sel_ids,
                           const int32_t* __restrict__ steps,
                           int cap, int nh, int nkv, float* __restrict__ out) {
    constexpr int HD = 256;
    const int h   = static_cast<int>(blockIdx.x);
    const int r   = static_cast<int>(blockIdx.y);
    const int kvh = h / (nh / nkv);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t* st_rec = steps + static_cast<size_t>(r) * K::kStepCount;
    const int n_kv  = st_rec[K::kStepNKv];
    const int width = st_rec[K::kStepWidth];
    const int32_t* ids = sel_ids + static_cast<size_t>(r) * cap;
    const AttnState& st = d_st_tab[d_slot_idx[r]];

    // Load Q (8 floats per lane across 32 lanes = 256 dims: lane*8 .. lane*8+7)
    const float* q_ptr = q_all + (static_cast<size_t>(r) * nh + h) * HD + lane * 8;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4);

    float acc[8] = {};
    float m = -1e30f;
    float l = 0.0f;
    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    const int grp = (lane * 8) >> 6;   // 0..3 (which 64-dim scale group this lane's 8 dims belong to!)

    for (int idx = warp; idx < width; idx += 4) {
        const int c = ids[idx];
        if (c < 0 || c >= n_kv) continue;
        const size_t row = ((static_cast<size_t>(c >> 2) * nkv) + kvh) * 4 + (c & 3);
        float dot = 0.0f;
        if constexpr (FMT == 0) {
            const uint4 raw_k = *reinterpret_cast<const uint4*>(st.k_pool + row * HD + lane * 8);
            const uint16_t* kp = reinterpret_cast<const uint16_t*>(&raw_k);
            dot = q0.x * K::f32_from_f16(kp[0]) + q0.y * K::f32_from_f16(kp[1]) +
                  q0.z * K::f32_from_f16(kp[2]) + q0.w * K::f32_from_f16(kp[3]) +
                  q1.x * K::f32_from_f16(kp[4]) + q1.y * K::f32_from_f16(kp[5]) +
                  q1.z * K::f32_from_f16(kp[6]) + q1.w * K::f32_from_f16(kp[7]);
        } else {
            const uint2 raw_k = *reinterpret_cast<const uint2*>(st.k_q + row * HD + lane * 8);
            const int8_t* kp = reinterpret_cast<const int8_t*>(&raw_k);
            const float ks = K::f32_from_f16(st.k_scale[row * 4 + grp]);
            float kv[8];
            if constexpr (FMT == 2) {
#if defined(STRATA_KV_FP8)
#pragma unroll
                for (int j = 0; j < 8; ++j) kv[j] = K::kv_fp8_to_f32(static_cast<uint8_t>(kp[j])) * ks;
#else
#pragma unroll
                for (int j = 0; j < 8; ++j) kv[j] = 0.0f;
#endif
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) kv[j] = static_cast<float>(kp[j]) * ks;
            }
            dot = q0.x * kv[0] + q0.y * kv[1] + q0.z * kv[2] + q0.w * kv[3] +
                  q1.x * kv[4] + q1.y * kv[5] + q1.z * kv[6] + q1.w * kv[7];
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= kScale;

        const float m_new = fmaxf(m, dot);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        l = l * alpha + p;
        m = m_new;
        if constexpr (FMT == 0) {
            const uint4 raw_v = *reinterpret_cast<const uint4*>(st.v_pool + row * HD + lane * 8);
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(&raw_v);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(p, K::f32_from_f16(vp[j]), acc[j] * alpha);
        } else {
            const uint2 raw_v = *reinterpret_cast<const uint2*>(st.v_q + row * HD + lane * 8);
            const int8_t* vp = reinterpret_cast<const int8_t*>(&raw_v);
            const float vs = K::f32_from_f16(st.v_scale[row * 4 + grp]);
            if constexpr (FMT == 2) {
#if defined(STRATA_KV_FP8)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = fmaf(p, K::kv_fp8_to_f32(static_cast<uint8_t>(vp[j])) * vs, acc[j] * alpha);
#else
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha;
#endif
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = fmaf(p, static_cast<float>(vp[j]) * vs, acc[j] * alpha);
            }
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][HD];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
#pragma unroll
    for (int j = 0; j < 8; ++j) sm_acc[warp][lane * 8 + j] = acc[j];
    __syncthreads();

    const float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    const float w0 = (sm_l[0] > 0.0f) ? __expf(sm_m[0] - gm) : 0.0f;
    const float w1 = (sm_l[1] > 0.0f) ? __expf(sm_m[1] - gm) : 0.0f;
    const float w2 = (sm_l[2] > 0.0f) ? __expf(sm_m[2] - gm) : 0.0f;
    const float w3 = (sm_l[3] > 0.0f) ? __expf(sm_m[3] - gm) : 0.0f;
    const float gl = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

    float* o = out + (static_cast<size_t>(r) * nh + h) * HD;
    for (int d = tid; d < HD; d += 128) {
        o[d] = (sm_acc[0][d] * w0 + sm_acc[1][d] * w1 + sm_acc[2][d] * w2 + sm_acc[3][d] * w3) * inv_l;
    }
}

}  // namespace

void bw_gdn_batch_step(const GdnShape& gs, const GdnWeights& w,
                       float* const* d_S_tab, float* const* d_hist_tab,
                       const int32_t* d_slot_idx, int B,
                       const float* qkv, const float* z, const float* a, const float* b,
                       float* h_scratch, float* gate_scratch, float* beta_scratch,
                       float* y_out, cudaStream_t stream) {
    const int C = gs.conv_dim();
    const int qk_heads = 2 * gs.hk;
    k_bw_gdn_batch_conv_gates<<<dim3(static_cast<unsigned>(B), static_cast<unsigned>(C / kS + 1)), kS, 0, stream>>>(
        d_hist_tab, d_slot_idx, qkv, w.conv, a, b, w.dt_bias, w.ssm_a,
        h_scratch, gate_scratch, beta_scratch, C, qk_heads, gs.hv, kEps);
    k_bw_gdn_batch_step_norm<<<dim3(static_cast<unsigned>(gs.hv), static_cast<unsigned>(B)), dim3(kS, kRG), 0, stream>>>(
        d_S_tab, d_slot_idx, h_scratch, gate_scratch, beta_scratch, z, w.norm, kEps, y_out, C, gs.hk, gs.hv);
}

void bw_ple_conv_batch(float* h, const float* gv, const float* gvn, const float* conv,
                       float* const* d_hist_tab, const int32_t* d_slot_idx,
                       int B, int HD, int conv_k, int ngram, cudaStream_t stream) {
    k_bw_ple_conv_batch<<<dim3(static_cast<unsigned>((HD + 255) / 256), static_cast<unsigned>(B)), 256, 0, stream>>>(
        h, gv, gvn, conv, d_hist_tab, d_slot_idx, HD, conv_k, ngram);
}

bool bw_attn_batch_step(const AttnShape& as, const AttnWeights& w,
                        const AttnState* d_st_tab, int kv_fmt, int max_ctx,
                        AttnScratch& sc, const int32_t* d_slot_idx, const int32_t* d_slot_pos, int B,
                        const float* q_proj, const float* k_proj, const float* v_proj, const float* idx_qk,
                        float* out, cudaStream_t stream) {
    // Support FP16, INT8, FP8 in single-stream batched kernels (fall back cleanly for k8v4/q4_0/seal)
    if (kv_fmt != kKvFp16 && kv_fmt != kKvInt8 && kv_fmt != kKvFp8) return false;
    if (B < 1 || B > sc.max_n || B > sc.sel_batch || as.hd != 256) return false;

    const int qw = as.ixh * as.ixd;
    // Reuse sc.pos for q/k/i positions sequentially (sc.pos has size max_n * nh >= B * nh >= B * nkv / B * ixh)
    k_bw_attn_batch_prep_pos<<<static_cast<unsigned>((B * as.nh + 255) / 256), 256, 0, stream>>>(
        d_slot_pos, B, as.nh, 0, 0, as.ix_budget, as.ixb, sc.pos, nullptr, nullptr, sc.steps);
    K::native_qsa_rms_norm_rope(q_proj, 2 * as.hd, w.q_g, sc.q, B * as.nh, as.hd, as.n_rot, kEps, K::rope_scaling(), sc.pos, stream);

    k_bw_attn_batch_prep_pos<<<static_cast<unsigned>((B * as.nkv + 255) / 256), 256, 0, stream>>>(
        d_slot_pos, B, 0, as.nkv, 0, as.ix_budget, as.ixb, nullptr, sc.pos, nullptr, sc.steps);
    K::native_qsa_rms_norm_rope(k_proj, as.hd, w.k_g, sc.k, B * as.nkv, as.hd, as.n_rot, kEps, K::rope_scaling(), sc.pos, stream);

    k_bw_split_idx<<<static_cast<unsigned>((static_cast<size_t>(B) * (qw + as.ixd) + 255) / 256), 256, 0, stream>>>(
        idx_qk, sc.qi, sc.raw, B, qw, as.ixd);

    k_bw_attn_batch_prep_pos<<<static_cast<unsigned>((B * as.ixh + 255) / 256), 256, 0, stream>>>(
        d_slot_pos, B, 0, 0, as.ixh, as.ix_budget, as.ixb, nullptr, nullptr, sc.pos, sc.steps);
    K::native_qsa_rms_norm_rope(sc.qi, as.ixd, w.ixq_g, sc.qi, B * as.ixh, as.ixd, as.n_rot, kEps, K::rope_scaling(), sc.pos, stream);

    // Batched KV append
    if (kv_fmt == kKvFp16) {
        const size_t total = static_cast<size_t>(B) * as.nkv * as.hd;
        k_bw_kv_append_fp16_batch<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
            d_st_tab, d_slot_idx, d_slot_pos, sc.k, v_proj, B, as.nkv, as.hd);
    } else if (kv_fmt == kKvFp8) {
        k_bw_kv_append_q8_batch<true><<<dim3(static_cast<unsigned>(as.nkv), static_cast<unsigned>(as.hd / 64), static_cast<unsigned>(2 * B)), 64, 0, stream>>>(
            d_st_tab, d_slot_idx, d_slot_pos, sc.k, v_proj, as.nkv, as.hd);
    } else {
        k_bw_kv_append_q8_batch<false><<<dim3(static_cast<unsigned>(as.nkv), static_cast<unsigned>(as.hd / 64), static_cast<unsigned>(2 * B)), 64, 0, stream>>>(
            d_st_tab, d_slot_idx, d_slot_pos, sc.k, v_proj, as.nkv, as.hd);
    }

    // Batched Indexer append
    const K::RopeScaling rs = K::rope_scaling();
    const K::RopeKernelArgs rk = rs.kernel_args(as.n_rot);
    const float theta_scale = std::pow(static_cast<float>(rs.freq_base), -2.0f / static_cast<float>(as.n_rot));
    const K::RopeTab rt = K::rope_table_for(rs);
    k_bw_attn_batch_ix_append<<<static_cast<unsigned>(B), 256, 0, stream>>>(
        d_st_tab, d_slot_idx, d_slot_pos, sc.raw, w.ixk_g, kEps, max_ctx,
        theta_scale, rk.freq_scale, rk.corr_low, rk.corr_high, rk.ext_factor, rk.attn_factor, rt);

    // Batched Block Scores (capacity grid: 100% graph-capturable for all contexts up to max_ctx!)
    const dim3 score_grid(static_cast<unsigned>((sc.max_blocks + 7) / 8), static_cast<unsigned>(B));
    k_bw_attn_batch_scores<<<score_grid, 256, 0, stream>>>(d_st_tab, d_slot_idx, sc.qi, sc.steps, sc.max_blocks, sc.sel_scores);

    // Batched Top-K (1 CTA per batch slot! Use stock 1-pass register top-k <= 132K, 256K register top-k > 132K)
    if (!bw_qsa_block_topk_256k(sc.sel_scores, sc.steps, B, sc.max_blocks, sc.cap, -1, sc.sel_ids, stream)) {
        K::QsaShapes qsh = K::qsa_real_shapes();
        qsh.n_head = as.nh; qsh.n_head_kv = as.nkv; qsh.head_dim = as.hd; qsh.n_rot = as.n_rot;
        qsh.idx_n_head = as.ixh; qsh.idx_dim = as.ixd; qsh.idx_block = as.ixb; qsh.idx_top_k = as.ix_budget;
        K::qsa_block_topk(sc.sel_scores, sc.steps, B, sc.max_blocks, sc.cap, qsh, sc.sel_ids, stream);
    }

    // Batched QSA Decode Attention
    const dim3 attn_grid(static_cast<unsigned>(as.nh), static_cast<unsigned>(B));
    if (kv_fmt == kKvFp16) {
        k_bw_attn_batch_decode_256<0><<<attn_grid, 128, 0, stream>>>(d_st_tab, d_slot_idx, sc.q, sc.sel_ids, sc.steps, sc.cap, as.nh, as.nkv, sc.attn);
    } else if (kv_fmt == kKvFp8) {
        k_bw_attn_batch_decode_256<2><<<attn_grid, 128, 0, stream>>>(d_st_tab, d_slot_idx, sc.q, sc.sel_ids, sc.steps, sc.cap, as.nh, as.nkv, sc.attn);
    } else {
        k_bw_attn_batch_decode_256<1><<<attn_grid, 128, 0, stream>>>(d_st_tab, d_slot_idx, sc.q, sc.sel_ids, sc.steps, sc.cap, as.nh, as.nkv, sc.attn);
    }

    // Batched sigmoid output gate
    K::native_qsa_gate_apply(sc.attn, q_proj, out, B * as.nh, as.hd, stream);
    return true;
}

}  // namespace strata::q4lite::gpu
