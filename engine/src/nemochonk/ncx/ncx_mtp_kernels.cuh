// ncx_mtp_kernels.cuh - Cleanroom Fast Partial-MTP CUDA/HIP kernels for ncx (included by ncx_kernels.cu inside namespace ncx).
// Provides:
//   - Resident-masked top-K router for Hot-64 MXFP4 MTP experts
//   - Bounded power-of-2 symmetric-INT8 KV ring append (indexer-free, NoPE)
//   - Dense 16:1 NoPE split-KV INT8 MQA ring attention + combine
//   - Fused 3-way residual sum + RMSNorm epilogue
//   - Column-halving S8_K splitter (mtp_linear [H, 2H] -> W_e [H, H] + W_h [H, H])
//   - 2-bit unshrunk least-squares proxy draft head packer, dp4a tile scanner, and exact S8_K rescorer (Milestone 2)
#pragma once

// ------------------------------------------------------------------------------------------------
// 1. Resident-masked top-K router for MTP (E = 512, K <= 10)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mtp_router_topk(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    const uint8_t* __restrict__ res_mask,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_wts,
    int E, int K, float routed_scale) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_prob[512];
    __shared__ float s_sel[512];
    __shared__ float s_wmax[8];
    __shared__ int s_widx[8];
    __shared__ int s_chosen_id[16];
    __shared__ float s_chosen_prob[16];

    const float* row = router_logits + (size_t)t * E;
    for (int e = tid; e < E; e += 256) {
        const bool ok = (res_mask == nullptr) || (res_mask[e] != 0);
        if (ok) {
            const float p = 1.0f / (1.0f + expf(-row[e]));
            s_prob[e] = p;
            s_sel[e] = p + router_biases[e];
        } else {
            s_prob[e] = 0.0f;
            s_sel[e] = -3.4e38f;
        }
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float bv = -3.4e38f;
        int bi = -1;
        for (int e = tid; e < E; e += 256) {
            const float v = s_sel[e];
            if (v > bv || (v == bv && (bi < 0 || e < bi))) {
                bv = v;
                bi = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wmax[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gmax = -3.4e38f;
            int gidx = 0;
            for (int w = 0; w < 8; ++w) {
                const float ov = s_wmax[w];
                const int oi = s_widx[w];
                if (oi >= 0 && (ov > gmax || (ov == gmax && oi < gidx))) {
                    gmax = ov;
                    gidx = oi;
                }
            }
            s_chosen_id[k] = gidx;
            s_chosen_prob[k] = s_prob[gidx];
            s_sel[gidx] = -3.4e38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_p = 0.0f;
        for (int k = 0; k < K; ++k) sum_p += s_chosen_prob[k];
        const float inv = routed_scale / (sum_p + 1e-20f);
        for (int k = 0; k < K; ++k) {
            topk_ids[(size_t)t * K + k] = s_chosen_id[k];
            topk_wts[(size_t)t * K + k] = s_chosen_prob[k] * inv;
        }
    }
}

void launch_mtp_router_topk(const float* router_logits, const float* router_biases, const uint8_t* res_mask,
                            int32_t* topk_ids, float* topk_wts, int T, int E, int K, float routed_scale, cudaStream_t st) {
    if (T <= 0 || K <= 0) return;
    k_mtp_router_topk<<<T, 256, 0, st>>>(router_logits, router_biases, res_mask, topk_ids, topk_wts, E, K, routed_scale);
}

// ------------------------------------------------------------------------------------------------
// 2. Bounded power-of-2 symmetric-INT8 KV ring append (ATT_HD = 256, 1 KV head, NoPE)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mtp_kv_ring_append_i8(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    int8_t* __restrict__ kc_i8,
    int8_t* __restrict__ vc_i8,
    float* __restrict__ ks_f32,
    float* __restrict__ vs_f32,
    const MtpRingMeta* __restrict__ d_meta,
    int pos_imm,
    int W_mtp) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;  // 0..255
    const int warp = d >> 5;
    const int lane = d & 31;

    const int p0 = d_meta ? d_meta->pos : pos_imm;
    const int slot = (p0 + t) & (W_mtp - 1);

    const float kv = __bfloat162float(k[(size_t)t * 256 + d]);
    const float vv = __bfloat162float(v[(size_t)t * 256 + d]);

    float ak = fabsf(kv);
    float av = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
    }

    __shared__ float sk[8], sv[8];
    if (lane == 0) {
        sk[warp] = ak;
        sv[warp] = av;
    }
    __syncthreads();

    if (warp == 0) {
        float bk = (lane < 8) ? sk[lane] : 0.0f;
        float bv = (lane < 8) ? sv[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bk = fmaxf(bk, __shfl_xor_sync(0xffffffffu, bk, off));
            bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, off));
        }
        if (lane == 0) {
            sk[0] = bk;
            sv[0] = bv;
        }
    }
    __syncthreads();

    const float amax_k = sk[0];
    const float amax_v = sv[0];
    const float ks = (amax_k > 0.0f) ? (amax_k * (1.0f / 127.0f)) : 1.0f;
    const float vs = (amax_v > 0.0f) ? (amax_v * (1.0f / 127.0f)) : 1.0f;
    const float iks = (amax_k > 0.0f) ? (127.0f / amax_k) : 0.0f;
    const float ivs = (amax_v > 0.0f) ? (127.0f / amax_v) : 0.0f;

    int qk = __float2int_rn(kv * iks);
    int qv = __float2int_rn(vv * ivs);
    qk = max(-127, min(127, qk));
    qv = max(-127, min(127, qv));

    kc_i8[(size_t)slot * 256 + d] = (int8_t)qk;
    vc_i8[(size_t)slot * 256 + d] = (int8_t)qv;
    if (d == 0) {
        ks_f32[slot] = ks;
        vs_f32[slot] = vs;
    }
}

void launch_mtp_kv_ring_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                               int8_t* kc_i8, int8_t* vc_i8, float* ks_f32, float* vs_f32,
                               const MtpRingMeta* d_meta, int pos_imm, int N, int W_mtp, cudaStream_t st) {
    if (N <= 0) return;
    k_mtp_kv_ring_append_i8<<<N, 256, 0, st>>>(k, v, kc_i8, vc_i8, ks_f32, vs_f32, d_meta, pos_imm, W_mtp);
}

// ------------------------------------------------------------------------------------------------
// 3. Dense 16:1 NoPE INT8-KV MQA ring attention (split-KV + combine)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(512) k_mtp_mqa_ring_i8(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ kc_i8,
    const int8_t* __restrict__ vc_i8,
    const float* __restrict__ ks_f32,
    const float* __restrict__ vs_f32,
    const MtpRingMeta* __restrict__ d_meta,
    int pos_imm,
    int pos_lo_imm,
    int W_mtp,
    int n_splits,
    float* __restrict__ split_o,
    float* __restrict__ split_ml,
    __nv_bfloat16* __restrict__ out) {
    constexpr int HEADS = 16;
    constexpr int HD = 256;
    constexpr int BK = 16;
    constexpr float INV_SQRT_HD = 0.0625f;  // 1 / sqrt(256)

    const int sp = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int h = tid >> 5;     // 0..15 (one warp per query head)
    const int lane = tid & 31;  // 0..31 (8 dims per lane)

    const int p0 = d_meta ? d_meta->pos : pos_imm;
    const int p_lo = d_meta ? d_meta->pos_lo : pos_lo_imm;
    const int q_pos = p0 + t;
    const int hi = q_pos + 1;
    int lo = hi - W_mtp;
    if (p_lo > lo) lo = p_lo;
    if (lo > q_pos) lo = q_pos;
    const int total_kv = hi - lo;

    const int per = (total_kv + n_splits - 1) / n_splits;
    const int s_beg = sp * per;
    const int s_end = min(total_kv, s_beg + per);

    if (s_beg >= s_end) {
        if (n_splits > 1 && lane == 0) {
            const size_t ml_off = ((size_t)t * n_splits + sp) * HEADS * 2 + h * 2;
            split_ml[ml_off + 0] = -3.4e38f;
            split_ml[ml_off + 1] = 0.0f;
        }
        return;
    }

    float qr[8];
    const __nv_bfloat16* q_ptr = q + (((size_t)t * HEADS + h) * HD) + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) qr[j] = __bfloat162float(q_ptr[j]) * INV_SQRT_HD;

    float m_i = -3.4e38f;
    float l_i = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) int8_t sm_k[BK][HD];
    __shared__ __align__(16) int8_t sm_v[BK][HD];
    __shared__ float sm_ks[BK];
    __shared__ float sm_vs[BK];

    const int ld_r = tid >> 5;        // 0..15
    const int ld_c = (tid & 31) * 8;  // 0..248

    for (int base = s_beg; base < s_end; base += BK) {
        const int count = min(BK, s_end - base);
        if (ld_r < count) {
            const int slot = (lo + base + ld_r) & (W_mtp - 1);
            *reinterpret_cast<int2*>(&sm_k[ld_r][ld_c]) = *reinterpret_cast<const int2*>(kc_i8 + (size_t)slot * HD + ld_c);
            *reinterpret_cast<int2*>(&sm_v[ld_r][ld_c]) = *reinterpret_cast<const int2*>(vc_i8 + (size_t)slot * HD + ld_c);
            if ((tid & 31) == 0) {
                sm_ks[ld_r] = ks_f32[slot];
                sm_vs[ld_r] = vs_f32[slot];
            }
        }
        __syncthreads();

        for (int r = 0; r < count; ++r) {
            const int2 kw = *reinterpret_cast<const int2*>(&sm_k[r][lane * 8]);
            const int8_t* kb = reinterpret_cast<const int8_t*>(&kw);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(qr[j], (float)kb[j], dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

            const float score = dot * sm_ks[r];
            const float m_new = fmaxf(m_i, score);
            const float alpha = (m_i > -3.0e38f) ? __expf(m_i - m_new) : 0.0f;
            const float p = __expf(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            const float pv = p * sm_vs[r];
            const int2 vw = *reinterpret_cast<const int2*>(&sm_v[r][lane * 8]);
            const int8_t* vb = reinterpret_cast<const int8_t*>(&vw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) o_acc[j] = fmaf(pv, (float)vb[j], o_acc[j] * alpha);
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* dst = out + (((size_t)t * HEADS + h) * HD) + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = __float2bfloat16_rn(o_acc[j] * inv_l);
    } else {
        float* so = split_o + ((((size_t)t * n_splits + sp) * HEADS + h) * HD) + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) so[j] = o_acc[j];
        if (lane == 0) {
            const size_t ml_off = ((size_t)t * n_splits + sp) * HEADS * 2 + h * 2;
            split_ml[ml_off + 0] = m_i;
            split_ml[ml_off + 1] = l_i;
        }
    }
}

__global__ void __launch_bounds__(256) k_mtp_mqa_combine(
    const float* __restrict__ split_o,
    const float* __restrict__ split_ml,
    int n_splits,
    __nv_bfloat16* __restrict__ out) {
    constexpr int HEADS = 16;
    constexpr int HD = 256;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;

    __shared__ float sm_w[64];
    __shared__ float sm_inv_l;

    if (d == 0) {
        float m_glob = -3.4e38f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t off = ((size_t)t * n_splits + s) * HEADS * 2 + h * 2;
            const float ls = split_ml[off + 1];
            if (ls > 0.0f) {
                const float ms = split_ml[off + 0];
                if (ms > m_glob) m_glob = ms;
            }
        }
        float l_glob = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t off = ((size_t)t * n_splits + s) * HEADS * 2 + h * 2;
            const float ls = split_ml[off + 1];
            if (ls > 0.0f) {
                const float ms = split_ml[off + 0];
                const float w = __expf(ms - m_glob);
                sm_w[s] = w;
                l_glob += ls * w;
            } else {
                sm_w[s] = 0.0f;
            }
        }
        sm_inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float w = sm_w[s];
        if (w > 0.0f) {
            acc = fmaf(split_o[((((size_t)t * n_splits + s) * HEADS + h) * HD) + d], w, acc);
        }
    }
    out[(((size_t)t * HEADS + h) * HD) + d] = __float2bfloat16_rn(acc * sm_inv_l);
}

void launch_mtp_mqa_ring(const __nv_bfloat16* q,
                         const int8_t* kc_i8, const int8_t* vc_i8,
                         const float* ks_f32, const float* vs_f32,
                         const MtpRingMeta* d_meta, int pos_imm, int pos_lo_imm,
                         int N, int W_mtp, int n_splits,
                         float* split_o, float* split_ml, __nv_bfloat16* out, cudaStream_t st) {
    if (N <= 0) return;
    if (n_splits < 1) n_splits = 1;
    if (n_splits > 64) n_splits = 64;
    k_mtp_mqa_ring_i8<<<dim3(n_splits, N), 512, 0, st>>>(
        q, kc_i8, vc_i8, ks_f32, vs_f32, d_meta, pos_imm, pos_lo_imm, W_mtp, n_splits, split_o, split_ml, out);
    if (n_splits > 1) {
        k_mtp_mqa_combine<<<dim3(16, N), 256, 0, st>>>(split_o, split_ml, n_splits, out);
    }
}

// ------------------------------------------------------------------------------------------------
// 4. Fused 3-way residual sum + RMSNorm (u1 + shared + routed -> RMSNorm(w) -> out)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mtp_res3_rmsnorm(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int H, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* pa = a + (size_t)row * H;
    const __nv_bfloat16* pb = b + (size_t)row * H;
    const __nv_bfloat16* pc = c + (size_t)row * H;
    __nv_bfloat16* po = out + (size_t)row * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(pa[i]) + __bfloat162float(pb[i]) + __bfloat162float(pc[i]);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
        if (lane == 0) s_sum[0] = rsqrtf(x / (float)H + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(pa[i]) + __bfloat162float(pb[i]) + __bfloat162float(pc[i]);
        po[i] = __float2bfloat16_rn(v * inv * __bfloat162float(w[i]));
    }
}

void launch_mtp_res3_rmsnorm(const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* c,
                             const __nv_bfloat16* w, __nv_bfloat16* out, int N, int H, float eps, cudaStream_t st) {
    if (N <= 0) return;
    k_mtp_res3_rmsnorm<<<N, 256, 0, st>>>(a, b, c, w, out, H, eps);
}

// ------------------------------------------------------------------------------------------------
// 5. Split S8_K [N, 2*H] (q, sc) into left [N, H] and right [N, H] (for W_e / W_h split)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_split_q8_cols(
    const int8_t* __restrict__ q_in,
    const float* __restrict__ sc_in,
    int8_t* __restrict__ q_left,
    float* __restrict__ sc_left,
    int8_t* __restrict__ q_right,
    float* __restrict__ sc_right,
    int H) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int K2 = 2 * H;
    const int S1 = H >> 6;
    const int S2 = K2 >> 6;
    for (int c = tid; c < H; c += 256) {
        q_left[(size_t)row * H + c] = q_in[(size_t)row * K2 + c];
        q_right[(size_t)row * H + c] = q_in[(size_t)row * K2 + H + c];
    }
    for (int s = tid; s < S1; s += 256) {
        sc_left[(size_t)row * S1 + s] = sc_in[(size_t)row * S2 + s];
        sc_right[(size_t)row * S1 + s] = sc_in[(size_t)row * S2 + S1 + s];
    }
}

void launch_split_q8_cols(const int8_t* q_in, const float* sc_in,
                          int8_t* q_left, float* sc_left,
                          int8_t* q_right, float* sc_right,
                          int N, int H, cudaStream_t st) {
    if (N <= 0) return;
    k_split_q8_cols<<<N, 256, 0, st>>>(q_in, sc_in, q_left, sc_left, q_right, sc_right, H);
}
