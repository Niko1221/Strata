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
    int E, int K, float routed_scale, int router_mode) {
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

    const bool mask_before = (router_mode == 0) && (res_mask != nullptr);
    const float* row = router_logits + (size_t)t * E;
    for (int e = tid; e < E; e += 256) {
        const bool ok = (!mask_before) || (res_mask[e] != 0);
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
            const int eid = s_chosen_id[k];
            topk_ids[(size_t)t * K + k] = eid;
            const bool keep = (res_mask == nullptr) || (res_mask[eid] != 0);
            topk_wts[(size_t)t * K + k] = keep ? (s_chosen_prob[k] * inv) : 0.0f;
        }
    }
}

void launch_mtp_router_topk(const float* router_logits, const float* router_biases, const uint8_t* res_mask,
                            int32_t* topk_ids, float* topk_wts, int T, int E, int K, float routed_scale,
                            int router_mode, cudaStream_t st) {
    if (T <= 0 || K <= 0) return;
    k_mtp_router_topk<<<T, 256, 0, st>>>(router_logits, router_biases, res_mask, topk_ids, topk_wts, E, K, routed_scale, router_mode);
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

// ------------------------------------------------------------------------------------------------
// 6. Cleanroom 2-Bit Unshrunk Least-Squares Proxy Draft Head (K = 3072, 16K Base + 512 Ctx = 16896 rows)
//    Packs directly from ncx-native lm_head (S8_K, S4_K, S3_K, MXFP4, or BF16) in FWHT-128 / native domain.
//    Scores 528 tiles x 32 rows (~15.5 MiB L2-resident) with dp4a, then exact-rescores top-64 rows from lm_head.
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(96) k_mtp_proxy_pack_rows(
    MtpLmHeadView lm,
    const int32_t* __restrict__ d_rows,
    const int32_t* __restrict__ d_toks,
    int32_t* __restrict__ d_dvocab,
    uint4* __restrict__ proxy_codes,
    __half2* __restrict__ proxy_scales) {
    const int g = threadIdx.x;  // 0..95 (each thread packs one 32-weight group of K = 3072)
    const int row = d_rows ? d_rows[blockIdx.x] : (int)blockIdx.x;
    const int tok = d_toks[blockIdx.x];
    if (g == 0) d_dvocab[row] = tok;

    const int tile = row >> 5;
    const int lane = row & 31;
    const int gp = g >> 1;
    const int half_idx = g & 1;
    const size_t pair_idx = ((size_t)tile * 48 + (size_t)gp) * 32 + (size_t)lane;
    uint2* codes_u2 = reinterpret_cast<uint2*>(proxy_codes);
    __half* scales_h = reinterpret_cast<__half*>(proxy_scales);

    if (tok < 0) {
        codes_u2[pair_idx * 2 + half_idx] = make_uint2(0u, 0u);
        scales_h[pair_idx * 2 + half_idx] = __float2half(0.0f);
        return;
    }

    float w[32];
    float amax = 0.0f;
    float norm2 = 0.0f;
    if (lm.code == DC_S8) {
        const int8_t* qptr = lm.q + (size_t)tok * 3072 + g * 32;
        const float w_sc = lm.sc[(size_t)tok * 48 + (g >> 1)];
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float v = (float)qptr[l] * w_sc;
            w[l] = v;
            amax = fmaxf(amax, fabsf(v));
            norm2 = fmaf(v, v, norm2);
        }
    } else if (lm.code == DC_S4) {
        const uint8_t* qp = lm.raw + (size_t)tok * 1536 + g * 16;
        const size_t sb = (size_t)tok * 12 + (g >> 3);
        const float w_sc = qsub::sk_half_eff(lm.sd[sb], lm.su[sb], (g >> 1) & 3);
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const uint8_t b = qp[l >> 1];
            const int q = (l & 1) ? (b >> 4) : (b & 0xF);
            const float v = (float)(2 * q - 15) * w_sc;
            w[l] = v;
            amax = fmaxf(amax, fabsf(v));
            norm2 = fmaf(v, v, norm2);
        }
    } else if (lm.code == DC_S3) {
        const uint8_t* lp = lm.raw + (size_t)tok * 768 + g * 8;
        const uint8_t* hp = lm.hi + (size_t)tok * 384 + g * 4;
        const size_t sb = (size_t)tok * 12 + (g >> 3);
        const float w_sc = qsub::sk_half_eff(lm.sd[sb], lm.su[sb], (g >> 1) & 3);
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qlo = (lp[l >> 2] >> (2 * (l & 3))) & 3;
            const int qhi = (hp[l >> 3] >> (l & 7)) & 1;
            const int q = qlo | (qhi << 2);
            const float v = (float)(2 * q - 7) * w_sc;
            w[l] = v;
            amax = fmaxf(amax, fabsf(v));
            norm2 = fmaf(v, v, norm2);
        }
    } else if (lm.code == DC_MX) {
        const uint8_t* qp = lm.raw + (size_t)tok * 1536 + g * 16;
        const float w_sc = ue8m0_f((int)lm.hi[(size_t)tok * 96 + g]);
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const uint8_t b = qp[l >> 1];
            const uint32_t nib = (l & 1) ? (b >> 4) : (b & 15u);
            const float v = e2m1_val(nib) * w_sc;
            w[l] = v;
            amax = fmaxf(amax, fabsf(v));
            norm2 = fmaf(v, v, norm2);
        }
    } else if (is_gguf_iq_code(lm.code)) {
        const size_t sbb = (size_t)iq_sb_bytes(lm.code);
        const uint8_t* sb = lm.raw + ((size_t)tok * 12 + (size_t)(g >> 3)) * sbb;
        const int t0 = (g & 7) * 32;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float v = iq_sb_dec_dev(lm.code, sb, t0 + l);
            w[l] = v;
            amax = fmaxf(amax, fabsf(v));
            norm2 = fmaf(v, v, norm2);
        }
    } else if (lm.bf) {
        const __nv_bfloat16* bp = lm.bf + (size_t)tok * 3072 + g * 32;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float v = __bfloat162float(bp[l]);
            w[l] = v;
            amax = fmaxf(amax, fabsf(v));
            norm2 = fmaf(v, v, norm2);
        }
    }

    if (amax <= 0.0f || norm2 <= 0.0f) {
        codes_u2[pair_idx * 2 + half_idx] = make_uint2(0u, 0u);
        scales_h[pair_idx * 2 + half_idx] = __float2half(0.0f);
        return;
    }

    float best_err = 3.4e38f;
    float best_s = amax * (1.0f / 1.5f);
    for (int t = 0; t < 6; ++t) {
        const float st_s = (amax * (1.0f / 1.5f)) * (1.0f - 0.1f * (float)t);
        const float inv_s = 1.0f / st_s;
        float err = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            int c = (int)floorf(w[l] * inv_s + 2.0f);
            c = max(0, min(3, c));
            const float diff = ((float)c - 1.5f) * st_s - w[l];
            err = fmaf(diff, diff, err);
        }
        if (err < best_err) {
            best_err = err;
            best_s = st_s;
        }
    }

    const float inv_s = 1.0f / best_s;
    uint8_t cc[32];
    float norm_c2 = 0.0f;
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
        int c = (int)floorf(w[l] * inv_s + 2.0f);
        c = max(0, min(3, c));
        cc[l] = (uint8_t)c;
        const float cf = (float)c - 1.5f;
        norm_c2 = fmaf(cf, cf, norm_c2);
    }

    // Energy-preserving unshrunk scale: ||s_stored * (c - 1.5)||_2 == ||w||_2
    const float s_stored = (norm_c2 > 0.0f) ? sqrtf(norm2 / norm_c2) : 0.0f;

    uint32_t u0 = 0u, u1 = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t b0 = (uint32_t)cc[b] | ((uint32_t)cc[b + 4] << 2) | ((uint32_t)cc[b + 8] << 4) | ((uint32_t)cc[b + 12] << 6);
        const uint32_t b1 = (uint32_t)cc[16 + b] | ((uint32_t)cc[20 + b] << 2) | ((uint32_t)cc[24 + b] << 4) | ((uint32_t)cc[28 + b] << 6);
        u0 |= b0 << (8 * b);
        u1 |= b1 << (8 * b);
    }

    codes_u2[pair_idx * 2 + half_idx] = make_uint2(u0, u1);
    scales_h[pair_idx * 2 + half_idx] = __float2half(s_stored);
}

void launch_mtp_proxy_pack_rows(const MtpLmHeadView& lm,
                                const int32_t* d_rows, const int32_t* d_toks, int n_rows,
                                int32_t* d_dvocab, uint4* proxy_codes, __half2* proxy_scales, cudaStream_t st) {
    if (n_rows <= 0) return;
    k_mtp_proxy_pack_rows<<<n_rows, 96, 0, st>>>(lm, d_rows, d_toks, d_dvocab, proxy_codes, proxy_scales);
}

__global__ void __launch_bounds__(32) k_mtp_proxy_quant_x(
    const __nv_bfloat16* __restrict__ x,
    int fwht,
    float* __restrict__ x_rot,
    MtpActBlk32* __restrict__ act_blk) {
    const int ch = blockIdx.x;    // 0..23 (128-element chunks of K = 3072)
    const int lane = threadIdx.x; // 0..31

    float v[4];
    const __nv_bfloat16* xp = x + ch * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(xp[i]);
    if (fwht) warp_fwht128(v, lane);

    *reinterpret_cast<float4*>(x_rot + ch * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);

    // Quantize each 32-element sub-group (8 lanes x 4 floats) into MtpActBlk32
    const int sub = lane >> 3;       // 0..3
    const int sl = lane & 7;         // 0..7
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));

    const float d = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    uint32_t qw = 0u;
    int qsum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-127, min(127, q));
        qsum += q;
        qw |= (uint32_t)(q & 0xFF) << (8 * i);
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);

    const int blk_idx = ch * 4 + sub;
    act_blk[blk_idx].qw[sl] = (int32_t)qw;
    if (sl == 0) {
        act_blk[blk_idx].d = d;
        act_blk[blk_idx].s = d * (float)qsum;
    }
}

__global__ void __launch_bounds__(128) k_mtp_proxy_score(
    const MtpActBlk32* __restrict__ act_blk,
    const int32_t* __restrict__ d_dvocab,
    const uint4* __restrict__ proxy_codes,
    const __half2* __restrict__ proxy_scales,
    float* __restrict__ tile_m,
    float* __restrict__ tile_z,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_row) {
    const int tile = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31 (row within tile)

    __shared__ __align__(16) MtpActBlk32 sm_act[96];
    const int32_t* src_i = reinterpret_cast<const int32_t*>(act_blk);
    int32_t* dst_i = reinterpret_cast<int32_t*>(sm_act);
    constexpr int N_INTS = (int)(sizeof(sm_act) / sizeof(int32_t));
    for (int i = tid; i < N_INTS; i += 128) dst_i[i] = src_i[i];
    __syncthreads();

    float acc = 0.0f;
    const int gp_start = warp * 12;
    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int gp = gp_start + k;
        const size_t idx = ((size_t)tile * 48 + (size_t)gp) * 32 + (size_t)lane;
        const uint4 cw = ncx_ldcs_u4(proxy_codes + idx);
        const __half2 sh = proxy_scales[idx];
        const float s0 = __low2float(sh);
        const float s1 = __high2float(sh);

        const int g0 = gp * 2;
        const MtpActBlk32& a0 = sm_act[g0];
        int dp0 = __dp4a((int)(cw.x & 0x03030303u), a0.qw[0], 0);
        dp0 = __dp4a((int)((cw.x >> 2) & 0x03030303u), a0.qw[1], dp0);
        dp0 = __dp4a((int)((cw.x >> 4) & 0x03030303u), a0.qw[2], dp0);
        dp0 = __dp4a((int)((cw.x >> 6) & 0x03030303u), a0.qw[3], dp0);
        dp0 = __dp4a((int)(cw.y & 0x03030303u), a0.qw[4], dp0);
        dp0 = __dp4a((int)((cw.y >> 2) & 0x03030303u), a0.qw[5], dp0);
        dp0 = __dp4a((int)((cw.y >> 4) & 0x03030303u), a0.qw[6], dp0);
        dp0 = __dp4a((int)((cw.y >> 6) & 0x03030303u), a0.qw[7], dp0);
        acc = fmaf(s0, fmaf(a0.d, (float)dp0, -1.5f * a0.s), acc);

        const int g1 = g0 + 1;
        const MtpActBlk32& a1 = sm_act[g1];
        int dp1 = __dp4a((int)(cw.z & 0x03030303u), a1.qw[0], 0);
        dp1 = __dp4a((int)((cw.z >> 2) & 0x03030303u), a1.qw[1], dp1);
        dp1 = __dp4a((int)((cw.z >> 4) & 0x03030303u), a1.qw[2], dp1);
        dp1 = __dp4a((int)((cw.z >> 6) & 0x03030303u), a1.qw[3], dp1);
        dp1 = __dp4a((int)(cw.w & 0x03030303u), a1.qw[4], dp1);
        dp1 = __dp4a((int)((cw.w >> 2) & 0x03030303u), a1.qw[5], dp1);
        dp1 = __dp4a((int)((cw.w >> 4) & 0x03030303u), a1.qw[6], dp1);
        dp1 = __dp4a((int)((cw.w >> 6) & 0x03030303u), a1.qw[7], dp1);
        acc = fmaf(s1, fmaf(a1.d, (float)dp1, -1.5f * a1.s), acc);
    }

    __shared__ float part[4][32];
    part[warp][lane] = acc;
    __syncthreads();

    if (warp == 0) {
        const int row = tile * 32 + lane;
        const int tok = d_dvocab[row];
        const float y = (tok >= 0) ? (part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane]) : -3.4e38f;

        float mt = y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));

        float zt = (tok >= 0 && mt > -3.0e38f) ? __expf(y - mt) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) zt += __shfl_xor_sync(0xffffffffu, zt, off);

        if (lane == 0) {
            tile_m[tile] = mt;
            tile_z[tile] = zt;
        }

        // Extract top-4 candidates in this 32-row tile
        float yt = y;
        int rt = (tok >= 0) ? row : -1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float bv = yt;
            int br = rt;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int orow = __shfl_xor_sync(0xffffffffu, br, off);
                if (ov > bv || (ov == bv && orow >= 0 && (br < 0 || orow < br))) {
                    bv = ov;
                    br = orow;
                }
            }
            if (lane == 0) {
                cand_val[tile * 4 + k] = bv;
                cand_row[tile * 4 + k] = br;
            }
            if (rt == br) {
                yt = -3.4e38f;
                rt = -1;
            }
        }
    }
}

__global__ void __launch_bounds__(512) k_mtp_proxy_rescore(
    const float* __restrict__ x_rot,
    MtpLmHeadView lm,
    const int32_t* __restrict__ d_dvocab,
    const float* __restrict__ tile_m,
    const float* __restrict__ tile_z,
    const float* __restrict__ cand_val,
    const int32_t* __restrict__ cand_row,
    int n_tiles,
    MtpProxyResult* __restrict__ d_out) {
    const int tid = threadIdx.x;  // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31

    __shared__ __align__(16) float sx[3072];
    for (int i = tid; i < 3072; i += 512) sx[i] = x_rot[i];

    // Stage A: Each of the 16 warps finds its local top-8 out of n_tiles * 4 strided tile candidates -> 128 candidates
    const int total_cands = n_tiles * 4;
    __shared__ float s_cval[128];
    __shared__ int32_t s_crow[128];
    __shared__ float s_exact[64];
    __shared__ int s_ncand;
    __shared__ float s_best_exact;
    __shared__ int32_t s_best_tok;
    __shared__ int32_t s_best_row;

    // Each lane holds up to 16 strided candidates from the warp's stripe (up to 2048 tiles = 65536 rows)
    float lv[16];
    int32_t lr[16];
    int nloc = 0;
    for (int idx = tid; idx < total_cands && nloc < 16; idx += 512) {
        lv[nloc] = cand_val[idx];
        lr[nloc] = cand_row[idx];
        ++nloc;
    }
    for (int k = 0; k < 8; ++k) {
        float bv = -3.4e38f;
        int32_t br = -1;
        int bi = -1;
        for (int j = 0; j < nloc; ++j) {
            if (lr[j] >= 0 && (lv[j] > bv || (lv[j] == bv && (br < 0 || lr[j] < br)))) {
                bv = lv[j];
                br = lr[j];
                bi = j;
            }
        }
        float wv = bv;
        int32_t wr = br;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t orow = __shfl_xor_sync(0xffffffffu, wr, off);
            if (ov > wv || (ov == wv && orow >= 0 && (wr < 0 || orow < wr))) {
                wv = ov;
                wr = orow;
            }
        }
        if (lane == 0) {
            s_cval[warp * 8 + k] = wv;
            s_crow[warp * 8 + k] = wr;
        }
        if (bi >= 0 && lr[bi] == wr) {
            lv[bi] = -3.4e38f;
            lr[bi] = -1;
        }
    }
    __syncthreads();

    // Stage B: 128-element descending bitonic sort -> top 64 candidates in s_cval[0..63], s_crow[0..63]
    for (int sz = 2; sz <= 128; sz <<= 1) {
        for (int stride = sz >> 1; stride > 0; stride >>= 1) {
            if (tid < 128) {
                const int ixj = tid ^ stride;
                if (ixj > tid) {
                    const bool desc = (tid & sz) == 0;  // sort overall descending
                    const float va = s_cval[tid], vb = s_cval[ixj];
                    const int32_t ra = s_crow[tid], rb = s_crow[ixj];
                    const bool a_better = (va > vb) || (va == vb && ra >= 0 && (rb < 0 || ra < rb));
                    if (desc ? (!a_better) : a_better) {
                        s_cval[tid] = vb; s_crow[tid] = rb;
                        s_cval[ixj] = va; s_crow[ixj] = ra;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        int nc = 0;
        for (int c = 0; c < 64; ++c) {
            if (s_crow[c] >= 0 && s_cval[c] > -3.0e38f) ++nc;
            else break;
        }
        s_ncand = nc;
    }
    __syncthreads();

    const int n_cand = s_ncand;
    // Stage C: 16 warps compute exact dot products from lm_head (S8_K, S4_K, S3_K, MXFP4, or BF16) for up to 64 candidates
    for (int c = warp; c < n_cand; c += 16) {
        const int tok = d_dvocab[s_crow[c]];
        float acc = 0.0f;
        if (lm.code == DC_S8) {
            const int8_t* qr = lm.q + (size_t)tok * 3072;
            const float* sr = lm.sc + (size_t)tok * 48;
            #pragma unroll
            for (int k = 0; k < 3072; k += 512) {
                const int base = k + lane * 16;
                const uint4 qw = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr + base));
                const float e = sr[base >> 6];
                const int8_t* qb = reinterpret_cast<const int8_t*>(&qw);
                const float4* xp = reinterpret_cast<const float4*>(sx + base);
                float s = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xv = xp[i];
                    s = fmaf((float)qb[4 * i + 0], xv.x, s);
                    s = fmaf((float)qb[4 * i + 1], xv.y, s);
                    s = fmaf((float)qb[4 * i + 2], xv.z, s);
                    s = fmaf((float)qb[4 * i + 3], xv.w, s);
                }
                acc = fmaf(e, s, acc);
            }
        } else if (lm.code == DC_S4) {
            const uint8_t* rr = lm.raw + (size_t)tok * 1536;
            const size_t sb_row = (size_t)tok * 12;
            #pragma unroll
            for (int k = 0; k < 3072; k += 512) {
                const int base = k + lane * 16;
                const uint2 qw = qsub::ldcs_u2(reinterpret_cast<const uint2*>(rr + (base >> 1)));
                const size_t sb = sb_row + (base >> 8);
                const float e = qsub::sk_half_eff(lm.sd[sb], lm.su[sb], (base >> 6) & 3);
                const int q32[4] = {
                    qsub::s4_unpack4_lo(qw.x), qsub::s4_unpack4_hi(qw.x),
                    qsub::s4_unpack4_lo(qw.y), qsub::s4_unpack4_hi(qw.y)
                };
                const int8_t* qb = reinterpret_cast<const int8_t*>(q32);
                const float4* xp = reinterpret_cast<const float4*>(sx + base);
                float s = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xv = xp[i];
                    s = fmaf((float)qb[4 * i + 0], xv.x, s);
                    s = fmaf((float)qb[4 * i + 1], xv.y, s);
                    s = fmaf((float)qb[4 * i + 2], xv.z, s);
                    s = fmaf((float)qb[4 * i + 3], xv.w, s);
                }
                acc = fmaf(e, s, acc);
            }
        } else if (lm.code == DC_S3) {
            const uint8_t* rr = lm.raw + (size_t)tok * 768;
            const uint8_t* hr = lm.hi + (size_t)tok * 384;
            const size_t sb_row = (size_t)tok * 12;
            #pragma unroll
            for (int k = 0; k < 3072; k += 512) {
                const int base = k + lane * 16;
                const uint32_t ql = qsub::ldcs_u32(reinterpret_cast<const uint32_t*>(rr + (base >> 2)));
                const uint16_t qh = qsub::ldcs_u16(reinterpret_cast<const uint16_t*>(hr + (base >> 3)));
                const size_t sb = sb_row + (base >> 8);
                const float e = qsub::sk_half_eff(lm.sd[sb], lm.su[sb], (base >> 6) & 3);
                const int q32[4] = {
                    qsub::s3_unpack4(ql & 0xFFu, qh & 0xFu),
                    qsub::s3_unpack4((ql >> 8) & 0xFFu, (qh >> 4) & 0xFu),
                    qsub::s3_unpack4((ql >> 16) & 0xFFu, (qh >> 8) & 0xFu),
                    qsub::s3_unpack4((ql >> 24) & 0xFFu, (qh >> 12) & 0xFu)
                };
                const int8_t* qb = reinterpret_cast<const int8_t*>(q32);
                const float4* xp = reinterpret_cast<const float4*>(sx + base);
                float s = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xv = xp[i];
                    s = fmaf((float)qb[4 * i + 0], xv.x, s);
                    s = fmaf((float)qb[4 * i + 1], xv.y, s);
                    s = fmaf((float)qb[4 * i + 2], xv.z, s);
                    s = fmaf((float)qb[4 * i + 3], xv.w, s);
                }
                acc = fmaf(e, s, acc);
            }
        } else if (lm.code == DC_MX) {
            const uint8_t* rr = lm.raw + (size_t)tok * 1536;
            const uint8_t* hr = lm.hi + (size_t)tok * 96;
            #pragma unroll
            for (int k = 0; k < 3072; k += 512) {
                const int base = k + lane * 16;
                const uint2 qw = qsub::ldcs_u2(reinterpret_cast<const uint2*>(rr + (base >> 1)));
                const float e = ue8m0_f((int)hr[base >> 5]);
                const uint8_t* bp = reinterpret_cast<const uint8_t*>(&qw);
                const float4* xp = reinterpret_cast<const float4*>(sx + base);
                float s = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xv = xp[i];
                    const uint8_t b0 = bp[2 * i + 0], b1 = bp[2 * i + 1];
                    s = fmaf(e2m1_val(b0 & 15u), xv.x, s);
                    s = fmaf(e2m1_val(b0 >> 4), xv.y, s);
                    s = fmaf(e2m1_val(b1 & 15u), xv.z, s);
                    s = fmaf(e2m1_val(b1 >> 4), xv.w, s);
                }
                acc = fmaf(e, s, acc);
            }
        } else if (is_gguf_iq_code(lm.code)) {
            const size_t sbb = (size_t)iq_sb_bytes(lm.code);
            const uint8_t* rowp = lm.raw + (size_t)tok * 12 * sbb;
            #pragma unroll
            for (int sbi = 0; sbi < 12; ++sbi) {
                float xv[8];
                load_x8(sx + sbi * 256, lane, xv);
                acc += iq_lane_dot_sb_f32(lm.code, rowp + (size_t)sbi * sbb, xv, lane);
            }
        } else if (lm.bf) {
            const __nv_bfloat16* br = lm.bf + (size_t)tok * 3072;
            #pragma unroll
            for (int k = 0; k < 3072; k += 512) {
                const int base = k + lane * 16;
                const float4* xp = reinterpret_cast<const float4*>(sx + base);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xv = xp[i];
                    acc = fmaf(__bfloat162float(br[base + 4 * i + 0]), xv.x, acc);
                    acc = fmaf(__bfloat162float(br[base + 4 * i + 1]), xv.y, acc);
                    acc = fmaf(__bfloat162float(br[base + 4 * i + 2]), xv.z, acc);
                    acc = fmaf(__bfloat162float(br[base + 4 * i + 3]), xv.w, acc);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) s_exact[c] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float bx = -3.4e38f;
        int bc = 0;
        for (int c = 0; c < n_cand; ++c) {
            if (s_exact[c] > bx) {
                bx = s_exact[c];
                bc = c;
            }
        }
        s_best_exact = bx;
        s_best_row = (n_cand > 0) ? s_crow[bc] : 0;
        s_best_tok = (n_cand > 0) ? d_dvocab[s_best_row] : 0;
    }
    __syncthreads();

    // Stage D: Calibrated top-1 softmax probability replacing candidate proxy exponentials with exact exponentials
    const float best_ex = s_best_exact;
    float z_part = 0.0f;
    for (int t = tid; t < n_tiles; t += 512) {
        const float zt = tile_z[t];
        if (zt > 0.0f) z_part += zt * __expf(tile_m[t] - best_ex);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) z_part += __shfl_xor_sync(0xffffffffu, z_part, off);
    __shared__ float s_wz[16];
    if (lane == 0) s_wz[warp] = z_part;
    __syncthreads();

    if (tid == 0) {
        float z_tot = 0.0f;
        for (int w = 0; w < 16; ++w) z_tot += s_wz[w];
        for (int c = 0; c < n_cand; ++c) {
            z_tot += __expf(s_exact[c] - best_ex) - __expf(s_cval[c] - best_ex);
        }
        const float prob = 1.0f / fmaxf(1.0f, z_tot);
        d_out->tok = s_best_tok;
        d_out->prob = prob;
        d_out->logit = best_ex;
        d_out->row = s_best_row;
    }
}

void launch_mtp_proxy_head(const __nv_bfloat16* x, bool fwht,
                           const MtpLmHeadView& lm,
                           const int32_t* d_dvocab, const uint4* proxy_codes, const __half2* proxy_scales,
                           int n_tiles, float* d_x_rot, MtpActBlk32* d_act_blk,
                           float* d_tile_m, float* d_tile_z, float* d_cand_val, int32_t* d_cand_row,
                           MtpProxyResult* d_out, cudaStream_t st) {
    k_mtp_proxy_quant_x<<<24, 32, 0, st>>>(x, fwht ? 1 : 0, d_x_rot, d_act_blk);
    k_mtp_proxy_score<<<n_tiles, 128, 0, st>>>(d_act_blk, d_dvocab, proxy_codes, proxy_scales,
                                               d_tile_m, d_tile_z, d_cand_val, d_cand_row);
    k_mtp_proxy_rescore<<<1, 512, 0, st>>>(d_x_rot, lm, d_dvocab,
                                           d_tile_m, d_tile_z, d_cand_val, d_cand_row, n_tiles, d_out);
}

int mtp_proxy_rescore_test(int dev, int* out_tok, int* out_row, float* out_logit, float* out_prob, char* why, size_t why_cap) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= dev || dev < 0) {
        (void)cudaGetLastError();
        if (why && why_cap) std::snprintf(why, why_cap, "no CUDA/HIP device %d (count=%d)", dev, nd);
        return 77;
    }
    if (cudaSetDevice(dev) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        if (why && why_cap) std::snprintf(why, why_cap, "cudaSetDevice(%d): %s", dev, cudaGetErrorString(e));
        return 77;
    }
    constexpr int H_DIM = 3072;
    constexpr int N_TILES = 2048;          // max 65,536 proxy rows (16 strided candidates per lane)
    constexpr int N_ROWS = N_TILES * 32;
    constexpr int WIN_ROW = N_ROWS - 5;    // row 65,531 in tile 2047 (cand idx 8188 -> lane 508, slot 15)
    std::vector<uint16_t> h_lm(2 * H_DIM), h_x(H_DIM);
    for (int i = 0; i < H_DIM; ++i) {
        const uint16_t pos = 0x3E00u;      // +0.125f in BF16
        const uint16_t neg = 0xBE00u;      // -0.125f in BF16
        h_x[(size_t)i] = (i & 1) ? neg : pos;
        h_lm[(size_t)i] = (i & 1) ? pos : neg;            // tok 0: exact dot = -48.0f
        h_lm[(size_t)H_DIM + (size_t)i] = h_x[(size_t)i]; // tok 1: exact dot = +48.0f
    }
    std::vector<int32_t> h_toks(N_ROWS, 0);
    h_toks[WIN_ROW] = 1;

    uint16_t *d_lm = nullptr, *d_x = nullptr;
    int32_t *d_toks = nullptr, *d_dvocab = nullptr, *d_crow = nullptr;
    uint4* d_codes = nullptr;
    __half2* d_scales = nullptr;
    float *d_xrot = nullptr, *d_tm = nullptr, *d_tz = nullptr, *d_cval = nullptr;
    MtpActBlk32* d_act = nullptr;
    MtpProxyResult* d_out = nullptr;
    auto cleanup = [&]() {
        if (d_lm) (void)cudaFree(d_lm);
        if (d_x) (void)cudaFree(d_x);
        if (d_toks) (void)cudaFree(d_toks);
        if (d_dvocab) (void)cudaFree(d_dvocab);
        if (d_codes) (void)cudaFree(d_codes);
        if (d_scales) (void)cudaFree(d_scales);
        if (d_xrot) (void)cudaFree(d_xrot);
        if (d_act) (void)cudaFree(d_act);
        if (d_tm) (void)cudaFree(d_tm);
        if (d_tz) (void)cudaFree(d_tz);
        if (d_cval) (void)cudaFree(d_cval);
        if (d_crow) (void)cudaFree(d_crow);
        if (d_out) (void)cudaFree(d_out);
    };
    if (cudaMalloc(&d_lm, h_lm.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_x, h_x.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_toks, (size_t)N_ROWS * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_dvocab, (size_t)N_ROWS * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_codes, (size_t)N_TILES * 48 * 32 * sizeof(uint4)) != cudaSuccess ||
        cudaMalloc(&d_scales, (size_t)N_TILES * 48 * 32 * sizeof(__half2)) != cudaSuccess ||
        cudaMalloc(&d_xrot, (size_t)H_DIM * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_act, 96 * sizeof(MtpActBlk32)) != cudaSuccess ||
        cudaMalloc(&d_tm, (size_t)N_TILES * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_tz, (size_t)N_TILES * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_cval, (size_t)N_TILES * 4 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_crow, (size_t)N_TILES * 4 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_out, sizeof(MtpProxyResult)) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        cleanup();
        if (why && why_cap) std::snprintf(why, why_cap, "cudaMalloc: %s", cudaGetErrorString(e));
        return 77;
    }
    MtpProxyResult res{};
    cudaError_t err = cudaMemcpy(d_lm, h_lm.data(), h_lm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(d_toks, h_toks.data(), (size_t)N_ROWS * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        MtpLmHeadView lm{};
        lm.code = 0;
        lm.bf = reinterpret_cast<const __nv_bfloat16*>(d_lm);
        launch_mtp_proxy_pack_rows(lm, nullptr, d_toks, N_ROWS, d_dvocab, d_codes, d_scales, nullptr);
        launch_mtp_proxy_head(reinterpret_cast<const __nv_bfloat16*>(d_x), false, lm, d_dvocab, d_codes, d_scales,
                              N_TILES, d_xrot, d_act, d_tm, d_tz, d_cval, d_crow, d_out, nullptr);
        err = cudaDeviceSynchronize();
    }
    if (err == cudaSuccess) err = cudaMemcpy(&res, d_out, sizeof(res), cudaMemcpyDeviceToHost);
    cleanup();
    if (err != cudaSuccess) {
        if (why && why_cap) std::snprintf(why, why_cap, "kernel/copy failed: %s", cudaGetErrorString(err));
        return 1;
    }
    if (out_tok) *out_tok = res.tok;
    if (out_row) *out_row = res.row;
    if (out_logit) *out_logit = res.logit;
    if (out_prob) *out_prob = res.prob;
    return (res.tok == 1 && res.row == WIN_ROW && std::fabs(res.logit - 48.0f) < 1e-3f && res.prob > 0.999f) ? 0 : 1;
}
