#pragma once
// =============================================================================
// ncsy_mtp_kernels.hpp - Cleanroom Fast Partial-MTP (DMTP-5) SYCL kernels for Intel Arc / Battlemage (SG16).
// Provides:
//   - Resident-masked top-K router for Hot-64 MXFP4 MTP experts (E=512, K=6)
//   - Bounded power-of-2 symmetric-INT8 KV ring append (indexer-free, NoPE)
//   - Dense 16:1 NoPE split-KV INT8 MQA ring attention + combine
//   - Fused 3-way residual sum + RMSNorm epilogue & 6-expert combine+RMSNorm
//   - Cleanroom 2-bit unshrunk least-squares proxy draft head (16,384 Base + 512 Dynamic Context = 16,896 rows)
//     supporting BOTH C_S8R and C_S4R target output.weight matrices + exact top-64 rescore!
//   - Batched GDP rollback kernel for lossless speculative verification
// =============================================================================
#include "ncsy_kernels.hpp"
#include "ncsy_iq.hpp"

namespace ncsy {

struct MtpRingMeta {
    int32_t pos;
    int32_t pos_lo;
    int32_t n_tiles;
    int32_t pad;
};

struct MtpActBlk32 {
    int32_t qw[8];  // 32 int8 quantized activations packed as 8 x 4 bytes
    float d;        // amax / 127
    float s;        // d * sum(q)
};

struct MtpProxyResult {
    int32_t tok;
    float prob;
    float logit;
    int32_t row;
};

struct GdpRollbackDesc {
    float* dst;
    const float* hist;
    uint32_t count;  // number of floats per slot
    uint32_t pad;
};

// Advance device MtpRingMeta by 1 position in-graph for chained multi-step drafting (zero CPU waits!)
inline void mtp_ring_step(sycl::queue& q, MtpRingMeta* d_meta, int W_mtp) {
    q.single_task([=]() {
        const int p = d_meta->pos + 1;
        d_meta->pos = p;
        const int lo = p + 1 - W_mtp;
        if (lo > d_meta->pos_lo) d_meta->pos_lo = lo;
    });
}

// Scatter-update `n` raw embedding rows into GPU-resident draft embedding table d_draft_emb[PROXY_ROWS][row_bytes]
inline void mtp_scatter_emb_rows(sycl::queue& q, const uint8_t* src_rows, const int32_t* dst_idx,
                                 int n, size_t row_bytes, uint8_t* d_draft_emb) {
    if (n <= 0 || row_bytes == 0) return;
    const size_t n4 = row_bytes / 4;
    q.parallel_for(sycl::range<2>(static_cast<size_t>(n), n4), [=](sycl::id<2> id) {
        const int i = static_cast<int>(id[0]);
        const size_t k = id[1];
        const int row = dst_idx[i];
        if (row < 0) return;
        const uint32_t* s = reinterpret_cast<const uint32_t*>(src_rows + static_cast<size_t>(i) * row_bytes);
        uint32_t* d = reinterpret_cast<uint32_t*>(d_draft_emb + static_cast<size_t>(row) * row_bytes);
        d[k] = s[k];
    });
}

// -----------------------------------------------------------------------------
// 1. Resident-masked top-K router for Hot-64 MXFP4 MTP experts (E = 512, K <= 10)
// -----------------------------------------------------------------------------
inline void mtp_router_topk(sycl::queue& q, const float* logits, const float* bias, const uint8_t* res_mask,
                            int32_t* idx, float* w, int T, int K, float scale) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> prob(sycl::range<1>(512), h);
        sycl::local_accessor<float, 1> sel(sycl::range<1>(512), h);
        sycl::local_accessor<float, 1> sg_v(sycl::range<1>(16), h);
        sycl::local_accessor<int, 1> sg_i(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int l = static_cast<int>(sg.get_local_linear_id());
            const float* lg = logits + static_cast<size_t>(t) * 512;
            for (int e = tid; e < 512; e += 256) {
                if (!res_mask || res_mask[e]) {
                    const float p = 1.0f / (1.0f + sycl::exp(-lg[e]));
                    prob[e] = p;
                    sel[e] = p + bias[e];
                } else {
                    prob[e] = 0.f;
                    sel[e] = -3.4e38f;
                }
            }
            sycl::group_barrier(it.get_group());
            float wsum = 0.f;
            int chosen[10];
            float cw[10];
            for (int j = 0; j < K; ++j) {
                float bv = -3.4e38f;
                int bi = 0x7fffffff;
                for (int e = tid; e < 512; e += 256) {
                    const float v = sel[e];
                    if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                }
                for (int s = 1; s < 16; s <<= 1) {
                    const float ov = sycl::permute_group_by_xor(sg, bv, static_cast<unsigned>(s));
                    const int oi = sycl::permute_group_by_xor(sg, bi, static_cast<unsigned>(s));
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (l == 0) { sg_v[tid >> 4] = bv; sg_i[tid >> 4] = bi; }
                sycl::group_barrier(it.get_group());
                float gv = -3.4e38f;
                int gi = 0x7fffffff;
                for (int i = 0; i < 16; ++i) {
                    if (sg_v[i] > gv || (sg_v[i] == gv && sg_i[i] < gi)) { gv = sg_v[i]; gi = sg_i[i]; }
                }
                sycl::group_barrier(it.get_group());
                chosen[j] = gi;
                if (tid == 0) sel[gi] = -3.4e38f;
                cw[j] = prob[gi];
                wsum += cw[j];
                sycl::group_barrier(it.get_group());
            }
            if (tid == 0) {
                const float inv = scale / sycl::fmax(wsum, 1e-20f);
                for (int j = 0; j < K; ++j) {
                    idx[static_cast<size_t>(t) * K + j] = chosen[j];
                    w[static_cast<size_t>(t) * K + j] = cw[j] * inv;
                }
            }
        });
    });
}

// Build K MultiItems (w1 + w2) for MTP routed experts (Hot-64 MXFP4, unrotated)
inline void mtp_prep_items(sycl::queue& q, const int32_t* idx, const ExpDev* ed, MultiItem* items,
                           const float* zin, float* hbuf, float* eo, int K) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(K)), [=](sycl::id<1> id) {
        const int j = static_cast<int>(id[0]);
        const ExpDev d = ed[idx[j]];
        items[j] = MultiItem{d.ptr, zin, hbuf + j * 4096, d.w1_code, 0};
        items[K + j] = MultiItem{d.ptr + d.w2_off, hbuf + j * 4096, eo + j * 768, d.w2_code, 0};
    });
}

// Fused K-expert combine + RMSNorm (no weight vector since expert_norm is absorbed into up_proj)
inline void mtp_combine_rms(sycl::queue& q, const float* eo, const float* w, float* zn, int T, int K, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            float v[3];
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int d = tid + 256 * k;
                float acc = 0.f;
                for (int j = 0; j < K; ++j) acc += w[static_cast<size_t>(t) * K + j] * eo[(static_cast<size_t>(t) * K + j) * 768 + d];
                v[k] = acc;
                ss += acc * acc;
            }
            auto sg = it.get_sub_group();
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[tid >> 4] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[i];
            const float inv = sycl::rsqrt(tot / 768.0f + eps);
#pragma unroll
            for (int k = 0; k < 3; ++k) zn[static_cast<size_t>(t) * 768 + tid + 256 * k] = v[k] * inv;
        });
    });
}

// -----------------------------------------------------------------------------
// 2. Bounded power-of-2 symmetric-INT8 KV ring append (ATT_HD = 256, NoPE)
// -----------------------------------------------------------------------------
inline void mtp_kv_ring_append_i8(sycl::queue& q, const float* k, const float* v,
                                  int8_t* kc_i8, int8_t* vc_i8, float* ks_f32, float* vs_f32,
                                  const MtpRingMeta* d_meta, int pos_imm, int N, int W_mtp) {
    if (N <= 0) return;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sk(sycl::range<1>(16), h);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(N) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int d = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int p0 = d_meta ? d_meta->pos : pos_imm;
            const int slot = (p0 + t) & (W_mtp - 1);
            const float kv = k[static_cast<size_t>(t) * 256 + d];
            const float vv = v[static_cast<size_t>(t) * 256 + d];
            float ak = sycl::reduce_over_group(sg, sycl::fabs(kv), sycl::maximum<float>());
            float av = sycl::reduce_over_group(sg, sycl::fabs(vv), sycl::maximum<float>());
            if (sg.get_local_linear_id() == 0) { sk[d >> 4] = ak; sv[d >> 4] = av; }
            sycl::group_barrier(it.get_group());
            float mk = 0.f, mv = 0.f;
            for (int i = 0; i < 16; ++i) { mk = sycl::fmax(mk, sk[i]); mv = sycl::fmax(mv, sv[i]); }
            const float ks = (mk > 0.f) ? (mk * (1.0f / 127.0f)) : 1.0f;
            const float vs = (mv > 0.f) ? (mv * (1.0f / 127.0f)) : 1.0f;
            const float iks = (mk > 0.f) ? (127.0f / mk) : 0.f;
            const float ivs = (mv > 0.f) ? (127.0f / mv) : 0.f;
            int qk = sycl::clamp(static_cast<int>(sycl::rint(kv * iks)), -127, 127);
            int qv = sycl::clamp(static_cast<int>(sycl::rint(vv * ivs)), -127, 127);
            kc_i8[static_cast<size_t>(slot) * 256 + d] = static_cast<int8_t>(qk);
            vc_i8[static_cast<size_t>(slot) * 256 + d] = static_cast<int8_t>(qv);
            if (d == 0) { ks_f32[slot] = ks; vs_f32[slot] = vs; }
        });
    });
}

// -----------------------------------------------------------------------------
// 3. Dense 16:1 NoPE split-KV INT8 MQA ring attention + combine (SG16, 0 spills!)
//    Each work-group = 256 threads = 16 SG16 sub-groups (1 sub-group per query head h=0..15).
//    Cooperative BK=16 INT8 K/V load into SLM (only 8 KB SLM total!) -> 16x less KV bandwidth!
// -----------------------------------------------------------------------------
inline void mtp_mqa_ring_i8(sycl::queue& q, const float* qv,
                            const int8_t* kc_i8, const int8_t* vc_i8,
                            const float* ks_f32, const float* vs_f32,
                            const MtpRingMeta* d_meta, int pos_imm, int pos_lo_imm,
                            int N, int W_mtp, int n_splits,
                            float* split_o, float* split_ml, float* out) {
    if (N <= 0) return;
    n_splits = std::max(1, std::min(32, n_splits));
    constexpr int BK = 16;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sm_k(sycl::range<1>(BK * 64), h);
        sycl::local_accessor<uint32_t, 1> sm_v(sycl::range<1>(BK * 64), h);
        sycl::local_accessor<float, 1> sm_ks(sycl::range<1>(BK), h);
        sycl::local_accessor<float, 1> sm_vs(sycl::range<1>(BK), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(N), static_cast<size_t>(n_splits) * 256), sycl::range<2>(1, 256)),
                       [=](sycl::nd_item<2> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int sp = static_cast<int>(it.get_group(1));
            const int tid = static_cast<int>(it.get_local_id(1));
            auto sg = it.get_sub_group();
            const int hh = tid >> 4;  // 0..15
            const int l = static_cast<int>(sg.get_local_linear_id());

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
            const int s_end = sycl::min(total_kv, s_beg + per);
            if (s_beg >= s_end) {
                if (n_splits > 1 && l == 0) {
                    const size_t ml_off = (static_cast<size_t>(t) * n_splits + sp) * 32 + hh * 2;
                    split_ml[ml_off + 0] = -3.4e38f;
                    split_ml[ml_off + 1] = 0.f;
                }
                return;
            }

            const float* qh = qv + (static_cast<size_t>(t) * 16 + hh) * 256;
            float qr[16], o[16];
            for (int e = 0; e < 4; ++e) {
                const int d0 = (l + 16 * e) * 4;
                qr[e * 4 + 0] = qh[d0 + 0] * 0.0625f;
                qr[e * 4 + 1] = qh[d0 + 1] * 0.0625f;
                qr[e * 4 + 2] = qh[d0 + 2] * 0.0625f;
                qr[e * 4 + 3] = qh[d0 + 3] * 0.0625f;
                o[e * 4 + 0] = 0.f; o[e * 4 + 1] = 0.f; o[e * 4 + 2] = 0.f; o[e * 4 + 3] = 0.f;
            }
            float m_i = -3.4e38f, l_i = 0.f;

            for (int base = s_beg; base < s_end; base += BK) {
                const int cnt = sycl::min(BK, s_end - base);
                if (hh < cnt) {
                    const int slot = (lo + base + hh) & (W_mtp - 1);
                    const uint32_t* kr = reinterpret_cast<const uint32_t*>(kc_i8 + static_cast<size_t>(slot) * 256);
                    const uint32_t* vr = reinterpret_cast<const uint32_t*>(vc_i8 + static_cast<size_t>(slot) * 256);
                    for (int e = 0; e < 4; ++e) {
                        const int w = l + 16 * e;
                        sm_k[hh * 64 + w] = kr[w];
                        sm_v[hh * 64 + w] = vr[w];
                    }
                    if (l == 0) { sm_ks[hh] = ks_f32[slot]; sm_vs[hh] = vs_f32[slot]; }
                }
                sycl::group_barrier(it.get_group());
                for (int r = 0; r < cnt; ++r) {
                    const int off = r * 64;
                    float dot = 0.f;
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t pk = sm_k[off + l + 16 * e];
                        dot += qr[e * 4 + 0] * static_cast<float>(static_cast<int8_t>(pk & 0xffu))
                             + qr[e * 4 + 1] * static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xffu))
                             + qr[e * 4 + 2] * static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xffu))
                             + qr[e * 4 + 3] * static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xffu));
                    }
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    const float sc = dot * sm_ks[r];
                    const float m_new = sycl::fmax(m_i, sc);
                    const float alpha = (m_i > -3.0e38f) ? sycl::exp(m_i - m_new) : 0.f;
                    const float p = sycl::exp(sc - m_new);
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                    const float pv = p * sm_vs[r];
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t pv4 = sm_v[off + l + 16 * e];
                        o[e * 4 + 0] = o[e * 4 + 0] * alpha + pv * static_cast<float>(static_cast<int8_t>(pv4 & 0xffu));
                        o[e * 4 + 1] = o[e * 4 + 1] * alpha + pv * static_cast<float>(static_cast<int8_t>((pv4 >> 8) & 0xffu));
                        o[e * 4 + 2] = o[e * 4 + 2] * alpha + pv * static_cast<float>(static_cast<int8_t>((pv4 >> 16) & 0xffu));
                        o[e * 4 + 3] = o[e * 4 + 3] * alpha + pv * static_cast<float>(static_cast<int8_t>((pv4 >> 24) & 0xffu));
                    }
                }
                sycl::group_barrier(it.get_group());
            }

            if (n_splits == 1) {
                const float inv = (l_i > 0.f) ? (1.0f / l_i) : 0.f;
                float* oh = out + (static_cast<size_t>(t) * 16 + hh) * 256;
                for (int e = 0; e < 4; ++e) {
                    const int d0 = (l + 16 * e) * 4;
                    oh[d0 + 0] = o[e * 4 + 0] * inv;
                    oh[d0 + 1] = o[e * 4 + 1] * inv;
                    oh[d0 + 2] = o[e * 4 + 2] * inv;
                    oh[d0 + 3] = o[e * 4 + 3] * inv;
                }
            } else {
                float* so = split_o + ((static_cast<size_t>(t) * n_splits + sp) * 16 + hh) * 256;
                for (int e = 0; e < 4; ++e) {
                    const int d0 = (l + 16 * e) * 4;
                    so[d0 + 0] = o[e * 4 + 0];
                    so[d0 + 1] = o[e * 4 + 1];
                    so[d0 + 2] = o[e * 4 + 2];
                    so[d0 + 3] = o[e * 4 + 3];
                }
                if (l == 0) {
                    const size_t ml_off = (static_cast<size_t>(t) * n_splits + sp) * 32 + hh * 2;
                    split_ml[ml_off + 0] = m_i;
                    split_ml[ml_off + 1] = l_i;
                }
            }
        });
    });

    if (n_splits > 1) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_w(sycl::range<1>(32), h);
            sycl::local_accessor<float, 1> sm_inv(sycl::range<1>(1), h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(N), static_cast<size_t>(16) * 256), sycl::range<2>(1, 256)),
                           [=](sycl::nd_item<2> it) {
                const int t = static_cast<int>(it.get_group(0));
                const int hh = static_cast<int>(it.get_group(1));
                const int d = static_cast<int>(it.get_local_id(1));
                if (d == 0) {
                    float mg = -3.4e38f;
                    for (int s = 0; s < n_splits; ++s) {
                        const size_t off = (static_cast<size_t>(t) * n_splits + s) * 32 + hh * 2;
                        if (split_ml[off + 1] > 0.f) mg = sycl::fmax(mg, split_ml[off + 0]);
                    }
                    float lg = 0.f;
                    for (int s = 0; s < n_splits; ++s) {
                        const size_t off = (static_cast<size_t>(t) * n_splits + s) * 32 + hh * 2;
                        const float ls = split_ml[off + 1];
                        if (ls > 0.f) {
                            const float w = sycl::exp(split_ml[off + 0] - mg);
                            sm_w[s] = w;
                            lg += ls * w;
                        } else sm_w[s] = 0.f;
                    }
                    sm_inv[0] = (lg > 0.f) ? (1.0f / lg) : 0.f;
                }
                sycl::group_barrier(it.get_group());
                float acc = 0.f;
                for (int s = 0; s < n_splits; ++s) {
                    const float w = sm_w[s];
                    if (w > 0.f) acc += split_o[((static_cast<size_t>(t) * n_splits + s) * 16 + hh) * 256 + d] * w;
                }
                out[(static_cast<size_t>(t) * 16 + hh) * 256 + d] = acc * sm_inv[0];
            });
        });
    }
}

// -----------------------------------------------------------------------------
// 4. Fused 3-way residual sum + RMSNorm (u1 + shared + routed -> RMSNorm(w) -> out)
// -----------------------------------------------------------------------------
inline void mtp_res3_rmsnorm(sycl::queue& q, const float* a, const float* b, const float* c,
                             const float* w, float* out, int N, int H, float eps) {
    if (N <= 0) return;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(N) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int r = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* pa = a + static_cast<size_t>(r) * H;
            const float* pb = b + static_cast<size_t>(r) * H;
            const float* pc = c + static_cast<size_t>(r) * H;
            float* po = out + static_cast<size_t>(r) * H;
            float ss = 0.f;
            for (int d = tid; d < H; d += 256) {
                const float v = pa[d] + pb[d] + pc[d];
                ss += v * v;
            }
            auto sg = it.get_sub_group();
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[tid >> 4] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[i];
            const float inv = sycl::rsqrt(tot / static_cast<float>(H) + eps);
            for (int d = tid; d < H; d += 256) po[d] = (pa[d] + pb[d] + pc[d]) * inv * w[d];
        });
    });
}

// -----------------------------------------------------------------------------
// 5. Cleanroom 2-Bit Unshrunk Least-Squares Proxy Draft Head (16,384 Base + 512 Dynamic Context = 16,896 rows)
//    Packs directly from target output.weight (supports BOTH C_S8R and C_S4R!) in FWHT-128 domain.
//    Tile layout: 528 tiles x 48 group-pairs x 32 rows -> 15.47 MiB L2-resident!
// -----------------------------------------------------------------------------
template <int LM_CODE>
inline void mtp_proxy_pack_rows_code(sycl::queue& q, const uint8_t* lm_w, int V,
                                     const int32_t* d_rows, const int32_t* d_toks, int n_rows,
                                     int32_t* d_dvocab, sycl::vec<uint32_t, 4>* proxy_codes,
                                     sycl::vec<sycl::half, 2>* proxy_scales,
                                     const uint32_t* iq3s_grid = nullptr) {
    if (n_rows <= 0) return;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_rows) * 96, 96), [=](sycl::nd_item<1> it) {
            const int bidx = static_cast<int>(it.get_group(0));
            const int g = static_cast<int>(it.get_local_id(0));  // 0..95 (each thread packs 32 weights of K=3072)
            const int row = d_rows ? d_rows[bidx] : bidx;
            const int tok = d_toks[bidx];
            if (g == 0) d_dvocab[row] = tok;

            const int tile = row >> 5;
            const int lane = row & 31;
            const int gp = g >> 1;
            const int half_idx = g & 1;
            const size_t pair_idx = (static_cast<size_t>(tile) * 48 + static_cast<size_t>(gp)) * 32 + static_cast<size_t>(lane);
            sycl::vec<uint32_t, 2>* codes_u2 = reinterpret_cast<sycl::vec<uint32_t, 2>*>(proxy_codes);
            sycl::half* scales_h = reinterpret_cast<sycl::half*>(proxy_scales);

            if (tok < 0 || tok >= V) {
                codes_u2[pair_idx * 2 + half_idx] = sycl::vec<uint32_t, 2>(0u, 0u);
                scales_h[pair_idx * 2 + half_idx] = static_cast<sycl::half>(0.f);
                return;
            }

            float w[32];
            float amax = 0.f, norm2 = 0.f;
            if constexpr (LM_CODE == C_S8R) {
                const int8_t* qptr = reinterpret_cast<const int8_t*>(lm_w) + static_cast<size_t>(tok) * 3072 + g * 32;
                const sycl::half* sc = reinterpret_cast<const sycl::half*>(lm_w + static_cast<size_t>(V) * 3072);
                const float w_sc = static_cast<float>(sc[static_cast<size_t>(tok) * 48 + (g >> 1)]);
#pragma unroll
                for (int l = 0; l < 32; ++l) {
                    const float v = static_cast<float>(qptr[l]) * w_sc;
                    w[l] = v;
                    amax = sycl::fmax(amax, sycl::fabs(v));
                    norm2 += v * v;
                }
            } else if constexpr (LM_CODE == C_S4R) {
                const uint8_t* qptr = lm_w + static_cast<size_t>(tok) * 1536 + g * 16;
                const sycl::half* sc = reinterpret_cast<const sycl::half*>(lm_w + static_cast<size_t>(V) * 1536);
                const float w_sc = static_cast<float>(sc[static_cast<size_t>(tok) * 48 + (g >> 1)]);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t bt = qptr[j];
                    const float v0 = static_cast<float>(2 * static_cast<int>(bt & 15u) - 15) * w_sc;
                    const float v1 = static_cast<float>(2 * static_cast<int>(bt >> 4) - 15) * w_sc;
                    w[2 * j] = v0; w[2 * j + 1] = v1;
                    amax = sycl::fmax(amax, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)));
                    norm2 += v0 * v0 + v1 * v1;
                }
            } else {  // C_R4_IQ3S, C_SOA_IQ3_S, C_SOA_IQ4_XS, C_SOA_Q4_K, C_SOA_Q8_0
                iq_soa16_dec32_lm(LM_CODE, lm_w, 3072, tok, g, w, iq3s_grid);
#pragma unroll
                for (int l = 0; l < 32; ++l) {
                    const float v = w[l];
                    amax = sycl::fmax(amax, sycl::fabs(v));
                    norm2 += v * v;
                }
            }

            if (amax <= 0.f || norm2 <= 0.f) {
                codes_u2[pair_idx * 2 + half_idx] = sycl::vec<uint32_t, 2>(0u, 0u);
                scales_h[pair_idx * 2 + half_idx] = static_cast<sycl::half>(0.f);
                return;
            }

            float best_err = 3.4e38f;
            float best_s = amax * (1.0f / 1.5f);
            for (int t = 0; t < 6; ++t) {
                const float st_s = (amax * (1.0f / 1.5f)) * (1.0f - 0.1f * static_cast<float>(t));
                const float inv_s = 1.0f / st_s;
                float err = 0.f;
#pragma unroll
                for (int l = 0; l < 32; ++l) {
                    int c = sycl::clamp(static_cast<int>(sycl::floor(w[l] * inv_s + 2.0f)), 0, 3);
                    const float diff = (static_cast<float>(c) - 1.5f) * st_s - w[l];
                    err += diff * diff;
                }
                if (err < best_err) { best_err = err; best_s = st_s; }
            }

            const float inv_s = 1.0f / best_s;
            uint8_t cc[32];
            float norm_c2 = 0.f;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                int c = sycl::clamp(static_cast<int>(sycl::floor(w[l] * inv_s + 2.0f)), 0, 3);
                cc[l] = static_cast<uint8_t>(c);
                const float cf = static_cast<float>(c) - 1.5f;
                norm_c2 += cf * cf;
            }

            const float s_stored = (norm_c2 > 0.f) ? sycl::sqrt(norm2 / norm_c2) : 0.f;
            uint32_t u0 = 0u, u1 = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t b0 = static_cast<uint32_t>(cc[b]) | (static_cast<uint32_t>(cc[b + 4]) << 2) |
                                    (static_cast<uint32_t>(cc[b + 8]) << 4) | (static_cast<uint32_t>(cc[b + 12]) << 6);
                const uint32_t b1 = static_cast<uint32_t>(cc[16 + b]) | (static_cast<uint32_t>(cc[20 + b]) << 2) |
                                    (static_cast<uint32_t>(cc[24 + b]) << 4) | (static_cast<uint32_t>(cc[28 + b]) << 6);
                u0 |= b0 << (8 * b);
                u1 |= b1 << (8 * b);
            }
            codes_u2[pair_idx * 2 + half_idx] = sycl::vec<uint32_t, 2>(u0, u1);
            scales_h[pair_idx * 2 + half_idx] = static_cast<sycl::half>(s_stored);
        });
    });
}

inline void mtp_proxy_pack_rows(sycl::queue& q, int lm_code, const uint8_t* lm_w, int V,
                                const int32_t* d_rows, const int32_t* d_toks, int n_rows,
                                int32_t* d_dvocab, sycl::vec<uint32_t, 4>* proxy_codes,
                                sycl::vec<sycl::half, 2>* proxy_scales,
                                const uint32_t* iq3s_grid = nullptr) {
    if (lm_code == C_S4R) mtp_proxy_pack_rows_code<C_S4R>(q, lm_w, V, d_rows, d_toks, n_rows, d_dvocab, proxy_codes, proxy_scales);
    else if (lm_code == C_R4_IQ3S) mtp_proxy_pack_rows_code<C_R4_IQ3S>(q, lm_w, V, d_rows, d_toks, n_rows, d_dvocab, proxy_codes, proxy_scales);
    else if (lm_code == C_SOA_IQ3_S) mtp_proxy_pack_rows_code<C_SOA_IQ3_S>(q, lm_w, V, d_rows, d_toks, n_rows, d_dvocab, proxy_codes, proxy_scales, iq3s_grid);
    else if (lm_code == C_SOA_IQ4_XS) mtp_proxy_pack_rows_code<C_SOA_IQ4_XS>(q, lm_w, V, d_rows, d_toks, n_rows, d_dvocab, proxy_codes, proxy_scales);
    else if (lm_code == C_SOA_Q4_K) mtp_proxy_pack_rows_code<C_SOA_Q4_K>(q, lm_w, V, d_rows, d_toks, n_rows, d_dvocab, proxy_codes, proxy_scales);
    else if (lm_code == C_SOA_Q8_0) mtp_proxy_pack_rows_code<C_SOA_Q8_0>(q, lm_w, V, d_rows, d_toks, n_rows, d_dvocab, proxy_codes, proxy_scales);
    else mtp_proxy_pack_rows_code<C_S8R>(q, lm_w, V, d_rows, d_toks, n_rows, d_dvocab, proxy_codes, proxy_scales);
}

// Quantize MTP output x[3072] -> optional FWHT-128 -> x_rot[3072] + MtpActBlk32[96] (24 SG16 sub-groups = 24 x 128)
inline void mtp_proxy_quant_x(sycl::queue& q, const float* x, bool fwht, float* x_rot, MtpActBlk32* act_blk) {
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(24 * 16, 16), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int ch = static_cast<int>(it.get_group(0));  // 0..23
            const int l = static_cast<int>(sg.get_local_linear_id());  // 0..15 (8 floats/lane)
            float v[8];
            const float* xp = x + ch * 128 + l * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = xp[e];
            if (fwht) {
#pragma unroll
                for (int s = 1; s < 8; s <<= 1)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if ((e & s) == 0) { const float a = v[e], c = v[e + s]; v[e] = a + c; v[e + s] = a - c; }
#pragma unroll
                for (int s = 1; s < 16; s <<= 1) {
                    const bool hi = (l & s) != 0;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float o = sycl::permute_group_by_xor(sg, v[e], static_cast<unsigned>(s));
                        v[e] = hi ? (o - v[e]) : (v[e] + o);
                    }
                }
                constexpr float inv = 0.08838834764831845f;
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] *= inv;
            }
            float* rp = x_rot + ch * 128 + l * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) rp[e] = v[e];

            // 4 sub-blocks of 32 floats per 128-chunk = 4 consecutive lanes per 32-block (4 x 8 = 32)
            const int sub = l >> 2;  // 0..3
            const int sl = l & 3;    // 0..3
            float am = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) am = sycl::fmax(am, sycl::fabs(v[e]));
            am = sycl::fmax(am, sycl::permute_group_by_xor(sg, am, 1u));
            am = sycl::fmax(am, sycl::permute_group_by_xor(sg, am, 2u));

            const float d = (am > 0.f) ? (am * (1.0f / 127.0f)) : 0.f;
            const float inv = (am > 0.f) ? (127.0f / am) : 0.f;
            uint32_t qw0 = 0u, qw1 = 0u;
            int qsum = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                int q0 = sycl::clamp(static_cast<int>(sycl::rint(v[e] * inv)), -127, 127);
                int q1 = sycl::clamp(static_cast<int>(sycl::rint(v[4 + e] * inv)), -127, 127);
                qsum += q0 + q1;
                qw0 |= static_cast<uint32_t>(q0 & 0xFF) << (8 * e);
                qw1 |= static_cast<uint32_t>(q1 & 0xFF) << (8 * e);
            }
            qsum += sycl::permute_group_by_xor(sg, qsum, 1u);
            qsum += sycl::permute_group_by_xor(sg, qsum, 2u);
            const int blk = ch * 4 + sub;
            act_blk[blk].qw[2 * sl + 0] = static_cast<int32_t>(qw0);
            act_blk[blk].qw[2 * sl + 1] = static_cast<int32_t>(qw1);
            if (sl == 0) {
                act_blk[blk].d = d;
                act_blk[blk].s = d * static_cast<float>(qsum);
            }
        });
    });
}

// Signed/unsigned 4-byte dot product helper (u in [0..3], s in int8)
inline int32_t dp4_u2s8(uint32_t u4, int32_t s4) {
    const int32_t b0 = static_cast<int32_t>(u4 & 3u) * (static_cast<int32_t>(static_cast<uint32_t>(s4) << 24) >> 24);
    const int32_t b1 = static_cast<int32_t>((u4 >> 8) & 3u) * (static_cast<int32_t>(static_cast<uint32_t>(s4) << 16) >> 24);
    const int32_t b2 = static_cast<int32_t>((u4 >> 16) & 3u) * (static_cast<int32_t>(static_cast<uint32_t>(s4) << 8) >> 24);
    const int32_t b3 = static_cast<int32_t>((u4 >> 24) & 3u) * (static_cast<int32_t>(s4) >> 24);
    return (b0 + b1) + (b2 + b3);
}

// Score all 528 tiles (32 rows/tile) from 15.5 MiB 2-bit unshrunk proxy head -> tile_m, tile_z, top-4 candidates/tile
inline void mtp_proxy_score(sycl::queue& q, const MtpActBlk32* act_blk, const int32_t* d_dvocab,
                            const sycl::vec<uint32_t, 4>* proxy_codes, const sycl::vec<sycl::half, 2>* proxy_scales,
                            int n_tiles, float* tile_m, float* tile_z, float* cand_val, int32_t* cand_row) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<MtpActBlk32, 1> sm_act(sycl::range<1>(96), h);
        sycl::local_accessor<float, 1> part(sycl::range<1>(4 * 32), h);
        sycl::local_accessor<float, 1> y_slm(sycl::range<1>(32), h);
        sycl::local_accessor<int32_t, 1> r_slm(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_tiles) * 128, 128), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int tile = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));  // 0..127
            const int kslice = tid >> 5;  // 0..3 (each slice sums 12 group-pairs)
            const int lane = tid & 31;    // 0..31 (row within tile)

            const int32_t* src_i = reinterpret_cast<const int32_t*>(act_blk);
            int32_t* dst_i = reinterpret_cast<int32_t*>(sm_act.get_multi_ptr<sycl::access::decorated::no>().get());
            constexpr int N_INTS = static_cast<int>(96 * sizeof(MtpActBlk32) / sizeof(int32_t));
            for (int i = tid; i < N_INTS; i += 128) dst_i[i] = src_i[i];
            sycl::group_barrier(it.get_group());

            float acc = 0.f;
            const int gp0 = kslice * 12;
            for (int k = 0; k < 12; ++k) {
                const int gp = gp0 + k;
                const size_t idx = (static_cast<size_t>(tile) * 48 + static_cast<size_t>(gp)) * 32 + static_cast<size_t>(lane);
                const sycl::vec<uint32_t, 4> cw = proxy_codes[idx];
                const sycl::vec<sycl::half, 2> sh = proxy_scales[idx];
                const float s0 = static_cast<float>(sh[0]), s1 = static_cast<float>(sh[1]);

                const MtpActBlk32& a0 = sm_act[gp * 2];
                int32_t dp0 = dp4_u2s8(cw[0], a0.qw[0]) + dp4_u2s8(cw[0] >> 2, a0.qw[1]) +
                              dp4_u2s8(cw[0] >> 4, a0.qw[2]) + dp4_u2s8(cw[0] >> 6, a0.qw[3]) +
                              dp4_u2s8(cw[1], a0.qw[4]) + dp4_u2s8(cw[1] >> 2, a0.qw[5]) +
                              dp4_u2s8(cw[1] >> 4, a0.qw[6]) + dp4_u2s8(cw[1] >> 6, a0.qw[7]);
                acc += s0 * (a0.d * static_cast<float>(dp0) - 1.5f * a0.s);

                const MtpActBlk32& a1 = sm_act[gp * 2 + 1];
                int32_t dp1 = dp4_u2s8(cw[2], a1.qw[0]) + dp4_u2s8(cw[2] >> 2, a1.qw[1]) +
                              dp4_u2s8(cw[2] >> 4, a1.qw[2]) + dp4_u2s8(cw[2] >> 6, a1.qw[3]) +
                              dp4_u2s8(cw[3], a1.qw[4]) + dp4_u2s8(cw[3] >> 2, a1.qw[5]) +
                              dp4_u2s8(cw[3] >> 4, a1.qw[6]) + dp4_u2s8(cw[3] >> 6, a1.qw[7]);
                acc += s1 * (a1.d * static_cast<float>(dp1) - 1.5f * a1.s);
            }
            part[kslice * 32 + lane] = acc;
            sycl::group_barrier(it.get_group());

            if (tid < 32) {
                const int row = tile * 32 + tid;
                const int tok = d_dvocab[row];
                y_slm[tid] = (tok >= 0) ? ((part[tid] + part[32 + tid]) + (part[64 + tid] + part[96 + tid])) : -3.4e38f;
                r_slm[tid] = (tok >= 0) ? row : -1;
            }
            sycl::group_barrier(it.get_group());

            if (tid == 0) {
                float mt = -3.4e38f;
                for (int i = 0; i < 32; ++i) mt = sycl::fmax(mt, y_slm[i]);
                float zt = 0.f;
                if (mt > -3.0e38f) {
                    for (int i = 0; i < 32; ++i) if (r_slm[i] >= 0) zt += sycl::exp(y_slm[i] - mt);
                }
                tile_m[tile] = mt;
                tile_z[tile] = zt;
                for (int k = 0; k < 4; ++k) {
                    float bv = -3.4e38f;
                    int bi = -1;
                    for (int i = 0; i < 32; ++i) {
                        if (r_slm[i] >= 0 && y_slm[i] > bv) { bv = y_slm[i]; bi = i; }
                    }
                    cand_val[tile * 4 + k] = bv;
                    cand_row[tile * 4 + k] = (bi >= 0) ? r_slm[bi] : -1;
                    if (bi >= 0) { y_slm[bi] = -3.4e38f; r_slm[bi] = -1; }
                }
            }
        });
    });
}

// Rescore top-64 candidates directly against target output.weight (C_S8R or C_S4R) + calibrated top-1 probability
template <int LM_CODE>
inline void mtp_proxy_rescore_code(sycl::queue& q, const float* x_rot, const uint8_t* lm_w, int V,
                                   const int32_t* d_dvocab, const float* tile_m, const float* tile_z,
                                   const float* cand_val, const int32_t* cand_row, int n_tiles,
                                   MtpProxyResult* d_out, const uint32_t* iq3s_grid = nullptr) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sx(sycl::range<1>(3072), h);
        sycl::local_accessor<float, 1> s_cval(sycl::range<1>(256), h);
        sycl::local_accessor<int32_t, 1> s_crow(sycl::range<1>(256), h);
        sycl::local_accessor<float, 1> s_exact(sycl::range<1>(64), h);
        sycl::local_accessor<float, 1> s_wz(sycl::range<1>(32), h);
        sycl::local_accessor<int32_t, 1> s_meta(sycl::range<1>(4), h);
        sycl::local_accessor<float, 1> s_best(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>(512, 512), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(0));  // 0..511
            const int sgid = tid >> 4;  // 0..31
            const int l = static_cast<int>(sg.get_local_linear_id());  // 0..15

            for (int i = tid; i < 3072; i += 512) sx[i] = x_rot[i];

            // Stage A: Each of 32 SG16 sub-groups finds its local top-8 -> 256 candidates
            const int total_cands = n_tiles * 4;
            float lv[8];
            int32_t lr[8];
            int nloc = 0;
            for (int idx = tid; idx < total_cands && nloc < 8; idx += 512) {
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
                        bv = lv[j]; br = lr[j]; bi = j;
                    }
                }
                float wv = bv;
                int32_t wr = br;
                for (int off = 1; off < 16; off <<= 1) {
                    const float ov = sycl::permute_group_by_xor(sg, wv, static_cast<unsigned>(off));
                    const int32_t orow = sycl::permute_group_by_xor(sg, wr, static_cast<unsigned>(off));
                    if (ov > wv || (ov == wv && orow >= 0 && (wr < 0 || orow < wr))) { wv = ov; wr = orow; }
                }
                if (l == 0) { s_cval[sgid * 8 + k] = wv; s_crow[sgid * 8 + k] = wr; }
                if (bi >= 0 && lr[bi] == wr) { lv[bi] = -3.4e38f; lr[bi] = -1; }
            }
            sycl::group_barrier(it.get_group());

            // Stage B: 256-element descending bitonic sort -> top-64 in s_cval[0..63], s_crow[0..63]
            for (int sz = 2; sz <= 256; sz <<= 1) {
                for (int stride = sz >> 1; stride > 0; stride >>= 1) {
                    if (tid < 256) {
                        const int ixj = tid ^ stride;
                        if (ixj > tid) {
                            const bool desc = (tid & sz) == 0;
                            const float va = s_cval[tid], vb = s_cval[ixj];
                            const int32_t ra = s_crow[tid], rb = s_crow[ixj];
                            const bool a_better = (va > vb) || (va == vb && ra >= 0 && (rb < 0 || ra < rb));
                            if (desc ? (!a_better) : a_better) {
                                s_cval[tid] = vb; s_crow[tid] = rb;
                                s_cval[ixj] = va; s_crow[ixj] = ra;
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            }

            if (tid == 0) {
                int nc = 0;
                for (int c = 0; c < 64; ++c) {
                    if (s_crow[c] >= 0 && s_cval[c] > -3.0e38f) ++nc;
                    else break;
                }
                s_meta[0] = nc;
            }
            sycl::group_barrier(it.get_group());

            // Stage C: 32 SG16 sub-groups compute exact dot products for up to 64 candidates directly from target output.weight!
            const int n_cand = s_meta[0];
            for (int c = sgid; c < n_cand; c += 32) {
                const int tok = d_dvocab[s_crow[c]];
                float acc = 0.f;
                if constexpr (LM_CODE == C_S8R) {
                    const uint8_t* wq = lm_w + static_cast<size_t>(tok) * 3072;
                    const sycl::half* sc = reinterpret_cast<const sycl::half*>(lm_w + static_cast<size_t>(V) * 3072) + static_cast<size_t>(tok) * 48;
                    for (int s = 0; s < 12; ++s) {
                        const int k = (s << 8) + l * 16;
                        const sycl::vec<uint32_t, 4> wv = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + k);
                        float xv[16];
#pragma unroll
                        for (int j = 0; j < 16; ++j) xv[j] = sx[k + j];
                        acc += s8_dot16(wv, xv) * static_cast<float>(sc[k >> 6]);
                    }
                } else if constexpr (LM_CODE == C_S4R) {
                    const uint8_t* wq = lm_w + static_cast<size_t>(tok) * 1536;
                    const sycl::half* sc = reinterpret_cast<const sycl::half*>(lm_w + static_cast<size_t>(V) * 1536) + static_cast<size_t>(tok) * 48;
                    for (int s = 0; s < 12; ++s) {
                        const int k = (s << 8) + l * 16;
                        const uint64_t wv = *reinterpret_cast<const uint64_t*>(wq + (k >> 1));
                        float xv[16];
                        float sumx = 0.f;
#pragma unroll
                        for (int j = 0; j < 16; ++j) { xv[j] = sx[k + j]; sumx += xv[j]; }
                        acc += s4_dot16(wv, xv, sumx) * static_cast<float>(sc[k >> 6]);
                    }
                } else {  // C_R4_IQ3S, C_SOA_IQ3_S, C_SOA_IQ4_XS, C_SOA_Q4_K, C_SOA_Q8_0
                    const float* sx_ptr = sx.get_multi_ptr<sycl::access::decorated::no>().get();
                    for (int s = 0; s < 12; ++s) {
                        acc += iq_soa16_lane_dot_sb(LM_CODE, lm_w, 3072, tok, s, l, sx_ptr + (s << 8), iq3s_grid);
                    }
                }
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (l == 0) s_exact[c] = acc;
            }
            sycl::group_barrier(it.get_group());

            if (tid == 0) {
                float bx = -3.4e38f;
                int bc = 0;
                for (int c = 0; c < n_cand; ++c) {
                    if (s_exact[c] > bx) { bx = s_exact[c]; bc = c; }
                }
                s_best[0] = bx;
                s_meta[1] = (n_cand > 0) ? s_crow[bc] : 0;
                s_meta[2] = (n_cand > 0) ? d_dvocab[s_crow[bc]] : 0;
            }
            sycl::group_barrier(it.get_group());

            // Stage D: Calibrated top-1 softmax probability
            const float best_ex = s_best[0];
            float z_part = 0.f;
            for (int t = tid; t < n_tiles; t += 512) {
                const float zt = tile_z[t];
                if (zt > 0.f) z_part += zt * sycl::exp(tile_m[t] - best_ex);
            }
            z_part = sycl::reduce_over_group(sg, z_part, sycl::plus<float>());
            if (l == 0) s_wz[sgid] = z_part;
            sycl::group_barrier(it.get_group());

            if (tid == 0) {
                float z_tot = 0.f;
                for (int w = 0; w < 32; ++w) z_tot += s_wz[w];
                for (int c = 0; c < n_cand; ++c) z_tot += sycl::exp(s_exact[c] - best_ex) - sycl::exp(s_cval[c] - best_ex);
                d_out->tok = s_meta[2];
                d_out->prob = 1.0f / sycl::fmax(1.0f, z_tot);
                d_out->logit = best_ex;
                d_out->row = s_meta[1];
            }
        });
    });
}

inline void mtp_proxy_head(sycl::queue& q, const float* x, bool fwht, int lm_code, const uint8_t* lm_w, int V,
                           const int32_t* d_dvocab, const sycl::vec<uint32_t, 4>* proxy_codes,
                           const sycl::vec<sycl::half, 2>* proxy_scales, int n_tiles,
                           float* d_x_rot, MtpActBlk32* d_act_blk, float* d_tile_m, float* d_tile_z,
                           float* d_cand_val, int32_t* d_cand_row, MtpProxyResult* d_out,
                           const uint32_t* iq3s_grid = nullptr) {
    mtp_proxy_quant_x(q, x, fwht, d_x_rot, d_act_blk);
    mtp_proxy_score(q, d_act_blk, d_dvocab, proxy_codes, proxy_scales, n_tiles, d_tile_m, d_tile_z, d_cand_val, d_cand_row);
    if (lm_code == C_S4R)
        mtp_proxy_rescore_code<C_S4R>(q, d_x_rot, lm_w, V, d_dvocab, d_tile_m, d_tile_z, d_cand_val, d_cand_row, n_tiles, d_out);
    else if (lm_code == C_R4_IQ3S)
        mtp_proxy_rescore_code<C_R4_IQ3S>(q, d_x_rot, lm_w, V, d_dvocab, d_tile_m, d_tile_z, d_cand_val, d_cand_row, n_tiles, d_out);
    else if (lm_code == C_SOA_IQ3_S)
        mtp_proxy_rescore_code<C_SOA_IQ3_S>(q, d_x_rot, lm_w, V, d_dvocab, d_tile_m, d_tile_z, d_cand_val, d_cand_row, n_tiles, d_out, iq3s_grid);
    else if (lm_code == C_SOA_IQ4_XS)
        mtp_proxy_rescore_code<C_SOA_IQ4_XS>(q, d_x_rot, lm_w, V, d_dvocab, d_tile_m, d_tile_z, d_cand_val, d_cand_row, n_tiles, d_out);
    else if (lm_code == C_SOA_Q4_K)
        mtp_proxy_rescore_code<C_SOA_Q4_K>(q, d_x_rot, lm_w, V, d_dvocab, d_tile_m, d_tile_z, d_cand_val, d_cand_row, n_tiles, d_out);
    else if (lm_code == C_SOA_Q8_0)
        mtp_proxy_rescore_code<C_SOA_Q8_0>(q, d_x_rot, lm_w, V, d_dvocab, d_tile_m, d_tile_z, d_cand_val, d_cand_row, n_tiles, d_out);
    else
        mtp_proxy_rescore_code<C_S8R>(q, d_x_rot, lm_w, V, d_dvocab, d_tile_m, d_tile_z, d_cand_val, d_cand_row, n_tiles, d_out);
}

// -----------------------------------------------------------------------------
// 6. Batched GDP history recording (for T=2..8 verify) + 1-launch GPU rollback
// -----------------------------------------------------------------------------
inline void gdp_conv_hist_f32(sycl::queue& q, const float* proj, int proj_stride, float* prev, float* prev_hist,
                              const float* wc_f32, float* co, int T, int C) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> id) {
        const int c = static_cast<int>(id[0]);
        float p0 = prev[c], p1 = prev[static_cast<size_t>(C) + c], p2 = prev[2 * static_cast<size_t>(C) + c];
        const float w0 = wc_f32[static_cast<size_t>(c) * 4 + 0];
        const float w1 = wc_f32[static_cast<size_t>(c) * 4 + 1];
        const float w2 = wc_f32[static_cast<size_t>(c) * 4 + 2];
        const float w3 = wc_f32[static_cast<size_t>(c) * 4 + 3];
        for (int t = 0; t < T; ++t) {
            const float x = proj[static_cast<size_t>(t) * proj_stride + c];
            const float acc = p0 * w0 + p1 * w1 + p2 * w2 + x * w3;
            co[static_cast<size_t>(t) * C + c] = acc / (1.0f + sycl::exp(-acc));
            p0 = p1; p1 = p2; p2 = x;
            if (prev_hist) {
                float* ph = prev_hist + static_cast<size_t>(t) * 3 * C;
                ph[c] = p0;
                ph[static_cast<size_t>(C) + c] = p1;
                ph[2 * static_cast<size_t>(C) + c] = p2;
            }
        }
        prev[c] = p0;
        prev[static_cast<size_t>(C) + c] = p1;
        prev[2 * static_cast<size_t>(C) + c] = p2;
    });
}

inline void gdp_conv_hist(sycl::queue& q, const float* proj, int proj_stride, float* prev, float* prev_hist,
                          const uint16_t* wc_bf16, float* co, int T, int C) {
    // Runs step-by-step on each channel c so prev_hist[t] records exact post-token-t conv state!
    q.parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> id) {
        const int c = static_cast<int>(id[0]);
        float p0 = prev[c], p1 = prev[static_cast<size_t>(C) + c], p2 = prev[2 * static_cast<size_t>(C) + c];
        const float w0 = bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 0]);
        const float w1 = bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 1]);
        const float w2 = bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 2]);
        const float w3 = bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 3]);
        for (int t = 0; t < T; ++t) {
            const float x = proj[static_cast<size_t>(t) * proj_stride + c];
            const float acc = p0 * w0 + p1 * w1 + p2 * w2 + x * w3;
            co[static_cast<size_t>(t) * C + c] = acc / (1.0f + sycl::exp(-acc));
            p0 = p1; p1 = p2; p2 = x;
            if (prev_hist) {
                float* ph = prev_hist + static_cast<size_t>(t) * 3 * C;
                ph[c] = p0;
                ph[static_cast<size_t>(C) + c] = p1;
                ph[2 * static_cast<size_t>(C) + c] = p2;
            }
        }
        prev[c] = p0;
        prev[static_cast<size_t>(C) + c] = p1;
        prev[2 * static_cast<size_t>(C) + c] = p2;
    });
}

inline void gdp_scan_hist(sycl::queue& q, float* S, float* S_hist, const float* qn, const float* kn,
                          const float* co, const float* beta, const float* decay, float* out, int T) {
    const size_t nrow = 24 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nrow * 16, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int row = static_cast<int>(it.get_global_id(0) >> 4);
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int hh = row >> 6, v = row & 63;
            float s[8];
            float* Sr = S + static_cast<size_t>(row) * 128;
            for (int e = 0; e < 8; ++e) s[e] = Sr[l + 16 * e];
            for (int t = 0; t < T; ++t) {
                const float dc = decay[static_cast<size_t>(t) * 24 + hh];
                for (int e = 0; e < 8; ++e) s[e] *= dc;
                const float* kt = kn + (static_cast<size_t>(t) * 72 + hh * 3) * 128;
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    float pred = 0.f;
                    for (int e = 0; e < 8; ++e) pred += s[e] * kt[p * 128 + l + 16 * e];
                    pred = sycl::reduce_over_group(sg, pred, sycl::plus<float>());
                    const float vp = co[static_cast<size_t>(t) * 16896 + 12288 + (hh * 3 + p) * 64 + v];
                    const float bt = beta[static_cast<size_t>(t) * 72 + hh * 3 + p];
                    const float dlt = (vp - pred) * bt;
                    for (int e = 0; e < 8; ++e) s[e] += dlt * kt[p * 128 + l + 16 * e];
                }
                const float* qt = qn + (static_cast<size_t>(t) * 24 + hh) * 128;
                float o = 0.f;
                for (int e = 0; e < 8; ++e) o += s[e] * qt[l + 16 * e];
                o = sycl::reduce_over_group(sg, o, sycl::plus<float>());
                if (l == 0) out[(static_cast<size_t>(t) * 24 + hh) * 64 + v] = o;
                if (S_hist) {
                    float* Sh = S_hist + static_cast<size_t>(t) * (24 * 64 * 128) + static_cast<size_t>(row) * 128;
                    for (int e = 0; e < 8; ++e) Sh[l + 16 * e] = s[e];
                }
            }
            for (int e = 0; e < 8; ++e) Sr[l + 16 * e] = s[e];
        });
    });
}

// One-launch rollback of all 32 GDP layers (S + conv_prev) to post-token-slot `slot` (0..HIST_SLOTS-1)
inline void gdp_rollback_all(sycl::queue& q, const GdpRollbackDesc* descs, int n_rb, int slot, uint32_t max_count) {
    if (n_rb <= 0) return;
    const size_t g1 = ((static_cast<size_t>(max_count) + 255) / 256) * 256;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_rb), g1), sycl::range<2>(1, 256)),
                       [=](sycl::nd_item<2> it) {
            const int idx = static_cast<int>(it.get_group(0));
            const uint32_t off = static_cast<uint32_t>(it.get_global_id(1));
            const GdpRollbackDesc d = descs[idx];
            if (off < d.count) d.dst[off] = d.hist[static_cast<size_t>(slot) * d.count + off];
        });
    });
}

// Batched device-side MultiItem builder for T=2..8 verify windows when async_ok (0 host sync!)
inline void moe_prep_items_batch(sycl::queue& q, const int32_t* idx, const ExpDev* ed, MultiItem* items,
                                 float* xin_b, float* h_b, float* eo, uint8_t* f1, uint8_t* f2,
                                 unsigned long long* cnt, int Tn) {
    const int n = Tn * 10;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        const int p = static_cast<int>(id[0]);
        const ExpDev d = ed[idx[p]];
        items[p] = MultiItem{d.ptr, xin_b + static_cast<size_t>(p) * 768, h_b + static_cast<size_t>(p) * 4096, d.w1_code, 0};
        items[n + p] = MultiItem{d.ptr + d.w2_off, h_b + static_cast<size_t>(p) * 4096, eo + static_cast<size_t>(p) * 768, d.w2_code, 0};
        f1[p] = d.rot1;
        f2[p] = d.rot2;
        sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> a0(cnt[0]), a1(cnt[1]);
        a1.fetch_add(1ull);
        if (d.vram) a0.fetch_add(1ull);
    });
}

// Deduplicated device-side BatchMultiItem builder for T=2..8 verify windows when async_ok (0 host sync!).
// Uses an O(1) 512-entry SLM direct-map to group identical experts (up to 4 tokens/item) in ~1.5 us!
inline void moe_prep_items_dedup(sycl::queue& q, const int32_t* idx, const ExpDev* ed,
                                 BatchMultiItem* b1, BatchMultiItem* b2, int32_t* d_nuniq,
                                 float* xin_b, float* h_b, float* eo, uint8_t* f1, uint8_t* f2,
                                 unsigned long long* cnt, int Tn, bool by_tok = false) {
    const int n = Tn * 10;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int16_t, 1> e2u(sycl::range<1>(512), h);
        h.parallel_for(sycl::nd_range<1>(64, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int tid = static_cast<int>(it.get_local_id(0));
            for (int i = tid; i < 512; i += 64) e2u[i] = -1;
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                int nu = 0;
                unsigned long long hits = 0;
                for (int p = 0; p < n; ++p) {
                    const int32_t e = idx[p];
                    const ExpDev d = ed[e];
                    f1[p] = d.rot1;
                    f2[p] = d.rot2;
                    if (d.vram) ++hits;
                    const size_t xrow = by_tok ? static_cast<size_t>(p / 10) : static_cast<size_t>(p);
                    const int u = e2u[e];
                    if (u >= 0 && b1[u].cnt < 4) {
                        const int c = b1[u].cnt;
                        b1[u].x[c] = xin_b + xrow * 768;
                        b1[u].y[c] = h_b + static_cast<size_t>(p) * 4096;
                        b1[u].cnt = c + 1;
                        b2[u].x[c] = h_b + static_cast<size_t>(p) * 4096;
                        b2[u].y[c] = eo + static_cast<size_t>(p) * 768;
                        b2[u].cnt = c + 1;
                    } else {
                        e2u[e] = static_cast<int16_t>(nu);
                        BatchMultiItem m1{};
                        m1.W = d.ptr;
                        m1.x[0] = xin_b + xrow * 768;
                        m1.y[0] = h_b + static_cast<size_t>(p) * 4096;
                        m1.code = d.w1_code;
                        m1.cnt = 1;
                        b1[nu] = m1;
                        BatchMultiItem m2{};
                        m2.W = d.ptr + d.w2_off;
                        m2.x[0] = h_b + static_cast<size_t>(p) * 4096;
                        m2.y[0] = eo + static_cast<size_t>(p) * 768;
                        m2.code = d.w2_code;
                        m2.cnt = 1;
                        b2[nu] = m2;
                        ++nu;
                    }
                }
                d_nuniq[0] = nu;
                cnt[0] += hits;
                cnt[1] += static_cast<unsigned long long>(n);
            }
        });
    });
}

// Replicate zin[t][768] -> xin_b[t*10 + j][768] + optional FWHT128 per row flag (1 launch for verify T=2..8!)
inline void fwht128_verify_in(sycl::queue& q, const float* zin, float* xin_b, int Tn, const uint8_t* flag) {
    const int nrows = Tn * 10;
    const size_t nblocks = static_cast<size_t>(nrows) * 6;
    const size_t gsz = (nblocks * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t b = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (b >= nblocks) return;
            const size_t row = b / 6, blk = b % 6;
            const size_t tok = row / 10;
            const float* sp = zin + tok * 768 + blk * 128 + l * 8;
            float* p = xin_b + b * 128 + l * 8;
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = sp[e];
            if (flag[row]) {
#pragma unroll
                for (int s = 1; s < 8; s <<= 1)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if ((e & s) == 0) { const float a = v[e], c = v[e + s]; v[e] = a + c; v[e + s] = a - c; }
#pragma unroll
                for (int s = 1; s < 16; s <<= 1) {
                    const bool hi = (l & s) != 0;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float o = sycl::permute_group_by_xor(sg, v[e], static_cast<unsigned>(s));
                        v[e] = hi ? (o - v[e]) : (v[e] + o);
                    }
                }
                constexpr float inv = 0.08838834764831845f;
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] *= inv;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) p[e] = v[e];
        });
    });
}

}  // namespace ncsy
