// metal/kernels/qsa_prompt.metal - QSA attention for a PROMPT chunk on the matrix units (after qsa.metal: QH, QKV, QD,
// QBUDGET, QCH, QsaArgs).  The same split-K partials as qsa_attn (part [t][chunk][QH][QD + 2]: acc, then m, l), so
// qsa_merge is unchanged; per (chunk of QCH = 64 selected cells, kv head g, token t) one simdgroup:
//   S[HPG x 64] = Qh[HPG x 256] . K^T / 16   MSL 4 uses matmul2d; MSL 3 uses 8x8 simdgroup_matrix tiles
//                                             with K (int8 * fp16 scale per 64) staged as fp16
//   per head: m = max, p = exp(s - m), l = sum p (fp32, through threadgroup memory), P -> fp16
//   acc[12 x 256] = P[12 x 64] . V[64 x 256]  four 64-dim matmuls, V decoded into the right input
// The operands are fp16 (q rounded from fp32; k, v = int8 * scale rounded): to rounding of qsa_attn's fp32.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
#ifndef STRATA_COOP_K4
#define STRATA_COOP_K4
// function constant 7: the right-input cooperative tensor holds runs of 4 consecutive k at one n per lane (the M5's
// layout; tests/coop_layout).  false (the M4: runs of 2 n at one k): every element decoded on its own.
constant bool COOP_K4 [[function_constant(7)]];
constant bool coop_k4 = is_function_constant_defined(COOP_K4) ? COOP_K4 : true;
#endif

// a bisection probe (function constant 8): stop at stage n and write m = n (1: after the ids, 2: after S, 3: after
// the softmax); 0 = normal
constant int QSA_STOP [[function_constant(8)]];
constant int qsa_stop = is_function_constant_defined(QSA_STOP) ? QSA_STOP : 0;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// grid (chunks, QKV, n_tok), 32 threads.  qh: the q heads as fp16 [t][QH][QD] (qcur rounded).
kernel void qsa_attn_mm(device const half* qh [[buffer(0)]], device const char* kq [[buffer(1)]],
                        device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                        device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                        device float* part [[buffer(6)]], constant QsaArgs& a [[buffer(7)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV, NCH = (QBUDGET + QCH - 1) / QCH;
    threadgroup float s[16 * QCH];
    threadgroup half p[16 * QCH];
    threadgroup int cid[QCH];
    threadgroup half vs[QCH][4];
    const int chunk = int(tg.x), g = int(tg.y), t = int(tg.z);
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int c0 = chunk * QCH;
    device float* pp = part + ((uint(t) * NCH + chunk) * QH + g * HPG) * (QD + 2);
    if (uint(c0) >= width) {
        if (lane < HPG) { pp[lane * (QD + 2) + QD] = -INFINITY; pp[lane * (QD + 2) + QD + 1] = 0.0f; }
        return;
    }
    const int nc = min(QCH, int(width) - c0);
    for (int c = lane; c < QCH; c += 32) {
        const int id = c < nc ? ids[t * QBUDGET + c0 + c] : -1;
        cid[c] = id;
        for (int j = 0; j < 4; ++j) vs[c][j] = id >= 0 ? vsc[(uint(id) * QKV + g) * 4 + j] : half(0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 1) { if (lane < HPG) { pp[lane * (QD + 2) + QD] = 1.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; } return; }
    // ---- S = Q K^T
    {
        constexpr auto desc = matmul2d_descriptor(16, QCH, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ((device half*)qh + (uint(t) * QH + g * HPG) * QD,
                                                                   dextents<int32_t, 2>(QD, HPG));
        auto rk = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto tA = tQ.template slice<32, 16>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>, float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int k0 = 0; k0 < QD; k0 += 32) {
            if (!coop_k4) {
                for (uint16_t i = 0; i < rk.get_capacity(); ++i) {
                    const auto ix = rk.get_multidimensional_index(i);
                    const int k = k0 + ix[0], id = cid[ix[1]];
                    // the row is clamped and the select is on the value: a select with the device load in the arm
                    // loses the threadgroup on the M1 (macOS 26, measured); the discarded value cannot matter
                    const uint row = uint(max(id, 0)) * QKV + g;
                    const float v = float(kq[row * QD + k]) * float(ksc[row * 4 + (k >> 6)]);
                    rk[i] = id >= 0 ? half(v) : half(0.0f);
                }
            } else
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                const auto ix = rk.get_multidimensional_index(i);
                const int k = k0 + ix[0], c = ix[1], id = cid[c];
                half4 w = half4(0.0h);
                if (id >= 0) {
                    const uint row = uint(id) * QKV + g;
                    const char4 q4 = *(device const char4*)(kq + row * QD + k);
                    w = half4(float4(q4) * float(ksc[row * 4 + (k >> 6)]));
                }
                rk[i] = w.x; rk[i + 1] = w.y; rk[i + 2] = w.z; rk[i + 3] = w.w;
            }
            tA = tQ.template slice<32, 16>(k0, 0);
            op.run(tA, rk, acc);
        }
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(s, dextents<int32_t, 2>(QCH, 16));
        acc.store(tS);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 2) { if (lane < HPG) { pp[lane * (QD + 2) + QD] = 2.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; } return; }
    // ---- softmax pieces per head (lane = head for the reductions; 12 heads)
    float mh = -INFINITY, lh = 0.0f;
    if (lane < HPG) {
        for (int c = 0; c < nc; ++c) mh = max(mh, s[lane * QCH + c] * 0.0625f);
        for (int c = 0; c < QCH; ++c) {
            const float e = c < nc ? exp(s[lane * QCH + c] * 0.0625f - mh) : 0.0f;
            lh += e;
            p[lane * QCH + c] = half(e);
        }
    } else if (lane < 16) {
        for (int c = 0; c < QCH; ++c) p[lane * QCH + c] = half(0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 3) { if (lane < HPG) { pp[lane * (QD + 2) + QD] = 3.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; } return; }
    // ---- acc = P V, 64 dims at a time
    {
        // K = 32 cells a run (two runs a 64-cell chunk): K = 64 runs compute garbage on the M4
        constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, 16));
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tO(pp, dextents<int32_t, 2>(QD + 2, HPG));
        for (int d0 = 0; d0 < QD; d0 += 64) {
            auto rv = op.template get_right_input_cooperative_tensor<half, half, float>();
            auto tPh = tP.template slice<32, 16>(0, 0);
            auto acc = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i)) acc[i] = 0.0f;
            for (int c0 = 0; c0 < QCH; c0 += 32) {
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < rv.get_capacity(); ++i) {
                    const auto ix = rv.get_multidimensional_index(i);   // (cell, dim)
                    const int c = c0 + ix[0], d = d0 + ix[1], id = cid[c];
                    const uint row = uint(max(id, 0)) * QKV + g;   // clamped, as in the S fill above
                    const float v = float(vq[row * QD + d]) * float(vs[c][d >> 6]);
                    rv[i] = id >= 0 ? half(v) : half(0.0f);
                }
                tPh = tP.template slice<32, 16>(c0, 0);
                op.run(tPh, rv, acc);
            }
            if (qsa_stop == 4) {   // the bisection: the old direct store into the 258-float rows
                auto mO = tO.slice(d0, 0);
                acc.store(mO);
                continue;
            }
            // through threadgroup memory (s is free now): a matmul2d store into rows of QD + 2 floats loses the
            // whole threadgroup on the M4
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tT(s, dextents<int32_t, 2>(64, 16));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc.store(tT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int it = lane; it < HPG * 64; it += 32) pp[(it >> 6) * (QD + 2) + d0 + (it & 63)] = s[it];
        }
    }
    if (lane < HPG) { pp[lane * (QD + 2) + QD] = mh; pp[lane * (QD + 2) + QD + 1] = lh; }
}

#else
// Metal 3 path: 8x8 simdgroup-matrix tiles for QK and PV. The key and value
// tiles are dequantized to half in shared staging; P remains fp16 through PV.
// Static storage is 15,616 B for HPG=8, 23,040 B for HPG=12.
kernel void qsa_attn_mm(device const half* qh [[buffer(0)]], device const char* kq [[buffer(1)]],
                        device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                        device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                        device float* part [[buffer(6)]], constant QsaArgs& a [[buffer(7)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV, NCH = (QBUDGET + QCH - 1) / QCH;
#if ((QH / QKV) % 8) != 0
    threadgroup half qs[8 * QD];
#endif
    threadgroup half ks[8 * QD];
    threadgroup half vs[QCH * 64];
    threadgroup float scores[(((QH / QKV + 7) / 8) * 8) * QCH];
    threadgroup half probs[(((QH / QKV + 7) / 8) * 8) * QCH];
#if ((QH / QKV) % 8) != 0
    threadgroup float out_tile[8 * 8];
#endif
    threadgroup int cid[QCH];
    const int chunk = int(tg.x), g = int(tg.y), t = int(tg.z);
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int c0 = chunk * QCH;
    device float* pp = part + ((uint(t) * NCH + chunk) * QH + g * HPG) * (QD + 2);
    if (uint(c0) >= width) {
        if (lane < HPG) { pp[lane * (QD + 2) + QD] = -INFINITY; pp[lane * (QD + 2) + QD + 1] = 0.0f; }
        return;
    }
    const int nc = min(QCH, int(width) - c0);
    for (int c = lane; c < QCH; c += 32) {
        const int id = c < nc ? ids[t * QBUDGET + c0 + c] : -1;
        cid[c] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 1) {
        if (lane < HPG) { pp[lane * (QD + 2) + QD] = 1.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; }
        return;
    }
    // S = Q K^T, eight selected cells and eight query heads per matrix tile.
    for (int h0 = 0; h0 < HPG; h0 += 8) {
#if ((QH / QKV) % 8) != 0
        for (int i = lane; i < 8 * QD; i += 32) {
            const int h = i / QD, d = i - h * QD;
            qs[i] = h0 + h < HPG ? qh[(uint(t) * QH + uint(g * HPG + h0 + h)) * QD + d] : half(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
        for (int cb = 0; cb < QCH; cb += 8) {
            if (coop_k4) {
                for (int i = int(lane) * 4; i < 8 * QD; i += 32 * 4) {
                    const int c = cb + i / QD, d = i - (i / QD) * QD, id = cid[c];
                    half4 w = half4(0.0h);
                    if (id >= 0) {
                        const uint row = uint(id) * QKV + uint(g);
                        const char4 q4 = *(device const char4*)(kq + row * QD + d);
                        w = half4(float4(q4) * float(ksc[row * 4 + (d >> 6)]));
                    }
                    ks[i] = w.x; ks[i + 1] = w.y; ks[i + 2] = w.z; ks[i + 3] = w.w;
                }
            } else {
                for (int i = lane; i < 8 * QD; i += 32) {
                    const int c = cb + i / QD, d = i - (i / QD) * QD, id = cid[c];
                    half x = half(0.0f);
                    if (id >= 0) {
                        const uint row = uint(id) * QKV + uint(g);
                        x = half(float(kq[row * QD + d]) * float(ksc[row * 4 + (d >> 6)]));
                    }
                    ks[i] = x;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int k0 = 0; k0 < QD; k0 += 8) {
                simdgroup_matrix<half, 8, 8> qa, kb;
#if ((QH / QKV) % 8) != 0
                simdgroup_load(qa, qs + k0, QD);
#else
                simdgroup_load(qa, qh + (uint(t) * QH + uint(g * HPG + h0)) * QD + k0, QD);
#endif
                simdgroup_load(kb, ks + k0, QD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, qa, kb, acc);
            }
            simdgroup_store(acc, scores + h0 * QCH + cb, QCH);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 2) {
        if (lane < HPG) { pp[lane * (QD + 2) + QD] = 2.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; }
        return;
    }
    float mh = -INFINITY, lh = 0.0f;
    if (lane < 16) {
        if (lane < HPG) {
            for (int c = 0; c < nc; ++c) mh = max(mh, scores[lane * QCH + c] * 0.0625f);
            for (int c = 0; c < QCH; ++c) {
                const float e = c < nc ? exp(scores[lane * QCH + c] * 0.0625f - mh) : 0.0f;
                lh += e;
                probs[lane * QCH + c] = half(e);
            }
        } else if (lane < ((HPG + 7) / 8) * 8) {
            for (int c = 0; c < QCH; ++c) probs[lane * QCH + c] = half(0.0f);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 3) {
        if (lane < HPG) { pp[lane * (QD + 2) + QD] = 3.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; }
        return;
    }
    // P V. Stage 64 values per cell once, then store complete 8x8 output tiles
    // directly to the padded partial rows when HPG is a multiple of eight.
    for (int h0 = 0; h0 < HPG; h0 += 8) {
#if ((QH / QKV) % 8) != 0
        const int nh = min(8, HPG - h0);
#endif
        for (int dBase = 0; dBase < QD; dBase += 64) {
            for (int i = lane; i < QCH * 64; i += 32) {
                const int c = i / 64, d = dBase + (i & 63), id = cid[c];
                half x = half(0.0f);
                if (id >= 0) {
                    const uint row = uint(id) * QKV + uint(g);
                    x = half(float(vq[row * QD + d]) * float(vsc[row * 4 + (d >> 6)]));
                }
                vs[i] = x;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int dSub = 0; dSub < 64; dSub += 8) {
                simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int c1 = 0; c1 < QCH; c1 += 8) {
                    simdgroup_matrix<half, 8, 8> pa, vb;
                    simdgroup_load(pa, probs + h0 * QCH + c1, QCH);
                    simdgroup_load(vb, vs + c1 * 64 + dSub, 64);
                    simdgroup_multiply_accumulate(acc, pa, vb, acc);
                }
#if ((QH / QKV) % 8) == 0
                simdgroup_store(acc, pp + h0 * (QD + 2) + dBase + dSub, QD + 2);
#else
                simdgroup_store(acc, out_tile, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = lane; i < nh * 8; i += 32)
                    pp[(h0 + i / 8) * (QD + 2) + dBase + dSub + i % 8] = out_tile[i];
                simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (lane < HPG) { pp[lane * (QD + 2) + QD] = mh; pp[lane * (QD + 2) + QD + 1] = lh; }
}

#endif

// qcur (fp32) -> fp16 for qsa_attn_mm
kernel void qsa_q_f16(device const float* q [[buffer(0)]], device half* qh [[buffer(1)]], constant uint& n [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid < n) qh[gid] = half(q[gid]);
}

// qsa_merge for a prompt chunk with the fp16 output the attn_output GEMM reads: qsa_merge's y, as half, at [t][h][d]
// (qsa_merge writes y into the first plane of the prepared activations and act_f16 rounds that plane to half; here one
// pass, bitwise the same halves, and no other plane or sum).  grid (QH, n_tok), 256 threads.
kernel void qsa_merge_h(device const float* part [[buffer(0)]], device const float* qfull [[buffer(1)]],
                        device half* xh [[buffer(2)]], constant QsaArgs& a [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int h = int(tg.x), t = int(tg.y);
    const int nchunks = (QBUDGET + QCH - 1) / QCH;
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int nc = int((width + QCH - 1) / QCH);
    device const float* pp = part + (uint(t) * nchunks * QH + uint(h)) * (QD + 2);
    float M = -INFINITY;
    for (int k = 0; k < nc; ++k) M = max(M, pp[k * QH * (QD + 2) + QD]);
    float L = 0.0f, o = 0.0f;
    for (int k = 0; k < nc; ++k) {
        device const float* q = pp + k * QH * (QD + 2);
        const float e = exp(q[QD] - M);
        L = fma(q[QD + 1], e, L);
        o = fma(q[tid], e, o);
    }
    o = (L > 0.0f) ? o / L : 0.0f;   // an empty row (M stays -INFINITY) makes exp(-inf - -inf) NaN; see qsa.metal
    const float gate = qfull[(t * QH + h) * 2 * QD + QD + tid];
    const float y = o * (1.0f / (1.0f + exp(-gate)));
    xh[(uint(t) * QH + uint(h)) * QD + tid] = half(y);
}

// qsa_score as a GEMM (fp32 operands, so the selection sees qsa_score's values to fp32 rounding): S[(t, h)][b] =
// qidx[t][h] . pooled[b] for 16 tokens x IH heads (64 rows) by 64 blocks a threadgroup; the epilogue sums relu over
// the heads.  The tail block n_bid (the `dead` key, + 1e9 when it has cells) and blocks past it are left to the
// scalar path: the tail is scored here by one simdgroup a token; blocks > n_bid are not written (qsa_topk reads
// b <= n_bid).  grid (ceil(max blocks / 64), ceil(T / 16)), 128 threads.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
kernel void qsa_score_mm(device const float* qidx [[buffer(0)]], device const float* pooled [[buffer(1)]],
                         device const float* dead [[buffer(2)]], device float* scores [[buffer(3)]],
                         constant QsaArgs& a [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float ot[64 * 64];
    const int b0 = int(tg.x) * 64, t0 = int(tg.y) * 16;
    const uint nb_all = (a.pos0 + a.n_tok) / 4 + 1;   // blocks any token of the chunk can score
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tQ((device float*)qidx, dextents<int32_t, 2>(ID, int(a.n_tok) * IH));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tK((device float*)pooled, dextents<int32_t, 2>(ID, int(nb_all)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(ot, dextents<int32_t, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tQ.slice(0, t0 * IH);
    auto mB = tK.slice(0, b0);
    op.run(mA, mB, tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = a.max_cells / 4 + 2;
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int tt = idx >> 6, j = idx & 63, t = t0 + tt, b = b0 + j;
        if (t >= int(a.n_tok)) continue;
        const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2;
        if (uint(b) >= n_bid) continue;
        float s = 0.0f;
        for (int h = 0; h < IH; ++h) s += max(ot[(tt * IH + h) * 64 + j], 0.0f);
        scores[uint(t) * stride + b] = s;
    }
    // the tail block of each token in this threadgroup's block range (the first column threadgroup does it)
    if (tg.x == 0)
        for (int tt = sg; tt < 16; tt += 4) {
            const int t = t0 + tt;
            if (t >= int(a.n_tok)) break;
            const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2;
            float k[4];
            for (int i = 0; i < 4; ++i) k[i] = dead[lane + 32 * i];
            float s = 0.0f;
            for (int h = 0; h < IH; ++h) {
                float d = 0.0f;
                for (int i = 0; i < 4; ++i) d = fma(qidx[(t * IH + h) * ID + lane + 32 * i], k[i], d);
                d = simd_sum(d);
                s += max(d, 0.0f);
            }
            if ((n_kv & 3) != 0) s += 1e9f;
            if (lane == 0) scores[uint(t) * stride + n_bid] = s;
        }
}

#else
kernel void qsa_score_mm(device const float* qidx [[buffer(0)]], device const float* pooled [[buffer(1)]],
                         device const float* dead [[buffer(2)]], device float* scores [[buffer(3)]],
                         constant QsaArgs& a [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float ot[64 * 64];  // 16,384 bytes
    const int t0 = int(tg.y) * 16;
    const int m0 = int(tg.y) * 64 + (int(sg) >> 1) * 32;
    const uint nb_all = (a.pos0 + a.n_tok) / 4 + 1;
    const int b0 = int(tg.x) * 64;
    const int n0 = b0 + (int(sg) & 1) * 32;
    // Matrix loads cover complete 64-row/column tiles. Use the scalar QSA
    // reduction for the final partial token or block tile to keep every load in bounds.
    if (t0 + 16 > int(a.n_tok) || uint(b0 + 64) > nb_all) {
        const uint stride = a.max_cells / 4 + 2;
        for (int tt = int(sg); tt < 16; tt += 4) {
            const int t = t0 + tt;
            if (t >= int(a.n_tok)) continue;
            const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2;
            for (int b = b0; b < min(b0 + 64, int(n_bid)); ++b) {
                float value = 0.0f;
                for (int h = 0; h < IH; ++h) {
                    float d = 0.0f;
                    for (int i = 0; i < 4; ++i)
                        d = fma(qidx[(t * IH + h) * ID + lane + 32 * i], pooled[uint(b) * ID + lane + 32 * i], d);
                    value += max(simd_sum(d), 0.0f);
                }
                if (lane == 0) scores[uint(t) * stride + uint(b)] = value;
            }
            if (tg.x == 0) {
                float value = 0.0f;
                for (int h = 0; h < IH; ++h) {
                    float d = 0.0f;
                    for (int i = 0; i < 4; ++i)
                        d = fma(qidx[(t * IH + h) * ID + lane + 32 * i], dead[lane + 32 * i], d);
                    value += max(simd_sum(d), 0.0f);
                }
                if ((n_kv & 3) != 0) value += 1e9f;
                if (lane == 0) scores[uint(t) * stride + n_bid] = value;
            }
        }
        return;
    }
    simdgroup_matrix<float, 8, 8> acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
    for (int k = 0; k < ID; k += 8) {
        simdgroup_matrix<float, 8, 8> qa[4], kb[4];
        for (int i = 0; i < 4; ++i)
            simdgroup_load(qa[i], qidx + (m0 + 8 * i) * ID + k, ID);
        for (int j = 0; j < 4; ++j)
            simdgroup_load(kb[j], pooled + (n0 + 8 * j) * ID + k, ID, ulong2(0, 0), true);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], qa[i], kb[j], acc[i][j]);
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], ot + (m0 - t0 * IH + 8 * i) * 64 + n0 - int(tg.x) * 64 + 8 * j, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = a.max_cells / 4 + 2;
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int tt = idx >> 6, j = idx & 63, t = t0 + tt, b = int(tg.x) * 64 + j;
        if (t >= int(a.n_tok)) continue;
        const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2;
        if (uint(b) >= n_bid) continue;
        float s = 0.0f;
        for (int h = 0; h < IH; ++h) s += max(ot[(tt * IH + h) * 64 + j], 0.0f);
        scores[uint(t) * stride + uint(b)] = s;
    }
    if (tg.x == 0)
        for (int tt = sg; tt < 16; tt += 4) {
            const int t = t0 + tt;
            if (t >= int(a.n_tok)) break;
            const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2;
            float s = 0.0f;
            for (int h = 0; h < IH; ++h) {
                float d = 0.0f;
                for (int i = 0; i < 4; ++i)
                    d = fma(qidx[(t * IH + h) * ID + lane + 32 * i], dead[lane + 32 * i], d);
                s += max(simd_sum(d), 0.0f);
            }
            if ((n_kv & 3) != 0) s += 1e9f;
            if (lane == 0) scores[uint(t) * stride + n_bid] = s;
        }
}

#endif

// qsa_flash: the whole attention of a (kv head g, token t) in one threadgroup (no split-K partials, no merge): the
// width selected cells in chunks of 64 with an online softmax; 4 simdgroups, simdgroup s owns dims 64 s .. 64 s + 63
// (its slice of S's K sum and its 64 output dims).  Out: xq = (acc / l) * sigmoid(gate) as fp16 (attn_output's GEMM
// operand).  grid (QKV, n_tok), 128 threads.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
kernel void qsa_flash(device const half* qh [[buffer(0)]], device const char* kq [[buffer(1)]],
                      device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                      device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                      device const float* qfull [[buffer(6)]], device half* xqh [[buffer(7)]], constant QsaArgs& a [[buffer(8)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV;
    threadgroup float sp[4][16 * QCH];
    threadgroup half p[16 * QCH];
    threadgroup int cid[QCH];
    threadgroup float vs[QCH];
    threadgroup float fac[16], lsum[16], mrun[16];
    const int g = int(tg.x), t = int(tg.y);
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int nch = int((width + QCH - 1) / QCH);
    if (tid < 16) { mrun[tid] = -INFINITY; lsum[tid] = 0.0f; }
    constexpr auto dS = matmul2d_descriptor(16, QCH, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ((device half*)qh + (uint(t) * QH + g * HPG) * QD,
                                                               dextents<int32_t, 2>(QD, HPG));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, 16));
    auto rv = opO.template get_right_input_cooperative_tensor<half, half, float>();
    auto tPh = tP.template slice<32, 16>(0, 0);
    auto acc = opO.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
                                                               __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
    // (a second destination tensor, not a copy of acc: the MetalPerformancePrimitives headers of macOS 26.3 cannot copy a
    // cooperative tensor - "cannot initialize a parameter of type 'void *' with an rvalue of type 'const void *'", #2323;
    // tot is zeroed right below, so the copy was only there for its type)
    auto tot = opO.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
                                                               __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();   // the running output; acc takes one chunk (fresh each chunk: on the M4 a run does not accumulate
                      // into elements rescaled in place)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) tot[i] = 0.0f;
    const int d0 = sg * 64;
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * QCH, nc = min(QCH, int(width) - c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < QCH) {
            const int id = tid < nc ? ids[t * QBUDGET + c0 + tid] : -1;
            cid[tid] = id;
            vs[tid] = id >= 0 ? float(vsc[(uint(id) * QKV + g) * 4 + sg * 0]) : 0.0f;   // (per-simdgroup scale below)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S partial over this simdgroup's 64 dims
        {
            auto rk = opS.template get_right_input_cooperative_tensor<half, half, float>();
            auto tA = tQ.template slice<32, 16>(d0, 0);
            auto s = opS.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>,
                                                                     __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>, float>();
            for (uint16_t i = 0; i < s.get_capacity(); ++i)
                if (s.is_valid_element(i)) s[i] = 0.0f;
            for (int k0 = d0; k0 < d0 + 64; k0 += 32) {
                if (!coop_k4) {
                    for (uint16_t i = 0; i < rk.get_capacity(); ++i) {
                        const auto ix = rk.get_multidimensional_index(i);
                        const int k = k0 + ix[0], id = cid[ix[1]];
                        const uint row = uint(max(id, 0)) * QKV + g;   // clamped, as in qsa_attn_mm
                        const float v = float(kq[row * QD + k]) * float(ksc[row * 4 + (k >> 6)]);
                        rk[i] = id >= 0 ? half(v) : half(0.0f);
                    }
                } else
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                    const auto ix = rk.get_multidimensional_index(i);
                    const int k = k0 + ix[0], c = ix[1], id = cid[c];
                    half4 w = half4(0.0h);
                    if (id >= 0) {
                        const uint row = uint(id) * QKV + g;
                        const char4 q4 = *(device const char4*)(kq + row * QD + k);
                        w = half4(float4(q4) * float(ksc[row * 4 + (k >> 6)]));
                    }
                    rk[i] = w.x; rk[i + 1] = w.y; rk[i + 2] = w.z; rk[i + 3] = w.w;
                }
                tA = tQ.template slice<32, 16>(k0, 0);
                opS.run(tA, rk, s);
            }
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp[sg], dextents<int32_t, 2>(QCH, 16));
            s.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax per head row: simdgroup 0, lane = row
        if (sg == 0 && lane < 16) {
            if (lane < HPG) {
                float m = mrun[lane];
                for (int c = 0; c < nc; ++c) {
                    const int q = lane * QCH + c;
                    m = max(m, (((sp[0][q] + sp[1][q]) + (sp[2][q] + sp[3][q])) * 0.0625f));
                }
                const float f = exp(mrun[lane] - m);
                float l = lsum[lane] * f;
                for (int c = 0; c < QCH; ++c) {
                    const int q = lane * QCH + c;
                    const float e = c < nc ? exp(((sp[0][q] + sp[1][q]) + (sp[2][q] + sp[3][q])) * 0.0625f - m) : 0.0f;
                    l += e;
                    p[q] = half(e);
                }
                mrun[lane] = m;
                lsum[lane] = l;
                fac[lane] = f;
            } else {
                for (int c = 0; c < QCH; ++c) p[lane * QCH + c] = half(0.0f);
                fac[lane] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // rescale this simdgroup's accumulator rows, then acc += P V over its 64 dims
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int c0 = 0; c0 < QCH; c0 += 32) {   // K = 32 cells a run (K = 64 is wrong on the M4)
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rv.get_capacity(); ++i) {
                const auto ix = rv.get_multidimensional_index(i);   // (cell, dim)
                const int c = c0 + ix[0], d = d0 + ix[1], id = cid[c];
                const uint row = uint(max(id, 0)) * QKV + g;   // clamped, as in qsa_attn_mm
                const float v = float(vq[row * QD + d]) * float(vsc[row * 4 + sg]);
                rv[i] = id >= 0 ? half(v) : half(0.0f);
            }
            tPh = tP.template slice<32, 16>(c0, 0);
            opO.run(tPh, rv, acc);
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) tot[i] = fma(tot[i], fac[acc.get_multidimensional_index(i)[1]], acc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);   // (dim, row)
            const int h = ix[1], d = d0 + ix[0];
            if (h < HPG) {
                const int hh = g * HPG + h;
                const float gate = qfull[(uint(t) * QH + hh) * 2 * QD + QD + d];
                // lsum starts at 0 and is only advanced by the online-softmax step, whose rescale is exp(mrun - m).
                // With no finite score in the row (mrun and m both -INFINITY) that is exp(NaN), so lsum stays 0 or
                // becomes NaN and this divide writes a canonical qNaN into xqh and from there into the residual.
                // An empty row attends to nothing, so zero is the answer the rest of the path expects.
                const float ls = lsum[h];
                xqh[(uint(t) * QH + hh) * QD + d] = half((ls > 0.0f ? tot[i] / ls : 0.0f) * (1.0f / (1.0f + exp(-gate))));
            }
        }
}
#else
kernel void qsa_flash(device const half* qh [[buffer(0)]], device const char* kq [[buffer(1)]],
                      device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                      device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                      device const float* qfull [[buffer(6)]], device half* xqh [[buffer(7)]], constant QsaArgs& a [[buffer(8)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV;
    // Four 64-dimension K tiles, score/probability rows, ids, online-softmax
    // scalars, four V staging tiles and four output tiles. Static storage is
    // 9,056 B for HPG=8 and 16,272 B for HPG=12, including padding.
#if ((QH / QKV) % 8) != 0
    threadgroup half qs[8 * QD];
#endif
    threadgroup half ks[4 * 8 * 64];
    threadgroup float scores[(((QH / QKV + 7) / 8) * 8) * QCH];
    threadgroup half probs[(((QH / QKV + 7) / 8) * 8) * QCH];
    threadgroup int cid[QCH];
    threadgroup float fac[HPG], lsum[HPG], mrun[HPG];
    threadgroup half vs[4 * 8 * 8];
    threadgroup float out_tile[4 * 8 * 8];
    const int g = int(tg.x), t = int(tg.y);
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int nch = int((width + QCH - 1) / QCH);
    float accum[32];
    for (int i = 0; i < 32; ++i) accum[i] = 0.0f;
    if (tid < HPG) { mrun[tid] = -INFINITY; lsum[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * QCH, nc = min(QCH, int(width) - c0);
        if (tid < QCH) cid[tid] = tid < nc ? ids[t * QBUDGET + c0 + tid] : -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Every simdgroup owns eight cells and accumulates all 256 key dimensions.
        for (int h0 = 0; h0 < HPG; h0 += 8) {
#if ((QH / QKV) % 8) != 0
            for (int i = int(tid); i < 8 * QD; i += 128) {
                const int h = i / QD, d = i - h * QD;
                qs[i] = h0 + h < HPG ? qh[(uint(t) * QH + uint(g * HPG + h0 + h)) * QD + d] : half(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
            for (int cb = 0; cb < QCH; cb += 32) {
                simdgroup_matrix<float, 8, 8> dot = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int dBase = 0; dBase < QD; dBase += 64) {
                    {
                        for (int i = int(lane) * 4; i < 8 * 64; i += 32 * 4) {
                            const int c = cb + int(sg) * 8 + i / 64;
                            const int d = dBase + (i & 63), id = cid[c];
                            half4 w = half4(0.0h);
                            if (id >= 0) {
                                const uint row = uint(id) * QKV + uint(g);
                                const char4 q4 = *(device const char4*)(kq + row * QD + d);
                                w = half4(float4(q4) * float(ksc[row * 4 + (d >> 6)]));
                            }
                            const int dst = int(sg) * 8 * 64 + i;
                            *(threadgroup half4*)(ks + dst) = w;
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (int k0 = 0; k0 < 64; k0 += 8) {
                        simdgroup_matrix<half, 8, 8> qa, kb;
#if ((QH / QKV) % 8) != 0
                        simdgroup_load(qa, qs + dBase + k0, QD);
#else
                        simdgroup_load(qa, qh + (uint(t) * QH + uint(g * HPG + h0)) * QD + dBase + k0, QD);
#endif
                        simdgroup_load(kb, ks + int(sg) * 8 * 64 + k0, 64, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(dot, qa, kb, dot);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                simdgroup_store(dot, scores + h0 * QCH + cb + int(sg) * 8, QCH);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < 16) {
            if (lane < HPG) {
                const int h = int(lane);
                float m = mrun[h];
                for (int c = 0; c < nc; ++c) m = max(m, scores[h * QCH + c] * 0.0625f);
                const float f = exp(mrun[h] - m);
                float l = lsum[h] * f;
                for (int c = 0; c < QCH; ++c) {
                    const float e = c < nc ? exp(scores[h * QCH + c] * 0.0625f - m) : 0.0f;
                    l += e;
                    probs[h * QCH + c] = half(e);
                }
                mrun[h] = m; lsum[h] = l; fac[h] = f;
            } else if (lane < ((HPG + 7) / 8) * 8) {
                for (int c = 0; c < QCH; ++c) probs[lane * QCH + c] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 0; h < HPG; ++h) {
            accum[2 * h] *= fac[h];
            accum[2 * h + 1] *= fac[h];
        }
        // Each simdgroup owns 64 output dimensions. Matrix PV replaces the
        // per-cell/per-head scalar FMA loop; the running accumulator stays in registers.
        for (int h0 = 0; h0 < HPG; h0 += 8) {
            const int nh = min(8, HPG - h0);
            for (int dSub = 0; dSub < 64; dSub += 8) {
                simdgroup_matrix<float, 8, 8> pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int c1 = 0; c1 < QCH; c1 += 8) {
                    for (int i = int(lane); i < 64; i += 32) {
                        const int c = c1 + i / 8, d = int(sg) * 64 + dSub + (i & 7), id = cid[c];
                        half x = half(0.0f);
                        if (id >= 0) {
                            const uint row = uint(id) * QKV + uint(g);
                            x = half(float(vq[row * QD + uint(d)]) * float(vsc[row * 4 + (d >> 6)]));
                        }
                        vs[int(sg) * 64 + i] = x;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_matrix<half, 8, 8> pa, vb;
                    simdgroup_load(pa, probs + h0 * QCH + c1, QCH);
                    simdgroup_load(vb, vs + int(sg) * 64, 8);
                    simdgroup_multiply_accumulate(pv, pa, vb, pv);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                simdgroup_store(pv, out_tile + int(sg) * 64, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int h = 0; h < nh; ++h) {
                    const int gh = h0 + h;
                    for (int part = 0; part < 2; ++part) {
                        const int d = int(lane) + 32 * part;
                        if (d >= dSub && d < dSub + 8)
                            accum[2 * gh + part] += out_tile[int(sg) * 64 + h * 8 + d - dSub];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int h = 0; h < HPG; ++h) {
        const int hh = g * HPG + h;
        const uint row = (uint(t) * QH + uint(hh)) * 2 * QD;
        const float invl = lsum[h] > 0.0f ? 1.0f / lsum[h] : 0.0f;
        for (int part = 0; part < 2; ++part) {
            const uint d = uint(sg) * 64 + uint(lane) + 32u * uint(part);
            const float gate = qfull[row + QD + d];
            const float out = accum[2 * h + part] * invl * (1.0f / (1.0f + exp(-gate)));
            xqh[(uint(t) * QH + uint(hh)) * QD + d] = half(out);
        }
    }
}
#endif
