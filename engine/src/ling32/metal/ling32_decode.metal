// ling32_decode.metal - decode-step variants of ling32_core.metal kernels (many threadgroups, coalesced reads); compiled in the same library, after ling32_core.metal.

// plain fp32 GEMV for batches (the prefill router / beta / gate matrices): 16 tokens per pass over a weight row.  grid (rows / 4, ceil(N / 16)), 128 threads
kernel void gemv_f32_nt(device const float* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
                        constant int& rows [[buffer(3)]], constant int& K [[buffer(4)]], constant int& N [[buffer(5)]],
                        uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const uint lane = tid & 31;
    const int t0 = int(gid.y) * 16;
    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
    device const float4* wr = (device const float4*)(W + (ulong)row * K);
    for (int i = int(lane); i < (K >> 2); i += 32) {
        const float4 w = wr[i];
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t0 + t >= N) break;
            const float4 xv = ((device const float4*)(x + (ulong)(t0 + t) * K))[i];
            acc[t] += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
        }
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const float s = simd_sum(acc[t]);
        if (lane == 0 && t0 + t < N) out[(ulong)(t0 + t) * rows + row] = s;
    }
}

// The same product on fp32 simdgroup matrices: out[t][row] = sum_k W[row][k] x[t][k].  Threadgroup = 4 simdgroups = 32 tokens x 32 rows (each simdgroup 16 x 16 = 2 x 2 tiles).  rows % 32 == 0, K % 8 == 0, N >= 8
// (the last token tile of a ragged N is moved back to end at N: it recomputes some tokens with identical values).  grid (rows / 32, ceil(N / 32)), 128 threads
kernel void gemv_f32_mm(device const float* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
                        constant int& rows [[buffer(3)]], constant int& K [[buffer(4)]], constant int& N [[buffer(5)]],
                        uint2 gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const int row0 = int(gid.x) * 32 + int(sg & 1) * 16, tok0 = int(gid.y) * 32 + int(sg >> 1) * 16;
    const int ta0 = min(tok0, N - 8), ta1 = min(tok0 + 8, N - 8);
    device const float* xa0 = x + (ulong)ta0 * K;
    device const float* xa1 = x + (ulong)ta1 * K;
    device const float* wb0 = W + (ulong)row0 * K;
    device const float* wb1 = W + (ulong)(row0 + 8) * K;
    simdgroup_float8x8 acc[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k = 0; k < K; k += 8) {
        simdgroup_float8x8 xf0, xf1, wf0, wf1;
        simdgroup_load(xf0, xa0 + k, K);
        simdgroup_load(xf1, xa1 + k, K);
        simdgroup_load(wf0, wb0 + k, K, ulong2(0, 0), true);
        simdgroup_load(wf1, wb1 + k, K, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], xf0, wf0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], xf0, wf1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], xf1, wf0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], xf1, wf1, acc[1][1]);
    }
    simdgroup_store(acc[0][0], out + (ulong)ta0 * rows + row0, rows);
    simdgroup_store(acc[0][1], out + (ulong)ta0 * rows + row0 + 8, rows);
    simdgroup_store(acc[1][0], out + (ulong)ta1 * rows + row0, rows);
    simdgroup_store(acc[1][1], out + (ulong)ta1 * rows + row0 + 8, rows);
}

// split-K attention, a simdgroup per key (the 576 floats of a cache row are read by 32 lanes, coalesced).  grid (N, H, S), 256 threads; split s covers the keys [s * kc, (s + 1) * kc), kc <= 256
kernel void mla_attn_part2(device const float* qabs [[buffer(0)]], device const float* q [[buffer(1)]], device const float* cache [[buffer(2)]], device const int* d_pos0 [[buffer(3)]],
                           device float* part [[buffer(4)]], constant float& scale [[buffer(5)]], constant int& S [[buffer(6)]], constant int& kc [[buffer(7)]],
                           uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int W = L32_KVL + L32_ROPE;
    const int t = int(gid.x), h = int(gid.y), s = int(gid.z), th = t * L32_H + h, L = *d_pos0 + t + 1;
    const int j_lo = s * kc, j_hi = min(L, j_lo + kc);
    device float* po = part + ((ulong)th * S + s) * (L32_KVL + 2);
    if (j_lo >= L) return;   // an empty split: nothing written, the combine only reads the splits that hold keys
    threadgroup float qa[L32_KVL], qp[L32_ROPE], sc[256], pr[256], sm[32];
    for (int k = int(tid); k < L32_KVL; k += 256) qa[k] = qabs[(ulong)th * L32_KVL + k];
    for (int i = int(tid); i < L32_ROPE; i += 256) qp[i] = q[(ulong)th * (L32_NOPE + L32_ROPE) + L32_NOPE + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int nk = j_hi - j_lo;
    const uint lane = tid & 31, w = tid >> 5;
    for (int j = int(w); j < nk; j += 8) {
        const int jr = j_lo + j;
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < L32_KVL; k += 32) a += qa[k + lane] * cache[cidx_(jr, k + int(lane))];
#pragma unroll
        for (int k = 0; k < L32_ROPE; k += 32) a += qp[k + lane] * cache[cidx_(jr, L32_KVL + k + int(lane))];
        a = simd_sum(a);
        if (lane == 0) sc[j] = a * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v0 = int(tid) < nk ? sc[tid] : -FLT_MAX;
    const float m = tg_max(v0, sm, tid, 256);
    const float p = int(tid) < nk ? exp(v0 - m) : 0.0f;
    pr[tid] = p;
    const float l = tg_sum(p, sm, tid, 256);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = 0; i < nk; ++i) {
        const int jr = j_lo + i;
        const float pi = pr[i];
        acc0 += pi * cache[cidx_(jr, int(tid))];
        acc1 += pi * cache[cidx_(jr, int(tid) + 256)];
    }
    po[tid] = acc0;
    po[tid + 256] = acc1;
    if (tid == 0) { po[L32_KVL] = m; po[L32_KVL + 1] = l; }
}

// out[t][h][v] = (sum_k ctx[t][h][k] * wv_b[h][v][k]) * sigmoid(gate_logit[t][h]); the 128 rows of a head over 4 threadgroups.  grid (N, H, 4), 128 threads
kernel void mla_out2(device const float* ctx [[buffer(0)]], device const ushort* wv [[buffer(1)]], device const float* gate [[buffer(2)]], device float* out [[buffer(3)]],
                     device const int* d_pos0 [[buffer(4)]], constant int& absmin [[buffer(5)]], constant int& Nq [[buffer(6)]],
                     uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (*d_pos0 + Nq <= absmin) return;   // the expanded-form attention wrote av itself
    const int t = int(gid.x), h = int(gid.y), th = t * L32_H + h, z = int(gid.z);
    threadgroup float cs[L32_KVL];
    for (int k = int(tid); k < L32_KVL; k += 128) cs[k] = ctx[(ulong)th * L32_KVL + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = tid & 31, w = tid >> 5;
    const float g = sigmoidf_(gate[th]);
    constexpr int RPS = L32_VH / 16;   // rows per simdgroup: 4 threadgroups x 4 simdgroups
    for (int r = 0; r < RPS; ++r) {
        const int v = z * (L32_VH / 4) + int(w) * RPS + r;
        device const uint* row = (device const uint*)(wv + ((ulong)h * L32_VH + v) * L32_KVL);
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < L32_KVL / 64; ++i) {
            const uint u = row[i * 32 + lane];
            const int k = i * 64 + int(lane) * 2;
            a += cs[k] * as_type<float>(u << 16) + cs[k + 1] * as_type<float>(u & 0xFFFF0000u);
        }
        a = simd_sum(a);
        if (lane == 0) out[(ulong)th * L32_VH + v] = a * g;
    }
}

// The router for batches (prompt chunks).  The logits come from a fast fp32 matrix product (error about 1e-6); a token whose group-selection gap or whose 8th / 9th candidate gap is below
// `tol` (a near tie that the rounding of the fast product could decide the wrong way) gets its 512 logits recomputed with the error-free dot product of gemv_f32 (bit-identical to it:
// a simdgroup per expert, the same lane partition and compensated sums) and the selection is redone.  The selection itself is the one of alflb_route2.  grid N, 256 threads
kernel void alflb_route2x(device const float* logits [[buffer(0)]], device const float* sel_bias [[buffer(1)]], device int* out_idx [[buffer(2)]], device float* out_w [[buffer(3)]],
                          device const float* gate_w [[buffer(4)]], device const float* xin [[buffer(5)]], constant float& tol [[buffer(6)]],
                          uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int E = L32_E, per = L32_E / L32_NGROUP, top_n = L32_TOPK, NCAND = L32_TOPKG * (L32_E / L32_NGROUP), K = L32_D;
    threadgroup float lgx[E], sig[E], sc[E], scc[NCAND], gscore[L32_NGROUP], gaps[2], vlast, vnext;
    threadgroup int eid[NCAND], chosen[L32_TOPK], glist[L32_NGROUP], flag;
    const uint lane = tid & 31, warp = tid >> 5;
    for (int pass = 0; pass < 2; ++pass) {
        for (int e = int(tid); e < E; e += 256) {
            const float lv = pass == 0 ? logits[(ulong)t * E + e] : lgx[e];
            sig[e] = sigmoidf_(lv);
            sc[e] = sig[e] + sel_bias[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int g = int(warp); g < L32_NGROUP; g += 8) {
            float m1 = -FLT_MAX, m2 = -FLT_MAX;
            for (int i = int(lane); i < per; i += 32) {
                const float vv = sc[g * per + i];
                if (vv > m1) { m2 = m1; m1 = vv; } else if (vv > m2) m2 = vv;
            }
            for (ushort o = 16; o >= 1; o >>= 1) {
                const float b1 = simd_shuffle_xor(m1, o), b2 = simd_shuffle_xor(m2, o);
                const float n1 = max(m1, b1);
                m2 = max(min(m1, b1), max(m2, b2));
                m1 = n1;
            }
            if (lane == 0) gscore[g] = m1 + m2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int keep = 0;
            for (int k = 0; k < L32_TOPKG; ++k) {
                int best = -1;
                for (int g = 0; g < L32_NGROUP; ++g)
                    if (!((keep >> g) & 1) && (best < 0 || gscore[g] > gscore[best])) best = g;
                keep |= 1 << best;
                glist[k] = best;
            }
            int nb = -1;   // the best group that was not kept
            for (int g = 0; g < L32_NGROUP; ++g)
                if (!((keep >> g) & 1) && (nb < 0 || gscore[g] > gscore[nb])) nb = g;
            gaps[0] = nb < 0 ? INFINITY : gscore[glist[L32_TOPKG - 1]] - gscore[nb];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < NCAND; c += 256) {
            const int e = glist[c / per] * per + c % per;
            eid[c] = e;
            scc[c] = sc[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = int(tid); c < NCAND; c += 256) {
            const float vv = scc[c];
            const int e = eid[c];
            int r = 0;
            for (int f = 0; f < NCAND; ++f) r += (scc[f] > vv || (scc[f] == vv && eid[f] < e)) ? 1 : 0;
            if (r < top_n) chosen[r] = e;
            if (r == top_n - 1) vlast = vv;   // one writer each: the ranks are distinct
            if (r == top_n) vnext = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pass == 0) {
            if (tid == 0) flag = (gaps[0] < tol || vlast - vnext < tol) ? 1 : 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (flag == 0) {
                if (int(tid) < top_n) {
                    float tot = 0.0f;
                    for (int i = 0; i < top_n; ++i) tot += sig[chosen[i]];
                    out_idx[(ulong)t * top_n + tid] = chosen[tid];
                    out_w[(ulong)t * top_n + tid] = sig[chosen[tid]] * (L32_SCALE / (tot + 1e-20f));
                }
                return;
            }
            // near tie: the 512 logits of this token with the error-free dot product (the arithmetic of gemv_f32)
            device const float4* xr = (device const float4*)(xin + (ulong)t * K);
            for (int e = int(warp); e < E; e += 8) {
                float s = 0.0f, c = 0.0f;
                device const float4* wr = (device const float4*)(gate_w + (ulong)e * K);
                for (int i = int(lane); i < (K >> 2); i += 32) {
                    const float4 w = wr[i], xv = xr[i];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float p = w[j] * xv[j];
                        const float er = fma(w[j], xv[j], -p);
                        const float s2 = s + p;
                        const float bb = s2 - s;
                        c += ((s - (s2 - bb)) + (p - bb)) + er;
                        s = s2;
                    }
                }
                for (ushort o = 16; o >= 1; o >>= 1) {
                    const float so = simd_shuffle_xor(s, o), co = simd_shuffle_xor(c, o);
                    const float s2 = s + so;
                    const float bb = s2 - s;
                    c = (c + co) + ((s - (s2 - bb)) + (so - bb));
                    s = s2;
                }
                if (lane == 0) lgx[e] = s + c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (int(tid) < top_n) {
                float tot = 0.0f;
                for (int i = 0; i < top_n; ++i) tot += sig[chosen[i]];
                out_idx[(ulong)t * top_n + tid] = chosen[tid];
                out_w[(ulong)t * top_n + tid] = sig[chosen[tid]] * (L32_SCALE / (tot + 1e-20f));
            }
        }
    }
}

#ifndef ROUTE_PROBE
#define ROUTE_PROBE 0   // timing probe (bit 1: no group scores, 2: no group selection, 4: no ranks): wrong results, decode speed only
#endif
// ALF-LB router, one threadgroup of 256 threads per token (the group scores in parallel, the top-n by rank).  Same selection as alflb_route.
kernel void alflb_route2(device const float* logits [[buffer(0)]], device const float* sel_bias [[buffer(1)]], device int* out_idx [[buffer(2)]], device float* out_w [[buffer(3)]],
                         uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int E = L32_E, per = L32_E / L32_NGROUP, top_n = L32_TOPK, NCAND = L32_TOPKG * (L32_E / L32_NGROUP);
    threadgroup float sig[E], sc[E];
    threadgroup float4 scc4[NCAND / 4];   // the candidates as vectors: the rank loop reads 4 per step
    threadgroup int4 eid4[NCAND / 4];
    threadgroup float* scc = (threadgroup float*)scc4;
    threadgroup int* eid = (threadgroup int*)eid4;
    threadgroup int chosen[L32_TOPK], glist[L32_NGROUP];
    threadgroup float gscore[L32_NGROUP];
    device const float* lg = logits + (ulong)t * E;
    const uint lane = tid & 31, warp = tid >> 5;
    for (int e = int(tid); e < E; e += 256) {
        sig[e] = sigmoidf_(lg[e]);
        sc[e] = sig[e] + sel_bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if !(ROUTE_PROBE & 1)
    for (int g = int(warp); g < L32_NGROUP; g += 8) {
        float m1 = -FLT_MAX, m2 = -FLT_MAX;
        for (int i = int(lane); i < per; i += 32) {
            const float vv = sc[g * per + i];
            if (vv > m1) { m2 = m1; m1 = vv; } else if (vv > m2) m2 = vv;
        }
        for (ushort o = 16; o >= 1; o >>= 1) {
            const float b1 = simd_shuffle_xor(m1, o), b2 = simd_shuffle_xor(m2, o);
            const float n1 = max(m1, b1);
            m2 = max(min(m1, b1), max(m2, b2));
            m1 = n1;
        }
        if (lane == 0) gscore[g] = m1 + m2;
    }
#else
    if (tid < L32_NGROUP) gscore[tid] = float(tid);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if !(ROUTE_PROBE & 2)
    if (tid == 0) {
        int keep = 0;
        for (int k = 0; k < L32_TOPKG; ++k) {
            int best = -1;
            for (int g = 0; g < L32_NGROUP; ++g)
                if (!((keep >> g) & 1) && (best < 0 || gscore[g] > gscore[best])) best = g;
            keep |= 1 << best;
            glist[k] = best;
        }
    }
#else
    if (tid < L32_TOPKG) glist[tid] = int(tid);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = int(tid); c < NCAND; c += 256) {
        const int e = glist[c / per] * per + c % per;
        eid[c] = e;
        scc[c] = sc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if !(ROUTE_PROBE & 4)
    for (int c = int(tid); c < NCAND; c += 256) {
        const float vv = scc[c];
        const int e = eid[c];
        int r = 0;
        for (int f = 0; f < NCAND / 4; ++f) {   // the number of candidates ranked before this one (any order: an integer count), 4 per step
            const float4 sv = scc4[f];
            const int4 ev = eid4[f];
            r += (sv.x > vv || (sv.x == vv && ev.x < e)) ? 1 : 0;
            r += (sv.y > vv || (sv.y == vv && ev.y < e)) ? 1 : 0;
            r += (sv.z > vv || (sv.z == vv && ev.z < e)) ? 1 : 0;
            r += (sv.w > vv || (sv.w == vv && ev.w < e)) ? 1 : 0;
        }
        if (r < top_n) chosen[r] = e;
    }
#else
    if (tid < top_n) chosen[tid] = eid[tid];
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < top_n) {
        float tot = 0.0f;
        for (int i = 0; i < top_n; ++i) tot += sig[chosen[i]];
        out_idx[(ulong)t * top_n + tid] = chosen[tid];
        out_w[(ulong)t * top_n + tid] = sig[chosen[tid]] * (L32_SCALE / (tot + 1e-20f));
    }
}

// The same router with 1024 threads per token (decode / verify rows): the group selection by rank (8 threads instead of one serial loop: the same groups in the same order, ties to the lower index), and the candidate ranks counted by four
// threads each over a quarter of the candidates (integer counts: any order is exact).  Requires NCAND = 256.  Same results as alflb_route2.
#if (L32_TOPKG * (L32_E / L32_NGROUP)) == 256
kernel void alflb_route2w(device const float* logits [[buffer(0)]], device const float* sel_bias [[buffer(1)]], device int* out_idx [[buffer(2)]], device float* out_w [[buffer(3)]],
                          uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int E = L32_E, per = L32_E / L32_NGROUP, top_n = L32_TOPK, NCAND = L32_TOPKG * (L32_E / L32_NGROUP);
    static_assert(NCAND == 256, "alflb_route2w needs 256 candidates");
    threadgroup float sig[E], sc[E];
    threadgroup float4 scc4[NCAND / 4];
    threadgroup int4 eid4[NCAND / 4];
    threadgroup float* scc = (threadgroup float*)scc4;
    threadgroup int* eid = (threadgroup int*)eid4;
    threadgroup int chosen[L32_TOPK], glist[L32_NGROUP], rpart[4 * NCAND];
    threadgroup float gscore[L32_NGROUP];
    device const float* lg = logits + (ulong)t * E;
    const uint lane = tid & 31, warp = tid >> 5;
    for (int e = int(tid); e < E; e += 1024) {
        sig[e] = sigmoidf_(lg[e]);
        sc[e] = sig[e] + sel_bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = int(warp); g < L32_NGROUP; g += 32) {
        float m1 = -FLT_MAX, m2 = -FLT_MAX;
        for (int i = int(lane); i < per; i += 32) {
            const float vv = sc[g * per + i];
            if (vv > m1) { m2 = m1; m1 = vv; } else if (vv > m2) m2 = vv;
        }
        for (ushort o = 16; o >= 1; o >>= 1) {
            const float b1 = simd_shuffle_xor(m1, o), b2 = simd_shuffle_xor(m2, o);
            const float n1 = max(m1, b1);
            m2 = max(min(m1, b1), max(m2, b2));
            m1 = n1;
        }
        if (lane == 0) gscore[g] = m1 + m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < L32_NGROUP) {   // the k-th kept group is the one with k groups ahead of it (a higher score, or the same score and a lower index)
        int r = 0;
        for (int g2 = 0; g2 < L32_NGROUP; ++g2) r += (gscore[g2] > gscore[tid] || (gscore[g2] == gscore[tid] && g2 < int(tid))) ? 1 : 0;
        if (r < L32_TOPKG) glist[r] = int(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NCAND) {
        const int e = glist[tid / per] * per + int(tid) % per;
        eid[tid] = e;
        scc[tid] = sc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int c = int(tid) & (NCAND - 1), q = int(tid) / NCAND;
        const float vv = scc[c];
        const int e = eid[c];
        int r = 0;
        for (int f = q * (NCAND / 16); f < (q + 1) * (NCAND / 16); ++f) {
            const float4 sv = scc4[f];
            const int4 ev = eid4[f];
            r += (sv.x > vv || (sv.x == vv && ev.x < e)) ? 1 : 0;
            r += (sv.y > vv || (sv.y == vv && ev.y < e)) ? 1 : 0;
            r += (sv.z > vv || (sv.z == vv && ev.z < e)) ? 1 : 0;
            r += (sv.w > vv || (sv.w == vv && ev.w < e)) ? 1 : 0;
        }
        rpart[q * NCAND + c] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NCAND) {
        const int r = rpart[tid] + rpart[NCAND + tid] + rpart[2 * NCAND + tid] + rpart[3 * NCAND + tid];
        if (r < top_n) chosen[r] = eid[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < top_n) {
        float tot = 0.0f;
        for (int i = 0; i < top_n; ++i) tot += sig[chosen[i]];
        out_idx[(ulong)t * top_n + tid] = chosen[tid];
        out_w[(ulong)t * top_n + tid] = sig[chosen[tid]] * (L32_SCALE / (tot + 1e-20f));
    }
}
#endif

// split-K attention for FOUR heads per threadgroup: every cache row is read once for the four queries (the rows are the same for all heads).  grid (N, H / 4, S), 256 threads, kc <= 256
kernel void mla_attn_part4(device const float* qabs [[buffer(0)]], device const float* q [[buffer(1)]], device const float* cache [[buffer(2)]], device const int* d_pos0 [[buffer(3)]],
                           device float* part [[buffer(4)]], constant float& scale [[buffer(5)]], constant int& S [[buffer(6)]], constant int& kc [[buffer(7)]], constant int& reg_lo [[buffer(8)]], constant int& reg_hi [[buffer(9)]],
                           uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int W = L32_KVL + L32_ROPE, HG = 4;
    if (*d_pos0 < reg_lo || *d_pos0 >= reg_hi) return;
    const int t = int(gid.x), h0 = int(gid.y) * HG, s = int(gid.z), L = *d_pos0 + t + 1;
    const int j_lo = s * kc, j_hi = min(L, j_lo + kc);
    if (j_lo >= L) return;   // an empty split: nothing written
    threadgroup float qa[HG * L32_KVL], qp[HG * L32_ROPE], sc[HG * 256], pr[HG * 256], mx[HG], ls[HG];
    for (int i = int(tid); i < HG * L32_KVL; i += 256) { const int hh = i / L32_KVL, k = i % L32_KVL; qa[i] = qabs[((ulong)t * L32_H + h0 + hh) * L32_KVL + k]; }
    for (int i = int(tid); i < HG * L32_ROPE; i += 256) { const int hh = i / L32_ROPE, k = i % L32_ROPE; qp[i] = q[((ulong)t * L32_H + h0 + hh) * (L32_NOPE + L32_ROPE) + L32_NOPE + k]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int nk = j_hi - j_lo;
    const uint lane = tid & 31, w = tid >> 5;
    for (int j = int(w); j < nk; j += 8) {
        const int jr = j_lo + j;
        float a[HG] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < L32_KVL; k += 32) {
            const float rv = cache[cidx_(jr, k + int(lane))];
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) a[hh] += qa[hh * L32_KVL + k + lane] * rv;
        }
#pragma unroll
        for (int k = 0; k < L32_ROPE; k += 32) {
            const float rv = cache[cidx_(jr, L32_KVL + k + int(lane))];
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) a[hh] += qp[hh * L32_ROPE + k + lane] * rv;
        }
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) {
            const float tot = simd_sum(a[hh]);
            if (lane == 0) sc[hh * 256 + j] = tot * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (w < HG) {   // simdgroup hh: the row maximum and the probabilities of head hh
        float m = -FLT_MAX;
        for (int j = int(lane); j < nk; j += 32) m = max(m, sc[w * 256 + j]);
        m = simd_max(m);
        float l = 0.0f;
        for (int j = int(lane); j < nk; j += 32) {
            const float p = exp(sc[w * 256 + j] - m);
            pr[w * 256 + j] = p;
            l += p;
        }
        l = simd_sum(l);
        if (lane == 0) { mx[w] = m; ls[w] = l; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[HG][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    for (int i = 0; i < nk; ++i) {
        const int jr = j_lo + i;
        const float v0 = cache[cidx_(jr, int(tid))], v1 = cache[cidx_(jr, int(tid) + 256)];
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) {
            const float pi = pr[hh * 256 + i];
            acc[hh][0] += pi * v0;
            acc[hh][1] += pi * v1;
        }
    }
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) {
        device float* po = part + (((ulong)t * L32_H + h0 + hh) * S + s) * (L32_KVL + 2);
        po[tid] = acc[hh][0];
        po[tid + 256] = acc[hh][1];
        if (tid == 0) { po[L32_KVL] = mx[hh]; po[L32_KVL + 1] = ls[hh]; }
    }
}
