// ling32_mtp.metal - kernels of the speculative (MTP) path: the MTP layer's input concatenation, greedy argmax, the draft head's top-C + exact re-score, and the KDA rollback.
// Compiled in the same library after ling32_core.metal (uses tg_sum, sk_load8, sk_eff, sigmoidf_, ...).

// cat[r] = [ RMSNorm(E[r]; wen) ; RMSNorm(t_r; whn) ] with t_r = RMSNorm(X[r]; wfin) when trunk (X = the trunk's pre-norm residual), else X[r].  grid N, 256 threads.  X + xoff rows.
kernel void mtp_cat(device const float* E [[buffer(0)]], device const float* X [[buffer(1)]], device const float* wfin [[buffer(2)]], device const float* wen [[buffer(3)]],
                    device const float* whn [[buffer(4)]], device float* cat [[buffer(5)]], constant int& trunk [[buffer(6)]],
                    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    float ev[NV_], tv[NV_];
    float sse = 0.0f, ssx = 0.0f;
#pragma unroll
    for (int j = 0; j < NV_; ++j) {
        const int d = int(tid) + j * 256;
        ev[j] = 0.0f; tv[j] = 0.0f;
        if (d < L32_D) {
            ev[j] = E[(ulong)r * L32_D + d];
            tv[j] = X[(ulong)r * L32_D + d];
            sse += ev[j] * ev[j];
            ssx += tv[j] * tv[j];
        }
    }
    sse = tg_sum(sse, sm, tid, 256);
    ssx = tg_sum(ssx, sm, tid, 256);
    const float re = 1.0f / sqrt(sse / float(L32_D) + L32_EPS);
    float sst = 0.0f;
    if (trunk) {
        const float rx = 1.0f / sqrt(ssx / float(L32_D) + L32_EPS);
#pragma unroll
        for (int j = 0; j < NV_; ++j) {
            const int d = int(tid) + j * 256;
            if (d < L32_D) { tv[j] = tv[j] * rx * wfin[d]; sst += tv[j] * tv[j]; }
        }
        sst = tg_sum(sst, sm, tid, 256);
    } else {
        sst = ssx;   // the full sum already (no second norm: X is the MTP layer's own output)
    }
    const float rt = 1.0f / sqrt(sst / float(L32_D) + L32_EPS);
#pragma unroll
    for (int j = 0; j < NV_; ++j) {
        const int d = int(tid) + j * 256;
        if (d < L32_D) {
            cat[(ulong)r * 2 * L32_D + d] = ev[j] * re * wen[d];
            cat[(ulong)r * 2 * L32_D + L32_D + d] = tv[j] * rt * whn[d];
        }
    }
}

// the index of the largest logit of every row (the lowest on ties).  grid N, 1024 threads
kernel void argmax_rows(device const float* logits [[buffer(0)]], device int* out [[buffer(1)]], constant int& V [[buffer(2)]],
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    device const float* row = logits + (ulong)r * V;
    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    for (int i = int(tid); i < V; i += 1024) {
        const float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (ushort o = 16; o >= 1; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const int oi = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[32];
    threadgroup int si[32];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float b = sv[0];
        int i = si[0];
        for (int w = 1; w < 32; ++w)
            if (sv[w] > b || (sv[w] == b && si[w] < i)) { b = sv[w]; i = si[w]; }
        out[r] = i;
    }
}

// stage 1 of the draft head's top-C: block b scans V / NB logits and extracts its C largest (value, index).  grid NB, 256 threads.  part [NB][C] values and indices
#define TOPC_NB 128
kernel void topc_stage1(device const float* logits [[buffer(0)]], device float* part_v [[buffer(1)]], device int* part_i [[buffer(2)]], constant int& V [[buffer(3)]], constant int& C [[buffer(4)]],
                        uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int per = (V + TOPC_NB - 1) / TOPC_NB;
    const int lo = int(b) * per, hi = min(V, lo + per);
    constexpr int MAXE = 8;   // per <= 8 * 256 = 2048
    float v[MAXE];
    int ix[MAXE];
#pragma unroll
    for (int j = 0; j < MAXE; ++j) {
        const int i = lo + int(tid) + j * 256;
        ix[j] = i;
        v[j] = i < hi ? logits[i] : -INFINITY;
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    threadgroup float bestv;
    threadgroup int besti;
    for (int c = 0; c < C; ++c) {
        float lv = -INFINITY;
        int lj = -1, li = 0x7FFFFFFF;
#pragma unroll
        for (int j = 0; j < MAXE; ++j)
            if (v[j] > lv || (v[j] == lv && ix[j] < li)) { lv = v[j]; lj = j; li = ix[j]; }
        float bv = lv;
        int bi = li;
        for (ushort o = 16; o >= 1; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float b2 = sv[0];
            int i2 = si[0];
            for (int w = 1; w < 8; ++w)
                if (sv[w] > b2 || (sv[w] == b2 && si[w] < i2)) { b2 = sv[w]; i2 = si[w]; }
            bestv = b2; besti = i2;
            part_v[b * C + c] = b2;
            part_i[b * C + c] = i2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lj >= 0 && li == besti) v[lj] = -INFINITY;   // the owner of the winner drops it
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// stage 2: merge the NB x C candidates into the C best, re-score them with the exact S8_K head rows against the hidden `hrow`, pick the largest exact logit (the lowest token id on ties) -> ids[slot].
// cand_out [C] receives the candidate ids and exact logits (cand_val) for the sampling path.  1 threadgroup, 256 threads (8 simdgroups)
kernel void topc_pick(device const float* part_v [[buffer(0)]], device const int* part_i [[buffer(1)]], device const uchar* head [[buffer(2)]], device const float* hrow [[buffer(3)]],
                      device int* ids [[buffer(4)]], device int* cand_id [[buffer(5)]], device float* cand_val [[buffer(6)]], constant int& C [[buffer(7)]],
                      uint tid [[thread_index_in_threadgroup]]) {
    constexpr int NC = TOPC_NB * 16;   // C <= 16
    float v[NC / 256];
    int ix[NC / 256];
#pragma unroll
    for (int j = 0; j < NC / 256; ++j) {
        const int k = int(tid) + j * 256;
        const int b = k / 16, c = k % 16;
        const bool ok = c < C;
        v[j] = ok ? part_v[b * C + c] : -INFINITY;
        ix[j] = ok ? part_i[b * C + c] : 0x7FFFFFFF;
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    threadgroup int cid[16];
    threadgroup float cval[16];
    threadgroup int besti;
    for (int c = 0; c < C; ++c) {
        float lv = -INFINITY;
        int lj = -1, li = 0x7FFFFFFF;
#pragma unroll
        for (int j = 0; j < NC / 256; ++j)
            if (v[j] > lv || (v[j] == lv && ix[j] < li)) { lv = v[j]; lj = j; li = ix[j]; }
        float bv = lv;
        int bi = li;
        for (ushort o = 16; o >= 1; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float b2 = sv[0];
            int i2 = si[0];
            for (int w = 1; w < 8; ++w)
                if (sv[w] > b2 || (sv[w] == b2 && si[w] < i2)) { b2 = sv[w]; i2 = si[w]; }
            besti = i2;
            cid[c] = i2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lj >= 0 && li == besti) v[lj] = -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // exact logits of the candidates: simdgroup w takes candidates w, w + 8
    const uint lane = tid & 31, w = tid >> 5;
    constexpr int nsb = L32_D >> 8;
    for (int c = int(w); c < C; c += 8) {
        device const uchar* rowp = head + (ulong)cid[c] * nsb * 262;
        float acc[1] = {0.0f};
        row_dot<8, 1>(rowp, nsb, hrow, nsb * 256, 1, 0, lane, acc);
        const float a = simd_sum(acc[0]);
        if (lane == 0) cval[c] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int best = 0;
        for (int c = 1; c < C; ++c)
            if (cval[c] > cval[best] || (cval[c] == cval[best] && cid[c] < cid[best])) best = c;
        ids[0] = cid[best];
        for (int c = 0; c < C; ++c) { cand_id[c] = cid[c]; cand_val[c] = cval[c]; }
    }
}

// KDA rollback after a verify of N rows with per-token snapshots: S[k] <- snap[k][a] (a < N - 1) and the conv history <- ext[k][which][c][a + 1 .. a + 3].
// grid (ceil(S_sz / 256), n_kda), 256 threads; the history part is done by the blocks with x == 0..: see the second kernel
kernel void kda_rollback_s(device float* S_pool [[buffer(0)]], device const float* snap [[buffer(1)]], constant int& a [[buffer(2)]], constant int& S_sz [[buffer(3)]], constant int& slots [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const int i = int(gid.x), k = int(gid.y);
    if (i >= S_sz) return;
    S_pool[(ulong)k * S_sz + i] = snap[((ulong)k * slots + a) * S_sz + i];
}
kernel void kda_rollback_h(device float* hist_pool [[buffer(0)]], device const float* ext [[buffer(1)]], constant int& a [[buffer(2)]], constant int& ext_len [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    // hist [k][which][c][3], ext [k][which][c][ext_len]
    const int i = int(gid.x), k = int(gid.y);
    if (i >= 3 * L32_C) return;   // i = which * C + c
    device const float* e = ext + ((ulong)k * 3 * L32_C + i) * ext_len;
    device float* hp = hist_pool + ((ulong)k * 3 * L32_C + i) * 3;
    const int nacc = a + 1;
    hp[0] = e[nacc]; hp[1] = e[nacc + 1]; hp[2] = e[nacc + 2];
}
