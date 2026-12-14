// ling32_attn.metal - absorbed MLA attention for prefill chunks on simdgroup matrices (fp32 operands and accumulation).  Compiled in the same library after ling32_core.metal.
// One threadgroup = 8 consecutive queries of one head, 4 simdgroups.  Keys in blocks of 64: S = Q K^T (8 x 64, each simdgroup two 8-key tiles over the 576 latent + rope dims), online softmax
// (row max / sum in threadgroup memory), O += P V (V = the first 512 latent columns of the cache rows; each simdgroup owns 128 columns = 16 tiles, kept in registers).
// A change of a row maximum rescales O with a diagonal matrix product (exact, uniform over the block).
kernel void mla_attn_mma(device const float* qabs [[buffer(0)]], device const float* q [[buffer(1)]], device const float* cache [[buffer(2)]], device const int* d_pos0 [[buffer(3)]],
                         device float* ctx [[buffer(4)]], constant float& scale [[buffer(5)]], constant int& N [[buffer(6)]],
                         uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int W = L32_KVL + L32_ROPE, KB = 64;
    const int t0 = int(gid.x) * 8, h = int(gid.y), pos0 = *d_pos0;
    threadgroup float Ss[8 * KB], Dm[64], Os[4 * 64], mrow[8], lrow[8], corr[8];
    threadgroup int changed;
    device const float* qb = qabs + ((ulong)t0 * L32_H + h) * L32_KVL;
    device const float* qr = q + ((ulong)t0 * L32_H + h) * (L32_NOPE + L32_ROPE) + L32_NOPE;
    if (tid < 8) { mrow[tid] = -FLT_MAX; lrow[tid] = 0.0f; }
    simdgroup_float8x8 O[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int Lmax = pos0 + min(t0 + 8, N);   // the keys the last query of the block sees
    for (int kb = 0; kb < Lmax; kb += KB) {
        // S tiles
        {   // S tiles: the two key tiles of this simdgroup share every query fragment and run as two independent chains
            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const float* kb0 = cache + cidx_(kb + int(sg) * 16, 0);   // a key tile: 72 dim tiles of 64 contiguous floats
            device const float* kb1 = cache + cidx_(kb + int(sg) * 16 + 8, 0);
#pragma clang loop unroll_count(8)
            for (int k = 0; k < L32_KVL; k += 8) {
                simdgroup_float8x8 qf, kf0, kf1;
                simdgroup_load(qf, qb + k, L32_H * L32_KVL);   // the queries straight from device memory (a threadgroup copy of them would limit the occupancy)
                simdgroup_load(kf0, kb0 + (k >> 3) * 64, 8, ulong2(0, 0), true);
                simdgroup_load(kf1, kb1 + (k >> 3) * 64, 8, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, qf, kf0, acc0);
                simdgroup_multiply_accumulate(acc1, qf, kf1, acc1);
            }
#pragma unroll
            for (int k = L32_KVL; k < W; k += 8) {
                simdgroup_float8x8 qf, kf0, kf1;
                simdgroup_load(qf, qr + (k - L32_KVL), L32_H * (L32_NOPE + L32_ROPE));
                simdgroup_load(kf0, kb0 + (k >> 3) * 64, 8, ulong2(0, 0), true);
                simdgroup_load(kf1, kb1 + (k >> 3) * 64, 8, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, qf, kf0, acc0);
                simdgroup_multiply_accumulate(acc1, qf, kf1, acc1);
            }
            simdgroup_store(acc0, Ss + int(sg) * 16, KB);
            simdgroup_store(acc1, Ss + int(sg) * 16 + 8, KB);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax: 16 threads per row, 4 keys each
        {
            const int r = int(tid) >> 4, c0 = (int(tid) & 15) * 4;
            const int lim = pos0 + t0 + r;   // the last key row r may see
            float sv[4];
            float mb = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = kb + c0 + j;
                sv[j] = (key <= lim && t0 + r < N) ? Ss[r * KB + c0 + j] * scale : -INFINITY;
                mb = max(mb, sv[j]);
            }
            for (ushort o = 8; o >= 1; o >>= 1) mb = max(mb, simd_shuffle_xor(mb, o));
            const float mold = mrow[r];
            const float mnew = max(mold, mb);
            float ps = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = exp(sv[j] - mnew);
                Ss[r * KB + c0 + j] = p;
                ps += p;
            }
            for (ushort o = 8; o >= 1; o >>= 1) ps += simd_shuffle_xor(ps, o);
            if ((tid & 15) == 0) {
                const float cr = exp(mold - mnew);
                corr[r] = cr;
                lrow[r] = lrow[r] * cr + ps;
                mrow[r] = mnew;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int ch = 0;
            for (int r = 0; r < 8; ++r) ch |= corr[r] != 1.0f;
            changed = ch;
        }
        if (tid < 64) Dm[tid] = (tid / 8 == tid % 8) ? corr[tid / 8] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (changed) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, Dm, 8);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(tmp, dm, O[i], tmp);
                O[i] = tmp;
            }
        }
        // O += P V
        for (int s = 0; s < KB / 8; ++s) {
            simdgroup_float8x8 pf;
            simdgroup_load(pf, Ss + s * 8, KB);
            device const float* vbase = cache + cidx_(kb + s * 8, int(sg) * 128);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, vbase + i * 64, 8);
                simdgroup_multiply_accumulate(O[i], pf, vf, O[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // O / l -> ctx
    for (int i = 0; i < 16; ++i) {
        simdgroup_store(O[i], Os + sg * 64, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = int(lane); e < 64; e += 32) {
            const int r = e / 8, c = e % 8;
            const int t = t0 + r;
            if (t < N) ctx[((ulong)t * L32_H + h) * L32_KVL + int(sg) * 128 + i * 8 + c] = Os[sg * 64 + e] / lrow[r];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The same attention with 4 heads per threadgroup (the 32 heads share one latent cache: a key tile loaded from memory is used for 4 row tiles instead of 1) and 8 simdgroups (256 threads).
// Rows: 4 row tiles (head h0 + hh) x 8 consecutive queries.  S: simdgroup sg owns the key tile sg of the 64-key block (4 row tiles).  O: simdgroup sg owns the columns 64 sg .. 64 sg + 63 (8 tiles per
// row tile, 32 accumulator tiles in registers).  grid (ceil(N / 8), H / 4).
kernel void mla_attn_mma4(device const float* qabs [[buffer(0)]], device const float* q [[buffer(1)]], device const float* cache [[buffer(2)]], device const int* d_pos0 [[buffer(3)]],
                          device float* ctx [[buffer(4)]], constant float& scale [[buffer(5)]], constant int& N [[buffer(6)]],
                          uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int W = L32_KVL + L32_ROPE, KB = 64, HT = 4;
    const int t0 = int(gid.x) * 8, h0 = int(gid.y) * HT, pos0 = *d_pos0;
    threadgroup float Ss[HT * 8 * KB], Dm[HT * 64], Os[8 * 64], mrow[HT * 8], lrow[HT * 8], corr[HT * 8];
    threadgroup int changed;
    device const float* qb = qabs + ((ulong)t0 * L32_H + h0) * L32_KVL;
    device const float* qr = q + ((ulong)t0 * L32_H + h0) * (L32_NOPE + L32_ROPE) + L32_NOPE;
    if (tid < HT * 8) { mrow[tid] = -FLT_MAX; lrow[tid] = 0.0f; }
    simdgroup_float8x8 O[HT][8];
#pragma unroll
    for (int hh = 0; hh < HT; ++hh)
#pragma unroll
        for (int i = 0; i < 8; ++i) O[hh][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int Lmax = pos0 + min(t0 + 8, N);
    for (int kb = 0; kb < Lmax; kb += KB) {
        {
            simdgroup_float8x8 acc[HT];
#pragma unroll
            for (int hh = 0; hh < HT; ++hh) acc[hh] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const float* kbase = cache + cidx_(kb + int(sg) * 8, 0);
            for (int k = 0; k < W; k += 8) {
                simdgroup_float8x8 kf;
                simdgroup_load(kf, kbase + (k >> 3) * 64, 8, ulong2(0, 0), true);
#pragma unroll
                for (int hh = 0; hh < HT; ++hh) {
                    simdgroup_float8x8 qf;
                    if (k < L32_KVL) simdgroup_load(qf, qb + hh * L32_KVL + k, L32_H * L32_KVL);
                    else simdgroup_load(qf, qr + hh * (L32_NOPE + L32_ROPE) + (k - L32_KVL), L32_H * (L32_NOPE + L32_ROPE));
                    simdgroup_multiply_accumulate(acc[hh], qf, kf, acc[hh]);
                }
            }
#pragma unroll
            for (int hh = 0; hh < HT; ++hh) simdgroup_store(acc[hh], Ss + hh * 8 * KB + int(sg) * 8, KB);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // online softmax: 8 threads per row (32 rows), 8 keys each
        {
            const int r = int(tid) >> 3, c0 = (int(tid) & 7) * 8;
            const int lim = pos0 + t0 + (r & 7);
            const bool rok = t0 + (r & 7) < N;
            float sv[8];
            float mb = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = kb + c0 + j;
                sv[j] = (key <= lim && rok) ? Ss[r * KB + c0 + j] * scale : -INFINITY;
                mb = max(mb, sv[j]);
            }
            for (ushort o = 4; o >= 1; o >>= 1) mb = max(mb, simd_shuffle_xor(mb, o));
            const float mold = mrow[r];
            const float mnew = max(mold, mb);
            float ps = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float p = exp(sv[j] - mnew);
                Ss[r * KB + c0 + j] = p;
                ps += p;
            }
            for (ushort o = 4; o >= 1; o >>= 1) ps += simd_shuffle_xor(ps, o);
            if ((tid & 7) == 0) {
                const float cr = exp(mold - mnew);
                corr[r] = cr;
                lrow[r] = lrow[r] * cr + ps;
                mrow[r] = mnew;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int ch = 0;
            for (int r = 0; r < HT * 8; ++r) ch |= corr[r] != 1.0f;
            changed = ch;
        }
        for (int e = int(tid); e < HT * 64; e += 256) Dm[e] = ((e & 63) / 8 == (e & 63) % 8) ? corr[(e >> 6) * 8 + (e & 63) / 8] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (changed) {
#pragma unroll
            for (int hh = 0; hh < HT; ++hh) {
                simdgroup_float8x8 dm;
                simdgroup_load(dm, Dm + hh * 64, 8);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_multiply_accumulate(tmp, dm, O[hh][i], tmp);
                    O[hh][i] = tmp;
                }
            }
        }
        for (int s = 0; s < KB / 8; ++s) {
            simdgroup_float8x8 pf[HT];
#pragma unroll
            for (int hh = 0; hh < HT; ++hh) simdgroup_load(pf[hh], Ss + hh * 8 * KB + s * 8, KB);
            device const float* vbase = cache + cidx_(kb + s * 8, int(sg) * 64);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, vbase + i * 64, 8);
#pragma unroll
                for (int hh = 0; hh < HT; ++hh) simdgroup_multiply_accumulate(O[hh][i], pf[hh], vf, O[hh][i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int hh = 0; hh < HT; ++hh)
        for (int i = 0; i < 8; ++i) {
            simdgroup_store(O[hh][i], Os + sg * 64, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = int(lane); e < 64; e += 32) {
                const int r = e / 8, c = e % 8;
                const int t = t0 + r;
                if (t < N) ctx[((ulong)t * L32_H + h0 + hh) * L32_KVL + int(sg) * 64 + i * 8 + c] = Os[sg * 64 + e] / lrow[hh * 8 + r];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
}

// The sequential part of the chunk-parallel KDA (the same arithmetic as kda_chunk_seq) on simdgroup matrices: per head one threadgroup of 256 threads (8 simdgroups); the state S [128][128] stays in
// registers as 8 x 8 tiles, simdgroup w owning the columns 16 w .. 16 w + 15 (16 row tiles x 2 column tiles).  Per chunk of 8 tokens (scr from kda_chunk_pre):
//   accd = kE S, O0 = qE S (matrix products), U by forward substitution per column (thread v), o = O0 + Aq U, RMSNorm over the 128 columns, S = diag(e^Gl) S + k^T U (matrix products).
#define KSCR2 (3 * 8 * L32_HD + 2 * 8 * 8 + 8 + L32_HD)
kernel void kda_chunk_seq_mma(device float* S [[buffer(0)]], device const float* vc [[buffer(1)]], device const float* g_raw [[buffer(2)]], device const float* o_norm [[buffer(3)]],
                              device float* out [[buffer(4)]], device const float* scr [[buffer(5)]], constant int& N [[buffer(6)]], constant int& gs [[buffer(7)]],
                              uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int HD = L32_HD, CH = 8, C = L32_C, H = L32_H;
    threadgroup float kEs[CH * HD], qEs[CH * HD], ks[CH * HD], Ac[CH * HD], Oc[CH * HD], Us[CH * HD], Dm[16 * 64], A_s[64], Aq_s[64], b_s[8], eGl[HD], parts[8 * 4];
    simdgroup_float8x8 St[16][2];
    device float* Sh = S + (ulong)h * HD * HD;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) simdgroup_load(St[dt][c2], Sh + dt * 8 * HD + int(sg) * 16 + c2 * 8, HD);
    for (int ci = 0, s0 = 0; s0 < N; ++ci, s0 += CH) {
        const int c = min(CH, N - s0);
        device const float* src = scr + ((ulong)ci * H + h) * KSCR2;
        for (int i = int(tid); i < CH * HD; i += 256) {
            const int t = i / HD;
            const bool ok = t < c;
            kEs[i] = ok ? src[i] : 0.0f;
            qEs[i] = ok ? src[CH * HD + i] : 0.0f;
            ks[i] = ok ? src[2 * CH * HD + i] : 0.0f;
        }
        device const float* sA = src + 3 * CH * HD;
        if (tid < 64) { A_s[tid] = sA[tid]; Aq_s[tid] = sA[CH * CH + tid]; }
        device const float* sB = sA + 2 * CH * CH;
        if (tid < 8) b_s[tid] = tid < uint(c) ? sB[tid] : 0.0f;
        if (tid < HD) eGl[tid] = sB[CH + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(tid); i < 16 * 64; i += 256) { const int dt = i / 64, e = i % 64; Dm[i] = (e / 8 == e % 8) ? eGl[dt * 8 + e / 8] : 0.0f; }
        // kE S and qE S
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
            simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                simdgroup_float8x8 kf, qf;
                simdgroup_load(kf, kEs + dt * 8, HD);
                simdgroup_load(qf, qEs + dt * 8, HD);
                simdgroup_multiply_accumulate(a1, kf, St[dt][c2], a1);
                simdgroup_multiply_accumulate(a2, qf, St[dt][c2], a2);
            }
            simdgroup_store(a1, Ac + int(sg) * 16 + c2 * 8, HD);
            simdgroup_store(a2, Oc + int(sg) * 16 + c2 * 8, HD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float o[CH];
        const int v = int(tid);
        if (v < HD) {
            float u[CH];
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                u[t] = 0.0f;
                if (t < c) {
                    float sub = 0.0f;
#pragma unroll
                    for (int i = 0; i < t; ++i) sub += A_s[t * 8 + i] * u[i];
                    const float bt = b_s[t];
                    u[t] = bt * (vc[(ulong)(s0 + t) * C + h * HD + v] - Ac[t * HD + v]) - bt * sub;
                }
                Us[t * HD + v] = u[t];
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                float ov = Oc[t * HD + v];
#pragma unroll
                for (int i = 0; i <= t; ++i) ov += Aq_s[t * 8 + i] * u[i];
                o[t] = t < c ? ov : 0.0f;
                const float w = simd_sum(o[t] * o[t]);
                if ((tid & 31) == 0) parts[t * 4 + (tid >> 5)] = w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (v < HD) {
#pragma unroll
            for (int t = 0; t < CH; ++t)
                if (t < c) {
                    const float ss = parts[t * 4] + parts[t * 4 + 1] + parts[t * 4 + 2] + parts[t * 4 + 3];
                    const float r = 1.0f / sqrt(ss / float(HD) + L32_EPS);
                    const ulong tok = (ulong)(s0 + t);
                    out[tok * C + h * HD + v] = o[t] * r * o_norm[v] * sigmoidf_(g_raw[tok * gs + h * HD + v]);
                }
        }
        // S = diag(e^Gl) S + k^T U
        simdgroup_float8x8 uf[2];
        simdgroup_load(uf[0], Us + int(sg) * 16, HD);
        simdgroup_load(uf[1], Us + int(sg) * 16 + 8, HD);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            simdgroup_float8x8 df, kt;
            simdgroup_load(df, Dm + dt * 64, 8);
            simdgroup_load(kt, ks + dt * 8, HD, ulong2(0, 0), true);
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(tmp, df, St[dt][c2], tmp);
                simdgroup_multiply_accumulate(tmp, kt, uf[c2], tmp);
                St[dt][c2] = tmp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) simdgroup_store(St[dt][c2], Sh + dt * 8 * HD + int(sg) * 16 + c2 * 8, HD);
}

// Decode / verify attention on simdgroup matrices: the 8 rows of the matrix products are 8 HEADS of one token (they all see the same keys), so a cache tile is read once for 8 heads.
// Split-K like mla_attn_part4: grid (N, H / 8, S), 128 threads, split s covers the keys [s * kc, (s + 1) * kc), kc a multiple of 64; part[((t * H + h) * S + s) * (KVL + 2)] = acc[KVL], m, l.
kernel void mla_attn_mmah(device const float* qabs [[buffer(0)]], device const float* q [[buffer(1)]], device const float* cache [[buffer(2)]], device const int* d_pos0 [[buffer(3)]],
                          device float* part [[buffer(4)]], constant float& scale [[buffer(5)]], constant int& S [[buffer(6)]], constant int& kc [[buffer(7)]], constant int& reg_lo [[buffer(8)]], constant int& reg_hi [[buffer(9)]],
                          uint3 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int W = L32_KVL + L32_ROPE, KB = 64;
    if (*d_pos0 < reg_lo || *d_pos0 >= reg_hi) return;
    const int t = int(gid.x), h0 = int(gid.y) * 8, s = int(gid.z), L = *d_pos0 + t + 1;
    const int j_lo = s * kc, j_hi = min(L, j_lo + kc);
    device float* pbase = part + (((ulong)t * L32_H + h0) * S + s) * (L32_KVL + 2);   // head r: + r * S * (KVL + 2)
    const ulong hstride = (ulong)S * (L32_KVL + 2);
    threadgroup float Ss[8 * KB], Dm[64], Os[4 * 64], mrow[8], lrow[8], corr[8];
    threadgroup int changed;
    if (j_lo >= L) return;   // an empty split: nothing written
    device const float* qb = qabs + ((ulong)t * L32_H + h0) * L32_KVL;
    device const float* qr = q + ((ulong)t * L32_H + h0) * (L32_NOPE + L32_ROPE) + L32_NOPE;
    if (tid < 8) { mrow[tid] = -FLT_MAX; lrow[tid] = 0.0f; }
    simdgroup_float8x8 O[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kb = j_lo; kb < j_hi; kb += KB) {
        {   // the two key tiles of this simdgroup share every query fragment (two independent chains, unrolled)
            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const float* kb0 = cache + cidx_(kb + int(sg) * 16, 0);
            device const float* kb1 = cache + cidx_(kb + int(sg) * 16 + 8, 0);
#pragma clang loop unroll_count(8)
            for (int k = 0; k < L32_KVL; k += 8) {
                simdgroup_float8x8 qf, kf0, kf1;
                simdgroup_load(qf, qb + k, L32_KVL);
                simdgroup_load(kf0, kb0 + (k >> 3) * 64, 8, ulong2(0, 0), true);
                simdgroup_load(kf1, kb1 + (k >> 3) * 64, 8, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, qf, kf0, acc0);
                simdgroup_multiply_accumulate(acc1, qf, kf1, acc1);
            }
#pragma unroll
            for (int k = L32_KVL; k < W; k += 8) {
                simdgroup_float8x8 qf, kf0, kf1;
                simdgroup_load(qf, qr + (k - L32_KVL), L32_NOPE + L32_ROPE);
                simdgroup_load(kf0, kb0 + (k >> 3) * 64, 8, ulong2(0, 0), true);
                simdgroup_load(kf1, kb1 + (k >> 3) * 64, 8, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, qf, kf0, acc0);
                simdgroup_multiply_accumulate(acc1, qf, kf1, acc1);
            }
            simdgroup_store(acc0, Ss + int(sg) * 16, KB);
            simdgroup_store(acc1, Ss + int(sg) * 16 + 8, KB);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const int r = int(tid) >> 4, c0 = (int(tid) & 15) * 4;
            float sv[4];
            float mb = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sv[j] = (kb + c0 + j < j_hi) ? Ss[r * KB + c0 + j] * scale : -INFINITY;
                mb = max(mb, sv[j]);
            }
            for (ushort o = 8; o >= 1; o >>= 1) mb = max(mb, simd_shuffle_xor(mb, o));
            const float mold = mrow[r];
            const float mnew = max(mold, mb);
            float ps = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = exp(sv[j] - mnew);
                Ss[r * KB + c0 + j] = p;
                ps += p;
            }
            for (ushort o = 8; o >= 1; o >>= 1) ps += simd_shuffle_xor(ps, o);
            if ((tid & 15) == 0) {
                const float cr = exp(mold - mnew);
                corr[r] = cr;
                lrow[r] = lrow[r] * cr + ps;
                mrow[r] = mnew;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int ch = 0;
            for (int r = 0; r < 8; ++r) ch |= corr[r] != 1.0f;
            changed = ch;
        }
        if (tid < 64) Dm[tid] = (tid / 8 == tid % 8) ? corr[tid / 8] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (changed) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, Dm, 8);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(tmp, dm, O[i], tmp);
                O[i] = tmp;
            }
        }
        for (int s8 = 0; s8 < KB / 8; ++s8) {
            simdgroup_float8x8 pf;
            simdgroup_load(pf, Ss + s8 * 8, KB);
            device const float* vbase = cache + cidx_(kb + s8 * 8, int(sg) * 128);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, vbase + i * 64, 8);
                simdgroup_multiply_accumulate(O[i], pf, vf, O[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the unnormalised accumulators and (m, l) of the 8 heads
    for (int i = 0; i < 16; ++i) {
        simdgroup_store(O[i], Os + sg * 64, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = int(lane); e < 64; e += 32) {
            const int r = e / 8, c = e % 8;
            (pbase + r * hstride)[int(sg) * 128 + i * 8 + c] = Os[sg * 64 + e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 8) {
        device float* po = pbase + tid * hstride;
        po[L32_KVL] = mrow[tid];
        po[L32_KVL + 1] = lrow[tid];
    }
}
