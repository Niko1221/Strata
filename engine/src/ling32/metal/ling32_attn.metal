// ling32_attn.metal - absorbed MLA attention for prefill chunks on simdgroup matrices (fp32 operands and accumulation).  Compiled in the same library after ling32_core.metal.
// One threadgroup = 8 consecutive queries of one head, 4 simdgroups.  Keys in blocks of 64: S = Q K^T (8 x 64, each simdgroup two 8-key tiles over the 576 latent + rope dims), online softmax
// (row max / sum in threadgroup memory), O += P V (V = the first 512 latent columns of the cache rows; each simdgroup owns 128 columns = 16 tiles, kept in registers).
// A change of a row maximum rescales O with a diagonal matrix product (exact, uniform over the block).
kernel void mla_attn_mma(device const float* qabs [[buffer(0)]], device const float* q [[buffer(1)]], device const float* cache [[buffer(2)]], device const int* d_pos0 [[buffer(3)]],
                         device float* ctx [[buffer(4)]], constant float& scale [[buffer(5)]], constant int& N [[buffer(6)]],
                         uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int W = L32_KVL + L32_ROPE, KB = 64;
    const int t0 = int(gid.x) * 8, h = int(gid.y), pos0 = *d_pos0;
    threadgroup float Qs[8 * W], Ss[8 * KB], Dm[64], Os[4 * 64], mrow[8], lrow[8], corr[8];
    threadgroup int changed;
    // the 8 queries: [qabs (512) | rope part of q (64)]; rows past the chunk are zero
    for (int i = int(tid); i < 8 * W; i += 128) {
        const int r = i / W, k = i % W, t = t0 + r;
        float v = 0.0f;
        if (t < N) v = k < L32_KVL ? qabs[((ulong)t * L32_H + h) * L32_KVL + k] : q[((ulong)t * L32_H + h) * (L32_NOPE + L32_ROPE) + L32_NOPE + (k - L32_KVL)];
        Qs[i] = v;
    }
    if (tid < 8) { mrow[tid] = -FLT_MAX; lrow[tid] = 0.0f; }
    simdgroup_float8x8 O[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int Lmax = pos0 + min(t0 + 8, N);   // the keys the last query of the block sees
    for (int kb = 0; kb < Lmax; kb += KB) {
        // S tiles
        for (int tl = 0; tl < 2; ++tl) {
            const int kt = int(sg) * 2 + tl;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const float* kbase = cache + (ulong)(kb + kt * 8) * W;
            for (int k = 0; k < W; k += 8) {
                simdgroup_float8x8 qf, kf;
                simdgroup_load(qf, Qs + k, W);
                simdgroup_load(kf, kbase + k, W, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, qf, kf, acc);
            }
            simdgroup_store(acc, Ss + kt * 8, KB);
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
            device const float* vbase = cache + (ulong)(kb + s * 8) * W + int(sg) * 128;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, vbase + i * 8, W);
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
