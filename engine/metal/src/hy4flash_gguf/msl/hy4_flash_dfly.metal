// engine/metal/src/hy4flash_gguf/msl/hy4_flash_dfly.metal - DFly2.1 speculative drafter kernels.
//
// Implements the DFly2.1-specific operators that complement the shared hy4-flash GEMV / norm / rope / SwiGLU
// kernels:
//   - hy4_flash_dfly_fuse012    : fuse012 MTP fusion into slots 0, 1, 2 (gate, gate1, gate2)
//   - hy4_flash_dfly_mla        : causal MLA attention reading context keys (< anchor_pos) from the trunk's
//                                 shared sparse KV layers [25, 29, 33, 37, 41] and block keys from local dkv
//   - hy4_flash_dfly_axpy       : base_logits + slot_scale[slot] * lc_logits
//   - hy4_flash_dfly_conf_lc    : sigmoid(dot(cw[0..E-1], h) + dot(cw[E..E+R-1], lc) + cb[0])
//   - hy4_flash_dfly_gather_q8  : GPU-side Q8_0 token embedding row gather by device token ID
//   - hy4_flash_dfly_gather_bf16: GPU-side BF16 token embedding row gather by device token ID

struct Hy4FlashDflyFuseArgs {
    uint n_embd;
    uint n_tok;
};

// x[0] += g0 * f; if n_tok > 1: x[1] += g1 * f; if n_tok > 2: x[2] += g2 * f.
// grid (ceil(n_embd / 256)), threads 256.
kernel void hy4_flash_dfly_fuse012(device float* x [[buffer(0)]], device const float* f [[buffer(1)]],
                                   device const float* g0 [[buffer(2)]], device const float* g1 [[buffer(3)]],
                                   device const float* g2 [[buffer(4)]], constant Hy4FlashDflyFuseArgs& a [[buffer(5)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n_embd) return;
    const float fv = f[gid];
    x[gid] += g0[gid] * fv;
    if (a.n_tok > 1u) x[(ulong)a.n_embd + gid] += g1[gid] * fv;
    if (a.n_tok > 2u) x[2ul * a.n_embd + gid] += g2[gid] * fv;
}

struct Hy4FlashDflyAttnArgs {
    uint n_head;
    uint d_qk;         // 576
    uint d_v;          // 512
    uint kv_stride;    // 576 halves
    uint q_stride;     // n_head * d_qk floats
    uint o_stride;     // n_head * d_v floats
    uint anchor_pos;   // position a of slot 0 (context keys are strictly < a)
    uint n_tok;        // block length B = k + 1 <= 8
    uint causal;       // 1 = causal within block (slot t sees 0..t)
    float kq_scale;    // 1 / sqrt(qk_head_dim)
};

// One threadgroup (256 threads) per (head h = tgp.x, block slot t = tgp.y).
// Reads context keys [0 .. n_ctx - 1] from trunk's target_kv via ctx_sel, and block keys [0 .. n_blk - 1]
// from DFly's local_kv (never mutating target_kv).  Uses exact 2-pass softmax with learnable sink in max & sum.
kernel void hy4_flash_dfly_mla(device const float* q [[buffer(0)]], device const half* target_kv [[buffer(1)]],
                               device const half* local_kv [[buffer(2)]], device const float* sinks [[buffer(3)]],
                               device const int* ctx_sel [[buffer(4)]], device const int* ctx_nsel [[buffer(5)]],
                               device float* o [[buffer(6)]], constant Hy4FlashDflyAttnArgs& a [[buffer(7)]],
                               uint2 tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= a.n_head || t >= a.n_tok) return;

    const int raw_ctx = a.anchor_pos > 0u ? ctx_nsel[0] : 0;
    const int n_ctx = clamp(raw_ctx, 0, 2051);
    const int n_blk = a.causal != 0u ? int(t + 1u) : int(a.n_tok);
    const int n_tot = min(n_ctx + n_blk, 2064);

    threadgroup float qs[576];
    threadgroup float sc[2064];
    threadgroup float part[HY4_FLASH_TG_SG];

    device const float* qt = q + (ulong)t * a.q_stride + (ulong)h * a.d_qk;
    for (uint k = tid; k < a.d_qk; k += HY4_FLASH_TG) qs[k] = qt[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx = -INFINITY;
    for (int i = int(tid); i < n_tot; i += HY4_FLASH_TG) {
        device const half* kr = nullptr;
        if (i < n_ctx) {
            const int cell = ctx_sel[i];
            if (cell < 0 || cell >= int(a.anchor_pos)) {
                sc[i] = -INFINITY;
                continue;
            }
            kr = target_kv + (ulong)cell * a.kv_stride;
        } else {
            kr = local_kv + (ulong)(i - n_ctx) * a.kv_stride;
        }
        float acc = 0.0f;
        uint k = 0;
        for (; k + 4u <= a.d_qk; k += 4u) {
            const float4 kf = float4(*(device const half4*)(kr + k));
            acc += qs[k] * kf.x + qs[k + 1u] * kf.y + qs[k + 2u] * kf.z + qs[k + 3u] * kf.w;
        }
        for (; k < a.d_qk; ++k) acc += qs[k] * float(kr[k]);
        const float s = acc * a.kq_scale;
        sc[i] = s;
        mx = max(mx, s);
    }
    mx = hy4_flash_tg_max(mx, part, sg, lane);
    const float sk = sinks[h];
    const float m = max(mx, sk);
    float s1 = 0.0f;
    for (int i = int(tid); i < n_tot; i += HY4_FLASH_TG) {
        const float e = precise::exp(sc[i] - m);
        sc[i] = e;
        s1 += e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float z = hy4_flash_tg_sum(s1, part, sg, lane) + precise::exp(sk - m);
    const float inv_z = 1.0f / z;
    for (int i = int(tid); i < n_tot; i += HY4_FLASH_TG) sc[i] *= inv_z;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* ot = o + (ulong)t * a.o_stride + (ulong)h * a.d_v;
    for (uint d0 = 2u * uint(tid); d0 < a.d_v; d0 += 2u * HY4_FLASH_TG) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int i = 0; i < n_tot; ++i) {
            const float w = sc[i];
            if (w == 0.0f) continue;
            device const half* vr = nullptr;
            if (i < n_ctx) {
                const int cell = ctx_sel[i];
                if (cell < 0 || cell >= int(a.anchor_pos)) continue;
                vr = target_kv + (ulong)cell * a.kv_stride + d0;
            } else {
                vr = local_kv + (ulong)(i - n_ctx) * a.kv_stride + d0;
            }
            const float2 v2 = float2(*(device const half2*)vr);
            acc0 += w * v2.x;
            acc1 += w * v2.y;
        }
        ot[d0] = acc0;
        ot[d0 + 1u] = acc1;
    }
}

struct Hy4FlashDflyAxpyArgs {
    uint n;
    uint slot;
};

// out[i] = base[i] + slot_scale[slot] * lc_delta[i].  grid (ceil(n / 256)), threads 256.
kernel void hy4_flash_dfly_axpy(device const float* base [[buffer(0)]], device const float* delta [[buffer(1)]],
                                device const float* scales [[buffer(2)]], device float* out [[buffer(3)]],
                                constant Hy4FlashDflyAxpyArgs& a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    out[gid] = base[gid] + scales[a.slot] * delta[gid];
}

struct Hy4FlashDflyConfArgs {
    uint n_embd;
    uint lc_rank;
    uint slot;
};

// out[0] = sigmoid(dot(cw[0..n_embd-1], h) + dot(cw[n_embd..n_embd+lc_rank-1], slot_scale[slot] * lc) + cb[0]).
// grid (1), threads 256.
kernel void hy4_flash_dfly_conf_lc(device const float* h [[buffer(0)]], device const float* lc [[buffer(1)]],
                                   device const float* cw [[buffer(2)]], device const float* cb [[buffer(3)]],
                                   device const float* scales [[buffer(4)]], device float* out [[buffer(5)]],
                                   constant Hy4FlashDflyConfArgs& a [[buffer(6)]],
                                   ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[HY4_FLASH_TG_SG];
    float s = 0.0f;
    for (uint i = tid; i < a.n_embd; i += HY4_FLASH_TG) s += h[i] * cw[i];
    const float sc = scales[a.slot];
    for (uint j = tid; j < a.lc_rank; j += HY4_FLASH_TG) s += (sc * lc[j]) * cw[a.n_embd + j];
    const float tot = hy4_flash_tg_sum(s, part, sg, lane) + cb[0];
    if (tid == 0) out[0] = hy4_flash_sigmoid(tot);
}

struct Hy4FlashDflyGatherArgs {
    uint n_embd;
    uint row_bytes;
    uint vocab;
    uint slot;
};

// Decode token row `ids[slot]` from resident Q8_0 token_embd into f32 `out[0..n_embd-1]`.
kernel void hy4_flash_dfly_gather_q8(device const uchar* tbl [[buffer(0)]], device const int* ids [[buffer(1)]],
                                     device float* out [[buffer(2)]], constant Hy4FlashDflyGatherArgs& a [[buffer(3)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n_embd) return;
    const int tok = ids[a.slot];
    const uint r = (tok >= 0 && tok < int(a.vocab)) ? uint(tok) : 0u;
    device const uchar* row = tbl + (ulong)r * a.row_bytes;
    const uint blk = gid >> 5;
    const uint off = gid & 31u;
    device const uchar* bp = row + blk * 34u;
    const float d = float(*(device const half*)bp);
    const float q = float(as_type<char>(bp[2u + off]));
    out[gid] = d * q;
}

// Decode token row `ids[slot]` from resident BF16 token_embd into f32 `out[0..n_embd-1]`.
kernel void hy4_flash_dfly_gather_bf16(device const uchar* tbl [[buffer(0)]], device const int* ids [[buffer(1)]],
                                       device float* out [[buffer(2)]], constant Hy4FlashDflyGatherArgs& a [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n_embd) return;
    const int tok = ids[a.slot];
    const uint r = (tok >= 0 && tok < int(a.vocab)) ? uint(tok) : 0u;
    device const uchar* row = tbl + (ulong)r * a.row_bytes;
    const ushort u16 = *(device const ushort*)(row + 2ul * gid);
    out[gid] = as_type<float>(uint(u16) << 16);
}
