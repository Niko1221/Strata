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

// ---- Radix top-N candidate gather & rank-128 candidate scorer (eliminates full 120,832-vocab lc_out GEMV x k) -----

static inline uint hy4_flash_dfly_fkey(float f) {
    const uint b = as_type<uint>(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

struct Hy4FlashDflyTopnArgs {
    uint vocab;
    uint n_cand;   // rv (default 512)
    uint k_slots;
};

// 4-pass MSB-first 8-bit radix top-N select over base_logits[k_slots][vocab].
// Emits deterministic ascending-token candidate IDs `cand_ids[slot][n_cand]` and base logits `cand_base[slot][n_cand]`.
// grid (k_slots), threads HY4_FLASH_TG (256).
kernel void hy4_flash_dfly_topn(device const float* base_logits [[buffer(0)]], device int* cand_ids [[buffer(1)]],
                                device float* cand_base [[buffer(2)]], constant Hy4FlashDflyTopnArgs& a [[buffer(3)]],
                                uint tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    if (tgp >= a.k_slots) return;
    threadgroup atomic_uint hist[256];
    threadgroup uint st[2];
    threadgroup uint psum[2][HY4_FLASH_TG_SG];

    device const float* lg = base_logits + (ulong)tgp * a.vocab;
    device int* cids = cand_ids + (ulong)tgp * a.n_cand;
    device float* cbase = cand_base + (ulong)tgp * a.n_cand;

    if (a.vocab <= a.n_cand) {
        for (uint i = tid; i < a.n_cand; i += HY4_FLASH_TG) {
            if (i < a.vocab) {
                const float v = lg[i];
                cids[i] = int(i);
                cbase[i] = isfinite(v) ? v : -INFINITY;
            } else {
                cids[i] = -1;
                cbase[i] = -INFINITY;
            }
        }
        return;
    }

    uint prefix = 0u, need = a.n_cand;
    for (int pass = 0; pass < 4; ++pass) {
        const uint shift = 24u - 8u * uint(pass);
        const uint hmask = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8u));
        for (uint b = tid; b < 256u; b += HY4_FLASH_TG)
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < a.vocab; i += HY4_FLASH_TG) {
            const float v = lg[i];
            const uint fk = hy4_flash_dfly_fkey(isfinite(v) ? v : -INFINITY);
            if ((fk & hmask) == prefix)
                atomic_fetch_add_explicit(&hist[(fk >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint above = 0u;
            int d = 255;
            for (; d > 0; --d) {
                const uint h = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (above + h >= need) break;
                above += h;
            }
            st[0] = prefix | (uint(d) << shift);
            st[1] = need - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = st[0];
        need = st[1];
    }

    const uint K = prefix;
    const uint quota = need;
    uint eq_base = 0u, take_base = 0u;
    for (uint c0 = 0u; c0 < a.vocab; c0 += HY4_FLASH_TG) {
        const uint i = c0 + uint(tid);
        const float raw = i < a.vocab ? lg[i] : -INFINITY;
        const float vf = isfinite(raw) ? raw : -INFINITY;
        const uint fk = i < a.vocab ? hy4_flash_dfly_fkey(vf) : 0u;
        const uint eq = (i < a.vocab && fk == K) ? 1u : 0u;
        const uint gt = (i < a.vocab && fk > K) ? 1u : 0u;
        const uint eq_ex = simd_prefix_exclusive_sum(eq);
        if (lane == 31) psum[0][sg] = eq_ex + eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_sg = 0u, eq_all = 0u;
        for (ushort q = 0; q < HY4_FLASH_TG_SG; ++q) {
            eq_sg += q < sg ? psum[0][q] : 0u;
            eq_all += psum[0][q];
        }
        const uint rank = eq_base + eq_sg + eq_ex;
        const uint take = (gt != 0u || (eq != 0u && rank < quota)) ? 1u : 0u;
        const uint tk_ex = simd_prefix_exclusive_sum(take);
        if (lane == 31) psum[1][sg] = tk_ex + take;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tk_sg = 0u, tk_all = 0u;
        for (ushort q = 0; q < HY4_FLASH_TG_SG; ++q) {
            tk_sg += q < sg ? psum[1][q] : 0u;
            tk_all += psum[1][q];
        }
        const uint dst = take_base + tk_sg + tk_ex;
        if (take != 0u && dst < a.n_cand) {
            cids[dst] = int(i);
            cbase[dst] = vf;
        }
        eq_base += eq_all;
        take_base += tk_all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct Hy4FlashDflyLcCandArgs {
    uint n_cand;
    uint lc_rank;
    uint row_bytes;
    uint out_type;   // 8=Q8_0, 30=BF16, 1=F16, 0=F32
    uint slot;
};

// Score top-N candidates with rank-128 logit_correction out_proj:
//   out_scores[c] = cand_base[c] + scales[slot] * dot(out_proj[cand_ids[c]], lc_vec)
// 8 simdgroups per threadgroup (256 threads), 1 candidate per simdgroup (32 lanes).
// grid (ceil(n_cand / 8)), threads 256.
kernel void hy4_flash_dfly_lc_cand_score(device const uchar* W [[buffer(0)]], device const int* cand_ids [[buffer(1)]],
                                         device const float* cand_base [[buffer(2)]], device const float* lc_vec [[buffer(3)]],
                                         device const float* scales [[buffer(4)]], device float* out_scores [[buffer(5)]],
                                         constant Hy4FlashDflyLcCandArgs& a [[buffer(6)]],
                                         uint tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sLC[512];
    for (uint d = tid; d < a.lc_rank; d += HY4_FLASH_TG) sLC[d] = lc_vec[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = tgp * HY4_FLASH_TG_SG + uint(sg);
    if (c >= a.n_cand) return;
    const int tok = cand_ids[c];
    if (tok < 0) {
        if (lane == 0) out_scores[c] = -INFINITY;
        return;
    }
    device const uchar* wp = W + (ulong)uint(tok) * a.row_bytes;
    float acc = 0.0f;
    if (a.out_type == 8u) {   // Q8_0: 34 B per 32 weights
        const uint nb = a.lc_rank >> 5;
        for (uint b = 0u; b < nb; ++b) {
            device const uchar* bp = wp + (ulong)b * 34u;
            const float d = float(*(device const half*)bp);
            const float q = float(as_type<char>(bp[2u + lane]));
            acc += (d * q) * sLC[b * 32u + lane];
        }
    } else if (a.out_type == 30u) {   // BF16
        device const ushort* wb = (device const ushort*)wp;
        for (uint d = lane; d < a.lc_rank; d += 32u) {
            const float wv = as_type<float>(uint(wb[d]) << 16);
            acc += wv * sLC[d];
        }
    } else if (a.out_type == 1u) {   // F16
        device const half* wh = (device const half*)wp;
        for (uint d = lane; d < a.lc_rank; d += 32u) acc += float(wh[d]) * sLC[d];
    } else {   // F32
        device const float* wf = (device const float*)wp;
        for (uint d = lane; d < a.lc_rank; d += 32u) acc += wf[d] * sLC[d];
    }
    acc = hy4_flash_simd_sum(acc);
    if (lane == 0) out_scores[c] = cand_base[c] + scales[a.slot] * acc;
}

struct Hy4FlashDflyCandArgmaxArgs {
    uint n_cand;
};

// Argmax over scored candidates, mapping winning candidate back to its vocabulary token ID (smaller token ID wins ties).
// grid (1), threads HY4_FLASH_TG (256).
kernel void hy4_flash_dfly_cand_argmax(device const float* scores [[buffer(0)]], device const int* cand_ids [[buffer(1)]],
                                       device int* out_id [[buffer(2)]], constant Hy4FlashDflyCandArgmaxArgs& a [[buffer(3)]],
                                       ushort tid [[thread_index_in_threadgroup]],
                                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sv[HY4_FLASH_TG_SG];
    threadgroup int si[HY4_FLASH_TG_SG];
    float bv = -INFINITY;
    int bi = 0x7FFFFFFF;
    for (uint c = tid; c < a.n_cand; c += HY4_FLASH_TG) {
        const int tok = cand_ids[c];
        if (tok < 0) continue;
        const float v = scores[c];
        if (v > bv || (v == bv && tok < bi)) { bv = v; bi = tok; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const int oi = simd_shuffle_xor(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float best_v = sv[0];
        int best_i = si[0];
        for (ushort q = 1; q < HY4_FLASH_TG_SG; ++q) {
            if (sv[q] > best_v || (sv[q] == best_v && si[q] < best_i)) {
                best_v = sv[q];
                best_i = si[q];
            }
        }
        out_id[0] = best_i == 0x7FFFFFFF ? 0 : best_i;
    }
}
