// =============================================================================
// engine/src/nemochonk/metal/nemochonk_dmtp5.metal
//
// Speculative Decoding (DMTP-5) kernels for Apple Silicon Metal:
//   - 2-Pass DMTP-5 draft (M=1 Pass-1 + M=4 Pass-2 rank-64 LoRA projections)
//   - 32K + dynamic_ctx_rows MXFP4 draft screening head
//   - 5.75 MiB anchor-immutable GDP rank-3 delta ring verify & O(1) commit
//   - 64 B Philox-4x32-10 on-GPU stochastic LiteTree verifier
// =============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef NEMOCHONK_CORE_MSL_DEFINED
constant float kMxfp4Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
inline float nc_ue8m0_to_f32(uchar e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) return as_type<float>(0x00400000u);
    return as_type<float>(uint(e) << 23);
}
inline float nc_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float nc_silu(float x) { return x / (1.0f + exp(-x)); }
#endif

// -----------------------------------------------------------------------------
// 1. 64-Byte Philox-4x32-10 PRNG + Device Speculative Result Record
// -----------------------------------------------------------------------------
struct Dmtp5VerifyRecord64 {
    int out[12];            // [0]=accepted_len, [1..5]=accepted tokens, [6]=bonus_tok, [7..11]=tree path / stats
    uint64_t philox_ctr;    // 8 B
    uint64_t rng_state;     // 8 B -> total 64 B
};

inline float philox4x32_10_u01(uint64_t seed, uint64_t ctr, uint stream) {
    uint c0 = uint(ctr);
    uint c1 = uint(ctr >> 32);
    uint c2 = stream;
    uint c3 = 0x5BD1E995u;
    uint k0 = uint(seed);
    uint k1 = uint(seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const ulong p0 = ulong(0xD2511F53u) * ulong(c0);
        const ulong p1 = ulong(0xCD9E8D57u) * ulong(c2);
        const uint n0 = uint(p1 >> 32) ^ c1 ^ k0;
        const uint n1 = uint(p1);
        const uint n2 = uint(p0 >> 32) ^ c3 ^ k1;
        const uint n3 = uint(p0);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return float(c0 >> 8) * (1.0f / 16777216.0f);
}

// -----------------------------------------------------------------------------
// 2. 2-Pass DMTP-5 Draft:
//    Pass-1 (M=1): MTP-1 exact hidden projection
//    Pass-2 (M=4): 4 parallel continuation slots via rank-64 LoRA (A[M=4, 64, D], B[M=4, D, 64])
//    Grid: (M_slots, ceil(D / 128), 1), Threadgroup: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void dmtp5_lora_continuation(device const float* h_anchor  [[buffer(0)]], // [D]
                                    device const float* emb_toks  [[buffer(1)]], // [M_slots, D]
                                    device const float* lora_A    [[buffer(2)]], // [M_slots, 64, D]
                                    device const float* lora_B    [[buffer(3)]], // [M_slots, D, 64]
                                    device const float* base_proj [[buffer(4)]], // [D] shared MTP-1 trunk out
                                    device float* h_draft_out     [[buffer(5)]], // [M_slots, D]
                                    constant int& D               [[buffer(6)]],
                                    constant int& lora_rank       [[buffer(7)]], // 64
                                    constant float& lora_scale    [[buffer(8)]],
                                    uint2 gid                     [[threadgroup_position_in_grid]],
                                    uint tid                      [[thread_index_in_threadgroup]]) {
    const int slot = int(gid.x);
    const int d_out = int(gid.y) * 128 + int(tid);
    threadgroup float s_z[64];
    threadgroup float s_sg[4];

    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;

    // Step 1: z[r] = sum_d lora_A[slot, r, d] * (h_anchor[d] + emb_toks[slot, d])
    for (int r = 0; r < lora_rank; ++r) {
        device const float* ar = lora_A + (ulong(slot) * lora_rank + r) * D;
        device const float* er = emb_toks + ulong(slot) * D;
        float acc = 0.0f;
        for (int d = int(tid); d < D; d += 128) {
            acc += ar[d] * (h_anchor[d] + er[d]);
        }
        acc = simd_sum(acc);
        if (lane == 0u) s_sg[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            s_z[r] = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 2: h_draft_out[slot, d_out] = base_proj[d_out] + lora_scale * sum_r lora_B[slot, d_out, r] * z[r]
    if (d_out < D) {
        device const float* br = lora_B + (ulong(slot) * D + d_out) * lora_rank;
        float delta = 0.0f;
        for (int r = 0; r < lora_rank; ++r) {
            delta += br[r] * s_z[r];
        }
        h_draft_out[ulong(slot) * D + d_out] = base_proj[d_out] + lora_scale * delta;
    }
}

// -----------------------------------------------------------------------------
// 3. 32K + dynamic_ctx_rows MXFP4 Draft Screening Head
//    Evaluates base screen vocab (32768 rows in planar MXFP4) plus dynamic_ctx_rows
//    (up to 1024 recent prompt/output rows in BF16/F32) in a single dispatch.
//    Grid: (ceil((screen_vocab + dyn_rows) / 4), M_batch, 1), Threadgroup: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void dmtp5_mxfp4_screen_head(device const uchar* W_e2m1    [[buffer(0)]], // [screen_vocab, D/2]
                                    device const uchar* W_ue8m0   [[buffer(1)]], // [screen_vocab, D/32]
                                    device const float* dyn_rows  [[buffer(2)]], // [dyn_count, D]
                                    device const float* h_draft   [[buffer(3)]], // [M_batch, D]
                                    device float* logits_out      [[buffer(4)]], // [M_batch, screen_vocab + dyn_count]
                                    constant int& screen_vocab    [[buffer(5)]], // 32768
                                    constant int& dyn_count       [[buffer(6)]], // <= 1024
                                    constant int& D               [[buffer(7)]],
                                    constant int& M_batch         [[buffer(8)]],
                                    uint2 gid                     [[threadgroup_position_in_grid]],
                                    uint tid                      [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5u);
    const int tok = int(gid.y);
    const int total_rows = screen_vocab + dyn_count;
    if (row >= total_rows || tok >= M_batch) return;

    const uint lane = tid & 31u;
    device const float* xr = h_draft + ulong(tok) * D;
    float acc = 0.0f;

    if (row < screen_vocab) {
        const int nblk32 = D >> 5;
        device const uchar* rq = W_e2m1 + ulong(row) * (D >> 1);
        device const uchar* rs = W_ue8m0 + ulong(row) * nblk32;
        for (int b = int(lane); b < nblk32; b += 32) {
            const float sc = nc_ue8m0_to_f32(rs[b]);
            device const uint4* qp = (device const uint4*)(rq + b * 16);
            const uint4 qv = *qp;
            const uint words[4] = {qv.x, qv.y, qv.z, qv.w};
            float bs = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint word = words[w];
                device const float4* xp = (device const float4*)(xr + b * 32 + w * 8);
                const float4 x0 = xp[0], x1 = xp[1];
                bs += kMxfp4Lut[(word >>  0) & 0xFu] * x0.x
                    + kMxfp4Lut[(word >>  4) & 0xFu] * x0.y
                    + kMxfp4Lut[(word >>  8) & 0xFu] * x0.z
                    + kMxfp4Lut[(word >> 12) & 0xFu] * x0.w
                    + kMxfp4Lut[(word >> 16) & 0xFu] * x1.x
                    + kMxfp4Lut[(word >> 20) & 0xFu] * x1.y
                    + kMxfp4Lut[(word >> 24) & 0xFu] * x1.z
                    + kMxfp4Lut[(word >> 28) & 0xFu] * x1.w;
            }
            acc += sc * bs;
        }
    } else {
        const int dyn_idx = row - screen_vocab;
        device const float4* wr = (device const float4*)(dyn_rows + ulong(dyn_idx) * D);
        device const float4* xv = (device const float4*)xr;
        for (int i = int(lane); i < (D >> 2); i += 32) {
            const float4 w = wr[i];
            const float4 x = xv[i];
            acc += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        logits_out[ulong(tok) * total_rows + row] = acc;
    }
}

// -----------------------------------------------------------------------------
// 4. Anchor-Immutable 5.75 MiB GDP Rank-3 Delta Ring Verify & O(1) Commit
//    Verify nodes evaluate speculative tokens against immutable anchor S_anchor
//    and write only rank-3 delta triples (k_eff[3][dk], v_delta[3][dv], decay)
//    into the 5.75 MiB ring buffer. On accept, O(1) commit folds only the
//    winning node's rank-3 delta into S_anchor without touching rejected branches.
// -----------------------------------------------------------------------------
struct GdpRank3DeltaSlot {
    float decay;
    float pad[3];
    float k_vecs[3][128]; // 3 * 128 = 384 floats
    float d_vecs[3][64];  // 3 * 64  = 192 floats (beta * (v - k^T S))
}; // 2,320 B per (layer, head, node) -> 32 * 24 * 8 * ~984 B fp16/bf16 ~ 5.75 MiB

kernel void dmtp5_gdp_ring_verify(device const float* S_anchor   [[buffer(0)]], // [H, dv, dk] immutable during verify
                                  device const float* q_node     [[buffer(1)]], // [n_nodes, H, dk]
                                  device const float* k_node     [[buffer(2)]], // [n_nodes, H, 3, dk]
                                  device const float* v_node     [[buffer(3)]], // [n_nodes, H, 3, dv]
                                  device const float* decay_node [[buffer(4)]], // [n_nodes, H]
                                  device const float* beta_node  [[buffer(5)]], // [n_nodes, H, 3]
                                  device half* ring_k            [[buffer(6)]], // [n_nodes, H, 3, dk] fp16 delta ring
                                  device half* ring_d            [[buffer(7)]], // [n_nodes, H, 3, dv] fp16 delta ring
                                  device float* ring_decay       [[buffer(8)]], // [n_nodes, H]
                                  device float* o_verify         [[buffer(9)]], // [n_nodes, H, dv]
                                  constant int& n_nodes          [[buffer(10)]],
                                  constant int& H                [[buffer(11)]],
                                  constant int& dk               [[buffer(12)]], // 128
                                  constant int& dv               [[buffer(13)]], // 64
                                  uint3 gid                      [[threadgroup_position_in_grid]],
                                  uint lane                      [[thread_index_in_simdgroup]]) {
    const int node = int(gid.x);
    const int h    = int(gid.y);
    const int v0   = int(gid.z) * 8;
    if (node >= n_nodes || h >= H || v0 >= dv) return;

    const int k_base = int(lane) * 4;
    device const float* Sh = S_anchor + (ulong(h) * dv + v0) * dk;
    const float decay = decay_node[ulong(node) * H + h];
    if (v0 == 0 && lane == 0u) ring_decay[ulong(node) * H + h] = decay;

    float s[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 sv = *(device const float4*)(Sh + ulong(r) * dk + k_base);
        s[r][0] = sv.x * decay;
        s[r][1] = sv.y * decay;
        s[r][2] = sv.z * decay;
        s[r][3] = sv.w * decay;
    }

    for (int p = 0; p < 3; ++p) {
        const float4 kv = *(device const float4*)(k_node + ((ulong(node) * H + h) * 3 + p) * dk + k_base);
        const float beta = nc_sigmoid(beta_node[(ulong(node) * H + h) * 3 + p]);
        device const float* vp = v_node + ((ulong(node) * H + h) * 3 + p) * dv + v0;

        if (v0 == 0) {
            device half* rk = ring_k + ((ulong(node) * H + h) * 3 + p) * dk + k_base;
            rk[0] = half(kv.x); rk[1] = half(kv.y); rk[2] = half(kv.z); rk[3] = half(kv.w);
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float partial = s[r][0] * kv.x + s[r][1] * kv.y + s[r][2] * kv.z + s[r][3] * kv.w;
            partial += simd_shuffle_xor(partial, ushort(16));
            partial += simd_shuffle_xor(partial, ushort(8));
            partial += simd_shuffle_xor(partial, ushort(4));
            partial += simd_shuffle_xor(partial, ushort(2));
            partial += simd_shuffle_xor(partial, ushort(1));
            const float delta = beta * (vp[r] - partial);
            if (lane == 0u) {
                ring_d[((ulong(node) * H + h) * 3 + p) * dv + v0 + r] = half(delta);
            }
            s[r][0] += kv.x * delta;
            s[r][1] += kv.y * delta;
            s[r][2] += kv.z * delta;
            s[r][3] += kv.w * delta;
        }
    }

    const float4 qv = *(device const float4*)(q_node + (ulong(node) * H + h) * dk + k_base);
    device float* op = o_verify + (ulong(node) * H + h) * dv + v0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float partial = s[r][0] * qv.x + s[r][1] * qv.y + s[r][2] * qv.z + s[r][3] * qv.w;
        partial += simd_shuffle_xor(partial, ushort(16));
        partial += simd_shuffle_xor(partial, ushort(8));
        partial += simd_shuffle_xor(partial, ushort(4));
        partial += simd_shuffle_xor(partial, ushort(2));
        partial += simd_shuffle_xor(partial, ushort(1));
        if (lane == 0u) op[r] = partial;
    }
}

// O(1) accepted-path commit: folds the accepted path node's rank-3 delta into S_anchor
kernel void dmtp5_gdp_ring_commit(device float* S_anchor             [[buffer(0)]], // [H, dv, dk]
                                  device const half* ring_k          [[buffer(1)]], // [n_nodes, H, 3, dk]
                                  device const half* ring_d          [[buffer(2)]], // [n_nodes, H, 3, dv]
                                  device const float* ring_decay     [[buffer(3)]], // [n_nodes, H]
                                  device const Dmtp5VerifyRecord64* rec [[buffer(4)]],
                                  constant int& H                    [[buffer(5)]],
                                  constant int& dk                   [[buffer(6)]],
                                  constant int& dv                   [[buffer(7)]],
                                  uint3 gid                          [[threadgroup_position_in_grid]],
                                  uint lane                          [[thread_index_in_simdgroup]]) {
    const int acc_steps = rec->out[0]; // accepted draft count (0..5)
    if (acc_steps <= 0) return;
    const int accepted_node = rec->out[7]; // winning leaf/node slot in delta ring
    const int h = int(gid.x);
    const int v_row = int(gid.y) * 8 + int(gid.z);
    if (h >= H || v_row >= dv) return;

    const int k_base = int(lane) * 4;
    device float4* sp = (device float4*)(S_anchor + (ulong(h) * dv + v_row) * dk + k_base);
    float4 sv = *sp;
    const float decay = ring_decay[ulong(accepted_node) * H + h];
    sv *= decay;

    for (int p = 0; p < 3; ++p) {
        device const half* rk = ring_k + ((ulong(accepted_node) * H + h) * 3 + p) * dk + k_base;
        const float4 kv = float4(float(rk[0]), float(rk[1]), float(rk[2]), float(rk[3]));
        const float delta = float(ring_d[((ulong(accepted_node) * H + h) * 3 + p) * dv + v_row]);
        sv += kv * delta;
    }
    *sp = sv;
}

// -----------------------------------------------------------------------------
// 5. 64 B Philox-4x32-10 On-GPU Stochastic LiteTree Verifier
//    Evaluates tree candidates against target top-k probabilities and draft probs,
//    emits 64 B Dmtp5VerifyRecord64 (accepted length, committed tokens, bonus token).
//    Grid: (1, 1, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void dmtp5_philox_litetree_verify(device Dmtp5VerifyRecord64* rec [[buffer(0)]],
                                         device const int* draft_ids     [[buffer(1)]], // [max_tree_nodes]
                                         device const int* tree_parents  [[buffer(2)]], // [max_tree_nodes]
                                         device const float* target_tv   [[buffer(3)]], // [max_tree_nodes, K]
                                         device const int* target_ti     [[buffer(4)]], // [max_tree_nodes, K]
                                         device const float* draft_qp    [[buffer(5)]], // [max_tree_nodes]
                                         constant int& num_nodes         [[buffer(6)]],
                                         constant int& K                 [[buffer(7)]],
                                         constant float& temp            [[buffer(8)]],
                                         constant uint64_t& seed         [[buffer(9)]],
                                         uint tid                        [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;

    int cur_node = 0; // root anchor
    int acc = 0;
    int bonus = target_ti[0];
    uint64_t ctr = rec->philox_ctr;

    if (temp <= 0.0f) {
        // Greedy tree traversal
        for (int depth = 1; depth < 6; ++depth) {
            const int best_tok = target_ti[cur_node * K];
            int matched_child = -1;
            for (int n = 1; n < num_nodes; ++n) {
                if (tree_parents[n] == cur_node && draft_ids[n] == best_tok) {
                    matched_child = n;
                    break;
                }
            }
            if (matched_child < 0) {
                bonus = best_tok;
                break;
            }
            rec->out[1 + acc] = best_tok;
            ++acc;
            cur_node = matched_child;
            bonus = target_ti[cur_node * K];
        }
    } else {
        // Stochastic rejection sampling with Philox-4x32-10
        for (int depth = 1; depth < 6; ++depth) {
            const float mx = target_tv[cur_node * K];
            float z = 0.0f;
            for (int j = 0; j < K; ++j) z += exp((target_tv[cur_node * K + j] - mx) / temp);

            int matched_child = -1;
            for (int n = 1; n < num_nodes; ++n) {
                if (tree_parents[n] != cur_node) continue;
                const int cand_tok = draft_ids[n];
                float p_t = 0.0f;
                for (int j = 0; j < K; ++j) {
                    if (target_ti[cur_node * K + j] == cand_tok) {
                        p_t = exp((target_tv[cur_node * K + j] - mx) / temp) / z;
                        break;
                    }
                }
                const float q_t = max(draft_qp[n], 1e-12f);
                const float u = philox4x32_10_u01(seed, ctr, uint(depth * 16 + n));
                if (u * q_t < p_t) {
                    matched_child = n;
                    break;
                }
            }
            if (matched_child < 0) {
                // Sample residual bonus token from target distribution
                const float u2 = philox4x32_10_u01(seed, ctr, uint(depth * 16 + 15));
                float cdf = 0.0f;
                int pick = K - 1;
                for (int j = 0; j < K; ++j) {
                    cdf += exp((target_tv[cur_node * K + j] - mx) / temp) / z;
                    if (u2 <= cdf) { pick = j; break; }
                }
                bonus = target_ti[cur_node * K + pick];
                break;
            }
            rec->out[1 + acc] = draft_ids[matched_child];
            ++acc;
            cur_node = matched_child;
            bonus = target_ti[cur_node * K];
        }
    }

    rec->out[0] = acc;
    rec->out[6] = bonus;
    rec->out[7] = cur_node;
    rec->philox_ctr = ctr + 1ull;
}
