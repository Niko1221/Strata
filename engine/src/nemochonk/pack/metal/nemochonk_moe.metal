// =============================================================================
// engine/src/nemochonk/metal/nemochonk_moe.metal
//
// Latent-768 2-Matrix Clamped-ReLU^2 ShortcutMoE kernels for Apple Silicon Metal:
//   - Normalized Sigmoid Top-10 (routed_scale = 3.16f) router with deterministic
//     tie-breaking by lower expert id
//   - 2-matrix Clamped-ReLU^2 (clamp = 16.0f) activation
//   - 7-stage SIMD-group FWHT-128 butterfly (4 elements/lane x 32 lanes)
//   - Unit-gain RMSNorm_1 ShortcutMoE + SharedExpert combine
// =============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef NEMOCHONK_CORE_MSL_DEFINED
inline float nc_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float nc_tg_sum(float v, threadgroup float* sm, uint tid, uint nthreads) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    const uint nw = (nthreads + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) acc += sm[i];
    return acc;
}
#endif

constant float kFwht128Norm = 0.08838834764831845f; // 1 / sqrt(128)

// 7-stage SIMD-group FWHT-128 butterfly:
//   Stages 1..2: intra-lane 4-element radix-4 Walsh-Hadamard transform
//   Stages 3..7: 5-step simd_shuffle_xor butterfly across 32 lanes (masks 1, 2, 4, 8, 16)
inline void moe_fwht128_butterfly(thread float v[4], uint lane) {
    // Stage 1 & 2 (intra-lane 4-way WHT)
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;

    // Stages 3..7 (cross-lane 32-lane WHT via simd_shuffle_xor)
#pragma unroll
    for (ushort mask = 1u; mask <= 16u; mask <<= 1) {
        const bool upper = (lane & mask) != 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float partner = simd_shuffle_xor(v[i], mask);
            v[i] = upper ? (partner - v[i]) : (v[i] + partner);
        }
    }

    // Orthonormal 1 / sqrt(128) scaling
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= kFwht128Norm;
    }
}

// -----------------------------------------------------------------------------
// 1. Normalized Sigmoid Top-10 Router (routed_scale = 3.16f)
//    score[e] = sigmoid(logit[e]) + sel_bias[e]
//    Selects top_k (10 in production, parameterized) experts deterministically,
//    then normalizes unbiased sigmoid weights:
//      w[k] = (sig[chosen[k]] / (sum_j sig[chosen[j]] + 1e-20f)) * routed_scale
//    Grid: (N, 1, 1), Threadgroup: (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void moe_sigmoid_top10_route(device const float* logits   [[buffer(0)]], // [N, E]
                                    device const float* sel_bias [[buffer(1)]], // [E] (optional)
                                    device int* out_idx          [[buffer(2)]], // [N, top_k]
                                    device float* out_w          [[buffer(3)]], // [N, top_k]
                                    constant int& E              [[buffer(4)]], // 512
                                    constant int& top_k          [[buffer(5)]], // 10
                                    constant float& routed_scale [[buffer(6)]], // 3.16f
                                    constant int& has_bias       [[buffer(7)]],
                                    uint tok                     [[threadgroup_position_in_grid]],
                                    uint tid                     [[thread_index_in_threadgroup]]) {
    threadgroup float s_sig[512];
    threadgroup float s_sc[512];
    threadgroup float s_sg_val[8];
    threadgroup int   s_sg_idx[8];
    threadgroup int   s_chosen[16];
    threadgroup int   s_best_eid;

    device const float* row = logits + ulong(tok) * E;
    for (int e = int(tid); e < E; e += 256) {
        const float sig = nc_sigmoid(row[e]);
        s_sig[e] = sig;
        s_sc[e] = sig + (has_bias ? sel_bias[e] : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;

    for (int k = 0; k < top_k; ++k) {
        float bv = -INFINITY;
        int bi = 0x7FFFFFFF;
        for (int e = int(tid); e < E; e += 256) {
            const float sc = s_sc[e];
            if (sc > bv || (sc == bv && e < bi)) {
                bv = sc;
                bi = e;
            }
        }
#pragma unroll
        for (ushort o = 16u; o >= 1u; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_sg_val[sg] = bv;
            s_sg_idx[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_v = s_sg_val[0];
            int best_i = s_sg_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (s_sg_val[w] > best_v || (s_sg_val[w] == best_v && s_sg_idx[w] < best_i)) {
                    best_v = s_sg_val[w];
                    best_i = s_sg_idx[w];
                }
            }
            s_best_eid = best_i;
            s_chosen[k] = best_i;
            s_sc[best_i] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (int(tid) < top_k) {
        float sum_sig = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_sig += s_sig[s_chosen[k]];
        const int eid = s_chosen[tid];
        out_idx[ulong(tok) * top_k + int(tid)] = eid;
        out_w[ulong(tok) * top_k + int(tid)] = (s_sig[eid] / (sum_sig + 1e-20f)) * routed_scale;
    }
}

// -----------------------------------------------------------------------------
// 2. 2-Matrix Clamped-ReLU^2 (clamp = 16.0f) Activation
//    act[i] = (clamp(x[i], 0.0f, clamp_scale))^2
// -----------------------------------------------------------------------------
kernel void moe_clamped_relu2_act(device const float* w1_out [[buffer(0)]],
                                  device float* act_out      [[buffer(1)]],
                                  constant int& total_elems  [[buffer(2)]],
                                  constant float& clamp_val  [[buffer(3)]], // 16.0f
                                  uint gid                   [[thread_position_in_grid]]) {
    if (int(gid) >= total_elems) return;
    const float r = clamp(w1_out[gid], 0.0f, clamp_val);
    act_out[gid] = r * r;
}

// -----------------------------------------------------------------------------
// 3. 7-Stage SIMD-Group FWHT-128 Butterfly Kernel
//    Grid: (N, D / 128, 1), Threadgroup: (32, 1, 1) (1 simdgroup per 128-wide block)
// -----------------------------------------------------------------------------
kernel void moe_fwht128_simd(device const float* in_vec [[buffer(0)]], // [N, D]
                             device float* out_vec      [[buffer(1)]], // [N, D]
                             constant int& D            [[buffer(2)]],
                             uint2 gid                  [[threadgroup_position_in_grid]],
                             uint lane                  [[thread_index_in_simdgroup]]) {
    const int tok = int(gid.x);
    const int blk128 = int(gid.y);
    const ulong off = ulong(tok) * D + ulong(blk128) * 128u + ulong(lane) * 4u;

    const float4 xv = *(device const float4*)(in_vec + off);
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    moe_fwht128_butterfly(v, lane);
    *(device float4*)(out_vec + off) = float4(v[0], v[1], v[2], v[3]);
}

// -----------------------------------------------------------------------------
// 4. Unit-Gain RMSNorm_1 ShortcutMoE + SharedExpert Combine
//    y[t, d] = RMSNorm_1(sum_{k=0..top_k-1} route_w[t, k] * routed_out[t, k, d], eps)
//              + shared_out[t, d]
//    (unit-gain RMSNorm_1 uses gamma = 1.0f without external weight vector)
//    Grid: (N, 1, 1), Threadgroup: (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void moe_rmsnorm1_shortcut_combine(device const float* routed_out [[buffer(0)]], // [N, top_k, D]
                                          device const float* route_w    [[buffer(1)]], // [N, top_k]
                                          device const float* shared_out [[buffer(2)]], // [N, D]
                                          device float* y_out            [[buffer(3)]], // [N, D]
                                          constant int& D                [[buffer(4)]], // 768 or 3072
                                          constant int& top_k            [[buffer(5)]], // 10
                                          constant float& eps            [[buffer(6)]], // 1e-5f
                                          uint tok                       [[threadgroup_position_in_grid]],
                                          uint tid                       [[thread_index_in_threadgroup]]) {
    threadgroup float sm_sg[8];
    threadgroup float s_w[16];
    if (int(tid) < top_k) {
        s_w[tid] = route_w[ulong(tok) * top_k + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ss = 0.0f;
    for (int d = int(tid); d < D; d += 256) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc += s_w[k] * routed_out[(ulong(tok) * top_k + k) * D + d];
        }
        ss += acc * acc;
    }
    ss = nc_tg_sum(ss, sm_sg, tid, 256u);
    const float inv_rms1 = rsqrt(ss / float(D) + eps);

    for (int d = int(tid); d < D; d += 256) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc += s_w[k] * routed_out[(ulong(tok) * top_k + k) * D + d];
        }
        // Unit-gain RMSNorm_1 (gamma == 1.0f) + SharedExpert shortcut sum
        y_out[ulong(tok) * D + d] = (acc * inv_rms1) + shared_out[ulong(tok) * D + d];
    }
}
