// =============================================================================
// engine/src/nemochonk/metal/nemochonk_gdp.metal
//
// Gated DeltaProduct (GDP P=3 Householder) kernels for Apple Silicon Metal:
//   - Fused conv1d(k=4) + SiLU + L2_norm + conv_hist update
//   - 32-lane SIMD-group [8, 128] row-decoupled GDP P=3 Householder scan
//     using 5-step simd_shuffle_xor butterfly with 0 threadgroup barriers
//   - Mamba2 post-SiLU gated RMSNorm (rmsnorm(o, w, eps) * silu(gate))
// =============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef NEMOCHONK_CORE_MSL_DEFINED
inline float nc_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float nc_silu(float x) { return x / (1.0f + exp(-x)); }
#endif

// 5-step simd_xor butterfly reduction across 32 lanes (0 threadgroup barriers)
inline float gdp_simd_sum_xor(float v) {
    v += simd_shuffle_xor(v, ushort(16));
    v += simd_shuffle_xor(v, ushort(8));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    return v;
}

// -----------------------------------------------------------------------------
// 1. Fused conv1d(k=4) + SiLU + L2_norm (for Q, K_p0..p2, V_p0..p2)
//    proj: [N, proj_stride], q/k/v_conv_w: [C_conv, 4], hist: [C_conv, 3]
//    Grid: (H, P_groups, 1) or (N * H, 1, 1) with 128 threads (dk = 128)
// -----------------------------------------------------------------------------
kernel void gdp_conv_silu_l2norm(device const float* proj      [[buffer(0)]],
                                 device const float* conv_w    [[buffer(1)]], // [C_conv, 4]
                                 device float* conv_hist       [[buffer(2)]], // [C_conv, 3]
                                 device float* q_out           [[buffer(3)]], // [N, H, dk]
                                 device float* k_out           [[buffer(4)]], // [N, H, P, dk]
                                 device float* v_out           [[buffer(5)]], // [N, H, P, dv]
                                 constant int& N               [[buffer(6)]],
                                 constant int& H               [[buffer(7)]],
                                 constant int& dk              [[buffer(8)]], // 128
                                 constant int& dv              [[buffer(9)]], // 64
                                 constant int& P               [[buffer(10)]], // 3
                                 constant int& proj_stride     [[buffer(11)]],
                                 constant int& update_hist     [[buffer(12)]],
                                 uint2 gid                     [[threadgroup_position_in_grid]],
                                 uint tid                      [[thread_index_in_threadgroup]]) {
    const int t = int(gid.x);
    const int h = int(gid.y);
    if (t >= N || h >= H || int(tid) >= dk) return;

    const int q_dim = H * dk;
    const int k_dim = H * P * dk;
    const int lane = int(tid & 31u);
    const int sg = int(tid >> 5u);
    threadgroup float sm_sg[4];

    // 1) Query channel: conv1d(k=4) + SiLU + L2_norm + 1/sqrt(dk)
    {
        const int c = h * dk + int(tid);
        device const float* w = conv_w + ulong(c) * 4u;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = t - 3 + j;
            const float x = (idx >= 0)
                ? proj[ulong(idx) * proj_stride + c]
                : conv_hist[ulong(c) * 3u + (3 + idx)];
            acc += w[j] * x;
        }
        const float yq = nc_silu(acc);
        float n2 = simd_sum(yq * yq);
        if (lane == 0) sm_sg[sg] = n2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot_q = sm_sg[0] + sm_sg[1] + sm_sg[2] + sm_sg[3];
        const float inv_q = rsqrt(tot_q + 1e-6f) * rsqrt(float(dk));
        q_out[(ulong(t) * H + h) * dk + int(tid)] = yq * inv_q;
    }

    // 2) Householder Key channels (p = 0..P-1): conv1d(k=4) + SiLU + L2_norm
    for (int p = 0; p < P; ++p) {
        const int c = q_dim + (h * P + p) * dk + int(tid);
        device const float* w = conv_w + ulong(c) * 4u;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = t - 3 + j;
            const float x = (idx >= 0)
                ? proj[ulong(idx) * proj_stride + c]
                : conv_hist[ulong(c) * 3u + (3 + idx)];
            acc += w[j] * x;
        }
        const float yk = nc_silu(acc);
        float n2 = simd_sum(yk * yk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) sm_sg[sg] = n2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot_k = sm_sg[0] + sm_sg[1] + sm_sg[2] + sm_sg[3];
        const float inv_k = rsqrt(tot_k + 1e-6f);
        k_out[((ulong(t) * H + h) * P + p) * dk + int(tid)] = yk * inv_k;
    }

    // 3) Value channels (p = 0..P-1, dv = 64): conv1d(k=4) + SiLU
    if (int(tid) < dv) {
        for (int p = 0; p < P; ++p) {
            const int c = q_dim + k_dim + (h * P + p) * dv + int(tid);
            device const float* w = conv_w + ulong(c) * 4u;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = t - 3 + j;
                const float x = (idx >= 0)
                    ? proj[ulong(idx) * proj_stride + c]
                    : conv_hist[ulong(c) * 3u + (3 + idx)];
                acc += w[j] * x;
            }
            v_out[((ulong(t) * H + h) * P + p) * dv + int(tid)] = nc_silu(acc);
        }
    }

    // Update 3-tap conv history on the last token of the step
    if (update_hist && t == N - 1) {
        const int c_q = h * dk + int(tid);
        for (int j = 0; j < 3; ++j) {
            const int idx = N - 3 + j;
            const float prev_q = (idx >= 0) ? proj[ulong(idx) * proj_stride + c_q] : conv_hist[ulong(c_q) * 3u + (3 + idx)];
            conv_hist[ulong(c_q) * 3u + j] = prev_q;
        }
        for (int p = 0; p < P; ++p) {
            const int c_k = q_dim + (h * P + p) * dk + int(tid);
            for (int j = 0; j < 3; ++j) {
                const int idx = N - 3 + j;
                const float prev_k = (idx >= 0) ? proj[ulong(idx) * proj_stride + c_k] : conv_hist[ulong(c_k) * 3u + (3 + idx)];
                conv_hist[ulong(c_k) * 3u + j] = prev_k;
            }
            if (int(tid) < dv) {
                const int c_v = q_dim + k_dim + (h * P + p) * dv + int(tid);
                for (int j = 0; j < 3; ++j) {
                    const int idx = N - 3 + j;
                    const float prev_v = (idx >= 0) ? proj[ulong(idx) * proj_stride + c_v] : conv_hist[ulong(c_v) * 3u + (3 + idx)];
                    conv_hist[ulong(c_v) * 3u + j] = prev_v;
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2. 32-lane SIMD-group [8, 128] Row-Decoupled GDP P=3 Householder Scan
//    0 threadgroup barriers! Each 32-lane simdgroup owns an [8, 128] tile of S[h]:
//      - 8 value rows (v0 .. v0 + 7)
//      - 128 key cols split 4 per lane across 32 lanes (k_base = lane * 4)
//    All P=3 Householder reflections and query dot products reduce via 5-step simd_xor.
//    Grid: (H, dv / 8, 1), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void gdp_p3_scan(device float* S_state          [[buffer(0)]], // [H, dv, dk] = [24, 64, 128]
                        device const float* q_in       [[buffer(1)]], // [N, H, dk]
                        device const float* k_in       [[buffer(2)]], // [N, H, P, dk]
                        device const float* v_in       [[buffer(3)]], // [N, H, P, dv]
                        device const float* f_gate     [[buffer(4)]], // [N, H] scalar/head decay pre-act
                        device const float* beta_raw   [[buffer(5)]], // [N, H, P]
                        device const float* A_log      [[buffer(6)]], // [H]
                        device const float* dt_bias    [[buffer(7)]], // [H]
                        device float* o_pre            [[buffer(8)]], // [N, H, dv]
                        constant int& N                [[buffer(9)]],
                        constant int& H                [[buffer(10)]],
                        constant int& dk               [[buffer(11)]], // 128
                        constant int& dv               [[buffer(12)]], // 64
                        constant int& P                [[buffer(13)]], // 3
                        constant float& lower_bound    [[buffer(14)]],
                        uint2 gid                      [[threadgroup_position_in_grid]],
                        uint lane                      [[thread_index_in_simdgroup]]) {
    const int h = int(gid.x);
    const int v0 = int(gid.y) * 8;
    if (h >= H || v0 >= dv) return;

    const int k_base = int(lane) * 4;
    device float* Sh = S_state + (ulong(h) * dv + v0) * dk;

    // Load [8, 128] state slice into 32 registers per lane (0 threadgroup memory)
    float s[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 sv = *(device const float4*)(Sh + ulong(r) * dk + k_base);
        s[r][0] = sv.x;
        s[r][1] = sv.y;
        s[r][2] = sv.z;
        s[r][3] = sv.w;
    }

    const float a_exp = exp(A_log[h]);
    const float h_dt = dt_bias[h];

    for (int t = 0; t < N; ++t) {
        const float fg = f_gate[ulong(t) * H + h];
        const float decay = exp(lower_bound * nc_sigmoid(a_exp * (fg + h_dt)));

        // Exponential decay on [8, 128] state tile
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r][0] *= decay;
            s[r][1] *= decay;
            s[r][2] *= decay;
            s[r][3] *= decay;
        }

        // P = 3 sequential Householder rank-1 delta updates with 0 threadgroup barriers
        for (int p = 0; p < P; ++p) {
            const float4 kv = *(device const float4*)(k_in + ((ulong(t) * H + h) * P + p) * dk + k_base);
            const float beta = nc_sigmoid(beta_raw[(ulong(t) * H + h) * P + p]);
            device const float* vp = v_in + ((ulong(t) * H + h) * P + p) * dv + v0;

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float partial = s[r][0] * kv.x + s[r][1] * kv.y + s[r][2] * kv.z + s[r][3] * kv.w;
                const float pred = gdp_simd_sum_xor(partial); // 5-step simd_xor
                const float delta = beta * (vp[r] - pred);
                s[r][0] += kv.x * delta;
                s[r][1] += kv.y * delta;
                s[r][2] += kv.z * delta;
                s[r][3] += kv.w * delta;
            }
        }

        // Query readout across 5-step simd_xor
        const float4 qv = *(device const float4*)(q_in + (ulong(t) * H + h) * dk + k_base);
        device float* op = o_pre + (ulong(t) * H + h) * dv + v0;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float partial = s[r][0] * qv.x + s[r][1] * qv.y + s[r][2] * qv.z + s[r][3] * qv.w;
            const float out_r = gdp_simd_sum_xor(partial);
            if (lane == 0u) op[r] = out_r;
        }
    }

    // Store updated [8, 128] state slice back to global memory
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        *(device float4*)(Sh + ulong(r) * dk + k_base) = float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    }
}

// -----------------------------------------------------------------------------
// 3. Mamba2 Post-SiLU Gated RMSNorm:
//    y[t, h, v] = RMSNorm(o_pre[t, h, v], o_norm_w[v], eps) * silu(g_raw[t, h, v])
//    Grid: (N, H, 1), Threadgroup: (64, 1, 1) (dv = 64 -> 2 SIMD groups or 1 pass)
// -----------------------------------------------------------------------------
kernel void gdp_mamba2_gated_rmsnorm(device const float* o_pre    [[buffer(0)]], // [N, H, dv]
                                     device const float* g_raw    [[buffer(1)]], // [N, H, dv]
                                     device const float* o_norm_w [[buffer(2)]], // [dv]
                                     device float* y_out          [[buffer(3)]], // [N, H * dv]
                                     constant int& H              [[buffer(4)]],
                                     constant int& dv             [[buffer(5)]],
                                     constant float& eps          [[buffer(6)]],
                                     uint2 gid                    [[threadgroup_position_in_grid]],
                                     uint tid                     [[thread_index_in_threadgroup]]) {
    const int t = int(gid.x);
    const int h = int(gid.y);
    if (h >= H || int(tid) >= dv) return;

    const ulong base = (ulong(t) * H + h) * dv;
    const float v = o_pre[base + tid];
    const float g = g_raw[base + tid];

    threadgroup float sm_sg[4];
    const float partial = simd_sum(v * v);
    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    if (lane == 0u) sm_sg[sg] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ss = 0.0f;
    const uint nsg = (uint(dv) + 31u) >> 5;
    for (uint s = 0; s < nsg; ++s) ss += sm_sg[s];

    const float inv_rms = rsqrt(ss / float(dv) + eps);
    y_out[base + tid] = (v * inv_rms * o_norm_w[tid]) * nc_silu(g);
}
