// gpu: Mamba-2 kernels (conv/scan/norm, scalar and batched) and the d_silu device helper
#pragma once

namespace strata::nemotron {
namespace {

__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + __expf(-x)); }

// Mamba-2 step on the GPU: conv1d (kernel d_conv) + bias + SiLU, the per-head scalar-decay scan, and the
// silu(z) * y + grouped RMSNorm post-op.  Same arithmetic as the CPU reference (proj is the d_in_proj vector).
__global__ void k_mamba_conv(const float* proj, const float* cw, const float* cb, float* state, float* xbc,
                             int d_inner, int conv_dim, int d_conv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float acc = cb[c];
    for (int k = 0; k < d_conv - 1; ++k) acc += state[k * conv_dim + c] * cw[c * d_conv + k];
    const float cur = proj[d_inner + c];
    acc += cur * cw[c * d_conv + (d_conv - 1)];
    for (int k = 0; k + 1 < d_conv - 1; ++k) state[k * conv_dim + c] = state[(k + 1) * conv_dim + c];
    state[(d_conv - 2) * conv_dim + c] = cur;
    xbc[c] = d_silu(acc);
}

__global__ void k_mamba_scan(const float* proj, const float* xbc, const float* dt_b, const float* A, const float* D,
                             float* ss, float* yraw, int n_head, int head_dim, int d_state, int n_group, int dt_off,
                             int b_base, int c_base) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const float dt = proj[dt_off + h] + dt_b[h];
    const float dt_sp = dt > 20.0f ? dt : log1pf(__expf(dt));
    const float dA = __expf(dt_sp * A[h]);
    const int grp = h / (n_head / n_group);
    const float* B = xbc + b_base + grp * d_state;
    const float* C = xbc + c_base + grp * d_state;
    const int i = h * head_dim + d;
    const float x = xbc[i];
    const float xd = x * dt_sp;
    float* row = ss + (size_t)i * d_state;
    float sum = 0.0f;
    for (int s = 0; s < d_state; ++s) {
        const float v = row[s] * dA + xd * B[s];
        row[s] = v;
        sum += v * C[s];
    }
    yraw[i] = sum + x * D[h];
}

// batched Mamba-2: one call per layer over n tokens — conv walks the tokens inside the block (state is sequential),
// the scan keeps one block per head and loops over tokens, the norm is one block per (group, token).
__global__ void k_mamba_conv_b(const float* projb, const float* cw, const float* cb, float* state, float* xbcb, int n_tok,
                               int d_inner, int conv_dim, int d_conv, int d_in_proj) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    if (d_conv == 4) {
        // the 3-tap shift register stays in registers (the generic loop re-reads it from global every token)
        const float w0 = cw[c * 4 + 0], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
        float s0 = state[0 * conv_dim + c], s1 = state[1 * conv_dim + c], s2 = state[2 * conv_dim + c];
        const float b0 = cb[c];
        for (int t = 0; t < n_tok; ++t) {
            const float cur = projb[(size_t)t * d_in_proj + d_inner + c];
            const float acc = b0 + s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            xbcb[(size_t)t * conv_dim + c] = d_silu(acc);
            s0 = s1; s1 = s2; s2 = cur;
        }
        state[0 * conv_dim + c] = s0;
        state[1 * conv_dim + c] = s1;
        state[2 * conv_dim + c] = s2;
        return;
    }
    for (int t = 0; t < n_tok; ++t) {
        const float* proj = projb + (size_t)t * d_in_proj;
        float acc = cb[c];
        for (int k = 0; k < d_conv - 1; ++k) acc += state[k * conv_dim + c] * cw[c * d_conv + k];
        const float cur = proj[d_inner + c];
        acc += cur * cw[c * d_conv + (d_conv - 1)];
        for (int k = 0; k + 1 < d_conv - 1; ++k) state[k * conv_dim + c] = state[(k + 1) * conv_dim + c];
        state[(d_conv - 2) * conv_dim + c] = cur;
        xbcb[(size_t)t * conv_dim + c] = d_silu(acc);
    }
}

// The state scan: 4 threads share one (head, dim) row, each owning a quarter of the d_state entries in
// registers; the sum over the state is reduced across the quad with two shuffles.
__global__ void k_mamba_scan_b(const float* projb, const float* xbcb, const float* dt_b, const float* A, const float* D,
                               float* ss, float* yrawb, int n_tok, int n_head, int head_dim, int d_state, int n_group,
                               int dt_off, int b_base, int c_base, int d_in_proj, int conv_dim) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int d = tid >> 4, p = tid & 15;
    if (d >= head_dim) return;
    const int grp = h / (n_head / n_group);
    const int i = h * head_dim + d;
    float* row = ss + (size_t)i * d_state;
    const int SB = d_state >> 4;
    float st[64];
    for (int c = 0; c < SB; ++c) st[c] = row[p * SB + c];
    const float Ah = A[h], Dh = D[h];
    for (int t = 0; t < n_tok; ++t) {
        const float* proj = projb + (size_t)t * d_in_proj;
        const float* xbc = xbcb + (size_t)t * conv_dim;
        const float dt = proj[dt_off + h] + dt_b[h];
        const float dt_sp = dt > 20.0f ? dt : log1pf(__expf(dt));
        const float dA = __expf(dt_sp * Ah);
        const float* B = xbc + b_base + grp * d_state + p * SB;
        const float* C = xbc + c_base + grp * d_state + p * SB;
        const float x = xbc[i];
        const float xd = x * dt_sp;
        float sum = 0.0f;
        for (int c = 0; c < SB; ++c) {
            const float v = st[c] * dA + xd * B[c];
            st[c] = v;
            sum += v * C[c];
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        if (p == 0) yrawb[(size_t)t * (n_head * head_dim) + i] = sum + x * Dh;
    }
    for (int c = 0; c < SB; ++c) row[p * SB + c] = st[c];
}

// d_state = 128 fast path: 8 threads per (head, dim) row, each owns 16 state entries in registers (the generic
// kernel above keeps st[] in local memory because SB is a runtime value), 512 threads per block so that the 64
// heads of the 8192-token prefill fit one wave on the 38 SMs instead of two.
__global__ void k_mamba_scan_b_128(const float* projb, const float* xbcb, const float* dt_b, const float* A, const float* D,
                                   float* ss, float* yrawb, int n_tok, int n_head, int head_dim, int n_group,
                                   int dt_off, int b_base, int c_base, int d_in_proj, int conv_dim) {
    constexpr int SB = 16, PP = 8;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int d = tid >> 3, p = tid & 7;
    if (d >= head_dim) return;
    const int grp = h / (n_head / n_group);
    const int i = h * head_dim + d;
    float* row = ss + (size_t)i * 128;
    float st[SB];
#pragma unroll
    for (int c = 0; c < SB; ++c) st[c] = row[p * SB + c];
    const float Ah = A[h], Dh = D[h];
    for (int t = 0; t < n_tok; ++t) {
        const float* proj = projb + (size_t)t * d_in_proj;
        const float* xbc = xbcb + (size_t)t * conv_dim;
        // dt_sp (log1pf = ~50 instructions) belongs to the head, not to the lane: one lane per 8-group computes
        // it and broadcasts it; the other 7 lanes only get the shuffle
        float dt_sp = 0.0f;
        if (p == 0) {
            const float dt = proj[dt_off + h] + dt_b[h];
            dt_sp = dt > 20.0f ? dt : log1pf(__expf(dt));
        }
        dt_sp = __shfl_sync(0xffffffffu, dt_sp, (tid & 31) & ~7);
        const float dA = __expf(dt_sp * Ah);
        const float* B = xbc + b_base + grp * 128 + p * SB;
        const float* C = xbc + c_base + grp * 128 + p * SB;
        const float x = xbc[i];
        const float xd = x * dt_sp;
        // the partial sums keep the generic kernel's association: this thread holds what used to be lanes 2p and
        // 2p+1 (8 entries each); summing them as lo+hi and reducing 8 lanes with xor 1,2,4 reproduces the old
        // 16-lane xor 1,2,4,8 tree bit for bit
        float lo = 0.0f, hi = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float v = st[c] * dA + xd * B[c];
            st[c] = v;
            lo += v * C[c];
        }
#pragma unroll
        for (int c = 8; c < 16; ++c) {
            const float v = st[c] * dA + xd * B[c];
            st[c] = v;
            hi += v * C[c];
        }
        float sum = lo + hi;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        if (p == 0) yrawb[(size_t)t * (n_head * head_dim) + i] = sum + x * Dh;
    }
#pragma unroll
    for (int c = 0; c < SB; ++c) row[p * SB + c] = st[c];
}

__global__ void k_mamba_norm_b(const float* projb, const float* yrawb, const float* nw, float* outb, int n_tok,
                               int d_inner, int gs, float eps, int d_in_proj) {
    const int grp = blockIdx.x;
    const int row = blockIdx.y;
    const int j = threadIdx.x;
    const int i = grp * gs + j;
    const float v = d_silu(projb[(size_t)row * d_in_proj + i]) * yrawb[(size_t)row * d_inner + i];
    __shared__ float red[1024];
    red[j] = v * v;
    __syncthreads();
    for (int off = (gs >> 1); off > 0; off >>= 1) {
        if (j < off) red[j] += red[j + off];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)gs + eps);
    outb[(size_t)row * d_inner + i] = v * inv * nw[i];
}

__global__ void k_mamba_norm(const float* proj, const float* yraw, const float* nw, float* out, int gs, float eps) {
    const int grp = blockIdx.x;
    const int j = threadIdx.x;
    const int i = grp * gs + j;
    const float v = d_silu(proj[i]) * yraw[i];
    __shared__ float red[1024];
    red[j] = v * v;
    __syncthreads();
    for (int off = (gs >> 1); off > 0; off >>= 1) {
        if (j < off) red[j] += red[j + off];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)gs + eps);
    out[i] = v * inv * nw[i];
}


}  // namespace
}  // namespace strata::nemotron
