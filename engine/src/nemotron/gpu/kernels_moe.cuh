// gpu: MoE kernels (relu^2 -> q8_1 activation, gather, gate, top-k router, accumulation) plus rmsnorm/add
#pragma once

namespace strata::nemotron {
namespace {

__global__ void k_relu_sqr(float* x, int n) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        const float v = x[i];
        x[i] = v > 0.0f ? v * v : 0.0f;
    }
}

// Fused relu(x)^2 -> q8_1 (the same block layout and arithmetic as native_quantize_q8_1_kernel: one warp per
// 32-element block, warp max/sum via xor shfl, q8_1_finite/q8_1_quant/q8_1_ds; n must be a multiple of 32).
struct NemQ81 {
    __half2 ds;
    int8_t qs[32];
};
__device__ __forceinline__ float d_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off, 32);
    return x;
}
__device__ __forceinline__ float d_warp_max(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off, 32));
    return x;
}
__launch_bounds__(256, 1)
__global__ void k_relu_sqr_quantize_q8_1(const float* x_, NemQ81* y_, int n) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n) return;
    const float x0 = x_[i];
    const float xi = x0 > 0.0f ? x0 * x0 : 0.0f;
    const float amax = d_warp_max(fabsf(xi));
    const float sum = d_warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    y_[i >> 5].qs[i & 31] = q;
    if ((i & 31) == 0) y_[i >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

// MoE grouping: gather the q8_1 activation columns of the tokens that chose one expert, and scatter the
// weighted expert outputs back into the residual stream.
// One block gathers one 256-byte column window of one grouped row. The row index goes through blockIdx.x
// because gridDim.y caps at 65535: a batch above 10922 rows x used silently fails to launch, and an
// unlaunched gather leaves d_gxq holding the previous layer's columns instead of reporting an error.
__global__ void k_gather_cols(const uint8_t* src, uint8_t* dst, const int* tok, int n_pairs, int colbytes, int blocks_per_row) {
    const int r = blockIdx.x / blocks_per_row;
    if (r >= n_pairs) return;
    const int b = (blockIdx.x - r * blocks_per_row) * blockDim.x + threadIdx.x;
    if (b >= colbytes) return;
    dst[(size_t)r * (size_t)colbytes + b] = src[(size_t)tok[r] * (size_t)colbytes + b];
}

// Add the grouped expert outputs into the residual stream: one thread per (token, column), the token's
// `used` contributions come from the grouped rows listed in `inv` (original pair -> grouped row).
__global__ void k_moe_group_accum(const float* Y, const int* inv, const float* w, float* X, int used, int e) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e) return;
    float acc = 0.0f;
    for (int j = 0; j < used; ++j) {
        const int r = inv[(size_t)row * (size_t)used + (size_t)j];
        acc += w[(size_t)row * (size_t)used + (size_t)j] * Y[(size_t)r * (size_t)e + (size_t)i];
    }
    X[(size_t)row * (size_t)e + (size_t)i] += acc;
}

// Copy the grouped expert outputs back into the original (token, top-k) pair order (kept for the old path).
__global__ void k_group_rows_to_pairs(const float* src, const int* old_pos, float* dst, int n_pairs, int e) {
    const int r = blockIdx.y;
    if (r >= n_pairs) return;
    const int p = old_pos[r];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e) return;
    dst[(size_t)p * (size_t)e + (size_t)i] = src[(size_t)r * (size_t)e + (size_t)i];
}

// ---- whole-layer device path: rmsnorm, F32 gate, top-k router, MoE accumulation
__global__ void k_rmsnorm_rows(const float* X, const float* w, float* Y, int n, float eps) {
    const int row = blockIdx.x;
    const float* x = X + (size_t)row * n;
    float* y = Y + (size_t)row * n;
    __shared__ float red[256];
    const int t = threadIdx.x;
    float ss = 0.0f;
    for (int i = t; i < n; i += blockDim.x) {
        const float v = x[i];
        ss += v * v;
    }
    red[t] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (t < off) red[t] += red[t + off];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)n + eps);
    for (int i = t; i < n; i += blockDim.x) y[i] = x[i] * inv * w[i];
}

__global__ void k_add_dev(float* x, const float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// one block per expert row; threads walk n_in coalesced, then a shared-memory sum
__global__ void k_gate_f32(const float* w, const float* x, float* y, int n_in, int n_out) {
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const float* row = w + (size_t)r * n_in;
    float s = 0.0f;
    for (int j = threadIdx.x; j < n_in; j += blockDim.x) s += row[j] * x[j];
    __shared__ float red[256];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[r] = red[0];
}

// sigmoid gating, selection bias, top-`used` by the biased probabilities, weights = probs[sel] / sum * scale
__global__ void k_moe_topk(const float* logits_all, const float* bias, int* idx_all, float* w_all, int n_exp, int used,
                           float wscale, int wnorm) {
    __shared__ float probs[256];
    __shared__ float sel[256];
    __shared__ float bval[256];
    __shared__ int bidx[256];
    const int r0 = blockIdx.x;
    const float* logits = logits_all + (size_t)r0 * n_exp;
    int* idx_out = idx_all + (size_t)r0 * used;
    float* w_out = w_all + (size_t)r0 * used;
    const int i = threadIdx.x;
    if (i < n_exp) {
        const float l = logits[i];
        const float p = 1.0f / (1.0f + __expf(-l));
        probs[i] = p;
        sel[i] = p + bias[i];
    }
    __syncthreads();
    for (int k = 0; k < used; ++k) {
        float best = -1e30f;
        int bi = 0;
        if (i < n_exp && sel[i] > best) {
            best = sel[i];
            bi = i;
        }
        bval[i] = best;
        bidx[i] = bi;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (i < off && bval[i + off] > bval[i]) {
                bval[i] = bval[i + off];
                bidx[i] = bidx[i + off];
            }
            __syncthreads();
        }
        const int ex = bidx[0];
        if (i == 0) {
            idx_out[k] = ex;
            w_out[k] = probs[ex];
        }
        __syncthreads();
        if (i == ex) sel[i] = -1e30f;
        __syncthreads();
    }
    if (i == 0) {
        float s = 0.0f;
        for (int k = 0; k < used; ++k) s += w_out[k];
        if (wnorm) {
            if (s < 6.103515625e-5f) s = 6.103515625e-5f;
        } else {
            s = 1.0f;
        }
        for (int k = 0; k < used; ++k) w_out[k] = w_out[k] * wscale / s;
    }
}

__global__ void k_moe_accum(const float* rows, const float* w, float* x, int used, int e) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e) return;
    float v = rows[(size_t)used * (size_t)e + i];
    for (int k = 0; k < used; ++k) v += w[k] * rows[(size_t)k * (size_t)e + i];
    x[i] += v;
}

// ---- batched prefill (up to 8 tokens): grid.y = token row
__global__ void k_gate_f32_b(const float* w, const float* X, float* Y, int n_in, int n_out) {
    const int r = blockIdx.x, i = blockIdx.y;
    const float* row = w + (size_t)r * n_in;
    const float* x = X + (size_t)i * n_in;
    float s = 0.0f;
    for (int j = threadIdx.x; j < n_in; j += blockDim.x) s += row[j] * x[j];
    __shared__ float red[256];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) Y[(size_t)i * n_out + r] = red[0];
}

__global__ void k_moe_accum_b(const float* sh, const float* ex, const float* w, float* X, int used, int e) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e) return;
    float v = sh[(size_t)row * e + i];
    for (int k = 0; k < used; ++k) v += w[(size_t)row * used + k] * ex[((size_t)row * used + k) * (size_t)e + i];
    X[(size_t)row * e + i] += v;
}


}  // namespace
}  // namespace strata::nemotron
