// src/q4lite/q4_glue.cu - see q4_glue.hpp
#include "q4_glue.hpp"
#include "ling32_kernels.hpp"

#include <cstdint>

namespace strata::q4lite::gpu {

namespace {
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }

// block-wide sum of v over blockDim.x threads (<= 1024); every thread gets the result
__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    const int w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += sh[i];   // fixed order: deterministic
    return r;
}

// grid (N, hc), block 256: one group of D values per block
__global__ void hc_norm_kernel(const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn) {
    __shared__ float sh[32];
    const size_t base = (static_cast<size_t>(blockIdx.x) * hc + blockIdx.y) * D;
    const size_t wb = static_cast<size_t>(blockIdx.y) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = h[base + d]; ss += v * v; }
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) hn[base + d] = h[base + d] * r * (1.0f + w[wb + d]);
}

__global__ void hc_down_act_kernel(float* __restrict__ t, int total, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) t[i] = siluf_(t[i] * inv_hc);
}

__global__ void hc_mix_kernel(const float* __restrict__ u, const float* __restrict__ hn, int hc, int D, float* __restrict__ x) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t at = (static_cast<size_t>(t) * hc + c) * D + d;
        s += sigmoidf_(u[at]) * hn[at];
    }
    x[static_cast<size_t>(t) * D + d] = s / static_cast<float>(hc);
}

__global__ void hc_inject_kernel(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ raw, int hc, int D) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float yv = y[static_cast<size_t>(t) * D + d];
    for (int c = 0; c < hc; ++c) {
        const float wgt = 2.0f * sigmoidf_(raw[t * hc + c] / static_cast<float>(hc));
        h[(static_cast<size_t>(t) * hc + c) * D + d] += yv * wgt;
    }
}

__global__ void hc_repeat_kernel(const float* __restrict__ x, int hc, int D, float* __restrict__ h) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float v = x[static_cast<size_t>(t) * D + d];
    for (int c = 0; c < hc; ++c) h[(static_cast<size_t>(t) * hc + c) * D + d] = v;
}

// one block per token, E <= 1024 threads (one expert per thread); the top_k rounds pick the max (lowest index on ties)
__global__ void route_topk_kernel(const float* __restrict__ logits, int E, int top_k, int norm_topk, int* __restrict__ idx, float* __restrict__ w) {
    extern __shared__ float sm[];   // [E] probabilities, then 2 x 32 reduction scratch
    float* p = sm;
    float* redv = sm + E;
    int* redi = reinterpret_cast<int*>(sm + E + 32);
    const int t = blockIdx.x, e = threadIdx.x;
    const float v = e < E ? logits[static_cast<size_t>(t) * E + e] : -INFINITY;
    // softmax
    float m = v;
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    if ((e & 31) == 0) redv[e >> 5] = m;
    __syncthreads();
    m = -INFINITY;
    for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i) m = fmaxf(m, redv[i]);
    __syncthreads();
    const float ex = e < E ? expf(v - m) : 0.0f;
    float ssum = ex;
    for (int off = 16; off >= 1; off >>= 1) ssum += __shfl_xor_sync(0xFFFFFFFFu, ssum, off);
    if ((e & 31) == 0) redv[e >> 5] = ssum;
    __syncthreads();
    ssum = 0.0f;
    for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i) ssum += redv[i];
    __syncthreads();
    if (e < E) p[e] = ex / ssum;
    __syncthreads();
    float chosen_sum = 0.0f;
    float outv[16];
    for (int k = 0; k < top_k; ++k) {
        float bv = e < E ? p[e] : -1.0f;
        int bi = e;
        float mv = bv;
        int mi = bi;
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if ((e & 31) == 0) { redv[e >> 5] = mv; redi[e >> 5] = mi; }
        __syncthreads();
        mv = -2.0f; mi = 0x7fffffff;
        for (int i = 0; i < ((blockDim.x + 31) >> 5); ++i)
            if (redv[i] > mv || (redv[i] == mv && redi[i] < mi)) { mv = redv[i]; mi = redi[i]; }
        __syncthreads();
        if (e == 0) { idx[t * top_k + k] = mi; outv[k] = mv; }
        if (e == mi) p[e] = -1.0f;
        chosen_sum += mv;
        __syncthreads();
    }
    if (e == 0)
        for (int k = 0; k < top_k; ++k) w[t * top_k + k] = norm_topk ? outv[k] / chosen_sum : outv[k];
}

__global__ void moe_merge_kernel(const float* __restrict__ ye, const float* __restrict__ w, const float* __restrict__ sh, const float* __restrict__ sg, int top_k, int D, float* __restrict__ y) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) s += w[t * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
    const size_t at = static_cast<size_t>(t) * D + d;
    y[at] = s + sigmoidf_(sg[t]) * sh[at];
}
// grid (hc, N), block 256
__global__ void ple_gate_kernel(const float* __restrict__ key_n, const float* __restrict__ q_n, const float* __restrict__ value, int hc, int D, float* __restrict__ gv) {
    __shared__ float sh[32];
    const int c = blockIdx.x, t = blockIdx.y;
    const size_t base = (static_cast<size_t>(t) * hc + c) * D;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc += key_n[base + d] * q_n[base + d];
    acc = block_sum(acc, sh);
    float gate = acc / sqrtf(static_cast<float>(D));
    const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
    gate = sqrtf(fmaxf(fabsf(gate), 1e-6f)) * sgn;
    const float sg = sigmoidf_(gate);
    for (int d = threadIdx.x; d < D; d += blockDim.x) gv[base + d] = sg * value[static_cast<size_t>(t) * D + d];
}

// grid (ceil(ch/256), N): element (t, ch)
__global__ void ple_conv_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w, const float* __restrict__ hist, int N, int ch, int K,
                                int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = t - (K - 1 - j) * dil;   // position in this batch; < 0 reads the history (index H + src)
        const float x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf_(acc);
}
__global__ void ple_hist_kernel(const float* __restrict__ gvn, const float* __restrict__ hist, float* __restrict__ out, int N, int ch, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch * H) return;
    const int c = i / H, k = i % H;
    const int p = N + k - H;   // position in the concatenated [hist(H), batch(N)] sequence minus H
    out[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
}
}  // namespace

void ple_gate(const float* key_n, const float* q_n, const float* value, int N, int hc, int D, float* gv, cudaStream_t s) { ple_gate_kernel<<<dim3(hc, N), 256, 0, s>>>(key_n, q_n, value, hc, D, gv); }
void ple_conv_add(float* h, const float* gv, const float* gvn, const float* w, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    ple_conv_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, N, ch, K, dil);
    ple_hist_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, N, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void hc_norm(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, cudaStream_t s) { hc_norm_kernel<<<dim3(N, hc), 256, 0, s>>>(h, w, hc, D, eps, hn); }
void hc_down_act(float* t, int N, int rank, int hc, cudaStream_t s) {
    const int total = N * rank;
    hc_down_act_kernel<<<(total + 255) / 256, 256, 0, s>>>(t, total, 1.0f / static_cast<float>(hc));
}
void hc_mix(const float* u, const float* hn, int N, int hc, int D, float* x, cudaStream_t s) { hc_mix_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(u, hn, hc, D, x); }
void hc_inject(float* h, const float* y, const float* raw, int N, int hc, int D, cudaStream_t s) { hc_inject_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(h, y, raw, hc, D); }
void hc_repeat(const float* x, int N, int hc, int D, float* h, cudaStream_t s) { hc_repeat_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(x, hc, D, h); }
void route_topk(const float* logits, int N, int E, int top_k, bool norm_topk, int* idx, float* w, cudaStream_t s) {
    const int thr = ((E + 31) / 32) * 32;
    route_topk_kernel<<<N, thr, (E + 64) * sizeof(float), s>>>(logits, E, top_k, norm_topk ? 1 : 0, idx, w);
}
void moe_merge(const float* ye, const float* w, const float* sh, const float* sg, int N, int top_k, int D, float* y, cudaStream_t s) {
    moe_merge_kernel<<<dim3((D + 255) / 256, N), 256, 0, s>>>(ye, w, sh, sg, top_k, D, y);
}

void ple_hist_advance(const float* gvn, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s) {
    if (N <= 0) return;
    const int H = (K - 1) * dil;
    ple_hist_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, N, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

namespace {
__global__ void rmsnorm_1pw_k(const float* x, const float* w_raw, int D, float eps, float* y) {
    __shared__ float sh[32];
    const size_t base = static_cast<size_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { float v = x[base + d]; ss += v * v; }
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) y[base + d] = x[base + d] * r * (1.0f + w_raw[d]);
}
__global__ void mtp_add_emb_k(float* r_m, const float* e2, int total, int hc, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) r_m[i] += e2[static_cast<size_t>(i / (hc * D)) * D + (i % D)];
}
__global__ void swiglu_f32_k(const float* g, const float* u, int total, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = siluf(g[i]) * u[i];
}
__global__ void argmax_rows_k(const float* logits, int V, int* out_ids) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const float* row = logits + static_cast<size_t>(blockIdx.x) * V;
    float mv = -1e38f;
    int mi = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > mv || (v == mv && i < mi)) { mv = v; mi = i; }
    }
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, mv, off);
        int oi = __shfl_xor_sync(0xffffffffu, mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = mv; si[threadIdx.x >> 5] = mi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        mv = -1e38f; mi = 0x7fffffff;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w)
            if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) { mv = sv[w]; mi = si[w]; }
        out_ids[blockIdx.x] = mi;
    }
}
__global__ void loop_delta_rmsnorm_k(const float* r_exit, const float* r_entry, const float* w_raw, int HD, float eps, float* dn) {
    __shared__ float sh[32];
    const size_t base = static_cast<size_t>(blockIdx.x) * HD;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) { float df = r_exit[base + d] - r_entry[base + d]; ss += df * df; }
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / static_cast<float>(HD) + eps);
    for (int d = threadIdx.x; d < HD; d += blockDim.x) dn[base + d] = (r_exit[base + d] - r_entry[base + d]) * r * (1.0f + w_raw[d]);
}
__global__ void loop_silu_k(float* x, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] = siluf(x[i]);
}
__global__ void loop_gate_add_k(const float* r_entry, const float* upd, const float* gate_w, size_t total, int HD, float* r_mixed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) r_mixed[i] = r_entry[i] + sigmoidf(gate_w[i % HD]) * upd[i];
}
__global__ void loop_scale_add_k(float* y, const float* dy, const float* d_omega, float fixed_scale, size_t total, int D) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) y[i] += dy[i] * (fixed_scale * (d_omega ? d_omega[i / D] : 1.0f));
}
__global__ void bias_gelu_erf_k(float* x, const float* b, size_t total, int D) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) { float v = x[i] + b[i % D]; x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f)); }
}
__global__ void bias_add_k(float* x, const float* b, size_t total, int D) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) x[i] += b[i % D];
}
}  // namespace

void rmsnorm_1pw(const float* x, const float* w_raw, int N, int D, float eps, float* y, cudaStream_t s) { if (N > 0) rmsnorm_1pw_k<<<N, 256, 0, s>>>(x, w_raw, D, eps, y); }
void mtp_add_emb(float* r_m, const float* e2, int N, int hc, int D, cudaStream_t s) { int tot = N * hc * D; if (tot > 0) mtp_add_emb_k<<<(tot + 255) / 256, 256, 0, s>>>(r_m, e2, tot, hc, D); }
void swiglu_f32(const float* g, const float* u, int total, float* out, cudaStream_t s) { if (total > 0) swiglu_f32_k<<<(total + 255) / 256, 256, 0, s>>>(g, u, total, out); }
void argmax_rows(const float* logits, int N, int V, int* out_ids, cudaStream_t s) { if (N > 0) argmax_rows_k<<<N, 256, 0, s>>>(logits, V, out_ids); }
void loop_delta_rmsnorm(const float* r_exit, const float* r_entry, const float* w_raw, int N, int HD, float eps, float* dn, cudaStream_t s) { if (N > 0) loop_delta_rmsnorm_k<<<N, 256, 0, s>>>(r_exit, r_entry, w_raw, HD, eps, dn); }
void loop_silu(float* x, int total, cudaStream_t s) { if (total > 0) loop_silu_k<<<(total + 255) / 256, 256, 0, s>>>(x, total); }
void loop_gate_add(const float* r_entry, const float* upd, const float* gate_w, int N, int HD, float* r_mixed, cudaStream_t s) { size_t tot = (size_t)N * HD; if (tot) loop_gate_add_k<<<(unsigned)((tot + 255) / 256), 256, 0, s>>>(r_entry, upd, gate_w, tot, HD, r_mixed); }
void loop_scale_add(float* y, const float* dy, const float* d_omega, float fixed_scale, int N, int D, cudaStream_t s) { size_t tot = (size_t)N * D; if (tot) loop_scale_add_k<<<(unsigned)((tot + 255) / 256), 256, 0, s>>>(y, dy, d_omega, fixed_scale, tot, D); }
void bias_gelu_erf(float* x, const float* b, int N, int D, cudaStream_t s) { size_t tot = (size_t)N * D; if (tot) bias_gelu_erf_k<<<(unsigned)((tot + 255) / 256), 256, 0, s>>>(x, b, tot, D); }
void bias_add(float* x, const float* b, int N, int D, cudaStream_t s) { size_t tot = (size_t)N * D; if (tot) bias_add_k<<<(unsigned)((tot + 255) / 256), 256, 0, s>>>(x, b, tot, D); }

void hc_norm_rot(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, float* rot_f32, void* out_q8, bool use_q8, cudaStream_t s) {
    hc_norm(h, w, N, hc, D, eps, hn, s);
    if (use_q8) strata::ling32::gpu::quant_q8(hn, static_cast<strata::ling32::gpu::Q8Blk*>(out_q8), N, hc * D, true, s);
    else strata::ling32::gpu::fwht128(hn, rot_f32, N, hc * D, s);
}
void hc_down_act_rot(float* t, int N, int rank, int hc, float* trot_f32, void* out_q8, bool use_q8, cudaStream_t s) {
    hc_down_act(t, N, rank, hc, s);
    if (use_q8) strata::ling32::gpu::quant_q8(t, static_cast<strata::ling32::gpu::Q8Blk*>(out_q8), N, rank, true, s);
    else strata::ling32::gpu::fwht128(t, trot_f32, N, rank, s);
}
void hc_mix_rot(const float* u, const float* hn, int N, int hc, int D, float* x, float* xr_f32, void* out_q8, bool use_q8, cudaStream_t s) {
    hc_mix(u, hn, N, hc, D, x, s);
    if (use_q8) strata::ling32::gpu::quant_q8(x, static_cast<strata::ling32::gpu::Q8Blk*>(out_q8), N, D, true, s);
    else strata::ling32::gpu::fwht128(x, xr_f32, N, D, s);
}
void gemv2_f32(const float* W1, int rows1, float* out1, const float* W2, int rows2, float* out2, int K, const float* x, int N, cudaStream_t s) {
    strata::ling32::gpu::gemv_f32(W1, rows1, K, x, N, out1, s);
    strata::ling32::gpu::gemv_f32(W2, rows2, K, x, N, out2, s);
}
namespace {
__global__ void gemv_bf16_k(const uint16_t* W, int rows, int K, const float* x, int N, float* out) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= rows || t >= N) return;
    float acc = 0.0f;
    const uint16_t* wr = W + (size_t)row * K;
    const float* xr = x + (size_t)t * K;
    for (int i = lane; i < K; i += 32) acc += __uint_as_float((unsigned)wr[i] << 16) * xr[i];
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) out[(size_t)t * rows + row] = acc;
}
}
void gemv_bf16(const uint16_t* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    if (N > 0 && rows > 0) gemv_bf16_k<<<dim3((rows + 3) / 4, N), 128, 0, s>>>(W, rows, K, x, N, out);
}
bool vision_gpu_upload(const strata::ling32::VisionWeights&, const std::vector<float>&, const std::vector<float>&, const std::vector<float>&, const std::vector<float>&, int, Q4VisionGpuArena&, std::string& err) { err = "stub"; return false; }
void vision_gpu_free(Q4VisionGpuArena&, int) {}
bool vision_gpu_encode(const strata::ling32::VisionCfg&, const Q4VisionGpuArena&, const strata::ling32::PreparedImage&, int, std::vector<float>&, std::string& err) { err = "stub"; return false; }

}  // namespace strata::q4lite::gpu
