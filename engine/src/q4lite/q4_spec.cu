// src/q4lite/q4_spec.cu - see q4_spec.hpp.  Plain float32 / int32 kernels, no tensor cores, no PTX.
#include "q4_spec.hpp"

namespace strata::q4lite::gpu {

namespace {
__global__ void accept_kernel(const int* __restrict__ am, const int* __restrict__ ids, int N, int* __restrict__ keep) {
    if (threadIdx.x != 0) return;
    int k = 1;
    while (k < N && am[k - 1] == ids[k]) ++k;
    *keep = k;
}
__device__ __forceinline__ float siluf2(float x) { return x / (1.0f + expf(-x)); }

// grid (ceil(ch/256), N): element (t, ch); identical to ple_conv_kernel of q4_glue.cu
__global__ void ple_conv_only_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w, const float* __restrict__ hist,
                                     int N, int ch, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = t - (K - 1 - j) * dil;
        const float x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf2(acc);
}
__global__ void ple_hist_keep_kernel(const float* __restrict__ gvn, const float* __restrict__ hist, float* __restrict__ out, const int* __restrict__ keep, int ch, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch * H) return;
    const int c = i / H, k = i % H;
    const int p = *keep + k - H;
    out[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
}
__global__ void ple_conv_only_tree_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w,
                                          const float* __restrict__ hist, const int* __restrict__ d_parent, int N, int ch, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch || t >= N) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int steps = (K - 1 - j) * dil;
        int cur = t;
        int d = 0;
        while (d < steps && cur >= 0) {
            cur = d_parent[cur];
            ++d;
        }
        float x;
        if (cur >= 0) {
            x = gvn[static_cast<size_t>(cur) * ch + c];
        } else {
            const int neg = -(steps - d + 1);
            x = (H + neg >= 0) ? hist[static_cast<size_t>(c) * H + (H + neg)] : 0.0f;
        }
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf2(acc);
}
__global__ void ple_hist_keep_tree_kernel(const float* __restrict__ gvn, const float* __restrict__ hist, float* __restrict__ out,
                                          const int* __restrict__ d_win_slots, const int* __restrict__ keep, int ch, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch * H) return;
    const int c = i / H, k = i % H;
    const int p = *keep + k - H;
    out[i] = p >= 0 ? gvn[static_cast<size_t>(d_win_slots[p]) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
}
__global__ void df2_capture_tap_kernel(const float* __restrict__ x, float* __restrict__ taps_out, int N, int D, int n_taps, int tap_slot) {
    const int row = blockIdx.y;
    if (row >= N) return;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int d4 = D >> 2;
    if (i4 >= d4) return;
    const float4 v = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * D)[i4];
    float4* dst = reinterpret_cast<float4*>(taps_out + (static_cast<size_t>(row) * n_taps + tap_slot) * D);
    dst[i4] = v;
}
__global__ void refresh_ids_kernel(const int* __restrict__ win, const int* __restrict__ am, const int* __restrict__ keep, int n, int* __restrict__ out) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int k = *keep;
    out[i] = i < k - 1 ? win[i + 1] : (i == k - 1 ? am[k - 1] : 0);
}
__global__ void select_row_kernel(const float* __restrict__ R, const int* __restrict__ keep, int n, int HD, float* __restrict__ out) {
    const int row = keep ? *keep - 1 : n - 1;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < HD; i += gridDim.x * blockDim.x) out[i] = R[static_cast<size_t>(row) * HD + i];
}
__global__ void scalar_sum_kernel(int* dst, const int* a, const int* b, int add) {
    if (threadIdx.x == 0) *dst = *a + (b ? *b : 0) + add;
}
__global__ void pack_report_kernel(const int* keep, const int* am, const int* dr, const float* conf, int* report) {
    const int i = threadIdx.x;
    if (i == 0) report[0] = *keep;
    if (i < 16) report[1 + i] = am[i];
    if (i < 8) report[17 + i] = dr[i];
    if (i < 8) report[25 + i] = __float_as_int(conf[i]);
}
// out = the largest softmax probability of one logits row of n values (the draft head's confidence in its argmax); one block of 1024 threads
__global__ void top1_prob_kernel(const float* __restrict__ lg, int n, float* __restrict__ out) {
    __shared__ float sh[32];
    float mx = -3.0e38f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, lg[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : -3.0e38f;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) sh[0] = v;
    }
    __syncthreads();
    mx = sh[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf(lg[i] - mx);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) t += sh[w];
        *out = 1.0f / t;
    }
}
// the drafter's tail refresh: of the `*keep` kept rows of an N-row window only the last T are fed to the drafter (--mtp-tail).  grid (ceil(HD / 256), T).
// s = max(0, keep - T); row i of the tail is window row s + i (clamped for the padding rows past keep); ids as build_refresh_ids; aux[0] = p0 + s, aux[1] = keep - s
__global__ void tail_prep_kernel(const int* __restrict__ win, const int* __restrict__ am, const int* __restrict__ keep, const float* __restrict__ R, int N, int T, int HD,
                                 const int* __restrict__ p0, int* __restrict__ ids_out, float* __restrict__ R_out, int* __restrict__ aux) {
    const int k = *keep;
    const int s = k > T ? k - T : 0;
    const int i = blockIdx.y;
    const int r = s + i < N - 1 ? s + i : N - 1;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < HD; c += gridDim.x * blockDim.x) R_out[static_cast<size_t>(i) * HD + c] = R[static_cast<size_t>(r) * HD + c];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int rr = s + i;
        ids_out[i] = rr < k - 1 ? win[rr + 1] : (rr == k - 1 ? am[k - 1] : 0);
        if (i == 0) { aux[0] = *p0 + s; aux[1] = k - s; }
    }
}
}  // namespace

void tail_prep(const int* win, const int* am, const int* keep, const float* R, int N, int T, int HD, const int* p0, int* ids_out, float* R_out, int* aux, cudaStream_t s) {
    tail_prep_kernel<<<dim3((HD + 255) / 256, T), 256, 0, s>>>(win, am, keep, R, N, T, HD, p0, ids_out, R_out, aux);
}

void spec_accept(const int* am, const int* ids, int N, int* keep, cudaStream_t s) { accept_kernel<<<1, 32, 0, s>>>(am, ids, N, keep); }
void ple_conv_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, int N, int ch, int K, int dil, cudaStream_t s) {
    ple_conv_only_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, N, ch, K, dil);
}
void ple_hist_commit(const float* gvn, float* hist, float* scratch, const int* keep, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    ple_hist_keep_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, keep, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}
void ple_conv_only_tree(float* h, const float* gv, const float* gvn, const float* w, const float* hist, const int* d_parent, int N, int ch, int K, int dil, cudaStream_t s) {
    ple_conv_only_tree_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, d_parent, N, ch, K, dil);
}
void ple_hist_commit_tree(const float* gvn, float* hist, float* scratch, const int* d_win_slots, const int* keep, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    ple_hist_keep_tree_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, d_win_slots, keep, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}
void df2_capture_tap(const float* x, float* taps_out, int N, int D, int n_taps, int tap_slot, cudaStream_t s) {
    const int d4 = D >> 2;
    df2_capture_tap_kernel<<<dim3((d4 + 255) / 256, N), 256, 0, s>>>(x, taps_out, N, D, n_taps, tap_slot);
}
void build_refresh_ids(const int* win, const int* am, const int* keep, int n, int* out, cudaStream_t s) { refresh_ids_kernel<<<1, 32, 0, s>>>(win, am, keep, n, out); }
void select_row(const float* R, const int* keep, int n, int HD, float* out, cudaStream_t s) { select_row_kernel<<<(HD + 255) / 256, 256, 0, s>>>(R, keep, n, HD, out); }
void scalar_sum(int* dst, const int* a, const int* b, int add, cudaStream_t s) { scalar_sum_kernel<<<1, 32, 0, s>>>(dst, a, b, add); }
void pack_report(const int* keep, const int* am, const int* dr, const float* conf, int* report, cudaStream_t s) { pack_report_kernel<<<1, 32, 0, s>>>(keep, am, dr, conf, report); }
void top1_prob(const float* lg, int n, float* out, cudaStream_t s) { top1_prob_kernel<<<1, 1024, 0, s>>>(lg, n, out); }

}  // namespace strata::q4lite::gpu
