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
__global__ void pack_report_kernel(const int* keep, const int* am, const int* dr, int* report) {
    const int i = threadIdx.x;
    if (i == 0) report[0] = *keep;
    if (i < 4) report[1 + i] = am[i];
    if (i < 3) report[5 + i] = dr[i];
}
}  // namespace

void spec_accept(const int* am, const int* ids, int N, int* keep, cudaStream_t s) { accept_kernel<<<1, 32, 0, s>>>(am, ids, N, keep); }
void ple_conv_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, int N, int ch, int K, int dil, cudaStream_t s) {
    ple_conv_only_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, N, ch, K, dil);
}
void ple_hist_commit(const float* gvn, float* hist, float* scratch, const int* keep, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    ple_hist_keep_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, keep, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}
void build_refresh_ids(const int* win, const int* am, const int* keep, int n, int* out, cudaStream_t s) { refresh_ids_kernel<<<1, 32, 0, s>>>(win, am, keep, n, out); }
void select_row(const float* R, const int* keep, int n, int HD, float* out, cudaStream_t s) { select_row_kernel<<<(HD + 255) / 256, 256, 0, s>>>(R, keep, n, HD, out); }
void scalar_sum(int* dst, const int* a, const int* b, int add, cudaStream_t s) { scalar_sum_kernel<<<1, 32, 0, s>>>(dst, a, b, add); }
void pack_report(const int* keep, const int* am, const int* dr, int* report, cudaStream_t s) { pack_report_kernel<<<1, 32, 0, s>>>(keep, am, dr, report); }

}  // namespace strata::q4lite::gpu
