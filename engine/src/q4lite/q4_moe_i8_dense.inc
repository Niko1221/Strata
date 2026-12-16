// src/q4lite/q4_moe_i8_dense.inc - the dense (trunk projection) launchers of the int8 tensor-core GEMM (see q4_moe_i8_dev.inc).  Included by q4_moe.cu inside the anonymous namespace of the dense
// GEMM host code, after k_sum_z.  CUDA only.
template <int C, int NS, int TN>
void dense8_run(const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const size_t smem = tc8_smem_bytes<C>(NS, TN);
    auto kern = k_tc8_dense<C, NS, TN, Q4I8_NST, 0>;
    if constexpr (C == 1 || C == 7) {
        if (lut_mode() != 0) kern = k_tc8_dense<C, NS, TN, Q4I8_NST, 1>;
    }
#if !defined(STRATA_USE_HIP)
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
#endif
    const dim3 grid((rows + kTcM - 1) / kTcM, (N + TN - 1) / TN, nz);
    kern<<<grid, 128, smem, s>>>(W, rows, K, N, reinterpret_cast<const int8_t*>(g.xh), reinterpret_cast<const int8_t*>(g.xl), g.xs, out, out_stride, zstride, e8p_dev());
}
template <int C, int NS>
void dense8_tn(int tn, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (tn == 64) dense8_run<C, NS, 64>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else if (tn == 32) dense8_run<C, NS, 32>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else dense8_run<C, NS, 16>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
}
template <int C>
void dense8_ns(int ns, int tn, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (ns >= 2) dense8_tn<C, 2>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else dense8_tn<C, 1>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s);
}

#if !defined(STRATA_USE_HIP)
template <int NS, int TN>
void dense8_run_p(const int8_t* qp, const float* ep, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const size_t main_sm = kTcM * kI8Ld + static_cast<size_t>(NS) * TN * kI8Ld + TN * 4;
    const size_t cb_sm = static_cast<size_t>(TN) * kTcCl * 4;
    const size_t smem = main_sm > cb_sm ? main_sm : cb_sm;
    auto kern = k_tc8_dense_p<NS, TN>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    const dim3 grid((rows + kTcM - 1) / kTcM, (N + TN - 1) / TN, nz);
    kern<<<grid, 128, smem, s>>>(qp, ep, rows, K, N, reinterpret_cast<const int8_t*>(g.xh), reinterpret_cast<const int8_t*>(g.xl), g.xs, out, out_stride, zstride);
}
inline void dense8_ns_p(int ns, int tn, const int8_t* qp, const float* ep, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (ns >= 2) {
        if (tn == 64) dense8_run_p<2, 64>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
        else if (tn == 32) dense8_run_p<2, 32>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
        else dense8_run_p<2, 16>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
    } else {
        if (tn == 64) dense8_run_p<1, 64>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
        else if (tn == 32) dense8_run_p<1, 32>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
        else dense8_run_p<1, 16>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
    }
}
#endif
