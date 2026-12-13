// src/kernels/cuda/i8_dense.cuh - a dense prompt GEMM on the OWN-I8 down kernel (native_dense_i8, Gemm::native's int8 path).
// Included once by iq_kernels.cu right after native_expert_i8 (inside namespace strata::kernels, so the anonymous-namespace
// i8_* kernels of i8_expert.cuh are visible).  A dense matrix W[N][K] is one "expert" whose down rows are W and whose entries
// are the T prompt rows: Y[t][n] = sum_k W[n][k] X[t][k], X quantized to the kernel's int8 blocks ({float d; int8 q[32]}).
// The arithmetic is the expert path's (int8 dp4a, FP32 scales), so the result differs from the f16 rocBLAS path by quantization
// of X, the same as MMQ's.  Off unless an engine asks for it: strata-q36 calls native_dense_i8_engine_default() at start, and then it is on
// where the int8 expert kernels are on by default (native_expert_i8_by_default: gfx1030-1032 in a build without MMQ).  STRATA_PF_DENSE_I8=1 / =0
// turns it on / off in any engine.
namespace {
__global__ void i8d_quantize_f16_kernel(const uint16_t* __restrict__ x, block_q8_1* __restrict__ y, long long n) {   // i8_quantize_kernel from FP16
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = __half2float(__ushort_as_half(x[i]));
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d_inv = 127.0f / amax;
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = i8_code(xi, d_inv, amax);
    if (iqs == 0) i8_put_scale(&y[ib], amax, d_inv);
}
// the one-group header: grp_ptr[0] = W, grp_start = {0, T}, n_groups = 1, ent_dst = 0..T-1
__global__ void i8d_header_kernel(unsigned long long* gp, int32_t* gs, int32_t* ng, int32_t* dst, unsigned long long w, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) { gp[0] = w; gs[0] = 0; gs[1] = T; ng[0] = 1; }
    if (i < T) dst[i] = i;
}
std::atomic<bool> g_dense_i8_engine{false};
}  // namespace

void native_dense_i8_engine_default() noexcept { g_dense_i8_engine.store(true, std::memory_order_relaxed); }

bool native_dense_i8(int type, const uint16_t* X, const void* W, float* Y, int64_t T, int64_t N, int64_t K, void* stream) {
    static const int env = [] {
        const char* e = std::getenv("STRATA_PF_DENSE_I8");
        return e != nullptr && e[0] != '\0' ? (e[0] == '1' ? 1 : 0) : -1;
    }();
    const bool on = env >= 0 ? env == 1 : g_dense_i8_engine.load(std::memory_order_relaxed) && native_expert_i8_by_default();
    if (!on || T < 64) return false;   // below 64 rows (decode-sized calls) the f16 path is kept; the threshold is not tuned
    if (!i8_d_type(type) || type == 20 || type == 42) return false;   // block formats whose row size iq_row_bytes knows for a dense K
    if (N % 64 != 0 || K % 256 != 0 || K > 16384) return false;
    NativeExpertLayout L = native_expert_layout(type, type, N, K);   // d_row = a row of K values of `type`
    L.gu_type = 23;   // unused by the down kernel; a valid gate/up type keeps the smem sizing sane
    L.up_off = 0;
    L.down_off = 0;
    L.bytes = (size_t) N * L.d_row;
    if (L.bytes >= ((size_t) 1 << 32)) return false;
    const int tm = (N % 128 == 0 && strata::core::rdna23_active() && i8_smem_bytes(23, type, 8) <= i8_smem_limit()) ? 8 : 4;
    if (i8_smem_bytes(23, type, tm == 8 ? 8 : 4) > i8_smem_limit()) return false;
    const int bm = tm == 8 ? 128 : 16 * tm;

    // one process-wide buffer that only grows: one prompt stream on one device (a multi-GPU caller would need one per device)
    constexpr int64_t kRows = 2048;
    static void* buf = nullptr;
    static size_t cap = 0;
    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    const int64_t R = T < kRows ? T : kRows;
    const size_t xq_b = up((size_t) R * (size_t) (K / 32) * sizeof(block_q8_1));
    const size_t need = xq_b + up(8) + up(8) + up(4) + up((size_t) R * 4) + up((size_t) (R / bm + 2) * 4);
    if (need > cap) {
        if (buf) { cudaStreamSynchronize((cudaStream_t) stream); cudaFree(buf); }
        buf = nullptr; cap = 0;
        if (cudaMalloc(&buf, need) != cudaSuccess) { cudaGetLastError(); return false; }
        cap = need;
        std::fprintf(stderr, "native_dense_i8: int8 dense prompt GEMM, scratch %.1f MiB (STRATA_PF_DENSE_I8=0 turns it off)\n", need / 1048576.0);
    }
    uint8_t* p = (uint8_t*) buf;
    block_q8_1* xq = (block_q8_1*) p;               p += xq_b;
    unsigned long long* gp = (unsigned long long*) p; p += up(8);
    int32_t* gs = (int32_t*) p;                     p += up(8);
    int32_t* ng = (int32_t*) p;                     p += up(4);
    int32_t* dst = (int32_t*) p;                    p += up((size_t) R * 4);
    int32_t* tile_off = (int32_t*) p;
    cudaStream_t s = (cudaStream_t) stream;
    for (int64_t r0 = 0; r0 < T; r0 += R) {
        const int64_t rows = T - r0 < R ? T - r0 : R;
        const long long n = (long long) rows * K;
        i8d_quantize_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(X + r0 * K, xq, n);
        i8d_header_kernel<<<(unsigned) ((rows + 255) / 256), 256, 0, s>>>(gp, gs, ng, dst, (unsigned long long) (uintptr_t) W, (int) rows);
        i8_tiles_kernel<<<1, 256, 0, s>>>(gs, ng, bm, tile_off);
        I8Args a{gp, gs, ng, tile_off, dst, dst, nullptr, xq, Y + r0 * N, L, rows / bm + 1, 0, false, false};
        switch (type) {
            case 6: i8_launch<6, false>(tm, a, s); break;
            case 7: i8_launch<7, false>(tm, a, s); break;
            case 8: i8_launch<8, false>(tm, a, s); break;
            case 12: i8_launch<12, false>(tm, a, s); break;
            case 13: i8_launch<13, false>(tm, a, s); break;
            case 14: i8_launch<14, false>(tm, a, s); break;
            default: i8_launch<23, false>(tm, a, s); break;
        }
        check("native_dense_i8");
    }
    return true;
}
