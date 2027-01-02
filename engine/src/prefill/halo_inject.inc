// Included by gemm.cu inside strata::prefill, HIP q4_lite + STRATA_HALO_Q4_BUILD only.
// Qwen4 HC inject is Y[T,4] = X[T,8192] @ W[4,8192]^T. rocBLAS 5.5.0.cd957402
// on gfx1151 selects MT128x32x16 GSU3 plus PostGSU3. Only four of those 128
// output columns are useful. Keep its three ordered dot products per output.
namespace {
using InjectVec = uint32_t __attribute__((ext_vector_type(4), may_alias));

__device__ __forceinline__ void inject16(const uint16_t* x, const uint16_t* w, float (&v)[4]) {
#pragma unroll
    for (int j = 0; j < 16; j += 8) {
        const auto xx = *reinterpret_cast<const InjectVec*>(x + j);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const auto ww = *reinterpret_cast<const InjectVec*>(w + c * 8192 + j);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                v[c] = __fmaf_rn(__uint_as_float(xx[b] << 16), __uint_as_float(ww[b] << 16), v[c]);
                v[c] = __fmaf_rn(__uint_as_float(xx[b] & 0xffff0000u), __uint_as_float(ww[b] & 0xffff0000u), v[c]);
            }
        }
    }
}

__global__ void halo_inject_gsu3(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                  float* __restrict__ y, int t, int ld) {
    // Three neighbours per token. Each thread reuses X across all four columns.
    __shared__ float part[2][32][4];
    const int row = threadIdx.x / 3, z = threadIdx.x % 3, token = blockIdx.x * 32 + row;
    // Tail threads must reach the barrier. Reuse a legal row and suppress its extra stores.
    const uint16_t* xr = x + min(token, t - 1) * ld;
    float v[4] = {};
    // 512 tiles = 170 full rounds plus one extra tile each for splits 0 and 1.
#pragma unroll 1
    for (int k = z * 16; k < 8160; k += 48) inject16(xr + k, w + k, v);
    if (z < 2) {
        const int k = 8160 + z * 16;
        inject16(xr + k, w + k, v);
#pragma unroll
        for (int c = 0; c < 4; ++c) part[z][row][c] = v[c];
    }
    __syncthreads();
    if (z == 2 && token < t) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
            y[token * 4 + c] = __fadd_rn(__fadd_rn(part[0][row][c], part[1][row][c]), v[c]);
    }
}
}  // namespace

int Gemm::halo_inject_mode() {
    static const int mode = [] {
        const char* e = std::getenv("STRATA_HALO_Q4_INJECT_EXACT");
        if (!e || (std::strcmp(e, "1") && std::strcmp(e, "2")) || !core::halo_q4_active()) return 0;
#if defined(STRATA_ROCBLAS_AVAILABLE)
#if defined(STRATA_HIP_GFX1150)
        // A build that includes Strix Point lets gfx1150 pass halo_q4_active().
        // This cached mode applies to every device. Only gfx1151 was measured.
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count < 1) { (void) hipGetLastError(); return 0; }
        for (int d = 0; d < count; ++d) {
            hipDeviceProp_t p{};
            if (hipGetDeviceProperties(&p, d) != hipSuccess) { (void) hipGetLastError(); return 0; }
            if (!strata::kernels::gfx_arch_is_gfx1151(p.gcnArchName)) return 0;
        }
#endif
        char version[128] = {};
        if (rocblas_get_version_string(version, sizeof version) == rocblas_status_success &&
            std::strcmp(version, "5.5.0.cd957402") == 0) return e[0] - '0';
#endif
        std::fprintf(stderr, "strata: HC inject GSU3 unavailable for this rocBLAS build, keeping the library\n");
        return 0;
    }();
    return mode;
}

Gemm::Inject Gemm::halo_inject(const uint16_t* x, int64_t ld, const uint16_t* w, float* y, float* ref,
                               int64_t t, std::string& err) {
    const int mode = halo_inject_mode();
    if (!mode || inject_shape_ < 0 || f16_io_ || !x || !w || !y || !ref || ref == y ||
        t < 1 || t > 4096 || (ld != 8256 && ld != 8192) || ((uintptr_t(x) | uintptr_t(w)) & 15u))
        return Inject::skip;
    const int key = int(2 * t + (ld == 8256));
    const bool check = mode == 2 || inject_shape_ != key;
    auto stream = static_cast<hipStream_t>(stream_);
    if (check) {
        // Leave other BLAS selections alone. Capture cannot synchronize with the host.
        hipStreamCaptureStatus capture{};
        if (const auto rc = hipStreamIsCapturing(stream, &capture); rc != hipSuccess) {
            err = std::string("prefill: HIP capture query for HC injection: ") + hipGetErrorString(rc);
            return Inject::error;
        }
        if (capture != hipStreamCaptureStatusNone) return Inject::skip;
        const char* wmma = std::getenv("STRATA_WMMA_GEMM");
        if (ld == 8192 && wmma && *wmma && *wmma != '0') return Inject::skip;
#if defined(STRATA_HIPBLASLT_AVAILABLE)
        if (hipblaslt_solution_for(hipblaslt_state_, hipblaslt::InputType::bf16, t, 4, 8192, 4, 0.0f) >= 0)
            return Inject::skip;
#endif
    }
    halo_inject_gsu3<<<(int(t) + 31) / 32, 96, 0, stream>>>(x, w, y, int(t), int(ld));
    if (const auto rc = hipGetLastError(); rc != hipSuccess) {
        err = std::string("prefill: HIP launch for HC injection: ") + hipGetErrorString(rc);
        return Inject::error;
    }
    if (check) {
        // Compare the actual inputs on a shape change (or every call in mode 2).
        // On any bit difference, disable this path and let the caller overwrite y.
        bf16(x, w, ref, t, 4, 8192, 4, 0.0f, ld);
        const size_t count = size_t(t) * 4;
        std::vector<float> got(count), want(count);
        const auto copy_y = hipMemcpyAsync(got.data(), y, count * sizeof(float), hipMemcpyDeviceToHost, stream);
        const auto copy_ref = hipMemcpyAsync(want.data(), ref, count * sizeof(float), hipMemcpyDeviceToHost, stream);
        const auto sync = hipStreamSynchronize(stream);
        const auto rc = copy_y != hipSuccess ? copy_y : copy_ref != hipSuccess ? copy_ref : sync;
        if (rc != hipSuccess) {
            err = std::string("prefill: HIP check for HC injection: ") + hipGetErrorString(rc);
            return Inject::error;
        }
        size_t diff = 0;
        for (size_t i = 0; i < count; ++i) diff += std::memcmp(&got[i], &want[i], sizeof(float)) != 0;
        std::fprintf(stderr, "strata halo_inject_check T=%d ld=%d mode=%d differing_values=%zu/%zu%s\n",
                     int(t), int(ld), mode, diff, count, diff ? " DISABLED, using the library" : "");
        inject_shape_ = diff ? -1 : key;
        if (diff) return Inject::skip;
    }
    return Inject::ready;
}
