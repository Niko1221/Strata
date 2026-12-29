// Cleanroom direct native BF16 (`CUDA_R_16BF`) and direct Q8_0 W8A8 (`CUBLAS_COMPUTE_32I`) dense prefill GEMM.
//
// Strictly enforces per-architecture safety guardrails (16A):
//   - Direct BF16 Tensor Core (`CUDA_R_16BF`): `sm_80+` only (`cc >= 80`).
//   - W8A8 INT8 Tensor Core (`CUBLAS_COMPUTE_32I`): strictly OFF on `sm_86` (#10804) and `sm_121` / UMA (GB10)!
//     Enabled ONLY on `sm_80`, `sm_89`, `sm_90`, and discrete `sm_120`.
#include "pgemm/dense_bf16_w8a8.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <vector>

namespace strata::hy4_flash::pgemm {
namespace {

__host__ __device__ __forceinline__ bool p_aligned16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline std::size_t align256(std::size_t n) noexcept {
    return (n + 255u) & ~std::size_t(255u);
}

void query_device_arch(int device, int& cc_out, bool& integrated_out) noexcept {
    cc_out = 0;
    integrated_out = false;
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    int major = 0, minor = 0, integ = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess) {
        cc_out = major * 10 + minor;
    } else {
        (void) cudaGetLastError();
    }
    if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, device) == cudaSuccess) {
        integrated_out = (integ != 0);
    } else {
        (void) cudaGetLastError();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Vectorized FP32 -> BF16 conversion (round-to-nearest-even)
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ std::uint16_t f32_to_bf16_rn_bits(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
#else
    std::uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
#endif
}

__global__ void f32_to_bf16_vec_k(const float* __restrict__ src, std::uint16_t* __restrict__ dst,
                                  long long n_elems, bool vec4) {
    if (vec4) {
        const long long n4 = n_elems >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        uint2* d2 = reinterpret_cast<uint2*>(dst);
        for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4;
             i += static_cast<long long>(gridDim.x) * blockDim.x) {
            const float4 f = s4[i];
            const std::uint32_t lo = static_cast<std::uint32_t>(f32_to_bf16_rn_bits(f.x)) |
                                     (static_cast<std::uint32_t>(f32_to_bf16_rn_bits(f.y)) << 16);
            const std::uint32_t hi = static_cast<std::uint32_t>(f32_to_bf16_rn_bits(f.z)) |
                                     (static_cast<std::uint32_t>(f32_to_bf16_rn_bits(f.w)) << 16);
            d2[i] = make_uint2(lo, hi);
        }
    } else {
        for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_elems;
             i += static_cast<long long>(gridDim.x) * blockDim.x) {
            dst[i] = f32_to_bf16_rn_bits(src[i]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Single-Pass Per-Row Symmetric INT8 Quantizers (FP32 / FP16 / Raw Q8_0 Weights)
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned f16x2_is_nonfinite(std::uint32_t u) {
    return (((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u)) ? 1u : 0u;
}

__device__ __forceinline__ float block_reduce_amax(float amax, unsigned bad, unsigned& row_bad_out,
                                                   float (&sm)[8], unsigned (&sm_bad)[8]) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const unsigned wbad = __any_sync(0xffffffffu, bad != 0u) ? 1u : 0u;
    if (lane == 0) {
        sm[warp] = amax;
        sm_bad[warp] = wbad;
    }
    __syncthreads();
    if (warp == 0) {
        amax = (lane < 8) ? sm[lane] : 0.0f;
        const unsigned b = (lane < 8) ? sm_bad[lane] : 0u;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned rbad = __any_sync(0xffffffffu, b != 0u) ? 1u : 0u;
        if (lane == 0) {
            sm[0] = amax;
            sm_bad[0] = rbad;
        }
    }
    __syncthreads();
    row_bad_out = sm_bad[0];
    return sm[0];
}

__global__ void __launch_bounds__(256) quant_f32_to_i8_rows_k(
    const float* __restrict__ src, std::int8_t* __restrict__ dst,
    float* __restrict__ scales, long long rows, long long cols) {
    const long long r = static_cast<long long>(blockIdx.x);
    if (r >= rows) return;
    __shared__ float sm[8];
    __shared__ unsigned sm_bad[8];
    const float* sr = src + r * cols;
    std::int8_t* dr = dst + r * cols;

    const long long cols4 = cols >> 2;
    const float4* sr4 = reinterpret_cast<const float4*>(sr);
    char4* dr4 = reinterpret_cast<char4*>(dr);

    // Fast single-pass register path for cols <= 4096 (compile-time unrolled -> 0 bytes stack frame!).
    if (cols <= 4096 && (cols & 3) == 0 && p_aligned16(sr)) {
        float4 reg[4];
        float amax = 0.0f;
        unsigned bad = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const long long i = static_cast<long long>(threadIdx.x) + static_cast<long long>(k) * 256ll;
            if (i < cols4) {
                const float4 f = sr4[i];
                reg[k] = f;
                bad |= (!isfinite(f.x) || !isfinite(f.y) || !isfinite(f.z) || !isfinite(f.w)) ? 1u : 0u;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            }
        }
        unsigned row_bad = 0u;
        const float row_amax = block_reduce_amax(amax, bad, row_bad, sm, sm_bad);
        const bool nonfinite = (row_bad != 0u);
        const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
        const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) scales[r] = scale;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const long long i = static_cast<long long>(threadIdx.x) + static_cast<long long>(k) * 256ll;
            if (i < cols4) {
                char4 out = make_char4(0, 0, 0, 0);
                if (!nonfinite) {
                    const float4 f = reg[k];
                    out.x = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.x * inv))));
                    out.y = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.y * inv))));
                    out.z = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.z * inv))));
                    out.w = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.w * inv))));
                }
                dr4[i] = out;
            }
        }
        return;
    }

    // General 2-pass path for wide layers (e.g. cols = 12288).
    float amax = 0.0f;
    unsigned bad = 0u;
    for (long long i = threadIdx.x; i < cols4; i += 256) {
        const float4 f = sr4[i];
        bad |= (!isfinite(f.x) || !isfinite(f.y) || !isfinite(f.z) || !isfinite(f.w)) ? 1u : 0u;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
    unsigned row_bad = 0u;
    const float row_amax = block_reduce_amax(amax, bad, row_bad, sm, sm_bad);
    const bool nonfinite = (row_bad != 0u);
    const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
    const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) scales[r] = scale;
    for (long long i = threadIdx.x; i < cols4; i += 256) {
        char4 out = make_char4(0, 0, 0, 0);
        if (!nonfinite) {
            const float4 f = sr4[i];
            out.x = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.x * inv))));
            out.y = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.y * inv))));
            out.z = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.z * inv))));
            out.w = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.w * inv))));
        }
        dr4[i] = out;
    }
}

__global__ void __launch_bounds__(256) quant_f16_to_i8_rows_k(
    const __half* __restrict__ src, std::int8_t* __restrict__ dst,
    float* __restrict__ scales, long long rows, long long cols) {
    const long long r = static_cast<long long>(blockIdx.x);
    if (r >= rows) return;
    __shared__ float sm[8];
    __shared__ unsigned sm_bad[8];
    const __half* sr = src + r * cols;
    std::int8_t* dr = dst + r * cols;

    const long long cols4 = cols >> 2;
    const uint2* sr4 = reinterpret_cast<const uint2*>(sr);
    char4* dr4 = reinterpret_cast<char4*>(dr);

    if (cols <= 4096 && (cols & 3) == 0 && p_aligned16(sr)) {
        float4 reg[4];
        float amax = 0.0f;
        unsigned bad = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const long long i = static_cast<long long>(threadIdx.x) + static_cast<long long>(k) * 256ll;
            if (i < cols4) {
                const uint2 raw = sr4[i];
                bad |= f16x2_is_nonfinite(raw.x) | f16x2_is_nonfinite(raw.y);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                reg[k] = make_float4(f0.x, f0.y, f1.x, f1.y);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            }
        }
        unsigned row_bad = 0u;
        const float row_amax = block_reduce_amax(amax, bad, row_bad, sm, sm_bad);
        const bool nonfinite = (row_bad != 0u);
        const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
        const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) scales[r] = scale;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const long long i = static_cast<long long>(threadIdx.x) + static_cast<long long>(k) * 256ll;
            if (i < cols4) {
                char4 out = make_char4(0, 0, 0, 0);
                if (!nonfinite) {
                    const float4 f = reg[k];
                    out.x = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.x * inv))));
                    out.y = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.y * inv))));
                    out.z = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.z * inv))));
                    out.w = static_cast<signed char>(max(-127, min(127, __float2int_rn(f.w * inv))));
                }
                dr4[i] = out;
            }
        }
        return;
    }

    float amax = 0.0f;
    unsigned bad = 0u;
    for (long long i = threadIdx.x; i < cols4; i += 256) {
        const uint2 raw = sr4[i];
        bad |= f16x2_is_nonfinite(raw.x) | f16x2_is_nonfinite(raw.y);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    unsigned row_bad = 0u;
    const float row_amax = block_reduce_amax(amax, bad, row_bad, sm, sm_bad);
    const bool nonfinite = (row_bad != 0u);
    const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
    const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) scales[r] = scale;
    for (long long i = threadIdx.x; i < cols4; i += 256) {
        char4 out = make_char4(0, 0, 0, 0);
        if (!nonfinite) {
            const uint2 raw = sr4[i];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            out.x = static_cast<signed char>(max(-127, min(127, __float2int_rn(f0.x * inv))));
            out.y = static_cast<signed char>(max(-127, min(127, __float2int_rn(f0.y * inv))));
            out.z = static_cast<signed char>(max(-127, min(127, __float2int_rn(f1.x * inv))));
            out.w = static_cast<signed char>(max(-127, min(127, __float2int_rn(f1.y * inv))));
        }
        dr4[i] = out;
    }
}

/// Direct single-pass raw Q8_0 (34 B/32 elems) -> per-row symmetric INT8 `(dst_i8, dst_scale)`.
/// ZERO FP16 weight materialization! Single DRAM read for all `K <= 4096` (covers 1536, 3072, 4096).
__global__ void __launch_bounds__(256) quant_q8_0_to_row_i8_k(
    const std::uint8_t* __restrict__ w_q8_0, std::int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scale, long long N, long long K) {
    const long long r = static_cast<long long>(blockIdx.x);
    if (r >= N) return;

    __shared__ float sm[8];
    __shared__ unsigned sm_bad[8];
    const long long nb = K >> 5;
    const long long nq = nb << 2;  // 4 quarters of 8 elements per Q8_0 block
    const std::uint8_t* rowp = w_q8_0 + r * nb * 34ll;
    uint2* dr8 = reinterpret_cast<uint2*>(dst_i8 + r * K);

    auto load_quarter = [&](long long q, float (&out8)[8]) -> unsigned {
        const long long blk = q >> 2;
        const int sub = static_cast<int>(q & 3);
        const std::uint8_t* bp = rowp + blk * 34ll;
        const unsigned short dh = static_cast<unsigned short>(bp[0]) | (static_cast<unsigned short>(bp[1]) << 8);
        const float d = __half2float(__ushort_as_half(dh));
        const std::int8_t* qp = reinterpret_cast<const std::int8_t*>(bp + 2 + sub * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) out8[i] = __fmul_rn(d, static_cast<float>(qp[i]));
        return !isfinite(d) ? 1u : 0u;
    };

    auto pack8 = [](const float (&v)[8], float inv, bool nonfinite) -> uint2 {
        if (nonfinite) return make_uint2(0u, 0u);
        char4 c0, c1;
        c0.x = static_cast<signed char>(max(-127, min(127, __float2int_rn(v[0] * inv))));
        c0.y = static_cast<signed char>(max(-127, min(127, __float2int_rn(v[1] * inv))));
        c0.z = static_cast<signed char>(max(-127, min(127, __float2int_rn(v[2] * inv))));
        c0.w = static_cast<signed char>(max(-127, min(127, __float2int_rn(v[3] * inv))));
        c1.x = static_cast<signed char>(max(-127, min(127, __float2int_rn(v[4] * inv))));
        c1.y = static_cast<signed char>(max(-127, min(127, __float2int_rn(v[5] * inv))));
        c1.z = static_cast<signed char>(max(-127, min(127, __float2int_rn(v[6] * inv))));
        c1.w = static_cast<signed char>(max(-127, min(127, __float2int_rn(v[7] * inv))));
        uint2 out;
        out.x = *reinterpret_cast<const std::uint32_t*>(&c0);
        out.y = *reinterpret_cast<const std::uint32_t*>(&c1);
        return out;
    };

    if (K <= 4096) {
        // At most 2 quarters (16 floats) per thread, compile-time unrolled -> 0 bytes stack frame & 1 HBM pass!
        float vals[2][8];
        float amax = 0.0f;
        unsigned bad = 0u;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const long long q = static_cast<long long>(threadIdx.x) + static_cast<long long>(k) * 256ll;
            if (q < nq) {
                bad |= load_quarter(q, vals[k]);
#pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(vals[k][i]));
            }
        }
        unsigned row_bad = 0u;
        const float row_amax = block_reduce_amax(amax, bad, row_bad, sm, sm_bad);
        const bool nonfinite = (row_bad != 0u);
        const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
        const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) dst_scale[r] = scale;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const long long q = static_cast<long long>(threadIdx.x) + static_cast<long long>(k) * 256ll;
            if (q < nq) dr8[q] = pack8(vals[k], inv, nonfinite);
        }
        return;
    }

    // 2-pass L1-cached path for wide dense matrices (e.g. K = 12288).
    float amax = 0.0f;
    unsigned bad = 0u;
    for (long long q = threadIdx.x; q < nq; q += 256) {
        float v[8];
        bad |= load_quarter(q, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    }
    unsigned row_bad = 0u;
    const float row_amax = block_reduce_amax(amax, bad, row_bad, sm, sm_bad);
    const bool nonfinite = (row_bad != 0u);
    const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
    const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) dst_scale[r] = scale;
    for (long long q = threadIdx.x; q < nq; q += 256) {
        float v[8];
        (void) load_quarter(q, v);
        dr8[q] = pack8(v, inv, nonfinite);
    }
}

__global__ void w8a8_rescale_i32_to_f32_k(float* __restrict__ Y,
                                          const float* __restrict__ w_scale,
                                          const float* __restrict__ x_scale,
                                          long long T, long long N, long long ldy) {
    const long long n4 = N >> 2;
    const long long c4 = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float4 ws = reinterpret_cast<const float4*>(w_scale)[c4];
    for (long long t = blockIdx.y; t < T; t += gridDim.y) {
        const float xs = x_scale[t];
        float* row = Y + t * ldy + (c4 << 2);
        const int4 iv = *reinterpret_cast<const int4*>(row);
        float4 fv;
        fv.x = static_cast<float>(iv.x) * ws.x * xs;
        fv.y = static_cast<float>(iv.y) * ws.y * xs;
        fv.z = static_cast<float>(iv.z) * ws.z * xs;
        fv.w = static_cast<float>(iv.w) * ws.w * xs;
        *reinterpret_cast<float4*>(row) = fv;
    }
}

}  // namespace

bool bf16_tc_allowed_on_device(int device) noexcept {
    int cc = 0;
    bool integrated = false;
    query_device_arch(device, cc, integrated);
    return bf16_tc_allowed_for_cc(cc);
}

bool w8a8_dense_allowed_on_device(int device) noexcept {
    int cc = 0;
    bool integrated = false;
    query_device_arch(device, cc, integrated);
    return w8a8_dense_allowed_for_cc(cc, integrated);
}

bool convert_f32_to_bf16(const float* src_f32, std::uint16_t* dst_bf16, std::int64_t n_elems, void* stream) {
    if (src_f32 == nullptr || dst_bf16 == nullptr || stream == nullptr || n_elems <= 0) return false;
    const bool vec4 = ((n_elems & 3) == 0) && p_aligned16(src_f32) &&
                      ((reinterpret_cast<std::uintptr_t>(dst_bf16) & 7u) == 0u);
    const long long work = vec4 ? (n_elems >> 2) : n_elems;
    const unsigned grid = static_cast<unsigned>(std::min<long long>(65535, std::max<long long>(1, (work + 255) / 256)));
    f32_to_bf16_vec_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(src_f32, dst_bf16, n_elems, vec4);
    return cudaGetLastError() == cudaSuccess;
}

bool quantize_f32_rows_i8(const float* src_f32, std::int8_t* dst_i8, float* dst_scale,
                          std::int64_t rows, std::int64_t cols, void* stream) {
    if (src_f32 == nullptr || dst_i8 == nullptr || dst_scale == nullptr || stream == nullptr ||
        rows <= 0 || cols <= 0 || (cols & 3) != 0) {
        return false;
    }
    quant_f32_to_i8_rows_k<<<static_cast<unsigned>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src_f32, dst_i8, dst_scale, rows, cols);
    return cudaGetLastError() == cudaSuccess;
}

bool quantize_f16_rows_i8(const std::uint16_t* src_f16, std::int8_t* dst_i8, float* dst_scale,
                          std::int64_t rows, std::int64_t cols, void* stream) {
    if (src_f16 == nullptr || dst_i8 == nullptr || dst_scale == nullptr || stream == nullptr ||
        rows <= 0 || cols <= 0 || (cols & 3) != 0) {
        return false;
    }
    quant_f16_to_i8_rows_k<<<static_cast<unsigned>(rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(src_f16), dst_i8, dst_scale, rows, cols);
    return cudaGetLastError() == cudaSuccess;
}

bool quantize_q8_0_weights_to_i8(const void* w_q8_0, std::int8_t* dst_i8, float* dst_scale,
                                 std::int64_t N, std::int64_t K, void* stream) {
    if (w_q8_0 == nullptr || dst_i8 == nullptr || dst_scale == nullptr || stream == nullptr ||
        N <= 0 || K <= 0 || (K & 31) != 0) {
        return false;
    }
    quant_q8_0_to_row_i8_k<<<static_cast<unsigned>(N), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const std::uint8_t*>(w_q8_0), dst_i8, dst_scale, N, K);
    return cudaGetLastError() == cudaSuccess;
}

struct DenseBf16W8A8::Impl {
    struct CacheEntry {
        const void* key = nullptr;
        std::int64_t N = 0;
        std::int64_t K = 0;
        std::int8_t* wi8 = nullptr;
        float* wsc = nullptr;
        std::size_t bytes = 0;
    };

    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    std::uint8_t* scratch = nullptr;
    std::size_t scratch_bytes = 0;
    int device = 0;
    int cc = 0;
    bool integrated = false;
    bool bf16_ok = false;
    bool w8a8_ok = false;

    std::size_t cache_budget = 0;
    std::size_t cache_reserve = (3ull << 30);
    std::size_t cache_used = 0;
    std::vector<CacheEntry> cache;

    DenseBf16W8A8Stats stats{};

    void clear_cache() {
        for (const auto& e : cache) {
            if (e.wi8 != nullptr) (void) cudaFree(e.wi8);
        }
        cache.clear();
        cache_used = 0;
    }

    ~Impl() {
        clear_cache();
        if (handle != nullptr) cublasDestroy(handle);
    }

    bool lookup_or_cache_q8_0(const void* w_q8_0, std::int64_t N, std::int64_t K,
                              const std::int8_t*& wi8_out, const float*& wsc_out) {
        wi8_out = nullptr;
        wsc_out = nullptr;
        if (cache_budget == 0 || w_q8_0 == nullptr) return false;
        for (const auto& e : cache) {
            if (e.key == w_q8_0 && e.N == N && e.K == K) {
                wi8_out = e.wi8;
                wsc_out = e.wsc;
                ++stats.w8a8_cache_hits;
                return true;
            }
        }
        const std::size_t wi8_b = align256(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
        const std::size_t wsc_b = align256(static_cast<std::size_t>(N) * sizeof(float));
        const std::size_t total_b = wi8_b + wsc_b;
        if (cache_used + total_b > cache_budget) return false;
        std::size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess || free_vram <= total_b + cache_reserve) {
            (void) cudaGetLastError();
            return false;
        }
        std::int8_t* buf = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&buf), total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        float* sc = reinterpret_cast<float*>(buf + wi8_b);
        if (!quantize_q8_0_weights_to_i8(w_q8_0, buf, sc, N, K, stream)) {
            (void) cudaFree(buf);
            return false;
        }
        cache.push_back({w_q8_0, N, K, buf, sc, total_b});
        cache_used += total_b;
        wi8_out = buf;
        wsc_out = sc;
        return true;
    }

    bool run_imma_prequant(const std::int8_t* x_i8, const float* x_scale,
                           const std::int8_t* w_i8, const float* w_scale,
                           float* y, int T, std::int64_t N, std::int64_t K, std::int64_t ldy) {
        if (ldy <= 0) ldy = N;
        if ((ldy & 3) != 0 || ldy > INT_MAX || N > INT_MAX || K > INT_MAX || T <= 0) return false;
        if (!p_aligned16(x_i8) || !p_aligned16(x_scale) || !p_aligned16(w_i8) || !p_aligned16(w_scale) || !p_aligned16(y)) {
            return false;
        }
        const std::int32_t i1 = 1, i0 = 0;
        cublasStatus_t rc = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(N), T, static_cast<int>(K),
            &i1,
            w_i8, CUDA_R_8I, static_cast<int>(K),
            x_i8, CUDA_R_8I, static_cast<int>(K),
            &i0,
            y, CUDA_R_32I, static_cast<int>(ldy),
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (rc != CUBLAS_STATUS_SUCCESS) {
            rc = cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(N), T, static_cast<int>(K),
                &i1,
                w_i8, CUDA_R_8I, static_cast<int>(K),
                x_i8, CUDA_R_8I, static_cast<int>(K),
                &i0,
                y, CUDA_R_32I, static_cast<int>(ldy),
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        }
        if (rc != CUBLAS_STATUS_SUCCESS) {
            (void) cudaGetLastError();
            return false;
        }
        const long long n4 = N >> 2;
        const dim3 grid(static_cast<unsigned>((n4 + 255) / 256),
                        static_cast<unsigned>(std::min<int>(T, 65535)), 1);
        w8a8_rescale_i32_to_f32_k<<<grid, 256, 0, stream>>>(y, w_scale, x_scale, T, N, ldy);
        if (cudaGetLastError() != cudaSuccess) return false;
        ++stats.w8a8_q8_calls;
        return true;
    }
};

DenseBf16W8A8::DenseBf16W8A8() : p_(new Impl()) {}
DenseBf16W8A8::~DenseBf16W8A8() = default;

bool DenseBf16W8A8::init_external(void* stream, void* scratch, std::size_t scratch_bytes,
                                  void* cublas_workspace, std::size_t cublas_ws_bytes, std::string& err) {
    Impl& s = *p_;
    s.clear_cache();
    if (s.handle != nullptr) {
        cublasDestroy(s.handle);
        s.handle = nullptr;
    }
    if (stream == nullptr) {
        err = "DenseBf16W8A8: non-null stream required";
        return false;
    }
    cublasStatus_t rc = cublasCreate(&s.handle);
    if (rc != CUBLAS_STATUS_SUCCESS) {
        err = "DenseBf16W8A8: cublasCreate failed (" + std::to_string(static_cast<int>(rc)) + ")";
        s.handle = nullptr;
        return false;
    }
    s.stream = static_cast<cudaStream_t>(stream);
    (void) cublasSetStream(s.handle, s.stream);
    if (cublas_workspace != nullptr && cublas_ws_bytes > 0) {
        (void) cublasSetWorkspace(s.handle, cublas_workspace, cublas_ws_bytes);
    }
    s.scratch = static_cast<std::uint8_t*>(scratch);
    s.scratch_bytes = scratch_bytes;

    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) s.device = dev;
    query_device_arch(s.device, s.cc, s.integrated);
    s.bf16_ok = bf16_tc_allowed_for_cc(s.cc);
    s.w8a8_ok = w8a8_dense_allowed_for_cc(s.cc, s.integrated);
    return true;
}

bool DenseBf16W8A8::set_stream(void* stream) {
    Impl& s = *p_;
    if (s.handle == nullptr || stream == nullptr) return false;
    s.stream = static_cast<cudaStream_t>(stream);
    return cublasSetStream(s.handle, s.stream) == CUBLAS_STATUS_SUCCESS;
}

void DenseBf16W8A8::set_w8a8_cache_budget(std::size_t budget_bytes, std::size_t vram_reserve_bytes) {
    p_->cache_budget = budget_bytes;
    p_->cache_reserve = vram_reserve_bytes;
    if (budget_bytes == 0) p_->clear_cache();
}

void DenseBf16W8A8::clear_w8a8_cache() {
    p_->clear_cache();
}

bool DenseBf16W8A8::gemm_bf16_preconverted(const std::uint16_t* x_bf16, const std::uint16_t* w_bf16, float* y,
                                           int T, std::int64_t N, std::int64_t K,
                                           std::int64_t ldy, float beta) {
    Impl& s = *p_;
    if (!s.bf16_ok || s.handle == nullptr || x_bf16 == nullptr || w_bf16 == nullptr || y == nullptr ||
        T <= 0 || N <= 0 || K <= 0 || N > INT_MAX || K > INT_MAX) {
        return false;
    }
    if (ldy <= 0) ldy = N;
    if (ldy > INT_MAX) return false;
    const float alpha = 1.0f;
    const cublasStatus_t rc = cublasGemmEx(
        s.handle, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(N), T, static_cast<int>(K),
        &alpha,
        w_bf16, CUDA_R_16BF, static_cast<int>(K),
        x_bf16, CUDA_R_16BF, static_cast<int>(K),
        &beta,
        y, CUDA_R_32F, static_cast<int>(ldy),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (rc != CUBLAS_STATUS_SUCCESS) {
        (void) cudaGetLastError();
        return false;
    }
    ++s.stats.bf16_direct_calls;
    return true;
}

bool DenseBf16W8A8::gemm_bf16_f32x(const float* x_f32, const std::uint16_t* w_bf16, float* y,
                                   int T, std::int64_t N, std::int64_t K,
                                   std::int64_t ldy, float beta) {
    Impl& s = *p_;
    if (!s.bf16_ok || s.handle == nullptr || x_f32 == nullptr || w_bf16 == nullptr || y == nullptr ||
        T <= 0 || N <= 0 || K <= 0) {
        return false;
    }
    const std::size_t x_need = static_cast<std::size_t>(T) * static_cast<std::size_t>(K) * sizeof(std::uint16_t);
    if (s.scratch == nullptr || s.scratch_bytes < x_need) return false;
    auto* x_bf16 = reinterpret_cast<std::uint16_t*>(s.scratch);
    if (!convert_f32_to_bf16(x_f32, x_bf16, static_cast<std::int64_t>(T) * K, s.stream)) return false;
    return gemm_bf16_preconverted(x_bf16, w_bf16, y, T, N, K, ldy, beta);
}

bool DenseBf16W8A8::gemm_q8_0_w8a8_prequant(const std::int8_t* x_i8, const float* x_scale, const void* w_q8_0, float* y,
                                            int T, std::int64_t N, std::int64_t K, std::int64_t ldy) {
    Impl& s = *p_;
    if (!s.w8a8_ok) {
        ++s.stats.w8a8_arch_blocked;
        return false;
    }
    if (s.handle == nullptr || x_i8 == nullptr || x_scale == nullptr || w_q8_0 == nullptr || y == nullptr ||
        T < 16 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 31) != 0 || N > INT_MAX || K > INT_MAX) {
        return false;
    }
    const std::int8_t* wi8 = nullptr;
    const float* wsc = nullptr;
    if (s.lookup_or_cache_q8_0(w_q8_0, N, K, wi8, wsc)) {
        return s.run_imma_prequant(x_i8, x_scale, wi8, wsc, y, T, N, K, ldy);
    }
    // Transient single-pass Q8_0 -> W_i8 inside scratch (zero FP16 weight buffer!).
    const std::size_t wi8_b = align256(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
    const std::size_t wsc_b = align256(static_cast<std::size_t>(N) * sizeof(float));
    if (s.scratch == nullptr || s.scratch_bytes < wi8_b + wsc_b || !p_aligned16(s.scratch)) return false;
    auto* tmp_wi8 = reinterpret_cast<std::int8_t*>(s.scratch);
    auto* tmp_wsc = reinterpret_cast<float*>(s.scratch + wi8_b);
    if (!quantize_q8_0_weights_to_i8(w_q8_0, tmp_wi8, tmp_wsc, N, K, s.stream)) return false;
    return s.run_imma_prequant(x_i8, x_scale, tmp_wi8, tmp_wsc, y, T, N, K, ldy);
}

bool DenseBf16W8A8::gemm_q8_0_w8a8_f32x(const float* x_f32, const void* w_q8_0, float* y,
                                        int T, std::int64_t N, std::int64_t K, std::int64_t ldy) {
    Impl& s = *p_;
    if (!s.w8a8_ok) {
        ++s.stats.w8a8_arch_blocked;
        return false;
    }
    if (s.handle == nullptr || x_f32 == nullptr || w_q8_0 == nullptr || y == nullptr ||
        T < 16 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 31) != 0 || N > INT_MAX || K > INT_MAX) {
        return false;
    }
    if (s.scratch == nullptr || !p_aligned16(s.scratch)) return false;
    const std::size_t xi8_b = align256(static_cast<std::size_t>(T) * static_cast<std::size_t>(K));
    const std::size_t xsc_b = align256(static_cast<std::size_t>(T) * sizeof(float));
    const std::size_t x_need = xi8_b + xsc_b;

    const std::int8_t* wi8 = nullptr;
    const float* wsc = nullptr;
    const bool cached = s.lookup_or_cache_q8_0(w_q8_0, N, K, wi8, wsc);
    const std::size_t wi8_b = cached ? 0u : align256(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
    const std::size_t wsc_b = cached ? 0u : align256(static_cast<std::size_t>(N) * sizeof(float));
    if (s.scratch_bytes < x_need + wi8_b + wsc_b) return false;

    auto* x_i8 = reinterpret_cast<std::int8_t*>(s.scratch);
    auto* x_sc = reinterpret_cast<float*>(s.scratch + xi8_b);
    if (!quantize_f32_rows_i8(x_f32, x_i8, x_sc, T, K, s.stream)) return false;

    if (!cached) {
        auto* tmp_wi8 = reinterpret_cast<std::int8_t*>(s.scratch + x_need);
        auto* tmp_wsc = reinterpret_cast<float*>(s.scratch + x_need + wi8_b);
        if (!quantize_q8_0_weights_to_i8(w_q8_0, tmp_wi8, tmp_wsc, N, K, s.stream)) return false;
        wi8 = tmp_wi8;
        wsc = tmp_wsc;
    }
    return s.run_imma_prequant(x_i8, x_sc, wi8, wsc, y, T, N, K, ldy);
}

bool DenseBf16W8A8::gemm_q8_0_w8a8_f16x(const std::uint16_t* x_f16, const void* w_q8_0, float* y,
                                        int T, std::int64_t N, std::int64_t K, std::int64_t ldy) {
    Impl& s = *p_;
    if (!s.w8a8_ok) {
        ++s.stats.w8a8_arch_blocked;
        return false;
    }
    if (s.handle == nullptr || x_f16 == nullptr || w_q8_0 == nullptr || y == nullptr ||
        T < 16 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 31) != 0 || N > INT_MAX || K > INT_MAX) {
        return false;
    }
    if (s.scratch == nullptr || !p_aligned16(s.scratch)) return false;
    const std::size_t xi8_b = align256(static_cast<std::size_t>(T) * static_cast<std::size_t>(K));
    const std::size_t xsc_b = align256(static_cast<std::size_t>(T) * sizeof(float));
    const std::size_t x_need = xi8_b + xsc_b;

    const std::int8_t* wi8 = nullptr;
    const float* wsc = nullptr;
    const bool cached = s.lookup_or_cache_q8_0(w_q8_0, N, K, wi8, wsc);
    const std::size_t wi8_b = cached ? 0u : align256(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
    const std::size_t wsc_b = cached ? 0u : align256(static_cast<std::size_t>(N) * sizeof(float));
    if (s.scratch_bytes < x_need + wi8_b + wsc_b) return false;

    auto* x_i8 = reinterpret_cast<std::int8_t*>(s.scratch);
    auto* x_sc = reinterpret_cast<float*>(s.scratch + xi8_b);
    if (!quantize_f16_rows_i8(x_f16, x_i8, x_sc, T, K, s.stream)) return false;

    if (!cached) {
        auto* tmp_wi8 = reinterpret_cast<std::int8_t*>(s.scratch + x_need);
        auto* tmp_wsc = reinterpret_cast<float*>(s.scratch + x_need + wi8_b);
        if (!quantize_q8_0_weights_to_i8(w_q8_0, tmp_wi8, tmp_wsc, N, K, s.stream)) return false;
        wi8 = tmp_wi8;
        wsc = tmp_wsc;
    }
    return s.run_imma_prequant(x_i8, x_sc, wi8, wsc, y, T, N, K, ldy);
}

DenseBf16W8A8Stats DenseBf16W8A8::stats() const noexcept {
    return p_->stats;
}

void DenseBf16W8A8::reset_stats() noexcept {
    p_->stats = {};
}

}  // namespace strata::hy4_flash::pgemm
