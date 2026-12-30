#pragma once
// ngram_prompt_sm120.cuh — BF16 matrix times many rows on the tensor cores of NVIDIA Blackwell, for the n-gram products of prompt blocks.
//
//   y[m][n] = sum_k x[m][k] * w[n][k]      x, w: BF16, row-major, 16-byte aligned; y: FP32, row-major; K a multiple of 64, M and N any
//   with x2 != nullptr: x stands for x + x2, for FP32 rows that launch_split() has cut into two BF16 parts.
// Every product of two BF16 numbers is exact and the sums are FP32. The table rows of Qwen4 are BF16, so there x has no rounding at all.
// Decode steps (M <= 8) are limited by the memory, not by the arithmetic: use dense_sm120.cuh there.
//
// A block computes 64 rows of x times 64 rows of w. Stages of 64 k go through shared memory with cp.async, `kStages` in flight.

#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::ngram::prompt {

constexpr int kTile = 64, kStageK = 64, kStages = 3;

struct GemmArgs {
    const std::uint16_t *x, *x2, *w;
    float* y;
    int M, N, K;
    bool pdl;
};

__device__ __forceinline__ void copy16(void* to, const void* from) {
    const std::uint32_t at = static_cast<std::uint32_t>(__cvta_generic_to_shared(to));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(at), "l"(from) : "memory");
}
__device__ __forceinline__ void ldmatrix4(std::uint32_t (&r)[4], const void* p) {
    const std::uint32_t at = static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at) : "memory");
}
// c (16 x 8) += a (16 x 16) * b (16 x 8)
__device__ __forceinline__ void mma(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Grid: x = tile of w, y = tile of x. Four warps, each 32 x 32 of the tile.
// Every stage is summed on its own and then added with an FP32 add. One long sum on the tensor cores rounds towards zero: over K = 2048 the results came
// out 1.7e-6 too small on average (rel_l2 2.1e-6). This way rel_l2 is 1.3e-7.
template <int = 0>
__global__ void gemm_kernel(GemmArgs a) {
    __shared__ alignas(16) std::uint16_t sx[kStages][kTile][kStageK], sw[kStages][kTile][kStageK];
    if (!a.pdl) pdl_trigger();
    if (a.pdl && threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, m0 = blockIdx.y * kTile, n0 = blockIdx.x * kTile;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const int parts = a.x2 ? 2 : 1, steps = (a.K / kStageK) * parts;

    const auto fetch = [&](int step) {  // 64 rows x 128 bytes of each: 512 pieces of 16 bytes, 4 per thread
        const int slot = step % kStages, k = (step >> (parts - 1)) * kStageK;
        const std::uint16_t* x = parts == 2 && (step & 1) ? a.x2 : a.x;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = 4 * t + i, row = piece >> 3, col = (piece & 7) * 8;
            if (m0 + row < a.M) copy16(&sx[slot][row][col], x + static_cast<std::size_t>(m0 + row) * a.K + k + col);
            if (n0 + row < a.N) copy16(&sw[slot][row][col], a.w + static_cast<std::size_t>(n0 + row) * a.K + k + col);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // Rows behind the end of x or w are never copied; what lies there is computed but not stored.
    int asked = 0;
    for (; asked < kStages - 1 && asked < steps; ++asked) fetch(asked);

    float c[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) c[i][j][r] = 0.0f;

#pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        if (asked - step >= 2) asm volatile("cp.async.wait_group 1;" ::: "memory");  // all but the youngest group have landed
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();  // the copies of the other warps, and nobody still reads the slot that is filled next
        if (asked < steps) fetch(asked++);
        const int slot = step % kStages;
        float d[2][4][4];
#pragma unroll
        for (int i = 0; i < 32; ++i) d[i >> 4][(i >> 2) & 3][i & 3] = 0.0f;
#pragma unroll
        for (int k = 0; k < kStageK; k += 16) {
            std::uint32_t xa[2][4], wb[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)  // four 8 x 8 pieces: rows +0 and +8 at k, then the same at k + 8
                ldmatrix4(xa[i], &sx[slot][wm + 16 * i + (lane & 7) + ((lane & 8) ? 8 : 0)][k + ((lane & 16) ? 8 : 0)]);
#pragma unroll
            for (int j = 0; j < 2; ++j)  // rows of w: +0 and +8, each at k and k + 8
                ldmatrix4(wb[j], &sw[slot][wn + 16 * j + (lane & 7) + ((lane & 16) ? 8 : 0)][k + ((lane & 8) ? 8 : 0)]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    mma(d[i][2 * j], xa[i], wb[j][0], wb[j][1]);
                    mma(d[i][2 * j + 1], xa[i], wb[j][2], wb[j][3]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) c[i >> 4][(i >> 2) & 3][i & 3] += d[i >> 4][(i >> 2) & 3][i & 3];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int m = m0 + wm + 16 * i + (lane >> 2), n = n0 + wn + 8 * j + 2 * (lane & 3);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (m + 8 * h < a.M) {
                    float* to = a.y + static_cast<std::size_t>(m + 8 * h) * a.N + n;
                    if (n < a.N) to[0] = c[i][j][2 * h];
                    if (n + 1 < a.N) to[1] = c[i][j][2 * h + 1];
                }
            }
        }
    }
}

// FP32 -> two BF16 parts: hi = nearest BF16 value, lo = nearest BF16 value of the rest. Together they are right to about 2^-17 of the value.
__device__ __forceinline__ std::uint32_t round_bf16(float v) {  // ties to even; for finite values far below the largest one
    const std::uint32_t b = __float_as_uint(v);
    return (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;
}
template <int = 0>
__global__ void split_kernel(const float* x, std::uint16_t* hi, std::uint16_t* lo, std::size_t n, bool pdl) {
    if (!pdl) pdl_trigger();
    if (pdl && threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (4 * i >= n) return;
    const float4 v = reinterpret_cast<const float4*>(x)[i];
    const float f[4] = {v.x, v.y, v.z, v.w};
    std::uint32_t h[4], l[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        h[k] = round_bf16(f[k]);
        l[k] = round_bf16(f[k] - __uint_as_float(h[k] << 16));
    }
    reinterpret_cast<uint2*>(hi)[i] = make_uint2(h[0] | h[1] << 16, h[2] | h[3] << 16);
    reinterpret_cast<uint2*>(lo)[i] = make_uint2(l[0] | l[1] << 16, l[2] | l[3] << 16);
}
inline cudaError_t launch_split(const float* x, std::uint16_t* hi, std::uint16_t* lo, std::size_t n, cudaStream_t s, bool pdl) {  // n: a multiple of 4
    if (n == 0 || n % 4 != 0) return cudaErrorInvalidValue;
    return launch(split_kernel<>, dim3(static_cast<unsigned>((n / 4 + 255) / 256)), dim3(256), 0, s, pdl, x, hi, lo, n, pdl);
}

inline cudaError_t launch_gemm(GemmArgs a, cudaStream_t s, bool pdl) {
    if (a.M < 1 || a.N < 1 || a.K < kStageK || a.K % kStageK != 0 || !a.x || !a.w || !a.y) return cudaErrorInvalidValue;
    a.pdl = pdl;
    return launch(gemm_kernel<>, dim3((a.N + kTile - 1) / kTile, (a.M + kTile - 1) / kTile), dim3(128), 0, s, pdl, a);
}

}  // namespace strata::cuda::sm120_v3::ngram::prompt
