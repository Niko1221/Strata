#pragma once
#include "muse_q4_factor86.cuh"

namespace strata::muse_glimmer::q4_batch {
namespace packed86 {
struct alignas(16) Tile {
    uint4 activation[32];
    float4 d[4];          // two tokens * two disjoint K groups
    float4 mins[4][4];    // exact activation sums times d, stripe then sub
};
static_assert(sizeof(Tile) == 832);
inline size_t bytes(int n_in, int tiles) {
    return size_t(n_in / 256) * tiles * 4 * sizeof(Tile);
}
#if defined(__CUDACC__) && !defined(__HIPCC__)
// Finite application of the three-sector support in Lemma 4.2 of
// OpenAI's An Upper Bound of 9/4 for the Matrix Multiplication Exponent.
// For C(2,4) the surviving products are X0*Y0, X1*Y0, X1*Y1+X0*Y2,
// X0*Y3, X1*Y3. X0/X1 are two activation tiles. Y0/Y3 are the two
// eight-row weight tiles below. Only the middle coefficient is needed
// for the minimum corrections. Its two selector matrices write disjoint
// output rows, so no interpolation or cancellation enters the FP32 sum.
// One IMMA with K=32 extracts both tiles' stripe sums in integer registers.
__device__ __forceinline__ int4 middle(unsigned x0, unsigned x1, int sub, int group) {
    int4 z{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned low = sub < 2 ? 0x01010101u : 0;
    const unsigned high = sub < 2 ? 0 : 0x01010101u;
    const unsigned use1 = 0u - unsigned(group & 1);
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(z.x),"=r"(z.y),"=r"(z.z),"=r"(z.w)
        : "r"(low & ~use1), "r"(high & ~use1), "r"(low & use1), "r"(high & use1),
          "r"(x0), "r"(x1), "r"(0));
#else
    // Preserve correctness for PTX built for an older architecture.
    const auto a = detail::dot8x2(0x11111111u, x0, sub);
    const auto b = detail::dot8x2(0x11111111u, x1, sub);
    z = (group & 1) ? b : a;
#endif
    return z;
}

__global__ void prepare_triplet(const unsigned* __restrict__ rows, Tile* __restrict__ dst, int nb) {
    const int b = int(blockIdx.y), tile = 2*int(blockIdx.x);
    const int pair = threadIdx.y, lane = threadIdx.x;
    const int group = lane >> 2, sub = lane & 3;
    const size_t stride = size_t(nb) * 72;
    const auto* q = rows + size_t(tile*8+group)*stride + b*72 + pair*18;
    const auto* p = q+(sub >> 1)*9+1+(sub&1)*4;
    const uint4 a = detail::four(p), c = detail::four(p+8*stride);
    Tile* first = dst + (tile*nb+b)*4+pair;
    first[0].activation[lane] = a;
    first[nb*4].activation[lane] = c;
    Tile& t = first[(group&1)*nb*4];
    const auto* col = rows + size_t((tile+(group&1))*8+2*sub)*stride + b*72 + pair*18;
    float2 d0, d1;
    detail85::load_d<true>(q, col, stride, sub, d0, d1);
    if (group < 2) t.d[sub] = make_float4(d0.x, d0.y, d1.x, d1.y);
    const unsigned av[4]={a.x,a.y,a.z,a.w}, cv[4]={c.x,c.y,c.z,c.w};
#pragma unroll
    for (int s=0;s<4;++s) {
        const int4 v = middle(av[s], cv[s], sub, group);
        if (group < 2) t.mins[s][sub]=make_float4(v.x*d0.x,v.y*d1.x,v.z*d0.y,v.w*d1.y);
    }
}

// One warp packs eight input tokens for one pair in one 256-wide block.
// Every output-row CTA uses the same packed d and four partial sums.
__global__ void prepare(const unsigned* __restrict__ rows, Tile* __restrict__ dst, int nb) {
    const int b = int(blockIdx.y), tile = int(blockIdx.x);
    const int pair = threadIdx.y, lane = threadIdx.x;
    const int group = lane >> 2, sub = lane & 3;
    const size_t stride = size_t(nb) * 72;
    const auto* q = rows + size_t(tile * 8 + group) * stride + b * 72 + pair * 18;
    const uint4 a = detail::four(q + (sub >> 1) * 9 + 1 + (sub & 1) * 4);
    float2 d0, d1;
    detail85::load_d<false>(q, q, stride, sub, d0, d1);
    Tile& t = dst[(tile * nb + b) * 4 + pair];
    t.activation[lane] = a;
    if (group == 0) t.d[sub] = make_float4(d0.x, d0.y, d1.x, d1.y);
    const unsigned av[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int4 p = detail::dot8x2(0x11111111u, av[s], sub);
        if (group == 0)
            t.mins[s][sub] = make_float4(p.x * d0.x, p.y * d1.x, p.z * d0.y, p.w * d1.y);
    }
}

template<bool Native, int Tiles>
__global__ void __launch_bounds__(256) mm_packed(const uint8_t* __restrict__ weights,
                                                const Tile* __restrict__ packed,
                                             float* __restrict__ out, int nb, int n_out,
                                             const uint8_t* second, float* out2) {
    static_assert(Tiles == 1 || Tiles == 2 || Tiles == 4);
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int pair = warp & 3, parity = warp >> 2;
    const int group = lane >> 2, sub = lane & 3;
    const int row0 = int(blockIdx.y) * 16;
    const int token0 = int(blockIdx.x) * Tiles * 8;
    const size_t stride = size_t(nb) * 72;
    const auto* w = reinterpret_cast<const uint4*>(blockIdx.z ? second : weights);
    auto* y = (blockIdx.z ? out2 : out) + size_t(token0) * n_out + row0;
    w += size_t(row0 + group) * nb * 9;
    const auto* x = packed + size_t(blockIdx.x) * Tiles * nb * 4;
    float acc[Tiles][2][4][2] = {};
#pragma unroll 1
    for (int b = parity; b < nb; b += 2) {
        const size_t step = size_t(b) * 9;
        uint4 bytes[2];
        float2 dm[2];
        int2 u[2], v[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint4* block = w + step + r * stride;
            const uint4 h = block[0];
            bytes[r] = block[1 + pair * 2 + (sub & 1)];
            dm[r] = detail85::halves(h.x);
            detail85::unpack(h, pair, u[r], v[r]);
        }
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const Tile& t = x[(tile * nb + b) * 4 + pair];
            const uint4 act = t.activation[lane];
            const unsigned av[4] = {act.x, act.y, act.z, act.w};
            const float4 d = t.d[sub];
            float4 da[2];
            float2 mn[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float a = float(u[r].x), bscale = float(v[r].x);
                da[r] = make_float4(d.x * a, d.y * bscale, d.z * a, d.w * bscale);
                mn[r] = make_float2(float(u[r].y), float(v[r].y));
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float4 m = t.mins[s][sub];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint4 a = bytes[r];
                    const unsigned ww[4] = {a.x, a.y, a.z, a.w};
                    const float4 z = factor86::dot<Native>(ww[s], av[s], sub);
                    acc[tile][r][s][0] += factor86::dequant(z.x, z.z, m.x, m.z, da[r].x, da[r].y, mn[r], dm[r]);
                    acc[tile][r][s][1] += factor86::dequant(z.y, z.w, m.y, m.w, da[r].z, da[r].w, mn[r], dm[r]);
                }
            }
        }
    }
    // Stage one 8-token tile at a time so shared memory stays 16 KiB
    // even for Tiles=2 and Tiles=4, improving SM occupancy on SM86/SM120
    // while keeping the exact per-tile reduction tree order.
    __shared__ float scratch[2][8][256];
    const int i = warp * 32 + lane;
    const int token = (warp & 3) * 2 + (warp >> 2);
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        if (tile > 0) __syncthreads();
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int idx = sub * 32 + (lane ^ s);
                scratch[r][warp][idx]       = acc[tile][r][s][0];
                scratch[r][warp][idx + 128] = acc[tile][r][s][1];
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto& sum = scratch[r];
            const float a = (sum[0][i] + sum[4][i]) + (sum[2][i] + sum[6][i]);
            const float b = (sum[1][i] + sum[5][i]) + (sum[3][i] + sum[7][i]);
            float value = a + b;
            value += __shfl_xor_sync(0xffffffffu, value, 2);
            value += __shfl_xor_sync(0xffffffffu, value, 1);
            if ((lane & 3) == (warp & 3))
                y[size_t(token + 8 * tile) * n_out + 8 * r + group] = value;
        }
    }
}
#endif
} // namespace packed86

// scratch must be a dedicated or otherwise dead, 16-byte-aligned GPU
// region. It must not alias x, y, weights, or the second projection.
// Both kernels use the caller's stream. No allocation or synchronization.
template<bool Native, int Tiles, bool Triple = false>
inline bool tensor8_packed86(const void* weights, const void* rows, float* y, int n_in, int n_out,
                             int sm, cudaStream_t stream, const void* second, float* out2,
                             int tiles, void* scratch, size_t scratch_bytes, bool prepared = false) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    static_assert(Tiles == 1 || Tiles == 2 || Tiles == 4);
    if (!weights || !rows || !y || (second && !out2) ||
        (sm != 86 && sm != 120) || n_in <= 0 || n_in % 256 || n_out <= 0 || n_out % 8 ||
        ((uintptr_t)weights & 15) || ((uintptr_t)rows & 3) || ((uintptr_t)second & 15) ||
        tiles < 1 || tiles > 16 || (tiles > 1 && n_out / 8 > 65535)) return false;
    if constexpr (Tiles == 4) {
        if (tiles % 4 != 0)
            return tensor8_packed86<Native, 2, Triple>(
                weights, rows, y, n_in, n_out, sm, stream, second, out2, tiles, scratch, scratch_bytes, prepared);
    }
    if (n_out % 16 || n_out / 16 > 65535 || tiles % Tiles || n_in / 256 > 65535 ||
        !scratch || ((uintptr_t)scratch & 15) || scratch_bytes < packed86::bytes(n_in, tiles))
        return tensor8_factor86<false, Native, (Tiles == 4 ? 2 : Tiles)>(
            weights, rows, y, n_in, n_out, sm, stream, second, out2, tiles);
    auto* packed = static_cast<packed86::Tile*>(scratch);
    if (!prepared && Triple && !(tiles & 1)) {
        packed86::prepare_triplet<<<dim3(tiles / 2, n_in / 256), dim3(32, 4), 0, stream>>>(
            static_cast<const unsigned*>(rows), packed, n_in / 256);
    } else if (!prepared) {
        packed86::prepare<<<dim3(tiles, n_in / 256), dim3(32, 4), 0, stream>>>(
            static_cast<const unsigned*>(rows), packed, n_in / 256);
    }
    const dim3 grid(tiles / Tiles, n_out / 16, second ? 2 : 1);
    packed86::mm_packed<Native, Tiles><<<grid, dim3(32, 8), 0, stream>>>(
        static_cast<const uint8_t*>(weights), packed, y, n_in / 256, n_out,
        static_cast<const uint8_t*>(second), out2);
    return true;
#else
    return false;
#endif
}
} // namespace strata::muse_glimmer::q4_batch
