#pragma once

// gfx1151. Fuse Q4_K unpack and BF16 multiplication for a partial prefill.
// The same weights, rounding, 16-wide multiply order and FP32 accumulation
// as tiled BF16 prefill, without a second weight layout or global panel.
namespace strata::glimmer::hip_resume {
using B = hip_wmma::detail::WmmaWave32<__hip_bfloat16>;
using frag = B::frag_t;
using vec = hip_wmma::detail::f32x8_t;
using bits = unsigned __attribute__((ext_vector_type(8)));

template <int Tiles>
__global__ void __launch_bounds__(32)
    dot(const unsigned short* __restrict__ a, const uint4* __restrict__ packed, float* __restrict__ out,
        int N, int K, int T) {
#if GLIMMER_HIP_IS_GFX11
    constexpr int blocks_per_row = 2;
    int lane = threadIdx.x, row_lane = lane & 15, half_wave = lane >> 4;
    int row = blockIdx.x * 16 + row_lane;
    // One wave stages two adjacent 144-byte blocks per output row.
    // All lanes participate, even for an incomplete final 16-token tile.
    __shared__ uint4 buf[blocks_per_row * 16 * 9];

    vec acc[Tiles] = {};
    for (int first = 0; first < K / 256; first += blocks_per_row) {
        auto base = packed + (blockIdx.x * 16 * (K / 256) + first) * 9;
#pragma unroll
        for (int t = 0; t < blocks_per_row * 9 / 2; ++t) {
            int z = t * 32 + lane, r = z / (blocks_per_row * 9), v = z % (blocks_per_row * 9);
            buf[z] = base[r * (K / 256) * 9 + v];
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#pragma unroll 1
        for (int g = first; g < first + blocks_per_row; g++) {
            auto in = buf + (row_lane * blocks_per_row + g - first) * 9;
            uint4 hdr = in[0];
            const float scale = __half2float(__ushort_as_half(hdr.x & 65535)),
                        bias = __half2float(__ushort_as_half(hdr.x >> 16));
#pragma unroll
            for (int pair_index = 0; pair_index < 4; pair_index++) {
                uint4 nibbles = in[1 + pair_index * 2 + half_wave];
#pragma unroll
                for (int upper = 0; upper < 2; upper++) {
                    int j = pair_index * 2 + upper;
                    // The upper four groups borrow two high bits from the lower groups.
                    unsigned shift = (j % 4) * 8;
                    unsigned sc = hdr.y >> shift, mn = hdr.z >> shift, pair = hdr.w >> shift;
                    float d = scale * float(j < 4 ? (sc & 63) : (pair & 15) | (((sc >> 6) & 3) << 4));
                    float b = -bias * float(j < 4 ? (mn & 63) : ((pair >> 4) & 15) | (((mn >> 6) & 3) << 4));
                    // Pack adjacent BF16 pairs with round-to-nearest-even.
                    bits b16;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        unsigned v = p < 2 ? nibbles.x : p < 4 ? nibbles.y : p < 6 ? nibbles.z : nibbles.w;
                        int sh = (p % 2) * 16 + upper * 4;
                        float f0 = __builtin_fmaf(d, float((v >> sh) & 15), b);
                        float f1 = __builtin_fmaf(d, float((v >> (sh + 8)) & 15), b);
                        unsigned x0 = __float_as_uint(f0), x1 = __float_as_uint(f1);
                        x0 += 0x7fffu + ((x0 >> 16) & 1u);
                        x1 += 0x7fffu + ((x1 >> 16) & 1u);
                        b16[p] = __builtin_amdgcn_perm(x1, x0, 0x07060302u);
                    }
                    // The two half-waves load complementary weights. RDNA3 needs
                    // both copies of the 16-element operand before each WMMA.
                    bits lo, hi;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        unsigned v0 = b16[2 * i];
                        unsigned v1 = b16[2 * i + 1];
                        unsigned q0 = __shfl_xor(v0, 16), q1 = __shfl_xor(v1, 16);
                        lo[2 * i] = (half_wave ? q0 : v0);
                        hi[2 * i] = (half_wave ? v0 : q0);
                        lo[2 * i + 1] = (half_wave ? q1 : v1);
                        hi[2 * i + 1] = (half_wave ? v1 : q1);
                    }
#pragma unroll
                    for (int i = 0; i < Tiles; i++) {
                        auto act = a + (row_lane + i * 16 < T ? row_lane + i * 16 : 0) * K + g * 256 + j * 32;
                        acc[i] = B::mma(B::load_lds(act, half_wave), __builtin_bit_cast(frag, lo), acc[i]);
                        acc[i] =
                            B::mma(B::load_lds(act + 16, half_wave), __builtin_bit_cast(frag, hi), acc[i]);
                    }
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
#pragma unroll
    for (int i = 0; i < Tiles; i++)
        for (int r = 0; r < 8; r++)
            if (16 * i + 2 * r + half_wave < T)
                out[(16 * i + 2 * r + half_wave) * N + row] = acc[i][r];
#endif
}
inline void project(const __nv_bfloat16* a, const void* w, float* out, int N, int K, int T,
                    hipStream_t stream) {
    auto x = reinterpret_cast<const unsigned short*>(a);
    auto weights = static_cast<const uint4*>(w);
    switch ((T + 15) / 16) {
    case 1: dot<1><<<N / 16, 32, 0, stream>>>(x, weights, out, N, K, T); break;
    case 2: dot<2><<<N / 16, 32, 0, stream>>>(x, weights, out, N, K, T); break;
    case 3: dot<3><<<N / 16, 32, 0, stream>>>(x, weights, out, N, K, T); break;
    case 4: dot<4><<<N / 16, 32, 0, stream>>>(x, weights, out, N, K, T); break;
    case 5: dot<5><<<N / 16, 32, 0, stream>>>(x, weights, out, N, K, T); break;
    }
}
} // namespace strata::glimmer::hip_resume
