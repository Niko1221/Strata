#pragma once
// act_quant_sm120.cuh — FP32 activations to Q8_1 (ActQ81) and to 16 bits (ActQ16) on Blackwell, without any F2I instruction.
//
//   using namespace strata::cuda::sm120_v3;
//   act::launch_quantize(x, q8, meta, M, K, stream, /*pdl=*/true);     // int8_t*  q8,  Q81Meta* meta  ->  ActQ81{q8, meta}
//   act::launch_quantize(x, q16, meta, M, K, stream, /*pdl=*/true);    // int16_t* q16, Q81Meta* meta  ->  ActQ16{q16, meta}
//
// x[M][K] is flat FP32, K a multiple of 32, all pointers 16-byte aligned. The output layout is described in sm120_common.cuh.
//
// To fuse the quantiser into a norm or activation kernel, use one of the device functions; no extra launch is needed then:
//   quantize_lanes<Q>()   eight neighbouring lanes hold one block of 32, four values each
//   quantize_block<Q>()   one thread holds the whole block
//
// Definition, per block of 32 (L = 127 or 32767), every step in FP32 with IEEE rounding:
//   scale = max|x| / L,   q = round_half_even(x * (1 / scale)),   sum = sum of the q
// A block whose 1 / scale overflows (all zero, or max|x| below about L * 2^-128) becomes scale = 0, q = 0, sum = 0. No clamp is needed:
// max|x| * (1 / scale) is within 0.01 of L. Inputs must be finite.
//
// PDL. The kernel reads x only after the wait. Whoever reads q and meta has to wait as well. By default it triggers after wait and fence,
// so kernels further down the stream may read x too. early_trigger triggers first; use it only if no later kernel reads x.

#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::act {

// What the two formats differ in. Word holds four consecutive q's.
template <typename Q> struct QuantTraits;
template <> struct QuantTraits<std::int8_t> {
    using Word = std::uint32_t;
    static constexpr float kLevels = 127.0f;
    // t[i] = q[i] + kRoundBias, so the low bits of its representation are q[i] in two's complement.
    static __device__ __forceinline__ Word pack(const std::uint32_t (&t)[4]) {
        return __byte_perm(__byte_perm(t[0], t[1], 0x0040), __byte_perm(t[2], t[3], 0x0040), 0x5410);
    }
};
template <> struct QuantTraits<std::int16_t> {
    using Word = uint2;
    static constexpr float kLevels = 32767.0f;
    static __device__ __forceinline__ Word pack(const std::uint32_t (&t)[4]) {
        return make_uint2(__byte_perm(t[0], t[1], 0x5410), __byte_perm(t[2], t[3], 0x5410));
    }
};

// Scale of a block and its reciprocal from amax = max|x|.
template <typename Q>
__device__ __forceinline__ float block_scale(float amax, float& inverse) {
    const float s = __fdiv_rn(amax, QuantTraits<Q>::kLevels), inv = __fdiv_rn(1.0f, s);
    const bool ok = inv <= 3.4028234663852886e38f;  // false for +inf
    inverse = ok ? inv : 0.0f;
    return ok ? s : 0.0f;
}

// Four values to one word; adds their q's to sum. __fmul_rn keeps the compiler from fusing product and rounding into one FMA, which
// would round differently from the definition.
template <typename Q>
__device__ __forceinline__ typename QuantTraits<Q>::Word quantize4(float4 v, float inverse, std::int32_t& sum) {
    const std::uint32_t t[4] = {__float_as_uint(__fmul_rn(v.x, inverse) + kRoundBias), __float_as_uint(__fmul_rn(v.y, inverse) + kRoundBias),
                                __float_as_uint(__fmul_rn(v.z, inverse) + kRoundBias), __float_as_uint(__fmul_rn(v.w, inverse) + kRoundBias)};
    sum += static_cast<std::int32_t>(t[0] + t[1] + t[2] + t[3] - 4u * kRoundBiasBits);
    return QuantTraits<Q>::pack(t);
}

__device__ __forceinline__ float absmax4(float4 v) { return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))); }

// Lanes 8 g .. 8 g + 7 hold one block; lane 8 g + i has x[4 i .. 4 i + 3]. Returns this lane's word; meta is the same in all eight.
// The whole warp must call it.
template <typename Q>
__device__ __forceinline__ typename QuantTraits<Q>::Word quantize_lanes(float4 v, Q81Meta& meta) {
    float amax = absmax4(v), inverse;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    std::int32_t sum = 0;
    meta.scale = block_scale<Q>(amax, inverse);
    const typename QuantTraits<Q>::Word word = quantize4<Q>(v, inverse, sum);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    meta.sum = sum;
    return word;
}

// One thread holds the block: v[i] = x[4 i .. 4 i + 3].
template <typename Q>
__device__ __forceinline__ void quantize_block(const float4 (&v)[8], typename QuantTraits<Q>::Word (&word)[8], Q81Meta& meta) {
    float amax = 0.0f, inverse;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, absmax4(v[i]));
    std::int32_t sum = 0;
    meta.scale = block_scale<Q>(amax, inverse);
#pragma unroll
    for (int i = 0; i < 8; ++i) word[i] = quantize4<Q>(v[i], inverse, sum);
    meta.sum = sum;
}

// ============================================================================
// Stand-alone kernel
// ============================================================================
template <typename Q, bool kEarly>
__global__ void act_quantize_kernel(const float* x, Q* q, Q81Meta* meta, int blocks) {
    if constexpr (kEarly) {
        pdl_trigger();
        pdl_wait();
    } else {
        pdl_wait_fence_trigger();
    }
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), b = t >> 3;
    const bool live = b < blocks;  // idle lanes of the last warp still take part in the shuffles
    const float4 v = live ? reinterpret_cast<const float4*>(x)[t] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    Q81Meta m;
    const typename QuantTraits<Q>::Word word = quantize_lanes<Q>(v, m);
    if (live) {
        reinterpret_cast<typename QuantTraits<Q>::Word*>(q)[t] = word;
        if ((t & 7) == 0) meta[b] = m;
    }
}

struct QuantConfig {
    int threads = 128;           // per block, a multiple of 32
    bool early_trigger = false;  // see the comment at the top
};

// Q is std::int8_t or std::int16_t. pdl: may this kernel start before the one in front of it has finished? Returns
// cudaErrorInvalidValue, and launches nothing, for an unsupported size or alignment.
template <typename Q>
inline cudaError_t launch_quantize(const float* x, Q* q, Q81Meta* meta, int M, int K, cudaStream_t stream, bool pdl, const QuantConfig& cfg = {}) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    if (M < 1 || K < kActBlock || K % kActBlock != 0 || cfg.threads < 32 || cfg.threads > 1024 || cfg.threads % 32 != 0 || bad(x) || bad(q) || bad(meta)) {
        return cudaErrorInvalidValue;
    }
    const int blocks = M * (K / kActBlock), grid = (blocks * 8 + cfg.threads - 1) / cfg.threads;
    void (*kernel)(const float*, Q*, Q81Meta*, int) = act_quantize_kernel<Q, false>;
    if (cfg.early_trigger) kernel = act_quantize_kernel<Q, true>;
    return launch(kernel, dim3(static_cast<unsigned>(grid)), dim3(static_cast<unsigned>(cfg.threads)), 0, stream, pdl, x, q, meta, blocks);
}

}  // namespace strata::cuda::sm120_v3::act
