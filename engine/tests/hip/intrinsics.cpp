// Numerical parity for the CUDA intrinsics supplied by the HIP compatibility layer.
#include <hip/hip_runtime.h>
#include "strata/hip_compat/intrinsics.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#define CHECK(call)                                                                                                  \
    do {                                                                                                             \
        const hipError_t error = (call);                                                                             \
        if (error != hipSuccess) {                                                                                   \
            std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error));                                     \
            return 2;                                                                                                \
        }                                                                                                            \
    } while (0)

namespace {

constexpr int kLanes = 32;
constexpr int kIntegerResults = 10;

__global__ void intrinsic_probe(int* integer_results, float* float_shuffle, double* double_shuffle,
                                unsigned* ballot, const uint32_t* dot_inputs) {
    const int lane = static_cast<int>(threadIdx.x);
    constexpr unsigned mask = 0xffffffffu;
    const uint32_t a = 0x80ff017fu;
    const uint32_t b = 0x0203fe81u;

    integer_results[lane * kIntegerResults + 0] = __dp4a(static_cast<int>(a), static_cast<int>(b), 7);
    integer_results[lane * kIntegerResults + 1] = __dp4a(0x7f7f7f7f, 0x7f7f7f7f, 0x7fffffff);
    integer_results[lane * kIntegerResults + 2] = __vsub4(0x00ff0102, 0x01010103);
    integer_results[lane * kIntegerResults + 3] = __vsub4(0x00000000, 0x01020304);
    integer_results[lane * kIntegerResults + 4] = __vsubss4(0x807f0080, 0x017f0180);
    integer_results[lane * kIntegerResults + 5] = __vcmpne4(0x00ff0102, 0x01010103);
    integer_results[lane * kIntegerResults + 6] =
        __dp4a(static_cast<int>(dot_inputs[lane * 2]), static_cast<int>(dot_inputs[lane * 2 + 1]),
               0x7fffffff - lane);

    __shared__ int exchanged[kLanes];
    int sum = 0;
    for (int iteration = 0; iteration < 64; ++iteration) {
        exchanged[lane] = static_cast<int>(dot_inputs[lane * 2] & 255u) + iteration;
        __syncwarp();
        sum += exchanged[lane ^ 1];
        __syncwarp();
    }
    integer_results[lane * kIntegerResults + 7] = sum;
    const int input_a = static_cast<int>(dot_inputs[lane * 2]);
    const int input_b = static_cast<int>(dot_inputs[lane * 2 + 1]);
    integer_results[lane * kIntegerResults + 8] = __dp4a(input_a, input_b, input_a);
    integer_results[lane * kIntegerResults + 9] = __dp4a(input_a, input_b, input_b);

    float_shuffle[lane * 4 + 0] = __shfl_xor_sync(mask, static_cast<float>(lane), 1);
    float_shuffle[lane * 4 + 1] = static_cast<float>(__shfl_down_sync(mask, lane, 4, 8));
    float_shuffle[lane * 4 + 2] = static_cast<float>(__shfl_up_sync(mask, lane, 1));
    float_shuffle[lane * 4 + 3] = static_cast<float>(__shfl_sync(mask, lane, 0));
    double_shuffle[lane] = __shfl_xor_sync(mask, static_cast<double>(lane) + 0.25, 1);

    const unsigned hit = __ballot_sync(mask, (lane & 1) == 0);
    if (lane == 0) {
        *ballot = hit;
        __nanosleep(100);
    }
}

// The byte-lane intrinsics over many operands: __byte_perm with selector bits it ignores (bit 3 of each nibble and
// the upper half), since the i-quant table lookups pass data-dependent selectors; the packed subtracts and compare
// on every sign and overflow combination (the compare's second operand keeps two lanes of the first).
constexpr int kPermCases = 1024;
constexpr int kPermResults = 4;
__global__ void byte_perm_probe(const uint32_t* inputs, uint32_t* results) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= kPermCases) return;
    const uint32_t x = inputs[3 * i], y = inputs[3 * i + 1], s = inputs[3 * i + 2];
    results[kPermResults * i + 0] = __byte_perm(x, y, s);
    results[kPermResults * i + 1] = static_cast<uint32_t>(__vsub4(static_cast<int>(x), static_cast<int>(y)));
    results[kPermResults * i + 2] = static_cast<uint32_t>(__vsubss4(static_cast<int>(x), static_cast<int>(y)));
    results[kPermResults * i + 3] =
        static_cast<uint32_t>(__vcmpne4(static_cast<int>(x), static_cast<int>(x ^ (s & 0xff00ff00u))));
}

// Register shuffles (gfx103x): __shfl_xor_sync with a lane mask known at compile time is DPP row_xmask (1..15) or
// v_permlanex16 (16) there, and __shfl_down_sync with a known delta is DPP row_shl / v_permlanex16 / the lane's own
// value, instead of HIP's ds_bpermute.  Each probe compares them bit for bit with ds_bpermute under HIP's index rules
// (bp_xor / bp_down below) on the same values: every mask and delta 1..16 (float / int / unsigned for the masks),
// narrower widths, double / 64-bit integer shuffles (moved as two halves), all of it in divergent code too (lanes
// chosen by a runtime pattern; a read from an inactive lane is 0 with ds_bpermute), and the reductions built on them -
// 32-lane xor sum, max and OR, 8-lane segment sum, 32-lane down sum - on inputs with signed zeros, denormals,
// infinities and NaNs. On other targets both sides are ds_bpermute.
constexpr int kXorMasks = 16;
constexpr int kXorTypes = 3;                          // float, int, unsigned
constexpr int kXorWidthCases = 3;
constexpr int kDownCases = 20;                        // __shfl_down_sync: deltas 1..16 at width 32, then kDownNarrow
constexpr int kDownNarrow[4][2] = {{1, 16}, {8, 16}, {4, 8}, {1, 2}};   // {delta, width}
constexpr int kWideCases = 4;                         // 64-bit: double xor 3, double xor 16, double down 5, u64 down 16
constexpr int kWideSpec[kWideCases][2] = {{0, 3}, {0, 16}, {1, 5}, {1, 16}};   // {0 xor / 1 down, mask or delta}
constexpr int kXorLaneProbes = kXorMasks * kXorTypes + kXorWidthCases + kDownCases + 2 * kWideCases;
constexpr uint32_t kWideHigh = 0x5bd1e995u;           // a lane's 64-bit value: (bits ^ kWideHigh) << 32 | bits
constexpr int kXorReductions = 5;
constexpr int kXorPerLane = kXorLaneProbes + kXorReductions;
constexpr uint32_t kXorUnwritten = 0xdeadbeefu;
constexpr uint32_t kXorPatterns[] = {0xffffffffu, 0x55555555u, 0x0000ffffu, 0xfff0000fu, 0x80000001u, 0x00010000u};
constexpr int kXorPatternCount = static_cast<int>(sizeof(kXorPatterns) / sizeof(kXorPatterns[0]));

__device__ __forceinline__ uint32_t xor_bits(float v) { return __builtin_bit_cast(uint32_t, v); }

// The reference: ds_bpermute itself, with HIP's index rules, the lane offset hidden from the compiler (an empty asm
// on it).  Not HIP's __shfl_xor / __shfl_down: this clang lowers their __builtin_amdgcn_wave_shuffle to ds_swizzle,
// DPP8, quad_perm or v_permlane16 when the index pattern is known, and those forms leave a read from an inactive lane
// undefined (a stale register on the card) where ds_bpermute returns 0.
__device__ __forceinline__ int bp_opaque(int x) {
    asm volatile("" : "+v"(x));
    return x;
}
__device__ __forceinline__ int bp_word(int v, int index) { return __builtin_amdgcn_ds_bpermute(index << 2, v); }
template <typename T>
__device__ __forceinline__ T bp_move(T v, int index) {
    if constexpr (sizeof(T) == 4) {
        return __builtin_bit_cast(T, bp_word(__builtin_bit_cast(int, v), index));
    } else {
        struct Words {
            int lo, hi;
        };
        Words w = __builtin_bit_cast(Words, v);
        w.lo = bp_word(w.lo, index);
        w.hi = bp_word(w.hi, index);
        return __builtin_bit_cast(T, w);
    }
}
template <typename T>
__device__ __forceinline__ T bp_xor(T v, int mask, int width) {   // HIP __shfl_xor's index
    const int self = static_cast<int>(__lane_id());
    int index = self ^ bp_opaque(mask);
    index = index >= ((self + width) & ~(width - 1)) ? self : index;
    return bp_move(v, index);
}
template <typename T>
__device__ __forceinline__ T bp_down(T v, int delta, int width) {   // HIP __shfl_down's index
    const int self = static_cast<int>(__lane_id());
    const int d = bp_opaque(delta);
    const int index = (self & (width - 1)) + d >= width ? self : self + d;
    return bp_move(v, index);
}

// `fast`: the compatibility layer's __shfl_xor_sync / __shfl_down_sync with literal masks (registers on gfx103x);
// else ds_bpermute (bp_xor / bp_down).
template <bool FAST>
__device__ void xor_lanes(uint32_t bits, uint32_t* row) {
    const float f = __builtin_bit_cast(float, bits);
    const int i = static_cast<int>(bits);
    constexpr unsigned full = 0xffffffffu;
#define XOR_PROBE(m)                                                                                                 \
    if constexpr (FAST) {                                                                                            \
        row[(m - 1) * kXorTypes + 0] = xor_bits(__shfl_xor_sync(full, f, m));                                        \
        row[(m - 1) * kXorTypes + 1] = static_cast<uint32_t>(__shfl_xor_sync(full, i, m));                           \
        row[(m - 1) * kXorTypes + 2] = __shfl_xor_sync(full, bits, m);                                               \
    } else {                                                                                                         \
        row[(m - 1) * kXorTypes + 0] = xor_bits(bp_xor(f, m, 32));                                                   \
        row[(m - 1) * kXorTypes + 1] = static_cast<uint32_t>(bp_xor(i, m, 32));                                      \
        row[(m - 1) * kXorTypes + 2] = bp_xor(bits, m, 32);                                                          \
    }
    XOR_PROBE(1) XOR_PROBE(2) XOR_PROBE(3) XOR_PROBE(4) XOR_PROBE(5) XOR_PROBE(6) XOR_PROBE(7) XOR_PROBE(8)
    XOR_PROBE(9) XOR_PROBE(10) XOR_PROBE(11) XOR_PROBE(12) XOR_PROBE(13) XOR_PROBE(14) XOR_PROBE(15) XOR_PROBE(16)
#undef XOR_PROBE
    uint32_t* w = row + kXorMasks * kXorTypes;
    if constexpr (FAST) {
        w[0] = xor_bits(__shfl_xor_sync(full, f, 1, 2));
        w[1] = xor_bits(__shfl_xor_sync(full, f, 4, 8));
        w[2] = xor_bits(__shfl_xor_sync(full, f, 8, 16));
    } else {
        w[0] = xor_bits(bp_xor(f, 1, 2));
        w[1] = xor_bits(bp_xor(f, 4, 8));
        w[2] = xor_bits(bp_xor(f, 8, 16));
    }
    uint32_t* d = w + kXorWidthCases;
#define DOWN_PROBE(k, delta, width)                                                                                  \
    if constexpr (FAST) d[k] = xor_bits(__shfl_down_sync(full, f, delta, width));                                    \
    else d[k] = xor_bits(bp_down(f, delta, width));
    DOWN_PROBE(0, 1, 32) DOWN_PROBE(1, 2, 32) DOWN_PROBE(2, 3, 32) DOWN_PROBE(3, 4, 32) DOWN_PROBE(4, 5, 32)
    DOWN_PROBE(5, 6, 32) DOWN_PROBE(6, 7, 32) DOWN_PROBE(7, 8, 32) DOWN_PROBE(8, 9, 32) DOWN_PROBE(9, 10, 32)
    DOWN_PROBE(10, 11, 32) DOWN_PROBE(11, 12, 32) DOWN_PROBE(12, 13, 32) DOWN_PROBE(13, 14, 32)
    DOWN_PROBE(14, 15, 32) DOWN_PROBE(15, 16, 32)
    DOWN_PROBE(16, 1, 16) DOWN_PROBE(17, 8, 16) DOWN_PROBE(18, 4, 8) DOWN_PROBE(19, 1, 2)
#undef DOWN_PROBE
    uint32_t* q = d + kDownCases;
    const uint64_t wide = (static_cast<uint64_t>(bits ^ kWideHigh) << 32) | bits;
    const double wd = __builtin_bit_cast(double, wide);
    uint64_t r64[kWideCases];
    if constexpr (FAST) {
        r64[0] = __builtin_bit_cast(uint64_t, __shfl_xor_sync(full, wd, 3));
        r64[1] = __builtin_bit_cast(uint64_t, __shfl_xor_sync(full, wd, 16));
        r64[2] = __builtin_bit_cast(uint64_t, __shfl_down_sync(full, wd, 5));
        r64[3] = __shfl_down_sync(full, static_cast<unsigned long long>(wide), 16);
    } else {
        r64[0] = __builtin_bit_cast(uint64_t, bp_xor(wd, 3, 32));
        r64[1] = __builtin_bit_cast(uint64_t, bp_xor(wd, 16, 32));
        r64[2] = __builtin_bit_cast(uint64_t, bp_down(wd, 5, 32));
        r64[3] = bp_down(static_cast<unsigned long long>(wide), 16, 32);
    }
    for (int c = 0; c < kWideCases; ++c) {
        q[2 * c] = static_cast<uint32_t>(r64[c]);
        q[2 * c + 1] = static_cast<uint32_t>(r64[c] >> 32);
    }
}

template <bool FAST>
__device__ void xor_reductions(uint32_t bits, uint32_t* r) {
    float sum = __builtin_bit_cast(float, bits), mx = sum, seg = sum, down = sum;
    uint32_t any = bits;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        if constexpr (FAST) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            any |= __shfl_xor_sync(0xffffffffu, any, o);
        } else {
            sum += bp_xor(sum, o, 32);
            mx = fmaxf(mx, bp_xor(mx, o, 32));
            any |= bp_xor(any, o, 32);
        }
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        if constexpr (FAST) seg += __shfl_xor_sync(0xffffffffu, seg, o);
        else seg += bp_xor(seg, o, 32);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        if constexpr (FAST) down += __shfl_down_sync(0xffffffffu, down, o);
        else down += bp_down(down, o, 32);
    }
    r[0] = xor_bits(sum);
    r[1] = xor_bits(mx);
    r[2] = xor_bits(seg);
    r[3] = any;
    r[4] = xor_bits(down);
}

// one wave; results[pattern][side][lane][kXorPerLane], side 0 = the compatibility layer, 1 = ds_bpermute.  Lanes
// outside the pattern leave kXorUnwritten.  The reductions run on full patterns only (they are full-wave code in the
// kernels).
__global__ void xor_probe(const uint32_t* inputs, const uint32_t* patterns, uint32_t* results) {
    const int lane = static_cast<int>(threadIdx.x);
    const uint32_t pattern = patterns[blockIdx.x];
    uint32_t* fast = results + (static_cast<size_t>(blockIdx.x) * 2 * kLanes + lane) * kXorPerLane;
    uint32_t* hip = fast + kLanes * kXorPerLane;
    for (int k = 0; k < kXorPerLane; ++k) fast[k] = hip[k] = kXorUnwritten;
    const uint32_t bits = inputs[lane];
    if ((pattern >> lane) & 1u) {
        xor_lanes<true>(bits, fast);
        xor_lanes<false>(bits, hip);
    }
    if (pattern == 0xffffffffu) {
        xor_reductions<true>(bits, fast + kXorLaneProbes);
        xor_reductions<false>(bits, hip + kXorLaneProbes);
    }
}

bool xor_is_nan(uint32_t b) { return (b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0; }

// a probe slot in words: "xor float mask 3 width 32", "down delta 5 width 32", "reduce down-sum", ...
void xor_describe(int k, char* out, size_t n) {
    static const char* types[kXorTypes] = {"float", "int", "unsigned"};
    static const int width_masks[kXorWidthCases][2] = {{1, 2}, {4, 8}, {8, 16}};
    static const char* reductions[kXorReductions] = {"xor-sum32", "xor-max32", "xor-sum8", "xor-or32", "down-sum32"};
    if (k < kXorMasks * kXorTypes) {
        std::snprintf(out, n, "xor %s mask %d width 32", types[k % kXorTypes], k / kXorTypes + 1);
    } else if ((k -= kXorMasks * kXorTypes) < kXorWidthCases) {
        std::snprintf(out, n, "xor float mask %d width %d", width_masks[k][0], width_masks[k][1]);
    } else if ((k -= kXorWidthCases) < kDownCases) {
        std::snprintf(out, n, "down float delta %d width %d", k < 16 ? k + 1 : kDownNarrow[k - 16][0],
                      k < 16 ? 32 : kDownNarrow[k - 16][1]);
    } else if ((k -= kDownCases) < 2 * kWideCases) {
        std::snprintf(out, n, "%s 64-bit %s %d width 32 (%s word)", kWideSpec[k / 2][0] ? "down" : "xor",
                      kWideSpec[k / 2][0] ? "delta" : "mask", kWideSpec[k / 2][1], (k & 1) ? "high" : "low");
    } else {
        std::snprintf(out, n, "reduce %s", reductions[k - 2 * kWideCases]);
    }
}

uint32_t byte_perm_reference(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t pair = (static_cast<uint64_t>(y) << 32) | x;
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) out |= static_cast<uint32_t>((pair >> (8 * ((s >> (4 * i)) & 7u))) & 0xffu) << (8 * i);
    return out;
}

int signed_byte(uint32_t word, int lane) {
    const unsigned value = (word >> (lane * 8)) & 0xffu;
    return value < 0x80u ? static_cast<int>(value) : static_cast<int>(value) - 0x100;
}

int dp4a_reference(uint32_t a, uint32_t b, int c) {
    int64_t sum = c;
    for (int lane = 0; lane < 4; ++lane) sum += signed_byte(a, lane) * signed_byte(b, lane);
    return static_cast<int32_t>(static_cast<uint32_t>(sum));
}

uint32_t byte_sub_reference(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane)
        out |= ((((a >> (lane * 8)) & 0xffu) - ((b >> (lane * 8)) & 0xffu)) & 0xffu) << (lane * 8);
    return out;
}

uint32_t signed_saturating_sub_reference(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane) {
        int value = signed_byte(a, lane) - signed_byte(b, lane);
        if (value < -128) value = -128;
        if (value > 127) value = 127;
        out |= (static_cast<uint32_t>(value) & 0xffu) << (lane * 8);
    }
    return out;
}

uint32_t not_equal_reference(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane)
        if (((a >> (lane * 8)) & 0xffu) != ((b >> (lane * 8)) & 0xffu)) out |= 0xffu << (lane * 8);
    return out;
}

}  // namespace

int main() {
    int device = 0;
    CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties{};
    CHECK(hipGetDeviceProperties(&properties, device));
    if (properties.warpSize != kLanes) {
        std::fprintf(stderr, "expected wave32, got wave%d\n", properties.warpSize);
        return 1;
    }

    int* device_integers = nullptr;
    float* device_float_shuffle = nullptr;
    double* device_double_shuffle = nullptr;
    unsigned* device_ballot = nullptr;
    uint32_t* device_dot_inputs = nullptr;
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_integers), kLanes * kIntegerResults * sizeof(int)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_float_shuffle), kLanes * 4 * sizeof(float)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_double_shuffle), kLanes * sizeof(double)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_ballot), sizeof(unsigned)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_dot_inputs), kLanes * 2 * sizeof(uint32_t)));

    uint32_t dot_inputs[kLanes * 2]{};
    for (int lane = 0; lane < kLanes; ++lane) {
        dot_inputs[lane * 2] = 0x80ff017fu ^ (0x01010101u * static_cast<uint32_t>(lane));
        dot_inputs[lane * 2 + 1] = 0x0203fe81u + (0x11111111u * static_cast<uint32_t>(lane));
    }
    CHECK(hipMemcpy(device_dot_inputs, dot_inputs, sizeof(dot_inputs), hipMemcpyHostToDevice));

    hipLaunchKernelGGL(intrinsic_probe, dim3(1), dim3(kLanes), 0, 0,
                       device_integers, device_float_shuffle, device_double_shuffle, device_ballot, device_dot_inputs);
    CHECK(hipDeviceSynchronize());

    int integers[kLanes * kIntegerResults]{};
    float float_shuffle[kLanes * 4]{};
    double double_shuffle[kLanes]{};
    unsigned ballot = 0;
    CHECK(hipMemcpy(integers, device_integers, sizeof(integers), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(float_shuffle, device_float_shuffle, sizeof(float_shuffle), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(double_shuffle, device_double_shuffle, sizeof(double_shuffle), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(&ballot, device_ballot, sizeof(ballot), hipMemcpyDeviceToHost));

    constexpr uint32_t a = 0x80ff017fu, b = 0x0203fe81u;
    const uint32_t expected_integer[6] = {
        static_cast<uint32_t>(dp4a_reference(a, b, 7)),
        static_cast<uint32_t>(dp4a_reference(0x7f7f7f7fu, 0x7f7f7f7fu, std::numeric_limits<int>::max())),
        byte_sub_reference(0x00ff0102u, 0x01010103u),
        byte_sub_reference(0x00000000u, 0x01020304u),
        signed_saturating_sub_reference(0x807f0080u, 0x017f0180u),
        not_equal_reference(0x00ff0102u, 0x01010103u),
    };
    bool ok = ballot == 0x55555555u;
    for (int lane = 0; lane < kLanes; ++lane) {
        for (int i = 0; i < 6; ++i)
            ok = ok && static_cast<uint32_t>(integers[lane * kIntegerResults + i]) == expected_integer[i];
        ok = ok && static_cast<uint32_t>(integers[lane * kIntegerResults + 6]) ==
                     static_cast<uint32_t>(dp4a_reference(dot_inputs[lane * 2], dot_inputs[lane * 2 + 1],
                                                          0x7fffffff - lane));
        ok = ok && integers[lane * kIntegerResults + 7] ==
                     64 * static_cast<int>(dot_inputs[(lane ^ 1) * 2] & 255u) + 2016;
        for (int alias = 0; alias < 2; ++alias)
            ok = ok && static_cast<uint32_t>(integers[lane * kIntegerResults + 8 + alias]) ==
                static_cast<uint32_t>(dp4a_reference(dot_inputs[lane * 2], dot_inputs[lane * 2 + 1],
                    static_cast<int>(dot_inputs[lane * 2 + alias])));
        ok = ok && float_shuffle[lane * 4 + 0] == static_cast<float>(lane ^ 1);
        const int down = lane % 8 < 4 ? lane + 4 : lane;
        ok = ok && float_shuffle[lane * 4 + 1] == static_cast<float>(down);
        ok = ok && float_shuffle[lane * 4 + 2] == static_cast<float>(lane == 0 ? 0 : lane - 1);
        ok = ok && float_shuffle[lane * 4 + 3] == 0.0f;
        ok = ok && double_shuffle[lane] == static_cast<double>(lane ^ 1) + 0.25;
    }

    // register butterflies against ds_bpermute: two input sets (finite with signed zeros and denormals; then NaNs
    // and infinities), every lane pattern
    uint32_t xor_inputs[2][kLanes]{};
    {
        const uint32_t finite[] = {0x80000000u, 0x00000000u, 0x00000001u, 0x807fffffu, 0x3f800000u, 0xbf800000u,
                                   0x7f7fffffu, 0x34000000u, 0xb3800000u, 0x00800000u};
        const uint32_t special[] = {0x7fc00001u, 0xffc12345u, 0x7f800001u, 0x7f800000u, 0xff800000u, 0x80000000u};
        uint32_t state = 0x2545f491u;
        for (int lane = 0; lane < kLanes; ++lane) {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            // random finite floats of moderate exponent, so the sums round
            const uint32_t random = (state & 0x807fffffu) | ((0x70u + (state >> 27)) << 23);
            xor_inputs[0][lane] = lane < 10 ? finite[lane] : random;
            xor_inputs[1][lane] = lane % 5 == 0 && lane / 5 < 6 ? special[lane / 5] : random;
        }
    }
    uint32_t* device_xor_inputs = nullptr;
    uint32_t* device_xor_patterns = nullptr;
    uint32_t* device_xor_results = nullptr;
    const size_t xor_result_words = static_cast<size_t>(kXorPatternCount) * 2 * kLanes * kXorPerLane;
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_xor_inputs), sizeof(xor_inputs[0])));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_xor_patterns), sizeof(kXorPatterns)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_xor_results), xor_result_words * sizeof(uint32_t)));
    CHECK(hipMemcpy(device_xor_patterns, kXorPatterns, sizeof(kXorPatterns), hipMemcpyHostToDevice));
    static uint32_t xor_results[kXorPatternCount * 2 * kLanes * kXorPerLane];
    bool xor_same = true, xor_hip_zero_reads = true;
    const int kXorMaxReports = std::getenv("STRATA_XOR_REPORT_ALL") ? 1 << 30 : 64;
    int xor_reports = 0;
    for (int set = 0; set < 2; ++set) {
        CHECK(hipMemcpy(device_xor_inputs, xor_inputs[set], sizeof(xor_inputs[set]), hipMemcpyHostToDevice));
        hipLaunchKernelGGL(xor_probe, dim3(kXorPatternCount), dim3(kLanes), 0, 0,
                           device_xor_inputs, device_xor_patterns, device_xor_results);
        CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(xor_results, device_xor_results, sizeof(xor_results), hipMemcpyDeviceToHost));
        for (int p = 0; p < kXorPatternCount; ++p) {
            const uint32_t pattern = kXorPatterns[p];
            for (int lane = 0; lane < kLanes; ++lane) {
                const uint32_t* fast = xor_results + (static_cast<size_t>(p) * 2 * kLanes + lane) * kXorPerLane;
                const uint32_t* hip = fast + kLanes * kXorPerLane;
                const bool active = (pattern >> lane) & 1u;
                for (int k = 0; k < kXorLaneProbes; ++k) {
                    if (fast[k] != hip[k] || (!active && fast[k] != kXorUnwritten)) {
                        if (xor_reports < kXorMaxReports) {
                            char what[96];
                            xor_describe(k, what, sizeof(what));
                            std::fprintf(stderr,
                                         "  register != bpermute: set %d, %s, pattern 0x%08x, lane %d: "
                                         "register 0x%08x, bpermute 0x%08x\n",
                                         set, what, pattern, lane, fast[k], hip[k]);
                        }
                        ++xor_reports;
                        xor_same = false;
                    }
                    if (!active) continue;
                    // the lane HIP's ds_bpermute reads: lane ^ mask (the width cases keep it in the segment), or
                    // lane + delta inside the width segment and the lane itself past it; 0 when that lane is inactive
                    static const int width_masks[kXorWidthCases] = {1, 4, 8};
                    int source;
                    if (k < kXorMasks * kXorTypes) {
                        source = lane ^ (k / kXorTypes + 1);
                    } else if (k < kXorMasks * kXorTypes + kXorWidthCases) {
                        source = lane ^ width_masks[k - kXorMasks * kXorTypes];
                    } else if (k < kXorMasks * kXorTypes + kXorWidthCases + kDownCases) {
                        const int c = k - kXorMasks * kXorTypes - kXorWidthCases;
                        const int delta = c < 16 ? c + 1 : kDownNarrow[c - 16][0];
                        const int width = c < 16 ? 32 : kDownNarrow[c - 16][1];
                        source = (lane & (width - 1)) + delta < width ? lane + delta : lane;
                    } else {   // 64-bit: word k & 1 of case c
                        const int c = (k - kXorMasks * kXorTypes - kXorWidthCases - kDownCases) / 2;
                        const int v = kWideSpec[c][1];
                        source = kWideSpec[c][0] == 0 ? lane ^ v : (lane + v < 32 ? lane + v : lane);
                    }
                    const bool wide_word = k >= kXorMasks * kXorTypes + kXorWidthCases + kDownCases;
                    const bool high_word = wide_word && ((k - kXorMasks * kXorTypes - kXorWidthCases - kDownCases) & 1);
                    const uint32_t value = xor_inputs[set][source] ^ (high_word ? kWideHigh : 0u);
                    const uint32_t expected = ((pattern >> source) & 1u) ? value : 0u;
                    if (hip[k] != expected) {
                        if (xor_reports < kXorMaxReports) {
                            char what[96];
                            xor_describe(k, what, sizeof(what));
                            std::fprintf(stderr,
                                         "  bpermute != model: set %d, %s, pattern 0x%08x, lane %d (source %d, %s): "
                                         "bpermute 0x%08x, model 0x%08x, register 0x%08x\n",
                                         set, what, pattern, lane, source,
                                         ((pattern >> source) & 1u) ? "active" : "inactive", hip[k], expected, fast[k]);
                        }
                        ++xor_reports;
                        xor_hip_zero_reads = false;
                    }
                }
                if (pattern != 0xffffffffu) continue;
                for (int k = kXorLaneProbes; k < kXorPerLane; ++k) {
                    if (fast[k] == hip[k] || (set == 1 && xor_is_nan(fast[k]) && xor_is_nan(hip[k]))) continue;
                    if (xor_reports < kXorMaxReports) {
                        char what[96];
                        xor_describe(k, what, sizeof(what));
                        std::fprintf(stderr, "  register != bpermute: set %d, %s, lane %d: register 0x%08x, "
                                     "bpermute 0x%08x\n", set, what, lane, fast[k], hip[k]);
                    }
                    ++xor_reports;
                    xor_same = false;
                }
            }
        }
    }
    CHECK(hipFree(device_xor_results));
    CHECK(hipFree(device_xor_patterns));
    CHECK(hipFree(device_xor_inputs));
    if (!xor_hip_zero_reads)
        std::fprintf(stderr, "ds_bpermute: not the expected lane / 0 from an inactive source lane\n");
    if (!xor_same) std::fprintf(stderr, "__shfl_xor_sync / __shfl_down_sync in registers differ from ds_bpermute\n");
    ok = ok && xor_same && xor_hip_zero_reads;

    uint32_t perm_inputs[kPermCases * 3]{};
    uint32_t state = 0x9e3779b9u;
    for (uint32_t& v : perm_inputs) {
        state ^= state << 13; state ^= state >> 17; state ^= state << 5;
        v = state;
    }
    uint32_t* device_perm_inputs = nullptr;
    uint32_t* device_perm_results = nullptr;
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_perm_inputs), sizeof(perm_inputs)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_perm_results), kPermCases * kPermResults * sizeof(uint32_t)));
    CHECK(hipMemcpy(device_perm_inputs, perm_inputs, sizeof(perm_inputs), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(byte_perm_probe, dim3(kPermCases / 256), dim3(256), 0, 0, device_perm_inputs, device_perm_results);
    CHECK(hipDeviceSynchronize());
    uint32_t perm_results[kPermCases * kPermResults]{};
    CHECK(hipMemcpy(perm_results, device_perm_results, sizeof(perm_results), hipMemcpyDeviceToHost));
    for (int i = 0; i < kPermCases; ++i) {
        const uint32_t x = perm_inputs[3 * i], y = perm_inputs[3 * i + 1], s = perm_inputs[3 * i + 2];
        const uint32_t* r = perm_results + kPermResults * i;
        ok = ok && r[0] == byte_perm_reference(x, y, s);
        ok = ok && r[1] == byte_sub_reference(x, y);
        ok = ok && r[2] == signed_saturating_sub_reference(x, y);
        ok = ok && r[3] == not_equal_reference(x, x ^ (s & 0xff00ff00u));
    }
    CHECK(hipFree(device_perm_results));
    CHECK(hipFree(device_perm_inputs));

    CHECK(hipFree(device_ballot));
    CHECK(hipFree(device_dot_inputs));
    CHECK(hipFree(device_double_shuffle));
    CHECK(hipFree(device_float_shuffle));
    CHECK(hipFree(device_integers));
    if (!ok) {
        std::fprintf(stderr, "HIP intrinsic parity failed (ballot 0x%08x)\n", ballot);
        return 1;
    }
    std::puts("HIP intrinsics parity OK: dynamic signed dot4/overflow, byte permute, packed integer boundaries, wave32 shuffles, shared-memory exchange, ballot and sleep");
    return 0;
}
