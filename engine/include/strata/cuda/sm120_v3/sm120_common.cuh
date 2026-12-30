#pragma once
// sm120_common.cuh — what every Wave-2 kernel for NVIDIA Blackwell (sm_120 / sm_120a) shares.
//
// Production code: needs only the CUDA toolkit, reads no environment variable, defines no macro.
//   * card classification (tier, SM count, memory)                    classify_card(), query_card()
//   * PDL: griddepcontrol helpers with the orders that are safe       pdl_*()
//   * 16-byte streaming loads, integer dot products, float <-> int without F2I or I2F
//   * the activation and expert-list layouts that kernels hand to each other
//   * launch() with PDL and dynamic shared memory
//
// Rules this file encodes: no __float2int_rn, lrintf or (int) casts of floats in kernels (FP32 to INT32 is slow: NVIDIA lists 2
// results per clock and SM, a test on two cards gave about 21, against 61 for round_to_int); no L2 persistence window; no __restrict__ on anything the previous kernel may still be writing.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef STRATA_SM120_V3_EXPECT
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_SM120_V3_EXPECT(expr, val) __builtin_expect((expr), (val))
#else
#define STRATA_SM120_V3_EXPECT(expr, val) (expr)
#endif
#endif

#ifndef STRATA_V3_LIKELY
#define STRATA_V3_LIKELY(x)   STRATA_SM120_V3_EXPECT(!!(x), 1)
#define STRATA_V3_UNLIKELY(x) STRATA_SM120_V3_EXPECT(!!(x), 0)
#endif

namespace strata::cuda::sm120_v3 {

// ============================================================================
// Card
// ============================================================================
enum class Tier : unsigned char { BW_BIG, BW_MID, BW_SMALL };

struct Card {
    Tier tier = Tier::BW_SMALL;
    int sm_count = 0;
    int vram_gb = 0;  // marketing size: 8, 12, 16, 24, 32, 48, 64, 96, 128
    int l2_bytes = 0;
    int cc_minor = 0;
    bool integrated = false;
    bool is_gb10 = false;
    bool is_laptop = false;  // disambiguates RTX 5070 Laptop (36 SM / 8 GB) from desktop RTX 5060 Ti 8 GB
};

inline bool is_gb10_device(int major, int minor, bool integrated) noexcept {
    return (major == 12 && minor == 1) || (major == 12 && integrated);
}

inline bool is_gb10(const Card& c) noexcept { return c.is_gb10 || c.integrated || c.cc_minor == 1; }

inline Card classify_card(int sm_count, std::size_t memory_bytes, int l2_bytes,
                          bool integrated = false, int cc_minor = 0, bool is_laptop = false) {
    Card c;
    c.sm_count = sm_count;
    c.l2_bytes = l2_bytes;
    c.cc_minor = cc_minor;
    c.integrated = integrated;
    c.is_gb10 = integrated || (cc_minor == 1);
    c.is_laptop = is_laptop;
    const double gib = static_cast<double>(memory_bytes) / (1024.0 * 1024.0 * 1024.0);
    c.vram_gb = 128;
    for (int size : {8, 12, 16, 24, 32, 48, 64, 96, 128}) {
        if (gib <= size + 0.01) {
            c.vram_gb = size;
            break;
        }
    }
    if (is_gb10(c)) {
        c.tier = Tier::BW_SMALL;
    } else {
        c.tier = sm_count >= 140 || (gib >= 28.0 && sm_count >= 80) ? Tier::BW_BIG : sm_count >= 64 ? Tier::BW_MID : Tier::BW_SMALL;
    }
    return c;
}

inline cudaError_t query_card(Card* out, int device = 0) {
    cudaDeviceProp p{};
    const cudaError_t e = cudaGetDeviceProperties(&p, device);
    if (e == cudaSuccess) {
        const bool laptop = (std::strstr(p.name, "Laptop") != nullptr) ||
                            (std::strstr(p.name, "Max-Q") != nullptr) ||
                            (std::strstr(p.name, "Mobile") != nullptr);
        *out = classify_card(p.multiProcessorCount, p.totalGlobalMem, p.l2CacheSize,
                             p.integrated != 0, p.minor, laptop);
    }
    return e;
}

// ============================================================================
// Programmatic Dependent Launch
// ============================================================================
// Every kernel of a PDL chain executes the wait, also one that does not read its predecessor's output: completion is not
// transitive. Without the PDL launch attribute both instructions do nothing, so one binary serves serial and chained launches.
//
// Several kernels reading the same output of kernel A, in stream order A, B, C, ...:
//   B (first reader):    pdl_wait_fence_trigger(), then read.
//   C and later readers: __threadfence(), pdl_trigger(), read; pdl_wait() before the first store.
// The second line is only safe because of the first: when B triggers, A's output is complete. If B triggers earlier (before its own wait), every
// later reader of A's output has to wait before it reads. Measured with an early trigger in B, in several chains of three kernels: C read stale data
// in 25 of 25 runs on an RTX 5090, while on an RTX 5060 Ti the same chain gave 25 of 25 in one pass and 0 of 25 in the next. One clean test on a
// small card proves nothing here.
// Cost: the fence makes its warp wait for all of its loads under way (0.3 to 0.9 us per launch on an RTX 5090 behind the first weight loads). One
// warp per block is enough, because further triggers of a block have no effect: let a warp without loads under way run
// pdl_wait_fence_trigger() and the others pdl_wait(). In a launch without the PDL attribute everything in front has completed: trigger first,
// without a fence.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait_fence_trigger() {
    pdl_wait();
    __threadfence();
    pdl_trigger();
}

// ============================================================================
// Loads
// ============================================================================
// ld.global.cs.v4.u32. The address must be a multiple of 16. Use it for weights and KV pages that are read once.
__device__ __forceinline__ uint4 load_stream16(const void* p) { return __ldcs(static_cast<const uint4*>(p)); }

// ============================================================================
// Conversions without F2I / I2F
// ============================================================================
constexpr float kRoundBias = 12582912.0f;            // 1.5 * 2^23
constexpr std::uint32_t kRoundBiasBits = 0x4B400000u;

// Nearest integer, ties to even, for |v| < 2^22.
__device__ __forceinline__ int round_to_int(float v) { return __float_as_int(v + kRoundBias) - static_cast<int>(kRoundBiasBits); }

// Four floats, each already within [-127, 127], rounded to int8 and packed (a in the low byte): four adds and three PRMTs.
__device__ __forceinline__ std::uint32_t round_pack_s8x4(float a, float b, float c, float d) {
    const std::uint32_t ab = __byte_perm(__float_as_uint(a + kRoundBias), __float_as_uint(b + kRoundBias), 0x0040);
    const std::uint32_t cd = __byte_perm(__float_as_uint(c + kRoundBias), __float_as_uint(d + kRoundBias), 0x0040);
    return __byte_perm(ab, cd, 0x5410);
}

// Exact int -> float for |v| < 2^22 without I2F. (I2F of a 32-bit integer runs at half the FMA rate, so this only pays when the
// add can be folded into another operation.)
__device__ __forceinline__ float small_int_to_float(int v) { return __uint_as_float(kRoundBiasBits + static_cast<std::uint32_t>(v)) - kRoundBias; }

// acc + sum of the four products of signed bytes.
__device__ __forceinline__ int dp4a_ss(std::uint32_t a, std::uint32_t b, int acc) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(acc));
    return r;
}
// a: unsigned bytes, b: signed bytes.
__device__ __forceinline__ int dp4a_us(std::uint32_t a, std::uint32_t b, int acc) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(acc));
    return r;
}
// a: two signed 16-bit values, b: signed bytes 0 and 1 (lo) or 2 and 3 (hi).
__device__ __forceinline__ int dp2a_lo_ss(std::uint32_t a, std::uint32_t b, int acc) {
    int r;
    asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(acc));
    return r;
}
__device__ __forceinline__ int dp2a_hi_ss(std::uint32_t a, std::uint32_t b, int acc) {
    int r;
    asm("dp2a.hi.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(acc));
    return r;
}

// ============================================================================
// Layouts that kernels hand to each other
// ============================================================================
// FP32 activations and results are flat and row-major: x[m * K + k], y[m * N + n].
//
// Q8_1 activations are flat too. For every 32 elements: x ~ scale * q, with q in [-127, 127] and scale = max|x| / 127; sum is the
// sum of the 32 q's, for weight formats that carry an offset. Row m starts at q + m * K and meta + m * (K / 32). Both arrays are
// 16-byte aligned.
constexpr int kActBlock = 32;
struct alignas(8) Q81Meta {
    float scale;
    std::int32_t sum;
};
struct ActQ81 {
    const std::int8_t* q;
    const Q81Meta* meta;
};

// The same with 16 bits: q in [-32767, 32767], scale = max|x| / 32767, sum over the 32 q's. For chains that have to stay close to an
// FP32 reference over many layers: the rounding error is about 1e-5 instead of 5e-3. Multiply with dp2a.
struct ActQ16 {
    const std::int16_t* q;
    const Q81Meta* meta;
};

// FP32 activations, x[m * K + k], 16-byte aligned. For chains that have to follow an FP32 reference exactly enough that the router picks
// the same experts in every layer: two router keys can be nearly equal, and one swapped expert costs more than all rounding errors.
struct ActF32 {
    const float* x;
};

// The active experts of one launch. ids[e] is the expert that slot e runs, written by the router. ptr[id] is where that expert's
// weights are now: resident, cached or staged. Both arrays live in device memory, so a captured graph follows them. The router may
// still be writing ids, and a staging kernel ptr, when the consumer starts under PDL: read both only after the wait.
// ids[e] < 0 means that slot e is empty: its pointer is not read, its rows of y stay as they are (sum = false), it adds nothing to a
// sum. The grid of a captured graph is fixed, so this is how one launch runs the hits and another one the misses of the same top-k.
struct ExpertList {
    const std::uint8_t* const* ptr;
    const std::int32_t* ids;
    int count;
};

// One launch that applies `count` matrices of N x K to M activation rows each. Every weight kernel of Wave 2 takes this struct, so the
// callers do not depend on the format. A dense matrix is count = 1 with `dense` set and experts.ptr = nullptr.
//   activation row of (e, m):  shared_x ? m : e * M + m        shared: gate, up, w1.  own rows per expert: down, w2.
//   sum = false:  y[(e * M + m) * N + n] = (W_e x_em)[n]
//   sum = true:   y[m * N + n] = sum over e of gate[e * M + m] * (W_e x_em)[n]
// gate may be nullptr (all ones); a token that did not pick expert e has gate 0 there. gate is an input with the same timing rules as x.
template <typename Act>
struct GroupedGemv {
    ExpertList experts;
    const std::uint8_t* dense;
    Act x;
    const float* gate;
    float* y;
    int M, N, K;
    bool shared_x, sum;
};

// ============================================================================
// Launch
// ============================================================================
// pdl: this kernel may start as soon as the kernel in front of it has triggered. smem: dynamic shared memory in bytes (static shared
// memory ends at 48 KB on this architecture; anything larger has to be dynamic).
template <typename... KArgs, typename... Args>
inline cudaError_t launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, std::size_t smem, cudaStream_t stream, bool pdl, Args... args) {
    if (smem > 0) {  // the limit covers static plus dynamic shared memory, so a small dynamic part can already need this
        const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        if (e != cudaSuccess) return e;
    }
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

}  // namespace strata::cuda::sm120_v3
