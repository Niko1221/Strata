#pragma once

// CUDA device intrinsics used by Strata kernels on supported wave32 HIP targets.
// This header is included only from the HIP cuda_runtime compatibility shim.
#if defined(__HIPCC__)
#include <hip/hip_version.h>

#include <cstdint>

#include "dp4a_rdna1.hpp"

namespace strata::hip_compat {

__device__ __forceinline__ int signed_byte(uint32_t word, int lane) {
    const unsigned value = (word >> (lane * 8)) & 0xffu;
    return value < 0x80u ? static_cast<int>(value) : static_cast<int>(value) - 0x100;
}

// CUDA's signed __dp4a: four signed byte products accumulated modulo 2^32.
__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
     defined(__gfx1151__) || defined(__gfx1200__) || \
     defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_sudot4)
    // RDNA3 and RDNA4 expose the signed/unsigned dot4 form (v_dot4_i32_iu8). Mark
    // both packed operands signed to preserve CUDA __dp4a semantics; keep the
    // portable path for other HIP compilers/targets.
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)) && __has_builtin(__builtin_amdgcn_sdot4)
    // RDNA2 has no sudot4 (that is gfx11+), but it has the plain signed v_dot4_i32_i8 (dot1-insts): the same
    // signed x signed byte products accumulated modulo 2^32, no clamp.
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif (defined(__gfx1012__) || (defined(__gfx1010__) && !defined(STRATA_AMD_COMMUNITY_DOT_OFF))) && \
    !defined(STRATA_GFX1012_PORTABLE_DOT)
    // RDNA1 has no native signed dot4 (gfx1010 has no dot instructions at all). SDWA selects and sign-extends byte
    // operands directly, avoiding separate shift/mask/sign-extension work.  gfx1010 takes this since #4855 (Keoian; no card here
    // runs it): the community switch, cmake -DSTRATA_AMD_COMMUNITY_TUNING=OFF, defines STRATA_AMD_COMMUNITY_DOT_OFF and
    // gfx1010 gets the portable loop again (strata/core/amd_community.hpp).
    // same modulo-2^32 accumulation contract as the other branches (hip_compat/dp4a_rdna1.hpp, no dot instruction).
    return strata::hip_compat::dp4a_rdna1(a, b, c);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
#pragma unroll
    for (int lane = 0; lane < 4; ++lane)
        sum += static_cast<uint32_t>(signed_byte(ua, lane) * signed_byte(ub, lane));
    return static_cast<int>(sum);
#endif
}

// CUDA's __byte_perm (default mode): result byte i is byte s.nibble[i] & 7 of the pair {y:x}, x the low word.
// HIP's own version indexes a byte array in private memory, which becomes scratch traffic in the i-quant table
// lookups; v_perm_b32 is the same selection in one instruction (selector bytes 0-3 pick from its second
// operand, 4-7 from its first), so the nibble selector is spread to bytes and masked to 0-7.
__device__ __forceinline__ uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint32_t sel = (s & 0x7u) | ((s & 0x70u) << 4) | ((s & 0x700u) << 8) | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}

// The packed byte operations below work on all four lanes at once (SWAR, Hacker's Delight 2-18): gfx11/gfx12 have
// no packed 8-bit subtract, and a per-lane loop costs the Q3_K/Q6_K dots and the i-quant sign expansion several
// times the instructions.  kHigh is each lane's top bit.
constexpr uint32_t kHigh = 0x80808080u;

// CUDA's packed byte subtract wraps independently in each unsigned byte lane: subtract the low seven bits with the
// minuend's top bit forced on (so no borrow crosses a lane), then fix each top bit by XOR.
__device__ __forceinline__ int vsub4(int a, int b) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    return static_cast<int>(((ua | kHigh) - (ub & ~kHigh)) ^ ((ua ^ ~ub) & kHigh));
}

// CUDA's packed signed-byte saturating subtract: the wrapping difference, and in each lane that overflowed (operand
// signs differ and the result's sign differs from the minuend's) the bound on the minuend's side, 0x7f or 0x80.
__device__ __forceinline__ int vsubss4(int a, int b) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    const uint32_t d = static_cast<uint32_t>(vsub4(a, b));
    const uint32_t overflow = (ua ^ ub) & (ua ^ d) & kHigh;
    const uint32_t mask = (overflow >> 7) * 0xffu;
    const uint32_t bound = 0x7f7f7f7fu + ((ua & kHigh) >> 7);
    return static_cast<int>((d & ~mask) | (bound & mask));
}

// CUDA's four-lane byte compare, returning 0xff for each unequal lane and 0 otherwise: a lane of a ^ b is nonzero
// when its low seven bits carry into the top bit on adding 0x7f, or its top bit is already set.
__device__ __forceinline__ int vcmpne4(int a, int b) {
    const uint32_t t = static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b);
    const uint32_t nonzero = (((t & ~kHigh) + ~kHigh) | t) & kHigh;
    return static_cast<int>((nonzero >> 7) * 0xffu);
}

// CUDA's mask argument describes participating lanes. The current kernel set uses full
// wave32 masks; reject future partial-mask use instead of silently dropping its semantics.
__device__ __forceinline__ void require_full_wave_mask(uint32_t mask) {
    if (mask != 0xffffffffu) __builtin_trap();
}

// Older HIP has no __syncwarp. A wave barrier alone does not order memory.
// Release/acquire fences cover the shared-memory exchange used by attention.
#if HIP_VERSION_MAJOR < 7
__device__ __forceinline__ void syncwarp(uint32_t mask = 0xffffffffu) {
    require_full_wave_mask(mask);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
#endif

// RDNA2 (gfx103x): a shuffle with a constant lane mask moves its 32-bit value in registers instead of through the
// LDS crossbar.  __shfl_xor is ds_bpermute (index self ^ lane_mask, kept inside the width segment): every step is an
// LDS round trip waited on with lgkmcnt, and a 32-lane butterfly is five of them in a dependent chain.  The same
// lane read is one VALU instruction:
//  - lane_mask 1..15: DPP row_xmask:M (dpp_ctrl 0x160 | M), lane l reads (l & ~15) | ((l & 15) ^ M) = l ^ M;
//  - lane_mask 16: v_permlanex16_b32 with the identity selectors (0x76543210, 0xfedcba98): lane l of one 16-lane
//    row reads lane l of the other row = l ^ 16.
// It reads the lane the bpermute reads: for lane_mask < width (width a power of two <= 32) self ^ lane_mask stays in
// the width segment, so HIP's range check never fires.  The bits are moved, never converted.  A source lane that is
// inactive: ds_bpermute returns 0 for it (ISA: a src_lane that selects a disabled thread returns zero); DPP with FI = 0
// (update_dpp has no FI bit) and v_permlanex16 with fi = false treat it as invalid and, bound_ctrl off, keep `old`,
// which is 0 here - the same 0 for a caller in divergent code.  float / int / unsigned move in one exchange; double and
// the 64-bit integers as two 32-bit halves, as HIP splits them into two ds_bpermutes (a 0 from an inactive source is
// then 0 in both halves, as before); struct and 16-bit shuffles keep HIP's code.  Only when lane_mask and width are
// compile-time constants after inlining and unrolling (__builtin_constant_p becomes llvm.is.constant, folded after the
// unroller); everything else, and every other target, is HIP's __shfl_xor unchanged.  The caller's arithmetic on the
// moved value is its own code, so pairing order and operand order stay as written.
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
#define STRATA_HIP_XOR_IN_REGISTERS 1
template <typename T>
constexpr bool kRegisterShuffle = __is_same(T, float) || __is_same(T, int) || __is_same(T, unsigned) ||
                                  __is_same(T, double) || __is_same(T, long) || __is_same(T, unsigned long) ||
                                  __is_same(T, long long) || __is_same(T, unsigned long long);
// `move` applied to each 32-bit word of `value` (HIP's own word split for 64-bit types: low word, then high word)
template <typename T, typename Move>
__device__ __forceinline__ T move_words(T value, Move move) {
    if constexpr (sizeof(T) == 4) {
        return __builtin_bit_cast(T, move(__builtin_bit_cast(int, value)));
    } else {
        static_assert(sizeof(T) == 8, "32- and 64-bit types only");
        struct Words {
            int lo, hi;
        };
        Words w = __builtin_bit_cast(Words, value);
        w.lo = move(w.lo);
        w.hi = move(w.hi);
        return __builtin_bit_cast(T, w);
    }
}

template <int M>
__device__ __forceinline__ int xor_lane_rdna2(int x) {
    static_assert(M >= 1 && M <= 16, "row_xmask covers 1..15, permlanex16 covers 16");
    if constexpr (M == 16) return __builtin_amdgcn_permlanex16(0, x, 0x76543210, 0xfedcba98, false, false);
    else return __builtin_amdgcn_update_dpp(0, x, 0x160 | M, 0xf, 0xf, false);
}

// The register exchange for a lane mask known at the call site; false (and `out` untouched) where it does not apply.
// Separate from shfl_xor_sync so the HIP intrinsics test can compare it lane for lane with the ds_bpermute shuffle.
template <typename T>
__device__ __forceinline__ bool xor_in_registers(T value, int lane_mask, int width, T& out) {
    if constexpr (kRegisterShuffle<T>) {
        if (__builtin_constant_p(lane_mask) && __builtin_constant_p(width) && width >= 2 && width <= 32 &&
            (width & (width - 1)) == 0 && lane_mask >= 1 && lane_mask < width) {
            switch (lane_mask) {
#define STRATA_XOR_CASE(m) \
    case m: out = move_words(value, [](int x) { return xor_lane_rdna2<m>(x); }); return true;
                STRATA_XOR_CASE(1) STRATA_XOR_CASE(2) STRATA_XOR_CASE(3) STRATA_XOR_CASE(4)
                STRATA_XOR_CASE(5) STRATA_XOR_CASE(6) STRATA_XOR_CASE(7) STRATA_XOR_CASE(8)
                STRATA_XOR_CASE(9) STRATA_XOR_CASE(10) STRATA_XOR_CASE(11) STRATA_XOR_CASE(12)
                STRATA_XOR_CASE(13) STRATA_XOR_CASE(14) STRATA_XOR_CASE(15) STRATA_XOR_CASE(16)
#undef STRATA_XOR_CASE
                default: return false;
            }
        }
    }
    return false;
}
#endif

template <typename T>
__device__ __forceinline__ T shfl_xor_sync(uint32_t mask, T value, int lane_mask, int width = 32) {
    require_full_wave_mask(mask);
#if defined(STRATA_HIP_XOR_IN_REGISTERS)
    T moved;
    if (xor_in_registers(value, lane_mask, width, moved)) return moved;
#endif
    return __shfl_xor(value, lane_mask, width);
}

#if defined(STRATA_HIP_XOR_IN_REGISTERS)
// __shfl_down in registers (gfx103x), for a delta and width known at the call site.  HIP's rule: lane l reads lane
// l + delta when (l mod width) + delta < width, else its own value (ds_bpermute of its own index).  The register
// form computes every candidate in full EXEC, then selects per lane (v_cndmask, no branch around the exchanges):
//  - in_row: DPP row_shl:D (dpp_ctrl 0x100 | D), lane l reads l + D when (l & 15) + D < 16, else old = 0;
//  - cross (width 32 only): v_permlanex16 with selector nibble i = (i + D) & 15, lane l of row 0 reads lane
//    (l + D) - 16 of row 1 = l + D; used for the lanes 16 - D .. 15, the reads that cross into row 1;
//  - the lane's own value where (l mod width) + D >= width.
// For a power-of-two width <= 16, (l mod width) + D < width implies (l & 15) + D < 16, so in_row covers every read.
// Inactive source lanes: both exchanges keep old = 0, the ds_bpermute value; the own-value lanes read themselves.
// The same types as above (64-bit ones as two halves), under the same compile-time condition.
constexpr uint32_t down_x16_selector(int delta, int first) {
    uint32_t s = 0;
    for (int i = 0; i < 8; ++i) s |= static_cast<uint32_t>((first + i + delta) & 15) << (4 * i);
    return s;
}
template <int D>
__device__ __forceinline__ int down_lane_rdna2(int x, int width) {
    static_assert(D >= 1 && D <= 16, "row_shl covers 1..15, permlanex16 covers 16");
    const int lane = static_cast<int>(__lane_id());
    const bool own = (lane & (width - 1)) + D >= width;
    if constexpr (D == 16) {
        const int cross = __builtin_amdgcn_permlanex16(0, x, 0x76543210, 0xfedcba98, false, false);
        return own ? x : cross;   // width 32: lanes 0..15 read l + 16, lanes 16..31 themselves
    } else {
        const int in_row = __builtin_amdgcn_update_dpp(0, x, 0x100 | D, 0xf, 0xf, false);
        if (width <= 16) return own ? x : in_row;
        const int cross = __builtin_amdgcn_permlanex16(0, x, static_cast<int>(down_x16_selector(D, 0)),
                                                       static_cast<int>(down_x16_selector(D, 8)), false, false);
        return own ? x : ((lane & 15) + D >= 16 ? cross : in_row);
    }
}

template <typename T>
__device__ __forceinline__ bool down_in_registers(T value, unsigned delta, int width, T& out) {
    if constexpr (kRegisterShuffle<T>) {
        if (__builtin_constant_p(delta) && __builtin_constant_p(width) && width >= 2 && width <= 32 &&
            (width & (width - 1)) == 0 && delta >= 1u && delta < static_cast<unsigned>(width)) {
            switch (delta) {
#define STRATA_DOWN_CASE(d) \
    case d: out = move_words(value, [width](int x) { return down_lane_rdna2<d>(x, width); }); return true;
                STRATA_DOWN_CASE(1) STRATA_DOWN_CASE(2) STRATA_DOWN_CASE(3) STRATA_DOWN_CASE(4)
                STRATA_DOWN_CASE(5) STRATA_DOWN_CASE(6) STRATA_DOWN_CASE(7) STRATA_DOWN_CASE(8)
                STRATA_DOWN_CASE(9) STRATA_DOWN_CASE(10) STRATA_DOWN_CASE(11) STRATA_DOWN_CASE(12)
                STRATA_DOWN_CASE(13) STRATA_DOWN_CASE(14) STRATA_DOWN_CASE(15) STRATA_DOWN_CASE(16)
#undef STRATA_DOWN_CASE
                default: return false;
            }
        }
    }
    return false;
}
#endif

template <typename T>
__device__ __forceinline__ T shfl_down_sync(uint32_t mask, T value, unsigned delta, int width = 32) {
    require_full_wave_mask(mask);
#if defined(STRATA_HIP_XOR_IN_REGISTERS)
    T moved;
    if (down_in_registers(value, delta, width, moved)) return moved;
#endif
    return __shfl_down(value, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_up_sync(uint32_t mask, T value, unsigned delta, int width = 32) {
    require_full_wave_mask(mask);
    return __shfl_up(value, delta, width);
}

template <typename T>
__device__ __forceinline__ T shfl_sync(uint32_t mask, T value, int source_lane, int width = 32) {
    require_full_wave_mask(mask);
    return __shfl(value, source_lane, width);
}

__device__ __forceinline__ unsigned ballot_sync(uint32_t mask, int predicate) {
    require_full_wave_mask(mask);
    return static_cast<unsigned>(__ballot(predicate));
}

}  // namespace strata::hip_compat

#define __dp4a(a, b, c) (::strata::hip_compat::dp4a((a), (b), (c)))
#define __byte_perm(x, y, s) (::strata::hip_compat::byte_perm((x), (y), (s)))
#define __vsub4(a, b) (::strata::hip_compat::vsub4((a), (b)))
#define __vsubss4(a, b) (::strata::hip_compat::vsubss4((a), (b)))
#define __vcmpne4(a, b) (::strata::hip_compat::vcmpne4((a), (b)))
#define __shfl_xor_sync(...) (::strata::hip_compat::shfl_xor_sync(__VA_ARGS__))
#define __shfl_down_sync(...) (::strata::hip_compat::shfl_down_sync(__VA_ARGS__))
#define __shfl_up_sync(...) (::strata::hip_compat::shfl_up_sync(__VA_ARGS__))
#define __shfl_sync(...) (::strata::hip_compat::shfl_sync(__VA_ARGS__))
#define __ballot_sync(mask, predicate) (::strata::hip_compat::ballot_sync((mask), (predicate)))
#if HIP_VERSION_MAJOR < 7
#define __syncwarp(...) (::strata::hip_compat::syncwarp(__VA_ARGS__))
#endif
// AMD's sleep instruction accepts only 0..15; the synchronization loops use it as a
// backoff hint, so use its smallest portable delay independently of CUDA cycle counts.
#define __nanosleep(cycles) __builtin_amdgcn_s_sleep(1)

#endif  // defined(__HIPCC__)
