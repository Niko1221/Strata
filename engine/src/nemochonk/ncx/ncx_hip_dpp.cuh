// ncx_hip_dpp.cuh - RDNA2 lane exchange for the warp reductions and Walsh-Hadamard transforms.
//
// HIP's __shfl_xor is ds_bpermute_b32: a trip through the LDS pipeline for every exchange. The kernels here only exchange lanes at a constant
// power-of-two distance, which gfx10.3 does in the register file (v_permlanex16 / v_permlane16). The value received is the same, so every
// result is bit-identical; a distance the compiler cannot prove constant, another width or another type keeps HIP's own path.
// Not dpp8 for the short distances: LLVM's machine sinking moves a v_mov_b32 dpp8 into a later `if (lane == 0)` that uses its result, where the
// other lanes are off and it reads nothing from them. The permlane instructions are marked convergent and stay. ncx_hip_dpp_test covers it.
// Include after the hip_compat headers. NCX_HIP_DPP=0 at compile time leaves __shfl_xor_sync alone.
#pragma once
#ifndef NCX_HIP_DPP
#define NCX_HIP_DPP 1
#endif
#if NCX_HIP_DPP && defined(STRATA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__) || \
    defined(__GFX11__) || defined(__GFX12__))
namespace ncx_dpp {
template <typename T>
__device__ __forceinline__ T shfl_xor_sync(uint32_t mask, T value, int k, int width = 32) {
    if constexpr (sizeof(T) == 4) {
        if (__builtin_constant_p(k) && __builtin_constant_p(width) && width == 32 && (k == 1 || k == 2 || k == 4 || k == 8 || k == 16)) {
            uint32_t u, r;
            __builtin_memcpy(&u, &value, 4);
            if (k == 16) r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
            else if (k == 8) r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false);
            else if (k == 4) r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false);
            else if (k == 2) r = __builtin_amdgcn_permlane16(u, u, 0x54761032u, 0xdcfe98bau, false, false);
            else r = __builtin_amdgcn_permlane16(u, u, 0x67452301u, 0xefcdab89u, false, false);
            T out;
            __builtin_memcpy(&out, &r, 4);
            return out;
        }
    }
    return ::strata::hip_compat::shfl_xor_sync(mask, value, k, width);
}
}  // namespace ncx_dpp
#undef __shfl_xor_sync
#define __shfl_xor_sync(...) (::ncx_dpp::shfl_xor_sync(__VA_ARGS__))
#endif
