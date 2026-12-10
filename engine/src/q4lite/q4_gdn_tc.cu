// src/q4lite/q4_gdn_tc.cu - see q4_gdn_tc.hpp.  The kernels are src/prefill/gdn_tc.cuh's (copied to q4_gdn_tc.cuh with the Qwen4 head pairing) at the q4_lite geometry; the preamble below is
// what src/prefill/kernels.cu gives the header (constants, cp.async helpers), and the host function is gdn_rec_tc of kernels.cu without the fused-norm variants.
#include "q4_gdn_tc.hpp"
#include "q4_bw.hpp"
#include "strata/core/q4_arch_switch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#if !defined(__HIPCC__)
#include <cuda_fp16.h>

#include "strata/core/geometry.hpp"

namespace strata::q4lite {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads,
              C = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int VPK = HV / HK;
constexpr int GCH = 32;       // tokens per chunk
constexpr int GSB = 2048;     // tokens per super-block (the prep's scratch)
constexpr int GTP = GCH + 1;  // padded T / P rows
static_assert(GCH == 32, "a lane per token of the chunk");
#define Q4_GDN_VH(qh, j) ((qh) * VPK + (j))   // Qwen4 (HF order): the value heads of key head qh are qh * VPK .. qh * VPK + VPK - 1
#define Q4_GDN_QH(vh) ((vh) / VPK)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define STRATA_GDN_CP_ASYNC 0
#else
#define STRATA_GDN_CP_ASYNC 1
#endif
__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void gdn_cp_commit() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void gdn_cp_wait_all() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}

#include "q4_gdn_tc.cuh"

template <int NTL>
void tc_set_attr(size_t smem) {
    cudaFuncSetAttribute(gdn_tc_scan_kernel<false, true, 3, NTL>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
}
void tc_set_attr_norm(size_t smem) {
    cudaFuncSetAttribute(gdn_tc_scan_kernel<true, true, 3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
}
template <int NP, int NTL>
void tc_set_attr_bw() {
    cudaFuncSetAttribute(gdn_tc_scan_kernel_bw<NP, NTL>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kTcScanSmemBw<NP, NTL>));
}

struct TcDevCaps {
    int ready = 0;
    int major = 0, sms = 0, smem = 0;
};

}  // namespace

bool gdn_tc_scan(float* state, const float* h, const float* gate, const float* beta, float* oc, int64_t T, cudaStream_t s,
                 const float* z, const float* gamma, float eps, float* y, bool* norm_done) {
    if (norm_done) *norm_done = false;
    if (T < 128) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    static TcDevCaps caps[64] = {};
    if (!caps[dev].ready) {
        int major = 0, sms = 0, smem = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        caps[dev].major = major; caps[dev].sms = sms; caps[dev].smem = smem; caps[dev].ready = 1;
    }
    const int major = caps[dev].major, sms = caps[dev].sms, smem = caps[dev].smem;
    if (major < 8 || static_cast<size_t>(smem) < kTcScanSmemSplit) return false;   // the split plan (single-buffered v / T / P) runs on every sm_80+ card
    static const int forced = [] { const char* v = std::getenv("STRATA_Q4_GDN_TC_TILES"); return v ? std::atoi(v) : 0; }();
    static const bool norm_fuse_want = strata::core::q4_arch_env_set("STRATA_Q4_GDN_TC_NORM")
        ? strata::core::q4_arch_env_on("STRATA_Q4_GDN_TC_NORM")
        : strata::core::q4_arch_flag("STRATA_Q4_M_NORM_FUSE");
    const GtcScratch sc = gdn_tc_scratch();
    if (sc.ti == nullptr) return false;
    static bool attrs[64] = {};
    if (!attrs[dev]) {
        tc_set_attr<1>(kTcScanSmemSplit);
        tc_set_attr<2>(kTcScanSmemSplit);
        tc_set_attr<4>(kTcScanSmemSplit);
        if (static_cast<size_t>(smem) >= kTcScanSmemSplitNorm) tc_set_attr_norm(kTcScanSmemSplitNorm);
        tc_set_attr_bw<3, 2>();
        tc_set_attr_bw<3, 4>();
        tc_set_attr_bw<3, 8>();
        tc_set_attr_bw<1, 2>();
        tc_set_attr_bw<1, 4>();
        tc_set_attr_bw<1, 8>();
        cudaGetLastError();
        attrs[dev] = true;
    }
    // Blackwell WY GDN path:
    //   - Default NP=3 (EXACT & FAST): uses FULL double-buffered gdn_tc_scan_kernel<false, true, 3, NTL> with NTL=4
    //     (192 CTAs = 100% SM saturation on PRO 6000 188 SMs & 5090 170 SMs vs stock's NTL=2 96 CTAs!) and NTL=2 (96 CTAs)
    //     on 5080 / 5070 Ti — full k/q cp.async overlap + 0.0 ULP exact!
    //   - Opt-in STRATA_BW_Q4_GDN_BF16=1 (NP=1) or forced NTL=8: uses compact-SMEM gdn_tc_scan_kernel_bw (27-48 KiB SMEM).
    if (bw::gdn_wy_on(dev)) {
        const bool fast_1p = bw::gdn_bf16_on(dev);
        const int prof_ntl = bw::device_profile(dev).gdn_tc_ntl;
        const int ntl_bw = (forced == 1 || forced == 2 || forced == 4 || forced == 8)
                               ? forced
                               : (prof_ntl == 8 ? 8 : (prof_ntl == 4 ? 4 : (prof_ntl == 2 ? 2 : 1)));
        for (int64_t t0 = 0; t0 < T; t0 += GSB) {
            const int nch = static_cast<int>((std::min<int64_t>(GSB, T - t0) + GCH - 1) / GCH);
            gdn_tc_prep_kernel<<<dim3(static_cast<unsigned>(nch), HK), 256, kTcPrepSmem, s>>>(h, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T);
            if (fast_1p) {
                if (ntl_bw == 8) gdn_tc_scan_kernel_bw<1, 8><<<HV * 8, (GTC_CW / 8) * 32, kTcScanSmemBw<1, 8>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T);
                else if (ntl_bw == 4) gdn_tc_scan_kernel_bw<1, 4><<<HV * 4, (GTC_CW / 4) * 32, kTcScanSmemBw<1, 4>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T);
                else gdn_tc_scan_kernel_bw<1, 2><<<HV * 2, (GTC_CW / 2) * 32, kTcScanSmemBw<1, 2>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T);
            } else if (ntl_bw == 8) {
                gdn_tc_scan_kernel_bw<3, 8><<<HV * 8, (GTC_CW / 8) * 32, kTcScanSmemBw<3, 8>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T);
            } else if (ntl_bw == 4) {
                gdn_tc_scan_kernel<false, true, 3, 4><<<HV * 4, GTC_CW * 8, kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T);
            } else if (ntl_bw == 2) {
                gdn_tc_scan_kernel<false, true, 3, 2><<<HV * 2, GTC_CW * 16, kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T);
            } else {
                gdn_tc_scan_kernel<false, true, 3, 1><<<HV, GTC_CW * 32, kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T);
            }
        }
        return true;
    }
    // value tiles a head: as many as keep the blocks in one wave on this card (a block of a tile has GTC_CW / NTL warps)
    int ntl = forced == 1 || forced == 2 || forced == 4 ? forced : (norm_fuse_want ? 1 : (sms >= 2 * HV ? 2 : 1));   // measured on a 4090 (128 SMs, 16K prompt): 1 tile 5129 tok/s, 2 tiles 5245, 4 tiles 5159
    const bool fuse_norm = norm_fuse_want && ntl == 1 && z != nullptr && gamma != nullptr && y != nullptr && static_cast<size_t>(smem) >= kTcScanSmemSplitNorm;
    for (int64_t t0 = 0; t0 < T; t0 += GSB) {
        const int nch = static_cast<int>((std::min<int64_t>(GSB, T - t0) + GCH - 1) / GCH);
        gdn_tc_prep_kernel<<<dim3(static_cast<unsigned>(nch), HK), 256, kTcPrepSmem, s>>>(h, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T);
        if (fuse_norm) gdn_tc_scan_kernel<true, true, 3, 1><<<HV, GTC_CW * 32, kTcScanSmemSplitNorm, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T, z, gamma, eps, nullptr, 0, y);
        else if (ntl == 4) gdn_tc_scan_kernel<false, true, 3, 4><<<HV * 4, GTC_CW * 8, kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T);
        else if (ntl == 2) gdn_tc_scan_kernel<false, true, 3, 2><<<HV * 2, GTC_CW * 16, kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T);
        else gdn_tc_scan_kernel<false, true, 3, 1><<<HV, GTC_CW * 32, kTcScanSmemSplit, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, oc, t0, nch, T);
    }
    if (norm_done) *norm_done = fuse_norm;
    return true;
}

}  // namespace strata::q4lite
#else   // HIP: the FP32 chunk scan stays
namespace strata::q4lite {
bool gdn_tc_scan(float*, const float*, const float*, const float*, float*, int64_t, cudaStream_t, const float*, const float*, float, float*, bool* norm_done) {
    if (norm_done) *norm_done = false;
    return false;
}
}  // namespace strata::q4lite
#endif
