// src/kernels/cuda/hc_read.cuh - arguments, small device functions and the launch helper of the hyper-connection read in hc_read.cu.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// To be compiled like fused_gr.cu (no --use_fast_math): it repeats its divisions and roundings bit for bit.
#pragma once

#define STRATA_Q81_FASTMATH_DIV 1   // the q8_1 image divides as native_mmvq.cu does (see q8_1_finite.hpp, #3948), like fused_gr.cu
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <utility>

#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12030
#define STRATA_HC_READ_BUILD 1
#else
#define STRATA_HC_READ_BUILD 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_HC_READ_BODY 1
#else
#define STRATA_HC_READ_BODY 0   // code for older cards: empty kernels, which the host never launches
#endif

#if STRATA_HC_READ_BUILD
namespace strata::kernels::hcr {

constexpr int N = 2048, HC = 4, LR = 256, D = N * HC;   // Qwen4-35B-A3B's shape; other builds decline at the launch
constexpr bool kShape = strata::core::kCompiledGeometry.n_embd == N && strata::core::kCompiledGeometry.hc == HC && strata::core::kCompiledGeometry.hc_lr == LR;
constexpr int PR = LR + HC;        // sums a token and column chunk: 256 `down` rows, then 4 `inject` rows
constexpr int UP_BLOCKS = N / 32;  // an `up` block owns 32 columns of all four streams, i.e. whole q8_1 blocks of the result

// One read.  Token t's vector is base + t * stride (floats; q8: bytes).  part .. xn: the caller's scratch.
struct HcArgs {
    const float* R; float* R_out; const float* bo; const float* inj; const float* wn;
    const uint8_t* wd; const uint8_t* wu; const uint8_t* wi;   // the three matrices, Q8_0 blocks or bf16
    float* rs; float* inj_out; float* mixed; uint8_t* q8;
    float* part; float* ssg; float* mrs; float* mld; int8_t* mlq; float* xn;
    int sR, sRo, sbo, sinj, srs, sio, smx, sq8;
    float eps;
    int T, rows, nrg, tgr, nz, rounds;   // rows a down block, row groups, tokens a group, groups side by side, groups one after the other
    int trig;                                       // Trigger
    bool apply, has_inj, inj_bf;
};

#if defined(__CUDACC__)
#if STRATA_HC_READ_BODY
__device__ __forceinline__ void cp16(void* s, const void* g) {   // 16 bytes to shared memory in the background
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int PENDING>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(PENDING) : "memory"); }

__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
template <typename U>
__device__ __forceinline__ U* cl_at(U* p, unsigned rank) {   // the same shared address in block `rank` of the cluster
    uint64_t o;
    asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(o) : "l"((uint64_t) p), "r"(rank));
    return reinterpret_cast<U*>(o);
}
#endif

// The thread's and the block's numbers read again: a value that is needed only behind a long product must not keep a register through it.
__device__ __forceinline__ int again_t() { int r; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ int again_bx() { int r; asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ int again_by() { int r; asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(r)); return r; }

__device__ __forceinline__ float half_f(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }
// the engine's fixed order for four squares (gr_ssp4_locked)
__device__ __forceinline__ float ssp4(const float4 r) { return fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.x, r.x, __fmul_rn(r.y, r.y)))); }
__device__ __forceinline__ float rms_inv(float ss, float eps) { return rsqrtf(fmaf(ss, 1.0f / (float) N, eps)); }
// round half to even without the slow conversion; the values here are at most 127 and a rounding error, NaN gives 0 as the conversion does
__device__ __forceinline__ int rn_int(float v) { return v != v ? 0 : __float_as_int(v + 12582912.0f) - 0x4B400000; }

// One lane's value of a block of 32 low-rank values: silu, then int8 with one scale per block (gr_mid_q8_tc_q4_fast_kernel).
__device__ __forceinline__ int lo_quant(float sum, float& scale) {
    const float x = sum / (float) HC;
    const float xv = x / (1.0f + __expf(-x));
    float amax = fabsf(xv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float dx = amax * (1.0f / 127.0f);
    const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
    const int qv = dx > 0.0f ? rn_int(__fmul_rn(xv, inv)) : 0;   // (rounded first; a plain product would become an FMA with rn_int's constant)
    scale = dx;
    return max(-127, min(127, qv));
}

struct Q81Out { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81Out) == 36, "a q8_1 block");
// the q8_1 image of 32 values, one a lane (gr_q8_tail_n's arithmetic; roundf and the cast without the slow conversions)
__device__ __forceinline__ void q81_store(float xi, Q81Out* y, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float v = q81_div(xi, d), m = fabsf(v);
        if (m < 4194304.0f) {   // (NaN and huge values take the header's own way)
            float r = (m + 12582912.0f) - 12582912.0f;   // nearest, ties to even; a tie that went down goes up: half away from zero, as roundf
            if (m - r == 0.5f) r += 1.0f;
            r = r > 127.0f ? 127.0f : r;
            const int i = __float_as_int(r + 12582912.0f) - 0x4B400000;
            q = (int8_t) (v < 0.0f ? -i : i);
        } else {
            q = q8_1_quant(xi, d, amax);
        }
    }
    y->qs[lane] = q;
    if (lane == 0) y->ds = q8_1_ds(d, sum);
}

// 32 Q8_0 blocks (34 bytes each) lie side by side at `raw`; the warp takes them apart in place: the codes of block i to codes(i), aligned, its scale to scale(i).
__device__ __forceinline__ void spread32(const uint8_t* raw, uint8_t* codes, uint8_t* scale, int lane) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(raw + ((34 * lane) & ~3));
    uint32_t w[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) w[i] = p[i];
    const bool odd = (lane & 1) != 0;   // block 34 i starts in the middle of a word when i is odd
    uint32_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = odd ? w[i + 1] : __funnelshift_r(w[i], w[i + 1], 16);
    const uint32_t d = odd ? w[0] >> 16 : w[0] & 0xffffu;
    __syncwarp();   // every lane has read before one writes
    *reinterpret_cast<uint4*>(codes) = make_uint4(q[0], q[1], q[2], q[3]);
    *reinterpret_cast<uint4*>(codes + 16) = make_uint4(q[4], q[5], q[6], q[7]);
    *reinterpret_cast<uint16_t*>(scale) = (uint16_t) d;
}

// When the next kernel may start (STRATA_HC_TRIGGER).  Late: once this block's results are written and fenced.  Early: right behind this kernel's
// own wait and a fence; the next kernel then loads its weights beside this one, and it must wait itself before it touches anything else.
enum Trigger { kLate = 0, kEarly = 1, kNever = 2 };
__device__ __forceinline__ void wait_then_trigger(int trig) {
    pdl_wait();
    if (trig == kEarly) {
        __threadfence();
        pdl_trigger();
    }
}
__device__ __forceinline__ void done_trigger(int trig) {
    if (trig != kLate) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) pdl_trigger();
}

// ---- host side
inline int env_int(const char* k, int d) {
    const char* v = std::getenv(k);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) : d;
}
inline bool al16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

struct Card { int state = 0, sms = 0, smem = 0; };   // state: 0 unknown, 1 no, 2 yes
Card card_of_current_device();   // hc_read.cu

// a launch with a cluster and the PDL attribute where they apply; the error is returned and not left behind
template <typename... K, typename... A>
inline bool launch(void (*kernel)(K...), dim3 grid, int threads, size_t smem, int cluster, cudaStream_t s, A&&... args) {
    cudaLaunchAttribute at[2]{};
    int n = 0;
    if (cluster > 1) {
        at[n].id = cudaLaunchAttributeClusterDimension;
        at[n].val.clusterDim.x = (unsigned) cluster;
        at[n].val.clusterDim.y = 1;
        at[n].val.clusterDim.z = 1;
        ++n;
    }
    if (pdl_scope() && pdl_launch_ok((const void*) kernel, s)) {
        at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[n].val.programmaticStreamSerializationAllowed = 1;
        ++n;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3((unsigned) threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cfg.attrs = at;
    cfg.numAttrs = (unsigned) n;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, std::forward<A>(args)...);
    if (e != cudaSuccess) (void) cudaGetLastError();
    return e == cudaSuccess;
}

// shared memory beyond 48 KB has to be allowed once per kernel and device
template <typename F>
inline bool allow_smem(F* kernel, int bytes, bool (&done)[64]) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (done[dev]) return true;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    bool ok = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
    static const bool carve = env_int("STRATA_HC_CARVE", 0) != 0;
    if (ok && carve) ok = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&mode);
    done[dev] = ok;
    return ok;
}

// The arguments of n tokens as bases and strides; false when they do not lie at equal distances or differ where they must not.
bool pack_args(const FusedGrArgs* a, int n, float* scratch, HcArgs& h, bool& q8);   // hc_read.cu
#endif   // __CUDACC__

}  // namespace strata::kernels::hcr
#endif   // STRATA_HC_READ_BUILD
