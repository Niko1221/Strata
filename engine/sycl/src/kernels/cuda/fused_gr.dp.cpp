#include "b60_weight_cache.hpp"
#include "b60_layout_state.hpp"
#include "strata/kernels/q8_1_finite.hpp"
// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#define DPCT_PROFILING_ENABLED
#include <mutex>
#include "strata/kprof.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include "strata/core/geometry.hpp"
#include <unordered_map>
#include <sycl/sycl.hpp>
#ifdef STRATA_HAS_QWEN4_HC_NATIVE_BF16
#include <sycl/ext/oneapi/bfloat16.hpp>
#endif
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>
#ifdef STRATA_Q4_LITE
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#endif
#include <utility>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "../../qwen4_bmg.hpp"
#include "../../qwen4_hc.hpp"
#ifdef STRATA_Q4_LITE
#include "../qwen4_gdn_q5.hpp"
#include "strata/kqp_b70.hpp"
#endif
#include "strata/workload_trace.hpp"
#include "strata/core/emulate.hpp"
#include "strata/kernels/fused_gr.hpp"
#ifdef STRATA_Q4S_BMG_AOT
#include "strata/kernels/q4s_expert_sycl.hpp"
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>
#endif
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/fused_gr_q8.hpp"
#include "strata/kernels/fused_gr_fused.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#ifdef STRATA_Q4_LITE
#include <stdexcept>
#endif
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;         // 2560 in Flash-Next
constexpr int HC = strata::core::kCompiledGeometry.hc;           // streams
constexpr int D = N * HC;       // 10240
constexpr int LR = strata::core::kCompiledGeometry.hc_lr;         // 320
static_assert(N % 512 == 0 && LR % 64 == 0 && LR >= 256 && LR <= 512, "fused_gr: n_embd must be a multiple of 512 and hc_lr one of 256..512 in steps of 64 (the lane rule `lane < LR / 8 - 32` and the 128-column slices)");
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
#if defined(__HIPCC__)
constexpr int TILE = N / 2;            // eight-token tile fits gfx1100's 64 KiB LDS limit
#else
constexpr int TILE = N;                // xn floats per token staged at a time: 320 chunks of 8, 10 per lane (Flash-Next)
#endif
// The single-token down kernel keeps the whole normalised hidden row (D floats) in work-group local memory: static while that
// fits 48 KB (Flash-Next: 40 KB).  Beyond it (hidden 3072 and up) fused_gr_read takes the multi-token read of one token, which is
// bitwise the same read (the sliced / split kernels need 4 KB of local memory) and the default path anyway.
constexpr bool kDownXnTooBig = (size_t) D * 4 + 512 > 48 * 1024;
constexpr int TQ = TILE / 8 / 32;      // uint4 weight chunks per lane per tile
// SYCL port: the down kernel's 41 work-groups filled 15% of the B70's threads (metrics 2026-09-30); each row's
// D = 4 tiles are split over DOWN_SPLIT work-groups that write partial sums, summed in a fixed order by the up
// kernel (deterministic, unlike atomics) before the row's nonlinearity.
#ifndef STRATA_GR_DOWN_SPLIT
#define STRATA_GR_DOWN_SPLIT (D / TILE)   // 4: one tile per split (1: the unsplit order, for A/B)
#endif
constexpr int DOWN_SPLIT = STRATA_GR_DOWN_SPLIT;
constexpr int DOWN_BLOCKS = LR / WARPS;          // 40 blocks of 8 rows; one more for the inject rows
constexpr int UP_COLS = 32;                      // columns d per `up` block (x 4 streams = 128 rows)
constexpr int UP_BLOCKS = N / UP_COLS;           // 80

__dpct_inline__ float warp_sum(float v) {
#pragma unroll
    /*
    DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    for (int o = 16; o > 0; o >>= 1) v +=
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            o);
    return v;
}

int g_gr_cached_norm_mode=[](){
    const char* e=std::getenv("STRATA_SYCL_GR_CACHED_NORM");
    return e&&std::atoi(e)==3?3:0;
}();
bool gr_overlap(const void* a,size_t as,const void* b,size_t bs){
    if(!a||!b||!as||!bs)return false;
    const uintptr_t av=reinterpret_cast<uintptr_t>(a),bv=reinterpret_cast<uintptr_t>(b);
    return av<=bv?bv-av<as:av-bv<bs;
}
bool gr_cached_norm_safe(const FusedGrArgs* a,int T,const float* xn){
    for(int k=0;k<T;++k){
        if(!a[k].apply)continue;
        const auto* out=a[k].R_out;
        if(!out||(reinterpret_cast<uintptr_t>(out)&15u)||gr_overlap(out,D*4,xn,size_t(T)*D*4))return false;
        for(int j=0;j<T;++j){
            if(!(j==k&&out==a[j].R)&&gr_overlap(out,D*4,a[j].R,D*4))return false;
            if(j!=k&&a[j].apply&&gr_overlap(out,D*4,a[j].R_out,D*4))return false;
            if(gr_overlap(out,D*4,a[j].bo_prev,N*4)||
               gr_overlap(out,D*4,a[j].inj_prev,HC*4)||
               gr_overlap(out,D*4,a[j].w_norm,D*4)||
               gr_overlap(out,D*4,a[j].w_down,size_t(LR)*D*2)||
               gr_overlap(out,D*4,a[j].w_up,size_t(D)*LR*2)||
               gr_overlap(out,D*4,a[j].w_inject,size_t(HC)*D*2)||
               gr_overlap(out,D*4,a[j].lo,LR*4)||
               gr_overlap(out,D*4,a[j].rs,HC*4)||
               gr_overlap(out,D*4,a[j].inject_out,HC*4)||
               gr_overlap(out,D*4,a[j].mixed,N*4))return false;
        }
    }
    return true;
}
__dpct_inline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + sycl::native::exp(-x));
}

// 8 bf16 packed in a uint4 against 8 floats.
__dpct_inline__ float dot8(const sycl::uint4 w, const float *x) {
    float acc = 0.0f;
    const uint32_t v[4] = {w.x(), w.y(), w.z(), w.w()};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc = sycl::fma(sycl::bit_cast<float>(v[j] << 16), (float)(x[2 * j]),
                        acc);
        acc = sycl::fma(sycl::bit_cast<float>(v[j] & 0xffff0000u),
                        (float)(x[2 * j + 1]), acc);
    }
    return acc;
}

/*
DPCT1110: The total declared local variable size in device function
gr_down_kernel exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void gr_down_kernel(FusedGrArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &xn = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kDownXnTooBig ? 1 : D]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &part =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[WARPS][HC]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_rs =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HC]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // 1. R' * w_norm into shared memory, and the per-stream sums of squares of R'.
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        sycl::float4 r = *reinterpret_cast<const sycl::float4 *>(a.R + i);
        if (a.apply) {
            const sycl::float4 b =
                *reinterpret_cast<const sycl::float4 *>(a.bo_prev + d);
            r.x() = sycl::fma((float)(b.x()), gw[c], r.x());
                r.y() = sycl::fma((float)(b.y()), gw[c], r.y());
            r.z() = sycl::fma((float)(b.z()), gw[c], r.z());
                r.w() = sycl::fma((float)(b.w()), gw[c], r.w());
        }
        const sycl::float4 g =
            *reinterpret_cast<const sycl::float4 *>(a.w_norm + i);
        float sq =
            r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<sycl::float4 *>(xn + i) = sycl::float4(
            r.x() * g.x(), r.y() * g.y(), r.z() * g.z(), r.w() * g.w());
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (t < HC) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = sycl::rsqrt(s / (float)N + a.eps);
        if (item_ct1.get_group(2) == 0) a.rs[t] = s_rs[t];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
#pragma unroll
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    // 2. one warp per output row: 10240 bf16 = 1280 chunks of 8, 40 per lane.
    const bool inject_block = item_ct1.get_group(2) == DOWN_BLOCKS;
    const int row = inject_block ? warp : item_ct1.get_group(2) * WARPS + warp;
    if (inject_block && (a.w_inject == nullptr || warp >= HC)) return;
    const uint16_t* wrow = (inject_block ? a.w_inject : a.w_down) + (size_t) row * D;
    const sycl::uint4 *w4 = reinterpret_cast<const sycl::uint4 *>(wrow);
    // SYCL port: the multi kernel's order - per-tile partial sums for the split rows (gr_parity: bit-identical),
    // the inject rows still one accumulation over the whole row (their block is not split there)
    float acc = 0.0f;
    if (inject_block) {
#pragma unroll 4
        for (int j = lane; j < D / 8; j += 32) acc += dot8(*(w4 + j), xn + j * 8);
        acc = warp_sum(acc);
    } else {
        for (int sp = 0; sp < DOWN_SPLIT; ++sp) {
            float part = 0.0f;
#pragma unroll 5
            for (int j = lane + sp * (TILE / 8); j < (sp + 1) * (TILE / 8); j += 32) part += dot8(*(w4 + j), xn + j * 8);
            acc += warp_sum(part);
        }
    }
    if (lane != 0) return;
    if (inject_block) {
        a.inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        a.lo[row] = x / (1.0f + sycl::native::exp(-x));
    }
}

__dpct_inline__ void gr_up_kernel(FusedGrArgs a) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &lo = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[LR]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &g = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[HC][UP_COLS]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int d0 = item_ct1.get_group(2) * UP_COLS;
#pragma unroll
    for (int k = t; k < LR; k += THREADS) lo[k] = a.lo[k];
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    // 128 rows (4 streams x 32 columns), 16 per warp: 320 bf16 = 40 chunks of 8.
    for (int r = warp; r < HC * UP_COLS; r += WARPS) {
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const sycl::uint4 *w4 =
            reinterpret_cast<const sycl::uint4 *>(a.w_up + (size_t)i * LR);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        float acc = dot8(*(w4 + lane), lo + lane * 8);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        if (lane < LR / 8 - 32) acc +=
            dot8(*(w4 + 32 + lane), lo + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) {
            float rv = a.R[i];
            if (a.apply) {
                rv = sycl::fma((float)(a.bo_prev[d0 + dd]),
                               2.0f * sigmoidf_(a.inj_prev[c] / (float)HC), rv);
                a.R_out[i] = rv;                       // this block owns column d0+dd of every stream
            }
            const float x = rv * a.w_norm[i] * a.rs[c];
            g[c][dd] = x * sigmoidf_(acc);
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (t < UP_COLS) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[c][t];
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// ================================ plan v0.3 P6: T tokens, one weight read ================================
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
    float* part;   ///< [DOWN_SPLIT][kFusedGrMaxT][LR] partial row sums of the down kernel
    int nsplit = DOWN_SPLIT;   ///< SYCL port: splits the up kernel sums (1 after the sliced down kernel's reduce)
    float* part2 = nullptr;    ///< SYCL port: [GRS_SLICES][kFusedGrMaxT][LR + HC] slice partials of the sliced kernel
    bool cached_norm = false;
    bool cached_lo = false;
};

// gr_overlap: defined once above (the #3153 helper; the #4185 port's copy of it was the same function)

bool gr_reuse_safe(const FusedGrArgs* a, int T, const float* xn) {
    for (int k = 0; k < T; ++k) {
        const std::pair<const void*, size_t> spans[] = {
            {a[k].R, D * sizeof(float)}, {a[k].R_out, D * sizeof(float)},
            {a[k].bo_prev, N * sizeof(float)}, {a[k].inj_prev, HC * sizeof(float)},
            {a[k].w_norm, D * sizeof(float)}, {a[k].w_down, size_t(LR) * D * sizeof(uint16_t)},
            {a[k].w_up, size_t(D) * LR * sizeof(uint16_t)},
            {a[k].w_inject, size_t(HC) * D * sizeof(uint16_t)},
            {a[k].rs, HC * sizeof(float)}, {a[k].inject_out, HC * sizeof(float)},
            {a[k].mixed, N * sizeof(float)},
        };
        if (gr_overlap(xn, size_t(T) * D * sizeof(float), a[k].lo, LR * sizeof(float)))
            return false;
        for (const auto& span : spans) {
            if (gr_overlap(xn, size_t(T) * D * sizeof(float), span.first, span.second))
                return false;
            for (int j = 0; j < T; ++j)
                if (gr_overlap(a[j].lo, LR * sizeof(float), span.first, span.second))
                    return false;
        }
        for (int j = 0; j < k; ++j)
            if (gr_overlap(a[j].lo, LR * sizeof(float), a[k].lo, LR * sizeof(float)))
                return false;
    }
    return true;
}

// SYCL port (Arc): a RUNTIME index into the by-value kernel argument (m.a[k]) makes IGC copy the whole GrMulti
// (~1.2 KB) into every work-item's private scratch - unitrace: ~40 KB private per SIMD32 thread on the A770 for
// gr_up_multi / gr_down_reduce / gr_norm_split. GR_PICK selects ONE field with compile-time indices only (a chain
// of selects over uniform kernel arguments), so nothing is copied. Addressing only: values and orders unchanged.
template <class F, std::size_t... J>
__dpct_inline__ auto gr_pick_impl(const GrMulti& m, int k, F f, std::index_sequence<J...>) {
    auto v = f(m.a[0]);
    ((v = (k == (int) J) ? f(m.a[J]) : v), ...);
    return v;
}
#define GR_PICK(m, k, field) \
    gr_pick_impl((m), (k), [](const FusedGrArgs& x_) { return x_.field; }, std::make_index_sequence<kFusedGrMaxT>{})

// Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global.
/*
DPCT1110: The total declared local variable size in device function
gr_norm_multi_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void gr_norm_multi_kernel(GrMulti m) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &part =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<float[WARPS][HC]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_rs =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[HC]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const FusedGrArgs &a = m.a[item_ct1.get_group(2)];
    float *xn = m.xn + (size_t)item_ct1.get_group(2) * D;
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        sycl::float4 r = *reinterpret_cast<const sycl::float4 *>(a.R + i);
        if (a.apply) {
            const sycl::float4 b =
                *reinterpret_cast<const sycl::float4 *>(a.bo_prev + d);
            r.x() = sycl::fma((float)(b.x()), gw[c], r.x());
                r.y() = sycl::fma((float)(b.y()), gw[c], r.y());
            r.z() = sycl::fma((float)(b.z()), gw[c], r.z());
                r.w() = sycl::fma((float)(b.w()), gw[c], r.w());
        }
        const sycl::float4 g =
            *reinterpret_cast<const sycl::float4 *>(a.w_norm + i);
        float sq =
            r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<sycl::float4 *>(xn + i) = sycl::float4(
            r.x() * g.x(), r.y() * g.y(), r.z() * g.z(), r.w() * g.w());
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (t < HC) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = sycl::rsqrt(s / (float)N + a.eps);
        a.rs[t] = s_rs[t];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
#pragma unroll
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
}


// SYCL port: gr_norm_multi_kernel with one work-group per (token, stream) instead of per token: T groups left the
// B70 nearly idle (16 us a call). rs is per stream, so a group owns its stream outright. Thread t visits the same
// elements of stream c in the same order as in the per-token kernel (i = 4t + 1024k), and the warp and cross-warp
// sums run in the same order, so rs and xn are bitwise the old kernel's. The scaled values stay in registers
// (at most 3 float4 per thread) instead of a second pass over global memory.
__dpct_inline__ void gr_norm_split_port_kernel(GrMulti m) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto& part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[WARPS]>(item.get_group());
    auto& s_rs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(item.get_group());
    const int tok = (int) item.get_group(2) / HC, c = (int) item.get_group(2) % HC;
    const float* const aR = GR_PICK(m, tok, R);
    const bool aapply = GR_PICK(m, tok, apply);
    const float* const abo = GR_PICK(m, tok, bo_prev);
    const float* const awn = GR_PICK(m, tok, w_norm);
    const float aeps = GR_PICK(m, tok, eps);
    float* const ars = GR_PICK(m, tok, rs);
    float* xn = m.xn + (size_t) tok * D;
    const int t = (int) item.get_local_id(2), lane = t & 31, warp = t >> 5;
    const float gw = aapply ? 2.0f * sigmoidf_(GR_PICK(m, tok, inj_prev)[c] / (float) HC) : 0.0f;
    constexpr int MAXK = (N + THREADS * 4 - 1) / (THREADS * 4) + 1;   // 3: float4s of one stream per thread
    sycl::float4 keep[MAXK];
    int kept = 0;
    float ss = 0.0f;
    for (int i = t * 4; i < D; i += THREADS * 4) {
        if (i / N != c) continue;
        const int d = i - c * N;
        sycl::float4 r = *reinterpret_cast<const sycl::float4*>(aR + i);
        if (aapply) {
            const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(abo + d);
            r.x() = sycl::fma((float) (b.x()), gw, r.x());
            r.y() = sycl::fma((float) (b.y()), gw, r.y());
            r.z() = sycl::fma((float) (b.z()), gw, r.z());
            r.w() = sycl::fma((float) (b.w()), gw, r.w());
        }
        const sycl::float4 g = *reinterpret_cast<const sycl::float4*>(awn + i);
        ss += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
        if (kept < MAXK) keep[kept++] = sycl::float4(r.x() * g.x(), r.y() * g.y(), r.z() * g.z(), r.w() * g.w());
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    item.barrier(sycl::access::fence_space::local_space);
    if (t == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += part[w];
        s_rs = sycl::rsqrt(sum / (float) N + aeps);
        ars[c] = s_rs;
    }
    item.barrier(sycl::access::fence_space::local_space);
    const float rs = s_rs;
    int k = 0;
    for (int i = t * 4; i < D && k < kept; i += THREADS * 4) {
        if (i / N != c) continue;
        const sycl::float4 x = keep[k++];
        *reinterpret_cast<sycl::float4*>(xn + i) = sycl::float4(x.x() * rs, x.y() * rs, x.z() * rs, x.w() * rs);
    }
}
// Visit only the owned stream, preserving thread ownership and reduction order.
__dpct_inline__ void gr_norm_bounds_port_kernel(GrMulti m) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto& part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[WARPS]>(item.get_group());
    auto& s_rs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(item.get_group());
    const int tok = (int) item.get_group(2) / HC, c = (int) item.get_group(2) % HC;
    const FusedGrArgs& a = m.a[tok];
    float* xn = m.xn + (size_t) tok * D;
    const int t = (int) item.get_local_id(2), lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    constexpr int MAXK = (N + THREADS * 4 - 1) / (THREADS * 4) + 1;   // 3: float4s of one stream per thread
    sycl::float4 keep[MAXK];
    int kept = 0;
    float ss = 0.0f;
    const int first_i = t * 4 + ((c * N - t * 4 + THREADS * 4 - 1) / (THREADS * 4)) * (THREADS * 4);
    const int end_i = (c + 1) * N;
    for (int i = first_i; i < end_i; i += THREADS * 4) {
        const int d = i - c * N;
        sycl::float4 r = *reinterpret_cast<const sycl::float4*>(a.R + i);
        if (a.apply) {
            const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(a.bo_prev + d);
            r.x() = sycl::fma((float) (b.x()), gw, r.x());
            r.y() = sycl::fma((float) (b.y()), gw, r.y());
            r.z() = sycl::fma((float) (b.z()), gw, r.z());
            r.w() = sycl::fma((float) (b.w()), gw, r.w());
        }
        const sycl::float4 g = *reinterpret_cast<const sycl::float4*>(a.w_norm + i);
        ss += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
        if (kept < MAXK) keep[kept++] = sycl::float4(r.x() * g.x(), r.y() * g.y(), r.z() * g.z(), r.w() * g.w());
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    item.barrier(sycl::access::fence_space::local_space);
    if (t == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += part[w];
        s_rs = sycl::rsqrt(sum / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    item.barrier(sycl::access::fence_space::local_space);
    const float rs = s_rs;
    int k = 0;
    for (int i = first_i; i < end_i && k < kept; i += THREADS * 4) {
        const sycl::float4 x = keep[k++];
        *reinterpret_cast<sycl::float4*>(xn + i) = sycl::float4(x.x() * rs, x.y() * rs, x.z() * rs, x.w() * rs);
    }
}
#ifdef STRATA_Q4_LITE
// Join the eight routed terms in rank order. Each stream reads the
// shared projection before it applies its own residual gate.
inline sycl::float4 qwen4_routed_update(const Qwen4RoutedTerms& terms, int tokens, int tok, int idx,
                                         sycl::float4 shared) {
    if (terms.counts[1] != tokens * 8) return shared;
    constexpr int vectors = N / 4;
    const auto* weights = terms.weights + tok * 8;
    const auto* parts = reinterpret_cast<const sycl::float4*>(terms.partials) + tok * 8 * vectors + idx;
    const float gate = sigmoidf_(terms.gates[tok]);
    sycl::float4 sum = parts[0] * weights[0];
#pragma unroll
    for (int i = 1; i < 8; ++i)
        sum = sycl::fma(parts[i * vectors], sycl::float4(weights[i]), sum);
    const sycl::float4 projection = shared * gate;
    return sum + projection;
}

template<class Rows, class Update = std::nullptr_t>
void qwen4_normalize(sycl::queue* queue, float* xn, int tokens, Rows rows, const uint8_t* down = nullptr,
                      Update update = nullptr) {
#else
void launch_qwen4_gr_norm(sycl::queue* queue, const GrMulti& m) {
#endif
    constexpr int Width = 32;
#ifdef STRATA_Q4_LITE
    const size_t groups = size_t(tokens) * HC;
#else
    const size_t groups = size_t(m.T) * HC;
#endif
    strata::kprof::kp(queue, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(WARPS, h);
        h.parallel_for(sycl::nd_range<1>{groups * THREADS, THREADS},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(Width)]] {
                const int group = item.get_group_linear_id();
                const int tok = group / HC, stream = group % HC;
#ifdef STRATA_Q4_LITE
                const auto& a = rows(tok);
                // The next projection reads 16 banks of 64 weight slices.
                // Warm up to four 64-byte lines per 2 KiB slice while this
                // group is still normalizing the input.
                if constexpr (N == 2048 && HC == 4 && LR == 256) {
                    namespace xp = sycl::ext::oneapi::experimental;
                    constexpr int slices = D * LR / 2048;
                    const int i = item.get_global_linear_id();
                    if (down && i < 4 * slices) {
                        const int offset = (i % slices) * 2048 + (i / slices) * 64;
                        xp::prefetch(reinterpret_cast<const uint32_t*>(down + offset), size_t(1),
                                     xp::properties{xp::prefetch_hint_L2});
                    }
                }
#else
                const auto& a = m.a[tok];
#endif
                const int thread = item.get_local_linear_id();
                const int lane = thread % Width, warp = thread / Width;
                const float gate = a.apply ? 2.f * sigmoidf_(a.inj_prev[stream] / float(HC)) : 0.f;
#ifdef STRATA_Q4_LITE
                auto* output = reinterpret_cast<sycl::float4*>(xn + size_t(tok) * D + stream * N);
#else
                auto* output = reinterpret_cast<sycl::float4*>(m.xn + size_t(tok) * D + stream * N);
#endif
                const auto* norm = reinterpret_cast<const sycl::float4*>(a.w_norm + stream * N);
                const auto* in = reinterpret_cast<const sycl::float4*>(a.R + stream * N);
                sycl::float4 weighted[N / (THREADS * 4)];
                float sum = 0.f;
#pragma unroll
                for (int chunk = 0; chunk < N / (THREADS * 4); ++chunk) {
                    const int idx = thread + chunk * THREADS;
                    auto r = in[idx];
                    if (a.apply) {
#ifdef STRATA_Q4_LITE
                        auto bo = reinterpret_cast<const sycl::float4*>(a.bo_prev)[idx];
                        if constexpr (std::is_same_v<Update, Qwen4RoutedTerms>)
                            bo = qwen4_routed_update(update, tokens, tok, idx, bo);
#else
                        const auto bo = reinterpret_cast<const sycl::float4*>(a.bo_prev)[idx];
#endif
                        r = sycl::fma(bo, sycl::float4(gate), r);
                        reinterpret_cast<sycl::float4*>(a.R_out + stream * N)[idx] = r;
                    }
                    sum += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
                    weighted[chunk] = r * norm[idx];
                }
                const auto sg = item.get_sub_group();
#pragma unroll
                for (int offset = Width / 2; offset; offset /= 2)
#ifdef STRATA_Q4_LITE
                    sum += sycl::shift_group_left(sg, sum, offset);
#else
                    sum += sycl::permute_group_by_xor(sg, sum, offset);
#endif
                if (lane == 0) sums[warp] = sum;
                item.barrier(sycl::access::fence_space::local_space);

                // Repeat the ordered sum in each subgroup so normalization
                // needs only one work-group barrier.
                float rs = 0.f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) rs += sums[w];
                rs = sycl::rsqrt(rs / float(N) + a.eps);
                if (thread == 0) a.rs[stream] = rs;
#pragma unroll
                for (int chunk = 0; chunk < N / (THREADS * 4); ++chunk)
                    output[thread + chunk * THREADS] = weighted[chunk] * rs;
            });
    });
#ifdef STRATA_Q4_LITE
}

// The verifier supplies consecutive residual, update and output planes.
// Avoid dynamically indexing an array of full argument records on device.
static bool qwen4_norm_strided(const GrMulti& m) {
    const auto& a = m.a[0];
    if (!a.apply || !a.R || !a.R_out || !a.bo_prev || !a.inj_prev || !a.rs) return false;
    for (int t = 1; t < m.T; ++t) {
        const auto& b = m.a[t];
        if (!b.apply || b.R != a.R + t * D || b.R_out != a.R_out + t * D || b.bo_prev != a.bo_prev + t * N ||
            b.inj_prev != a.inj_prev + t * HC || b.rs != a.rs + t * HC || b.w_norm != a.w_norm || b.eps != a.eps)
            return false;
    }
    return true;
}

template<class Update = std::nullptr_t>
void launch_qwen4_gr_norm(sycl::queue* queue, const GrMulti& m, const uint8_t* down, Update update = nullptr) {
    const auto& a = m.a[0];
    if constexpr (std::is_same_v<Update, std::nullptr_t>) {
        // The initial layer and a completed PLE write have no pending update.
        // Capture only the contiguous input planes in this case.
        bool read_only = !a.apply && down && a.R && a.rs && a.w_norm;
        for (int t = 1; read_only && t < m.T; ++t) {
            const auto& b = m.a[t];
            read_only = !b.apply && b.R == a.R + t * D && b.rs == a.rs + t * HC &&
                        b.w_norm == a.w_norm && b.eps == a.eps;
        }
        if (read_only) {
            qwen4_normalize(queue, m.xn, m.T, [R = a.R, norm = a.w_norm, rs = a.rs, eps = a.eps](int t) {
                FusedGrArgs row{};
                row.R = R + t * D;
                row.w_norm = norm;
                row.rs = rs + t * HC;
                row.eps = eps;
                return row;
            }, down);
            return;
        }
        if (!qwen4_norm_strided(m)) {
            qwen4_normalize(queue, m.xn, m.T, [m](int t) -> const FusedGrArgs& { return m.a[t]; });
            return;
        }
    }
    qwen4_normalize(queue, m.xn, m.T,
        [R = a.R, out = a.R_out, bo = a.bo_prev, inj = a.inj_prev, norm = a.w_norm, rs = a.rs, eps = a.eps](int t) {
            FusedGrArgs row;
            row.apply = true;
            row.R = R + t * D;
            row.R_out = out + t * D;
            row.bo_prev = bo + t * N;
            row.inj_prev = inj + t * HC;
            row.w_norm = norm;
            row.rs = rs + t * HC;
            row.eps = eps;
            return row;
        }, down, update);
#endif
}
// Cached normalized product with the original optional pending write.
__dpct_inline__ void gr_norm_cached_write_kernel(GrMulti m) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto& part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[WARPS]>(item.get_group());
    auto& s_rs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(item.get_group());
    const int tok = (int) item.get_group(2) / HC, c = (int) item.get_group(2) % HC;
    const FusedGrArgs& a = m.a[tok];
    float* xn = m.xn + (size_t) tok * D;
    const int t = (int) item.get_local_id(2), lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    constexpr int MAXK = (N + THREADS * 4 - 1) / (THREADS * 4) + 1;   // 3: float4s of one stream per thread
    sycl::float4 keep[MAXK];
    int kept = 0;
    float ss = 0.0f;
    const int first_i = t * 4 + ((c * N - t * 4 + THREADS * 4 - 1) / (THREADS * 4)) * (THREADS * 4);
    const int end_i = (c + 1) * N;
    for (int i = first_i; i < end_i; i += THREADS * 4) {
        const int d = i - c * N;
        sycl::float4 r = *reinterpret_cast<const sycl::float4*>(a.R + i);
        if (a.apply) {
            const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(a.bo_prev + d);
            r.x() = sycl::fma((float) (b.x()), gw, r.x());
            r.y() = sycl::fma((float) (b.y()), gw, r.y());
            r.z() = sycl::fma((float) (b.z()), gw, r.z());
            r.w() = sycl::fma((float) (b.w()), gw, r.w());
        }
        if(a.apply)*reinterpret_cast<sycl::float4*>(a.R_out+i)=r;
        const sycl::float4 g = *reinterpret_cast<const sycl::float4*>(a.w_norm + i);
        ss += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
        if (kept < MAXK) keep[kept++] = sycl::float4(r.x() * g.x(), r.y() * g.y(), r.z() * g.z(), r.w() * g.w());
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    item.barrier(sycl::access::fence_space::local_space);
    if (t == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += part[w];
        s_rs = sycl::rsqrt(sum / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    item.barrier(sycl::access::fence_space::local_space);
    const float rs = s_rs;
    int k = 0;
    for (int i = first_i; i < end_i && k < kept; i += THREADS * 4) {
        const sycl::float4 x = keep[k++];
        *reinterpret_cast<sycl::float4*>(xn + i) = sycl::float4(x.x() * rs, x.y() * rs, x.z() * rs, x.w() * rs);
    }
}
const int g_gr_norm_bounds_override = [] {
    const char* value = std::getenv("STRATA_SYCL_GR_NORM_BOUNDS");
    return value ? int(value[0] == '1') : -1;
}();

bool gr_norm_split() {   // default; STRATA_GR_NORM_SPLIT=0: one work-group per token
    static const bool v = std::getenv("STRATA_GR_NORM_SPLIT") == nullptr || std::atoi(std::getenv("STRATA_GR_NORM_SPLIT")) != 0;
    return v;
}

// Step 2 of `gr_down_kernel` for T tokens.  One warp per row (so each lane accumulates the same chunks in the
// same order as the single-token kernel); per tile the lane's weight chunks are loaded BEFORE the activation
// tile is staged, so the DRAM and L2 traffic are in flight together.
//
// TILEV = xn floats per token staged at a time.  The tile only changes the staging granularity: the lane's chunk
// order (lane + 32*q within the tile, tiles ascending) is strictly increasing for either value, so the results are
// bitwise identical to `gr_down_kernel` for both.  2560 stages 320 chunks of 8 per tile (10 per lane); cards whose
// opt-in below 8 * 2560 * 4 B slices the tokens - sm_75 (64 KiB) carries 6 tokens of it - run TILEV 1280 instead,
// which fits all eight tokens in one 40 KiB launch and stages 160 chunks of 8 (5 per lane, half the registers held
// for the weight prefetch); smaller tiles raise how many blocks share an SM (the 41-block grid), e.g. three blocks
// of four tokens instead of one on sm_75.
template <int TILEV, int MAX_T = kFusedGrMaxT>
/*
DPCT1110: The total declared local variable size in device function
gr_down_multi_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void gr_down_multi_kernel(GrMulti m, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int TQ = TILEV / 8 / 32; // uint4 weight chunks per lane per tile
    auto tile = (float *)dpct_local;   // [T][TILEV]
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int gid = (int) item_ct1.get_group(2);
    const bool inject_block = gid == DOWN_BLOCKS * DOWN_SPLIT;
    const int split = inject_block ? 0 : gid % DOWN_SPLIT, rb = inject_block ? 0 : gid / DOWN_SPLIT;
    const int row = inject_block ? warp : rb * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const sycl::uint4 *w4 = reinterpret_cast<const sycl::uint4 *>(wrow);
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    for (int base = inject_block ? 0 : split * TILEV; base < D; base += inject_block ? TILEV : TILEV * DOWN_SPLIT) {
        sycl::uint4 wv[TQ];
        if (active) {
#pragma unroll
            /*
            DPCT1098: The '*' expression is used instead of the __ldg call.
            These two expressions do not provide the exact same functionality.
            Check the generated code for potential precision and/or performance
            issues.
            */
            for (int q = 0; q < TQ; ++q)
                wv[q] = *(w4 + base / 8 + lane + 32 * q);
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier(); // the previous tile is consumed
        const sycl::float4 *src4 = reinterpret_cast<const sycl::float4 *>(m.xn);
        sycl::float4 *tile4 = reinterpret_cast<sycl::float4 *>(tile);
        for (int i = t; i < T * (TILEV / 4); i += THREADS) {
            const int k = i / (TILEV / 4), off = i - k * (TILEV / 4);
            tile4[i] = src4[((size_t) k * D + base) / 4 + off];
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < MAX_T; ++k)
                if (k < T) acc[k] += dot8(wv[q], tile + k * TILEV + j * 8);
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            m.part[((size_t) split * kFusedGrMaxT + k) * LR + row] = s[k];   // the up kernel sums the splits
        }
    }
}

// SYCL port: gr_down_multi_kernel without the shared-memory tile. The tiled kernel stages T x 2560 floats per
// work-group (60 KB at T = 6) for 8 rows (40 KB of weights): the copy outweighs the weights and the SLM caps the
// B70 at ~2 groups per Xe core (unitrace: 64 us per call, ~100 GB/s). Here each lane reads its 8 xn floats per
// token straight from global memory (T x 40 KB in all, L1/L2-resident, shared by every group). Same per-lane
// order of the sums, so the outputs are bitwise the tiled kernel's.
__dpct_inline__ void gr_down_multi_direct_kernel(GrMulti m) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int gid = (int) item_ct1.get_group(2);
    const bool inject_block = gid == DOWN_BLOCKS * DOWN_SPLIT;
    const int split = inject_block ? 0 : gid % DOWN_SPLIT, rb = inject_block ? 0 : gid / DOWN_SPLIT;
    const int row = inject_block ? warp : rb * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    if (!active) return;
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) row * D;
    const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(wrow);
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
    for (int base = inject_block ? 0 : split * TILE; base < D; base += inject_block ? TILE : TILE * DOWN_SPLIT) {
        sycl::uint4 wv[TQ];
#pragma unroll
        for (int q = 0; q < TQ; ++q) wv[q] = *(w4 + base / 8 + lane + 32 * q);
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k)
                if (k < T) {
                    const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(m.xn + (size_t) k * D + base + j * 8);
                    const sycl::float4 a0 = x4[0], a1 = x4[1];
                    const float xv[8] = {a0.x(), a0.y(), a0.z(), a0.w(), a1.x(), a1.y(), a1.z(), a1.w()};
                    acc[k] += dot8(wv[q], xv);
                }
        }
    }
    float s[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) m.a[k].inject_out[row] = s[k];
        else m.part[((size_t) split * kFusedGrMaxT + k) * LR + row] = s[k];
    }
}
// SYCL port: the down projection sliced by columns. The direct kernel above has each warp read T x 32 bytes of
// activations (L2) per 16 bytes of weights - 12x the weight traffic at 6 tokens, ~134 GB/s. Here work-group s owns
// columns [128 s, 128 s + 128) of all 324 rows (320 down + 4 inject): it stages that slice of xn for the T tokens
// once (<= 4 KB of SLM) and streams the rows through it, 4 lanes per row (one 64-byte line per step), reducing over
// those 4 lanes once per row. gr_down_reduce then sums the 80 slice partials in a fixed order.
constexpr int GRS_COLS = 128, GRS_SLICES = D / GRS_COLS, GRS_ROWS = LR + HC;   // 80 slices, 324 rows
template<int Local> constexpr int gr_row_blocks = (GRS_ROWS + Local / 4 - 1) / (Local / 4);
// MORE (gr_more_groups): one work-group per (slice, row block) - 480 groups instead of 80; every row's sum is the same
template <bool MORE = false, int Tokens = 0, int Local = THREADS>
__dpct_inline__ void gr_down_sliced_kernel(GrMulti m, float* tile) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = (int) item.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int g = (int) item.get_group(2);
    constexpr int rows_per_group = Local / 4;  // four lanes compute each row
    const int T = Tokens ? Tokens : m.T, sl = MORE ? g / gr_row_blocks<Local> : g, c0 = sl * GRS_COLS;
    const int r_first = MORE ? (g % gr_row_blocks<Local>) * rows_per_group : 0, r_end = MORE ? r_first + rows_per_group : GRS_ROWS;
    for (int i = t; i < T * GRS_COLS; i += Local) {
        const int k = i / GRS_COLS, c = i - k * GRS_COLS;
        tile[i] = m.xn[(size_t) k * D + c0 + c];
    }
    item.barrier(sycl::access::fence_space::local_space);
    const int rsub = lane >> 2, q = lane & 3;
    const bool inj = m.a[0].w_inject != nullptr;
    for (int r0 = r_first; r0 < r_end; r0 += rows_per_group) {
        const int r = r0 + warp * 8 + rsub;
        const bool ok = r < LR || (r < GRS_ROWS && inj);
        const uint16_t* wrow = r < LR ? m.a[0].w_down + (size_t) r * D : m.a[0].w_inject + (size_t) (ok ? r - LR : 0) * D;
        sycl::uint4 wv[4];
#pragma unroll
        for (int cc = 0; cc < 4; ++cc)
            wv[cc] = ok ? reinterpret_cast<const sycl::uint4*>(wrow + c0)[q + 4 * cc] : sycl::uint4(0, 0, 0, 0);
        float acc[kFusedGrMaxT];
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            acc[k] = 0.0f;
            if (k < T) {
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) acc[k] += dot8(wv[cc], tile + k * GRS_COLS + (q + 4 * cc) * 8);
            }
        }
        auto sg = item.get_sub_group();
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float v = acc[k];
            v += sycl::permute_group_by_xor(sg, v, 1);
            v += sycl::permute_group_by_xor(sg, v, 2);
            if (q == 0 && ok) m.part2[((size_t) sl * kFusedGrMaxT + k) * GRS_ROWS + r] = v;
        }
    }
}
static_assert(GRS_SLICES % 8 == 0, "the 8-at-a-time reduce reads whole groups of 8 slices");
#ifdef STRATA_Q4_LITE
template <bool MORE>
__dpct_inline__ float gr_down_reduce_slices(const float* src) {
#else
template <bool MORE = false, bool REUSE_LO = false>
__dpct_inline__ void gr_down_reduce_kernel(GrMulti m) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = (int) item.get_global_id(2);
    if (i >= m.T * GRS_ROWS) return;
    const int k = i / GRS_ROWS, r = i - k * GRS_ROWS;
    if (r >= LR && m.a[0].w_inject == nullptr) return;
#endif
    float x = 0.0f;
    if constexpr (MORE) {
        // 8 loads in flight per step (the one-at-a-time loop was load-latency bound on the A770), then added one by
        // one: x += slice 0, 1, 2, ... 79, the same sequence of float adds as the loop below (-fp-model=precise)
#ifndef STRATA_Q4_LITE
        const float* src = m.part2 + (size_t) k * GRS_ROWS + r;
#endif
        constexpr size_t SL_STRIDE = (size_t) kFusedGrMaxT * GRS_ROWS;
        for (int sl = 0; sl < GRS_SLICES; sl += 8) {
            float pv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) pv[j] = src[(size_t) (sl + j) * SL_STRIDE];
#pragma unroll
            for (int j = 0; j < 8; ++j) x += pv[j];
        }
    } else {
#ifdef STRATA_Q4_LITE
        for (int sl = 0; sl < GRS_SLICES; ++sl) x += src[size_t(sl) * kFusedGrMaxT * GRS_ROWS];
#else
        for (int sl = 0; sl < GRS_SLICES; ++sl) x += m.part2[((size_t) sl * kFusedGrMaxT + k) * GRS_ROWS + r];
#endif
    }
#ifdef STRATA_Q4_LITE
    return x;
}

__dpct_inline__ float gr_low_rank_silu(float x) {
    const float v = (0.f + x) / float(HC);
    return v / (1.f + sycl::native::exp(-v));
}

template <bool MORE = false, bool REUSE_LO = false>
__dpct_inline__ void gr_down_reduce_kernel(GrMulti m) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = (int) item.get_global_id(2);
    if (i >= m.T * GRS_ROWS) return;
    const int k = i / GRS_ROWS, r = i - k * GRS_ROWS;
    if (r >= LR && m.a[0].w_inject == nullptr) return;
    const float x = gr_down_reduce_slices<MORE>(m.part2 + i);
#endif
    if (r < LR) {
        m.part[(size_t) k * LR + r] = x;   // split 0
#ifdef STRATA_Q4_LITE
        if constexpr (REUSE_LO) GR_PICK(m, k, lo)[r] = gr_low_rank_silu(x);
#else
        if constexpr (REUSE_LO) {
            float v = 0.0f;
            v += x;
            v /= (float) HC;
            GR_PICK(m, k, lo)[r] = v / (1.0f + sycl::native::exp(-v));
        }
#endif
    } else GR_PICK(m, k, inject_out)[r - LR] = x;
}
// Large-GRF mode (256 registers per thread instead of 128) for the sliced down kernel and the multi-token up kernel.
// On the A770 the up kernel spills ~3.4 KB per thread at 128 (unitrace). Large GRF halves the threads an Xe core keeps
// resident, so it is the default on Arc A-series (Alchemist) only, where it was measured; Battlemage and anything else
// keep the compiler's default GRF and the same kernels as before. STRATA_GR_LARGE_GRF=1 forces it on, =0 off.
bool gr_large_grf(sycl::queue* q) {
    static const bool v = [q] {
        const char* e = std::getenv("STRATA_GR_LARGE_GRF");
        if (e != nullptr) return std::atoi(e) != 0;
        return strata::intel_gpu_gen(q->get_device()) == strata::IntelGpuGen::Alchemist;
    }();
    return v;
}
// More, smaller work-groups for the multi-token read on Arc A-series: the sliced down kernel as (slice, row block)
// = 480 groups instead of 80, its reduce with 8 loads in flight, and the up kernel with 8 columns per group (320
// groups instead of 160), where only group 0 writes the per-token lo values (every group computes the same ones). Every
// output is the same float sum in the same order (gr_bench checksums unchanged). A770, gr_bench 1-6 tokens:
// 117-180 -> 87-149 us; decode 28.04-28.54 -> 29.99-30.00 tok/s. Enabled on Alchemist and the 2048-wide Qwen4 Battlemage verifier;
// elsewhere the 80 / 160-group kernels as before. STRATA_GR_MORE_GROUPS=1 forces it on, =0 off.
bool gr_more_groups(sycl::queue* q) {
    static const int override = [] {
        const char* e = std::getenv("STRATA_GR_MORE_GROUPS");
        return e ? int(std::atoi(e) != 0) : -1;
    }();
    if (override >= 0) return override != 0;
    const auto device = q->get_device();
    return strata::intel_gpu_gen(device) == strata::IntelGpuGen::Alchemist ||
        (strata::qwen4_bmg::hc() && strata::qwen4_bmg::verify(device));
}
bool gr_down_sliced() {   // default (gr_bench: GR read 108.6 -> 76.5 us at 6 tokens); STRATA_GR_DOWN_SLICED=0: direct
    static const bool v = std::getenv("STRATA_GR_DOWN_SLICED") == nullptr || std::atoi(std::getenv("STRATA_GR_DOWN_SLICED")) != 0;
    return v;
}
float* slice_partials(sycl::queue* q) {
    static std::mutex mu;
    static std::unordered_map<sycl::queue*, float*> bufs;
    std::lock_guard<std::mutex> lk(mu);
    auto it = bufs.find(q);
    if (it != bufs.end()) return it->second;
    float* p = sycl::malloc_device<float>((size_t) GRS_SLICES * kFusedGrMaxT * GRS_ROWS, *q);
    bufs[q] = p;
    return p;
}
bool gr_down_direct() {   // default; STRATA_GR_DOWN_DIRECT=0: the tiled kernel (gr_bench: 13-19% slower at 3-6 tokens)
    static const bool v = std::getenv("STRATA_GR_DOWN_DIRECT") == nullptr || std::atoi(std::getenv("STRATA_GR_DOWN_DIRECT")) != 0;
    return v;
}

constexpr int UPM_COLS = 16;                      // columns per block (x 4 streams = 64 rows, 8 per warp)
constexpr int UPM_BLOCKS = N / UPM_COLS;          // 160
constexpr int UPM_COLS_MORE = 8;                  // gr_more_groups: 8 columns (32 rows, 4 per warp)
constexpr int UPM_BLOCKS_MORE = N / UPM_COLS_MORE;   // 320

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
/*
DPCT1110: The total declared local variable size in device function
gr_up_multi_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
// COLS: columns per block (UPM_COLS, or UPM_COLS_MORE with LO_ONCE under gr_more_groups)
template <int COLS = UPM_COLS, bool ILP = false, bool LO_ONCE = false, bool REUSE = false, int Tokens = 0>
__dpct_inline__ void gr_up_multi_kernel(GrMulti m) {   // stream sum unchanged, so the same bits; more blocks, fewer serial rows per warp
    constexpr int Capacity = Tokens ? Tokens : kFusedGrMaxT;
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &lo = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    float[Capacity][LR]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &g = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[Capacity][HC][COLS]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int T = Tokens ? Tokens : m.T;
    const int d0 = item_ct1.get_group(2) * COLS;
#pragma unroll
    for (int i = t; i < T * LR; i += THREADS) {   // the down kernel's partial sums, in split order, then silu
        const int k = i / LR, r = i % LR;
        if constexpr (REUSE) {
            if (m.cached_lo) {
                lo[k][r] = GR_PICK(m, k, lo)[r];
                continue;
            }
        }
        float x = 0.0f;
#pragma unroll
        for (int sp = 0; sp < DOWN_SPLIT; ++sp) if (sp < m.nsplit) x += m.part[((size_t) sp * kFusedGrMaxT + k) * LR + r];
        x /= (float) HC;
        const float v = x / (1.0f + sycl::native::exp(-x));
        lo[k][r] = v;
        if (!LO_ONCE || item_ct1.get_group(2) == 0) GR_PICK(m, k, lo)[r] = v;   // the same values in every block
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    // this lane's token (lane < T), picked once - not per row
    const int pk = lane < T ? lane : 0;
    const float* const pR = GR_PICK(m, pk, R);
    const float* const pWn = GR_PICK(m, pk, w_norm);
    const float* const pRs = GR_PICK(m, pk, rs);
    const bool pApply = GR_PICK(m, pk, apply);
    const float* const pBo = GR_PICK(m, pk, bo_prev);
    const float* const pIp = GR_PICK(m, pk, inj_prev);
    float* const pRout = GR_PICK(m, pk, R_out);
    for (int r = warp; r < HC * COLS; r += WARPS) {
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        const sycl::uint4 *w4 =
            reinterpret_cast<const sycl::uint4 *>(m.a[0].w_up + (size_t)i * LR);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wa = *(w4 + lane);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wb =
            lane < LR / 8 - 32 ? *(w4 + 32 + lane) : sycl::uint4(0, 0, 0, 0);
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            if (!REUSE || !m.cached_norm || pApply) rv = pR[i];
            if (!REUSE || !m.cached_norm) {
                wn = pWn[i];
                rsc = pRs[c];
            }
            apply = pApply;
            if (apply) { bo = pBo[d0 + dd]; ip = pIp[c]; }
        }
        float mine = 0.0f;
        if constexpr (ILP) {   // STRATA_GR_UP_ILP: the T dots first, then their butterflies interleaved step by step -
            float accs[Capacity];   // each value sees warp_sum's shuffles in warp_sum's order: the same bits
#pragma unroll
            for (int k = 0; k < Capacity; ++k) {
                float acc = 0.0f;
                if (k < T) {
                    acc = dot8(wa, lo[k] + lane * 8);
                    if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
                }
                accs[k] = acc;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int k = 0; k < Capacity; ++k)
                    if (k < T) accs[k] += dpct::experimental::permute_sub_group_by_xor(
                                   0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), accs[k], o);
#pragma unroll
            for (int k = 0; k < Capacity; ++k) if (k < T && lane == k) mine = accs[k];
        } else {
#pragma unroll
        for (int k = 0; k < Capacity; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        }
        if (lane < T) {
            if (apply) {
                rv = sycl::fma(bo, 2.0f * sigmoidf_(ip / (float)HC), rv);
                pRout[i] = rv;
            }
            const float x = REUSE && m.cached_norm ? m.xn[(size_t) lane * D + i] : rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int i = t; i < T * COLS; i += THREADS) {
        const int k = i / COLS, col = i - k * COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        GR_PICK(m, k, mixed)[d0 + col] = s / (float) HC;
    }
}

// A770 (2026-12-07): SIMD16 twin of gr_up_multi_kernel<COLS, false, true> at LR 256 (STRATA_A770_GR16=1). A row is
// 32 uint4; lane l of 16 takes chunks l and l+16 and adds their dots first - exactly the xor-16 step of the 32-lane
// butterfly at lane l (v_l + v_l^16) - then xor 8..1 as before, and lane k < T takes token k's sum: the same bits.
template <int COLS>
__dpct_inline__ void gr_up_multi16_kernel(GrMulti m) {
    static_assert(LR == 256, "SIMD16 up: one row is 32 uint4, two per lane");
    static_assert(kFusedGrMaxT <= 16, "SIMD16 up: lane k < T requires kFusedGrMaxT <= 16");
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto &lo = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kFusedGrMaxT][LR]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &g = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kFusedGrMaxT][HC][COLS]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    constexpr int W16 = THREADS / 16;
    const int t = item_ct1.get_local_id(2), lane = t & 15, warp = t >> 4;
    const int T = m.T;
    const int d0 = item_ct1.get_group(2) * COLS;
#pragma unroll
    for (int i = t; i < T * LR; i += THREADS) {   // as gr_up_multi_kernel (LO_ONCE): partial sums in split order, silu
        const int k = i / LR, r = i % LR;
        float x = 0.0f;
#pragma unroll
        for (int sp = 0; sp < DOWN_SPLIT; ++sp) if (sp < m.nsplit) x += m.part[((size_t) sp * kFusedGrMaxT + k) * LR + r];
        x /= (float) HC;
        const float v = x / (1.0f + sycl::native::exp(-x));
        lo[k][r] = v;
        if (item_ct1.get_group(2) == 0) GR_PICK(m, k, lo)[r] = v;
    }
    item_ct1.barrier();
    const int pk = lane < T ? lane : 0;
    const float* const pR = GR_PICK(m, pk, R);
    const float* const pWn = GR_PICK(m, pk, w_norm);
    const float* const pRs = GR_PICK(m, pk, rs);
    const bool pApply = GR_PICK(m, pk, apply);
    const float* const pBo = GR_PICK(m, pk, bo_prev);
    const float* const pIp = GR_PICK(m, pk, inj_prev);
    float* const pRout = GR_PICK(m, pk, R_out);
    auto sg = item_ct1.get_sub_group();
    for (int r = warp; r < HC * COLS; r += W16) {
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(m.a[0].w_up + (size_t) i * LR);
        const sycl::uint4 wa = w4[lane], wb = w4[16 + lane];
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            rv = pR[i];
            wn = pWn[i];
            rsc = pRs[c];
            apply = pApply;
            if (apply) { bo = pBo[d0 + dd]; ip = pIp[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            acc += dot8(wb, lo[k] + (16 + lane) * 8);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) acc += sycl::permute_group_by_xor(sg, acc, o);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = sycl::fma(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                pRout[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    item_ct1.barrier();
    for (int i = t; i < T * COLS; i += THREADS) {
        const int k = i / COLS, col = i - k * COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        GR_PICK(m, k, mixed)[d0 + col] = s / (float) HC;
    }
}

// Consume the normalized product without changing its multiply order.
template<bool LoReady = false>
__dpct_inline__ void gr_up_cached_norm_kernel(GrMulti m) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &lo = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    float[kFusedGrMaxT][LR]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &g = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kFusedGrMaxT][HC][UPM_COLS]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = item_ct1.get_group(2) * UPM_COLS;
#pragma unroll
    for (int i = t; i < T * LR; i += THREADS) {   // the down kernel's partial sums, in split order, then silu
        const int k = i / LR, r = i % LR;
        if constexpr (LoReady) {
            lo[k][r] = m.a[k].lo[r];
        } else {
            float x = 0.0f;
#pragma unroll
            for (int sp = 0; sp < DOWN_SPLIT; ++sp) if (sp < m.nsplit) x += m.part[((size_t) sp * kFusedGrMaxT + k) * LR + r];
            x /= (float) HC;
            const float v = x / (1.0f + sycl::native::exp(-x));
            lo[k][r] = v;
            m.a[k].lo[r] = v;
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const sycl::uint4 *w4 =
            reinterpret_cast<const sycl::uint4 *>(m.a[0].w_up + (size_t)i * LR);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wa = *(w4 + lane);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wb =
            lane < LR / 8 - 32 ? *(w4 + 32 + lane) : sycl::uint4(0, 0, 0, 0);
        float normalized=0.f;
        if(lane<T)normalized=m.xn[size_t(lane)*D+i];
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if(lane<T)g[lane][c][dd]=normalized*sigmoidf_(mine);
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// Pass only the fields used by the prepared-up kernel.
struct GrUpCompactReady {
    const uint16_t* w_up;
    const float* xn;
    const float* lo[kFusedGrMaxT];
    float* mixed[kFusedGrMaxT];
    int T;
};
static_assert(sizeof(GrUpCompactReady)==152);
__dpct_inline__ void gr_up_compact_ready_kernel(GrUpCompactReady m) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &lo = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    float[kFusedGrMaxT][LR]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &g = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kFusedGrMaxT][HC][UPM_COLS]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = item_ct1.get_group(2) * UPM_COLS;
#pragma unroll
    for (int i = t; i < T * LR; i += THREADS) {   // the down kernel's partial sums, in split order, then silu
        const int k = i / LR, r = i % LR;
        lo[k][r]=m.lo[k][r];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const sycl::uint4 *w4 =
            reinterpret_cast<const sycl::uint4 *>(m.w_up + (size_t)i * LR);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wa = *(w4 + lane);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wb =
            lane < LR / 8 - 32 ? *(w4 + 32 + lane) : sycl::uint4(0, 0, 0, 0);
        float normalized=0.f;
        if(lane<T)normalized=m.xn[size_t(lane)*D+i];
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if(lane<T)g[lane][c][dd]=normalized*sigmoidf_(mine);
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.mixed[k][d0 + col] = s / (float) HC;
    }
}

bool g_gr_lo_once = [] {
    const char* value = std::getenv("STRATA_SYCL_GR_LO_ONCE");
    return value && std::atoi(value) != 0;
}();
void launch_gr_up_prepared_lo(const GrMulti& m0, dpct::queue_ptr stream) {
    // #3153's "lo ready" up kernel is the head's REUSE instance of gr_up_multi_kernel with cached_lo set (it reads the rows
    // the reduce wrote, GR_PICK(m, k, lo)); the normalized activation is recomputed (cached_norm off).
    GrMulti m = m0;
    m.cached_lo = true;
    m.cached_norm = false;
    auto properties = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    stream->parallel_for<dpct_kernel_name<class gr_up_prepared_lo_kernel>>(
        sycl::nd_range<3>(sycl::range(1, 1, UPM_BLOCKS) * sycl::range(1, 1, THREADS),
                          sycl::range(1, 1, THREADS)), properties,
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_up_multi_kernel<UPM_COLS, false, false, true>(m); });
}
// gr_more_groups launches (BIG: large GRF, as gr_large_grf)
// A770 (2026-12-07): the multi-token GR read (gr_more_groups) as SIMD16, the Alchemist's native width (SIMD32 is two
// SIMD16 halves there): the sliced down kernel, its reduce and (at LR 256) the up kernel, gr_up_multi16_kernel. The down
// kernel only exchanges values inside aligned groups of 4 lanes (xor 1, 2) and the rows/lanes come from the local id, so
// every sum is the same: the same bits (gr_bench checksums unchanged, 1-6 tokens). Qwen4 35B-A3B UD-Q4_K_XL, 64K,
// --spec 3: 67.8/69.6 -> 62.6/65.2 ms per round, no extra memory. Opt-in (default OFF until verified); STRATA_A770_GR16=1 on.
bool a770_gr16(sycl::queue* q) {
    (void) q;
    static const bool v = [] {
        const char* e = std::getenv("STRATA_A770_GR16");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}
void launch_gr_down_reduce_more(dpct::queue_ptr st, const GrMulti& m) {
    const unsigned nred = unsigned((m.T * GRS_ROWS + 127) / 128);
    strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_down_reduce_more, dpct_kernel_scalar<0>>>(
        sycl::nd_range<3>(sycl::range(1, 1, nred) * sycl::range(1, 1, 128), sycl::range(1, 1, 128)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_down_reduce_kernel<true>(m); });
}
template <bool BIG, int SG>
void launch_gr_down_more_sg(dpct::queue_ptr st, const GrMulti& m) {
    strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> tl(sycl::range<1>((size_t) kFusedGrMaxT * GRS_COLS), cgh);
        const sycl::nd_range<3> nr(sycl::range(1, 1, GRS_SLICES * gr_row_blocks<THREADS>) * sycl::range(1, 1, THREADS), sycl::range(1, 1, THREADS));
        auto body = [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(SG)]] {
            gr_down_sliced_kernel<true>(m, tl.get_multi_ptr<sycl::access::decorated::no>().get());
        };
        if constexpr (BIG)
            cgh.parallel_for<dpct_kernel_name<class gr_down_sliced_more, dpct_kernel_scalar<1 + 2 * (SG == 16)>>>(
                nr, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, body);
        else
            cgh.parallel_for<dpct_kernel_name<class gr_down_sliced_more, dpct_kernel_scalar<0 + 2 * (SG == 16)>>>(nr, body);
    });
    const unsigned nred = unsigned((m.T * GRS_ROWS + 127) / 128);
    strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_down_reduce_more, dpct_kernel_scalar<(BIG ? 1 : 0) + 2 * (SG == 16)>>>(
        sycl::nd_range<3>(sycl::range(1, 1, nred) * sycl::range(1, 1, 128), sycl::range(1, 1, 128)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(SG)]] { gr_down_reduce_kernel<true>(m); });
}
template <bool BIG, int Tokens = 0, int Local = THREADS>
void launch_gr_down_more(dpct::queue_ptr st, const GrMulti& m) {
    if constexpr (Local == THREADS) if (a770_gr16(st)) { launch_gr_down_more_sg<BIG, 16>(st, m); return; }
    strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> tl(sycl::range<1>(size_t(Tokens ? Tokens : kFusedGrMaxT) * GRS_COLS), cgh);
        const sycl::nd_range<3> nr(sycl::range(1, 1, GRS_SLICES * gr_row_blocks<Local>) * sycl::range(1, 1, Local), sycl::range(1, 1, Local));
        auto body = [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
            gr_down_sliced_kernel<true, Tokens, Local>(m, tl.get_multi_ptr<sycl::access::decorated::no>().get());
        };
        if constexpr (BIG)
            cgh.parallel_for<dpct_kernel_name<class gr_down_sliced_more, dpct_kernel_scalar<1>, dpct_kernel_scalar<Tokens>, dpct_kernel_scalar<Local>>>(
                nr, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, body);
        else
            cgh.parallel_for<dpct_kernel_name<class gr_down_sliced_more, dpct_kernel_scalar<0>, dpct_kernel_scalar<Tokens>, dpct_kernel_scalar<Local>>>(nr, body);
    });
    launch_gr_down_reduce_more(st, m);
}
struct Qwen4DownArgs {
    const uint16_t* down;
    const uint16_t* inject;
    const float* xn;
    float* partials;
    int tokens;
};

template<int Tokens>
void qwen4_gr_down(sycl::queue* queue, const GrMulti& m) {
    // Preserve the four-lane dot and the ordered slice reduction. SIMD16
    // holds four rows per subgroup, with one vector load per dot8 activation.
    constexpr int Local = 64, Rows = Local / 4, Parts = GRS_COLS / 8;
    constexpr int Capacity = Tokens ? Tokens : kFusedGrMaxT;
    using V = sycl::float8;
    const Qwen4DownArgs a{m.a[0].w_down, m.a[0].w_inject, m.xn, m.part2, m.T};
    strata::kprof::kp(queue, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<V, 1> tile(size_t(Capacity) * Parts, h);
        h.parallel_for(sycl::nd_range<1>{size_t(GRS_SLICES) * gr_row_blocks<Local> * Local, Local},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int T = Tokens ? Tokens : a.tokens;
                const int id = it.get_local_linear_id(), g = it.get_group_linear_id(), q = id % 4;
                const int slice = g / gr_row_blocks<Local>, column = slice * GRS_COLS;
                const int row = (g % gr_row_blocks<Local>) * Rows + id / 4;
                for (int i = id; i < T * Parts; i += Local) {
                    const auto* src = reinterpret_cast<const V*>(a.xn + size_t(i / Parts) * D + column);
                    tile[i] = src[i % Parts];
                }
                it.barrier(sycl::access::fence_space::local_space);
                const bool active = row < LR || (row < GRS_ROWS && a.inject);
                const auto* weight = row < LR ? a.down + size_t(row) * D :
                    active ? a.inject + size_t(row - LR) * D : a.down;
                const auto* w = reinterpret_cast<const sycl::uint4*>(weight + column);
                sycl::uint4 weights[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    weights[j] = active ? w[q + 4 * j] : sycl::uint4(0);
                const auto sg = it.get_sub_group();
#pragma unroll
                for (int k = 0; k < Capacity; ++k) {
                    if (k >= T) break;
                    float acc = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const auto v = tile[k * Parts + q + 4 * j];
                        const float x[8]{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
                        acc += dot8(weights[j], x);
                    }
                    acc += sycl::permute_group_by_xor(sg, acc, 1);
                    acc += sycl::permute_group_by_xor(sg, acc, 2);
                    if (q == 0 && active)
                        a.partials[(size_t(slice) * kFusedGrMaxT + k) * GRS_ROWS + row] = acc;
                }
            });
    });
    launch_gr_down_reduce_more(queue, m);
}

inline sycl::uint4 qwen4_hc_unpack_words(sycl::uint2 sig, uint32_t exponents, unsigned bias) {
    uint32_t words[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t pair = (i < 2 ? sig.x() : sig.y()) >> (16 * (i % 2));
        const uint32_t bits = exponents >> (8 * i);
        const unsigned e0 = bits & 15u, e1 = (bits >> 4) & 15u;
        const uint32_t exponent0 = e0 == 15 ? 0 : bias + e0;
        const uint32_t exponent1 = e1 == 15 ? 0 : bias + e1;
        words[i] = (pair & 0x7fu) | ((pair & 0x80u) << 8) | (exponent0 << 7) |
                   ((pair & 0x7f00u) << 8) | ((pair & 0x8000u) << 16) | (exponent1 << 23);
    }
    return sycl::uint4(words[0], words[1], words[2], words[3]);
}

template<size_t Elements>
inline void qwen4_hc_down_weights(const uint8_t* packed, int row, int slice,
                                 sycl::sub_group sg, sycl::uint4 (&weights)[4]) {
    using namespace sycl::ext::oneapi::experimental;
    constexpr auto props = properties{data_placement_striped, contiguous_memory, full_group};
    const size_t stripe = (size_t(row) * D + (slice / 4) * (GRS_COLS * 4)) / 8;
    const auto* low_words = reinterpret_cast<const uint32_t*>(packed);
    const auto* exponent_words = reinterpret_cast<const uint32_t*>(packed + Elements);
    const auto* metadata = reinterpret_cast<const uint32_t*>(packed + Elements + Elements / 2);
    using Space = sycl::access::address_space;
    constexpr auto decorated = sycl::access::decorated::yes;
    sycl::uint8 low_bytes;
    sycl::uint4 exponents;
    group_load(sg, sycl::address_space_cast<Space::global_space, decorated>(low_words + stripe * 2),
               low_bytes, props);
    group_load(sg, sycl::address_space_cast<Space::global_space, decorated>(exponent_words + stripe),
               exponents, props);
    constexpr size_t Group = strata::qwen4_bmg::hc_down_exponent_group;
    const unsigned biases = metadata[(size_t(row) * D + slice * GRS_COLS) / (4 * Group)];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned bias = (biases >> (8 * j)) & 255u;
        const uint32_t exponent = exponents[j];
        // The mantissa and low exponent bit are already in the low byte.
        auto expand = [bias](uint32_t delta) {
            const uint32_t zeros = ((delta + 0x01010101u) & 0x08080808u) >> 3;
            return (delta + bias * 0x01010101u) & ~(zeros * 0xffu);
        };
        const uint32_t lo = expand(exponent & 0x07070707u) | ((exponent << 4) & 0x80808080u);
        const uint32_t hi = expand((exponent >> 4) & 0x07070707u) | (exponent & 0x80808080u);
        uint32_t result[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t pair = low_bytes[2 * j + i / 2] >> (16 * (i % 2));
            const uint32_t first = (lo >> (8 * i)) & 255u, second = (hi >> (8 * i)) & 255u;
            result[i] = (pair & 255u) | (first << 8) | ((pair & 0xff00u) << 8) | (second << 24);
        }
        weights[j] = sycl::uint4(result[0], result[1], result[2], result[3]);
    }
}

// One SIMD lane owns an output coordinate. The four subgroups keep the four
// K chains used by the BF16 reference. Load each 8-value segment once for the
// whole window and keep its eight token accumulators in registers.
template<int Rows>
static void qwen4_down_stream(sycl::queue *queue, const GrMulti &m,
                               const uint8_t *packed) {
  constexpr int tile_rows = 16, splits = 4, threads = 64,
                bank_tiles = LR / tile_rows;
  const auto *xn = m.xn;
  auto *partial = m.part2;
  const bool inject = m.a[0].w_inject != nullptr;
  strata::kprof::kp(queue, __FILE__, __func__, __LINE__)
      ->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> sums(splits * Rows * tile_rows, h);
        h.parallel_for(
            sycl::nd_range<2>{
                {size_t(GRS_SLICES), size_t(bank_tiles + 1) * threads},
                {1, threads}},
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
              const int slice = it.get_group(0), tile = it.get_group(1);
              const bool tail = tile == bank_tiles;
              if (tail && !inject)
                return;
              const auto sg = it.get_sub_group();
              const int lane = sg.get_local_linear_id(),
                        part = sg.get_group_linear_id();
              const int lanes = tail ? HC : tile_rows;
              const int ft = tail ? 0 : tile;
              const auto *data =
                  tail ? packed + strata::qwen4_bmg::hc_q8_bytes(size_t(D) * LR)
                       : packed;
              const auto *scales = reinterpret_cast<const sycl::half *>(
                  data + (tail ? size_t(D) * HC : size_t(D) * LR));
              const auto *words = reinterpret_cast<const uint32_t *>(data);
              float sum[Rows]{};
              for (int piece = 0; piece < 4; ++piece) {
                const int key = slice * GRS_COLS + part * 8 + piece * 32;
                const int blk = ft * (D / 32) + key / 32;
                const float scale = float(scales[blk * lanes + (lane % lanes)]);
                sycl::uint2 raw{};
                const int word0 = blk * lanes * 8 + (key % 32) / 4 * lanes;
                if (!tail) {
                  namespace xp = sycl::ext::oneapi::experimental;
                  constexpr auto prop =
                      xp::properties{xp::data_placement_striped, xp::full_group,
                                     xp::contiguous_memory};
                  xp::group_load(
                      sg,
                      sycl::address_space_cast<
                          sycl::access::address_space::global_space,
                          sycl::access::decorated::yes>(words + word0),
                      raw, prop);
                } else {
                  raw[0] = words[word0 + lane % lanes];
                  raw[1] = words[word0 + lanes + lane % lanes];
                }
                const auto fp =
                    raw.as<sycl::vec<int8_t, 8>>().convert<float>() * scale;
#ifdef STRATA_HAS_QWEN4_HC_NATIVE_BF16
                const auto weights = fp.convert<sycl::ext::oneapi::bfloat16,
                                                sycl::rounding_mode::rte>()
                                         .convert<float>();
#else
                const auto bits = fp.as<sycl::uint8>();
                const auto weights =
                    ((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u)
                        .as<sycl::float8>();
#endif
#pragma unroll
                for (int t = 0; t < Rows; ++t) {
                  const auto x =
                      *reinterpret_cast<const sycl::float8 *>(xn + t * D + key);
                  float acc = 0.f;
#pragma unroll
                  for (int k = 0; k < 8; ++k)
                    acc = sycl::fma(weights[k], x[k], acc);
                  sum[t] += acc;
                }
              }
              for (int t = 0; t < Rows; ++t)
                sums[(part * Rows + t) * tile_rows + lane] = sum[t];
              it.barrier(sycl::access::fence_space::local_space);
              if (lane < lanes)
                for (int t = part; t < Rows; t += splits) {
                  const int n = t * tile_rows + lane, step = Rows * tile_rows,
                            row = tail ? LR + lane : tile * tile_rows + lane;
                  partial[(size_t(slice) * kFusedGrMaxT + t) * GRS_ROWS + row] =
                      (sums[n] + sums[n + step]) +
                      (sums[n + 2 * step] + sums[n + 3 * step]);
                }
            });
      });
  launch_gr_down_reduce_more(queue, m);
}

template <int Tokens, bool Packed>
void qwen4_gr_down_reduced(sycl::queue* queue, const GrMulti& m, const uint8_t* packed) {
    constexpr int Lanes = 4, Threads = Lanes * GRS_SLICES;
    const auto* down = m.a[0].w_down;
    const auto* inject = m.a[0].w_inject;
    const auto* xn = m.xn;
    auto* out = m.part;
    float* inject_out[Tokens];
    for (int t = 0; t < Tokens; ++t) {
        inject_out[t] = m.a[t].inject_out;
    }
    strata::kprof::kp(queue, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(Tokens * GRS_SLICES, h);
        h.parallel_for(sycl::nd_range<1>{size_t(GRS_ROWS) * Threads, Threads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                // One work-group owns all 128-channel slices of a weight row.
                // Each slice retains the original four-lane FP32 reduction.
                const int row = it.get_group_linear_id();
                if (row >= LR && !inject) return;
                const int id = it.get_local_linear_id(), lane = id % Lanes, slice = id / Lanes;
                const int column = slice * GRS_COLS;
                const auto sg = it.get_sub_group();
                sycl::uint4 wv[4];
                if constexpr (Packed) {
                    using namespace strata::qwen4_bmg;
                    if (row < LR)
                        qwen4_hc_down_weights<hc_up_elements>(packed, row, slice, sg, wv);
                    else
                        qwen4_hc_down_weights<hc_inject_elements>(packed + hc_down_packed_bytes, row - LR, slice, sg, wv);
                } else {
                    const auto* weights = row < LR ? down + size_t(row) * D : inject + size_t(row - LR) * D;
                    const auto* w = reinterpret_cast<const sycl::uint4*>(weights + column);
#pragma unroll
                    for (int j = 0; j < 4; ++j) wv[j] = w[lane + 4 * j];
                }
#pragma unroll
                for (int k = 0; k < Tokens; ++k) {
                    const auto* x = reinterpret_cast<const sycl::float8*>(xn + size_t(k) * D + column);
                    float sum = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const auto v = x[lane + 4 * j];
                        const float activation[8]{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
                        sum += dot8(wv[j], activation);
                    }
                    sum += sycl::permute_group_by_xor(sg, sum, 1);
                    sum += sycl::permute_group_by_xor(sg, sum, 2);
                    if (lane == 0) partial[k * GRS_SLICES + slice] = sum;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (id < Tokens) {
                    float sum = 0.f;
#pragma unroll
                    for (int slice_idx = 0; slice_idx < GRS_SLICES; ++slice_idx)
                        sum += partial[id * GRS_SLICES + slice_idx];
                    if (row < LR) out[size_t(id) * LR + row] = sum;
                    else inject_out[id][row - LR] = sum;
                }
            });
    });
}

template <bool BIG, int Tokens = 0>
void launch_gr_up_more(dpct::queue_ptr st, const GrMulti& m) {
    if constexpr (LR == 256) if (a770_gr16(st)) {
        const sycl::nd_range<3> nr(sycl::range(1, 1, UPM_BLOCKS_MORE) * sycl::range(1, 1, THREADS), sycl::range(1, 1, THREADS));
        auto body = [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] { gr_up_multi16_kernel<UPM_COLS_MORE>(m); };
        if constexpr (BIG)
            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_multi_more16, dpct_kernel_scalar<1>, dpct_kernel_scalar<Tokens>>>(
                nr, sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync,
                                                                sycl::ext::intel::experimental::grf_size<256>}, body);
        else
            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_multi_more16, dpct_kernel_scalar<0>, dpct_kernel_scalar<Tokens>>>(
                nr, sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync}, body);
        return;
    }
    const sycl::nd_range<3> nr(sycl::range(1, 1, UPM_BLOCKS_MORE) * sycl::range(1, 1, THREADS), sycl::range(1, 1, THREADS));
    auto body = [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_up_multi_kernel<UPM_COLS_MORE, false, true, false, Tokens>(m); };
    if constexpr (BIG)
        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_multi_more, dpct_kernel_scalar<1>, dpct_kernel_scalar<Tokens>>>(
            nr, sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync,
                                                            sycl::ext::intel::experimental::grf_size<256>}, body);
    else
        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_multi_more, dpct_kernel_scalar<0>, dpct_kernel_scalar<Tokens>>>(
            nr, sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync}, body);
}


struct Q81Block {sycl::half2 ds;int8_t qs[32];};
static_assert(sizeof(Q81Block)==36 && offsetof(Q81Block,qs)==4);

struct Qwen4UpRow {
    const float* R;
    const float* bo;
    const float* inj;
    float* R_out;
    float* lo;
    float* mixed;
    bool apply;
};
template<int Rows>
struct Qwen4UpArgs {
    Qwen4UpRow row[Rows];
    Q81Block* q8[Rows];
    const void* weights;
    const float* xn;
    const float* part;
    int tokens;
};

// Verified dense batches keep each token's fields at a fixed stride. Passing one
// base row avoids the device-private array that variable indexing otherwise needs.
struct Qwen4StridedUpArgs {
    Qwen4UpRow base;
    Q81Block* q8;
    const void* weights;
    const float* xn;
    const float* part;
    int tokens;
};

static bool qwen4_up_strided(const GrMulti& m) {
    const auto& a = m.a[0];
    if (!a.lo || !a.mixed || !a.q8_mixed ||
        (a.apply && (!a.R || !a.R_out || !a.inj_prev || !a.bo_prev))) return false;
    for (int t = 1; t < m.T; ++t) {
        const auto& b = m.a[t];
        if (b.apply != a.apply || b.lo != a.lo + t * LR || b.mixed != a.mixed + t * N ||
            reinterpret_cast<const Q81Block*>(b.q8_mixed) !=
                reinterpret_cast<const Q81Block*>(a.q8_mixed) + t * (N / 32)) return false;
        if (a.apply && (b.R != a.R + t * D || b.R_out != a.R_out + t * D ||
                        b.bo_prev != a.bo_prev + t * N || b.inj_prev != a.inj_prev + t * HC)) return false;
    }
    return true;
}

template<int T> inline Qwen4UpRow up_row(const Qwen4UpArgs<T>& a, int t) { return a.row[t]; }
inline Qwen4UpRow up_row(const Qwen4StridedUpArgs& a, int t) {
    const auto& r = a.base;
    return {r.apply ? r.R + t * D : r.R, r.apply ? r.bo + t * N : r.bo,
            r.apply ? r.inj + t * HC : r.inj, r.apply ? r.R_out + t * D : r.R_out,
            r.lo + t * LR, r.mixed + t * N, r.apply};
}
template<int T> inline Q81Block* up_q8(const Qwen4UpArgs<T>& a, int t) { return a.q8[t]; }
inline Q81Block* up_q8(const Qwen4StridedUpArgs& a, int t) { return a.q8 + t * (N / 32); }

inline void qwen4_hc_up_weights(const uint8_t* packed, size_t row_base, int lane,
                               sycl::sub_group sg, sycl::uint4& first, sycl::uint4& second) {
    using namespace sycl::ext::oneapi::experimental;
    constexpr auto props = properties{data_placement_striped, contiguous_memory, full_group};
    constexpr size_t Elements = strata::qwen4_bmg::hc_up_elements;
    using Space = sycl::access::address_space;
    constexpr auto decorated = sycl::access::decorated::yes;
    const auto* sig = reinterpret_cast<const uint32_t*>(packed);
    const auto* exp = reinterpret_cast<const uint32_t*>(packed + Elements);
    const auto* metadata = reinterpret_cast<const uint32_t*>(packed + Elements + Elements / 2);
    sycl::uint4 low;
    sycl::uint2 high;
    group_load(sg, sycl::address_space_cast<Space::global_space, decorated>(sig + row_base * 2), low, props);
    group_load(sg, sycl::address_space_cast<Space::global_space, decorated>(exp + row_base), high, props);
    const unsigned bias = metadata[row_base / 32] >> (8 * (lane / 8));
    first = qwen4_hc_unpack_words({low[0], low[1]}, high[0], bias & 255u);
    second = qwen4_hc_unpack_words({low[2], low[3]}, high[1], (bias >> 16) & 255u);
}

#ifdef STRATA_Q4_LITE
template <bool VectorRne> inline sycl::uint4 qwen4_hc_q6_pack8(uint32_t a, uint32_t b, float scale) {
    constexpr uint32_t mask = 0xfc00fc00u;
    const sycl::uint4 words((a << 8) & mask, a & mask, (b << 8) & mask, b & mask);
    const auto v = words.as<sycl::short8>().convert<float>();
    const auto unscaled = sycl::float8(v[0], v[2], v[1], v[3], v[4], v[6], v[5], v[7]);
    const auto weights = unscaled * scale;
#ifdef STRATA_HAS_QWEN4_HC_NATIVE_BF16
    if constexpr (VectorRne) return weights.convert<sycl::ext::oneapi::bfloat16, sycl::rounding_mode::rte>().as<sycl::uint4>();
#endif
    sycl::uint4 result;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t out = 0;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const auto bits = sycl::bit_cast<uint32_t>(float(weights[2 * i + j]));
            const uint32_t bf16 = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
            out |= bf16 << (j * 16);
        }
        result[i] = out;
    }
    return result;
}
// The packet layout is defined by pack_hc_up_q6. Two adjacent lanes
// serve one pair of scales and use complementary halves of both groups.
template <bool VectorRne, bool Aligned = false>
inline void qwen4_hc_q6_pair(const uint8_t* data, size_t row, sycl::sub_group sg, sycl::uint4& first, sycl::uint4& second) {
    const int lane = sg.get_local_linear_id();
#else
template<bool VectorRne>
inline sycl::uint4 qwen4_hc_up_q6_words(const uint8_t* packed, size_t chunk) {
    constexpr size_t elements = strata::qwen4_bmg::hc_up_elements;
    const uint32_t low = reinterpret_cast<const uint32_t*>(packed)[chunk];
    const uint32_t high = reinterpret_cast<const uint16_t*>(packed + elements / 2)[chunk];
    const float scale = reinterpret_cast<const float*>(packed + 3 * elements / 4)[chunk / 2];
#ifdef STRATA_HAS_QWEN4_HC_NATIVE_BF16
    if constexpr (VectorRne) {
        const sycl::uint8 low_shifts(0, 4, 8, 12, 16, 20, 24, 28);
        const sycl::uint8 high_shifts(0, 2, 4, 6, 8, 10, 12, 14);
        const sycl::uint8 nibbles = (sycl::uint8(low) >> low_shifts) & 15u;
        const sycl::uint8 upper = (sycl::uint8(high) >> high_shifts) & 3u;
        const sycl::int8 codes = (nibbles | (upper << 4)).as<sycl::int8>() - 32;
        const sycl::float8 weights = codes.convert<float>() * scale;
        // oneAPI's vector conversion emits the eight-element BF16 RNE builtin.
        return weights.convert<sycl::ext::oneapi::bfloat16, sycl::rounding_mode::rte>().as<sycl::uint4>();
    }
#endif
#endif
    sycl::uint4 words;
#ifdef STRATA_Q4_LITE
    if constexpr (Aligned) data = static_cast<const uint8_t*>(__builtin_assume_aligned(data, 16));
    __builtin_memcpy(&words, data + row * 256 + 16 * lane, 16);
    const uint32_t a = words[0], b = words[1], c = words[2];
    const uint32_t d = ((a & 0x03030303u) << 2) | ((b & 0x03030303u) << 4) | ((c & 0x03030303u) << 6);
    const float scale = sycl::bit_cast<float>(words[3]);
    const float other = sycl::permute_group_by_xor(sg, scale, 1);
    first = qwen4_hc_q6_pack8<VectorRne>(a, b, lane & 1 ? other : scale);
    second = qwen4_hc_q6_pack8<VectorRne>(c, d, lane & 1 ? scale : other);
#else
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int k = 2 * pair + j;
            const int code = int(((low >> (4 * k)) & 15u) | (((high >> (2 * k)) & 3u) << 4)) - 32;
            // The packer checks the reconstructed words on the host. Use
            // the same finite RNE conversion on every SYCL target.
            const auto bits = sycl::bit_cast<uint32_t>(float(code) * scale);
            const auto bf16 = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
            word |= bf16 << (16 * j);
        }
        words[pair] = word;
    }
    return words;
#endif
}

#ifdef STRATA_Q4_LITE
// One row of pack_hc_up_q4k: this lane's sixteen weights, each rounded to BF16 as the stored matrix is.
inline void qwen4_hc_q4k_pair(const uint8_t* data, size_t row, sycl::sub_group sg, float (&first)[8], float (&second)[8]) {
#pragma clang fp contract(off) reassociate(off)
    using namespace sycl::ext::oneapi::experimental;
    constexpr auto props = properties{data_placement_striped, contiguous_memory, full_group};
    using Space = sycl::access::address_space;
    constexpr auto decorated = sycl::access::decorated::yes;
    const auto* w = reinterpret_cast<const uint32_t*>(data + row * strata::qwen4_bmg::hc_up_q4k_row_bytes);
    sycl::uint2 codes;
    uint32_t side;
    group_load(sg, sycl::address_space_cast<Space::global_space, decorated>(w), codes, props);
    group_load(sg, sycl::address_space_cast<Space::global_space, decorated>(w + 32), side, props);
    uint32_t f = (side >> 24) << (8 * (sg.get_local_linear_id() & 3));
    f |= sycl::permute_group_by_xor(sg, f, 1);
    f |= sycl::permute_group_by_xor(sg, f, 2);
    const auto factors = sycl::bit_cast<sycl::vec<sycl::half, 2>>(f);
    const float d = factors[0], m = factors[1];
    const float scale[2] = {d * float(side & 63u), d * float((side >> 12) & 63u)};
    const float low[2] = {m * float((side >> 6) & 63u), m * float((side >> 18) & 63u)};
    auto value = [](uint32_t code, float a, float b) {
#pragma clang fp contract(off) reassociate(off)
        const float scaled = float(code) * a;
        const uint32_t bits = sycl::bit_cast<uint32_t>(float(scaled - b));
        return sycl::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    };
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        first[j] = value((codes[0] >> (4 * j)) & 15u, scale[0], low[0]);
        second[j] = value((codes[1] >> (4 * j)) & 15u, scale[1], low[1]);
    }
}
// dot8's sum over weights already unpacked
__dpct_inline__ float dot8f(const float (&w)[8], const float* x) {
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc = sycl::fma(w[j], (float) x[j], acc);
    return acc;
}
#endif

template<int Tokens, bool Packed, bool Quant, int Q6 = 0, bool Strided = false>
// The Qwen4 low-rank up dot has 32 groups of eight products. Pair the
// groups from the first step of the existing reduction in a SIMD16 kernel.
void qwen4_gr_up(sycl::queue* q, const GrMulti& m, const uint8_t* packed_up) {
    constexpr int Width = strata::qwen4_bmg::hc_up_lanes;
    constexpr int Threads = Quant ? 512 : 256, Columns = Quant ? 32 : 16;
    constexpr int Capacity = Tokens ? Tokens : kFusedGrMaxT;
    std::conditional_t<Strided, Qwen4StridedUpArgs, Qwen4UpArgs<Capacity>> a{};
    a.weights = Packed ? static_cast<const void*>(packed_up) : m.a[0].w_up;
    a.xn = m.xn; a.part = m.part; a.tokens = m.T;
    if constexpr (Strided) {
        const auto& v = m.a[0];
        a.base = {v.R, v.bo_prev, v.inj_prev, v.R_out, v.lo, v.mixed, v.apply};
        a.q8 = reinterpret_cast<Q81Block*>(v.q8_mixed);
    } else {
        for (int k = 0; k < m.T; ++k) {
            const auto& v = m.a[k];
            a.row[k] = {v.R, v.bo_prev, v.inj_prev, v.R_out, v.lo, v.mixed, v.apply};
            if constexpr (Quant) a.q8[k] = reinterpret_cast<Q81Block*>(v.q8_mixed);
        }
    }
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float,1> lo(size_t(Capacity) * LR, h);
        sycl::local_accessor<float,1> weighted(size_t(Capacity) * HC * Columns, h);
        h.parallel_for(sycl::nd_range<1>{size_t(N / Columns) * Threads, Threads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Width)]] {
                const int t = it.get_local_linear_id(), lane = t % Width, warp = t / Width;
                const int T = Tokens ? Tokens : a.tokens;
                const int column = it.get_group_linear_id() * Columns;
                for (int i = t; i < T * LR; i += Threads) {
                    if (a.part == nullptr) {   // the tiled down read wrote the SiLU rows
                        lo[i] = up_row(a, i / LR).lo[i % LR];
                        continue;
                    }
                    const float x = (0.f + a.part[i]) / float(HC);
                    const float y = x / (1.f + sycl::native::exp(-x));
                    lo[i] = y;
                    if (it.get_group_linear_id() == 0) up_row(a, i / LR).lo[i % LR] = y;
                }
                it.barrier(sycl::access::fence_space::local_space);
                const auto sg = it.get_sub_group();
                const Qwen4UpRow row = up_row(a, lane < T ? lane : 0);
                for (int r = warp; r < HC * Columns; r += Threads / Width) {
                    const int stream = r / Columns, d = column + r % Columns;
                    const int i = stream * N + d;
                    const size_t row_base = size_t(i) * (LR / 8);
                    sycl::uint4 wa, wb;
#ifdef STRATA_Q4_LITE
                    float fa[8], fb[8];
                    if constexpr (Q6 == 3) qwen4_hc_q4k_pair(static_cast<const uint8_t*>(a.weights), i, sg, fa, fb);
                    else
#endif
                    if constexpr (Q6) {
                        const auto* codes = static_cast<const uint8_t*>(a.weights);
#ifdef STRATA_Q4_LITE
                        qwen4_hc_q6_pair<Q6 == 2>(codes, i, sg, wa, wb);
#else
                        wa = qwen4_hc_up_q6_words<Q6 == 2>(codes, row_base + lane);
                        wb = qwen4_hc_up_q6_words<Q6 == 2>(codes, row_base + lane + Width);
#endif
                    } else if constexpr (Packed) {
                        qwen4_hc_up_weights(static_cast<const uint8_t*>(a.weights), row_base, lane, sg, wa, wb);
                    } else {
                        const auto* weights = static_cast<const sycl::uint4*>(a.weights) + row_base;
                        wa = weights[lane];
                        wb = weights[lane + Width];
                    }
                    float mine = 0.f;
#pragma unroll
                    for (int k = 0; k < Capacity; ++k) {
                        if (k >= T) break;
                        const auto* x = lo.get_multi_ptr<sycl::access::decorated::no>().get() + k * LR;
                        float sum;
#ifdef STRATA_Q4_LITE
                        if constexpr (Q6 == 3) {
                            sum = dot8f(fa, x + lane * 8);
                            sum += dot8f(fb, x + (lane + Width) * 8);
                        } else
#endif
                        {
                            sum = dot8(wa, x + lane * 8);
                            sum += dot8(wb, x + (lane + Width) * 8);
                        }
#pragma unroll
                        for (int offset = Width / 2; offset; offset /= 2)
                            sum += sycl::permute_group_by_xor(sg, sum, offset);
                        if (lane == k) mine = sum;
                    }
                    if (lane < T) {
                        if (row.apply) {
                            const float ip = 2.f * sigmoidf_(row.inj[stream] / float(HC));
                            row.R_out[i] = sycl::fma(row.bo[d], ip, row.R[i]);
                        }
                        const float norm = a.xn[size_t(lane) * D + i];
                        weighted[lane * HC * Columns + r] = norm * sigmoidf_(mine);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                auto mixed = [&](int k, int d) {
                    float sum = 0.f;
#pragma unroll
                    for (int c = 0; c < HC; ++c)
                        sum += weighted[(k * HC + c) * Columns + d];
                    return sum / float(HC);
                };
                if constexpr (Quant) {
                    // Each subgroup owns one Q8_1 block. Pair the two halves
                    // before continuing the quantizer's original XOR tree.
                    for (int i = t; i < T * Width; i += Threads) {
                        const int k = i / Width, d = i % Width;
                        const float low = mixed(k, d), high = mixed(k, d + Width);
                        up_row(a, k).mixed[column + d] = low;
                        up_row(a, k).mixed[column + d + Width] = high;
                        float sum = low + high;
                        float maximum = sycl::fmax(sycl::fabs(low), sycl::fabs(high));
#pragma unroll
                        for (int offset = Width / 2; offset; offset /= 2) {
                            sum += sycl::permute_group_by_xor(sg, sum, offset);
                            maximum = sycl::fmax(maximum, sycl::permute_group_by_xor(sg, maximum, offset));
                        }
                        const float scale = q8_1_finite(maximum / 127.f);
                        auto& block = up_q8(a, k)[column / Columns];
                        block.qs[d] = q8_1_quant(low, scale, maximum);
                        block.qs[d + Width] = q8_1_quant(high, scale, maximum);
                        if (d == 0) block.ds = q8_1_ds(scale, sum);
                    }
                } else {
                    for (int i = t; i < T * Columns; i += Threads) {
                        const int k = i / Columns, d = i % Columns;
                        up_row(a, k).mixed[column + d] = mixed(k, d);
                    }
                }
            });
    });
}
#ifdef STRATA_Q4_LITE

#ifdef STRATA_HAS_QWEN4_HC_NATIVE_BF16
// A group covers sixteen output channels and the same four 8-element
// accumulators as qwen4_down_stream. One work-item reads all token rows
// for its lane. The last tile contains only the four injection outputs.
namespace qwen4_hc_tile {
using namespace sycl::ext::intel::esimd;
using F = simd<float, 16>;
using BF = sycl::ext::oneapi::bfloat16;
template <int Rows> class Down;

static bool strided(const GrMulti& m) {
    if (!qwen4_up_strided(m)) return false;
    if (!m.a[0].w_inject) return true;
    if (!m.a[0].inject_out) return false;
    for (int t = 1; t < m.T; ++t)
        if (m.a[t].inject_out != m.a[0].inject_out + t * HC) return false;
    return true;
}

template <int Rows> class ColumnReduce;

// Every slice contains up to kFusedGrMaxT complete rows. Read a rectangle
// from 16 successive slices, keeping the ascending FP32 sum for each column.
template <int Rows>
void reduce_columns(sycl::queue* q, const GrMulti& m) {
    constexpr int step = kFusedGrMaxT * GRS_ROWS, tiles = LR / 16 + 1;
    const float* partial = m.part2;
    const bool inject = m.a[0].w_inject != nullptr;
    float* lo = m.a[0].lo;
    float* inj = m.a[0].inject_out;
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->template parallel_for<ColumnReduce<Rows>>(
        sycl::nd_range<1>{Rows * tiles, 1}, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int row = it.get_global_id(0) / tiles, col = it.get_global_id(0) % tiles * 16;
            const int start = row * GRS_ROWS + col;
            if (col == LR) {
                if (!inject) return;
                simd<float, 4> value = 0.f;
#pragma unroll 1
                for (int s = 0; s < GRS_SLICES; s += 16) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) value += block_load<float, 4>(partial + (s + j) * step + start);
                }
                block_store<float, 4>(inj + row * HC, value);
                return;
            }
            F total = 0.f;
#pragma unroll 1
            for (int s = 0; s < GRS_SLICES; s += 16) {
                auto x = load_2d<float, 16, 16>(partial, step * 4 - 1, GRS_SLICES - 1, step * 4 - 1, start, s);
#pragma unroll
                for (int j = 0; j < 16; ++j) total += x.select<16, 1>(j * 16);
            }
            F v = (total + 0.f) * .25f;
            block_store<float, 16>(lo + row * LR + col, div_ieee(v, F(1.f + sycl::ext::intel::esimd::exp(-v))));
        });
}

// Keep the four injection rows out of the inner loop over the
// sixteen-output tiles. Each work-group always sees just one layout.
template <int Rows, bool Fused, bool Tail>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void project_down_slice(
    const uint8_t* packed, const float* xn, float* partial, int tile, int slice) {
    constexpr int slice_bytes = 16 * sizeof(float);
    constexpr int Size = Tail ? 4 : 16;
    using V = simd<float, Size>;
    const uint8_t* data = Tail ? packed + strata::qwen4_bmg::hc_q8_bytes(size_t(D) * LR) : packed;
    const auto* scales = reinterpret_cast<const uint16_t*>(data + (Tail ? D * HC : D * LR));
    const auto* codes = reinterpret_cast<const uint32_t*>(data);
    const int block = (Tail ? 0 : tile) * (D / 32) + slice * 4;
    V sums[4][Rows];
#pragma unroll
    for (int part = 0; part < 4; ++part)
#pragma unroll
        for (int t = 0; t < Rows; ++t) sums[part][t] = 0.f;
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        // Keep the live weight tiles bounded for the wider windows.
#pragma unroll (Fused ? 4 : 1)
        for (int i = 0; i < 4; ++i) {
            const int kb = block + i, key = slice * 128 + i * 32 + pair * 16;
            auto dh = block_load<uint16_t, Size>(scales + kb * Size);
            auto bytes = block_load<uint32_t, Size * 4>(codes + (kb * 8 + pair * 4) * Size);
            V d = dh.template bit_cast_view<sycl::half>().read();
            auto raw = load_2d<float, 16, Rows>(xn, D * 4 - 1, Rows - 1, D * 4 - 1, key, 0);
#pragma unroll
            for (int side = 0; side < 2; ++side) {
                V z[Rows];
#pragma unroll
                for (int t = 0; t < Rows; ++t) z[t] = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int pos = (side * 8 + (j / 4) * 4) * Size + j % 4;
                    simd<int8_t, Size> quants = bytes.template bit_cast_view<int8_t>().template select<Size, 4>(pos);
                    V w = convert<float>(convert<BF>(convert<float>(quants) * d));
#pragma unroll
                    for (int t = 0; t < Rows; ++t) {
                        const float x = raw[t * 16 + side * 8 + j];
                        z[t] = sycl::ext::intel::experimental::esimd::fma(w, V(x), z[t]);
                    }
                }
#pragma unroll
                for (int t = 0; t < Rows; ++t) sums[pair * 2 + side][t] += z[t];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
        F y = 0.f;
        y.select<Size, 1>(0) = (sums[0][t] + sums[1][t]) + (sums[2][t] + sums[3][t]);
        if constexpr (Fused) {
            slm_block_store<float, 16>((t * GRS_SLICES + slice) * slice_bytes, y);
        } else {
            float* dst = partial + (slice * kFusedGrMaxT + t) * GRS_ROWS + tile * 16;
            if constexpr (!Tail) block_store<float, 16>(dst, y);
            else block_store<float, 4>(dst, simd<float, 4>(y.select<4, 1>(0)));
        }
    }
}

template <int Rows> class DownColumns;

template <int Rows, bool Fused>
void down_tiles(sycl::queue* q, const GrMulti& m, const uint8_t* packed, const uint8_t* next) {
    const float* xn = m.xn;
    float* partial = m.part2;
    const bool inject = m.a[0].w_inject != nullptr;
    constexpr int banks = LR / 16;
    constexpr int workers = Fused ? GRS_SLICES : 1;
    constexpr int slice_bytes = 16 * sizeof(float);
    static_assert(GRS_SLICES % 16 == 0 && GRS_SLICES >= Rows);
    using Kernel = std::conditional_t<Fused, DownColumns<Rows>, Down<Rows>>;
    float* lo = m.a[0].lo;
    float* inj = m.a[0].inject_out;
    // An ESIMD work-item owns 16 outputs of one 128-element slice.
    // Read adjacent pairs of eight inputs together. Keep the four
    // accumulators separate until the original pairwise reduction.
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->template parallel_for<Kernel>(
        sycl::nd_range<1>{GRS_SLICES * (banks + 1), workers}, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            // In the fused path a whole group owns one output tile, so
            // the optional injection tile takes the same branch for all slices.
            if constexpr (Fused) slm_init<Rows * GRS_SLICES * slice_bytes>();
            const int id = it.get_global_id(0);
            const int tile = Fused ? it.get_group(0) : id / GRS_SLICES;
            const int slice = Fused ? it.get_local_id(0) : id % GRS_SLICES;
            const bool tail = tile == banks;
            if (tail && !inject) return;
            if (tail)
                project_down_slice<Rows, Fused, true>(packed, xn, partial, tile, slice);
            else
                project_down_slice<Rows, Fused, false>(packed, xn, partial, tile, slice);
            if constexpr (Fused) {
                // Cover the codes and scales evenly with 512 KiB of hints.
                constexpr int words = 64;
                constexpr int stride = 240;
                static_assert(!Fused || banks * GRS_SLICES * stride * sizeof(uint64_t) ==
                                        strata::qwen4_bmg::hc_up_column_bytes);
                if (!tail) {
                    const size_t block = size_t(tile) * GRS_SLICES + slice;
                    auto hints = properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};
                    prefetch<uint64_t, words>(reinterpret_cast<const uint64_t*>(next) + block * stride, hints);
                }
                barrier();
                // One worker per token folds the slices in the original FP32 order.
                const int row = slice;
                if (row >= Rows) return;
                F total = 0.f;
#pragma unroll 1
                for (int s = 0; s < GRS_SLICES; s += 16) {
#pragma unroll
                    for (int j = 0; j < 16; j += 4) {
                        auto data4 = slm_block_load<float, 64>((row * GRS_SLICES + s + j) * slice_bytes);
#pragma unroll
                        for (int k = 0; k < 4; ++k) total += data4.select<16, 1>(k * 16);
                    }
                }
                if (tail) {
                    block_store<float, 4>(inj + row * HC, simd<float, 4>(total.select<4, 1>(0)));
                } else {
                    F v = (total + 0.f) * .25f;
                    block_store<float, 16>(lo + row * LR + tile * 16, div_ieee(v, F(1.f + sycl::ext::intel::esimd::exp(-v))));
                }
            }
        });
}

template <int Rows>
void down(sycl::queue* q, const GrMulti& m, const uint8_t* packed, bool columns) {
    down_tiles<Rows, false>(q, m, packed, nullptr);
    if (columns) {
        reduce_columns<Rows>(q, m);
        return;
    }
    // The tiled up projection consumes only the SiLU result. Keep
    // the FP32 slice order and write directly to the two output planes.
    float* partial = m.part2;
    const bool inject = m.a[0].w_inject != nullptr;
    auto* lo = m.a[0].lo;
    auto* inj = m.a[0].inject_out;
    constexpr int groups = (Rows * GRS_ROWS + 127) / 128;
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->parallel_for(
        sycl::nd_range<1>{groups * 128, 128}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int i = it.get_global_linear_id();
            if (i >= Rows * GRS_ROWS) return;
            const int k = i / GRS_ROWS, r = i % GRS_ROWS;
            if (r >= LR && !inject) return;
            const float x = gr_down_reduce_slices<true>(partial + i);
            if (r < LR) lo[k * LR + r] = gr_low_rank_silu(x);
            else inj[k * HC + r - LR] = x;
        });
}
} // namespace qwen4_hc_tile
#endif

#ifdef STRATA_HAS_QWEN4_HC_NATIVE_BF16
namespace qwen4_hc_tile {
// One SIMD16 subgroup owns a column across all streams. Share its two
// activation vectors between the projections and preserve the butterfly,
// sigmoid rounding and stream order of qwen4_gr_up.
template <int Rows>
void up(sycl::queue* q, const GrMulti& m, const uint8_t* weights) {
    constexpr int Width = 16, Columns = 32, Threads = Width * Columns;
    const float* lo = m.a[0].lo;
    const float* xn = m.xn;
    auto* output = m.a[0].mixed;
    auto* blocks = reinterpret_cast<Q81Block*>(m.a[0].q8_mixed);
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> mixed(Rows * Columns, h);
        h.parallel_for(sycl::nd_range<1>{size_t(N / Columns) * Threads, Threads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Width)]] {
                const auto sg = it.get_sub_group();
                const int d = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
                const int column = it.get_group_linear_id() * Columns;
                // A subgroup calculates four streams for one output column.
                // The two halves of each group still cover k and k+128.
                sycl::uint4 wa[HC], wb[HC];
#pragma unroll
                for (int u = 0; u < HC; u++) {
                    const int i = u * N + column + d;
                    qwen4_hc_q6_pair<true, true>(weights, i, sg, wa[u], wb[u]);
                }
                float all[Rows][HC];
#pragma unroll
                for (int k = 0; k < Rows; k++) {
                    const float* x = lo + k * LR;
                    const auto a = *reinterpret_cast<const sycl::float8*>(x + lane * 8);
                    const auto b = *reinterpret_cast<const sycl::float8*>(x + (lane + Width) * 8);
                    const float xa[8]{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]};
                    const float xb[8]{b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]};
#pragma unroll
                    for (int u = 0; u < HC; u++) {
                        float sum = dot8(wa[u], xa);
                        sum += dot8(wb[u], xb);
                        all[k][u] = sum;
                    }
                }
                // Reduce the columns of all active rows together. At each
                // step half of the row/stream combinations move to the other
                // half-subgroup instead of repeating the same add everywhere.
                // Preserve the 8, 4, 2, 1 reduction used after dot8.
                constexpr int Batch = Rows <= 2 ? 2 : (Rows <= 4 ? 4 : 8);
                constexpr int Streams = Batch <= 4 ? 4 : 2;
                constexpr int Step = Width / (Batch * Streams);
                const int row = (lane / Step) % Batch, stream = lane / (Batch * Step);
                float value = 0.f;
#pragma unroll
                for (int base = 0; base < HC; base += Streams) {
                    float work[Batch * Streams]{};
#pragma unroll
                    for (int k = 0; k < Rows; ++k)
#pragma unroll
                        for (int u = 0; u < Streams; ++u)
                            work[u * Batch + k] = all[k][base + u];
#pragma unroll
                    for (int span = Batch * Streams / 2; span > 0; span /= 2) {
                        const bool high = (lane & (span * Step)) != 0;
#pragma unroll
                        for (int i = 0; i < span; ++i) {
                            const float a = work[i], b = work[i + span];
                            const float peer = sycl::permute_group_by_xor(sg, high ? a : b, span * Step);
                            work[i] = (high ? b : a) + peer;
                        }
                    }
                    float gate = work[0];
#pragma unroll
                    for (int offset = Step / 2; offset > 0; offset >>= 1)
                        gate += sycl::shift_group_left(sg, gate, offset);
                    float term = 0.f;
                    if (row < Rows && lane % Step == 0) {
                        const float norm = xn[size_t(row) * D + (base + stream) * N + column + d];
                        term = sycl::fma(norm, sigmoidf_(gate), 0.f);
                    }
                    // Keep the individual rounded products and add streams
                    // in order. Only stream zero stores a result.
#pragma unroll
                    for (int u = 0; u < Streams; ++u)
                        value += u == 0 ? term : sycl::permute_group_by_xor(sg, term, u * Batch * Step);
                }
                if (row < Rows && stream == 0 && lane % Step == 0) mixed[row * Columns + d] = value / float(HC);
                it.barrier(sycl::access::fence_space::local_space);
                if (d < Rows) {
                    const float low = mixed[d * Columns + lane], high = mixed[d * Columns + lane + Width];
                    output[d * N + column + lane] = low;
                    output[d * N + column + lane + Width] = high;
                    float sum = low + high;
                    float maximum = sycl::fmax(sycl::fabs(low), sycl::fabs(high));
#pragma unroll
                    for (int offset = Width / 2; offset; offset /= 2) {
                        sum += sycl::permute_group_by_xor(sg, sum, offset);
                        maximum = sycl::fmax(maximum, sycl::permute_group_by_xor(sg, maximum, offset));
                    }
                    const float scale = q8_1_finite(maximum / 127.f);
                    auto& block = blocks[(d * N + column) / Columns];
                    block.qs[lane] = q8_1_quant(low, scale, maximum);
                    block.qs[lane + Width] = q8_1_quant(high, scale, maximum);
                    if (lane == 0) block.ds = q8_1_ds(scale, sum);
                }
            });
    });
}

// Each pair of 32-element Q8 blocks occupies two consecutive entries
// in the low and high planes. Emit the same half scale and integer sums
// as the ordinary Q5_K input conversion, before discarding the codes.
SYCL_ESIMD_FUNCTION ESIMD_INLINE void write_q5_plane(Qwen4GdnQ5Input& out, int block, simd<int, 32> codes, float scale) {
    const int start = block & ~1;
    auto* data = block & 1 ? out.high : out.low;
    auto* scales = block & 1 ? out.high_scale : out.low_scale;
    auto* totals = block & 1 ? out.high_sum : out.low_sum;
    block_store<int8_t, 32>(reinterpret_cast<int8_t*>(data + start), convert<int8_t>(codes));
    simd<int, 2> sums;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        auto v = codes.select<16, 1>(16 * h).read();
        auto s8 = v.select<8, 1>(0).read() + v.select<8, 1>(8).read();
        auto s4 = s8.select<4, 1>(0).read() + s8.select<4, 1>(4).read();
        auto s2 = s4.select<2, 1>(0).read() + s4.select<2, 1>(2).read();
        sums[h] = s2[0] + s2[1];
    }
    block_store<int, 2>(totals + start, sums);
    block_store<float, 2>(scales + start, simd<float, 2>(scale));
}

template <int Rows, bool Prepare> class UpColumns;
template <int Rows, bool Prepare> class UpNext;

// A group handles 32 columns across all four streams. Four work-items
// share each 16-column panel. The Q6 packets store the fourth word in
// the low two bits of the preceding three, with sign in bit seven.
template <int Rows, bool Prepare, bool Prefetch = false>
void up_columns(sycl::queue* q, const GrMulti& m, const uint8_t* packed, Qwen4GdnQ5Input* stage,
                const uint8_t* next = nullptr) {
    using Kernel = std::conditional_t<Prefetch, UpNext<Rows, Prepare>, UpColumns<Rows, Prepare>>;
    static_assert(Rows >= 1 && Rows <= 8);
    constexpr int panels = 8, workers = 32;
    using U = simd<uint32_t, 16>;
    const auto* matrix = reinterpret_cast<const uint32_t*>(packed);
    const float* lo = m.a[0].lo;
    const float* xn = m.xn;
    float* mixed = m.a[0].mixed;
    auto* acts = reinterpret_cast<uint8_t*>(m.a[0].q8_mixed);
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->template parallel_for<Kernel>(
        sycl::nd_range<1>{N / 32 * workers, workers}, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            slm_init<Rows * panels * 8 * 64>();
            const int tile = it.get_group(0), id = it.get_local_id(0);
            const int stripe = id % 4, panel = id / 4;
            const int base = (tile * panels + panel) * 8;
            F saved[2][Rows];
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const int k = (stripe + pass * 4) * 16;
                const int group = base + stripe + pass * 4;
                const auto* w = matrix + group * 96;
                constexpr int groups = N / 32 * panels * 8;
                const auto* meta = matrix + groups * 96 + group * 24;
                simd<uint32_t, 96> raw;
#pragma unroll
                for (int r = 0; r < 6; ++r) raw.select<16, 1>(16 * r) = block_load<uint32_t, 16>(w + 16 * r);
                const U pair = block_load<uint32_t, 16>(meta);
                const U extra = convert<uint32_t>(block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(meta + 16)));
                U d0 = (pair << 16) | ((extra & 255u) << 8);
                U d1 = (pair & 0xffff0000u) | (extra & 0xff00u);
                F scales[2];
                scales[0] = d0.bit_cast_view<float>();
                scales[1] = d1.bit_cast_view<float>();
                auto left = load_2d<float, 16, Rows>(lo, LR * 4 - 1, Rows - 1, LR * 4 - 1, k, 0);
                auto right = load_2d<float, 16, Rows>(lo, LR * 4 - 1, Rows - 1, LR * 4 - 1, k + 128, 0);
#pragma unroll
                for (int side = 0; side < 2; ++side) {
                    U words[4];
#pragma unroll
                    for (int i = 0; i < 3; ++i) words[i] = raw.select<16, 1>((side * 3 + i) * 16);
                    words[3] = ((words[0] & 0x03030303u) << 2) | ((words[1] & 0x03030303u) << 4) | ((words[2] & 0x03030303u) << 6);
                    F dot[2][Rows];
#pragma unroll
                    for (int part = 0; part < 2; ++part) {
#pragma unroll
                        for (int t = 0; t < Rows; ++t) dot[part][t] = 0.f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            U packet = words[part * 2 + j / 4] & 0xfcfcfcfcu;
                            auto q8 = packet.bit_cast_view<int8_t>().select<16, 4>(j % 4).read();
                            F coeff = convert<float>(convert<BF>(convert<float>(q8) * scales[part]));
#pragma unroll
                            for (int t = 0; t < Rows; ++t) {
                                const int pos = t * 16 + side * 8 + j;
                                const float x = part ? right[pos] : left[pos];
                                dot[part][t] = sycl::ext::intel::experimental::esimd::fma(coeff, F(x), dot[part][t]);
                            }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < Rows; ++t) {
                        F score = dot[0][t] + dot[1][t];
                        const int pos = ((t * panels + panel) * 8 + side * 4 + stripe) * 64;
                        if (pass == 0) saved[side][t] = score;
                        else slm_block_store<float, 16>(pos, F(saved[side][t] + score));
                    }
                }
            }
            if constexpr (Prefetch) {
                // Issue the first 512 KiB of the next projection while this
                // group still has both reductions and the gate to compute.
                constexpr int words = 32;
                static_assert(!Prefetch || N / 32 * workers * words * sizeof(uint64_t) == 512 * 1024);
                auto hints = properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};
                prefetch<uint64_t, words>(reinterpret_cast<const uint64_t*>(next) + (tile * workers + id) * words, hints);
            }
            barrier();
            // Each worker can now replace the first partial of its panel
            // with the gated stream values. Keep the original FP32 order.
#pragma unroll
            for (int elem = id; elem < Rows * panels; elem += workers) {
                const int g = elem % panels, row = elem / panels;
                F input = block_load<float, 16>(xn + (row * HC + g / 2) * N + tile * 32 + (g % 2) * 16);
                F part[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) part[i] = slm_block_load<float, 16>((elem * 8 + i) * 64);
                F a = (part[0] + part[2]) + (part[1] + part[3]);
                F b = (part[4] + part[6]) + (part[5] + part[7]);
                F prob = div_ieee(F(1.f), F(1.f + sycl::ext::intel::esimd::exp(F(-(a + b)))));
                F gated = sycl::ext::intel::experimental::esimd::fma(input, prob, F(0.f));
                slm_block_store<float, 16>(elem * 8 * 64, gated);
            }
            barrier();
            if (id >= Rows) return;
            const int offset = id * N + tile * 32;
            F a = 0.f, b = 0.f;
#pragma unroll
            for (int i = 0; i < HC; ++i) {
                a += slm_block_load<float, 16>(((id * HC + i) * 2 + 0) * 8 * 64);
                b += slm_block_load<float, 16>(((id * HC + i) * 2 + 1) * 8 * 64);
            }
            a *= .25f;
            b *= .25f;
            simd<float, 32> values;
            values.select<16, 1>(0) = a;
            values.select<16, 1>(16) = b;
            block_store<float, 32>(mixed + offset, values);

            F sum = a + b;
            auto s8 = sum.select<8, 1>(0).read() + sum.select<8, 1>(8).read();
            auto s4 = s8.select<4, 1>(0).read() + s8.select<4, 1>(4).read();
            auto s2 = s4.select<2, 1>(0).read() + s4.select<2, 1>(2).read();
            float total = s2[0] + s2[1];
            float mx = hmax<float>(sycl::ext::intel::esimd::max(abs(a), abs(b)));
            float d = div_ieee(mx, 127.f);
            // Same finite-half bounds and round-half-away-from-zero as Q8_1.
            if (d > 65504.f) d = 65504.f;
            if (total > 65504.f) total = 65504.f;
            if (total < -65504.f) total = -65504.f;
            simd<float, 2> ds;
            ds[0] = d;
            ds[1] = total;
            auto packed_ds = convert<sycl::half>(ds);
            auto* dst = acts + offset / 32 * 36;
            block_store<uint32_t, 1>(reinterpret_cast<uint32_t*>(dst), packed_ds.bit_cast_view<uint32_t>().read());
            simd<float, 32> z = div_ieee(values, simd<float, 32>(mx == 0.f ? 1.f : d));
            auto codes = rndz<float>(abs(z));
            codes.merge(codes + 1.f, abs(z) - codes >= .5f);
            codes.merge(127.f, codes > 127.f);
            codes.merge(-codes, z < 0.f);
            block_store<int8_t, 32>(reinterpret_cast<int8_t*>(dst + 4), convert<int8_t>(codes));
            if constexpr (Prepare) write_q5_plane(stage[id], tile, convert<int>(codes), float(sycl::half(packed_ds[0])));
        });
}
} // namespace qwen4_hc_tile
#endif
#endif

bool launch_qwen4_gr_up(sycl::queue* queue, const GrMulti& m, const uint8_t* packed_up, bool q6, bool q4k = false) {
    bool quant = true;
    for (int k = 0; k < m.T; ++k) quant = quant && m.a[k].q8_mixed;
    if (quant && N == 2048 && HC == 4 && LR == 256 && m.T >= 2 && m.T <= 8 &&
        strata::qwen4_bmg::verify(queue->get_device()) && qwen4_up_strided(m)) {
        const bool enabled = strata::qwen4_bmg::hc();
        if (enabled) {
            auto launch_rows = [&]<bool Packed, int Encoding>() {
                switch(m.T){
                    case 2: qwen4_gr_up<2,Packed,true,Encoding,true>(queue,m,packed_up); break;
                    case 3: qwen4_gr_up<3,Packed,true,Encoding,true>(queue,m,packed_up); break;
                    case 4: qwen4_gr_up<4,Packed,true,Encoding,true>(queue,m,packed_up); break;
                    case 8: qwen4_gr_up<8,Packed,true,Encoding,true>(queue,m,packed_up); break;
                    default: qwen4_gr_up<0,Packed,true,Encoding,true>(queue,m,packed_up); break;
                }
            };
            if (q4k && packed_up) launch_rows.template operator()<true,3>();
            else if(q6 && packed_up) {
#ifdef STRATA_HAS_QWEN4_HC_NATIVE_BF16
                launch_rows.template operator()<true,2>();
#else
                launch_rows.template operator()<true,1>();
#endif
            } else launch_rows.template operator()<false,0>();
            return true;
        }
    }
    if (q4k && packed_up) {
        if (quant && m.T == 1) { qwen4_gr_up<1, true, true, 3>(queue, m, packed_up); return true; }
        packed_up = nullptr;   // as below
    }
    if (q6 && packed_up) {
        if (quant && m.T <= 4) {
            const char* trace = std::getenv("STRATA_TRACE");
            if (trace && trace[0] == '1') {
                [[maybe_unused]] static const int q6_up_dispatch = std::fprintf(stderr,
                    "strata trace: Qwen4 lossless 6-bit HC up projection, rows=%d\n", m.T);
            }
            switch (m.T) {
                case 1: qwen4_gr_up<1, true, true, 1>(queue, m, packed_up); break;
                case 2: qwen4_gr_up<2, true, true, 1>(queue, m, packed_up); break;
                case 3: qwen4_gr_up<3, true, true, 1>(queue, m, packed_up); break;
                case 4: qwen4_gr_up<4, true, true, 1>(queue, m, packed_up); break;
            }
            return true;
        }
        packed_up = nullptr; // The original BF16 weights cover other widths and unquantized outputs.
    }
    auto launch = [&]<bool Packed, bool Quant>() {
        switch (m.T) {
            case 1: qwen4_gr_up<1, Packed, Quant>(queue, m, packed_up); break;
            case 2: qwen4_gr_up<2, Packed, Quant>(queue, m, packed_up); break;
            case 3: qwen4_gr_up<3, Packed, Quant>(queue, m, packed_up); break;
            case 4: qwen4_gr_up<4, Packed, Quant>(queue, m, packed_up); break;
        }
    };
    if (m.T > 4) {
        if (quant) qwen4_gr_up<0, false, true>(queue, m, nullptr);
        else qwen4_gr_up<0, false, false>(queue, m, nullptr);
    } else if (packed_up) {
        if (quant) launch.template operator()<true, true>();
        else launch.template operator()<true, false>();
    } else {
        if (quant) launch.template operator()<false, true>();
        else launch.template operator()<false, false>();
    }
    return quant;
}

// SYCL port: the up step with COLS columns per block. 16 (160 blocks, 8 rows per warp one after another) was
// latency-bound on Xe2 (B70: 23.7 us for 6.55 MB of BF16, 46% of the bandwidth). STRATA_GR_UP_COLS=8 / 4 run 320 /
// 640 blocks with 4 / 2 rows per warp; every row's dot and butterfly and every column's stream sum are the same.
template<bool Down>
void launch_gr_more(sycl::queue* queue, const GrMulti& m, const uint8_t* packed_down = nullptr, bool q8_down = false) {
    if (Down && q8_down && packed_down) {
        if constexpr (N == 2048 && LR == 256 && HC == 4) {
            switch (m.T) {
                case 4: qwen4_down_stream<4>(queue, m, packed_down); return;
                case 5: qwen4_down_stream<5>(queue, m, packed_down); return;
                case 6: qwen4_down_stream<6>(queue, m, packed_down); return;
                case 7: qwen4_down_stream<7>(queue, m, packed_down); return;
                case 8: qwen4_down_stream<8>(queue, m, packed_down); return;
            }
        }
        packed_down = nullptr;
    }

    auto launch = [&]<bool Big, int Tokens = 0, int Local = THREADS>() {
        if constexpr (Down) launch_gr_down_more<Big, Tokens, Local>(queue, m);
        else launch_gr_up_more<Big, Tokens>(queue, m);
    };
    if (gr_large_grf(queue)) launch.template operator()<true>();
    else if (strata::qwen4_bmg::hc() && strata::qwen4_bmg::verify(queue->get_device())) {
        if constexpr (Down && N == 2048 && LR == 256 && HC == 4) {
            if (reinterpret_cast<uintptr_t>(m.xn) % alignof(sycl::float8) == 0) {
                auto reduced = [&]<int Tokens>() {
                    if (packed_down) qwen4_gr_down_reduced<Tokens, true>(queue, m, packed_down);
                    else qwen4_gr_down_reduced<Tokens, false>(queue, m, nullptr);
                };
                switch (m.T) {
                    case 1: reduced.template operator()<1>(); break;
                    case 2: reduced.template operator()<2>(); break;
                    case 3: reduced.template operator()<3>(); break;
                    case 4: qwen4_gr_down<4>(queue, m); break;
                    default: qwen4_gr_down<0>(queue, m); break;
                }
                return;
            }
        }
        if (m.T == 1) launch.template operator()<false, 1, 128>();
        else if (m.T == 2) launch.template operator()<false, 2, 128>();
        else launch.template operator()<false, 0, 128>();
    }
    else launch.template operator()<false>();
}
inline int gr_up_cols() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_GR_UP_COLS");
        const int c = e ? std::atoi(e) : UPM_COLS;
        return c == 4 || c == 8 || c == 32 || c == 64 ? c : UPM_COLS;
    }();
    return v;
}
inline bool gr_up_ilp() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_GR_UP_ILP");
        return e && e[0] == '1';
    }();
    return v;
}
template <int C>
void launch_gr_up_cols(dpct::queue_ptr st, const GrMulti& m, bool grf) {
    const sycl::nd_range<3> r(sycl::range(1, 1, N / C) * sycl::range(1, 1, THREADS), sycl::range(1, 1, THREADS));
    if (m.cached_norm || m.cached_lo) {
        if (gr_up_ilp()) {
            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_multi_reuse_ilp, dpct_kernel_scalar<C>>>(r,
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    gr_up_multi_kernel<C, true, false, true>(m);
                });
        } else {
            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_multi_reuse_cols, dpct_kernel_scalar<C>>>(r,
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    gr_up_multi_kernel<C, false, false, true>(m);
                });
        }
        return;
    }
    if (grf) {   // Arc A-series: large-GRF mode (256 regs/thread); at 128 this kernel spills ~3.4 KB/thread on the A770
        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_multi_cols_grf256, dpct_kernel_scalar<C>>>(r,
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_up_multi_kernel<C>(m); });
        return;
    }
    if (gr_up_ilp())
        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_multi_cols_ilp, dpct_kernel_scalar<C>>>(r,
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_up_multi_kernel<C, true>(m); });
    else
        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_multi_cols, dpct_kernel_scalar<C>>>(r,
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_up_multi_kernel<C>(m); });
}
inline void launch_gr_up_multi(dpct::queue_ptr st, const GrMulti& m, bool grf = false) {
    switch (gr_up_cols()) {
        case 4: launch_gr_up_cols<4>(st, m, grf); return;
        case 8: launch_gr_up_cols<8>(st, m, grf); return;
        case 32: launch_gr_up_cols<32>(st, m, grf); return;
        case 64: launch_gr_up_cols<64>(st, m, grf); return;
        default: launch_gr_up_cols<UPM_COLS>(st, m, grf); return;
    }
}

// ================================ hc read v3 (opt-in: STRATA_GR_V3=1) - two kernels, stream-split ================
// The norm kernel runs on only T blocks (~16 us of pure latency per call) and `down` on 41 blocks (~280 GB/s).
// v3: `down` is split over (row group, stream[, column half]) = 164 or 328 blocks; each block stages its slice of
// R' * w_norm for the T tokens, reduces that slice's sum of squares itself, and writes UNSCALED partial dots.  The
// rms scale is per stream, so  w_down . xn = sum_c rs[c] * (w_down[:, c] . (R'[c] * w_norm[c]))  - `up` applies it
// in its prologue (lo, inject, rs).  Same maths, ANOTHER SUMMATION ORDER: not bitwise the default kernels, hence
// opt-in.  Dynamic shared memory is T * (N / S) floats: S (1 or 2 column halves) is the smallest that fits the
// card's opt-in limit at kFusedGrMaxT tokens (Ampere 99 KB: S = 1; Turing / HIP 64 KB: S = 2); a card where
// neither fits keeps the default kernels.
constexpr int PR = LR + HC;                        // partial rows per (token, stream): 320 down + 4 inject
constexpr int TQ3 = N / 8 / 32;                    // uint4 weight chunks per lane in one stream's slice (10)

template <int S>
/*
DPCT1110: The total declared local variable size in device function
gr_down_v3_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void gr_down_v3_kernel(GrMulti m, float *__restrict__ part,
                                       float *__restrict__ ssg,
                                       uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto xs = (float *)dpct_local;                 // [T][N / S]
    constexpr int R2 = 1;                          // down rows per warp
    auto &red = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[WARPS][kFusedGrMaxT]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int T = m.T;
    // S = 2: each stream's 2560 columns in two halves (blockIdx.y = stream * S + half): twice the blocks
    constexpr int SL = N / S, TQS = SL / 8 / 32;
    const int rg = item_ct1.get_group(2), c = item_ct1.get_group(1) / S,
              h = item_ct1.get_group(1) - (item_ct1.get_group(1) / S) * S;
    constexpr int NDB = LR / (WARPS * R2);          // down row blocks per stream; block NDB = the inject rows
    const bool inject_block = rg == NDB;
    // warp w owns rows row0 + w * R2 + r (r < R2); the inject block: warps 0-3, one row each
    const int row0 = inject_block ? warp : (rg * WARPS + warp) * R2;
    const int nrows = inject_block ? ((m.a[0].w_inject != nullptr && warp < HC) ? 1 : 0) : R2;
    const bool active = nrows > 0;
    const uint16_t* wbase = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    sycl::uint4 wv[R2][TQS];
#pragma unroll
    for (int r = 0; r < R2; ++r) {
        if (r >= nrows) break;
        const sycl::uint4 *w4 = reinterpret_cast<const sycl::uint4 *>(
            wbase + (size_t)(row0 + r) * D + (size_t)c * N + (size_t)h * SL);
#pragma unroll
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        for (int q = 0; q < TQS; ++q) wv[r][q] = *(w4 + lane + 32 * q);
    }
    float ssp[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        ssp[k] = 0.0f;
        if (k >= T) continue;
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        const sycl::float4 *R4 = reinterpret_cast<const sycl::float4 *>(
            a.R + (size_t)c * N + (size_t)h * SL);
        const sycl::float4 *G4 = reinterpret_cast<const sycl::float4 *>(
            a.w_norm + (size_t)c * N + (size_t)h * SL);
        const sycl::float4 *B4 =
            reinterpret_cast<const sycl::float4 *>(a.bo_prev + (size_t)h * SL);
        sycl::float4 *X4 =
            reinterpret_cast<sycl::float4 *>(xs + (size_t)k * SL);
        for (int i = t; i < SL / 4; i += THREADS) {
            sycl::float4 r = R4[i];
            if (a.apply) {
                const sycl::float4 b = B4[i];
                r.x() = sycl::fma((float)(b.x()), (float)gw, r.x());
                    r.y() = sycl::fma((float)(b.y()), (float)gw, r.y());
                r.z() = sycl::fma((float)(b.z()), (float)gw, r.z());
                    r.w() = sycl::fma((float)(b.w()), (float)gw, r.w());
            }
            const sycl::float4 g = G4[i];
            ssp[k] +=
                r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
            X4[i] = sycl::float4(r.x() * g.x(), r.y() * g.y(), r.z() * g.z(),
                                 r.w() * g.w());
        }
    }
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T) break;
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (rg == 0 && t < T) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += red[w][t];
        ssg[(t * HC + c) * S + h] = sum;
    }
    if (!active) return;
#pragma unroll
    for (int r = 0; r < R2; ++r) {
        if (r >= nrows) break;
        float acc[kFusedGrMaxT];
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int q = 0; q < TQS; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k)
                if (k < T) acc[k] += dot8(wv[r][q], xs + (size_t) k * SL + j * 8);
        }
        const int prow = inject_block ? LR + warp : row0 + r;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
        }
    }
}

template <int S>
/*
DPCT1110: The total declared local variable size in device function
gr_up_v3_kernel exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void gr_up_v3_kernel(GrMulti m, const float *__restrict__ part,
                                     const float *__restrict__ ssg) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &lo = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    float[kFusedGrMaxT][LR]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &rsS = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kFusedGrMaxT][HC]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &g = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kFusedGrMaxT][HC][UPM_COLS]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = item_ct1.get_group(2) * UPM_COLS;
    constexpr int RPW = HC * UPM_COLS / WARPS;     // 8 rows per warp
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int h = 0; h < S; ++h) ss += ssg[t * S + h];
        const float r = sycl::rsqrt(ss / (float)N + m.a[k].eps);
        rsS[k][c] = r;
        if (item_ct1.get_group(2) == 0) m.a[k].rs[c] = r;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + r];
            sum = sycl::fma(rsS[k][c], p, sum);
        }
        const float x = sum / (float) HC;
        lo[k][r] = x / (1.0f + sycl::native::exp(-x));
    }
    if (item_ct1.get_group(2) == 0 && t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        if (m.a[k].w_inject != nullptr) {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + LR + cc];
                sum = sycl::fma(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[cc] = sum;
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int r = warp + q * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const sycl::uint4 *w4 =
            reinterpret_cast<const sycl::uint4 *>(m.a[0].w_up + (size_t)i * LR);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wa = *(w4 + lane);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wb =
            lane < LR / 8 - 32 ? *(w4 + 32 + lane) : sycl::uint4(0, 0, 0, 0);
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = sycl::fma(bo, 2.0f * sigmoidf_(ip / (float)HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
}
// ================================ #315: split / staged - the same arithmetic, split differently ==================
// The multi read's variants beside the plain read (0.1.31's default; not main's opt-in STRATA_GR_V3 read, which sums
// in another order).  Every variant computes each output with exactly the plain read's operations in its order (so
// bitwise the plain read and the single-token read); only who does what, and when, changes.  `fused_gr_check`
// compares them on the card before a verify window uses them (STRATA_HC_SPLIT below).
//  - the norm (split and staged): one block per token AND stream instead of one per token.  Each thread visits
//    exactly the elements, in the order, it visited for that stream in the plain read, so every sum of squares and rs
//    is the same; then it recomputes its R' * w_norm and writes it times rs (the plain read stored the product and
//    scaled it in place: the same two roundings).  On an RTX 4080 SUPER, the plain read's norm took 0.58 ms per
//    4-token round (96 launches of 1-4 blocks), this one 0.23 ms.
//  - the down projection, split: the plain read's kernel.
//  - the down projection, staged: the plain read's 8 rows per block and lane order, but the activations arrive by
//    cp.async in half-stream tiles, two in flight, so no thread waits on a chain of loads, and they sit in shared
//    memory as two planes (floats 0-3 and 4-7 of every 8), so a warp's reads hit no bank twice.  The next tile's
//    weights are loaded while the current one is used.  A tile is 160 = 5 x 32 chunks of 8, so a lane still
//    accumulates its chunks lane + 32 q in ascending order, as in the plain read with either tile.  Before sm_80
//    (and on HIP) the staging is a plain copy: the same bits, only not asynchronous.
constexpr int kHcPlain = 1, kHcSplit = 2, kHcStaged = 3;
constexpr int H_TILE = N / 2;                         // staged tile: half a stream = 160 chunks of 8, 5 per lane (1280 for Flash-Next)
constexpr int HQ = H_TILE / 8 / 32;
constexpr int N_HTILES = D / H_TILE;                  // 8
static_assert(N % H_TILE == 0 && N % 512 == 0, "a staged tile never straddles two streams");
static_assert(H_TILE % 256 == 0, "a staged tile holds whole rounds of 32 chunks: the plain read's lane order");

/*
DPCT1110: The total declared local variable size in device function
gr_norm_split_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void gr_norm_split_kernel(GrMulti m) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[WARPS]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_rs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const FusedGrArgs &a = m.a[item_ct1.get_group(2)];
    const int c = item_ct1.get_group(1);
    float *xn = m.xn + (size_t)item_ct1.get_group(2) * D;
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss = 0.0f;
    for (int i = t * 4; i < D; i += THREADS * 4) {
        if (i / N != c) continue;                       // another stream's element: another block's
        const int d = i - c * N;
        sycl::float4 r = *reinterpret_cast<const sycl::float4 *>(a.R + i);
        if (a.apply) {
            const sycl::float4 b =
                *reinterpret_cast<const sycl::float4 *>(a.bo_prev + d);
            r.x() = sycl::fma((float)(b.x()), (float)gw, r.x());
                r.y() = sycl::fma((float)(b.y()), (float)gw, r.y());
            r.z() = sycl::fma((float)(b.z()), (float)gw, r.z());
                r.w() = sycl::fma((float)(b.w()), (float)gw, r.w());
        }
        const float sq =
            r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
        ss += sq;
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (t == 0) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = sycl::rsqrt(s / (float)N + a.eps);
        a.rs[c] = s_rs;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    const float rs = s_rs;
    for (int i = t * 4; i < D; i += THREADS * 4) {
        if (i / N != c) continue;
        const int d = i - c * N;
        sycl::float4 r = *reinterpret_cast<const sycl::float4 *>(a.R + i);
        if (a.apply) {
            const sycl::float4 b =
                *reinterpret_cast<const sycl::float4 *>(a.bo_prev + d);
            r.x() = sycl::fma((float)(b.x()), (float)gw, r.x());
                r.y() = sycl::fma((float)(b.y()), (float)gw, r.y());
            r.z() = sycl::fma((float)(b.z()), (float)gw, r.z());
                r.w() = sycl::fma((float)(b.w()), (float)gw, r.w());
        }
        const sycl::float4 g =
            *reinterpret_cast<const sycl::float4 *>(a.w_norm + i);
        const float px = r.x() * g.x(), py = r.y() * g.y(), pz = r.z() * g.z(),
                    pw = r.w() * g.w();
        *reinterpret_cast<sycl::float4 *>(xn + i) =
            sycl::float4(px * rs, py * rs, pz * rs, pw * rs);
    }
}

#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800 &&      \
    !defined(__HIPCC__)
#define STRATA_GR_CP_ASYNC 1
#endif
__dpct_inline__ void cp_async16(void *smem, const void *gmem) {
#if defined(STRATA_GR_CP_ASYNC)
    auto sa = smem;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa),
                 "l"(gmem)
                 : "memory");
#else
    *(((uint32_t *)(uintptr_t)sa)) = *(((uint32_t *)(uintptr_t)gmem));
    if (16 > 4)
        *(((uint32_t *)(uintptr_t)sa) + 1) =
            *(((uint32_t *)(uintptr_t)gmem) + 1);
    if (16 > 8)
        *(((uint32_t *)(uintptr_t)sa) + 2) =
            *(((uint32_t *)(uintptr_t)gmem) + 2);
    if (16 > 12)
        *(((uint32_t *)(uintptr_t)sa) + 3) =
            *(((uint32_t *)(uintptr_t)gmem) + 3);
#endif
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__dpct_inline__ void cp_async_commit() {
#if defined(STRATA_GR_CP_ASYNC)
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#else

#endif
#endif
}
__dpct_inline__ void cp_async_wait1() {
#if defined(STRATA_GR_CP_ASYNC)
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#else

#endif
#endif
}
__dpct_inline__ void cp_async_wait0() {
#if defined(STRATA_GR_CP_ASYNC)
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#else

#endif
#endif
}

// `dot8` with its 8 activations as two float4: the same eight fmaf in the same order
__dpct_inline__ float dot8v(const sycl::uint4 w, const sycl::float4 x0,
                            const sycl::float4 x1) {
    float acc = 0.0f;
    acc = sycl::fma(sycl::bit_cast<float>(w.x() << 16), (float)(x0.x()), acc);
    acc = sycl::fma(sycl::bit_cast<float>(w.x() & 0xffff0000u), (float)(x0.y()),
                    acc);
    acc = sycl::fma(sycl::bit_cast<float>(w.y() << 16), (float)(x0.z()), acc);
    acc = sycl::fma(sycl::bit_cast<float>(w.y() & 0xffff0000u), (float)(x0.w()),
                    acc);
    acc = sycl::fma(sycl::bit_cast<float>(w.z() << 16), (float)(x1.x()), acc);
    acc = sycl::fma(sycl::bit_cast<float>(w.z() & 0xffff0000u), (float)(x1.y()),
                    acc);
    acc = sycl::fma(sycl::bit_cast<float>(w.w() << 16), (float)(x1.z()), acc);
    acc = sycl::fma(sycl::bit_cast<float>(w.w() & 0xffff0000u), (float)(x1.w()),
                    acc);
    return acc;
}

// Stage tile `h` of every token into `buf`: [T][2 planes][160 chunks] float4, plane 0 = floats 0-3 of a chunk.
__dpct_inline__ void stage_htile(const GrMulti &m, int T, int h,
                                 sycl::float4 *buf, int t) {
    for (int i = t; i < T * (H_TILE / 4); i += THREADS) {
        const int k = i / (H_TILE / 4), s4 = i - k * (H_TILE / 4);   // s4: float4 of the tile, chunk s4/2, half s4&1
        const float* src = m.xn + (size_t) k * D + (size_t) h * H_TILE + (size_t) s4 * 4;
        cp_async16(buf + (size_t) k * (H_TILE / 4) + (s4 & 1) * (H_TILE / 8) + (s4 >> 1), src);
    }
}

template <int MAX_T = kFusedGrMaxT>
/*
DPCT1110: The total declared local variable size in device function
gr_down_staged_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void gr_down_staged_kernel(GrMulti m, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto hbuf = (sycl::float4 *)dpct_local; // 2 buffers x [T][2][160] float4
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = item_ct1.get_group(2) == DOWN_BLOCKS;
    const int row = inject_block ? warp : item_ct1.get_group(2) * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const sycl::uint4 *w4 = reinterpret_cast<const sycl::uint4 *>(wrow);
    const size_t buf_f4 = (size_t) T * (H_TILE / 4);    // float4 per buffer (the second one follows the first)
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    sycl::uint4 wv[HQ], wnext[HQ];
    if (active) {
#pragma unroll
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        for (int q = 0; q < HQ; ++q) wv[q] = *(w4 + lane + 32 * q);
    }
    stage_htile(m, T, 0, hbuf, t);
    cp_async_commit();
    stage_htile(m, T, 1, hbuf + buf_f4, t);
    cp_async_commit();
#pragma unroll 1
    for (int h = 0; h < N_HTILES; ++h) {
        if (active && h + 1 < N_HTILES) {
#pragma unroll
            /*
            DPCT1098: The '*' expression is used instead of the __ldg call.
            These two expressions do not provide the exact same functionality.
            Check the generated code for potential precision and/or performance
            issues.
            */
            for (int q = 0; q < HQ; ++q)
                wnext[q] = *(w4 + (h + 1) * (H_TILE / 8) + lane + 32 * q);
        }
        if (h + 1 < N_HTILES) cp_async_wait1();         // tile h has landed (h + 1 may still be on its way)
        else cp_async_wait0();
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        const sycl::float4 *cur = hbuf + (h & 1) * buf_f4;
        if (active) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) {
                const int j = lane + 32 * q;
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (k < T) {
                        const sycl::float4 *pk = cur + (size_t)k * (H_TILE / 4);
                        acc[k] += dot8v(wv[q], pk[j], pk[H_TILE / 8 + j]);
                    }
                }
            }
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier(); // every warp is done with buffer h & 1
        if (h + 2 < N_HTILES) stage_htile(m, T, h + 2, hbuf + (h & 1) * buf_f4, t);
        cp_async_commit();                              // an empty group at the end keeps the wait counts simple
        if (h + 1 < N_HTILES) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv[q] = wnext[q];
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + sycl::native::exp(-x));
        }
    }
}

// The tokens a down kernel may carry in one launch on the current card, and the plain read's tile: the plain read
// stages n_tok * TILEV floats (1280 on sm_75, 2560 elsewhere), staged two tiles of n_tok * H_TILE.  The shared-memory
// opt-in is set here once per device (a per-DEVICE setting: a layer split runs these kernels on two cards).
int down_chunk(bool staged, int* tile_out) {
    static bool attr[64] = {};
    static int chunk[64] = {};   // tokens the plain down kernel may carry in one launch on this card
    static int chunk_staged[64] = {};  // the same for staged
    static int tile[64] = {};    // the plain down kernel's TILEV on this card (1280 on sm_75, 2560 elsewhere)
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) {
        *tile_out = N;
        return kFusedGrMaxT;
    }
    if (!attr[dev]) {
        int optin = 0;
        /*
        DPCT1019: local_mem_size in SYCL is not a complete equivalent of
        cudaDevAttrMaxSharedMemoryPerBlockOptin in CUDA. You may need to adjust
        the code.
        */
        optin = dpct::get_device(dev).get_local_mem_size();
        optin = strata::smem_optin_of(optin);   // STRATA_EMULATE_CC (tests only)
        // the down kernel stages n_tok*TILEV floats of dynamic shared memory - 80 KB at the full 8 tokens of the
        // CUDA tile.  sm_75 gets the smaller tile: all eight tokens fit one 40 KiB launch there (no more slicing),
        // the TQ-5 prefetch holds half the registers, and the smaller blocks raise how many of the 41-block grid
        // share an SM.  Cards whose opt-in is still below that (or that report no opt-in at all) slice the tokens;
        // the down kernel's outputs (lo, inject_out) are strictly per-token, so the chunk boundaries are safe, and
        // the up kernel below still sees every token of the batch in one launch.
#if defined(__HIPCC__)
        const bool small_tile = true;   // all eight tokens fit gfx1100's 64 KiB LDS at this tile
#else
        int cc_maj = 0, cc_min = 0;
        cc_maj = dpct::get_device(dev).get_major_version();
        cc_min = dpct::get_device(dev).get_minor_version();
        const bool small_tile = strata::cc_major_of(cc_maj) * 10 + strata::cc_minor_of(cc_min) == 75;
#endif
        const int tv = small_tile ? (N / 2) : N;
        tile[dev] = tv;
        int want = (int) (kFusedGrMaxT * tv * sizeof(float));
        if (optin > 0 && want > optin) want = optin;
        if (small_tile) {
            /*
            DPCT1026: The call to cudaFuncSetAttribute was removed because
            SYCL currently does not support corresponding setting.
            */
        } else {
            /*
            DPCT1026: The call to cudaFuncSetAttribute was removed because
            SYCL currently does not support corresponding setting.
            */
        }
        int want_staged = (int) (2 * kFusedGrMaxT * H_TILE * sizeof(float));
        if (optin > 0 && want_staged > optin) want_staged = optin;
        /*
        DPCT1026: The call to cudaFuncSetAttribute was removed because SYCL
        currently does not support corresponding setting.
        */
        /*
        DPCT1026: The call to cudaGetLastError was removed because this
        functionality is redundant in SYCL.
        */
; // drop any error the attempt left behind
  // The opt-in is a promise a pre-Volta card does not keep: an sm_60 answers
  // 65536 and accepts the cudaFuncSetAttribute for 61440 B, then fails the
  // LAUNCH with "invalid argument".  What such a card will launch is its
  // per-block limit, so the capacity comes from that below sm_70 - the same
  // tokens the "no opt-in" branch assumes, but taken from the attribute that is
  // actually enforced.
#if defined(__HIPCC__)
        const int usable = optin > 0 ? optin : 48 * 1024;
#else
        int cc = 0, per_block = 0;
        cc = dpct::get_device(dev).get_major_version();
        per_block = (int) dpct::get_device(dev).get_local_mem_size();   // SYCL: the work-group local memory
        cc = strata::cc_major_of(cc);
        const int usable = (cc >= 7 && optin > 0) ? optin : per_block;
#endif
        const int capacity = usable / (int) (tv * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        const int capacity_staged = usable / (int) (2 * H_TILE * sizeof(float));
        chunk_staged[dev] = capacity_staged < 1 ? 1 : (capacity_staged > kFusedGrMaxT ? kFusedGrMaxT : capacity_staged);
        attr[dev] = true;
    }
    *tile_out = tile[dev] ? tile[dev] : N;
    return staged ? chunk_staged[dev] : chunk[dev];
}

// The multi read as `variant` (kHcPlain, kHcSplit or kHcStaged): the norm, the down projection in launches of as
// many tokens as fit the card, the up projection; the profile's stamps after the norm and after the down projection.
// kHcPlain is the default read exactly as before (never main's opt-in STRATA_GR_V3 path, which fused_gr_read_multi
// takes first).
void launch_multi(const GrMulti &m, int variant, dpct::queue_ptr st,
                  unsigned long long *stamp_buf, int stamp_i0) {
    const int n_tok = m.T;
    if (variant >= kHcSplit) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_norm_split_kernel_200589>>(
            sycl::nd_range<3>(sycl::range(1, HC, (unsigned)n_tok) *
                                  sycl::range(1, 1, THREADS),
                              sycl::range(1, 1, THREADS)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                gr_norm_split_kernel(m);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_norm_multi_kernel_2f4d93>>(
            sycl::nd_range<3>(sycl::range(1, 1, n_tok) *
                                  sycl::range(1, 1, THREADS),
                              sycl::range(1, 1, THREADS)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                gr_norm_multi_kernel(m);
            });
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    const bool staged = variant >= kHcStaged;
    int tv = N;
    const int chunk_tok = down_chunk(staged, &tv);
    /*
    DPCT1083: The size of local memory in the migrated code may be different
    from the original code. Check that the allocated memory size in the migrated
    code is correct.
    */
    const size_t per_tok =
        (staged ? (size_t)2 * H_TILE : (size_t)tv) * sizeof(float);
    for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
        const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
        GrMulti c{};
        if (ct == n_tok) {
            c = m;
        } else {
            c.xn = m.xn + (size_t) c0 * D;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = m.a[c0 + k];
        }
        const size_t smem = (size_t) ct * per_tok;
        // #443, opt-in STRATA_GR_DOWN_MAX4=1: launches of up to 4 tokens hold 4 tokens' sums per thread instead of
        // kFusedGrMaxT - the same tile, block size, accumulation order and plain/split/staged path, so the same bits
        // (read once: this runs per layer when decode is not captured)
        static const bool max4_on = [] { const char* v = std::getenv("STRATA_GR_DOWN_MAX4"); return v && std::atoi(v) != 0; }();
        const bool max4 = max4_on && ct <= 4;
        if (staged) {
            if (max4) {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(smem), cgh);

                    cgh.parallel_for<
                        dpct_kernel_name<class gr_down_staged_kernel_41b428,
                                         dpct_kernel_scalar<4>>>(
                        sycl::nd_range<3>(sycl::range(1, 1, DOWN_BLOCKS + 1) *
                                              sycl::range(1, 1, THREADS),
                                          sycl::range(1, 1, THREADS)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                gr_down_staged_kernel<4>(
                                    c, dpct_local_acc_ct1
                                           .get_multi_ptr<
                                               sycl::access::decorated::no>()
                                           .get());
                            });
                });
            } else {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(smem), cgh);

                    /*
                    DPCT1050: The template argument of the dpct_kernel_name
                    could not be deduced. You need to update this code.
                    */
                    cgh.parallel_for<dpct_kernel_name<
                        class gr_down_staged_kernel_41b428>>(
                        sycl::nd_range<3>(sycl::range(1, 1, DOWN_BLOCKS + 1) *
                                              sycl::range(1, 1, THREADS),
                                          sycl::range(1, 1, THREADS)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                gr_down_staged_kernel(
                                    c, dpct_local_acc_ct1
                                           .get_multi_ptr<
                                               sycl::access::decorated::no>()
                                           .get());
                            });
                });
            }
        } else if (tv == (N / 2)) {
            if (max4) {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(smem), cgh);

                    cgh.parallel_for<dpct_kernel_name<
                        class gr_down_multi_kernel_4a9670,
                        dpct_kernel_scalar<(N / 2)>, dpct_kernel_scalar<4>>>(
                        sycl::nd_range<3>(sycl::range(1, 1, DOWN_BLOCKS + 1) *
                                              sycl::range(1, 1, THREADS),
                                          sycl::range(1, 1, THREADS)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                gr_down_multi_kernel<(N / 2), 4>(
                                    c, dpct_local_acc_ct1
                                           .get_multi_ptr<
                                               sycl::access::decorated::no>()
                                           .get());
                            });
                });
            } else {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(smem), cgh);

                    /*
                    DPCT1050: The template argument of the dpct_kernel_name
                    could not be deduced. You need to update this code.
                    */
                    cgh.parallel_for<dpct_kernel_name<
                        class gr_down_multi_kernel_6a749c,
                        dpct_kernel_scalar<(N / 2)>, dpct_kernel_scalar<(N / 2)>>>(
                        sycl::nd_range<3>(sycl::range(1, 1, DOWN_BLOCKS + 1) *
                                              sycl::range(1, 1, THREADS),
                                          sycl::range(1, 1, THREADS)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                gr_down_multi_kernel<(N / 2)>(
                                    c, dpct_local_acc_ct1
                                           .get_multi_ptr<
                                               sycl::access::decorated::no>()
                                           .get());
                            });
                });
            }
        } else {
            if (max4) {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(smem), cgh);

                    cgh.parallel_for<dpct_kernel_name<
                        class gr_down_multi_kernel_2d8885,
                        dpct_kernel_scalar<N>, dpct_kernel_scalar<4>>>(
                        sycl::nd_range<3>(sycl::range(1, 1, DOWN_BLOCKS + 1) *
                                              sycl::range(1, 1, THREADS),
                                          sycl::range(1, 1, THREADS)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                gr_down_multi_kernel<N, 4>(
                                    c, dpct_local_acc_ct1
                                           .get_multi_ptr<
                                               sycl::access::decorated::no>()
                                           .get());
                            });
                });
            } else {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                        sycl::range(smem), cgh);

                    /*
                    DPCT1050: The template argument of the dpct_kernel_name
                    could not be deduced. You need to update this code.
                    */
                    cgh.parallel_for<dpct_kernel_name<
                        class gr_down_multi_kernel_df2ead,
                        dpct_kernel_scalar<N>, dpct_kernel_scalar<N>>>(
                        sycl::nd_range<3>(sycl::range(1, 1, DOWN_BLOCKS + 1) *
                                              sycl::range(1, 1, THREADS),
                                          sycl::range(1, 1, THREADS)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                gr_down_multi_kernel<N>(
                                    c, dpct_local_acc_ct1
                                           .get_multi_ptr<
                                               sycl::access::decorated::no>()
                                           .get());
                            });
                });
            }
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    launch_gr_up_multi(st, m);   // STRATA_GR_UP_COLS (16 default, 8, 4): the same bits
}

/// STRATA_HC_SPLIT: unset or 2 = the newest the check accepts (staged), 1 = at most split, 0 = the plain read
int env_variant() {
    const char* e = std::getenv("STRATA_HC_SPLIT");
    if (e == nullptr || e[0] == '\0') return kHcStaged;
    if (e[0] == '0') return kHcPlain;
    if (e[0] == '1') return kHcSplit;
    return kHcStaged;
}

// per device: the variant `fused_gr_check` chose (0 = not checked yet)
std::atomic<int> g_variant[64];

// BEGIN PRIVATE UP FROM LO

__dpct_inline__ void gr_up_from_lo_kernel(GrMulti m) {   // stream sum unchanged, so the same bits; more blocks, fewer serial rows per warp
    constexpr int COLS=UPM_COLS;
    constexpr bool ILP=false;
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &lo = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    float[kFusedGrMaxT][LR]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &g = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kFusedGrMaxT][HC][COLS]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = item_ct1.get_group(2) * COLS;
#pragma unroll 1
    for (int i=t;i<T*LR;i+=THREADS) {
        const int k=i/LR,r=i%LR;
        lo[k][r]=GR_PICK(m,k,lo)[r];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    // this lane's token (lane < T), picked once - not per row
    const int pk = lane < T ? lane : 0;
    const float* const pR = GR_PICK(m, pk, R);
    const float* const pWn = GR_PICK(m, pk, w_norm);
    const float* const pRs = GR_PICK(m, pk, rs);
    const bool pApply = GR_PICK(m, pk, apply);
    const float* const pBo = GR_PICK(m, pk, bo_prev);
    const float* const pIp = GR_PICK(m, pk, inj_prev);
    float* const pRout = GR_PICK(m, pk, R_out);
    for (int r = warp; r < HC * COLS; r += WARPS) {
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        const sycl::uint4 *w4 =
            reinterpret_cast<const sycl::uint4 *>(m.a[0].w_up + (size_t)i * LR);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wa = *(w4 + lane);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wb =
            lane < LR / 8 - 32 ? *(w4 + 32 + lane) : sycl::uint4(0, 0, 0, 0);
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            rv = pR[i];
            wn = pWn[i];
            rsc = pRs[c];
            apply = pApply;
            if (apply) { bo = pBo[d0 + dd]; ip = pIp[c]; }
        }
        float mine = 0.0f;
        if constexpr (ILP) {   // STRATA_GR_UP_ILP: the T dots first, then their butterflies interleaved step by step -
            float accs[kFusedGrMaxT];   // each value sees warp_sum's shuffles in warp_sum's order: the same bits
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k) {
                float acc = 0.0f;
                if (k < T) {
                    acc = dot8(wa, lo[k] + lane * 8);
                    if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
                }
                accs[k] = acc;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int k = 0; k < kFusedGrMaxT; ++k)
                    if (k < T) accs[k] += dpct::experimental::permute_sub_group_by_xor(
                                   0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), accs[k], o);
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k) if (k < T && lane == k) mine = accs[k];
        } else {
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        }
        if (lane < T) {
            if (apply) {
                rv = sycl::fma(bo, 2.0f * sigmoidf_(ip / (float)HC), rv);
                pRout[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int i = t; i < T * COLS; i += THREADS) {
        const int k = i / COLS, col = i - k * COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        GR_PICK(m, k, mixed)[d0 + col] = s / (float) HC;
    }
}

// END PRIVATE UP FROM LO
// BEGIN PRIVATE LO VEC4
struct alignas(16) GrLoVec4Storage {float values[kFusedGrMaxT][2][LR/2];};
static_assert(sizeof(GrLoVec4Storage)==kFusedGrMaxT*LR*sizeof(float));
__dpct_inline__ float gr_lo_vec4_dot(sycl::uint4 w,const float* low,const float* high) {
    const sycl::float4 a(low[0],low[1],low[2],low[3]);
    const sycl::float4 b(high[0],high[1],high[2],high[3]);
    return dot8v(w,a,b);
}
__dpct_inline__ void gr_up_lo_vec4_kernel(GrMulti m) {   // stream sum unchanged, so the same bits; more blocks, fewer serial rows per warp
    constexpr int COLS=UPM_COLS;
    constexpr bool ILP=false;
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &lo = (*sycl::ext::oneapi::group_local_memory_for_overwrite<
    GrLoVec4Storage>(sycl::ext::oneapi::this_work_item::get_work_group<3>())).values;
    auto &g = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kFusedGrMaxT][HC][COLS]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = item_ct1.get_group(2) * COLS;
#pragma unroll 1
    for (int i=t;i<T*LR;i+=THREADS) {
        const int k=i/LR,r=i%LR;
        lo[k][(r>>2)&1][(r>>3)*4+(r&3)]=GR_PICK(m,k,lo)[r];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    // this lane's token (lane < T), picked once - not per row
    const int pk = lane < T ? lane : 0;
    const float* const pR = GR_PICK(m, pk, R);
    const float* const pWn = GR_PICK(m, pk, w_norm);
    const float* const pRs = GR_PICK(m, pk, rs);
    const bool pApply = GR_PICK(m, pk, apply);
    const float* const pBo = GR_PICK(m, pk, bo_prev);
    const float* const pIp = GR_PICK(m, pk, inj_prev);
    float* const pRout = GR_PICK(m, pk, R_out);
    for (int r = warp; r < HC * COLS; r += WARPS) {
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        const sycl::uint4 *w4 =
            reinterpret_cast<const sycl::uint4 *>(m.a[0].w_up + (size_t)i * LR);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wa = *(w4 + lane);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wb =
            lane < LR / 8 - 32 ? *(w4 + 32 + lane) : sycl::uint4(0, 0, 0, 0);
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            rv = pR[i];
            wn = pWn[i];
            rsc = pRs[c];
            apply = pApply;
            if (apply) { bo = pBo[d0 + dd]; ip = pIp[c]; }
        }
        float mine = 0.0f;
        if constexpr (ILP) {   // STRATA_GR_UP_ILP: the T dots first, then their butterflies interleaved step by step -
            float accs[kFusedGrMaxT];   // each value sees warp_sum's shuffles in warp_sum's order: the same bits
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k) {
                float acc = 0.0f;
                if (k < T) {
                    acc = gr_lo_vec4_dot(wa,lo[k][0]+lane*4,lo[k][1]+lane*4);
                    if (lane < LR / 8 - 32) acc += gr_lo_vec4_dot(wb,lo[k][0]+(32+lane)*4,lo[k][1]+(32+lane)*4);
                }
                accs[k] = acc;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int k = 0; k < kFusedGrMaxT; ++k)
                    if (k < T) accs[k] += dpct::experimental::permute_sub_group_by_xor(
                                   0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), accs[k], o);
#pragma unroll
            for (int k = 0; k < kFusedGrMaxT; ++k) if (k < T && lane == k) mine = accs[k];
        } else {
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = gr_lo_vec4_dot(wa,lo[k][0]+lane*4,lo[k][1]+lane*4);
            if (lane < LR / 8 - 32) acc += gr_lo_vec4_dot(wb,lo[k][0]+(32+lane)*4,lo[k][1]+(32+lane)*4);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        }
        if (lane < T) {
            if (apply) {
                rv = sycl::fma(bo, 2.0f * sigmoidf_(ip / (float)HC), rv);
                pRout[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int i = t; i < T * COLS; i += THREADS) {
        const int k = i / COLS, col = i - k * COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        GR_PICK(m, k, mixed)[d0 + col] = s / (float) HC;
    }
}

class GrUpLoVec4;
inline bool gr_lo_vec4_enabled() {
    static const bool on=[] {const char* p=std::getenv("STRATA_PRIVATE_GR_LO_VEC4");return p&&std::atoi(p)!=0;}();
    return on;
}
void launch_gr_up_lo_vec4(dpct::queue_ptr st,const GrMulti& m) {
    const sycl::nd_range<3> r(sycl::range<3>(1,1,UPM_BLOCKS*THREADS),sycl::range<3>(1,1,THREADS));
    const auto props=sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
    st->parallel_for<GrUpLoVec4>(r,props,[=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {gr_up_lo_vec4_kernel(m);});
}
// END PRIVATE LO VEC4


// Match the original quantizer type name: AOT coalesces identical layouts.
__dpct_inline__ float b60_gr_q8_warp_max(float value){
 #pragma unroll
 for(int off=16;off>0;off>>=1)value=sycl::fmax(value,dpct::experimental::permute_sub_group_by_xor(0xffffffffu,sycl::ext::oneapi::this_work_item::get_sub_group(),value,off));
 return value;
}
inline bool b60_gr_q8_up32_enabled(){static const bool on=[] {const char*p=std::getenv("STRATA_PRIVATE_GR_Q8_UP32");return p&&p[0]=='1';}();return on&&b60_layout_requested();}
__dpct_inline__ void b60_gr_q8_up32_t1_kernel(GrMulti m) {   // stream sum unchanged, so the same bits; more blocks, fewer serial rows per warp
    constexpr int COLS=32;
    constexpr bool ILP=false;
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &lo = *sycl::ext::oneapi::group_local_memory_for_overwrite<
    float[1][LR]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &g = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[1][HC][COLS]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int t = item_ct1.get_local_id(2), lane = t & 31, warp = t >> 5;
    constexpr int T = 1;
    const int d0 = item_ct1.get_group(2) * COLS;
#pragma unroll 1
    for (int i=t;i<T*LR;i+=THREADS) {
        const int k=i/LR,r=i%LR;
        lo[k][r]=GR_PICK(m,k,lo)[r];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    // this lane's token (lane < T), picked once - not per row
    const int pk = lane < T ? lane : 0;
    const float* const pR = GR_PICK(m, pk, R);
    const float* const pWn = GR_PICK(m, pk, w_norm);
    const float* const pRs = GR_PICK(m, pk, rs);
    const bool pApply = GR_PICK(m, pk, apply);
    const float* const pBo = GR_PICK(m, pk, bo_prev);
    const float* const pIp = GR_PICK(m, pk, inj_prev);
    float* const pRout = GR_PICK(m, pk, R_out);
    for (int r = warp; r < HC * COLS; r += WARPS) {
        const int c = r / COLS, dd = r - c * COLS, i = c * N + d0 + dd;
        const sycl::uint4 *w4 =
            reinterpret_cast<const sycl::uint4 *>(m.a[0].w_up + (size_t)i * LR);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wa = *(w4 + lane);
        /*
        DPCT1098: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        const sycl::uint4 wb =
            lane < LR / 8 - 32 ? *(w4 + 32 + lane) : sycl::uint4(0, 0, 0, 0);
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            rv = pR[i];
            wn = pWn[i];
            rsc = pRs[c];
            apply = pApply;
            if (apply) { bo = pBo[d0 + dd]; ip = pIp[c]; }
        }
        float mine = 0.0f;
        if constexpr (ILP) {   // STRATA_GR_UP_ILP: the T dots first, then their butterflies interleaved step by step -
            float accs[1];   // each value sees warp_sum's shuffles in warp_sum's order: the same bits
#pragma unroll
            for (int k = 0; k < 1; ++k) {
                float acc = 0.0f;
                if (k < T) {
                    acc = dot8(wa, lo[k] + lane * 8);
                    if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
                }
                accs[k] = acc;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int k = 0; k < 1; ++k)
                    if (k < T) accs[k] += dpct::experimental::permute_sub_group_by_xor(
                                   0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), accs[k], o);
#pragma unroll
            for (int k = 0; k < 1; ++k) if (k < T && lane == k) mine = accs[k];
        } else {
#pragma unroll
        for (int k = 0; k < 1; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        }
        if (lane < T) {
            if (apply) {
                rv = sycl::fma(bo, 2.0f * sigmoidf_(ip / (float)HC), rv);
                pRout[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int i = t; i < T * COLS; i += THREADS) {
        const int k = i / COLS, col = i - k * COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        const float xi=s/(float)HC;
        GR_PICK(m,k,mixed)[d0+col]=xi;
        const float amax=b60_gr_q8_warp_max(sycl::fabs(xi));
        const float sum=warp_sum(xi);
        const float scale=q8_1_finite(amax/127.0f);
        const int8_t quant=q8_1_quant(xi,scale,amax);
        auto* image=reinterpret_cast<Q81Block*>(GR_PICK(m,k,q8_mixed));
        image[(d0+col)/32].qs[col&31]=quant;
        if((col&31)==0)image[(d0+col)/32].ds=q8_1_ds(scale,sum);
    }
}


class B60GrQ8Up32T1;
void launch_b60_gr_q8_up32_t1(dpct::queue_ptr st,GrMulti m){
 const sycl::nd_range<3> r(sycl::range<3>(1,1,(N/32)*THREADS),sycl::range<3>(1,1,THREADS));
 const auto props=sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
 st->parallel_for<B60GrQ8Up32T1>(r,props,[=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {b60_gr_q8_up32_t1_kernel(m);});
}

inline bool gr_up_rows16_enabled(){
    static const bool on=[] {
        const char* p=std::getenv("STRATA_PRIVATE_GR_UP_ROWS16");
        if(p)return p[0]=='1';
        return strata::core::kCompiledGeometry.n_embd!=2560;
    }();
    return on&&(strata::core::kCompiledGeometry.n_embd!=2560||(b60_layout_requested()&&b60_main_actor()));
}
void gf_dispatch_up(dpct::queue_ptr,GrMulti);
class GrUpFromLo;
class GrReduceSilu;
void launch_gr_up_from_lo(dpct::queue_ptr st,const GrMulti& m) {
    if(gr_up_rows16_enabled() && (m.T==4 || (strata::core::kCompiledGeometry.n_embd!=2560 && m.T>=1 && m.T<=4))){gf_dispatch_up(st,m);return;}
    if(gr_lo_vec4_enabled() && m.T>=2 && m.T<=4) {launch_gr_up_lo_vec4(st,m);return;}
    const sycl::nd_range<3> r(sycl::range<3>(1,1,UPM_BLOCKS*THREADS),sycl::range<3>(1,1,THREADS));
    st->parallel_for<GrUpFromLo>(r,[=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {gr_up_from_lo_kernel(m);});
}

inline bool gr_combo_silu_enabled() {
    static const bool enabled=[] {
        const char* p=std::getenv("STRATA_PRIVATE_GR_SILU_FROM_LO");
        if(p)return std::atoi(p)!=0;
        return strata::core::kCompiledGeometry.n_embd!=2560;
    }();
    return enabled;
}


// Private decode-only GR experiment. FP32 inputs; original dot8 and XOR trees.
namespace gf = sycl::ext::intel::esimd;
namespace gfm = sycl::ext::intel::experimental::esimd;

template<int O>
SYCL_ESIMD_FUNCTION ESIMD_INLINE gf::simd<float,32> gf_xor(gf::simd<float,32> v) {
    gf::simd<float,32> w;
#pragma unroll
    for(int i=0;i<32;i+=2*O) {
        w.template select<O,1>(i)=v.template select<O,1>(i+O);
        w.template select<O,1>(i+O)=v.template select<O,1>(i);
    }
    return v+w;
}

template<int E>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void gf_up(GrMulti m,int d) {
#pragma clang fp contract(off)
    constexpr int LR_TAIL = LR > 256 ? (LR - 256) : 64;
    gf::simd<float,LR> lo[E];
#pragma unroll
    for(int e=0;e<E;++e) {
        lo[e].template select<128,1>(0)=gf::block_load<float,128>(m.a[e].lo);
        lo[e].template select<128,1>(128)=gf::block_load<float,128>(m.a[e].lo+128);
        if constexpr (LR > 256)
            lo[e].template select<LR_TAIL,1>(256)=gf::block_load<float,LR_TAIL>(m.a[e].lo+256);
    }
    for(int c=0;c<HC;++c) {
        const auto* p=reinterpret_cast<const uint32_t*>(m.a[0].w_up+(size_t)(c*N+d)*LR);
        auto wa=gf::block_load<uint32_t,128>(p);
#pragma unroll
        for(int e=0;e<E;++e) {
            gf::simd<float,32> a=0.f;
#pragma unroll
            for(int j=0;j<4;++j) {
                gf::simd<uint32_t,32> bits=wa.template select<32,4>(j);
                gf::simd<uint32_t,32> low=bits<<16,high=bits&0xffff0000u;
                gf::simd<float,32> w0=low.template bit_cast_view<float>(),w1=high.template bit_cast_view<float>();
                gf::simd<float,32> x0=lo[e].template select<32,8>(2*j),x1=lo[e].template select<32,8>(2*j+1);
                a=gfm::fma(w0,x0,a);
                a=gfm::fma(w1,x1,a);
            }
            if constexpr (LR > 256) {
                auto wb=gf::block_load<uint32_t,LR_TAIL/2>(p+128);
                gf::simd<float,8> b=0.f;
#pragma unroll
                for(int j=0;j<4;++j) {
                    gf::simd<uint32_t,8> bits=wb.template select<8,4>(j);
                    gf::simd<uint32_t,8> low=bits<<16,high=bits&0xffff0000u;
                    gf::simd<float,8> w0=low.template bit_cast_view<float>(),w1=high.template bit_cast_view<float>();
                    gf::simd<float,8> x0=lo[e].template select<8,8>(256+2*j),x1=lo[e].template select<8,8>(257+2*j);
                    b=gfm::fma(w0,x0,b);
                    b=gfm::fma(w1,x1,b);
                }
                a.template select<8,1>(0)=a.template select<8,1>(0)+b;
            }
            a=gf_xor<16>(a);a=gf_xor<8>(a);a=gf_xor<4>(a);a=gf_xor<2>(a);a=gf_xor<1>(a);
            // xn is no longer read by down. Postop restores every scratch value.
            m.xn[(size_t)e*D+c*N+d]=a[e];
        }
    }
}

template<int E>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void gf_down(GrMulti m,int sl,int tile) {
#pragma clang fp contract(off)
    constexpr int INJ_TILE = LR / 16;
    if(tile>INJ_TILE || (tile==INJ_TILE && !m.a[0].w_inject))return;
    gf::simd<uint32_t,16> rows(tile*16,1);
    auto valid=rows<uint32_t(GRS_ROWS);
    const auto* base=reinterpret_cast<const uint32_t*>(tile==INJ_TILE?m.a[0].w_inject:m.a[0].w_down);
    gf::simd<uint32_t,16> off=(rows-uint32_t(tile==INJ_TILE?LR:0))*uint32_t(D*2)+uint32_t(sl*GRS_COLS*2);
    gf::simd<float,128> x[E];
    gf::simd<float,16> acc[E][4];
#pragma unroll
    for(int e=0;e<E;++e) {
        x[e]=gf::block_load<float,128>(m.xn+(size_t)e*D+sl*GRS_COLS);
#pragma unroll
        for(int q=0;q<4;++q)acc[e][q]=0.f;
    }
#pragma unroll
    for(int cc=0;cc<4;++cc) {
        auto first=gf::gather<uint32_t,128,8>(base,off+uint32_t(cc*64),valid,gf::simd<uint32_t,128>(0));
        auto last=gf::gather<uint32_t,128,8>(base,off+uint32_t(cc*64+32),valid,gf::simd<uint32_t,128>(0));
#pragma unroll
        for(int q=0;q<4;++q) {
            gf::simd<float,16> dot[E];
#pragma unroll
            for(int e=0;e<E;++e)dot[e]=0.f;
#pragma unroll
            for(int j=0;j<4;++j) {
                gf::simd<uint32_t,16> bits;
                // VS8 gather returns component-major: word j across all16 rows.
                if(q<2)bits=first.template select<16,1>((q*4+j)*16);
                else bits=last.template select<16,1>(((q-2)*4+j)*16);
                gf::simd<uint32_t,16> low=bits<<16,high=bits&0xffff0000u;
                gf::simd<float,16> w0=low.template bit_cast_view<float>(),w1=high.template bit_cast_view<float>();
#pragma unroll
                for(int e=0;e<E;++e) {
                    dot[e]=gfm::fma(w0,gf::simd<float,16>(x[e][cc*32+q*8+2*j]),dot[e]);
                    dot[e]=gfm::fma(w1,gf::simd<float,16>(x[e][cc*32+q*8+2*j+1]),dot[e]);
                }
            }
#pragma unroll
            for(int e=0;e<E;++e)acc[e][q]=acc[e][q]+dot[e];
        }
    }
#pragma unroll
    for(int e=0;e<E;++e) {
        auto value=(acc[e][0]+acc[e][1])+(acc[e][2]+acc[e][3]);
        gf::scatter<float,16>(m.part2,((uint32_t(sl*kFusedGrMaxT+e)*GRS_ROWS)+rows)*4u,value,valid);
    }
}

__dpct_inline__ void gf_reduce_silu(GrMulti m) {
    const int i=int(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_global_id(2));
    if(i>=m.T*GRS_ROWS)return;
    const int k=i/GRS_ROWS,r=i%GRS_ROWS;
    if(r>=LR && !m.a[0].w_inject)return;
    float x=0.f;
    for(int sl=0;sl<GRS_SLICES;++sl)x+=m.part2[((size_t)sl*kFusedGrMaxT+k)*GRS_ROWS+r];
    if(r<LR) {
        m.part[(size_t)k*LR+r]=x;
        float value=0.f;value+=x;value/=(float)HC;
        GR_PICK(m,k,lo)[r]=value/(1.f+sycl::native::exp(-value));
    } else GR_PICK(m,k,inject_out)[r-LR]=x;
}

__dpct_inline__ void gf_postop(GrMulti m) {
#pragma clang fp contract(off)
    const int i=int(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_global_id(2));
    if(i>=m.T*N)return;
    const int k=i/N,d=i%N;
    const float* R=GR_PICK(m,k,R);
    const float* wn=GR_PICK(m,k,w_norm);
    const float* rs=GR_PICK(m,k,rs);
    float sum=0.f;
#pragma unroll
    for(int c=0;c<HC;++c) {
        const int j=c*N+d;
        const float score=m.xn[(size_t)k*D+j];
        float rv=R[j];
        if(GR_PICK(m,k,apply)) {
            const float bo=GR_PICK(m,k,bo_prev)[d],ip=GR_PICK(m,k,inj_prev)[c];
            rv=sycl::fma(bo,2.f*sigmoidf_(ip/(float)HC),rv);
            GR_PICK(m,k,R_out)[j]=rv;
        }
        const float x=rv*wn[j]*rs[c];
        m.xn[(size_t)k*D+j]=x;
        const float gate=x*sigmoidf_(score);
        sum+=gate;
    }
    GR_PICK(m,k,mixed)[d]=sum/(float)HC;
}

bool gf_enabled(dpct::queue_ptr st,const GrMulti& m) {
    static const bool enabled=[] {
        const char* s=std::getenv("STRATA_PRIVATE_GR_F32_REG");
        if(s)return std::atoi(s)!=0;
        return strata::core::kCompiledGeometry.n_embd!=2560;
    }();
    return enabled && m.T>=1 && m.T<=4 && gr_down_sliced() && !gr_more_groups(st) && !gr_large_grf(st) &&
        gr_norm_split() && gr_up_cols()==16 && !gr_up_ilp() && strata::intel_gpu_gen(st->get_device())==strata::IntelGpuGen::Battlemage;
}
bool gf_phase(const char* phase) {
    const char* p=std::getenv("STRATA_PRIVATE_GR_F32_PHASE");
    return !p || std::strcmp(p,"both")==0 || std::strcmp(p,phase)==0;
}
template<int E> class GfDown;
template<int E> class GfUp;
class GfReduce;
template<int E> class GfPostop;
template<int E> void gf_launch_down(dpct::queue_ptr st,GrMulti m) {
    st->parallel_for<GfDown<E>>(sycl::nd_range<1>(GRS_SLICES*24,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id=int(it.get_global_id(0));gf_down<E>(m,id/24,id%24);
    });
}
// SIMD across16 output rows, preserving the original BF16 dot8/XOR arithmetic.
template<int E,int Lane>
SYCL_ESIMD_FUNCTION ESIMD_INLINE gf::simd<float,E*16> gp_leaf(GrMulti m,int row) {
#pragma clang fp contract(off)
 const auto* w=reinterpret_cast<const uint32_t*>(m.a[0].w_up);
 auto wa=gf::load_2d<uint32_t,4,16,1,true,false>(w,LR*2-1,D-1,LR*2-1,Lane*4,row);
 gf::simd<float,8> x[E];gf::simd<float,16> dot[E];
#pragma unroll
 for(int e=0;e<E;++e){x[e]=gf::block_load<float,8>(m.a[e].lo+Lane*8);dot[e]=0.f;}
#pragma unroll
 for(int j=0;j<4;++j){
  gf::simd<uint32_t,16> bits=wa.template select<16,1>(j*16),low=bits<<16,high=bits&0xffff0000u;
  gf::simd<float,16> a=low.template bit_cast_view<float>(),b=high.template bit_cast_view<float>();
#pragma unroll
  for(int e=0;e<E;++e){dot[e]=gfm::fma(a,gf::simd<float,16>(x[e][2*j]),dot[e]);dot[e]=gfm::fma(b,gf::simd<float,16>(x[e][2*j+1]),dot[e]);}
 }
 if constexpr(LR>256 && Lane<(LR-256)/8){
  auto wb=gf::load_2d<uint32_t,4,16,1,true,false>(w,LR*2-1,D-1,LR*2-1,128+Lane*4,row);
  gf::simd<float,16> extra[E];
#pragma unroll
  for(int e=0;e<E;++e){x[e]=gf::block_load<float,8>(m.a[e].lo+256+Lane*8);extra[e]=0.f;}
#pragma unroll
  for(int j=0;j<4;++j){
   gf::simd<uint32_t,16> bits=wb.template select<16,1>(j*16),low=bits<<16,high=bits&0xffff0000u;
   gf::simd<float,16> a=low.template bit_cast_view<float>(),b=high.template bit_cast_view<float>();
#pragma unroll
   for(int e=0;e<E;++e){extra[e]=gfm::fma(a,gf::simd<float,16>(x[e][2*j]),extra[e]);extra[e]=gfm::fma(b,gf::simd<float,16>(x[e][2*j+1]),extra[e]);}
  }
#pragma unroll
  for(int e=0;e<E;++e)dot[e]=dot[e]+extra[e];
 }
 gf::simd<float,E*16> result;
#pragma unroll
 for(int e=0;e<E;++e)result.template select<16,1>(e*16)=dot[e];
 return result;
}
template<int E,int Lane,int Offset>
SYCL_ESIMD_FUNCTION ESIMD_INLINE gf::simd<float,E*16> gp_tree(GrMulti m,int row){
#pragma clang fp contract(off)
 if constexpr(Offset==32)return gp_leaf<E,Lane>(m,row);
 else return gp_tree<E,Lane,Offset*2>(m,row)+gp_tree<E,Lane^Offset,Offset*2>(m,row);
}
template<int E>class GrUpRows16;
template<int E>void gp_launch_compute(dpct::queue_ptr st,GrMulti m){
 st->parallel_for<GrUpRows16<E>>(sycl::nd_range<1>(D/16,4),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
  const int row=int(it.get_global_id(0))*16;
  gf::simd<float,E*16> partial[4];
  partial[0]=gp_tree<E,0,4>(m,row);partial[1]=gp_tree<E,1,4>(m,row);
  partial[2]=gp_tree<E,2,4>(m,row);partial[3]=gp_tree<E,3,4>(m,row);
#pragma unroll
  for(int e=0;e<E;++e){
   gf::simd<float,16> a=partial[e].template select<16,1>(e*16),b=partial[e^2].template select<16,1>(e*16);
   gf::simd<float,16> c=partial[e^1].template select<16,1>(e*16),d=partial[e^3].template select<16,1>(e*16);
   gf::simd<float,16> result=(a+b)+(c+d);
   gf::block_store<float,16>(m.xn+size_t(e)*D+row,result);
  }
 });
}


inline bool gr_2d_pair_enabled(){
    static const bool enabled=[] {
        const char* p=std::getenv("STRATA_PRIVATE_GR_2D_PAIR");
        if(p)return p[0]=='1';
        return strata::core::kCompiledGeometry.n_embd!=2560;
    }();
    return enabled&&(strata::core::kCompiledGeometry.n_embd!=2560||b60_main_actor());
}
template<int E>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void gf_down_2d(GrMulti m,int sl,int tile) {
#pragma clang fp contract(off)
    constexpr int INJ_TILE = LR / 16;
    if(tile>INJ_TILE || (tile==INJ_TILE && !m.a[0].w_inject))return;
    gf::simd<uint32_t,16> rows(tile*16,1);
    auto valid=rows<uint32_t(GRS_ROWS);
    const auto* base=reinterpret_cast<const uint32_t*>(tile==INJ_TILE?m.a[0].w_inject:m.a[0].w_down);
    gf::simd<uint32_t,16> off=(rows-uint32_t(tile==INJ_TILE?LR:0))*uint32_t(D*2)+uint32_t(sl*GRS_COLS*2);
    gf::simd<float,128> x[E];
    gf::simd<float,16> acc[E][4];
#pragma unroll
    for(int e=0;e<E;++e) {
        x[e]=gf::block_load<float,128>(m.xn+(size_t)e*D+sl*GRS_COLS);
#pragma unroll
        for(int q=0;q<4;++q)acc[e][q]=0.f;
    }
#pragma unroll
    for(int cc=0;cc<4;++cc) {
        const int height=(tile==INJ_TILE?HC:LR);
        const int row0=tile==INJ_TILE?0:tile*16;
        const int col0=sl*(GRS_COLS/2)+cc*16;
        auto first=gf::load_2d<uint32_t,8,16,1,true,false>(base,D*2-1,height-1,D*2-1,col0,row0);
        auto last=gf::load_2d<uint32_t,8,16,1,true,false>(base,D*2-1,height-1,D*2-1,col0+8,row0);
#pragma unroll
        for(int q=0;q<4;++q) {
            gf::simd<float,16> dot[E];
#pragma unroll
            for(int e=0;e<E;++e)dot[e]=0.f;
#pragma unroll
            for(int j=0;j<4;++j) {
                gf::simd<uint32_t,16> bits;
                // VS8 gather returns component-major: word j across all16 rows.
                if(q<2)bits=first.template select<16,1>((q*4+j)*16);
                else bits=last.template select<16,1>(((q-2)*4+j)*16);
                gf::simd<uint32_t,16> low=bits<<16,high=bits&0xffff0000u;
                gf::simd<float,16> w0=low.template bit_cast_view<float>(),w1=high.template bit_cast_view<float>();
#pragma unroll
                for(int e=0;e<E;++e) {
                    dot[e]=gfm::fma(w0,gf::simd<float,16>(x[e][cc*32+q*8+2*j]),dot[e]);
                    dot[e]=gfm::fma(w1,gf::simd<float,16>(x[e][cc*32+q*8+2*j+1]),dot[e]);
                }
            }
#pragma unroll
            for(int e=0;e<E;++e)acc[e][q]=acc[e][q]+dot[e];
        }
    }
#pragma unroll
    for(int e=0;e<E;++e) {
        auto value=(acc[e][0]+acc[e][1])+(acc[e][2]+acc[e][3]);
        gf::scatter<float,16>(m.part2,((uint32_t(sl*kFusedGrMaxT+e)*GRS_ROWS)+rows)*4u,value,valid);
    }
}

template<int E,int Even>
SYCL_ESIMD_FUNCTION ESIMD_INLINE gf::simd<float,E*32> gp_leaf_pair(GrMulti m,int row){
#pragma clang fp contract(off)
 const auto*w=reinterpret_cast<const uint32_t*>(m.a[0].w_up);
 auto wa=gf::load_2d<uint32_t,8,16,1,true,false>(w,LR*2-1,D-1,LR*2-1,Even*4,row);
 gf::simd<uint32_t,128> wb;
 if constexpr(LR>256 && Even<(LR-256)/8)wb=gf::load_2d<uint32_t,8,16,1,true,false>(w,LR*2-1,D-1,LR*2-1,128+Even*4,row);
 gf::simd<float,E*32> result;
#pragma unroll
 for(int parity=0;parity<2;++parity){
 gf::simd<float,8> x[E];gf::simd<float,16> dot[E];
#pragma unroll
 for(int e=0;e<E;++e){x[e]=gf::block_load<float,8>(m.a[e].lo+(Even+parity)*8);dot[e]=0.f;}
#pragma unroll
 for(int j=0;j<4;++j){
  gf::simd<uint32_t,16> bits=wa.template select<16,1>((parity*4+j)*16),low=bits<<16,high=bits&0xffff0000u;
  gf::simd<float,16> a=low.template bit_cast_view<float>(),b=high.template bit_cast_view<float>();
#pragma unroll
  for(int e=0;e<E;++e){dot[e]=gfm::fma(a,gf::simd<float,16>(x[e][2*j]),dot[e]);dot[e]=gfm::fma(b,gf::simd<float,16>(x[e][2*j+1]),dot[e]);}
 }
 if constexpr(LR>256 && Even<(LR-256)/8){
  gf::simd<float,16> extra[E];
#pragma unroll
  for(int e=0;e<E;++e){x[e]=gf::block_load<float,8>(m.a[e].lo+256+(Even+parity)*8);extra[e]=0.f;}
#pragma unroll
  for(int j=0;j<4;++j){
   gf::simd<uint32_t,16> bits=wb.template select<16,1>((parity*4+j)*16),low=bits<<16,high=bits&0xffff0000u;
   gf::simd<float,16> a=low.template bit_cast_view<float>(),b=high.template bit_cast_view<float>();
#pragma unroll
   for(int e=0;e<E;++e){extra[e]=gfm::fma(a,gf::simd<float,16>(x[e][2*j]),extra[e]);extra[e]=gfm::fma(b,gf::simd<float,16>(x[e][2*j+1]),extra[e]);}
  }
#pragma unroll
  for(int e=0;e<E;++e)dot[e]=dot[e]+extra[e];
 }
#pragma unroll
 for(int e=0;e<E;++e)result.template select<16,1>((parity*E+e)*16)=dot[e];
 }
 return result;
}
template<int E,int Even,int Offset>
SYCL_ESIMD_FUNCTION ESIMD_INLINE gf::simd<float,E*32> gp_tree_pair(GrMulti m,int row){
#pragma clang fp contract(off)
 if constexpr(Offset==32)return gp_leaf_pair<E,Even>(m,row);
 else return gp_tree_pair<E,Even,Offset*2>(m,row)+gp_tree_pair<E,Even^Offset,Offset*2>(m,row);
}
template<int E>class GrUpRows16Pair;
template<int E>void gp_launch_compute_pair(dpct::queue_ptr st,GrMulti m){
 st->parallel_for<GrUpRows16Pair<E>>(sycl::nd_range<1>(D/16,4),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
  const int row=int(it.get_global_id(0))*16;
  gf::simd<float,E*16> partial[4];
  auto p01=gp_tree_pair<E,0,4>(m,row),p23=gp_tree_pair<E,2,4>(m,row);
  partial[0]=p01.template select<E*16,1>(0);partial[1]=p01.template select<E*16,1>(E*16);
  partial[2]=p23.template select<E*16,1>(0);partial[3]=p23.template select<E*16,1>(E*16);
#pragma unroll
  for(int e=0;e<E;++e){
   gf::simd<float,16> a=partial[e].template select<16,1>(e*16),b=partial[e^2].template select<16,1>(e*16);
   gf::simd<float,16> c=partial[e^1].template select<16,1>(e*16),d=partial[e^3].template select<16,1>(e*16);
   gf::simd<float,16> result=(a+b)+(c+d);
   gf::block_store<float,16>(m.xn+size_t(e)*D+row,result);
  }
 });
}

template<int E>class GfDown2D;
template<int E>void gf_launch_down_2d(dpct::queue_ptr st,GrMulti m){
 st->parallel_for<GfDown2D<E>>(sycl::nd_range<1>(GRS_SLICES*24,8),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL {
  const int id=int(it.get_global_id(0));gf_down_2d<E>(m,id/24,id%24);
 });
}


struct GcDown {const uint16_t *w_down,*w_inject;float *xn,*part2;};
// Upstream added two optional HC-Q8 scale pointers to each FusedGrArgs.
// Merge with the head: GrMulti gained two bools (cached_norm, cached_lo, the #4185 port) after the PR measured 1384; they sit at the end, so every earlier
// field keeps its offset and the PR's kernels (which read fields by name) are unaffected; the size is 1384 plus at most the padding of the two bools.
static_assert(sizeof(FusedGrArgs)==168 && sizeof(GrMulti)==1392 && sizeof(GcDown)==32);
inline bool gc_enabled(){static const bool on=[] {const char*p=std::getenv("STRATA_PRIVATE_B60_NEXT_POOL");return p&&p[0]=='1';}();return on&&b60_main_actor();}
template<int E>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void gc_down(GcDown m,int sl,int tile) {
#pragma clang fp contract(off)
    if(tile>=21 || (tile==20 && !m.w_inject))return;
    gf::simd<uint32_t,16> rows(tile*16,1);
    auto valid=rows<uint32_t(GRS_ROWS);
    const auto* base=reinterpret_cast<const uint32_t*>(tile==20?m.w_inject:m.w_down);
    gf::simd<uint32_t,16> off=(rows-uint32_t(tile==20?LR:0))*uint32_t(D*2)+uint32_t(sl*GRS_COLS*2);
    gf::simd<float,128> x[E];
    gf::simd<float,16> acc[E][4];
#pragma unroll
    for(int e=0;e<E;++e) {
        x[e]=gf::block_load<float,128>(m.xn+(size_t)e*D+sl*GRS_COLS);
#pragma unroll
        for(int q=0;q<4;++q)acc[e][q]=0.f;
    }
#pragma unroll
    for(int cc=0;cc<4;++cc) {
        const int height=(tile==20?HC:LR);
        const int row0=tile==20?0:tile*16;
        const int col0=sl*(GRS_COLS/2)+cc*16;
        gf::simd<uint32_t,128> first,last;
        if(tile==20){
          first=gf::load_2d<uint32_t,8,16,1,true,false>(base,D*2-1,height-1,D*2-1,col0,row0);
          last=gf::load_2d<uint32_t,8,16,1,true,false>(base,D*2-1,height-1,D*2-1,col0+8,row0);
        }else{
          const auto* packed=base+size_t(tile)*16*(D/2);
          first=gf::block_load<uint32_t,128>(packed+size_t(col0)*16);
          last=gf::block_load<uint32_t,128>(packed+size_t(col0+8)*16);
        }
#pragma unroll
        for(int q=0;q<4;++q) {
            gf::simd<float,16> dot[E];
#pragma unroll
            for(int e=0;e<E;++e)dot[e]=0.f;
#pragma unroll
            for(int j=0;j<4;++j) {
                gf::simd<uint32_t,16> bits;
                // VS8 gather returns component-major: word j across all16 rows.
                if(q<2)bits=first.template select<16,1>((q*4+j)*16);
                else bits=last.template select<16,1>(((q-2)*4+j)*16);
                gf::simd<uint32_t,16> low=bits<<16,high=bits&0xffff0000u;
                gf::simd<float,16> w0=low.template bit_cast_view<float>(),w1=high.template bit_cast_view<float>();
#pragma unroll
                for(int e=0;e<E;++e) {
                    dot[e]=gfm::fma(w0,gf::simd<float,16>(x[e][cc*32+q*8+2*j]),dot[e]);
                    dot[e]=gfm::fma(w1,gf::simd<float,16>(x[e][cc*32+q*8+2*j+1]),dot[e]);
                }
            }
#pragma unroll
            for(int e=0;e<E;++e)acc[e][q]=acc[e][q]+dot[e];
        }
    }
#pragma unroll
    for(int e=0;e<E;++e) {
        auto value=(acc[e][0]+acc[e][1])+(acc[e][2]+acc[e][3]);
        gf::scatter<float,16>(m.part2,((uint32_t(sl*kFusedGrMaxT+e)*GRS_ROWS)+rows)*4u,value,valid);
    }
}

template<int E>class GcDownKernel;
template<int E>void gc_launch_down(dpct::queue_ptr st,GrMulti full){
 GcDown m{full.a[0].w_down,full.a[0].w_inject,full.xn,full.part2};
 const unsigned device=dpct::get_device_id(st->get_device());
 static std::atomic<unsigned> reported{0};
 if(device<8 && !(reported.fetch_or(1u<<device,std::memory_order_relaxed)&(1u<<device)))
  std::fprintf(stderr,"[B60_GR_COMPACT_DOWN] capture device=%u T=%d\n",device,E);

 st->parallel_for<GcDownKernel<E>>(sycl::nd_range<1>(GRS_SLICES*24,8),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL {
  const int id=int(it.get_global_id(0));gc_down<E>(m,id/24,id%24);
 });
}

inline bool gr_soa_enabled(){static const bool enabled=[] {const char*p=std::getenv("STRATA_PRIVATE_GR_SOA_CACHE");return p&&p[0]=='1';}();return enabled&&b60_main_actor();}
template<int E>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void gf_down_soa(GrMulti m,int sl,int tile) {
#pragma clang fp contract(off)
    if(tile>=21 || (tile==20 && !m.a[0].w_inject))return;
    gf::simd<uint32_t,16> rows(tile*16,1);
    auto valid=rows<uint32_t(GRS_ROWS);
    const auto* base=reinterpret_cast<const uint32_t*>(tile==20?m.a[0].w_inject:m.a[0].w_down);
    gf::simd<uint32_t,16> off=(rows-uint32_t(tile==20?LR:0))*uint32_t(D*2)+uint32_t(sl*GRS_COLS*2);
    gf::simd<float,128> x[E];
    gf::simd<float,16> acc[E][4];
#pragma unroll
    for(int e=0;e<E;++e) {
        x[e]=gf::block_load<float,128>(m.xn+(size_t)e*D+sl*GRS_COLS);
#pragma unroll
        for(int q=0;q<4;++q)acc[e][q]=0.f;
    }
#pragma unroll
    for(int cc=0;cc<4;++cc) {
        const int height=(tile==20?HC:LR);
        const int row0=tile==20?0:tile*16;
        const int col0=sl*(GRS_COLS/2)+cc*16;
        gf::simd<uint32_t,128> first,last;
        if(tile==20){
          first=gf::load_2d<uint32_t,8,16,1,true,false>(base,D*2-1,height-1,D*2-1,col0,row0);
          last=gf::load_2d<uint32_t,8,16,1,true,false>(base,D*2-1,height-1,D*2-1,col0+8,row0);
        }else{
          const auto* packed=base+size_t(tile)*16*(D/2);
          first=gf::block_load<uint32_t,128>(packed+size_t(col0)*16);
          last=gf::block_load<uint32_t,128>(packed+size_t(col0+8)*16);
        }
#pragma unroll
        for(int q=0;q<4;++q) {
            gf::simd<float,16> dot[E];
#pragma unroll
            for(int e=0;e<E;++e)dot[e]=0.f;
#pragma unroll
            for(int j=0;j<4;++j) {
                gf::simd<uint32_t,16> bits;
                // VS8 gather returns component-major: word j across all16 rows.
                if(q<2)bits=first.template select<16,1>((q*4+j)*16);
                else bits=last.template select<16,1>(((q-2)*4+j)*16);
                gf::simd<uint32_t,16> low=bits<<16,high=bits&0xffff0000u;
                gf::simd<float,16> w0=low.template bit_cast_view<float>(),w1=high.template bit_cast_view<float>();
#pragma unroll
                for(int e=0;e<E;++e) {
                    dot[e]=gfm::fma(w0,gf::simd<float,16>(x[e][cc*32+q*8+2*j]),dot[e]);
                    dot[e]=gfm::fma(w1,gf::simd<float,16>(x[e][cc*32+q*8+2*j+1]),dot[e]);
                }
            }
#pragma unroll
            for(int e=0;e<E;++e)acc[e][q]=acc[e][q]+dot[e];
        }
    }
#pragma unroll
    for(int e=0;e<E;++e) {
        auto value=(acc[e][0]+acc[e][1])+(acc[e][2]+acc[e][3]);
        gf::scatter<float,16>(m.part2,((uint32_t(sl*kFusedGrMaxT+e)*GRS_ROWS)+rows)*4u,value,valid);
    }
}

template<int E,int Even>
SYCL_ESIMD_FUNCTION ESIMD_INLINE gf::simd<float,E*32> gp_leaf_soa(GrMulti m,int row){
#pragma clang fp contract(off)
 const auto*w=reinterpret_cast<const uint32_t*>(m.a[0].w_up);
 const auto* packed=w+size_t(row)*(LR/2);
 auto wa=gf::block_load<uint32_t,128>(packed+size_t(Even*4)*16);
 gf::simd<uint32_t,128> wb;
 if constexpr(Even<8)wb=gf::block_load<uint32_t,128>(packed+size_t(128+Even*4)*16);
 gf::simd<float,E*32> result;
#pragma unroll
 for(int parity=0;parity<2;++parity){
 gf::simd<float,8> x[E];gf::simd<float,16> dot[E];
#pragma unroll
 for(int e=0;e<E;++e){x[e]=gf::block_load<float,8>(m.a[e].lo+(Even+parity)*8);dot[e]=0.f;}
#pragma unroll
 for(int j=0;j<4;++j){
  gf::simd<uint32_t,16> bits=wa.template select<16,1>((parity*4+j)*16),low=bits<<16,high=bits&0xffff0000u;
  gf::simd<float,16> a=low.template bit_cast_view<float>(),b=high.template bit_cast_view<float>();
#pragma unroll
  for(int e=0;e<E;++e){dot[e]=gfm::fma(a,gf::simd<float,16>(x[e][2*j]),dot[e]);dot[e]=gfm::fma(b,gf::simd<float,16>(x[e][2*j+1]),dot[e]);}
 }
 if constexpr(Even<8){
  gf::simd<float,16> extra[E];
#pragma unroll
  for(int e=0;e<E;++e){x[e]=gf::block_load<float,8>(m.a[e].lo+256+(Even+parity)*8);extra[e]=0.f;}
#pragma unroll
  for(int j=0;j<4;++j){
   gf::simd<uint32_t,16> bits=wb.template select<16,1>((parity*4+j)*16),low=bits<<16,high=bits&0xffff0000u;
   gf::simd<float,16> a=low.template bit_cast_view<float>(),b=high.template bit_cast_view<float>();
#pragma unroll
   for(int e=0;e<E;++e){extra[e]=gfm::fma(a,gf::simd<float,16>(x[e][2*j]),extra[e]);extra[e]=gfm::fma(b,gf::simd<float,16>(x[e][2*j+1]),extra[e]);}
  }
#pragma unroll
  for(int e=0;e<E;++e)dot[e]=dot[e]+extra[e];
 }
#pragma unroll
 for(int e=0;e<E;++e)result.template select<16,1>((parity*E+e)*16)=dot[e];
 }
 return result;
}
template<int E,int Even,int Offset>
SYCL_ESIMD_FUNCTION ESIMD_INLINE gf::simd<float,E*32> gp_tree_soa(GrMulti m,int row){
#pragma clang fp contract(off)
 if constexpr(Offset==32)return gp_leaf_soa<E,Even>(m,row);
 else return gp_tree_soa<E,Even,Offset*2>(m,row)+gp_tree_soa<E,Even^Offset,Offset*2>(m,row);
}
template<int E>class GrUpRows16Soa;
template<int E>void gp_launch_compute_soa(dpct::queue_ptr st,GrMulti m){
 st->parallel_for<GrUpRows16Soa<E>>(sycl::nd_range<1>(D/16,4),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
#pragma clang fp contract(off)
  const int row=int(it.get_global_id(0))*16;
  gf::simd<float,E*16> partial[4];
  auto p01=gp_tree_soa<E,0,4>(m,row),p23=gp_tree_soa<E,2,4>(m,row);
  partial[0]=p01.template select<E*16,1>(0);partial[1]=p01.template select<E*16,1>(E*16);
  partial[2]=p23.template select<E*16,1>(0);partial[3]=p23.template select<E*16,1>(E*16);
#pragma unroll
  for(int e=0;e<E;++e){
   gf::simd<float,16> a=partial[e].template select<16,1>(e*16),b=partial[e^2].template select<16,1>(e*16);
   gf::simd<float,16> c=partial[e^1].template select<16,1>(e*16),d=partial[e^3].template select<16,1>(e*16);
   gf::simd<float,16> result=(a+b)+(c+d);
   gf::block_store<float,16>(m.xn+size_t(e)*D+row,result);
  }
 });
}

template<int E>class GfDownSoa;
template<int E>void gf_launch_down_soa(dpct::queue_ptr st,GrMulti m){
 if constexpr(E==1 || E==2 || E==4){if(gc_enabled()){gc_launch_down<E>(st,m);return;}}
 st->parallel_for<GfDownSoa<E>>(sycl::nd_range<1>(GRS_SLICES*24,8),[=](sycl::nd_item<1>it) SYCL_ESIMD_KERNEL {
  const int id=int(it.get_global_id(0));gf_down_soa<E>(m,id/24,id%24);
 });
}

template<int E> void gf_launch_up(dpct::queue_ptr st,GrMulti m) {
    if(gr_up_rows16_enabled() && (m.T==4 || (strata::core::kCompiledGeometry.n_embd!=2560 && m.T>=1 && m.T<=4))){if(gr_soa_enabled())gp_launch_compute_soa<E>(st,m);else if(gr_2d_pair_enabled())gp_launch_compute_pair<E>(st,m);else gp_launch_compute<E>(st,m);}
    else
    st->parallel_for<GfUp<E>>(sycl::nd_range<1>(N,8),[=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {gf_up<E>(m,int(it.get_global_id(0)));});
    st->parallel_for<GfPostop<E>>(sycl::nd_range<3>(sycl::range<3>(1,1,((m.T*N+127)/128)*128),sycl::range<3>(1,1,128)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {gf_postop(m);});
}
void gf_dispatch_down(dpct::queue_ptr st,GrMulti m) {
    if(gr_soa_enabled()){
        switch(m.T){case 1:gf_launch_down_soa<1>(st,m);return;case 2:gf_launch_down_soa<2>(st,m);return;case 4:gf_launch_down_soa<4>(st,m);return;}
    }
    if(gr_2d_pair_enabled() && (m.T==4 || strata::core::kCompiledGeometry.n_embd!=2560)){switch(m.T){case 1:gf_launch_down_2d<1>(st,m);break;case 2:gf_launch_down_2d<2>(st,m);break;case 3:gf_launch_down_2d<3>(st,m);break;case 4:gf_launch_down_2d<4>(st,m);break;}return;}
    switch(m.T) {case 1:gf_launch_down<1>(st,m);break;case 2:gf_launch_down<2>(st,m);break;case 3:gf_launch_down<3>(st,m);break;case 4:gf_launch_down<4>(st,m);break;}
}
void gf_dispatch_up(dpct::queue_ptr st,GrMulti m) {
    switch(m.T) {case 1:gf_launch_up<1>(st,m);break;case 2:gf_launch_up<2>(st,m);break;case 3:gf_launch_up<3>(st,m);break;case 4:gf_launch_up<4>(st,m);break;}
}

// ================================ STRATA_HC_Q8=1: the read with the Q8_0 projections (SYCL) ========================
namespace gr_q8 {
constexpr int SG = 16, DTH = 256, DSG = DTH / SG;   // 16-lane sub-groups, 16 per 256-thread work-group
constexpr int TM = kFusedGrMaxT;
constexpr int NRG_MAX = (PR + SG - 1) / SG;         // row groups at one row per lane (the most any shape needs)
constexpr int NSLAB_MAX = D / (DSG * 32);           // slabs of 512 columns (the narrowest slab)

struct Args {
    const float* R; float* R_out; const float* bo; const float* ip; const float* wn;
    const uint16_t* wd; const uint16_t* wu; const uint16_t* wi; const uint8_t* qd; const uint8_t* qu;
    float* lo; float* rs; float* inj; float* mixed; float eps; int apply;
};
inline bool args_of(const GrMulti& m, Args& o) {
    const FusedGrArgs& a = m.a[0];
    o = Args{a.R, a.R_out, a.bo_prev, a.inj_prev, a.w_norm, a.w_down, a.w_up, a.w_inject, a.q8_down, a.q8_up,
             a.lo, a.rs, a.inject_out, a.mixed, a.eps, a.apply ? 1 : 0};
    if (a.R_out != a.R) return false;
    for (int t = 1; t < m.T; ++t) {
        const FusedGrArgs& b = m.a[t];
        if (b.R != a.R + (size_t) t * D || b.R_out != b.R || b.apply != a.apply || b.eps != a.eps ||
            b.lo != a.lo + (size_t) t * LR || b.rs != a.rs + (size_t) t * HC || b.mixed != a.mixed + (size_t) t * N ||
            b.q8_down != a.q8_down || b.q8_up != a.q8_up || b.w_down != a.w_down || b.w_up != a.w_up ||
            b.w_inject != a.w_inject || b.w_norm != a.w_norm)
            return false;
        if (a.apply && (b.bo_prev != a.bo_prev + (size_t) t * N || b.inj_prev != a.inj_prev + (size_t) t * HC)) return false;
        if (a.w_inject && b.inject_out != a.inject_out + (size_t) t * HC) return false;
    }
    return true;
}

struct Scratch {
    float* part = nullptr;     // [TM][NSLAB_MAX][PR] the slabs' partial dots
    float* ssg = nullptr;      // [NRG_MAX][NSLAB_MAX][TM] the slabs' sums of squares
    unsigned* cnt = nullptr;   // [NRG_MAX] arrivals per row group
};
Scratch scratch_of(sycl::queue* q) {
    static std::mutex mu;
    static std::unordered_map<sycl::queue*, Scratch> bufs;
    std::lock_guard<std::mutex> lk(mu);
    auto it = bufs.find(q);
    if (it != bufs.end()) return it->second;
    Scratch s;
    const size_t np = (size_t) TM * NSLAB_MAX * PR, nss = (size_t) NRG_MAX * NSLAB_MAX * TM;
    s.part = sycl::malloc_device<float>(np + nss, *q);
    s.ssg = s.part + np;
    s.cnt = sycl::malloc_device<unsigned>(NRG_MAX, *q);
    sycl::queue z(q->get_context(), q->get_device());
    z.memset(s.cnt, 0, NRG_MAX * sizeof(unsigned)).wait();
    bufs[q] = s;
    return s;
}

__dpct_inline__ float bfx(uint32_t w, bool hi) { return sycl::bit_cast<float>(hi ? (w & 0xffff0000u) : (w << 16)); }
__dpct_inline__ void q8x8(const sycl::uint4 q, int half, float d, float* wf) {
    const uint32_t a = half ? q.z() : q.x(), b = half ? q.w() : q.y();
    wf[0] = d * (float) (int8_t) (a & 255u); wf[1] = d * (float) (int8_t) ((a >> 8) & 255u);
    wf[2] = d * (float) (int8_t) ((a >> 16) & 255u); wf[3] = d * (float) (int8_t) (a >> 24);
    wf[4] = d * (float) (int8_t) (b & 255u); wf[5] = d * (float) (int8_t) ((b >> 8) & 255u);
    wf[6] = d * (float) (int8_t) ((b >> 16) & 255u); wf[7] = d * (float) (int8_t) (b >> 24);
}

template <int T, int RPL, int KS>
__dpct_inline__ void gr_q8_down_kernel(Args m, Scratch sc, float* xs, float* red, int* flag) {
    constexpr int SLAB = DSG * KS, NSLAB = D / SLAB, SPS = N / SLAB, RPG = SG * RPL;
    constexpr int NB = KS / 32, NJ = KS / 8, NQ = KS / 16;
    static_assert(KS % 32 == 0 && N % SLAB == 0 && NSLAB <= NSLAB_MAX, "slabs never straddle streams");
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto sgp = item.get_sub_group();
    const int t = (int) item.get_local_id(2), lane = t & (SG - 1), sg = t / SG;
    const int g = (int) item.get_group(2), rg = g / NSLAB, slab = g - rg * NSLAB, c = slab / SPS;
    const int col0 = slab * SLAB + sg * KS;
    const uint8_t* qbase = m.qd;
    const sycl::half* dbase = reinterpret_cast<const sycl::half*>(m.qd + (size_t) LR * D);
    sycl::uint4 qv[RPL][NQ];
    float dv[RPL][NB];
    sycl::uint4 wi4[NJ];
    const int row0 = rg * RPG + lane;
    const bool inj0 = row0 >= LR && row0 < PR && m.wi != nullptr;
#pragma unroll
    for (int p = 0; p < RPL; ++p) {
        const int row = rg * RPG + p * SG + lane;
        if (row < LR) {
            const sycl::uint4* q4 = reinterpret_cast<const sycl::uint4*>(qbase + (size_t) row * D + col0);
#pragma unroll
            for (int j = 0; j < NQ; ++j) qv[p][j] = q4[j];
#pragma unroll
            for (int b = 0; b < NB; ++b) dv[p][b] = (float) dbase[(size_t) row * (D / 32) + col0 / 32 + b];
        } else {
#pragma unroll
            for (int j = 0; j < NQ; ++j) qv[p][j] = sycl::uint4(0, 0, 0, 0);
#pragma unroll
            for (int b = 0; b < NB; ++b) dv[p][b] = 0.0f;
        }
    }
    if (inj0) {
        const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(m.wi + (size_t) (row0 - LR) * D + col0);
#pragma unroll
        for (int j = 0; j < NJ; ++j) wi4[j] = w4[j];
    } else {
#pragma unroll
        for (int j = 0; j < NJ; ++j) wi4[j] = sycl::uint4(0, 0, 0, 0);
    }
    float ssp[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        ssp[k] = 0.0f;
        const float gw = m.apply ? 2.0f * sigmoidf_(m.ip[k * HC + c] / (float) HC) : 0.0f;
        for (int i = t; i < SLAB / 4; i += DTH) {
            const int col = slab * SLAB + 4 * i;
            sycl::float4 r = *reinterpret_cast<const sycl::float4*>(m.R + (size_t) k * D + col);
            if (m.apply) {
                const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(m.bo + (size_t) k * N + (col - c * N));
                r.x() = sycl::fma(b.x(), gw, r.x()); r.y() = sycl::fma(b.y(), gw, r.y());
                r.z() = sycl::fma(b.z(), gw, r.z()); r.w() = sycl::fma(b.w(), gw, r.w());
            }
            const sycl::float4 gn = *reinterpret_cast<const sycl::float4*>(m.wn + col);
            ssp[k] += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
            *reinterpret_cast<sycl::float4*>(xs + k * SLAB + 4 * i) =
                sycl::float4(r.x() * gn.x(), r.y() * gn.y(), r.z() * gn.z(), r.w() * gn.w());
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float v = ssp[k];
        v += sycl::permute_group_by_xor(sgp, v, 8); v += sycl::permute_group_by_xor(sgp, v, 4);
        v += sycl::permute_group_by_xor(sgp, v, 2); v += sycl::permute_group_by_xor(sgp, v, 1);
        if (lane == 0) red[sg * TM + k] = v;
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (t < T) {
        float s = 0.0f;
#pragma unroll
        for (int ww = 0; ww < DSG; ++ww) s += red[ww * TM + t];
        sc.ssg[((size_t) rg * NSLAB + slab) * TM + t] = s;
    }
    float acc[RPL][T];
#pragma unroll
    for (int p = 0; p < RPL; ++p)
#pragma unroll
        for (int k = 0; k < T; ++k) acc[p][k] = 0.0f;
    const float* xsg = xs + sg * KS;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        float wf[RPL][8];
#pragma unroll
        for (int p = 0; p < RPL; ++p) q8x8(qv[p][j / 2], j & 1, dv[p][j / 4], wf[p]);
        if (inj0) {
            wf[0][0] = bfx(wi4[j].x(), false); wf[0][1] = bfx(wi4[j].x(), true);
            wf[0][2] = bfx(wi4[j].y(), false); wf[0][3] = bfx(wi4[j].y(), true);
            wf[0][4] = bfx(wi4[j].z(), false); wf[0][5] = bfx(wi4[j].z(), true);
            wf[0][6] = bfx(wi4[j].w(), false); wf[0][7] = bfx(wi4[j].w(), true);
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xsg + k * SLAB + 8 * j);
            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xsg + k * SLAB + 8 * j + 4);
#pragma unroll
            for (int p = 0; p < RPL; ++p) {
                float a = acc[p][k];
                a = sycl::fma(wf[p][0], x0.x(), a); a = sycl::fma(wf[p][1], x0.y(), a);
                a = sycl::fma(wf[p][2], x0.z(), a); a = sycl::fma(wf[p][3], x0.w(), a);
                a = sycl::fma(wf[p][4], x1.x(), a); a = sycl::fma(wf[p][5], x1.y(), a);
                a = sycl::fma(wf[p][6], x1.z(), a); a = sycl::fma(wf[p][7], x1.w(), a);
                acc[p][k] = a;
            }
        }
    }
    float* pr = xs;
    item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int p = 0; p < RPL; ++p)
#pragma unroll
        for (int k = 0; k < T; ++k) pr[(sg * T + k) * RPG + p * SG + lane] = acc[p][k];
    item.barrier(sycl::access::fence_space::local_space);
    for (int x = t; x < T * RPG; x += DTH) {
        const int k = x / RPG, l = x - k * RPG, r = rg * RPG + l;
        float s = 0.0f;
#pragma unroll
        for (int ww = 0; ww < DSG; ++ww) s += pr[(ww * T + k) * RPG + l];
        if (r < PR) sc.part[((size_t) k * NSLAB + slab) * PR + r] = s;
    }
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
    item.barrier(sycl::access::fence_space::global_and_local);
    if (t == 0) {
        sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> cnt(sc.cnt[rg]);
        *flag = cnt.fetch_add(1u) == (unsigned) (NSLAB - 1) ? 1 : 0;
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (*flag == 0) return;
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    float* rsS = red;
    if (t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < SPS; ++j) ss += sc.ssg[((size_t) rg * NSLAB + cc * SPS + j) * TM + k];
        const float r = sycl::rsqrt(ss / (float) N + m.eps);
        rsS[k * HC + cc] = r;
        if (rg == 0) m.rs[k * HC + cc] = r;
    }
    item.barrier(sycl::access::fence_space::local_space);
    for (int x = t; x < T * RPG; x += DTH) {
        const int k = x / RPG, l = x - k * RPG, r = rg * RPG + l;
        if (r < LR || (r < PR && m.wi != nullptr)) {
            float sum = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < SPS; ++j) p += sc.part[((size_t) k * NSLAB + cc * SPS + j) * PR + r];
                sum = sycl::fma(rsS[k * HC + cc], p, sum);
            }
            if (r >= LR) {
                m.inj[k * HC + r - LR] = sum;
            } else {
                const float xx = sum / (float) HC;
                m.lo[k * LR + r] = xx / (1.0f + sycl::native::exp(-xx));
            }
        }
    }
    if (t == 0) sc.cnt[rg] = 0u;
}

constexpr int UP_COLS_Q8 = 16;
constexpr int UKQ = 64, UQ = LR / UKQ, USG = 4 * UQ, UTH = USG * SG;
template <int T>
__dpct_inline__ void gr_q8_up_kernel(Args m, float* lo /*[T][LR]*/, float* pr /*[UQ][T][64]*/, float* gs /*[T][HC][16]*/) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = (int) item.get_local_id(2), lane = t & (SG - 1), sg = t / SG;
    const int cg = sg % 4, q = sg / 4;
    const int d0 = (int) item.get_group(2) * UP_COLS_Q8;
    const int c = lane / 4, d = d0 + cg * 4 + (lane & 3), i = c * N + d;
    constexpr int NQ = UKQ / 16, NB = UKQ / 32, NJ = UKQ / 8;
    const sycl::half* dbase = reinterpret_cast<const sycl::half*>(m.qu + (size_t) D * LR);
    sycl::uint4 qv[NQ];
    float dv[NB];
    const sycl::uint4* q4 = reinterpret_cast<const sycl::uint4*>(m.qu + (size_t) i * LR + q * UKQ);
#pragma unroll
    for (int j = 0; j < NQ; ++j) qv[j] = q4[j];
#pragma unroll
    for (int b = 0; b < NB; ++b) dv[b] = (float) dbase[(size_t) i * (LR / 32) + q * NB + b];
    for (int x = t; x < T * LR; x += UTH) lo[x] = m.lo[x];
    item.barrier(sycl::access::fence_space::local_space);
    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
    const float* lq = lo + q * UKQ;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        float wf[8];
        q8x8(qv[j / 2], j & 1, dv[j / 4], wf);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(lq + k * LR + 8 * j);
            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(lq + k * LR + 8 * j + 4);
            float a = acc[k];
            a = sycl::fma(wf[0], x0.x(), a); a = sycl::fma(wf[1], x0.y(), a);
            a = sycl::fma(wf[2], x0.z(), a); a = sycl::fma(wf[3], x0.w(), a);
            a = sycl::fma(wf[4], x1.x(), a); a = sycl::fma(wf[5], x1.y(), a);
            a = sycl::fma(wf[6], x1.z(), a); a = sycl::fma(wf[7], x1.w(), a);
            acc[k] = a;
        }
    }
    const int rw = cg * SG + lane;
#pragma unroll
    for (int k = 0; k < T; ++k) pr[(q * T + k) * 64 + rw] = acc[k];
    item.barrier(sycl::access::fence_space::local_space);
    for (int x = t; x < T * 64; x += UTH) {
        const int k = x / 64, s = x - k * 64, cgs = s / SG, l = s - cgs * SG;
        const int cs = l / 4, ds = d0 + cgs * 4 + (l & 3), is = cs * N + ds;
        float u = 0.0f;
#pragma unroll
        for (int qq = 0; qq < UQ; ++qq) u += pr[(qq * T + k) * 64 + s];
        float rv = m.R[(size_t) k * D + is];
        if (m.apply) {
            rv = sycl::fma(m.bo[(size_t) k * N + ds], 2.0f * sigmoidf_(m.ip[k * HC + cs] / (float) HC), rv);
            m.R_out[(size_t) k * D + is] = rv;
        }
        const float xx = rv * m.wn[is] * m.rs[k * HC + cs];
        gs[(k * HC + cs) * UP_COLS_Q8 + (ds - d0)] = xx * sigmoidf_(u);
    }
    item.barrier(sycl::access::fence_space::local_space);
    for (int x = t; x < T * UP_COLS_Q8; x += UTH) {
        const int k = x / UP_COLS_Q8, col = x - k * UP_COLS_Q8;
        float s2 = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s2 += gs[(k * HC + cc) * UP_COLS_Q8 + col];
        m.mixed[(size_t) k * N + d0 + col] = s2 / (float) HC;
    }
}

constexpr int DOWN_RPL_Q8 = 4, DOWN_KS_Q8 = 32;
template <int T>
void launch_down(sycl::queue* st, const Args& m, Scratch sc) {
    constexpr int RPL = DOWN_RPL_Q8, KS = DOWN_KS_Q8;
    constexpr int SLAB = DSG * KS, NSLAB = D / SLAB, RPG = SG * RPL, NRG = (PR + RPG - 1) / RPG;
    static_assert(NRG <= NRG_MAX, "the scratch holds every row group");
    constexpr size_t XS = (size_t) T * SLAB > (size_t) DSG * T * RPG ? (size_t) T * SLAB : (size_t) DSG * T * RPG;
    st->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> xs(sycl::range<1>(XS), cgh);
        sycl::local_accessor<float, 1> red(sycl::range<1>((size_t) DSG * TM), cgh);
        sycl::local_accessor<int, 1> flag(sycl::range<1>(1), cgh);
        cgh.parallel_for<dpct_kernel_name<class gr_q8_down_sycl, dpct_kernel_scalar<T>>>(
            sycl::nd_range<3>(sycl::range(1, 1, NRG * NSLAB * DTH), sycl::range(1, 1, DTH)),
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                gr_q8_down_kernel<T, RPL, KS>(m, sc, xs.get_multi_ptr<sycl::access::decorated::no>().get(),
                                              red.get_multi_ptr<sycl::access::decorated::no>().get(),
                                              flag.get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
}
template <int T>
void launch_up(sycl::queue* st, const Args& m) {
    st->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> lo(sycl::range<1>((size_t) T * LR), cgh);
        sycl::local_accessor<float, 1> pr(sycl::range<1>((size_t) UQ * T * 64), cgh);
        sycl::local_accessor<float, 1> gs(sycl::range<1>((size_t) T * HC * UP_COLS_Q8), cgh);
        cgh.parallel_for<dpct_kernel_name<class gr_q8_up_sycl, dpct_kernel_scalar<T>>>(
            sycl::nd_range<3>(sycl::range(1, 1, (N / UP_COLS_Q8) * UTH), sycl::range(1, 1, UTH)),
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                gr_q8_up_kernel<T>(m, lo.get_multi_ptr<sycl::access::decorated::no>().get(),
                                   pr.get_multi_ptr<sycl::access::decorated::no>().get(),
                                   gs.get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
}
template <int T>
void read_t(sycl::queue* st, const Args& m, Scratch sc) {
    launch_down<T>(st, m, sc);
    launch_up<T>(st, m);
}

bool read(const GrMulti& m, sycl::queue* st) {
    Args args;
    if (!args_of(m, args)) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "strata: STRATA_HC_Q8: a hyper-connection read whose rows are not at the fixed strides "
                                 "takes the BF16 projections\n");
        return false;
    }
    const Scratch sc = scratch_of(st);
    switch (m.T) {
        case 1: read_t<1>(st, args, sc); break;
        case 2: read_t<2>(st, args, sc); break;
        case 3: read_t<3>(st, args, sc); break;
        case 4: read_t<4>(st, args, sc); break;
        case 5: read_t<5>(st, args, sc); break;
        case 6: read_t<6>(st, args, sc); break;
        case 7: read_t<7>(st, args, sc); break;
        default: read_t<8>(st, args, sc); break;
    }
    return true;
}
}  // namespace gr_q8

// ================================ STRATA_GR_FUSED=1: the two-kernel BF16 read (SYCL, opt-in) =======================
namespace gr_fused {
using gr_q8::SG; using gr_q8::DTH; using gr_q8::DSG; using gr_q8::TM; using gr_q8::NRG_MAX; using gr_q8::NSLAB_MAX;
using gr_q8::Args; using gr_q8::Scratch; using gr_q8::bfx;

std::atomic<int> g_override{-1};
bool on() {
    const int o = g_override.load();
    if (o >= 0) return o != 0;
    static const bool v = [] {
        const char* e = std::getenv("STRATA_GR_FUSED");
        const bool is_alch = strata::intel_gpu_gen(dpct::get_in_order_queue().get_device()) == strata::IntelGpuGen::Alchemist;
        // #11647: Alchemist (Arc A770, ACM != BMG) defaults STRATA_GR_FUSED=1; Battlemage stays opt-in.
        const bool f = (e != nullptr && e[0] != '\0') ? (e[0] != '0') : is_alch;
        if (f) std::fprintf(stderr, "strata: STRATA_GR_FUSED=1: the two-kernel hyper-connection read (another summation order%s)\n",
                            (e == nullptr || e[0] == '\0') ? ", Alchemist default" : "");
        return f;
    }();
    return v;
}

template <int T, int RPL, int KS>
__dpct_inline__ void gr_fused_down_kernel(Args m, Scratch sc, float* xs, float* red, int* flag) {
    constexpr int SLAB = DSG * KS, NSLAB = D / SLAB, SPS = N / SLAB, RPG = SG * RPL, NJ = KS / 8;
    static_assert(KS % 8 == 0 && N % SLAB == 0 && NSLAB <= NSLAB_MAX, "slabs never straddle streams");
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto sgp = item.get_sub_group();
    const int t = (int) item.get_local_id(2), lane = t & (SG - 1), sg = t / SG;
    const int g = (int) item.get_group(2), rg = g / NSLAB, slab = g - rg * NSLAB, c = slab / SPS;
    const int col0 = slab * SLAB + sg * KS;
    sycl::uint4 w[RPL][NJ];
#pragma unroll
    for (int p = 0; p < RPL; ++p) {
        const int row = rg * RPG + p * SG + lane;
        const bool active = row < LR || (row < PR && m.wi != nullptr);
        if (active) {
            const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(
                (row < LR ? m.wd + (size_t) row * D : m.wi + (size_t) (row - LR) * D) + col0);
#pragma unroll
            for (int j = 0; j < NJ; ++j) w[p][j] = w4[j];
        } else {
#pragma unroll
            for (int j = 0; j < NJ; ++j) w[p][j] = sycl::uint4(0, 0, 0, 0);
        }
    }
    float ssp[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        ssp[k] = 0.0f;
        const float gw = m.apply ? 2.0f * sigmoidf_(m.ip[k * HC + c] / (float) HC) : 0.0f;
        for (int i = t; i < SLAB / 4; i += DTH) {
            const int col = slab * SLAB + 4 * i;
            sycl::float4 r = *reinterpret_cast<const sycl::float4*>(m.R + (size_t) k * D + col);
            if (m.apply) {
                const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(m.bo + (size_t) k * N + (col - c * N));
                r.x() = sycl::fma(b.x(), gw, r.x()); r.y() = sycl::fma(b.y(), gw, r.y());
                r.z() = sycl::fma(b.z(), gw, r.z()); r.w() = sycl::fma(b.w(), gw, r.w());
            }
            const sycl::float4 gn = *reinterpret_cast<const sycl::float4*>(m.wn + col);
            ssp[k] += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
            *reinterpret_cast<sycl::float4*>(xs + k * SLAB + 4 * i) =
                sycl::float4(r.x() * gn.x(), r.y() * gn.y(), r.z() * gn.z(), r.w() * gn.w());
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float v = ssp[k];
        v += sycl::permute_group_by_xor(sgp, v, 8); v += sycl::permute_group_by_xor(sgp, v, 4);
        v += sycl::permute_group_by_xor(sgp, v, 2); v += sycl::permute_group_by_xor(sgp, v, 1);
        if (lane == 0) red[sg * TM + k] = v;
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (t < T) {
        float s = 0.0f;
#pragma unroll
        for (int ww = 0; ww < DSG; ++ww) s += red[ww * TM + t];
        sc.ssg[((size_t) rg * NSLAB + slab) * TM + t] = s;
    }
    float acc[RPL][T];
#pragma unroll
    for (int p = 0; p < RPL; ++p)
#pragma unroll
        for (int k = 0; k < T; ++k) acc[p][k] = 0.0f;
    const float* xsg = xs + sg * KS;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        float wf[RPL][8];
#pragma unroll
        for (int p = 0; p < RPL; ++p) {
            wf[p][0] = bfx(w[p][j].x(), false); wf[p][1] = bfx(w[p][j].x(), true);
            wf[p][2] = bfx(w[p][j].y(), false); wf[p][3] = bfx(w[p][j].y(), true);
            wf[p][4] = bfx(w[p][j].z(), false); wf[p][5] = bfx(w[p][j].z(), true);
            wf[p][6] = bfx(w[p][j].w(), false); wf[p][7] = bfx(w[p][j].w(), true);
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xsg + k * SLAB + 8 * j);
            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xsg + k * SLAB + 8 * j + 4);
#pragma unroll
            for (int p = 0; p < RPL; ++p) {
                float a = acc[p][k];
                a = sycl::fma(wf[p][0], x0.x(), a); a = sycl::fma(wf[p][1], x0.y(), a);
                a = sycl::fma(wf[p][2], x0.z(), a); a = sycl::fma(wf[p][3], x0.w(), a);
                a = sycl::fma(wf[p][4], x1.x(), a); a = sycl::fma(wf[p][5], x1.y(), a);
                a = sycl::fma(wf[p][6], x1.z(), a); a = sycl::fma(wf[p][7], x1.w(), a);
                acc[p][k] = a;
            }
        }
    }
    float* pr = xs;
    item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int p = 0; p < RPL; ++p)
#pragma unroll
        for (int k = 0; k < T; ++k) pr[(sg * T + k) * RPG + p * SG + lane] = acc[p][k];
    item.barrier(sycl::access::fence_space::local_space);
    for (int x = t; x < T * RPG; x += DTH) {
        const int k = x / RPG, l = x - k * RPG, r = rg * RPG + l;
        float s = 0.0f;
#pragma unroll
        for (int ww = 0; ww < DSG; ++ww) s += pr[(ww * T + k) * RPG + l];
        if (r < PR) sc.part[((size_t) k * NSLAB + slab) * PR + r] = s;
    }
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
    item.barrier(sycl::access::fence_space::global_and_local);
    if (t == 0) {
        sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> cnt(sc.cnt[rg]);
        *flag = cnt.fetch_add(1u) == (unsigned) (NSLAB - 1) ? 1 : 0;
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (*flag == 0) return;
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
    float* rsS = red;
    if (t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < SPS; ++j) ss += sc.ssg[((size_t) rg * NSLAB + cc * SPS + j) * TM + k];
        const float r = sycl::rsqrt(ss / (float) N + m.eps);
        rsS[k * HC + cc] = r;
        if (rg == 0) m.rs[k * HC + cc] = r;
    }
    item.barrier(sycl::access::fence_space::local_space);
    for (int x = t; x < T * RPG; x += DTH) {
        const int k = x / RPG, l = x - k * RPG, r = rg * RPG + l;
        if (r < LR || (r < PR && m.wi != nullptr)) {
            float sum = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < SPS; ++j) p += sc.part[((size_t) k * NSLAB + cc * SPS + j) * PR + r];
                sum = sycl::fma(rsS[k * HC + cc], p, sum);
            }
            if (r >= LR) {
                m.inj[k * HC + r - LR] = sum;
            } else {
                const float xx = sum / (float) HC;
                m.lo[k * LR + r] = xx / (1.0f + sycl::native::exp(-xx));
            }
        }
    }
    if (t == 0) sc.cnt[rg] = 0u;
}

constexpr int UP_COLS_F = 16, UQF = 4, UKQF = LR / UQF;
template <int T>
__dpct_inline__ void gr_fused_up_kernel(Args m, float* lo /*[T][LR]*/, float* pr /*[UQF][T][64]*/, float* gs /*[T][HC][16]*/) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = (int) item.get_local_id(2), lane = t & (SG - 1), sg = t / SG;
    const int cg = sg % 4, q = sg / 4;
    const int d0 = (int) item.get_group(2) * UP_COLS_F;
    const int c = lane / 4, d = d0 + cg * 4 + (lane & 3), i = c * N + d;
    constexpr int NJ = UKQF / 8;
    sycl::uint4 w[NJ];
    const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(m.wu + (size_t) i * LR + q * UKQF);
#pragma unroll
    for (int j = 0; j < NJ; ++j) w[j] = w4[j];
    for (int x = t; x < T * LR; x += DTH) lo[x] = m.lo[x];
    item.barrier(sycl::access::fence_space::local_space);
    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
    const float* lq = lo + q * UKQF;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const float wf[8] = {bfx(w[j].x(), false), bfx(w[j].x(), true), bfx(w[j].y(), false), bfx(w[j].y(), true),
                             bfx(w[j].z(), false), bfx(w[j].z(), true), bfx(w[j].w(), false), bfx(w[j].w(), true)};
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(lq + k * LR + 8 * j);
            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(lq + k * LR + 8 * j + 4);
            float a = acc[k];
            a = sycl::fma(wf[0], x0.x(), a); a = sycl::fma(wf[1], x0.y(), a);
            a = sycl::fma(wf[2], x0.z(), a); a = sycl::fma(wf[3], x0.w(), a);
            a = sycl::fma(wf[4], x1.x(), a); a = sycl::fma(wf[5], x1.y(), a);
            a = sycl::fma(wf[6], x1.z(), a); a = sycl::fma(wf[7], x1.w(), a);
            acc[k] = a;
        }
    }
    const int rw = cg * SG + lane;
#pragma unroll
    for (int k = 0; k < T; ++k) pr[(q * T + k) * 64 + rw] = acc[k];
    item.barrier(sycl::access::fence_space::local_space);
    for (int x = t; x < T * 64; x += DTH) {
        const int k = x / 64, s = x - k * 64, cgs = s / SG, l = s - cgs * SG;
        const int cs = l / 4, ds = d0 + cgs * 4 + (l & 3), is = cs * N + ds;
        float u = 0.0f;
#pragma unroll
        for (int qq = 0; qq < UQF; ++qq) u += pr[(qq * T + k) * 64 + s];
        float rv = m.R[(size_t) k * D + is];
        if (m.apply) {
            rv = sycl::fma(m.bo[(size_t) k * N + ds], 2.0f * sigmoidf_(m.ip[k * HC + cs] / (float) HC), rv);
            m.R_out[(size_t) k * D + is] = rv;
        }
        const float xx = rv * m.wn[is] * m.rs[k * HC + cs];
        gs[(k * HC + cs) * UP_COLS_F + (ds - d0)] = xx * sigmoidf_(u);
    }
    item.barrier(sycl::access::fence_space::local_space);
    for (int x = t; x < T * UP_COLS_F; x += DTH) {
        const int k = x / UP_COLS_F, col = x - k * UP_COLS_F;
        float s2 = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s2 += gs[(k * HC + cc) * UP_COLS_F + col];
        m.mixed[(size_t) k * N + d0 + col] = s2 / (float) HC;
    }
}

// 2 rows per lane x 80 columns per sub-group on 2560-wide geometry (32 columns when N is not a multiple of 1280)
constexpr int DOWN_RPL_F = 2, DOWN_KS_F = (N % (DSG * 80) == 0) ? 80 : 32;
template <int T>
void launch_fused_down(sycl::queue* st, const Args& m, Scratch sc) {
    constexpr int RPL = DOWN_RPL_F, KS = DOWN_KS_F;
    constexpr int SLAB = DSG * KS, NSLAB = D / SLAB, RPG = SG * RPL, NRG = (PR + RPG - 1) / RPG;
    static_assert(NRG <= NRG_MAX, "the scratch holds every row group");
    constexpr size_t XS = (size_t) T * SLAB > (size_t) DSG * T * RPG ? (size_t) T * SLAB : (size_t) DSG * T * RPG;
    st->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> xs(sycl::range<1>(XS), cgh);
        sycl::local_accessor<float, 1> red(sycl::range<1>((size_t) DSG * TM), cgh);
        sycl::local_accessor<int, 1> flag(sycl::range<1>(1), cgh);
        cgh.parallel_for<dpct_kernel_name<class gr_fused_down_sycl, dpct_kernel_scalar<T>>>(
            sycl::nd_range<3>(sycl::range(1, 1, NRG * NSLAB * DTH), sycl::range(1, 1, DTH)),
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                gr_fused_down_kernel<T, RPL, KS>(m, sc, xs.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                 red.get_multi_ptr<sycl::access::decorated::no>().get(),
                                                 flag.get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
}
template <int T>
void launch_fused_up(sycl::queue* st, const Args& m) {
    st->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> lo(sycl::range<1>((size_t) T * LR), cgh);
        sycl::local_accessor<float, 1> pr(sycl::range<1>((size_t) UQF * T * 64), cgh);
        sycl::local_accessor<float, 1> gs(sycl::range<1>((size_t) T * HC * UP_COLS_F), cgh);
        cgh.parallel_for<dpct_kernel_name<class gr_fused_up_sycl, dpct_kernel_scalar<T>>>(
            sycl::nd_range<3>(sycl::range(1, 1, (N / UP_COLS_F) * DTH), sycl::range(1, 1, DTH)),
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                gr_fused_up_kernel<T>(m, lo.get_multi_ptr<sycl::access::decorated::no>().get(),
                                      pr.get_multi_ptr<sycl::access::decorated::no>().get(),
                                      gs.get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
}
template <int T>
void read_fused_t(sycl::queue* st, const Args& m, Scratch sc) {
    launch_fused_down<T>(st, m, sc);
    launch_fused_up<T>(st, m);
}

bool read(const GrMulti& m, sycl::queue* st) {
    Args args;
    if (!gr_q8::args_of(m, args)) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "strata: STRATA_GR_FUSED: a hyper-connection read whose rows are not at the fixed strides "
                                 "takes the default read\n");
        return false;
    }
    const Scratch sc = gr_q8::scratch_of(st);
    switch (m.T) {
        case 1: read_fused_t<1>(st, args, sc); break;
        case 2: read_fused_t<2>(st, args, sc); break;
        case 3: read_fused_t<3>(st, args, sc); break;
        case 4: read_fused_t<4>(st, args, sc); break;
        case 5: read_fused_t<5>(st, args, sc); break;
        case 6: read_fused_t<6>(st, args, sc); break;
        case 7: read_fused_t<7>(st, args, sc); break;
        default: read_fused_t<8>(st, args, sc); break;
    }
    return true;
}
}  // namespace gr_fused

}  // namespace

void fused_gr_q8_0_split_host(const uint8_t* blocks, uint8_t* out, int64_t rows, int64_t K) {
    const int64_t nb = K / 32;
    uint8_t* qs = out;
    uint8_t* ds = out + (size_t) rows * K;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* src = blocks + (size_t) (r * nb + b) * 34;
            std::memcpy(ds + (size_t) (r * nb + b) * 2, src, 2);
            std::memcpy(qs + (size_t) r * K + b * 32, src + 2, 32);
        }
}

void fused_gr_dequant_q8_0_split(const uint8_t* split_q8, uint16_t* bf16_out, int64_t elements, void* stream) {
    if (!split_q8 || !bf16_out || elements <= 0 || (elements & 31) != 0) return;
    dpct::queue_ptr q = strata::q_of(stream);
    const int8_t* qs = reinterpret_cast<const int8_t*>(split_q8);
    const sycl::half* ds = reinterpret_cast<const sycl::half*>(split_q8 + (size_t) elements);
    constexpr size_t kWg = 256;
    const size_t n = (size_t) elements;
    const size_t global = ((n + kWg - 1) / kWg) * kWg;
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->parallel_for<class gr_dequant_q8_0_split_bf16>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_linear_id();
            if (idx >= n) return;
            const float val = (float) qs[idx] * (float) ds[idx >> 5];
            uint32_t bits = sycl::bit_cast<uint32_t>(val);
            if ((bits & 0x7fffffffu) > 0x7f800000u) bits |= 0x00400000u;
            else bits += 0x7fffu + ((bits >> 16) & 1u);
            bf16_out[idx] = static_cast<uint16_t>(bits >> 16);
        });
}

void fused_gr_set_fused(int on) { gr_fused::g_override.store(on < 0 ? -1 : (on != 0 ? 1 : 0)); }

// one partials buffer per queue (the verifier's and the drafter's launches never share a queue; within a queue the
// launches are ordered, and a graph capture records the pointer)


static float* down_partials(sycl::queue* q) {
    static std::mutex mu;
    static std::unordered_map<sycl::queue*, float*> bufs;
    std::lock_guard<std::mutex> lk(mu);
    auto it = bufs.find(q);
    if (it != bufs.end()) return it->second;
    float* p = sycl::malloc_device<float>((size_t) std::max<int>(DOWN_SPLIT * kFusedGrMaxT, 16) * LR, *q);
    bufs[q] = p;
    return p;
}

// ================================ B70 0-ULP Wide BF16 HC Read (T = 9..128 in 4 launches, 1x w_up read) ================================
namespace gr_wide_bf16 {
struct WideArgs {
    const float* R;
    float* R_out;
    const float* bo_prev;
    const float* inj_prev;
    const float* w_norm;
    const uint16_t* w_down;
    const uint16_t* w_up;
    const uint16_t* w_inject;
    float* lo;
    float* rs;
    float* inject_out;
    float* mixed;
    float* xn;
    float* part2;
    float eps;
    int T;
    bool apply;
};

bool try_pack(const FusedGrArgs* a, int n_tok, float* xn, WideArgs& w) {
    const FusedGrArgs& a0 = a[0];
    if (!a0.R || !a0.w_norm || !a0.w_down || !a0.w_up || !a0.lo || !a0.rs || !a0.mixed ||
        a0.q8_down != nullptr || a0.q8_up != nullptr ||
        (a0.w_inject && !a0.inject_out) || (a0.apply && (!a0.bo_prev || !a0.inj_prev || !a0.R_out)))
        return false;
    for (int t = 1; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (x.R != a0.R + (size_t) t * D || x.R_out != (a0.R_out ? a0.R_out + (size_t) t * D : nullptr) ||
            x.apply != a0.apply || x.eps != a0.eps ||
            x.w_norm != a0.w_norm || x.w_down != a0.w_down || x.w_up != a0.w_up || x.w_inject != a0.w_inject ||
            x.lo != a0.lo + (size_t) t * LR || x.rs != a0.rs + (size_t) t * HC ||
            x.mixed != a0.mixed + (size_t) t * N)
            return false;
        if (a0.apply && (x.bo_prev != a0.bo_prev + (size_t) t * N || x.inj_prev != a0.inj_prev + (size_t) t * HC))
            return false;
        if (a0.w_inject && x.inject_out != a0.inject_out + (size_t) t * HC) return false;
    }
    w.R = a0.R; w.R_out = a0.R_out; w.bo_prev = a0.bo_prev; w.inj_prev = a0.inj_prev;
    w.w_norm = a0.w_norm; w.w_down = a0.w_down; w.w_up = a0.w_up; w.w_inject = a0.w_inject;
    w.lo = a0.lo; w.rs = a0.rs; w.inject_out = a0.inject_out; w.mixed = a0.mixed;
    w.xn = xn; w.part2 = nullptr; w.eps = a0.eps; w.T = n_tok; w.apply = a0.apply;
    return true;
}

float* wide_slice_partials(sycl::queue* q) {
    static std::mutex mu;
    static std::unordered_map<sycl::queue*, float*> bufs;
    std::lock_guard<std::mutex> lk(mu);
    auto it = bufs.find(q);
    if (it != bufs.end()) return it->second;
    float* p = sycl::malloc_device<float>((size_t) GRS_SLICES * kFusedGrWideT * GRS_ROWS, *q);
    bufs[q] = p;
    return p;
}

__dpct_inline__ void norm_kernel(WideArgs w) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto& part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[WARPS]>(item.get_group());
    auto& s_rs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(item.get_group());
    const int tok = (int) item.get_group(2) / HC, c = (int) item.get_group(2) % HC;
    const float* R_tok = w.R + (size_t) tok * D;
    float* xn = w.xn + (size_t) tok * D;
    const int t = (int) item.get_local_id(2), lane = t & 31, warp = t >> 5;
    const float gw = w.apply ? 2.0f * sigmoidf_(w.inj_prev[(size_t) tok * HC + c] / (float) HC) : 0.0f;
    constexpr int MAXK = (N + THREADS * 4 - 1) / (THREADS * 4) + 1;
    sycl::float4 keep[MAXK];
    int kept = 0;
    float ss = 0.0f;
    const int first_i = t * 4 + ((c * N - t * 4 + THREADS * 4 - 1) / (THREADS * 4)) * (THREADS * 4);
    const int end_i = (c + 1) * N;
    for (int i = first_i; i < end_i; i += THREADS * 4) {
        const int d = i - c * N;
        sycl::float4 r = *reinterpret_cast<const sycl::float4*>(R_tok + i);
        if (w.apply) {
            const sycl::float4 b = *reinterpret_cast<const sycl::float4*>(w.bo_prev + (size_t) tok * N + d);
            r.x() = sycl::fma((float) (b.x()), gw, r.x());
            r.y() = sycl::fma((float) (b.y()), gw, r.y());
            r.z() = sycl::fma((float) (b.z()), gw, r.z());
            r.w() = sycl::fma((float) (b.w()), gw, r.w());
        }
        const sycl::float4 g = *reinterpret_cast<const sycl::float4*>(w.w_norm + i);
        ss += r.x() * r.x() + r.y() * r.y() + r.z() * r.z() + r.w() * r.w();
        if (kept < MAXK) keep[kept++] = sycl::float4(r.x() * g.x(), r.y() * g.y(), r.z() * g.z(), r.w() * g.w());
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    item.barrier(sycl::access::fence_space::local_space);
    if (t == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int ww = 0; ww < WARPS; ++ww) sum += part[ww];
        s_rs = sycl::rsqrt(sum / (float) N + w.eps);
        w.rs[(size_t) tok * HC + c] = s_rs;
    }
    item.barrier(sycl::access::fence_space::local_space);
    const float rs = s_rs;
    int k = 0;
    for (int i = first_i; i < end_i && k < kept; i += THREADS * 4) {
        const sycl::float4 x = keep[k++];
        *reinterpret_cast<sycl::float4*>(xn + i) = sycl::float4(x.x() * rs, x.y() * rs, x.z() * rs, x.w() * rs);
    }
}

// SLM-cached chunked wide down-projection: ceil(T/8) x 80 WGs (640 WGs @ T=64), 4 KB SLM per WG.
__dpct_inline__ void down_sliced_kernel(WideArgs w) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto& tile = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kFusedGrMaxT * GRS_COLS]>(item.get_group());
    const int t = (int) item.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int ch = (int) item.get_group(1), k0 = ch * kFusedGrMaxT;
    const int nk = (k0 + kFusedGrMaxT <= w.T) ? kFusedGrMaxT : (w.T - k0);
    const int sl = (int) item.get_group(2), c0 = sl * GRS_COLS;
    for (int i = t; i < nk * GRS_COLS; i += THREADS) {
        const int k = i / GRS_COLS, c = i - k * GRS_COLS;
        tile[i] = w.xn[(size_t) (k0 + k) * D + c0 + c];
    }
    item.barrier(sycl::access::fence_space::local_space);
    const int rsub = lane >> 2, q = lane & 3;
    const bool inj = w.w_inject != nullptr;
    auto sg = item.get_sub_group();
    for (int r0 = 0; r0 < GRS_ROWS; r0 += WARPS * 8) {
        const int r = r0 + warp * 8 + rsub;
        const bool ok = r < LR || (r < GRS_ROWS && inj);
        const uint16_t* wrow = r < LR ? w.w_down + (size_t) r * D : w.w_inject + (size_t) (ok ? r - LR : 0) * D;
        sycl::uint4 wv[4];
#pragma unroll
        for (int cc = 0; cc < 4; ++cc)
            wv[cc] = ok ? reinterpret_cast<const sycl::uint4*>(wrow + c0)[q + 4 * cc] : sycl::uint4(0, 0, 0, 0);
        float acc[kFusedGrMaxT];
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            acc[k] = 0.0f;
            if (k < nk) {
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) acc[k] += dot8(wv[cc], tile + k * GRS_COLS + (q + 4 * cc) * 8);
            }
        }
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= nk) break;
            float v = acc[k];
            v += sycl::permute_group_by_xor(sg, v, 1);
            v += sycl::permute_group_by_xor(sg, v, 2);
            if (q == 0 && ok) w.part2[((size_t) sl * (size_t) w.T + (size_t) (k0 + k)) * GRS_ROWS + r] = v;
        }
    }
}

__dpct_inline__ void down_reduce_kernel(WideArgs w) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = (int) item.get_global_id(2);
    if (i >= w.T * GRS_ROWS) return;
    const int k = i / GRS_ROWS, r = i - k * GRS_ROWS;
    if (r >= LR && w.w_inject == nullptr) return;
    float x = 0.0f;
    for (int sl = 0; sl < GRS_SLICES; ++sl)
        x += w.part2[((size_t) sl * (size_t) w.T + (size_t) k) * GRS_ROWS + r];
    if (r < LR) {
        float v = 0.0f;
        v += x;
        v /= (float) HC;
        w.lo[(size_t) k * LR + r] = v / (1.0f + sycl::native::exp(-v));
    } else {
        w.inject_out[(size_t) k * HC + (r - LR)] = x;
    }
}

__dpct_inline__ float fadd_no_fma(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}
__dpct_inline__ float fmul_no_fma(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}

// Zero-SLM, zero-barrier wide up-projection: 320 work-groups (8 cols/WG = 1 col per warp), reads w_up EXACTLY ONCE
// across all T tokens (9..128), reuses cached normalized w.xn, and accumulates HC=4 streams with strict no-FMA add
// (0.000000-ULP bit-identical to gr_up_multi_kernel!).
__dpct_inline__ void up_wide_kernel(WideArgs w) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = (int) item.get_local_id(2), lane = t & 31, warp = t >> 5;
    const int d = (int) item.get_group(2) * WARPS + warp;
    constexpr int MAX_CH = (kFusedGrWideT + 31) / 32;
    float sum_hc[MAX_CH];
#pragma unroll
    for (int ch = 0; ch < MAX_CH; ++ch) sum_hc[ch] = 0.0f;
    for (int c = 0; c < HC; ++c) {
        const int i = c * N + d;
        const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(w.w_up + (size_t) i * LR);
        const sycl::uint4 wa = *(w4 + lane);
        const sycl::uint4 wb = lane < LR / 8 - 32 ? *(w4 + 32 + lane) : sycl::uint4(0, 0, 0, 0);
        for (int ch = 0; ch * 32 < w.T; ++ch) {
            const int k0 = ch * 32;
            const int nk = (k0 + 32 <= w.T) ? 32 : (w.T - k0);
            float mine = 0.0f;
            for (int j = 0; j < nk; ++j) {
                const float* lok = w.lo + (size_t) (k0 + j) * LR;
                float acc = dot8(wa, lok + lane * 8);
                if (lane < LR / 8 - 32) acc += dot8(wb, lok + (32 + lane) * 8);
                acc = warp_sum(acc);
                if (lane == j) mine = acc;
            }
            if (lane < nk) {
                const int k = k0 + lane;
                if (w.apply) {
                    float rv = w.R[(size_t) k * D + i];
                    rv = sycl::fma(w.bo_prev[(size_t) k * N + d],
                                   2.0f * sigmoidf_(w.inj_prev[(size_t) k * HC + c] / (float) HC), rv);
                    w.R_out[(size_t) k * D + i] = rv;
                }
                const float xv = w.xn[(size_t) k * D + i];
                const float gv = fmul_no_fma(xv, sigmoidf_(mine));
                sum_hc[ch] = fadd_no_fma(sum_hc[ch], gv);
            }
        }
    }
    for (int ch = 0; ch * 32 < w.T; ++ch) {
        const int k0 = ch * 32;
        const int nk = (k0 + 32 <= w.T) ? 32 : (w.T - k0);
        if (lane < nk) w.mixed[(size_t) (k0 + lane) * N + d] = sum_hc[ch] / (float) HC;
    }
}

bool launch(const FusedGrArgs* a, int n_tok, float* xn, sycl::queue* st,
            unsigned long long* stamp_buf, int stamp_i0) {
    if (!gr_norm_split() || !gr_down_sliced() || gr_fused::on()) return false;
    WideArgs w{};
    if (!try_pack(a, n_tok, xn, w)) return false;
    w.part2 = wide_slice_partials(st);
    strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_wide_norm_k>>(
        sycl::nd_range<3>(sycl::range(1, 1, (unsigned) (n_tok * HC)) * sycl::range(1, 1, THREADS),
                          sycl::range(1, 1, THREADS)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { norm_kernel(w); });
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, st);
    const unsigned nch = (unsigned) ((n_tok + kFusedGrMaxT - 1) / kFusedGrMaxT);
    strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_wide_down_sliced_k>>(
        sycl::nd_range<3>(sycl::range(1, nch, GRS_SLICES) * sycl::range(1, 1, THREADS),
                          sycl::range(1, 1, THREADS)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { down_sliced_kernel(w); });
    const unsigned nred = (unsigned) ((n_tok * GRS_ROWS + 127) / 128);
    strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_wide_down_reduce_k>>(
        sycl::nd_range<3>(sycl::range(1, 1, nred) * sycl::range(1, 1, 128), sycl::range(1, 1, 128)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { down_reduce_kernel(w); });
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, st);
    strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_wide_up_k>>(
        sycl::nd_range<3>(sycl::range(1, 1, (unsigned) (N / WARPS)) * sycl::range(1, 1, THREADS),
                          sycl::range(1, 1, THREADS)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { up_wide_kernel(w); });
    return true;
}
}  // namespace gr_wide_bf16

#ifdef STRATA_Q4S_BMG_AOT
namespace q4s_hc {
inline sycl::uint4 qwen4_hc_unpack_words(sycl::uint2 sig, uint32_t exponents, unsigned bias) {
    uint32_t words[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t pair = (i < 2 ? sig.x() : sig.y()) >> (16 * (i % 2));
        const uint32_t bits = exponents >> (8 * i);
        const unsigned e0 = bits & 15u, e1 = (bits >> 4) & 15u;
        const uint32_t exponent0 = e0 == 15 ? 0 : bias + e0;
        const uint32_t exponent1 = e1 == 15 ? 0 : bias + e1;
        words[i] = (pair & 0x7fu) | ((pair & 0x80u) << 8) | (exponent0 << 7) |
                   ((pair & 0x7f00u) << 8) | ((pair & 0x8000u) << 16) | (exponent1 << 23);
    }
    return sycl::uint4(words[0], words[1], words[2], words[3]);
}

template<size_t Elements, bool Mixed>
inline void qwen4_hc_down_weights(const uint8_t* packed, const uint16_t* raw, int row, int slice,
                                 sycl::sub_group sg, sycl::uint4 (&weights)[4]) {
    using namespace sycl::ext::oneapi::experimental;
    constexpr auto props = properties{data_placement_striped, contiguous_memory, full_group};
    const size_t stripe = (size_t(row) * D + (slice / 4) * (GRS_COLS * 4)) / 8;
    const auto* low_words = reinterpret_cast<const uint32_t*>(packed);
    const auto* exponent_words = reinterpret_cast<const uint32_t*>(packed + Elements);
    const auto* metadata = reinterpret_cast<const uint32_t*>(packed + Elements + Elements / 2);
    using Space = sycl::access::address_space;
    constexpr auto decorated = sycl::access::decorated::yes;
    sycl::uint8 low_bytes;
    sycl::uint4 exponents;
    group_load(sg, sycl::address_space_cast<Space::global_space, decorated>(low_words + stripe * 2),
               low_bytes, props);
    group_load(sg, sycl::address_space_cast<Space::global_space, decorated>(exponent_words + stripe),
               exponents, props);
    constexpr size_t Group = hc_down_exponent_group;
    const unsigned biases = metadata[(size_t(row) * D + slice * GRS_COLS) / (4 * Group)];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned bias = (biases >> (8 * j)) & 255u;
        if (Mixed && bias == 255u) {
            const int lane = int(sg.get_local_linear_id()) % 4;
            const size_t start = size_t(row) * D + slice * GRS_COLS + j * Group;
            weights[j] = reinterpret_cast<const sycl::uint4*>(raw + start)[lane];
            continue;
        }
        const uint32_t exponent = exponents[j];
        // The mantissa and low exponent bit are already in the low byte.
        auto expand = [bias](uint32_t delta) {
            const uint32_t zeros = ((delta + 0x01010101u) & 0x08080808u) >> 3;
            return (delta + bias * 0x01010101u) & ~(zeros * 0xffu);
        };
        const uint32_t lo = expand(exponent & 0x07070707u) | ((exponent << 4) & 0x80808080u);
        const uint32_t hi = expand((exponent >> 4) & 0x07070707u) | (exponent & 0x80808080u);
        uint32_t result[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t pair = low_bytes[2 * j + i / 2] >> (16 * (i % 2));
            const uint32_t first = (lo >> (8 * i)) & 255u, second = (hi >> (8 * i)) & 255u;
            result[i] = (pair & 255u) | (first << 8) | ((pair & 0xff00u) << 8) | (second << 24);
        }
        weights[j] = sycl::uint4(result[0], result[1], result[2], result[3]);
    }
}
template<bool Mixed>
inline void qwen4_hc_up_weights(const uint8_t* packed, const sycl::uint4* raw, size_t row_base, int lane,
                               sycl::sub_group sg, sycl::uint4& first, sycl::uint4& second) {
    using namespace sycl::ext::oneapi::experimental;
    constexpr auto props = properties{data_placement_striped, contiguous_memory, full_group};
    constexpr size_t Elements = hc_up_elements;
    using Space = sycl::access::address_space;
    constexpr auto decorated = sycl::access::decorated::yes;
    const auto* sig = reinterpret_cast<const uint32_t*>(packed);
    const auto* exp = reinterpret_cast<const uint32_t*>(packed + Elements);
    const auto* metadata = reinterpret_cast<const uint32_t*>(packed + Elements + Elements / 2);
    sycl::uint4 low;
    sycl::uint2 high;
    group_load(sg, sycl::address_space_cast<Space::global_space, decorated>(sig + row_base * 2), low, props);
    group_load(sg, sycl::address_space_cast<Space::global_space, decorated>(exp + row_base), high, props);
    const unsigned bias = metadata[row_base / 32] >> (8 * (lane / 8));
    first = Mixed && (bias & 255u) == 255u ? raw[row_base + lane]
        : qwen4_hc_unpack_words({low[0], low[1]}, high[0], bias & 255u);
    second = Mixed && ((bias >> 16) & 255u) == 255u ? raw[row_base + 16 + lane]
        : qwen4_hc_unpack_words({low[2], low[3]}, high[1], (bias >> 16) & 255u);
}

// The Q4S verifier supplies consecutive token planes. Read only one row
// descriptor per kernel, keeping the residual update in the norm stage.
void norm(sycl::queue* q, const FusedGrArgs& a, int rows, float* xn) {
    strata::kprof::kp(q, __FILE__, "q4s_hc_norm", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(WARPS, h);
        h.parallel_for(sycl::nd_range<1>{size_t(rows) * HC * THREADS, THREADS},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int g = it.get_group_linear_id(), t = g / HC, stream = g % HC;
                const int tid = it.get_local_linear_id(), lane = tid % 32;
                const float gate = a.apply ? 2.f * sigmoidf_(a.inj_prev[g] / float(HC)) : 0.f;
                const auto* r = reinterpret_cast<const sycl::float4*>(a.R + g * N);
                const auto* w = reinterpret_cast<const sycl::float4*>(a.w_norm + stream * N);
                sycl::float4 x[N / (THREADS * 4)];
                float sum = 0.f;
#pragma unroll
                for (int i = 0; i < N / (THREADS * 4); ++i) {
                    const int idx = tid + i * THREADS;
                    auto v = r[idx];
                    if (a.apply) {
                        auto bo = reinterpret_cast<const sycl::float4*>(a.bo_prev + t * N)[idx];
                        v = sycl::fma(bo, sycl::float4(gate), v);
                        reinterpret_cast<sycl::float4*>(a.R_out + g * N)[idx] = v;
                    }
                    sum += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
                    x[i] = v * w[idx];
                }
#pragma unroll
                for (int offset = 16; offset; offset /= 2)
                    sum += sycl::permute_group_by_xor(it.get_sub_group(), sum, offset);
                if (!lane) sums[tid / 32] = sum;
                it.barrier(sycl::access::fence_space::local_space);
                float rs = 0.f;
#pragma unroll
                for (int i = 0; i < WARPS; ++i) rs += sums[i];
                rs = sycl::rsqrt(rs / float(N) + a.eps);
                if (!tid) a.rs[g] = rs;
#pragma unroll
                for (int i = 0; i < N / (THREADS * 4); ++i)
                    reinterpret_cast<sycl::float4*>(xn + g * N)[tid + i * THREADS] = x[i] * rs;
            });
    });
}

// Four consecutive lanes own each 128-value slice. Preserve both the
// original four chains of dot8 and the ordered accumulation of 64 slices.
template<int T, bool Packed, bool Mixed = false>
void down(sycl::queue* q, const FusedGrArgs& a, const float* xn, float* part, const uint8_t* packed) {
    constexpr int lanes = 4, threads = lanes * GRS_SLICES;
    const auto *wd = a.w_down, *wi = a.w_inject;
    auto* inject = a.inject_out;
    strata::kprof::kp(q, __FILE__, "q4s_hc_down", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(T * GRS_SLICES, h);
        h.parallel_for(sycl::nd_range<1>{size_t(GRS_ROWS) * threads, threads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int row = it.get_group_linear_id(), id = it.get_local_linear_id();
                const int lane = id % lanes, slice = id / lanes, column = slice * GRS_COLS;
                sycl::uint4 wv[4];
                if constexpr (Packed) {
                    if (row < LR)
                        qwen4_hc_down_weights<hc_up_elements, Mixed>(packed, wd, row, slice, it.get_sub_group(), wv);
                    else
                        qwen4_hc_down_weights<hc_inject_elements, Mixed>(packed + hc_down_packed_bytes, wi, row - LR, slice,
                                                                 it.get_sub_group(), wv);
                } else {
                    const auto* raw = row < LR ? wd + size_t(row) * D : wi + size_t(row - LR) * D;
                    const auto* w = reinterpret_cast<const sycl::uint4*>(raw + column);
#pragma unroll
                    for (int j = 0; j < 4; ++j) wv[j] = w[lane + lanes * j];
                }
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const auto* x = xn + k * D + column;
                    float sum = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) sum += dot8(wv[j], x + 8 * (lane + lanes * j));
                    sum += sycl::permute_group_by_xor(it.get_sub_group(), sum, 1);
                    sum += sycl::permute_group_by_xor(it.get_sub_group(), sum, 2);
                    if (!lane) partial[k * GRS_SLICES + slice] = sum;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (id < T) {
                    float sum = 0.f;
#pragma unroll
                    for (int s = 0; s < GRS_SLICES; ++s) sum += partial[id * GRS_SLICES + s];
                    if (row < LR) part[id * LR + row] = sum;
                    else inject[id * HC + row - LR] = sum;
                }
            });
    });
}

// One work-group owns one 32-element Q8_1 block across T tokens. Pair the
// two halves of the BF16 dot and the quantizer before their SIMD16 XOR trees.
template<int T, bool Packed, bool Mixed = false>
void up(sycl::queue* q, const FusedGrArgs& a, const float* xn, const float* part, const uint8_t* packed) {
    constexpr int width = 16, threads = 512, columns = 32;
    const auto* weights = reinterpret_cast<const sycl::uint4*>(a.w_up);
    auto *mixed = a.mixed, *out = a.lo;
    auto* quant = reinterpret_cast<Q81Block*>(a.q8_mixed);
    strata::kprof::kp(q, __FILE__, "q4s_hc_up", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lo(T * LR, h), weighted(T * HC * columns, h);
        h.parallel_for(sycl::nd_range<1>{size_t(N / columns) * threads, threads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int tid = it.get_local_linear_id(), lane = tid % width;
                const int column = it.get_group_linear_id() * columns;
                for (int i = tid; i < T * LR; i += threads) {
                    const float x = (0.f + part[i]) / float(HC);
                    const float y = x / (1.f + sycl::native::exp(-x));
                    lo[i] = y;
                    if (!column) out[i] = y;
                }
                it.barrier(sycl::access::fence_space::local_space);
                auto sg = it.get_sub_group();
                for (int r = tid / width; r < HC * columns; r += threads / width) {
                    const int index = r / columns * N + column + r % columns;
                    const size_t base = size_t(index) * (LR / 8);
                    sycl::uint4 wa, wb;
                    if constexpr (Packed)
                        qwen4_hc_up_weights<Mixed>(packed + hc_down_inject_packed_bytes, weights, base, lane, sg, wa, wb);
                    else {
                        wa = weights[base + lane];
                        wb = weights[base + lane + width];
                    }
                    float mine = 0.f;
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const auto* x = lo.get_multi_ptr<sycl::access::decorated::no>().get() + k * LR;
                        float sum = dot8(wa, x + lane * 8);
                        sum += dot8(wb, x + (lane + width) * 8);
#pragma unroll
                        for (int off = width / 2; off; off /= 2) sum += sycl::permute_group_by_xor(sg, sum, off);
                        if (lane == k) mine = sum;
                    }
                    if (lane < T) weighted[lane * HC * columns + r] = xn[lane * D + index] * sigmoidf_(mine);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const int t = tid / width;
                if (t >= T) return;
                auto mix = [&](int d) {
                    float sum = 0.f;
                    for (int c = 0; c < HC; ++c) sum += weighted[(t * HC + c) * columns + d];
                    return sum / float(HC);
                };
                const float low = mix(lane), high = mix(lane + width);
                mixed[t * N + column + lane] = low;
                mixed[t * N + column + lane + width] = high;
                float sum = low + high;
                float peak = sycl::fmax(sycl::fabs(low), sycl::fabs(high));
#pragma unroll
                for (int off = width / 2; off; off /= 2) {
                    sum += sycl::permute_group_by_xor(sg, sum, off);
                    peak = sycl::fmax(peak, sycl::permute_group_by_xor(sg, peak, off));
                }
                const float scale = q8_1_finite(peak / 127.f);
                auto& block = quant[(t * N + column) / columns];
                block.qs[lane] = q8_1_quant(low, scale, peak);
                block.qs[lane + width] = q8_1_quant(high, scale, peak);
                if (!lane) block.ds = q8_1_ds(scale, sum);
            });
    });
}

#ifdef STRATA_Q4_LITE
// Two tokens, fully packed HC only. Each group computes two rows and
// writes SiLU directly, so the up projection needs no activation pass.
void down_pair(sycl::queue* q, const FusedGrArgs& a, const float* xn, const uint8_t* packed) {
    constexpr int T = 2, rows = 2, lanes = 4, threads = lanes * GRS_SLICES / rows;
    static_assert(GRS_SLICES % rows == 0 && GRS_ROWS % rows == 0);
    auto* inject = a.inject_out;
    auto* activated = a.lo;
    strata::kprof::kp(q, __FILE__, "q4s_hc_down_pair", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(rows * T * GRS_SLICES, h);
        h.parallel_for(sycl::nd_range<1>{size_t(GRS_ROWS / rows) * threads, threads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int id = it.get_local_linear_id(), lane = id % lanes;
                const int first = it.get_group_linear_id() * rows;
#pragma unroll
                for (int half = 0; half < rows; ++half) {
                    const int slice = id / lanes + half * (GRS_SLICES / rows);
                    const int column = slice * GRS_COLS;
#pragma unroll
                    for (int offset = 0; offset < rows; ++offset) {
                        const int row = first + offset;
                        sycl::uint4 wv[4];
                        if (row < LR)
                            qwen4_hc_down_weights<hc_up_elements, false>(
                                packed, nullptr, row, slice, it.get_sub_group(), wv);
                        else
                            qwen4_hc_down_weights<hc_inject_elements, false>(
                                packed + hc_down_packed_bytes, nullptr, row - LR, slice, it.get_sub_group(), wv);
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const auto* x = xn + k * D + column;
                            float sum = 0.f;
#pragma unroll
                            for (int j = 0; j < 4; ++j) sum += dot8(wv[j], x + 8 * (lane + lanes * j));
                            sum += sycl::permute_group_by_xor(it.get_sub_group(), sum, 1);
                            sum += sycl::permute_group_by_xor(it.get_sub_group(), sum, 2);
                            if (!lane) partial[(offset * T + k) * GRS_SLICES + slice] = sum;
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (id < rows * T) {
                    const int row = first + id / T, token = id % T;
                    float sum = 0.f;
#pragma unroll
                    for (int s = 0; s < GRS_SLICES; ++s) sum += partial[id * GRS_SLICES + s];
                    if (row >= LR) {
                        inject[token * HC + row - LR] = sum;
                    } else {
                        const float x = (0.f + sum) / float(HC);
                        activated[token * LR + row] = x / (1.f + sycl::native::exp(-x));
                    }
                }
            });
    });
}

// The in-order queue makes the activated rows visible to all up groups.
void up_pair(sycl::queue* q, const FusedGrArgs& a, const float* xn, const uint8_t* packed) {
    constexpr int T = 2, width = 16, threads = 256, columns = 32;
    auto* mixed = a.mixed;
    const auto* lo = a.lo;
    auto* quant = reinterpret_cast<Q81Block*>(a.q8_mixed);
    strata::kprof::kp(q, __FILE__, "q4s_hc_up_pair", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> weighted(T * HC * columns, h);
        h.parallel_for(sycl::nd_range<1>{size_t(N / columns) * threads, threads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int tid = it.get_local_linear_id(), lane = tid % width;
                const int column = it.get_group_linear_id() * columns;
                auto sg = it.get_sub_group();
                for (int r = tid / width; r < HC * columns; r += threads / width) {
                    const int index = r / columns * N + column + r % columns;
                    const size_t base = size_t(index) * (LR / 8);
                    sycl::uint4 wa, wb;
                    qwen4_hc_up_weights<false>(packed + hc_down_inject_packed_bytes, nullptr, base, lane, sg, wa, wb);
                    float mine = 0.f;
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const auto* x = lo + k * LR;
                        float sum = dot8(wa, x + lane * 8);
                        sum += dot8(wb, x + (lane + width) * 8);
#pragma unroll
                        for (int off = width / 2; off; off /= 2) sum += sycl::permute_group_by_xor(sg, sum, off);
                        if (lane == k) mine = sum;
                    }
                    if (lane < T) weighted[lane * HC * columns + r] = xn[lane * D + index] * sigmoidf_(mine);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const int t = tid / width;
                if (t >= T) return;
                auto mix = [&](int d) {
                    float sum = 0.f;
                    for (int c = 0; c < HC; ++c) sum += weighted[(t * HC + c) * columns + d];
                    return sum / float(HC);
                };
                const float low = mix(lane), high = mix(lane + width);
                mixed[t * N + column + lane] = low;
                mixed[t * N + column + lane + width] = high;
                float sum = low + high;
                float peak = sycl::fmax(sycl::fabs(low), sycl::fabs(high));
#pragma unroll
                for (int off = width / 2; off; off /= 2) {
                    sum += sycl::permute_group_by_xor(sg, sum, off);
                    peak = sycl::fmax(peak, sycl::permute_group_by_xor(sg, peak, off));
                }
                const float scale = q8_1_finite(peak / 127.f);
                auto& block = quant[(t * N + column) / columns];
                block.qs[lane] = q8_1_quant(low, scale, peak);
                block.qs[lane + width] = q8_1_quant(high, scale, peak);
                if (!lane) block.ds = q8_1_ds(scale, sum);
            });
    });
}

#endif
bool read(const FusedGrArgs& a, int rows, float* xn, sycl::queue* q, const uint8_t* packed, bool has_raw_groups) {
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    if (rows < 1 || rows > 16 || !xn || !a.w_down || !a.w_up || !a.w_inject || !a.w_norm ||
        !a.q8_mixed || a.s_down || a.s_up || a.q8_down || a.q8_up || !q->is_in_order()) return false;
    auto* part = down_partials(q);
    if (!part) return false;
    norm(q, a, rows, xn);
    auto project = [&]<int T>() {
        // Mixed blocks require an extra read from BF16. At wider verification
        // widths the up projection and then the down projection are faster
        // directly from BF16. Keep the branch-free all-packed specialization.
        if (packed && has_raw_groups) {
            if constexpr (T >= 2 && T <= 6) down<T, true, true>(q, a, xn, part, packed);
            else down<T, false>(q, a, xn, part, nullptr);
            if constexpr (T <= 3) up<T, true, true>(q, a, xn, part, packed);
            else up<T, false>(q, a, xn, part, nullptr);
        } else if (packed) {
#ifdef STRATA_Q4_LITE
            if constexpr (T == 2) {
                if (qwen4_bmg::partial_q4s()) {
                    down_pair(q, a, xn, packed);
                    up_pair(q, a, xn, packed);
                    return;
                }
            }
#endif
            down<T, true>(q, a, xn, part, packed);
            up<T, true>(q, a, xn, part, packed);
        } else {
            down<T, false>(q, a, xn, part, nullptr);
            up<T, false>(q, a, xn, part, nullptr);
        }
    };
    switch (rows) {
        case 1: project.template operator()<1>(); break;
        case 2: project.template operator()<2>(); break;
        case 3: project.template operator()<3>(); break;
        case 4: project.template operator()<4>(); break;
        case 5: project.template operator()<5>(); break;
        case 6: project.template operator()<6>(); break;
        case 7: project.template operator()<7>(); break;
        case 8: project.template operator()<8>(); break;
        case 9: project.template operator()<9>(); break;
        case 10: project.template operator()<10>(); break;
        case 11: project.template operator()<11>(); break;
        case 12: project.template operator()<12>(); break;
        case 13: project.template operator()<13>(); break;
        case 14: project.template operator()<14>(); break;
        case 15: project.template operator()<15>(); break;
        case 16: project.template operator()<16>(); break;
    }
    return true;
}
} // namespace q4s_hc
#endif

bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    return fused_gr_read_multi_packed(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, nullptr);
}

static bool hc_tile_q4k() {
    static const bool on = [] { const char* e = std::getenv("STRATA_SYCL_QWEN4_HC_Q4K_TILE"); return !e || e[0] != '0'; }();
    return on;
}

bool fused_gr_read_multi_packed(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                unsigned long long* stamp_buf, int stamp_i0, const uint8_t* packed_up,
#ifdef STRATA_Q4_LITE
                                const uint8_t* packed_down, HcUpLayout layout, bool q8_down,
                                HcGdnOutput* gdn, const uint8_t* next_weights, const Qwen4RoutedTerms* routed) {
    if (gdn) gdn->prepared = false;
    const bool columns = layout == HcUpLayout::Q6Columns;
#else
                                const uint8_t* packed_down, bool q6_up, bool q8_down) {
#endif
    strata::workload_trace::Scope trace("decode.gr_read_api", stream, n_tok, D, LR, HC, N, 30);
    if (n_tok < 1 || n_tok > kFusedGrWideT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    if (n_tok > kFusedGrMaxT) {
        if (gr_wide_bf16::launch(a, n_tok, xn_scratch, strata::q_of(stream), stamp_buf, stamp_i0)) return false;
        // Fallback: slice non-contiguous wide windows into exact kFusedGrMaxT chunks.
        bool all_q8 = true;
        for (int t0 = 0; t0 < n_tok; t0 += kFusedGrMaxT) {
            const int cn = std::min(kFusedGrMaxT, n_tok - t0);
            const bool q8 = fused_gr_read_multi(a + t0, cn, xn_scratch + (size_t) t0 * (size_t) HC * (size_t) N,
                                                stream, t0 == 0 ? stamp_buf : nullptr, stamp_i0);
            all_q8 = all_q8 && q8;
        }
        return all_q8;
    }
    GrMulti m;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        const bool have_down = x.w_down != nullptr || x.q8_down != nullptr;
        const bool have_up = x.w_up != nullptr || x.q8_up != nullptr;
        if (!x.R || !x.w_norm || !have_down || !have_up || !x.lo || !x.rs || !x.mixed || (x.w_inject && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.q8_down != a[0].q8_down || x.q8_up != a[0].q8_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    m.xn = xn_scratch;
    m.T = n_tok;
    dpct::queue_ptr st = strata::q_of(stream);
#ifdef STRATA_Q4_LITE
    // The verifier passes routed terms only for an adjacent, in-place HC
    // residual write. Consume the update exactly once before dispatch.
    if (routed) {
        // Only the verifier's contiguous residual and route planes can
        // defer the combine. Reject invalid calls before touching either.
        if (!qwen4_norm_strided(m) || !routed->partials || !routed->counts || !routed->weights ||
            !routed->gates || !columns || !q8_down || !packed_down || N != 2048)
            throw std::invalid_argument("invalid Qwen4 resident HC inputs");
        launch_qwen4_gr_norm(st, m, packed_down, *routed);
        for (int t = 0; t < n_tok; ++t) {
            m.a[t].R = m.a[t].R_out;
            m.a[t].apply = false;
        }
    }
#endif
    // STRATA_HC_Q8=1: the Q8_0 projections native_dense loaded (null otherwise: the BF16 read below, as before)
    if (a[0].q8_down != nullptr && a[0].q8_up != nullptr && gr_q8::read(m, st)) return false;
    // STRATA_GR_FUSED=1: the two-kernel BF16 read above (another summation order - opt-in; unset: the reads below)
    if (gr_fused::on() && gr_fused::read(m, st)) return false;
    if(gr_soa_enabled() && (n_tok==1||n_tok==2||n_tok==4)){
        if(!gf_enabled(st,m)||!gf_phase("down")||gf_phase("up")||!gr_combo_silu_enabled()||!gr_up_rows16_enabled())
            throw std::logic_error("B60 GR cache requires the measured GR control combination");
        const auto* down=static_cast<const uint16_t*>(b60_cached_weight(a[0].w_down,30));
        const auto* up=static_cast<const uint16_t*>(b60_cached_weight(a[0].w_up,30));
        if(!down||!up)throw std::logic_error("B60 missing GR decode cache");
        for(int t=0;t<n_tok;++t){m.a[t].w_down=down;if(n_tok==4)m.a[t].w_up=up;}
    }
    // STRATA_GR_V3=1: the two-kernel read above (another summation order - opt-in)
    static const bool v3 = [] { const char* v = std::getenv("STRATA_GR_V3"); return v != nullptr && std::atoi(v) != 0; }();
    static int split3[64] = {};   // per device: 0 = not decided yet, 1 / 2 = column halves S, -1 = does not fit
    int dev3 = 0;
    if (v3) {
        dev3 = dpct::get_current_device_id();
        if (dev3 >= 0 && dev3 < 64 && split3[dev3] == 0) {
            int optin = 0;
            // SYCL port: the device's local memory is the limit (no per-kernel opt-in to raise)
            optin = (int) dpct::get_device(dev3).get_local_mem_size();
            const int limit = optin > 0 ? optin : 48 * 1024;
            const int need1 = (int) (kFusedGrMaxT * N * sizeof(float)), need2 = need1 / 2;
            int split = -1;
            if (need1 <= limit &&
                /*
                DPCT1027: The call to cudaFuncSetAttribute was replaced with
                0 because SYCL currently does not support corresponding setting.
                */
                0 == 0)
                split = 1;
            else if (need2 <= limit)
                // #375 (kenh0u): the S = 2 split (a 64 KB opt-in card: Turing) disagrees with itself in gr_parity
                // (graph replay vs direct call) - such a card keeps the default read until that split is fixed
                std::fprintf(stderr, "strata: STRATA_GR_V3=1 needs the two-half split on this card, which fails its "
                                     "checks (#375): the default read is used\n");
            /*
            DPCT1026: The call to cudaGetLastError was removed because this
            functionality is redundant in SYCL.
            */
; // drop any error the attempts left behind
            split3[dev3] = split;
        }
    }
    const int split = v3 && dev3 >= 0 && dev3 < 64 ? split3[dev3] : -1;
    if (split > 0) {   // 2 kernels; scratch = partials + sums of squares
        float* part = xn_scratch;
        float* ssg = xn_scratch + (size_t) n_tok * HC * 2 * PR;   // room for S = 2
        /*
        DPCT1083: The size of local memory in the migrated code may be
        different from the original code. Check that the allocated memory size
        in the migrated code is correct.
        */
        const size_t sm = (size_t)n_tok * (N / split) * sizeof(float);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        if (split == 2) {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(sm), cgh);

                cgh.parallel_for<dpct_kernel_name<
                    class gr_down_v3_kernel_c14ff7, dpct_kernel_scalar<2>>>(
                    sycl::nd_range<3>(sycl::range(1, HC * 2, LR / WARPS + 1) *
                                          sycl::range(1, 1, THREADS),
                                      sycl::range(1, 1, THREADS)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        gr_down_v3_kernel<2>(
                            m, part, ssg,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        } else {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(sm), cgh);

                cgh.parallel_for<dpct_kernel_name<
                    class gr_down_v3_kernel_88bc89, dpct_kernel_scalar<1>>>(
                    sycl::nd_range<3>(sycl::range(1, HC, LR / WARPS + 1) *
                                          sycl::range(1, 1, THREADS),
                                      sycl::range(1, 1, THREADS)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(
                        32)]] {
                        gr_down_v3_kernel<1>(
                            m, part, ssg,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (split == 2) {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_v3_kernel_6e945c,
                                              dpct_kernel_scalar<2>>>(
                sycl::nd_range<3>(sycl::range(1, 1, UPM_BLOCKS) *
                                      sycl::range(1, 1, THREADS),
                                  sycl::range(1, 1, THREADS)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_up_v3_kernel<2>(m, part, ssg);
                    });
        } else {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_v3_kernel_716779,
                                              dpct_kernel_scalar<1>>>(
                sycl::nd_range<3>(sycl::range(1, 1, UPM_BLOCKS) *
                                      sycl::range(1, 1, THREADS),
                                  sycl::range(1, 1, THREADS)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_up_v3_kernel<1>(m, part, ssg);
                    });
        }
        /*
        DPCT1010: SYCL uses exceptions to report errors and does not use the
        error codes. The cudaGetLastError function call was replaced with 0. You
        need to rewrite this code.
        */
        const dpct::err0 e3 = 0;

        return false;   // SYCL port: never writes the q8_1 images (STRATA_QFUSE is not supported here)
    }
    const bool direct_bounds = g_gr_norm_bounds_override < 0
        ? strata::qwen4_bmg::hc() && strata::qwen4_bmg::verify(st->get_device()) : g_gr_norm_bounds_override != 0;
    const bool cached_norm=!gf_enabled(st,m)&&g_gr_cached_norm_mode>0&&direct_bounds&&gr_norm_split()&&
        gr_down_sliced()&&gr_cached_norm_safe(a,n_tok,xn_scratch);
    m.part = down_partials(st);
    static const bool reuse_norm = strata::bm_default_on("STRATA_GR_CACHED_NORM", st->get_device(),
                                                         strata::core::kCompiledGeometry.n_embd != 2560);
    static const bool reuse_lo = strata::bm_default_on("STRATA_GR_LO_REUSE", st->get_device());
    if ((reuse_norm || reuse_lo) && !cached_norm && !gf_enabled(st, m) && gr_norm_split() && gr_down_sliced() &&
        !gr_more_groups(st) && !gr_large_grf(st) &&
        (strata::core::kCompiledGeometry.n_embd != 2560 || (!gr_up_ilp() && gr_up_cols() == UPM_COLS)) &&
        strata::intel_gpu_gen(st->get_device()) == strata::IntelGpuGen::Battlemage &&
        gr_reuse_safe(a, n_tok, xn_scratch)) {
        m.cached_norm = reuse_norm;
        m.cached_lo = reuse_lo;
        static const bool note = [] {
            std::fprintf(stderr, "strata: GR reuse enabled: normalized activation %d, low-rank SiLU %d\n",
                         (int) reuse_norm, (int) reuse_lo);
            return true;
        }();
        (void) note;
    }
    const bool qwen4_read = N == 2048 && LR == 256 && HC == 4 && direct_bounds &&
        gr_norm_split() && gr_down_sliced() && gr_more_groups(st) && !gr_large_grf(st) &&
        strata::qwen4_bmg::hc() && strata::qwen4_bmg::verify(st->get_device()) &&
        gr_reuse_safe(a, n_tok, xn_scratch) && gr_cached_norm_safe(a, n_tok, xn_scratch);
    {
        if (qwen4_read && !cached_norm && !g_gr_lo_once) {
#ifdef STRATA_Q4_LITE
            if (!routed)
                launch_qwen4_gr_norm(st, m, columns && q8_down && strata::kqp_b70::enabled(st->get_device())
                                           ? packed_down : nullptr);
#else
            launch_qwen4_gr_norm(st, m);
#endif
            // The up projection reads normalized residuals from xn. Any
            // pending residual was already written by normalization.
            for (int t = 0; t < n_tok; ++t) m.a[t].apply = false;
        } else if (cached_norm)
            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_norm_cached_write>>(
                sycl::nd_range<3>(sycl::range(1,1,n_tok*HC)*sycl::range(1,1,THREADS),sycl::range(1,1,THREADS)),
                [=](sycl::nd_item<3>)[[sycl::reqd_sub_group_size(32)]]{gr_norm_cached_write_kernel(m);});
        else if (direct_bounds && gr_norm_split())
            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_norm_bounds_k>>(
                sycl::nd_range<3>(sycl::range(1, 1, n_tok * HC) * sycl::range(1, 1, THREADS), sycl::range(1, 1, THREADS)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_norm_bounds_port_kernel(m); });
        else if (gr_norm_split())
            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_norm_split_k>>(
                sycl::nd_range<3>(sycl::range(1, 1, n_tok * HC) * sycl::range(1, 1, THREADS), sycl::range(1, 1, THREADS)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_norm_split_port_kernel(m); });
        else
        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_norm_multi_kernel_2f4d92>>(
            sycl::nd_range<3>(sycl::range(1, 1, n_tok) *
                                  sycl::range(1, 1, THREADS),
                              sycl::range(1, 1, THREADS)),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                gr_norm_multi_kernel(m);
            });
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
    // the local-memory capacity is a per-DEVICE property: once per device (a layer split runs this on two cards).
    // SYCL port: upstream picks TILEV 1280 on sm_75 and takes the per-block limit below sm_70 (CUDA compute
    // capabilities, cudaFuncSetAttribute opt-ins); here the tile is the port's TILE and the device's local memory is
    // the only limit. The tiled kernel is the fallback (STRATA_GR_DOWN_SLICED=0 STRATA_GR_DOWN_DIRECT=0); the
    // default is the sliced kernel below.
    static bool attr[64] = {};
    static int chunk[64] = {};   // tokens the tiled down kernel may carry in one launch on this card
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev >= 0 && dev < 64 && !attr[dev]) {
        const int optin = (int) dpct::get_device(dev).get_local_mem_size();
        const int capacity = (optin > 0 ? optin : 48 * 1024) / (int) (TILE * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        attr[dev] = true;
    }
    const int chunk_tok = (dev >= 0 && dev < 64 && chunk[dev]) ? chunk[dev] : kFusedGrMaxT;
    const bool lo_once = (g_gr_lo_once||(cached_norm&&g_gr_cached_norm_mode>=2))&&gr_down_sliced();
    if (gr_down_sliced() && gr_more_groups(st) && !lo_once) {
        m.part2 = slice_partials(st);
        m.nsplit = 1;
#ifdef STRATA_Q4_LITE
#ifdef STRATA_HAS_QWEN4_HC_NATIVE_BF16
        // Restrict the tiled read to the resident Qwen4 verifier with both
        // validated weight packs and contiguous normalized and SiLU rows.
        if constexpr (N == 2048 && HC == 4 && LR == 256) {
            if (qwen4_read && !cached_norm && !m.a[0].apply && !gf_enabled(st, m) &&
                packed_up && layout != HcUpLayout::Default && (layout != HcUpLayout::Q4KRows || hc_tile_q4k()) && packed_down && q8_down && m.T <= 8 &&
                (m.T >= 2 || (m.T == 1 && columns && strata::kqp_b70::enabled(st->get_device()))) &&
                reinterpret_cast<uintptr_t>(m.xn) % 64 == 0 && reinterpret_cast<uintptr_t>(m.a[0].lo) % 32 == 0 &&
                reinterpret_cast<uintptr_t>(packed_up) % 16 == 0 && reinterpret_cast<uintptr_t>(packed_down) % 16 == 0 &&
                (!columns || (reinterpret_cast<uintptr_t>(m.part2) % 64 == 0 &&
                              reinterpret_cast<uintptr_t>(m.a[0].mixed) % 16 == 0 &&
                              reinterpret_cast<uintptr_t>(m.a[0].q8_mixed) % 4 == 0)) &&
                qwen4_hc_tile::strided(m)) {
                auto run = [&]<int Rows>() {
                    // A one-row verify can reuse the same packed weights and Q8 input
                    // formation. Restrict that case to the fused column layout.
                    if (columns && strata::kqp_b70::enabled(st->get_device()))
                        qwen4_hc_tile::down_tiles<Rows, true>(st, m, packed_down, packed_up);
                    else if constexpr (Rows > 1)
                        qwen4_hc_tile::down<Rows>(st, m, packed_down, columns);
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
                    if (!columns) {
                        if constexpr (Rows > 1) {
                            if (layout == HcUpLayout::Q4KRows) {
                                m.part = nullptr;
                                launch_qwen4_gr_up(st, m, packed_up, false, true);
                            } else qwen4_hc_tile::up<Rows>(st, m, packed_up);
                        }
                    } else {
                        auto up = [&]<bool Prepare>(Qwen4GdnQ5Input* buffer) {
                            if (next_weights && reinterpret_cast<uintptr_t>(next_weights) % 64 == 0 &&
                                strata::kqp_b70::enabled(st->get_device()))
                                qwen4_hc_tile::up_columns<Rows, Prepare, true>(st, m, packed_up, buffer, next_weights);
                            else qwen4_hc_tile::up_columns<Rows, Prepare>(st, m, packed_up, buffer);
                        };
                        if (gdn && gdn->buffer) {
                            up.template operator()<true>(gdn->buffer);
                            gdn->prepared = true;
                        } else up.template operator()<false>(nullptr);
                    }
                };
                switch (m.T) {
                    case 1: run.template operator()<1>(); break;
                    case 2: run.template operator()<2>(); break;
                    case 3: run.template operator()<3>(); break;
                    case 4: run.template operator()<4>(); break;
                    case 5: run.template operator()<5>(); break;
                    case 6: run.template operator()<6>(); break;
                    case 7: run.template operator()<7>(); break;
                    case 8: run.template operator()<8>(); break;
                }
                return true;
            }
        }
#endif
#endif
        launch_gr_more<true>(st, m, packed_down, q8_down);
    } else if (gr_down_sliced()) {
        m.part2 = slice_partials(st);
        m.nsplit = 1;
        const bool big = gr_large_grf(st);
        if(gf_enabled(st,m) && gf_phase("down")) gf_dispatch_down(st,m);
        else strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> tl(sycl::range<1>((size_t) kFusedGrMaxT * GRS_COLS), cgh);
            const sycl::nd_range<3> nr(sycl::range(1, 1, GRS_SLICES) * sycl::range(1, 1, THREADS), sycl::range(1, 1, THREADS));
            if (big)
                cgh.parallel_for<dpct_kernel_name<class gr_down_sliced_k_grf256>>(
                    nr, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                    [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                        gr_down_sliced_kernel(m, tl.get_multi_ptr<sycl::access::decorated::no>().get());
                    });
            else
                cgh.parallel_for<dpct_kernel_name<class gr_down_sliced_k>>(
                    nr, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                        gr_down_sliced_kernel(m, tl.get_multi_ptr<sycl::access::decorated::no>().get());
                    });
        });
        const unsigned nred = unsigned((n_tok * GRS_ROWS + 127) / 128);
        const sycl::nd_range<3> nr(sycl::range(1, 1, nred) * sycl::range(1, 1, 128),
                                    sycl::range(1, 1, 128));
        if(gf_enabled(st,m) && (gf_phase("up") || gr_combo_silu_enabled())) {
            st->parallel_for<GfReduce>(
                sycl::nd_range<3>(sycl::range(1,1,nred*128),sycl::range(1,1,128)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {gf_reduce_silu(m);});
        } else if (lo_once) {   // #3153: the reduce writes the low-rank SiLU rows (PrepareLo, the same kernel as the head's REUSE_LO)
            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_down_reduce_lo_once_k>>(nr,
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_down_reduce_kernel<false, true>(m); });
        } else if (m.cached_lo) {   // #4185 port (Battlemage default / STRATA_GR_LO_REUSE)
            static const bool reduce_ilp = strata::bm_default_on("STRATA_GR_REDUCE_ILP", st->get_device(), false);
            if (reduce_ilp) {
                strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_down_reduce_lo_ilp>>(nr,
                    [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                        gr_down_reduce_kernel<true, true>(m);
                    });
            } else {
                strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_down_reduce_lo>>(nr,
                    [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                        gr_down_reduce_kernel<false, true>(m);
                    });
            }
        } else
            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_down_reduce_k>>(nr,
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_down_reduce_kernel(m); });
    } else if (gr_down_direct()) {
        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_down_multi_direct>>(
            sycl::nd_range<3>(sycl::range(1, 1, DOWN_BLOCKS * DOWN_SPLIT + 1) * sycl::range(1, 1, THREADS),
                              sycl::range(1, 1, THREADS)),
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gr_down_multi_direct_kernel(m); });
    } else if (chunk_tok >= n_tok) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range((size_t)n_tok * TILE * sizeof(float)), cgh);
            cgh.parallel_for<
                dpct_kernel_name<class gr_down_multi_kernel_7f5820, dpct_kernel_scalar<TILE>>>(
                sycl::nd_range<3>(sycl::range(1, 1, DOWN_BLOCKS * DOWN_SPLIT + 1) *
                                      sycl::range(1, 1, THREADS),
                                  sycl::range(1, 1, THREADS)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        gr_down_multi_kernel<TILE>(
                            m, dpct_local_acc_ct1
                                   .get_multi_ptr<sycl::access::decorated::no>()
                                   .get());
                    });
        });
    } else {
        for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
            const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
            GrMulti c{};
            c.xn = xn_scratch + (size_t) c0 * D;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = a[c0 + k];
            c.part = m.part;
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            strata::kprof::kp(st, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range((size_t)ct * TILE * sizeof(float)), cgh);
                cgh.parallel_for<
                    dpct_kernel_name<class gr_down_multi_kernel_88cb86, dpct_kernel_scalar<TILE>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, DOWN_BLOCKS * DOWN_SPLIT + 1) *
                                          sycl::range(1, 1, THREADS),
                                      sycl::range(1, 1, THREADS)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            gr_down_multi_kernel<TILE>(
                                c, dpct_local_acc_ct1
                                       .get_multi_ptr<sycl::access::decorated::no>()
                                       .get());
                        });
            });
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    const bool private_q8=b60_gr_q8_up32_enabled() && n_tok==1 && a[0].q8_mixed &&
        !a[0].q8_down && !a[0].q8_up && gf_enabled(st,m) && gf_phase("down") && !gf_phase("up") && gr_combo_silu_enabled();
    bool quantized = private_q8;
    if(private_q8)launch_b60_gr_q8_up32_t1(st,m);
    else if(gf_enabled(st,m) && gf_phase("up")) gf_dispatch_up(st,m);
    else if(gf_enabled(st,m) && gr_combo_silu_enabled()) launch_gr_up_from_lo(st,m);
    else if(cached_norm){
        auto exp_props=sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::use_root_sync};
        if(g_gr_cached_norm_mode==3){
            GrUpCompactReady u{};u.w_up=m.a[0].w_up;u.xn=m.xn;u.T=m.T;
            for(int k=0;k<m.T;++k){u.lo[k]=m.a[k].lo;u.mixed[k]=m.a[k].mixed;}
            st->parallel_for<dpct_kernel_name<class gr_up_compact_ready>>(
                sycl::nd_range<3>(sycl::range(1,1,UPM_BLOCKS)*sycl::range(1,1,THREADS),sycl::range(1,1,THREADS)),exp_props,
                [=](sycl::nd_item<3>)[[sycl::reqd_sub_group_size(32)]]{gr_up_compact_ready_kernel(u);});
        }else if(lo_once)st->parallel_for<dpct_kernel_name<class gr_up_cached_norm_lo>>(
            sycl::nd_range<3>(sycl::range(1,1,UPM_BLOCKS)*sycl::range(1,1,THREADS),sycl::range(1,1,THREADS)),exp_props,
            [=](sycl::nd_item<3>)[[sycl::reqd_sub_group_size(32)]]{gr_up_cached_norm_kernel<true>(m);});
        else st->parallel_for<dpct_kernel_name<class gr_up_cached_norm>>(
            sycl::nd_range<3>(sycl::range(1,1,UPM_BLOCKS)*sycl::range(1,1,THREADS),sycl::range(1,1,THREADS)),exp_props,
            [=](sycl::nd_item<3>)[[sycl::reqd_sub_group_size(32)]]{gr_up_cached_norm_kernel<false>(m);});
    }else if (lo_once) {
        launch_gr_up_prepared_lo(m, st);
    } else if (gr_more_groups(st)) {
        if (qwen4_read && m.nsplit == 1) {
#ifdef STRATA_Q4_LITE
            quantized = launch_qwen4_gr_up(st, m, columns ? nullptr : packed_up, layout == HcUpLayout::Q6Rows, layout == HcUpLayout::Q4KRows);
#else
            quantized = launch_qwen4_gr_up(st, m, packed_up, q6_up);
#endif
        } else {
            launch_gr_more<false>(st, m);
        }
    } else {
        launch_gr_up_multi(st, m, gr_large_grf(st));   // STRATA_GR_UP_COLS (16 default, 8, 4): the same bits; Arc A-series: large GRF
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    return quantized;
}

// the bench only (AMD latency-hidden kernels): nothing to switch on the SYCL port
void fused_gr_set_fast(int) {}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return n_embd == N && hc == HC && hc_lr == LR;
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    const bool have_down = a.w_down != nullptr || a.q8_down != nullptr;
    const bool have_up = a.w_up != nullptr || a.q8_up != nullptr;
    if (!a.R || !a.w_norm || !have_down || !have_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    dpct::queue_ptr st = strata::q_of(stream);
    // SYCL port: the multi-token read's sliced down kernel and per-(token, stream) norm sum in their own orders, so a
    // window's token would differ in its last bits from this kernel's. The header promises "every token's outputs
    // are bitwise fused_gr_read(a[t])" (gr_parity checks it): with those paths on, the single read IS the multi read
    // of one token (each token's sums run in the same order whatever the window size).
    if (kDownXnTooBig || gr_down_sliced() || gr_norm_split() || gr_down_direct() ||
        (a.q8_down != nullptr && a.q8_up != nullptr)) {
        static std::mutex mu;
        static std::unordered_map<sycl::queue*, float*> xn;
        float* scratch;
        {
            std::lock_guard<std::mutex> lk(mu);
            float*& p = xn[st];
            if (!p) p = sycl::malloc_device<float>((size_t) D, *st);
            scratch = p;
        }
        fused_gr_read_multi(&a, 1, scratch, stream);
        return;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_down_kernel_a5fa71>>(
            sycl::nd_range<3>(sycl::range(1, 1, DOWN_BLOCKS + 1) *
                                  sycl::range(1, 1, THREADS),
                              sycl::range(1, 1, THREADS)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                gr_down_kernel(a);
            });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(st, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class gr_up_kernel_fe3258>>(
            sycl::nd_range<3>(sycl::range(1, 1, UP_BLOCKS) *
                                  sycl::range(1, 1, THREADS),
                              sycl::range(1, 1, THREADS)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                gr_up_kernel(a);
            });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
}


namespace {

/// The plain read, split, staged and (for one token) the single-token read on random bf16 weights and random inputs,
/// 1..8 tokens, with and without the pending write; every output of split and staged compared with the plain read's
/// bit for bit (and the plain read's with the single-token read's).  `why[v]` gets the first difference of variant
/// v; false if the check itself could not run.
bool fused_gr_selftest(bool ok_variant[4], std::string why[4]) try {
    constexpr int TM = kFusedGrMaxT;
    constexpr int NV = 4;                             // sets: 0 = plain, 1 = split, 2 = staged, 3 = single-token
    std::mt19937 rng(20260930u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);
    for (int v = 0; v < 4; ++v) { ok_variant[v] = v == 1; why[v].clear(); }

    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);   // R_out, xn, lo, rs, inject, mixed (floats)
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + NV * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (DPCT_CHECK_ERROR(base = (uint8_t *)sycl::malloc_device(
                             bytes, dpct::get_in_order_queue())) != 0) {
        /*
        DPCT1026: The call to cudaGetLastError was removed because this
        functionality is redundant in SYCL.
        */
        why[0] =
            "no room for the check (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[NV];
    for (Set& x : set) {
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    dpct::queue_ptr st = &dpct::get_in_order_queue();
    /*
    DPCT1025: The SYCL queue is created ignoring the flag and priority
    options.
    */
    bool ok =
        off <= bytes &&
        DPCT_CHECK_ERROR(st = dpct::get_current_device().create_queue(true)) ==
            0 &&
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        DPCT_CHECK_ERROR(
            st->memcpy(d_down, h_down.data(), h_down.size() * 2)) == 0 &&
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        DPCT_CHECK_ERROR(st->memcpy(d_up, h_up.data(), h_up.size() * 2)) == 0 &&
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        DPCT_CHECK_ERROR(st->memcpy(d_inj, h_inj.data(), h_inj.size() * 2)) ==
            0 &&
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        DPCT_CHECK_ERROR(
            st->memcpy(d_norm, h_norm.data(), h_norm.size() * 4)) == 0 &&
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        DPCT_CHECK_ERROR(st->memcpy(d_R, h_R.data(), h_R.size() * 4)) == 0 &&
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        DPCT_CHECK_ERROR(st->memcpy(d_bo, h_bo.data(), h_bo.size() * 4)) == 0 &&
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        DPCT_CHECK_ERROR(st->memcpy(d_ip, h_ip.data(), h_ip.size() * 4)) == 0;
    if (!ok) why[0] = "setting up the check failed";
    std::vector<float> h1, h2;
    // true when equal; false with the first difference in `w` (or a read-back failure in `ok`)
    auto same = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, std::string& w) {
        h1.resize(n);
        h2.resize(n);
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        if (DPCT_CHECK_ERROR(st->memcpy(h1.data(), d1, n * 4)) != 0 ||
            /*
            DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy
            API. While the origin API might be synchronous, it depends on the
            type of operand memory, so you may need to call wait() on event
            return by memcpy API to ensure synchronization behavior.
            */
            DPCT_CHECK_ERROR(st->memcpy(h2.data(), d2, n * 4)) != 0 ||
            DPCT_CHECK_ERROR(st->wait()) != 0) {
            why[0] = "reading back the check failed";
            ok = false;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t u1, u2;
            std::memcpy(&u1, &h1[i], 4);
            std::memcpy(&u2, &h2[i], 4);
            if (u1 != u2) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%08x, not %08x)", what, T,
                              apply ? " with the pending write" : "", i, u2, u1);
                w = buf;
                return false;
            }
        }
        return true;
    };
    auto all_same = [&](const Set& s1, const Set& s2, int T, int apply, std::string& w) {
        return same(s1.lo, s2.lo, (size_t) T * LR, "lo", T, apply, w) &&
               same(s1.rs, s2.rs, (size_t) T * HC, "rs", T, apply, w) &&
               same(s1.inj, s2.inj, (size_t) T * HC, "inject", T, apply, w) &&
               same(s1.mixed, s2.mixed, (size_t) T * N, "mixed", T, apply, w) &&
               same(s1.R_out, s2.R_out, (size_t) T * D, "R", T, apply, w);
    };
    ok_variant[2] = ok_variant[3] = ok;
    bool single_ok = ok;
    for (int apply = 0; apply < 2 && ok; ++apply) {
        for (int T = 1; T <= TM && ok; ++T) {
            FusedGrArgs a[NV][TM];
            for (int v = 0; v < NV; ++v) {
                const size_t span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                ok = ok &&
                     DPCT_CHECK_ERROR(st->memset(set[v].R_out, 0xFF, span)) ==
                         0; // the whole set
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                }
            }
            for (int v = 0; v < 3; ++v) {
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi(m, v + 1, st, nullptr, 0);
            }
            if (T == 1) fused_gr_read(a[3][0], st);
            /*
            DPCT1010: SYCL uses exceptions to report errors and does not
            use the error codes. The cudaGetLastError function call was replaced
            with 0. You need to rewrite this code.
            */
            if (0 != 0 || DPCT_CHECK_ERROR(st->wait()) != 0) {
                why[0] = "a kernel of the check failed";
                ok = false;
                break;
            }
            if (ok_variant[2] && !all_same(set[0], set[1], T, apply, why[2])) ok_variant[2] = false;
            if (ok && ok_variant[3] && !all_same(set[0], set[2], T, apply, why[3])) ok_variant[3] = false;
            if (ok && T == 1 && single_ok && !all_same(set[3], set[0], T, apply, why[1])) single_ok = false;
        }
    }
    if (!single_ok && ok) {                            // the plain read itself disagrees with the single-token read
        why[2] = why[3] = "the plain read differs from the single-token read: " + why[1];
        ok_variant[2] = ok_variant[3] = false;
    }
    if (st != &dpct::get_in_order_queue()) {
        st->wait();
        dpct::get_current_device().destroy_queue(st);
    }
    sycl::free(base, dpct::get_in_order_queue());
    /*
    DPCT1026: The call to cudaGetLastError was removed because this
    functionality is redundant in SYCL.
    */
    if (!ok) ok_variant[2] = ok_variant[3] = false;
    return ok;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}  // namespace

int fused_gr_variant() {
    int dev = 0;
    dev = dpct::get_current_device_id();
    const int v = dev >= 0 && dev < 64 ? g_variant[dev].load() : 0;
    if (v > 0) return v;
    // not checked on this card: the plain read, unless STRATA_HC_SPLIT names a variant (a test such as gr_parity)
    const char* e = std::getenv("STRATA_HC_SPLIT");
    return e != nullptr && (e[0] == '1' || e[0] == '2') ? env_variant() : kHcPlain;
}

void fused_gr_check() {
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64 || g_variant[dev].load() > 0) return;
    // SYCL port: the port's own read (sliced down / split norm, STRATA_GR_DOWN_SLICED etc.) does not use upstream's
    // variants, and their self-test crashes on the B70 (0.1.32 merge, under investigation): opt-in only.
    if (std::getenv("STRATA_HC_CHECK") == nullptr) {
        g_variant[dev].store(kHcPlain);
        return;
    }
    const int want = env_variant();
    if (want == kHcPlain) {
        g_variant[dev].store(kHcPlain);
        std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as the plain one (STRATA_HC_SPLIT=0)\n",
                     dev);
        return;
    }
    bool okv[4];
    std::string why[4];
    const bool ran = fused_gr_selftest(okv, why);
    int use = kHcPlain;
    if (want >= kHcStaged && okv[kHcStaged]) use = kHcStaged;
    else if (okv[kHcSplit]) use = kHcSplit;
    g_variant[dev].store(use);
    if (!ran)
        std::fprintf(stderr, "strata hc: CUDA%d: the check of split/staged could not run (%s)\n", dev, why[0].c_str());
    static const char* const name[4] = {"", "plain", "split", "staged"};
    for (int v = kHcStaged; v >= kHcSplit; --v)
        if (v <= want && !okv[v] && ran)
            std::fprintf(stderr, "strata hc: CUDA%d: the %s read differs from the plain read on this card - not used: "
                                 "%s\n", dev, name[v], why[v].c_str());
    static const char* const what[4] = {
        "", "the plain read (the norm per token, the down projection on 41 blocks)",
        "split (the norm per token and stream, then the plain read's down projection)",
        "staged (the norm per token and stream, the down projection's activations staged ahead by cp.async)"};
    std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as %s%s\n", dev, what[use],
                 use >= kHcSplit ? "; checked bit for bit against the plain read on this card (STRATA_HC_SPLIT=1 or 0 "
                                   "for the earlier ones)" : "");
}


}  // namespace strata::kernels
