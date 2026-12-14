// src/q4lite/q4_moe.hpp - CUDA routed-expert kernels of the Qwen4-35B-A3B engine (hidden D = 2048, expert ff I = 512, 256 experts, top-8).
//
// Same call shapes as Ling's moe_gu / moe_act / moe_dn / moe_experts_fused / moe_tc_* (src/ling32/ling32_kernels.hpp), same ExpertDesc and slab layout, but every expert may carry
// its own gu_code / dn_code from {1 S1.5, 2 S2_K, 3 S3_K, 4 S4_K, 5 S5_K, 6 S6_K, 7 S2_E8P, 8 S8_K} (codes are dispatched per pair, so Compact's mix of
// (1,1) (7,7) (4,4) (3,4) experts in one layer is fine, as are Balanced / Ultra's (5,6) (6,8) (4,5) (3,4) (6,6) (8,8)).  q4_codec.hpp documents the byte layouts.
//
// Slab layout (Section 4 body, 16 KiB aligned):  fp16 S_xd[I] | W_gu [2I, D] (gate rows 0..I-1, then up rows) | at dn_off: W_dn [D, I].  ExpertDesc{off, gu_code, dn_code, dn_off, body_bytes}:
// `desc` is the device array of the whole directory indexed by layer_base + expert id (layer_base = layer * 256 for the Compact / Balanced / Ultra files), `off` is relative to `sec4`.
// slab_ptrs (optional, device table indexed like desc): the slab's address wherever it lives (VRAM pool, pinned host memory, mapped file); a null entry skips the expert (another pass of the layer).
//
// Pipeline for N <= 16 decode tokens (pair p = token * top_k + slot; idx[p] = the expert id of pair p, device int):
//     fwht128(x -> xr [N, D])                              (float activations: the exact path, default)   or   quant_q8(x -> q [N, D/64], fwht = true)   (Q8_1 + dp4a)
//     moe_gu (xr -> gu [P, 2I])      moe_act (gu -> a [P, I], float or Q8; swiglu / S_xd / FWHT-128)      moe_dn (a -> ye [P, D])
//     (the router weights multiply ye in the caller's combine step, as in Ling's moe_combine)
// or, for ONE token, moe_experts_fused (all three stages in a single persistent kernel, bit-identical to moe_gu + moe_act + moe_dn with float activations).
// Prefill / verify batches: grouped_route -> grouped_gu -> moe_act -> grouped_dn (weights read once per tile of 16 pairs of an expert; float activations only; bit-identical to the per-pair kernels).
//
// Exactness: on the float path every result equals the CPU reference of q4_moe_cpu.hpp bit for bit (same lane order, explicit fma, own expf), and for codes 3..6, 8 it equals
// Ling's moe_gu / moe_dn bit for bit (tests/q4lite).  No tensor cores, no asm, no cp.async: sm_60 .. sm_121 (dp4a below sm_61 is plain integer arithmetic), and HIP wave32 through the hip_compat shim.
//
// Call moe_init() once per device (after cudaSetDevice, before any CUDA graph capture): it uploads the E8P codebook.  The launchers call it lazily when not capturing.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "ling32_kernels.hpp"
#include "q4_codec.hpp"

namespace strata::q4lite {
using ExpertDesc = strata::ling32::ExpertDesc;
}

namespace strata::q4lite::gpu {

using Q8Blk = strata::ling32::gpu::Q8Blk;   // 64-wide Q8_1 block: int8 qs[64], float d, float s (72 B)

bool moe_init(int device = -1);
// Replace the built-in E8P codebook by the file's sq.e8p_tables (2048 bytes on the host) for the current device; the two are identical in the shipped files.
bool moe_set_e8p_table(const uint8_t* host_2048);
// Device pointer to the 2048-byte (512 x u32) E8P codebook on `device` (initialises lazily if needed).
const uint32_t* moe_e8p_table_dev(int device = -1);

// y = x @ H128 per 128-block (the float-activation form of the experts' input).  x, y: [M, K] float, K % 128 == 0.
void fwht128(const float* x, float* y, int M, int K, cudaStream_t s);
// Q8_1(x) per 64-block, with an FWHT-128 first when `fwht` (K % 128 == 0).  out: [M, K/64] blocks.
void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s);

// gu[p][r] = W_gu(row r) . act[token(p)], r < 2I.  act: float [N, D] or Q8Blk [N, D/64] (act_q8).
void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs = nullptr);
// a[p] = FWHT-128( swiglu(gu[p][e], gu[p][I+e]) / S_xd[e] ), out float [P, I] or Q8Blk [P, I/64] (out_q8).  lim <= 0: plain silu(g) * u (Qwen4); lim > 0: Ling's clamped forms.
void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs = nullptr);
// ye[p][r] = W_dn(row r) . act[p], r < D.
void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs = nullptr);

// One token, top_k == 8, I == 512 (or 128 * k up to 1024), D % 256 == 0: the three stages in one persistent kernel.  gu: scratch [top_k][2I] floats, ye: [top_k][D], ctr: 32 zeroed ints (self-resetting).
bool moe_experts_fused_ok(int top_k, int D, int I);
void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I, const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr,
                       const uint8_t* const* slab_ptrs, cudaStream_t s);

// ---- grouped by expert (prefill, verify batches of any size).  Pairs are sorted by expert; each slab row block is read once per tile of up to 16 pairs.  Float activations.
struct GroupWork {
    int *perm = nullptr, *tile_e = nullptr, *tile_j = nullptr, *exp_start = nullptr, *exp_cnt = nullptr, *ntiles = nullptr;
    int max_tiles = 0, n_exp = 0, max_pairs = 0;
    int tn = 0;   // pairs per tile of the last grouped_tc_route
    // pre-split activations of the tensor-core kernels (grown on demand by grouped_tc_gu / grouped_tc_dn): fp16 hi / lo / mid terms and the inverse scale of every 64-group
    __half *xh = nullptr, *xl = nullptr, *xm = nullptr;
    float* xs = nullptr;
    size_t x_cap = 0;   // elements per term
    // STRATA_RDNA23: per-code compacted tile lists (allocated lazily when STRATA_RDNA23 is active)
    int *code_tile_e = nullptr, *code_tile_j = nullptr, *code_ntiles = nullptr;
    int code_stride = 0;
    bool use_code_lists = false;
    int h_code_ntiles[18] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
};
bool grouped_alloc(GroupWork& w, int max_pairs, int n_exp);
void grouped_free(GroupWork& w);
void grouped_route(const GroupWork& w, const int* idx, int P, cudaStream_t s);   // idx[p] in [0, n_exp)
void grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu,
                cudaStream_t s);
void grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye,
                cudaStream_t s);
void grouped_gu_q8(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const Q8Blk* x, float* gu,
                   cudaStream_t s);
void grouped_dn_q8(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const Q8Blk* act, float* ye,
                   cudaStream_t s);

// STRATA_RDNA23: RDNA2 (gfx1031) 0-ULP LDS-tiled TN=32 grouped experts & compacted per-code TC routing
void rdna2_grouped_route(GroupWork& w, const int* idx, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, cudaStream_t s);
void rdna2_grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu,
                      cudaStream_t s, int host_ntiles = -1);
void rdna2_grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye,
                      cudaStream_t s, int host_ntiles = -1);
void grouped_tc_route_rdna23(GroupWork& w, const int* idx, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, cudaStream_t s);

// ---- grouped by expert on the tensor cores (prefill batches of >= 32 tokens or so; CUDA sm_70+, not HIP): weights decoded to exact fp16 integers, float activations split into fp16 terms
// (mode 0: hi + lo = 22 bits, 1: three terms = the float, 4: hi only = fp16 activations), fp32 accumulation, eff scale per 64-group in fp32.  Same grouping, same output layout as grouped_gu / grouped_dn.
// Codes 1, 3..8 (code 2 has no kernel: use the scalar grouped path when it occurs).  code_mask: bit c set = some expert of the layer has gate/up (down) code c.
bool grouped_tc_available(int device);   // the device has tensor cores the kernels use and the build has the CUDA path
bool grouped_tc_code_ok(int code);
void grouped_tc_route(GroupWork& w, const int* idx, int P, cudaStream_t s);   // like grouped_route, tile width by the batch (stores w.tn)
bool grouped_tc_gu(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, int mode,
                   unsigned code_mask, cudaStream_t s);
bool grouped_tc_dn(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, int mode,
                   unsigned code_mask, cudaStream_t s);
bool grouped_tc_act_dn(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, const int* idx, int P, int top_k, int D, int I, const float* gu,
                       float* ye, int mode, unsigned code_mask, cudaStream_t s);

// Phase 2 PR 2.2: MonoMoE + Mirage Weight-Major SwapAB MoE (M = 1..8, routed + folded shared expert id=256)
struct MonoMoeSharedDesc {
    const uint8_t* gate_p = nullptr;
    int gate_code = 8;
    const uint8_t* up_p = nullptr;
    int up_code = 8;
    const uint8_t* down_p = nullptr;
    int down_code = 8;
};
bool moe_monomoe_swapab(const uint8_t* sec4, const ExpertDesc* desc, int il, int n_exp,
                        const uint8_t* const* slab_ptrs, const MonoMoeSharedDesc& sh,
                        const int* ridx, const float* rw, const float* sg,
                        const float* xr_f32, int M, int top_k, int D, int I,
                        float* y_out, bool exact, int device, cudaStream_t s);
void moe_monomoe_prefetch_last32(const uint8_t* sec4, const ExpertDesc* desc, int il, int n_exp,
                                 const uint8_t* const* slab_ptrs, int I, int device, cudaStream_t s);

// ---- test hooks
namespace debug {
// out[u] = the kernels' u / 255 (u = 0..255), to be compared with the true division
void div255_all(float* out256, cudaStream_t s);
// out[sb * 256 + i] = decoded weight (q * eff, float32) of superblock sb (n_sb superblocks at blocks)
void decode_sb(int code, const uint8_t* blocks, int n_sb, float* out, cudaStream_t s);
// out[r] = dot(W_row r, x) for W [rows, K] of `code`: the plain kernel's row dot (float activations; q8 != nullptr: Q8_1 blocks of x instead)
void dot_rows(int code, const uint8_t* W, int rows, int K, const float* x, const Q8Blk* q8, float* out, cudaStream_t s);
}  // namespace debug

}  // namespace strata::q4lite::gpu
