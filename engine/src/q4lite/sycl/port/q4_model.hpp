// src/q4lite/q4_model.hpp - the Qwen4-35B-A3B weights on the GPU (Mode A: every weight resident) and the layer table.
//
// Section 1 (the trunk) is uploaded tensor by tensor into one arena; the routed experts (Section 4) go as one block, addressed through the
// Section 3 directory.  Dense S_K matrices stay in their file form (row-contiguous 256-weight superblocks, code 6 or 8) and are read by
// Ling's S_K GEMV (strata::ling32::gpu::gemv_sk); the small BF16 matrices (router, GDN a/b, shared-expert gate) are widened to fp32.
// The structure mirrors strata::ling32::GpuModel on purpose (the Metal / HIP ports follow Ling's).
#pragma once

#include "ling32_model.hpp"          // DevMat, ExpertDesc (src/ling32, included, not edited)
#include "q4_glue.hpp"
#include "strata/q4lite/q4_file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

using ling32::DevMat;
using ling32::ExpertDesc;

// GatedResidual (hyper-connection) of one sub-layer: hc_norm weight is the RAW checkpoint weight (the kernels apply 1 + w).
struct HcWeights {
    const float* norm = nullptr;     // F32 [hc * D]
    DevMat down;                     // S8_K [hc_rank, hc*D]
    DevMat up;                       // S8_K [hc*D, hc_rank]
    DevMat inject;                   // S8_K [hc, hc*D]   (no inject on the final mixer)
};

struct GdnLayer {
    DevMat qkv, z, out;              // S6_K [conv_dim, D], S6_K [val_dim, D], S8_K [D, val_dim]
    const float *a = nullptr, *b = nullptr;       // fp32 [vheads, D] (BF16 on file)
    const float *conv = nullptr;                  // fp32 [conv_dim, conv_k]  (HF conv1d.weight [conv_dim,1,k])
    const float *A_log = nullptr, *dt_bias = nullptr, *norm = nullptr;   // [vheads], [vheads], [vdim]
};

struct AttnLayer {
    DevMat q, k, v, o;               // q [n_head * 2 * head_dim, D] (per head: query | gate), k/v [kv_dim, D], o [D, q_dim]
    const float *q_norm = nullptr, *k_norm = nullptr;     // F32 [head_dim] raw weights (1 + w applied by the kernel)
    DevMat ix_qk;                    // S8_K [(ix_heads + ix_kv_heads) * ix_dim, D]
    const float *ix_q_ln = nullptr, *ix_k_ln = nullptr;   // F32 [ix_dim]
};

struct MoeLayer {
    const float* gate = nullptr;     // fp32 [n_exp, D] (BF16 on file)
    DevMat sh_gate, sh_up, sh_down;  // S8_K [I_shared, D] x2, [D, I_shared]
    const float* sh_gate_w = nullptr;   // fp32 [D] (BF16 [1, D] on file): sigmoid(w . x) scales the shared expert
};

struct PleLayer {
    bool present = false;
    const float *conv = nullptr;     // fp32 [hc*D, conv_k]
    DevMat key, value;               // S8_K [hc*D, ple_dim], S8_K [D, ple_dim]
    const float *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr;   // F32 [hc*D] raw weights
};

struct Layer {
    bool is_full = false;
    HcWeights hc_attn, hc_mlp;
    GdnLayer gdn;
    AttnLayer attn;
    MoeLayer moe;
    PleLayer ple;
};

// out[t][r] = W_row(r) . act_t for an S_K matrix (act is float* in FWHT-128 domain when !act_q8, or Q8Blk* when act_q8).
inline void gemv_dense(const DevMat& m, const void* act, bool act_q8, int N, float* out, int out_stride, cudaStream_t s) {
#if defined(STRATA_USE_SYCL)
    if (m.qp && m.ep) {
        if (!act_q8 && N >= 16 && gpu::gemm_s8p_xmx(m.qp, m.ep, m.rows, m.cols, static_cast<const float*>(act), N, out, out_stride, s))
            return;
        if (act_q8) gpu::gemv_s8p_q8(m.qp, m.ep, m.rows, m.cols, act, N, out, out_stride, s);
        else gpu::gemv_s8p_f32(m.qp, m.ep, m.rows, m.cols, static_cast<const float*>(act), N, out, out_stride, s);
        return;
    }
#else
    if (!act_q8 && N == 1 && m.qp && m.ep) {
        ling32::gpu::gemv_s8p1(m.qp, m.ep, m.rows, m.cols, static_cast<const float*>(act), out, false, s);
        return;
    }
#endif
    ling32::gpu::gemv_sk(m.p, m.code, m.rows, m.cols, act, act_q8, N, out, out_stride, false, s);
}

struct LoadOptions {
    bool load_experts = true;        // false: trunk only (tests on a small card)
    bool verify_upload = false;      // compare every uploaded tensor with the file's bytes (slow)
    int device = 0;
    uint64_t reserve_bytes = 0;      // VRAM to leave free (activations, KV, state, drafter)
    int64_t vram_budget_bytes = -1;  // >= 0: explicit VRAM cap for routed experts; < 0: auto (free VRAM - reserve_bytes)
    double expert_frac = -1.0;       // >= 0: explicit fraction of expert bytes in VRAM
    bool embed_on_host = false;      // keep embed_tokens in pinned USM host memory (8-16 GB cards)
    bool pack_in_place = true;       // repack S8_K/S6_K trunk matrices directly into (qp, ep) during upload (saves 1.66 GiB VRAM)
    std::string expert_order = "strp"; // "strp" (STRP marginal hit/byte) or "id"
};

class GpuModel {
public:
    GpuModel() = default;
    ~GpuModel() { release(); }
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    bool load(const Q4File& f, const LoadOptions& opt, std::string& err);
    bool build_packed_s8(uint64_t keep_free, std::string& err);
    uint64_t packed_bytes = 0;
    void release();

    Q4Cfg cfg;
    std::vector<Layer> layers;
    DevMat embed, head;              // S8_K [V, D]
    const uint8_t* h_embed = nullptr;   // embed_on_host: pinned S8_K bytes
    HcWeights mixer;                 // final hyper_connection_mixer (no inject)
    const uint8_t* d_sec4 = nullptr;
    std::vector<ExpertDesc> experts; // host copy, [il * n_exp + eid]
    ExpertDesc* d_experts = nullptr;
    const uint8_t* const* d_slab_ptrs = nullptr;
    int min_code = 8;                // smallest code among the experts
    bool has_code[16] = {false};     // which expert codes occur (gu or dn)

    uint64_t trunk_bytes = 0, expert_bytes = 0;
    uint64_t expert_vram_bytes = 0, expert_host_bytes = 0;
    int experts_vram = 0, experts_host = 0;
    double est_h2d_mb_per_tok = 0.0;
    std::string tier_mode = "A";
    std::string order_source;
    double load_seconds = 0;
    std::string report() const;
    std::string describe_expert_profile(const Q4File& f) const;

private:
    uint8_t* arena_ = nullptr;
    size_t arena_size_ = 0;
    uint8_t* sec4_ = nullptr;
    std::vector<uint8_t*> sec4_chunks_;
    std::vector<void*> host_sec4_chunks_;
    std::vector<void*> packed_bufs_;
    uint8_t* h_embed_buf_ = nullptr;
    const uint8_t** slab_tab_ = nullptr;
    friend struct LoaderImpl;
};

}  // namespace strata::q4lite
