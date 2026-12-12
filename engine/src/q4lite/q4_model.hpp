// src/q4lite/q4_model.hpp - the Qwen4-35B-A3B weights on the GPU (Mode A: every weight resident) and the layer table.
//
// Section 1 (the trunk) is uploaded tensor by tensor into one arena; the routed experts (Section 4) go as one block, addressed through the
// Section 3 directory.  Dense S_K matrices stay in their file form (row-contiguous 256-weight superblocks, code 6 or 8) and are read by
// Ling's S_K GEMV (strata::ling32::gpu::gemv_sk); the small BF16 matrices (router, GDN a/b, shared-expert gate) are widened to fp32.
// The structure mirrors strata::ling32::GpuModel on purpose (the Metal / HIP ports follow Ling's).
#pragma once

#include "ling32_model.hpp"
#include "q4_bw.hpp"
#include "q4_gemv.hpp"          // DevMat, ExpertDesc (src/ling32, included, not edited)
#include "q4_hc.hpp"            // STRATA_HALO_Q4 fast dense Q8_1 + v_dot4 launchers
#include "q4_prefill.hpp"       // dense_gemm: the tensor-core path of prefill batches
#include "q4_verify_bw.hpp"     // Blackwell sm_120 m16n8k32 N=2..16 verify dense & MoE kernels
#include "q4_vhead_bw.hpp"      // Blackwell lossless kBlocks=64 bit-plane S8_K lm_head verifier
#include "q4_r9700.hpp"         // R9700 (gfx1201) per-device guard & sub-switches
#include "q4_verify_r9700.hpp"  // R9700 gfx1201 Wave32 WMMA N=2..16 verify dense & MoE kernels
#include "q4_vhead_r9700.hpp"   // R9700 gfx1201 lossless bit-plane S8_K lm_head verifier
#include "strata/q4lite/q4_file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_set>
#include <vector>

namespace strata::q4lite {

using ling32::DevMat;
using ling32::ExpertDesc;

// "This matrix has data on the device".  ling32::DevMat's own conversion to bool is `p != nullptr` (the Ling engine's meaning, untouched); a Qwen4
// stream-packed matrix (STRATA_Q4_PACK_S8) keeps only the packed copy (qp, ep) and no p, so every Qwen4 test for "is there such a matrix"
// asks this instead.
inline bool has_data(const DevMat& m) { return m.p != nullptr || m.qp != nullptr; }

// GatedResidual (hyper-connection) of one sub-layer: hc_norm weight is the RAW checkpoint weight (the kernels apply 1 + w).
struct HcWeights {
    const float* norm = nullptr;     // F32 [hc * D]
    DevMat down;                     // S8_K [hc_rank, hc*D]
    DevMat up;                       // S8_K [hc*D, hc_rank]
    DevMat inject;                   // S8_K [hc, hc*D]   (no inject on the final mixer)
};

struct GdnLayer {
    DevMat qkv, z, out;              // S6_K [conv_dim, D], S6_K [val_dim, D], S8_K [D, val_dim]
    const float *a = nullptr, *b = nullptr;          // fp32 [vheads, D] (0.2.29 default)
    const uint16_t *a_bf16 = nullptr, *b_bf16 = nullptr; // native BF16 [vheads, D] (when STRATA_Q4_BF16_GATES / STRATA_Q4_ARCH=1)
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
    const float* gate = nullptr;         // fp32 [n_exp, D] (0.2.29 default)
    const uint16_t* gate_bf16 = nullptr; // native BF16 [n_exp, D] (when STRATA_Q4_BF16_GATES / STRATA_Q4_ARCH=1)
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

// out[t][r] = W_row(r) . x_t for an S_K matrix.  N == 1 reads the packed copy of an S8_K matrix when the model built one (Ling's gemv_s8p1: aligned wide loads, bit-identical to gemv_sk).
std::unordered_set<const uint8_t*>& s8f_skip();   // q4_model.cu
// STRATA_Q4_D_S8F (default on, 0 = off): the decode GEMVs read the file form of the S8_K matrices (no packed copy needed; q4_gemv.cu gemv_s8f)
inline bool d_s8f_on() { static const bool on = [] { const char* e = std::getenv("STRATA_Q4_D_S8F"); return !(e && e[0] == '0'); }(); return on; }   // default ON (STRATA_Q4_D_S8F=0 off): only matrices without a packed copy use it
// STRATA_Q4_D_WIN=1: windows of 5..16 tokens (a speculative verify of K up to 15 drafts) run on the same GEMV as 1..4 (the per-token arithmetic is identical for every N) instead of Ling's generic gemv_sk
inline bool g_win_gemv = false;   // set by the engine while it builds / runs a verify window (STRATA_Q4_D_WIN=0 keeps Ling's generic GEMV for windows of 5..16)
inline int g_win_dev = -1;        // active CUDA device during verify window (used by Blackwell m16n8k32 verify dispatch)
inline int d_gemv_nmax() { static const int on = [] { const char* e = std::getenv("STRATA_Q4_D_WIN"); return e && e[0] == '0' ? 0 : (e && e[0] == '1' ? 2 : 1); }(); return (on == 2 || (on == 1 && g_win_gemv)) ? 16 : 4; }
// STRATA_HALO_Q4 fast form: barrier-free WPR=1 Q8_1 + v_dot4 dense S8_K / S6_K decode & verify GEMVs (default false; set by Q4Engine::init only under halo == 2).
inline bool g_halo_dense_q8 = false;
inline bool g_halo_s6_q8 = false;
inline void gemv_dense(const DevMat& m, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (g_win_gemv && N >= 2 && N <= 64 && g_win_dev >= 0 &&
        gpu::bw_verify_dense(m.p, m.code, m.rows, m.cols, m.qp, m.ep, x, N, out, out_stride, g_win_dev, s)) return;
    if (g_win_gemv && N >= 2 && N <= 16 && g_win_dev >= 0 &&
        gpu::r9700_verify_dense(m.p, m.code, m.rows, m.cols, m.qp, m.ep, x, N, out, out_stride, g_win_dev, s)) return;
    if (!m.p && m.qp && m.ep) {
        if (N <= d_gemv_nmax()) { gpu::gemv_s8_split(m.qp, m.ep, m.rows, m.cols, x, N, out, out_stride, s); return; }
        if (N > 1 && !(g_win_gemv && g_win_dev >= 0 && bw::exact_mode(g_win_dev)) && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n &&
            gpu::dense_gemm(m.p, m.code, m.rows, m.cols, m.qp, m.ep, x, N, out, out_stride, s)) return;
        gpu::gemv_s8_split(m.qp, m.ep, m.rows, m.cols, x, N, out, out_stride, s);
        return;
    }
    if (N <= d_gemv_nmax() && m.qp && m.ep) gpu::gemv_s8_split(m.qp, m.ep, m.rows, m.cols, x, N, out, out_stride, s);
    else if (g_halo_dense_q8 && d_s8f_on() && N <= d_gemv_nmax() && m.code == 8 && m.p && (m.cols & 255) == 0 && !(N <= 4 && s8f_skip().count(m.p))) gpu::gemv_s8f_q8_halo(m.p, m.rows, m.cols, x, N, out, out_stride, s);
    else if (d_s8f_on() && N <= d_gemv_nmax() && m.code == 8 && m.p && (m.cols & 255) == 0 && !(N <= 4 && s8f_skip().count(m.p))) gpu::gemv_s8f(m.p, m.rows, m.cols, x, N, out, out_stride, s);
    else if (g_halo_s6_q8 && N <= d_gemv_nmax() && m.code == 6 && m.p && (m.cols & 255) == 0 && gpu::halo_dense_q8_ready()) {
        ling32::gpu::quant_q8(x, gpu::halo_dense_q8_buf(), N, m.cols, false, s);
        ling32::gpu::gemv_sk(m.p, m.code, m.rows, m.cols, gpu::halo_dense_q8_buf(), true, N, out, out_stride, false, s);
    }
    else if (N > 1 && !(g_win_gemv && g_win_dev >= 0 && bw::exact_mode(g_win_dev)) && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n && gpu::dense_gemm(m.p, m.code, m.rows, m.cols, m.qp, m.ep, x, N, out, out_stride, s)) return;   // prefill batches: tensor cores (q4_prefill.hpp)
    else ling32::gpu::gemv_sk(m.p, m.code, m.rows, m.cols, x, false, N, out, out_stride, false, s);
}

struct LoadOptions {
    bool load_experts = true;        // false: trunk only (tests on a small card)
    bool verify_upload = false;      // compare every uploaded tensor with the file's bytes (slow)
    int device = 0;
    uint64_t reserve_bytes = 0;      // VRAM to leave free (activations, KV, state)
    bool embed_on_host = false;      // keep embed_tokens in pinned host memory (12 GB cards; the lookup copies N rows)
};

// Which routed experts live in VRAM (GpuModel::load_experts, q4_tier.cu).  The rest are read in place from pinned host memory through the slab_ptrs table.
struct ExpertPlan {
    uint64_t vram_budget = ~0ull;      // bytes of the VRAM pool for expert slabs (all of them when it is large enough)
    double vram_frac = -1.0;           // >= 0: instead, this fraction of the expert BYTES goes to VRAM (measurements)
    std::vector<uint32_t> order;       // (layer * n_exp + expert), hottest first; empty = expert id order
    // E4a expert helper card (the tier's fourth home, --expert-helper-device): when helper_device >= 0 the overflow experts (the ones the pinned host
    // block holds) get an ADDITIONAL staged copy in the helper card's VRAM, hottest first, capped by helper_budget_bytes.  The runtime homes do not
    // move: expert_in_vram and the slab_ptrs table keep today's values, and no helper-card address is ever written into a table a primary-card kernel
    // reads (there is no cross-device peer access in this engine, ever).  The helper table is dereferenced only by kernels launched on the helper card.
    int helper_device = -1;            // -1: off (default: single-device behavior byte-identical)
    uint64_t helper_budget_bytes = 0;  // staging cap in the helper card's VRAM (0 with helper_device >= 0: nothing is staged)
};

// An expert tier that has experts which are in neither the card nor pinned RAM (the SSD tier): before the routed experts of layer il run, the engine calls stage() with the
// routing of the layer (d_ridx, n_pairs = N * top_k, on the device); the tier makes every selected expert addressable through the slab table (reads it from the drive into a pinned
// ring), then returns.  It synchronises the stream, so the decode graphs are not used while a stager is set.
struct ExpertStager {
    virtual ~ExpertStager() = default;
    virtual bool stage(int il, int n_pairs, const int* d_ridx, cudaStream_t s, std::string& err) = 0;
};

// Runtime expert usage tracking (the elastic tier, q4_elastic.hpp): the engine counts the experts every MoE layer routed into d_usage (device, [layer * n_exp + expert], one atomic add per pick, inside
// the captured graphs too) and calls tick() at the start of every forward().  Once in a while tick() synchronises the stream, reads and clears the counts and swaps a hot expert of the RAM tier with a
// cold one of the card between two forward() calls.  Placement only: the arithmetic never depends on where a slab is.
struct ExpertTracker {
    virtual ~ExpertTracker() = default;
    virtual bool tick(int n_tokens, cudaStream_t s, std::string& err) = 0;
};

class GpuModel {
public:
    GpuModel() = default;
    ~GpuModel() { release(); }
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    bool load(const Q4File& f, const LoadOptions& opt, std::string& err);
    // After load() with load_experts = false: the routed experts, hottest first into a VRAM pool, the rest into pinned host memory (all in VRAM when the budget allows)
    bool load_experts(const Q4File& f, const ExpertPlan& plan, std::string& err);
    uint64_t expert_vram_bytes = 0, expert_host_bytes = 0;
    int experts_vram = 0, experts_host = 0;
    ExpertTracker* tracker = nullptr;      // set by the elastic tier when the usage tracking is on
    float* d_usage = nullptr;              // the routed-expert counts since the last tick
    ExpertStager* stager = nullptr;        // set by the elastic tier when some experts live on the drive
    std::vector<uint8_t> expert_in_vram;   // [il * n_exp + eid]
    // packed copies (int8 codes + fp32 group scales) of every S8_K trunk matrix for the single-token GEMV (gemv_dense); skipped (returns true, nothing built)
    // when less than keep_free bytes of device memory would remain
    bool build_packed_s8(uint64_t keep_free, std::string& err);
    bool build_bw_vhead(uint64_t keep_free, std::string& err);
    uint64_t packed_bytes = 0;
    gpu::BwVheadBitplane vhead_bp;
    // STRATA_HALO_Q4 fast form: optional Section-2 GPU hot-seed PLE (ple_hot_seed_ids_u32 + ple_hot_seed_q8_0, ~35.65 MB); returns true with ple_seed_rows == 0 if absent
    bool load_ple_hot_seed(const Q4File& f, std::string& err);
    const uint8_t* d_ple_seed_q8 = nullptr;
    int ple_seed_rows = 0;
    int ple_seed_row_bytes = 0;
    int ple_seed_head_dim = 0;
    std::vector<uint32_t> ple_seed_ids;     // [ple_seed_rows]
    std::vector<uint32_t> ple_seed_order;   // sorted index into ple_seed_ids for O(log N) lookup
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
    // STRATA_RDNA23 hybrid CPU-GPU MoE split: device table with nullptr for host experts, host table with pinned pointers for host experts (nullptr for VRAM experts)
    std::vector<const uint8_t*> rdna23_host_slabs;
    std::vector<const uint8_t*> rdna23_vram_slabs;
    const uint8_t* const* d_vram_slab_ptrs = nullptr;
    // E4a/E4b expert helper card (the tier's fourth home; --expert-helper-device, default off).  When helper_device >= 0 the overflow hot experts
    // are STAGED in the helper card's VRAM and their addresses live in d_helper_slab_ptrs, a device table allocated ON THE HELPER CARD: only a
    // kernel launched on the helper card could dereference it, and the dispatch wires none (it is an authoritative hold, never a read target).
    // In the replica mode (E4a: the tier kept the full pinned arena) the runtime homes do not move.  In the dispatch mode (E4b: the tier released
    // the pinned pool range the staged experts occupied) their bytes exist ONLY on the helper card, and their runtime home is a pinned row of the
    // tier's ring, refilled per layer by ElasticExperts::stage() with D2H copies on the helper card's own stream.  Either way the runtime tables
    // (d_slab_ptrs / rdna23_host_slabs / rdna23_vram_slabs) never hold a helper-card address and the helper card runs no kernels.
    // expert_helper_home[k] = 1 when key k is staged; accounting: experts_helper / expert_helper_bytes.
    std::vector<uint8_t> expert_helper_home;          // [il * n_exp + eid]
    const uint8_t* const* d_helper_slab_ptrs = nullptr;
    int helper_device = -1;
    uint64_t expert_helper_bytes = 0;
    int experts_helper = 0;
    bool sync_rdna23_slab_split(std::string& err);
    int min_code = 8;                // smallest code among the experts
    bool has_code[16] = {false};     // which expert codes occur (gu or dn)

    uint64_t trunk_bytes = 0, expert_bytes = 0;
    double load_seconds = 0;
    std::string report() const;

private:
    uint8_t* arena_ = nullptr;
    size_t arena_size_ = 0;
    uint8_t* sec4_ = nullptr;
    uint8_t* h_embed_buf_ = nullptr;
    uint8_t* h_sec4_ = nullptr;        // pinned host block of the experts that do not fit the card (load_experts)
    uint8_t* helper_sec4_ = nullptr;   // E4a: staged copies of the overflow experts in the helper card's VRAM (nullptr when off)
    const uint8_t** helper_slab_tab_ = nullptr;   // E4a: the helper card's slab table (allocated on the helper card)
    uint8_t* ple_seed_buf_ = nullptr;  // STRATA_HALO_Q4: device Q8_0 hot-seed PLE buffer
    int device_ = 0;
    std::vector<void*> packed_bufs_;
    const uint8_t** slab_tab_ = nullptr;
    const uint8_t** vram_slab_tab_ = nullptr;
    friend struct LoaderImpl;
};

}  // namespace strata::q4lite
