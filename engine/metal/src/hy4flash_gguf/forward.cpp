// engine/metal/src/hy4flash_gguf/forward.cpp - see forward.h.
//
// The node order is hy4_block.py's, which is llama.cpp's hy-v4-flash.cpp read into numpy for gate 1, so the two
// can be compared node by node.  Every arithmetic choice lives in the kernels; what is here is the wiring, the
// state and the host's turn at a cut.
#include "forward.h"

#include "attn.h"
#include "hy4_dfly_v3_metal.hpp"
#include "own_quant.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <thread>

namespace strata::hy4_flash {
namespace {

/// HY4_FLASH_SHARED_EARLY=0 puts the shared expert after the routed experts, inside the wait (an A/B switch).
/// Either way every value is the same; only whether the GPU computes it while the host is at the cut changes.
constexpr int kMoeSplitDefault = 2;

bool shared_early() {
    static const bool on = [] {
        const char* e = std::getenv("HY4_FLASH_SHARED_EARLY");
        return !(e != nullptr && *e != '\0' && std::atoi(e) == 0);
    }();
    return on;
}

/// HY4_FLASH_MOE_SPLIT=<T>: windows of at least T positions run each layer's routed experts in two halves - the
/// ones already in the arena first, while the host waits for the rest, then the rest.  0 turns it off.
/// Bitwise neutral: an expert's entries are computed alone whichever half they are in, and the combine adds the
/// top-k back in slot order.
/// HY4_FLASH_MOE_INDIRECT=0 launches the routed experts' gate/up and down over every group slot a window could fill; the
/// default launches exactly the groups the plan has, per arena chunk and per half, from a grid the host writes at
/// the cut.  Only the number of thread groups that find nothing to do changes, never a value.
bool moe_indirect() {
    static const bool on = [] {
        const char* e = std::getenv("HY4_FLASH_MOE_INDIRECT");
        return !(e != nullptr && *e != '\0' && std::atoi(e) == 0);
    }();
    return on;
}

/// HY4_FLASH_PREFILL_MOE_MM: run a PREFILL chunk's routed experts as a grouped GEMM on the matrix units
/// (hy4_flash_moe_mm.metal) instead of the per-entry GEMVs.  Prefill may sum in another order than decode and may round
/// the operands to fp16; decode is never affected - the switch is read only for T > kMaxWindow and only for
/// IQ2_XXS gate/up with a Q4_K down, the pair the GEMM kernels exist for.
///   0 / off  the GEMVs (the control)        f32    f32 operands, one running sum  (THE DEFAULT)
///   f16      f16 operands, one running sum  f32x2  f32 operands, each K step summed on its own
/// NOT the same name as HY4_FLASH_PREFILL_MOE, which is the MoE sub-batch size (forward.h moe_sub).
///
/// WHY f32 IS THE DEFAULT: f16 operands are allowed and are slightly faster over a whole prompt, but f32 keeps
/// the intermediate h orders of magnitude closer to a float64 reference, which is worth more here than that
/// margin.  f16 stays selectable for when the tolerance judge passes it.
enum class MoeMm { Off, F16, F32, F32x2 };
MoeMm moe_mm_mode() {
    static const MoeMm m = [] {
        // reject a typo here (hy4_flash_kernels.h's parser resolves it to the default), then take ITS answer so the
        // kernel list, this mode and the snapshot binding are always the same decision
        if (const char* e = std::getenv("HY4_FLASH_PREFILL_MOE_MM")) {
            const std::string v = e;
            if (!v.empty() && v != "0" && v != "off" && v != "gemv" && v != "f16" && v != "f32" && v != "f32x2") {
                std::fprintf(stderr, "strata_hy4_flash_metal: HY4_FLASH_PREFILL_MOE_MM=%s is not 0 / f16 / f32 / f32x2\n", v.c_str());
                std::exit(2);
            }
        }
        const std::string n = strata_hy4_flash_metal::prefill_moe_mm_name();
        if (n == "0") return MoeMm::Off;
        if (n == "f16") return MoeMm::F16;
        if (n == "f32x2") return MoeMm::F32x2;
        return MoeMm::F32;
    }();
    return m;
}
/// The tile each mode runs, and whether each K step gets its own sum (function constant 60 = 1 is one running
/// sum).  `use_mpp` is determined at runtime by probe_moe_mpp() (true on Apple M5+ with Metal 4 cooperative
/// tensors, false on M1-M4 Macs which run pure Metal 3 simdgroup_matrix hy4_flash_mm_* kernels).
strata::hy4_flash::MoeMmTile moe_mm_tile(MoeMm m, bool use_mpp) {
    strata::hy4_flash::MoeMmTile t;
    t.mpp = use_mpp;
    if (use_mpp) {
        t.sgm = 4;
        t.sgn = 1;
        t.tm = 64;
        t.tn = 64;
        if (m == MoeMm::F16) {
            t.half = true;
            t.tk = 64;
        } else {
            t.half = false;
            t.tk = 32;
        }
    } else {
        t.tk = 32;
        if (m == MoeMm::F16) {
            t.tm = 64;
            t.tn = 32;
            t.sgm = 4;
            t.sgn = 1;
            t.half = true;
        } else {
            t.tm = 64;
            t.tn = 64;
            t.sgm = 4;
            t.sgn = 2;
            t.half = false;
        }
    }
    return t;
}

/// HY4_FLASH_PRUNE=0 keeps every buffer barrier the encoders put in; the default drops the ones between dispatches that
/// share no buffer the GPU writes (prune_barriers).  Which dispatch may overlap which changes, never a value.
/// HY4_FLASH_NORM_SPLIT=0 runs every RMSNorm as one thread group a row; the default spreads a decode row's norm over
/// more cores along the same reduction tree (hy4_flash_norm.metal hy4_flash_rms_part / hy4_flash_rms_apply).  Same values.
bool norm_split() {
    static const bool on = [] {
        const char* e = std::getenv("HY4_FLASH_NORM_SPLIT");
        return !(e != nullptr && *e != '\0' && std::atoi(e) == 0);
    }();
    return on;
}

bool prune_on() {
    static const bool on = [] {
        const char* e = std::getenv("HY4_FLASH_PRUNE");
        return !(e != nullptr && *e != '\0' && std::atoi(e) == 0);
    }();
    return on;
}

int moe_split_min() {
    static const int t = [] {
        const char* e = std::getenv("HY4_FLASH_MOE_SPLIT");
        return e != nullptr && *e != '\0' ? std::atoi(e) : kMoeSplitDefault;
    }();
    return t;
}

constexpr float kEngramEps = 1.1920929e-07f;   // FLT_EPSILON: the Engram path's own, not the model's

/// THE THIRD GATE'S MUTATIONS, by the reference's own names.  Each one is a single wrong
/// decision that a correct implementation does not make, and gate 1 must catch every one of them; a mutation that
/// slips through means the gate measures nothing there.  The reference carries them as nine git branches of
/// llama.cpp; here they are one environment variable, because the alternative - nine builds of the engine - would
/// make "the binary that passed the gate" and "the binary that ships" different objects.
///
/// A mutated run SAYS SO, loudly, on stdout and in every report line: a silent mutation switch is a way to make a
/// failing engine look passing, which is the one thing the gates exist to prevent.
struct Mut {
    bool none = true;
    bool no_sinks = false;      ///< drop the attention sink (block 21)
    bool rope_theta = false;    ///< a sliding block rotates with the SPARSE theta (block 2)
    bool engram_delta2 = false; ///< the Engram injection, doubled (block 11)
    bool router_biased = false; ///< the routing weight from the BIASED probability (block 6)
    bool clamp7 = false;        ///< SwiGLU clamp 10 -> 7 (block 41)
    bool no_ape = false;        ///< the kpool compressor without its position-in-group embedding
    bool no_tail = false;       ///< the indexer selection without the forced tail
    bool pool_rope_last = false;///< a pooled key rotated to its group's LAST position
    bool swa_plus1 = false;     ///< the sliding window one position too wide
    std::string name;

    static Mut from_env() {
        Mut m;
        const char* e = std::getenv("HY4_FLASH_MUT");
        if (e == nullptr || *e == 0 || std::strcmp(e, "none") == 0) return m;
        m.name = e;
        m.none = false;
        if (m.name == "no_sinks") m.no_sinks = true;
        else if (m.name == "rope_theta") m.rope_theta = true;
        else if (m.name == "engram_delta2") m.engram_delta2 = true;
        else if (m.name == "router_biased") m.router_biased = true;
        else if (m.name == "clamp7") m.clamp7 = true;
        else if (m.name == "no_ape") m.no_ape = true;
        else if (m.name == "no_tail") m.no_tail = true;
        else if (m.name == "pool_rope_last") m.pool_rope_last = true;
        else if (m.name == "swa_plus1") m.swa_plus1 = true;
        else m.name = "?" + m.name;   // an unknown name is reported by `open`, not ignored
        return m;
    }
};

// mirrors the arg structs in msl/hy4_flash_*.metal
struct NormArgs {
    uint32_t n, x_stride, y_stride;
    float eps;
};
struct RopeArgs {
    uint32_t n_rot, n_head, head_dim, off, x_stride, y_stride;
    float theta_scale;
    uint32_t pos_stride;        // M-RoPE only; 0 on the text path
    uint32_t mlen1, mlen2;
};
struct GluArgs {
    uint32_t n, g_stride, u_stride, y_stride;
    float limit;
};
struct HcArgs {
    uint32_t n_embd, x_stride, mix_stride, cur_stride;
    float hc_eps, hc_mag;
};
struct HcNormArgs {
    uint32_t y_stride;
    float eps;
};
struct KvFinishArgs {
    uint32_t n, n_rot, row, kvn_stride;
    float eps, theta_scale;
    uint32_t pos_stride;        // M-RoPE only; 0 on the text path
    uint32_t mlen1, mlen2;
    uint32_t kv_ring;           // 0 = linear (cache bound at p0), >0 = ring at (p0 + t) % kv_ring
    uint32_t p0;                // sequence position of t=0 when kv_ring > 0
};
struct SwaCopyArgs {
    uint32_t row, kv_ring, p0, n_rows;
};
struct RouterArgs {
    uint32_t n_expert, topk, l_stride, id_stride, w_stride, n_tok;
    float w_scale, floor;
};
struct IdxWeightArgs {
    uint32_t n, x_stride, y_stride;
    float denom;
};
struct KpoolArgs {
    uint32_t dim, kpool, g0, n_group, iv_stride, ig_stride, ape_stride, out_stride, out16_stride, n_rot;
    float eps, theta_scale;
};
struct ScoreArgs {
    uint32_t dim, n_head, n_pool, n_tok, kpool, q_stride, pool_stride, w_stride, s_stride;
};
struct TopkArgs {
    uint32_t kpool, top_k, n_pool, n_tok, s_stride, sel_stride;
};
struct AttnArgs {
    uint32_t n_head, d_qk, d_v, kv_stride, q_stride, o_stride, sel_stride, sc_stride, window;
    float kq_scale;
    uint32_t kv_ring;
    int32_t kv_base;
};
struct ArgmaxArgs {
    uint32_t n, stride;
};
struct ElemArgs {
    uint32_t n, a_stride, b_stride, y_stride;
};
struct EngramRowArgs {
    uint32_t dim, columns, row_bytes, out_stride;
    float eps;
    uint32_t row_type;
};
struct EngramArgs {
    uint32_t n_embd, hc, x_stride, kv_stride;
    float sqrt_n, eps;
};

// Mirror structs for v2 MSL shaders (hy4_mpp_v2.metal, hy4_gpu_route_v2.metal, hy4_indexer_v2.metal).
struct Hy4V2MmPlanArgs {
    uint32_t n_ent, topk, n_expert, ms, n_blocks, gu_gx, dn_gx, n_latent, n_tok;
};
struct Hy4V2MoeMmArgs {
    uint64_t gate_off, up_off, down_off;
    uint64_t gate_stride, up_stride, down_stride;
    uint32_t gate_row, up_row, down_row;
    uint32_t n_latent, n_ff, n_tile;
    float limit;
    uint32_t max_rows;
};
struct Hy4V2VerifyRouteArgs {
    uint32_t n_expert, topk, n_tok, l_stride, id_stride, w_stride, gu_gx, dn_gx;
    float w_scale, floor_val;
};
struct Hy4V2VerifyMoeArgs {
    uint64_t gate_off, up_off, down_off;
    uint64_t gate_stride, up_stride, down_stride;
    uint32_t gate_row, up_row, down_row;
    uint32_t n_latent, n_ff, n_tok, topk;
    uint32_t off_ng, off_gexp, off_gstart, off_etok, off_ew, off_tokent;
    float limit;
};
struct Hy4V2PairArgs {
    uint32_t n_in, n_out, n_tok, gate_row, up_row, x_stride, y_stride;
    float limit;
};
struct Hy4V2TopkArgs {
    uint32_t kpool, top_k, n_pool, n_tok, s_stride, sel_stride, n_split, slot_cap;
};

// Mirror structs for v3 MSL shaders (hy4_mla_mpp_v3.metal, hy4_hcp_v3.metal).
struct Hy4V3MlaArgs {
    uint32_t n_head, d_qk, d_v, kv_stride, q_stride, o_stride, sel_stride;
    uint32_t mode, window, kv_ring;
    int32_t kv_base;
    uint32_t n_tok, n_split;
    float kq_scale;
};
struct Hy4V3HcPartArgs {
    uint32_t n_embd, x_stride, fn_row_bytes, nout, n_parts, part_elems;
};
struct Hy4V3HcReduceArgs {
    uint32_t n_embd, x_stride, cur_stride, outf_stride, outh_stride;
    uint32_t n_parts, has_post, flags;
    float eps, norm_eps, hc_eps, hc_mag;
};
struct Hy4V3RmsF16Args {
    uint32_t n, x_stride, outf_stride, outh_stride;
    float eps;
    uint32_t flags;
};
struct Hy4V3ElemF16Args {
    uint32_t n, a_stride, b_stride, outf_stride, outh_stride, flags;
    float limit;
};

// Mirror structs for v4 Metal Prefill Turbo shaders (hy4_pp_turbo_v4.metal).
struct Hy4V4QbHmArgs {
    uint32_t n_tok, t_pad, n_head, head_dim, n_rot;
    float theta_scale;
    uint32_t pos_stride, mlen1, mlen2;
};
struct Hy4V4PackKvArgs {
    uint32_t swa_total, s_pad, kv_stride;
};
struct Hy4V4DqTransKbArgs {
    uint32_t n_head, kv_lora, nope, row_bytes, head_bytes;
};
struct Hy4V4BatchedGemmArgs {
    int32_t M, N, K, ldc;
    uint64_t w_stride_h, y_stride_h;
};
struct Hy4V4UnabsSwaArgs {
    uint32_t n_tok, t_pad, n_head, swa_prev, swa_total, s_pad, window;
    float kq_scale;
};
struct Hy4V4QPackDsaArgs {
    uint32_t n_head, qk_dim, nope_dim, kv_lora, kv_w;
};
struct Hy4V4BucketPlanArgs {
    uint32_t n_ent, topk, n_expert, n_blocks, gu_gx, dn_gx, n_latent, n_ff, n_tok, tile_cap;
};
struct Hy4V4CombineArgs {
    uint32_t n_latent, topk, n_tok, flags;
};
struct Hy4V4HcPrePfArgs {
    uint32_t n_embd, x_stride, fn_row_bytes, n_tok, flags;
    float eps, norm_eps, hc_eps, hc_mag;
};
struct Hy4V4PostHcArgs {
    uint32_t n_embd, x_stride, y_stride;
    float eps;
};
struct Hy4V4MoeMatArgs {
    uint64_t w_off, w_stride;
    uint32_t row_bytes, K, N;
    float limit;
};

constexpr uint32_t kV3MlaMaxSplits = 8;
constexpr uint32_t kV3MlaWsStride = 514;
constexpr uint32_t kV3HcParts = 24;
constexpr uint32_t kV3HcPartStride = 9;

constexpr uint32_t kV2VpNg = 0;
constexpr uint32_t kV2VpIgu = 4;
constexpr uint32_t kV2VpIdn = 8;
constexpr uint32_t kV2VpGexp = 20;
constexpr uint32_t kV2VpGstart = 148;
constexpr uint32_t kV2VpEtok = 280;
constexpr uint32_t kV2VpEw = 408;
constexpr uint32_t kV2VpTokent = 536;
constexpr uint32_t kV2VpInts = 920;

// Patch tags for single-CB WindowGraphCache in-place patching (< 2 us CPU/step).
enum : uint32_t {
    kPatchSwaP0 = 1u,
    kPatchKpoolG0 = 2u,
    kPatchIdxNpool = 3u,
    kPatchIdxScoreGridX = 4u,
    kPatchSparseKvBase = 100u,    // + block_id (0..63)
    kPatchIdxIvBase = 200u,       // + idx_slot (0..31)
    kPatchIdxIgBase = 300u,       // + idx_slot (0..31)
};

bool env_flag_default(const char* name, bool def) {
    const char* e = std::getenv(name);
    if (e == nullptr || *e == '\0') return def;
    return std::atoi(e) != 0;
}

/// the reference's theta_scale: powf(base, -2 / n_rot) in f32 (hy4_flash_rope.metal's note).
float theta_scale_of(float base, int n_rot) { return std::pow(base, -2.0f / (float) n_rot); }

}  // namespace

// ---- the implementation --------------------------------------------------------------------------------------------
struct Forward::Impl {
    // one request's pictures (set_image_prompt); empty for every text request, which is what
    // keeps the text path on the kernels it has always used
    const std::vector<Forward::ImageSpanRows>* img = nullptr;
    const int32_t* img_axes = nullptr;
    int64_t img_axes_len = 0;
    int32_t img_delta = 0, img_mlen1 = 0, img_mlen2 = 0;
    // Active whenever a request carries image rows, 3D M-RoPE axes, OR a persisted post-image mrope_delta
    // (C3: text-only follow-up turns reusing an image KV prefix keep img_delta != 0 for exact RoPE alignment).
    bool images() const {
        return (img != nullptr && !img->empty()) || (img_axes != nullptr && img_axes_len > 0) || img_delta != 0;
    }
    /// Floats between the M-RoPE planes, read off the buffer rather than from `tcap`: with two
    /// scratch sets the decode set is allocated at kMaxWindow while tcap keeps the prefill chunk,
    /// so striding by tcap would address past the end of the decode set's buffer.
    uint32_t rope_plane() const { return (uint32_t) (rope_pos.bytes / (4 * 3)); }
    Model* m = nullptr;
    mtl::Context* cx = nullptr;
    int lib = -1;
    std::string pack;
    EngramSupply eng;
    bool eng_ready = false;
    Timing tm;
    int n_tok = 0, p0 = 0;              // the window being run
    std::vector<int32_t> routed, predicted;
    std::vector<float> all_logits;      // [ordinal][T][n_experts], filled at each cut for the dump
    std::vector<int32_t> pools_done;    // per sparse block: pooled keys already in its cache
    std::vector<float> score_dump;      // the indexer score, trimmed to each query's own extent, for the dump
    Mut mut;
    mtl::Buffer mut_sinks, mut_zero;    // -inf sinks and a zeroed ape, for two of the mutations

    // geometry shorthands
    int32_t n_embd = 0, hc = 0, hcw = 0, vocab = 0, kv_lora = 0, rope_dim = 0, kv_w = 0, qk = 0, v_mla = 0;
    int32_t topk = 0, n_experts = 0, latent = 0, expert_ff = 0, ctx = 0, max_heads = 0;
    int32_t idx_dim = 0, idx_heads = 0, idx_kpool = 0, idx_topk = 0;
    float eps = 0;

    // pipelines
    mtl::Pipeline p_rope_mrope, p_kv_finish_mrope, p_swa_load, p_swa_store;
    mtl::Pipeline p_rms_w, p_rms_nw, p_rope, p_glu, p_hc_mix, p_hc_mix_norm, p_kv_finish, p_hc_head, p_hc_post, p_router, p_idx_w, p_idx_kpool,
        p_idx_score, p_idx_score_pf, p_idx_topk, p_argmax, p_copy, p_store_half, p_add_row, p_add,
        p_gate_mul, p_eng_rows, p_eng_gate, p_eng_delta;
    // v2 pipelines (hy4_mpp_v2.metal, hy4_gpu_route_v2.metal, hy4_indexer_v2.metal)
    mtl::Pipeline p_v2_act_f16, p_v2_kpool_dense, p_v2_idx_score_t, p_v2_idx_score_pf;
    mtl::Pipeline p_v2_idx_topk_part, p_v2_idx_topk_merge;
    mtl::Pipeline p_v2_mm_clear, p_v2_mm_hist, p_v2_mm_scan6, p_v2_mm_place, p_v2_mm_gather_f16, p_v2_mm_combine;
    mtl::Pipeline p_v2_verify_route_plan, p_v2_moe_combine;
    // v3 pipelines (hy4_mla_mpp_v3.metal, hy4_hcp_v3.metal)
    mtl::Pipeline p_v3_mla_mpp, p_v3_mla_mpp_tsh, p_v3_mla_simd, p_v3_mla_simd_tsh, p_v3_mla_reduce;
    mtl::Pipeline p_v3_hc_reduce, p_v3_rms_f16, p_v3_gate_mul_f16, p_v3_swiglu_f16;
    std::map<int, mtl::Pipeline> v3_hc_part_;
    // v4 Metal Prefill Turbo pipelines (hy4_pp_turbo_v4.metal)
    mtl::Pipeline p_v4_qb_hm, p_v4_qb_hm_mrope, p_v4_pack_kv, p_v4_bgemm_m3;
    mtl::Pipeline p_v4_bgemm_mpp_64, p_v4_bgemm_mpp_128, p_v4_unabs_swa_mpp, p_v4_unabs_swa_m3;
    mtl::Pipeline p_v4_q_pack_dsa, p_v4_dsa_mpp_f16, p_v4_idx_score_pf_mpp;
    mtl::Pipeline p_v4_mm_scan_bucket, p_v4_moe_swiglu_f16, p_v4_mm_combine_f16, p_v4_post_norm_hc_post;
    std::map<int, mtl::Pipeline> v4_dq_tkb_, v4_dq_f16_, v4_hc_pre_pf_;
    std::map<std::pair<int, int>, mtl::Pipeline> v4_moe_mm_;     // (format, TM=64|32|16)
    std::map<std::pair<int, int>, mtl::Pipeline> v4_moe_upglu_;  // (format, TM=64|32|16) fused Up+SwiGLU -> HS
    bool v4_use_unabs_swa = true;
    bool v4_use_dsa_mpp = true;
    bool v4_use_moe_bucket = true;
    bool v4_use_idx_mpp = true;
    bool v4_use_hc_pf = true;
    bool v4_use_post_hc = true;
    uint32_t v4_tile_cap = 0;
    bool v3_use_mla = true;
    bool v3_use_hcp = true;
    bool v3_head_f16 = true;
    uint32_t cur_mla_bucket = 0;
    mtl::Buffer v3_mla_ws, v3_hc_part;
    struct V2MoePfPipes {
        v2::MoeV2KernelChoice choice;
        mtl::Pipeline p_gu, p_gate, p_up_glu, p_dn;
    };
    std::map<std::array<int, 3>, V2MoePfPipes> v2_moe_pf_;
    struct V2MoeDecPipes {
        mtl::Pipeline p_gu, p_dn;
    };
    std::map<std::array<int, 3>, V2MoeDecPipes> v2_moe_dec_;
    std::map<std::array<int, 3>, mtl::Pipeline> v2_pair_;   // (fg, fu, ntok) -> hy4_v2_gemv16_pair
    AttnPipes attn_range, attn_sel;   // attn.h: the score row, the softmax, PV
    mtl::Pipeline attn_pf_range, attn_pf_sel;   // prefill MLA attention (v2 hy4_v2_mla_pf_f16 or v1 pf5_s32)
    bool pf_mma_ok = false, pf_mma_idx_ok = false, pf_mla_v2 = false;
    bool v2_dense_all = false;
    bool v2_use_gpu_route = false;
    bool v2_use_dense_idx = true;
    bool v2_use_moe16 = false;
    bool v2_use_wcache = false;
    bool v2_all_dec_moe = false;
    uint32_t idxc_cols = 2;   // 2 ([iv|ig]) when dense_pooled is active; 3 if mut.pool_rope_last
    size_t n_pool_max_ = 1;
    v2::AppleArchProfile arch;
    mutable v2::V2DispatchStats v2_stats;
    v2::WindowGraphCache wcache;
    std::map<v2::WindowCacheKey, std::array<uint64_t, 5>> wcache_counts;
    V2DenseScratch v2_dense;
    std::map<std::array<uint64_t, 4>, DenseGemvF32> gemv_;
    std::map<std::array<uint64_t, 7>, DenseGemvF32> gemvh_;   // per-head weights, one dispatch for all heads
    std::map<std::array<int, 3>, MoeF32> moe_;

    // Opt-in ExpertMask + ExpertStats (default OFF -> 0-ULP stock path, 0 overhead)
    ExpertMask exp_mask;
    mtl::Buffer masked_bias;
    ExpertStats exp_stats;
    bool exp_stats_on = false;
    mtl::Buffer stats_ids, stats_rw;

    // state
    mtl::Buffer kv, idxc, dense_pooled; // MLA latent cache, indexer iv|ig cache, contiguous dense pooled cache
    uint64_t kv_total = 0;              // total halves across all 42 layers
    uint32_t swa_ring = 0;              // sliding ring length (0 when ctx <= ring)
    struct SwaJournal {
        int p0 = 0;
        int count = 0;
        std::vector<uint16_t> rows;     // [count][n_swa_blocks][kv_w]
    } swa_journal;
    // scratch, one window wide
    mtl::Buffer swa_stage;              // prefill contiguous staging for sliding layers: (window + Tm) * kv_w halves
    mtl::Buffer hcA, hcB, hc_eng, hc_mid, flat, mixes_a, mixes_f, pre_a, post_a, pre_f, post_f, cur;
    mtl::Buffer anorm, fnorm, fout;   // attn_norm / ffn_norm / ffn_out: three nodes gate 1's neighbours look at
    mtl::Buffer anorm_h, fnorm_h, rdown_h, v2_act_h, v2_w_h;   // v2 FP16 activation / weight staging
    mtl::Buffer q_resid, qb, Q, qpe, kpe, attn_o, kqv, gproj, gated, attn_y, attn_out, kvp, kvn, sc, pos_b, rope_pos;
    mtl::Buffer ik, iv, ig, iq, iwraw, iw, pool32, score, sel, nsel;
    mtl::Buffer v2_topk_cand, v2_topk_ccnt;
    mtl::Buffer mlogits, ids, rw, pred, pred2, rdown, xp, hbuf, hp, ye, mlat, upo, shg, shu, sha, sho, ffn_sum;
    mtl::Buffer dg, du, da;
    // v2 GPU-routed MoE prefill + decode scratch
    mtl::Buffer v2_bcnt, v2_boff, v2_eoff, v2_tiles, v2_meta, v2_srt_tok, v2_srt_w, v2_pos;
    mtl::Buffer v2_XS, v2_HS, v2_YE, v2_G_tmp;
    mtl::Buffer v2_vplan, v2_dec_hh, v2_const_buf;
    uint32_t v2_max_rows = 0, v2_n_blocks = 0;
    std::vector<const void*> v2_ro_keys;
    // Optional PatchSite recorder active while building a WindowGraphCache entry.
    std::vector<v2::PatchSite>* patch_rec = nullptr;
    uint32_t cur_idx_nsplit = 32;
    uint64_t wcache_gemv16_per_win = 0;
    mtl::Buffer plan, logits_b, argmax_b, badflag;
    uint32_t bad_reported = 0;        // how much of badflag the caller has already been told about
    std::string nonfinite_check();    // "" or the `nonfinite` sentinel for what this window added
    static constexpr int kEngramSlots = 4;
    mtl::Buffer eng_rows[kEngramSlots], eng_valid[kEngramSlots], eng_any[kEngramSlots];
    mtl::Buffer eng_r, eng_kv, eng_dot, eng_gate, eng_delta;
    bool use_mpp = false;
    bool in_full_window = false;
    uint64_t moe_mpp_hits = 0, moe_sg_hits = 0;
    uint64_t decode_windows = 0, decode_cbs = 0, eng_slot_hits = 0, moe_cuts = 0;
    uint64_t pf_pr_seen = 0, pf_pr_dropped = 0;
    MoeSlots slots;
    // prefill: its own plan and buffer, so a decode window keeps the tighter g_max = T * topk and its MoE
    // dispatches launch only as many group thread groups as that plan needs.
    mtl::Buffer pplan;
    MoeSlots pslots;
    Prefill pf;
    int tcap = Forward::kMaxWindow;   ///< positions the scratch is allocated for
    int asub = Forward::kMaxWindow;   ///< positions per attention dispatch (the score scratch)
    int msub = Forward::kMaxWindow;   ///< positions per MoE plan (the entry-indexed scratch)
    int hsub = Forward::kMaxWindow;   ///< positions per head dispatch (the logits buffer)
    std::vector<float> last_log;      ///< the last position the head ran for
    std::vector<float> last_hid;      ///< [n_embd] result_norm of the last position (for DFly2.1)
    int32_t last_tok = -1;
    // DFly2.1 target sparse selection capture for the 5 shared layers [25, 29, 33, 37, 41]
    bool dfly_cap_on = false;
    int dfly_layers[5] = {25, 29, 33, 37, 41};
    mtl::Buffer dfly_sel, dfly_nsel;
    int dfly_last_slot = 0;
    int32_t snap_used = 0;            ///< positions the caches hold: set by prompt/window, saved and restored
    void snap_fill(SnapBinding& b) const;   ///< the geometry half of a snapshot's binding (prefill_snap.h)
    void snap_regions(std::vector<SnapSlice>& v);   ///< the state a decode continuation reads

    MoeSlots& plan_of(int T) { return T > Forward::kMaxWindow ? pslots : slots; }
    const mtl::Buffer& plan_buf(int T) const { return T > Forward::kMaxWindow ? pplan : plan; }

    /// One block's weights and shape, resolved once.
    struct BW {
        int id = 0, heads = 0, ordinal = -1, engram_table = -1, idx_slot = -1;
        bool sliding = false, has_indexer = false, dense_ffn = false;
        float base = 0, tscale = 0, clamp = 0;
        uint32_t kv_ring = 0;               // 0 = full ctx, >0 = sliding ring length
        uint64_t kv_off = 0, idx_off = 0;   // in halves
        const gguf::Tensor* t[64] = {nullptr};
    };
    // the slots of BW::t
    enum {
        W_HCA_FN, W_HCA_SCALE, W_HCA_BASE, W_ATTN_NORM, W_Q_A, W_Q_A_NORM, W_Q_B, W_KV_A, W_KV_A_NORM, W_K_B, W_V_B,
        W_SINKS, W_AGATE, W_AOUT, W_POST_ATTN, W_HCF_FN, W_HCF_SCALE, W_HCF_BASE, W_FFN_NORM, W_POST_FFW, W_FGATE,
        W_FUP, W_FDOWN, W_GATE_INP, W_PROBS_B, W_RDOWN, W_RUP, W_SH_G, W_SH_U, W_SH_D, W_IQ_B, W_IK, W_IK_NORM,
        W_IPROJ, W_ICV, W_ICG, W_IAPE, W_ICNORM, W_E_LOOK, W_E_KV, W_E_KVB, W_E_GATE, W_E_HCS, W_E_GAMMA, W_COUNT
    };
    std::vector<BW> blk;
    // the head
    const gguf::Tensor* h_fn = nullptr;
    const gguf::Tensor* h_scale = nullptr;
    const gguf::Tensor* h_base = nullptr;
    const gguf::Tensor* h_norm = nullptr;
    const gguf::Tensor* h_out = nullptr;
    mtl::Buffer h_mixes, h_cur, h_rnorm;

    // the cut bookkeeping of the window being run.  cut_wait[s] is where the GPU waits for the host's turn s
    // (mtl::Context::run_graph_seg with waits): after the router's signal it runs the work that does not depend on
    // the routing - the shared expert and the latent down-projection - while the host is at the cut.
    std::vector<int> cut_block;
    std::vector<int> cut_wait;
    // what cut s is: 0 a router cut (at_layer whole), 1 a router cut whose layer runs its experts in two halves
    // (begin_layer: no wait), 2 that layer's second cut (finish_layer: the wait, then the read-ahead)
    std::vector<int8_t> cut_role;
    // prune_barriers: the buffers no decode dispatch writes (the weights, the arena, the host-written plans)
    std::vector<const void*> ro_keys;
    uint64_t pr_seen = 0, pr_dropped = 0;
    void prune_barriers(std::vector<mtl::Dispatch>& ds, const std::vector<int>& cuts, const std::vector<int>& waits);
    mtl::Pipeline p_rms_part, p_rms_apply_w, p_rms_apply_nw;
    mtl::Buffer rms_part;   // hy4_flash_rms_part's partials: kMaxWindow rows x 8
    mtl::Buffer plan_b;   // the late half's plan (MoeSlots::split_plans), decode windows only
    // moe_indirect: the thread-group grids of the decode MoE dispatches, [half][chunk][gate/up, down] x 3 uint32,
    // written by at_cut for the layer it is about to release.  gx: each kind's grid width (encode time), PER
    // ORDINAL - the width is n_out / the tile's rows a threadgroup, and the down's tile follows its format
    // (hy4_flash_kernels.h moe_down_tile: Q4_K 32 rows, Q6_K 16), which a checkpoint can mix across layers.  One width
    // for every layer would launch half the Q6_K rows.
    mtl::Buffer moe_ind;
    std::vector<std::array<uint32_t, 2>> moe_gx;
    /// The prefill grouped GEMM (moe_mm_mode): one MoeMmF32 per (gate/up, down) type pair, the tile lists of the
    /// layer the host is about to release - one per (sub-batch, arena chunk), `mm_cap` tiles each - and their
    /// indirect grids, written by at_cut like moe_ind.  mm_gx is PER ORDINAL for the reason moe_gx is: the grid
    /// width is n_out / the tile's TN, and only the layers whose types the GEMM covers write it.
    std::map<std::pair<int, int>, MoeMmF32> moemm_;
    mtl::Buffer mm_tiles, mm_ind;
    bool mm_all = false;      ///< EVERY routed layer is one the GEMM covers (so no layer needs xprep)
    uint32_t mm_cap = 0;      ///< tiles one (sub-batch, chunk) list has room for
    uint32_t mm_slots = 0;    ///< (sub-batch, chunk) pairs the buffers hold
    std::vector<std::array<uint32_t, 2>> mm_gx;

    // ExpertStream packs (chunk_idx << 26) | page_in_chunk, supporting up to 64 arena chunks (stream.cpp:660,685).
    static constexpr uint32_t kMaxArenaChunks = 64;
    static constexpr uint32_t kArenaChunkShift = 26;
    static constexpr uint32_t kArenaPageMask = (1u << kArenaChunkShift) - 1u;

    /// Does ordinal `o` run the GEMM for a window of T?  The encoder and at_cut must agree, so both ask here.
    bool mm_active(int o, int T, uint32_t nch) const {
        if (moe_mm_mode() == MoeMm::Off || T <= Forward::kMaxWindow || mm_tiles.ptr == nullptr) return false;
        if (nch > kMaxArenaChunks || (size_t) o >= m->experts.size()) return false;
        const ExpertSlices& es = m->experts[(size_t) o];
        return es.type[kGate] == es.type[kUp] && MoeMmF32::supports(es.type[kGate], es.type[kDown]);
    }
    const MoeMmF32& moe_mm(int gu_type, int d_type) {
        const std::pair<int, int> k{gu_type, d_type};
        auto it = moemm_.find(k);
        if (it == moemm_.end()) {
            const MoeMm md = moe_mm_mode();
            const strata::hy4_flash::MoeMmTile t = moe_mm_tile(md, use_mpp);
            // one running sum unless the mode asks for a sum per K step
            mtl::Constants c;
            if (md != MoeMm::F32x2) c.i(60, 1);
            it = moemm_.emplace(k, MoeMmF32(*cx, lib, (uint32_t) latent, (uint32_t) expert_ff, t, t, c, gu_type,
                                            d_type))
                     .first;
        }
        return it->second;
    }
    std::vector<int32_t> plan_a_host, plan_b_host;
    const Inject* inj = nullptr;
    // --prefill-consistency's routing controls (Forward::set_prompt_routing): while a prompt chunk runs, its routed
    // ids are copied to pr_record ([ordinal][pr_n][top_k]) and, if pr_force is set, REPLACED by pr_force's (the
    // same layout) the way --force-topk does it for one block.  Both null on every other run.
    std::vector<int32_t>* pr_record = nullptr;
    const int32_t* pr_force = nullptr;
    int pr_n = 0;
    bool pr_in_chunk = false;
    std::string cut_err;

    const DenseGemvF32& gv(int type, uint32_t n_in, uint32_t n_out, bool allow_v2_f16 = false) {
        const bool f16 = allow_v2_f16 || v2_dense_all;
        const std::array<uint64_t, 4> k{(uint64_t) type, n_in, n_out, f16 ? 1ull : 0ull};
        auto it = gemv_.find(k);
        if (it == gemv_.end())
            it = gemv_.emplace(k, DenseGemvF32(*cx, lib, type, n_in, n_out, (uint32_t) hy4q::row_bytes(type, (int) n_in),
                                               GemvHeads{}, /*allow_mm=*/true, &v2_dense, f16))
                     .first;
        return it->second;
    }
    /// One head's shape of a per-head weight, for DenseGemvF32::append_heads.
    const DenseGemvF32& gvh(int type, uint32_t n_in, uint32_t n_out, GemvHeads h, bool allow_v2_f16 = true) {
        const bool f16 = allow_v2_f16 || v2_dense_all;
        const std::array<uint64_t, 7> k{(uint64_t) type, n_in, n_out, h.w, h.x, h.y, f16 ? 1ull : 0ull};
        auto it = gemvh_.find(k);
        if (it == gemvh_.end())
            it = gemvh_
                     .emplace(k, DenseGemvF32(*cx, lib, type, n_in, n_out,
                                              (uint32_t) hy4q::row_bytes(type, (int) n_in), h, /*allow_mm=*/true,
                                              &v2_dense, f16))
                     .first;
        return it->second;
    }
    const DenseGemvF32& gv(const gguf::Tensor* t, bool allow_v2_f16 = false) {
        const uint32_t n_in = (uint32_t) t->shape[0];
        uint64_t rows = 1;
        for (size_t i = 1; i < t->shape.size(); ++i) rows *= t->shape[i];
        return gv(t->type, n_in, (uint32_t) rows, allow_v2_f16);
    }
    const DenseGemvF32& gv_big(const gguf::Tensor* t) { return gv(t, true); }
    const V2MoePfPipes& v2_moe_pf(int fg, int fu, int fd) {
        const std::array<int, 3> k{fg, fu, fd};
        auto it = v2_moe_pf_.find(k);
        if (it == v2_moe_pf_.end()) {
            V2MoePfPipes mp;
            mp.choice = v2::select_moe_v2_kernels(arch, fg, fu, fd, /*prefer_low_tg=*/false);
            if (!mp.choice.is_split) {
                mp.p_gu = cx->pipeline(lib, mp.choice.gu_fn);
            } else {
                mp.p_gate = cx->pipeline(lib, mp.choice.gate_fn);
                mp.p_up_glu = cx->pipeline(lib, mp.choice.up_glu_fn);
            }
            mp.p_dn = cx->pipeline(lib, mp.choice.down_fn);
            it = v2_moe_pf_.emplace(k, std::move(mp)).first;
        }
        return it->second;
    }
    static bool v2_moe16_pair_ok(int fg, int fu) {
        if (fg == fu) return strata_hy4_flash_metal::dense_mm_supports(fg) && fg != hy4q::F32 && fg != hy4q::F16;
        auto peq = [&](int a, int b) { return (fg == a && fu == b) || (fg == b && fu == a); };
        return peq(hy4q::IQ2_XXS, hy4q::IQ2_S) || peq(hy4q::Q2_K, hy4q::Q3_K) || peq(hy4q::Q3_K, hy4q::Q4_K) ||
               peq(hy4q::IQ2_XXS, hy4q::Q2_K) || peq(hy4q::IQ2_S, hy4q::Q2_K) || peq(hy4q::IQ2_S, hy4q::Q3_K) ||
               peq(hy4q::Q2_K, hy4q::Q4_K);
    }
    const V2MoeDecPipes& v2_moe_dec(int fg, int fu, int fd) {
        const std::array<int, 3> k{fg, fu, fd};
        auto it = v2_moe_dec_.find(k);
        if (it == v2_moe_dec_.end()) {
            V2MoeDecPipes md;
            md.p_gu = cx->pipeline(lib, "hy4_v2_moe_gu16_" + std::to_string(fg) + "_" + std::to_string(fu) + "_8_4");
            md.p_dn = cx->pipeline(lib, "hy4_v2_moe_down16_m4_" + std::to_string(fd) + "_8_4");
            it = v2_moe_dec_.emplace(k, std::move(md)).first;
        }
        return it->second;
    }
    static bool v2_pair_supports(int fg, int fu) {
        return fg == fu && (fg == hy4q::Q8_0 || fg == hy4q::BF16 || fg == hy4q::Q4_K || fg == hy4q::Q6_K);
    }
    const mtl::Pipeline& v2_pair_pipe(int fg, int fu, int ntok) {
        const std::array<int, 3> k{fg, fu, ntok};
        auto it = v2_pair_.find(k);
        if (it == v2_pair_.end()) {
            const std::string fn = "hy4_v2_gemv16_pair_" + std::to_string(fg) + "_" + std::to_string(fu);
            it = v2_pair_.emplace(k, cx->pipeline(lib, fn, mtl::Constants().i(0, ntok))).first;
        }
        return it->second;
    }
    void act_f16(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& src, const mtl::Buffer& dst, uint32_t n) const {
        mtl::Dispatch d;
        d.p = &p_v2_act_f16;
        d.args = {mtl::Arg::B(src), mtl::Arg::B(dst), mtl::Arg::V(n)};
        d.grid[0] = (((n >> 2) + (n & 3u)) + 255u) / 256u;
        d.tg[0] = 256;
        mtl::require_fit(d, "hy4_v2_act_f16");
        ds.push_back(d);
    }
    mtl::Arg bias_arg(const BW& b) const {
        if (exp_mask.active() && masked_bias.handle != nullptr && b.ordinal >= 0)
            return mtl::Arg::B(masked_bias, 4ull * (size_t) b.ordinal * (size_t) n_experts);
        return mtl::Arg::B(m->dense, b.t[W_PROBS_B]->offset);
    }
    void build_v2_const_buf() {
        const int n_ord = (int) m->experts.size();
        if (n_ord <= 0) return;
        v2_const_buf = cx->alloc((size_t) Forward::kMaxWindow * (size_t) n_ord * 512ull);
        uint8_t* base = (uint8_t*) v2_const_buf.ptr;
        for (int t = 1; t <= Forward::kMaxWindow; ++t) {
            for (int o = 0; o < n_ord; ++o) {
                const ExpertSlices& es = m->experts[(size_t) o];
                const int bid = es.block_id;
                const float cl = (bid >= 0 && (size_t) bid < blk.size()) ? blk[(size_t) bid].clamp : m->geo.swiglu_clamp;
                const size_t slot_off = ((size_t) (t - 1) * (size_t) n_ord + (size_t) o) * 512ull;
                Hy4V2VerifyMoeArgs va{};
                va.gate_off = 0;
                va.up_off = 0;
                va.down_off = 0;
                va.gate_stride = es.stride[kGate];
                va.up_stride = es.stride[kUp];
                va.down_stride = es.stride[kDown];
                va.gate_row = (uint32_t) hy4q::row_bytes(es.type[kGate], latent);
                va.up_row = (uint32_t) hy4q::row_bytes(es.type[kUp], latent);
                va.down_row = (uint32_t) hy4q::row_bytes(es.type[kDown], expert_ff);
                va.n_latent = (uint32_t) latent;
                va.n_ff = (uint32_t) expert_ff;
                va.n_tok = (uint32_t) t;
                va.topk = (uint32_t) topk;
                va.off_ng = kV2VpNg;
                va.off_gexp = kV2VpGexp;
                va.off_gstart = kV2VpGstart;
                va.off_etok = kV2VpEtok;
                va.off_ew = kV2VpEw;
                va.off_tokent = kV2VpTokent;
                va.limit = cl;
                std::memcpy(base + slot_off, &va, sizeof(va));

                MoeArgs ca{};
                ca.n_latent = (uint32_t) latent;
                ca.n_ff = (uint32_t) expert_ff;
                ca.n_tok = (uint32_t) t;
                ca.topk = (uint32_t) topk;
                ca.off_tokent = kV2VpTokent;
                std::memcpy(base + slot_off + 256ull, &ca, sizeof(ca));
            }
        }
    }
    size_t v2_const_va_off(int T, int ordinal) const {
        return ((size_t) (T - 1) * m->experts.size() + (size_t) ordinal) * 512ull;
    }
    size_t v2_const_comb_off(int T, int ordinal) const {
        return v2_const_va_off(T, ordinal) + 256ull;
    }
    void refresh_v2_ro_keys() {
        v2_ro_keys.clear();
        auto key = [](const mtl::Buffer* b) -> const void* {
            return b->chunks ? (const void*) b->chunks.get() : b->handle;
        };
        for (const mtl::Buffer* b : {&m->dense, &v2_const_buf, &pos_b, &rope_pos, &masked_bias, &mut_sinks, &mut_zero,
                                     &eng_rows[0], &eng_rows[1], &eng_rows[2], &eng_rows[3],
                                     &eng_valid[0], &eng_valid[1], &eng_valid[2], &eng_valid[3],
                                     &eng_any[0], &eng_any[1], &eng_any[2], &eng_any[3]}) {
            if (b != nullptr && b->handle != nullptr) v2_ro_keys.push_back(key(b));
        }
        if (m->resident_uma && m->uma_arena.active()) v2_ro_keys.push_back(key(&m->uma_arena.weights()));
        for (int c = 0; c < m->stream.n_chunks(); ++c) v2_ro_keys.push_back(key(&m->stream.chunk(c)));
    }
    const MoeF32& moe(int gate_type, int up_type, int d_type) {
        const std::array<int, 3> k{gate_type, up_type, d_type};
        auto it = moe_.find(k);
        if (it == moe_.end())
            it = moe_.emplace(k, MoeF32(*cx, lib, gate_type, up_type, d_type, (uint32_t) latent, (uint32_t) expert_ff))
                     .first;
        return it->second;
    }

    // ---- dispatch helpers (one place each, so a stride mistake shows up in every user at once)
    void rms(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, size_t x_off, uint32_t x_stride,
             const gguf::Tensor* w, const mtl::Buffer& y, size_t y_off, uint32_t y_stride, uint32_t n, int rows,
             float e) {
        NormArgs a{n, x_stride, y_stride, e};
        if (norm_split() && rows <= Forward::kMaxWindow && n >= 2048 && rms_part.ptr != nullptr) {
            // hy4_flash_norm.metal: the same tree over HY4_FLASH_TG_SG thread groups, then the scale over n / 256 of them
            mtl::Dispatch p;
            p.p = &p_rms_part;
            p.args = {mtl::Arg::B(x, x_off), mtl::Arg::B(rms_part), mtl::Arg::V(a)};
            p.grid[0] = 8;
            p.grid[1] = (uint32_t) rows;
            p.tg[0] = 32;
            mtl::require_fit(p, "hy4_flash_rms_part");
            ds.push_back(p);
            mtl::Dispatch q;
            q.p = w != nullptr ? &p_rms_apply_w : &p_rms_apply_nw;
            q.args = {mtl::Arg::B(x, x_off), w != nullptr ? mtl::Arg::B(m->dense, w->offset) : mtl::Arg::B(x, x_off),
                      mtl::Arg::B(y, y_off), mtl::Arg::V(a), mtl::Arg::B(rms_part)};
            q.grid[0] = (n + 255) / 256;
            q.grid[1] = (uint32_t) rows;
            q.tg[0] = 256;
            mtl::require_fit(q, "hy4_flash_rms_apply");
            ds.push_back(q);
            return;
        }
        mtl::Dispatch d;
        d.p = w != nullptr ? &p_rms_w : &p_rms_nw;
        d.args = {mtl::Arg::B(x, x_off), w != nullptr ? mtl::Arg::B(m->dense, w->offset) : mtl::Arg::B(x, x_off),
                  mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
        d.grid[0] = (uint32_t) rows;
        d.tg[0] = 256;
        mtl::require_fit(d, "hy4_flash_rmsnorm");
        ds.push_back(d);
    }
    void rope(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, uint32_t n_head, uint32_t head_dim, uint32_t off,
              uint32_t stride, float tscale, int rows) {
        mtl::Dispatch d;
        const bool mr = images();
        d.p = mr ? &p_rope_mrope : &p_rope;
        RopeArgs a{(uint32_t) rope_dim, n_head, head_dim, off, stride, stride, tscale,
                   mr ? rope_plane() : 0u, mr ? (uint32_t) img_mlen1 : 0u, mr ? (uint32_t) img_mlen2 : 0u};
        d.args = {mtl::Arg::B(x), mtl::Arg::B(x), mtl::Arg::B(mr ? rope_pos : pos_b), mtl::Arg::V(a)};
        // Fix 32x grid overlaunch: tg[0] = 32 handles 32 rotated pairs per TG (n_rot = 64 -> 1 TG, not 32!).
        d.grid[0] = (((uint32_t) rope_dim / 2u) + 31u) / 32u;
        d.grid[1] = n_head;
        d.grid[2] = (uint32_t) rows;
        d.tg[0] = 32;
        mtl::require_fit(d, "hy4_flash_rope_norm");
        ds.push_back(d);
    }
    void elem(std::vector<mtl::Dispatch>& ds, const mtl::Pipeline& p, std::vector<mtl::Arg> args, uint32_t n,
              int rows, const char* where) {
        mtl::Dispatch d;
        d.p = &p;
        d.args = std::move(args);
        d.tg[0] = 256;
        d.grid[0] = (n + 255) / 256;
        d.grid[1] = (uint32_t) rows;
        mtl::require_fit(d, where);
        ds.push_back(d);
    }
    void glu(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& g, const mtl::Buffer& u, const mtl::Buffer& y,
             uint32_t n, int rows, float limit) {
        GluArgs a{n, n, n, n, limit};
        elem(ds, p_glu, {mtl::Arg::B(g), mtl::Arg::B(u), mtl::Arg::B(y), mtl::Arg::V(a)}, n, rows,
             "hy4_flash_swiglu_clamp");
    }
    static bool v3_hc_supports(int type) {
        switch (type) {
            case hy4q::F32: case hy4q::F16: case hy4q::BF16: case hy4q::Q8_0:
            case hy4q::Q4_K: case hy4q::Q6_K: case hy4q::Q3_K: case hy4q::Q2_K:
            case hy4q::Q5_K: case hy4q::IQ4_NL: case hy4q::IQ4_XS:
                return true;
            default:
                return false;
        }
    }
    const mtl::Pipeline& v3_hc_part_pipe(int type) {
        auto it = v3_hc_part_.find(type);
        if (it == v3_hc_part_.end())
            it = v3_hc_part_.emplace(type, cx->pipeline(lib, "hy4_v3_hc_mix_part_" + std::to_string(type))).first;
        return it->second;
    }
    static bool v4_moe_supports(int type) {
        switch (type) {
            case hy4q::IQ2_XXS: case hy4q::IQ2_XS: case hy4q::IQ2_S:
            case hy4q::IQ3_XXS: case hy4q::IQ3_S:  case hy4q::Q1_0:
            case hy4q::Q2_K:    case hy4q::Q3_K:   case hy4q::Q4_K:
            case hy4q::Q5_K:    case hy4q::Q6_K:   case hy4q::Q8_0:
            case hy4q::IQ4_NL:  case hy4q::IQ4_XS: case hy4q::BF16:
                return true;
            default:
                return false;
        }
    }
    const mtl::Pipeline& v4_dq_tkb_pipe(int type) {
        auto it = v4_dq_tkb_.find(type);
        if (it == v4_dq_tkb_.end())
            it = v4_dq_tkb_.emplace(type, cx->pipeline(lib, "hy4_v4_dq_transpose_kb_" + std::to_string(type))).first;
        return it->second;
    }
    const mtl::Pipeline& v4_dq_f16_pipe(int type) {
        auto it = v4_dq_f16_.find(type);
        if (it == v4_dq_f16_.end())
            it = v4_dq_f16_.emplace(type, cx->pipeline(lib, "hy4_v2_dq_f16_" + std::to_string(type))).first;
        return it->second;
    }
    const mtl::Pipeline& v4_hc_pre_pf_pipe(int type) {
        auto it = v4_hc_pre_pf_.find(type);
        if (it == v4_hc_pre_pf_.end())
            it = v4_hc_pre_pf_.emplace(type, cx->pipeline(lib, "hy4_v4_hc_pre_norm_pf_" + std::to_string(type))).first;
        return it->second;
    }
    const mtl::Pipeline& v4_moe_mm_pipe(int type, int tm) {
        const std::pair<int, int> k{type, tm};
        auto it = v4_moe_mm_.find(k);
        if (it == v4_moe_mm_.end())
            it = v4_moe_mm_.emplace(k, cx->pipeline(lib, "hy4_v4_moe_mm_" + std::to_string(type) + "_" + std::to_string(tm))).first;
        return it->second;
    }
    const mtl::Pipeline& v4_moe_upglu_pipe(int type, int tm) {
        const std::pair<int, int> k{type, tm};
        auto it = v4_moe_upglu_.find(k);
        if (it == v4_moe_upglu_.end())
            it = v4_moe_upglu_.emplace(k, cx->pipeline(lib, "hy4_v4_moe_upglu_" + std::to_string(type) + "_" + std::to_string(tm))).first;
        return it->second;
    }
    // `norm_w` / `norm_y` / `norm_h`: fused 2-dispatch v3 iHC + dual FP16/FP32 RMSNorm (T <= kMaxWindow, !want_dump),
    // and fused 1-dispatch v4 prefill iHC + dual FP16/FP32 RMSNorm (T > kMaxWindow, !want_dump, 0 `flat` DRAM!).
    // Returns true when `norm_h` was written directly (skipping standalone `act_f16`).
    bool hc_pre(std::vector<mtl::Dispatch>& ds, const BW& b, const mtl::Buffer& x, int which, int T,
                const gguf::Tensor* norm_w = nullptr, const mtl::Buffer* norm_y = nullptr, float norm_eps = 0,
                const mtl::Buffer* norm_h = nullptr, bool want_dump = false) {
        const gguf::Tensor* fn = b.t[which == 0 ? W_HCA_FN : W_HCF_FN];
        if (v4_use_hc_pf && !want_dump && norm_w != nullptr && norm_y != nullptr && T > Forward::kMaxWindow &&
            hc == 4 && (n_embd % 4) == 0 && ((4 * n_embd) % 16) == 0 && v3_hc_supports(fn->type)) {
            const bool write_h = (norm_h != nullptr && norm_h->handle != nullptr);
            Hy4V4HcPrePfArgs ha{(uint32_t) n_embd, (uint32_t) hcw,
                                (uint32_t) hy4q::row_bytes(fn->type, hcw), (uint32_t) T,
                                1u | (write_h ? 2u : 0u), eps, norm_eps, m->geo.hc_eps, m->geo.hc_magnitude};
            mtl::Dispatch d;
            d.p = &v4_hc_pre_pf_pipe(fn->type);
            d.args = {mtl::Arg::B(x),
                      mtl::Arg::B(m->dense, fn->offset),
                      mtl::Arg::B(m->dense, b.t[which == 0 ? W_HCA_SCALE : W_HCF_SCALE]->offset),
                      mtl::Arg::B(m->dense, b.t[which == 0 ? W_HCA_BASE : W_HCF_BASE]->offset),
                      mtl::Arg::B(m->dense, norm_w->offset),
                      mtl::Arg::B(which == 0 ? pre_a : pre_f),
                      mtl::Arg::B(which == 0 ? post_a : post_f),
                      mtl::Arg::B(*norm_y),
                      mtl::Arg::B(write_h ? *norm_h : anorm_h),
                      mtl::Arg::V(ha)};
            d.grid[0] = ((uint32_t) T + 3u) / 4u;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_v4_hc_pre_norm_pf");
            ds.push_back(d);
            v2_stats.v4_hc_pf_hits.fetch_add(1, std::memory_order_relaxed);
            return write_h;
        }
        if (v3_use_hcp && !want_dump && norm_w != nullptr && norm_y != nullptr && T <= Forward::kMaxWindow &&
            hc == 4 && n_embd == 3072 && v3_hc_part.handle != nullptr && v3_hc_supports(fn->type)) {
            const uint32_t part_elems = (uint32_t) hcw / kV3HcParts;   // 12288 / 24 = 512
            {
                Hy4V3HcPartArgs pa{(uint32_t) n_embd, (uint32_t) hcw,
                                   (uint32_t) hy4q::row_bytes(fn->type, hcw), 2u * (uint32_t) hc, kV3HcParts,
                                   part_elems};
                mtl::Dispatch d;
                d.p = &v3_hc_part_pipe(fn->type);
                d.args = {mtl::Arg::B(x), mtl::Arg::B(m->dense, fn->offset), mtl::Arg::B(v3_hc_part), mtl::Arg::V(pa)};
                d.grid[0] = (uint32_t) T;
                d.grid[1] = kV3HcParts;
                d.tg[0] = 128;
                mtl::require_fit(d, "hy4_v3_hc_mix_part");
                ds.push_back(d);
            }
            {
                const bool write_h = (norm_h != nullptr && norm_h->handle != nullptr);
                Hy4V3HcReduceArgs ra{(uint32_t) n_embd, (uint32_t) hcw, (uint32_t) n_embd, (uint32_t) n_embd,
                                     (uint32_t) n_embd, kV3HcParts, 1u,
                                     1u | (write_h ? 2u : 0u) | 8u,
                                     eps, norm_eps, m->geo.hc_eps, m->geo.hc_magnitude};
                mtl::Dispatch d;
                d.p = &p_v3_hc_reduce;
                d.args = {mtl::Arg::B(x), mtl::Arg::B(v3_hc_part),
                          mtl::Arg::B(m->dense, b.t[which == 0 ? W_HCA_SCALE : W_HCF_SCALE]->offset),
                          mtl::Arg::B(m->dense, b.t[which == 0 ? W_HCA_BASE : W_HCF_BASE]->offset),
                          mtl::Arg::B(which == 0 ? pre_a : pre_f), mtl::Arg::B(which == 0 ? post_a : post_f),
                          mtl::Arg::B(cur), mtl::Arg::B(m->dense, norm_w->offset),
                          mtl::Arg::B(write_h ? *norm_h : anorm_h), mtl::Arg::B(*norm_y), mtl::Arg::V(ra)};
                d.grid[0] = (uint32_t) T;
                d.tg[0] = 256;
                mtl::require_fit(d, "hy4_v3_hc_reduce_norm_acc");
                ds.push_back(d);
            }
            v2_stats.hcp_v3_hits.fetch_add(1, std::memory_order_relaxed);
            return norm_h != nullptr && norm_h->handle != nullptr;
        }
        // Fallback / prefill / dump path: exact 4-dispatch v1 iHC
        rms(ds, x, 0, (uint32_t) hcw, nullptr, flat, 0, (uint32_t) hcw, (uint32_t) hcw, T, eps);
        const mtl::Buffer& mx = which == 0 ? mixes_a : mixes_f;
        gv(fn).append(ds, m->dense, fn->offset, flat, (uint32_t) hcw, mx, 2 * (uint32_t) hc, 0, (uint32_t) T);
        mtl::Dispatch d;
        d.p = norm_w != nullptr ? &p_hc_mix_norm : &p_hc_mix;
        HcArgs a{(uint32_t) n_embd, (uint32_t) hcw, 2 * (uint32_t) hc, (uint32_t) n_embd, m->geo.hc_eps,
                 m->geo.hc_magnitude};
        d.args = {mtl::Arg::B(x), mtl::Arg::B(mx),
                  mtl::Arg::B(m->dense, b.t[which == 0 ? W_HCA_SCALE : W_HCF_SCALE]->offset),
                  mtl::Arg::B(m->dense, b.t[which == 0 ? W_HCA_BASE : W_HCF_BASE]->offset),
                  mtl::Arg::B(which == 0 ? pre_a : pre_f), mtl::Arg::B(which == 0 ? post_a : post_f),
                  mtl::Arg::B(cur), mtl::Arg::V(a)};
        if (norm_w != nullptr) {
            HcNormArgs na{(uint32_t) n_embd, norm_eps};
            d.args.push_back(mtl::Arg::B(m->dense, norm_w->offset));
            d.args.push_back(mtl::Arg::B(*norm_y));
            d.args.push_back(mtl::Arg::V(na));
        }
        d.grid[0] = (uint32_t) T;
        d.tg[0] = 256;
        mtl::require_fit(d, "hy4_flash_hc_mix");
        ds.push_back(d);
        return false;
    }
    void post_norm_hc_post(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& y, const gguf::Tensor* norm_w,
                           const mtl::Buffer& norm_tmp, const mtl::Buffer& residual, const mtl::Buffer& post,
                           const mtl::Buffer& out, int T, bool want_dump) {
        if (v4_use_post_hc && !want_dump && T > Forward::kMaxWindow && hc == 4 && (n_embd % 4) == 0) {
            Hy4V4PostHcArgs pa{(uint32_t) n_embd, (uint32_t) hcw, (uint32_t) n_embd, eps};
            mtl::Dispatch d;
            d.p = &p_v4_post_norm_hc_post;
            d.args = {mtl::Arg::B(y), mtl::Arg::B(m->dense, norm_w->offset), mtl::Arg::B(residual),
                      mtl::Arg::B(post), mtl::Arg::B(out), mtl::Arg::V(pa)};
            d.grid[0] = (uint32_t) T;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_v4_post_norm_hc_post");
            ds.push_back(d);
            v2_stats.v4_post_hc_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        rms(ds, y, 0, (uint32_t) n_embd, norm_w, norm_tmp, 0, (uint32_t) n_embd, (uint32_t) n_embd, T, eps);
        hc_post(ds, norm_tmp, residual, post, out, T);
    }
    void hc_post(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& y, const mtl::Buffer& residual,
                 const mtl::Buffer& post, const mtl::Buffer& out, int T) {
        mtl::Dispatch d;
        d.p = &p_hc_post;
        HcArgs a{(uint32_t) n_embd, (uint32_t) hcw, 2 * (uint32_t) hc, (uint32_t) n_embd, m->geo.hc_eps,
                 m->geo.hc_magnitude};
        d.args = {mtl::Arg::B(y), mtl::Arg::B(residual), mtl::Arg::B(post), mtl::Arg::B(out), mtl::Arg::V(a)};
        d.grid[0] = ((uint32_t) n_embd + 255) / 256;
        d.grid[1] = (uint32_t) hc;
        d.grid[2] = (uint32_t) T;
        d.tg[0] = 256;
        mtl::require_fit(d, "hy4_flash_hc_post");
        ds.push_back(d);
    }

    std::string open(Model& mm, mtl::Context& c, const std::string& pack_dir, const Prefill& p);
    std::string alloc();
    void free_buffers();
    ~Impl() { free_buffers(); }
    void alloc_scratch(int Tm, int as, int ms, const std::function<mtl::Buffer(size_t)>& get);
    std::string attach_prefill();
    void swap_scratch();                    ///< the decode set <-> the prompt's (the GPU must be idle)
    bool split = false, big_in = false;     ///< two scratch sets; the prompt's is the one in the members now
    bool scratch_tracked = false;           ///< F9: true (MTLResourceHazardTrackingModeTracked) when streaming experts
    std::vector<mtl::Buffer> big;           ///< the set that is NOT in the members
    std::vector<mtl::Buffer*> scratch_ptrs() {
        return {&swa_stage, &hcA, &hcB, &hc_eng, &hc_mid, &flat, &mixes_a, &mixes_f, &pre_a, &post_a, &pre_f, &post_f,
                &cur, &anorm, &fnorm, &fout, &anorm_h, &fnorm_h, &rdown_h, &v2_act_h, &v2_w_h,
                &q_resid, &qb, &Q, &qpe, &kpe, &attn_o, &kqv, &gproj, &gated, &attn_y,
                &attn_out, &kvp, &kvn, &sc, &pos_b, &rope_pos, &ik, &iv, &ig, &iq, &iwraw, &iw, &score, &sel, &nsel,
                &v2_topk_cand, &v2_topk_ccnt,
                &mlogits, &ids, &rw, &pred, &pred2, &rdown, &xp, &hbuf, &hp, &ye, &mlat, &upo, &shg, &shu, &sha, &sho,
                &ffn_sum, &dg, &du, &da,
                &v2_bcnt, &v2_boff, &v2_eoff, &v2_tiles, &v2_meta, &v2_srt_tok, &v2_srt_w, &v2_pos,
                &v2_XS, &v2_HS, &v2_YE, &v2_G_tmp,
                &eng_rows[0], &eng_rows[1], &eng_rows[2], &eng_rows[3],
                &eng_valid[0], &eng_valid[1], &eng_valid[2], &eng_valid[3],
                &eng_any[0], &eng_any[1], &eng_any[2], &eng_any[3],
                &eng_r, &eng_kv, &eng_dot, &eng_gate, &eng_delta};
    }
    static bool scratch_split_on() {
        const char* e = std::getenv("HY4_FLASH_SCRATCH_SPLIT");
        return e == nullptr || std::atoi(e) != 0;
    }
    std::string resolve();
    void encode_block(std::vector<mtl::Dispatch>& ds, std::vector<int>& cuts, const BW& b, const mtl::Buffer& x,
                      const mtl::Buffer& out, int T, bool want_dump);
    void encode_head(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, int x_t0, int T, bool with_logits = true,
                     bool want_dump = false);
    std::string run_head(const mtl::Buffer& x, int x_t0, int T);
    std::string run_hidden(const mtl::Buffer& x, int x_t0, int T);
    void clamp_pools(int p0_);
    void at_cut(int s);
    std::string prepare_window(const int32_t* all_tokens, int p0_, int T, bool need_engram,
                               bool zero_idx_scratch = false);
    void prefetch_next_engram(const int32_t* all_tokens, int next_p0, int next_T);
    int engram_slot(const BW& b, int T) const;
    std::string engram_rows_for(int block_id, int T, int slot = 0);
    std::string embed_window(const int32_t* all_tokens, int T);
    void dump_block(const BW& b, int T, Dump* dump, const Inject& inj, const mtl::Buffer& in, const mtl::Buffer& out);
};

// ---- opening -------------------------------------------------------------------------------------------------------
std::string Forward::Impl::open(Model& mm, mtl::Context& c, const std::string& pack_dir, const Prefill& p) {
    m = &mm;
    cx = &c;
    pack = pack_dir;
    pf = p;
    // The sub-batch sizes are clamped to [kMaxWindow, tcap]: a decode window must fit in ONE sub-batch of each
    // stage, or the "prefill is bitwise decode" claim would rest on a path decode never takes.
    tcap = std::max(Forward::kMaxWindow, pf.chunk);
    auto clampsub = [&](int v) { return std::min(tcap, std::max(Forward::kMaxWindow, v)); };
    asub = clampsub(pf.attn_sub);
    msub = clampsub(pf.moe_sub);
    // THE PREFILL GEMM WANTS THE WHOLE CHUNK IN ONE PLAN.  A small sub-batch leaves a few entries per expert, so
    // the tiles are mostly padding and the GEMM is SLOWER than the GEMVs.  The GEMVs need the sub-batches because
    // their prepared h plane (hp) is 4 planes of entry x n_ff - 1.64 GB at a 4096 chunk - but the GEMM reads h as
    // the f32 it is and the gate/up reads the raw x plane, so with every routed layer covered neither plane exists
    // and the whole chunk costs h + ye alone.  Only then is the sub-batch raised, and only for the prompt.
    // The TRUNK's expert ordinals only: n_expert_ordinals() counts the MTP draft block's too (geometry.hpp), and
    // that one is BF16, which would answer "not covered" for every model.  The MTP block has its own expert path
    // (mtp.cpp), never this one.
    const int32_t n_trunk_ord = mm.geo.n_expert_ordinals() - mm.geo.n_mtp_blocks;
    mm_all = moe_mm_mode() != MoeMm::Off && n_trunk_ord > 0 && (size_t) n_trunk_ord <= mm.experts.size();
    for (int32_t o = 0; mm_all && o < n_trunk_ord; ++o) {
        const ExpertSlices& es = mm.experts[(size_t) o];
        if (es.type[kGate] != es.type[kUp] || !MoeMmF32::supports(es.type[kGate], es.type[kDown]))
            mm_all = false;
    }
    if (mm_all) msub = tcap;
    hsub = clampsub(pf.head_sub);
    const hy4_flash::Geometry& g = mm.geo;
    n_embd = g.hidden_dim;
    hc = g.hc_mult > 0 ? g.hc_mult : 1;
    hcw = g.hc_width();
    vocab = g.vocab_size;
    kv_lora = g.kv_lora_rank;
    rope_dim = g.rope_dim;
    kv_w = g.kv_a_width;
    qk = g.qk_head_dim;
    v_mla = g.v_head_dim;
    topk = g.top_k;
    n_experts = g.n_experts;
    latent = g.expert_dim;
    expert_ff = g.expert_ff;
    ctx = g.max_context;
    eps = g.rms_norm_eps;
    idx_dim = g.idx_key_dim;
    idx_heads = g.idx_heads;
    idx_kpool = g.idx_kpool;
    idx_topk = g.idx_top_k;
    max_heads = 0;
    for (int i = 0; i < g.trunk_blocks; ++i) max_heads = std::max(max_heads, g.block(i).n_heads);
    if (kv_w != kv_lora + rope_dim)
        return "attention.key_length (" + std::to_string(kv_w) + ") is not kv_lora_rank + rope_dim";

    mut = Mut::from_env();
    if (!mut.none && mut.name[0] == '?')
        return "HY4_FLASH_MUT=" + mut.name.substr(1) + " is not one of the third gate's mutations (plan P0.3 §6: "
               "no_sinks, rope_theta, engram_delta2, router_biased, clamp7, no_ape, no_tail, pool_rope_last, "
               "swa_plus1)";
    if (!mut.none)
        std::fprintf(stdout, "strata_hy4_flash_metal: MUTATED BUILD, HY4_FLASH_MUT=%s - this run is the third gate's negative "
                             "control and its output is WRONG ON PURPOSE (goal §1)\n", mut.name.c_str());
    arch = v2::detect_arch_profile(*cx, strata_hy4_flash_metal::kernel_dir(), m->resident_uma);
    use_mpp = strata_hy4_flash_metal::prefill_moe_mm_on() && arch.use_mpp;
    {
        std::string why;
        lib = v2::compile_hy4_v2_library(*cx, strata_hy4_flash_metal::kernel_dir(), use_mpp, why);
        if (lib < 0 && use_mpp) {
            std::fprintf(stderr, "strata_hy4_flash_metal: Metal 4 MPP v2 compile unavailable (%s); falling back to Metal 3\n",
                         why.c_str());
            use_mpp = false;
            arch.use_mpp = false;
            lib = v2::compile_hy4_v2_library(*cx, strata_hy4_flash_metal::kernel_dir(), false, why);
        }
        if (lib < 0) {
            return "MSL v2 compile failed: " + why;
        }
    }

    // Configure v2 dense/MoE/indexer/wcache switches (all silicon-proven defaults ON with zero env vars;
    // diagnostic overrides exist solely for isolated A/B & KLD verification).
    {
        const char* dm = std::getenv("HY4_FLASH_V2_DENSE_MPP");
        const std::string dms = (dm != nullptr && *dm != '\0') ? std::string(dm) : "1";
        v2_dense_all = (dms == "all");
        v2_dense.enable_v2_prefill = (dms != "0") && prefill_mm_enabled();
    }
    v2_dense.enable_gemv16 = env_flag_default("HY4_FLASH_V2_GEMV16", arch.gemv16_eligible);
    v2_dense.use_mpp = use_mpp;
    v2_dense.decode_once = arch.decode_once;
    v2_dense.xh = &v2_act_h;
    v2_dense.wh = &v2_w_h;
    v2_dense.p_act = &p_v2_act_f16;
    v2_dense.stats = &v2_stats;
    v2_use_dense_idx = env_flag_default("HY4_FLASH_V2_DENSE_IDX", !mut.pool_rope_last);
    idxc_cols = v2_use_dense_idx ? 2u : 3u;
    v2_use_gpu_route = m->resident_uma && env_flag_default("HY4_FLASH_V2_GPU_ROUTE", true);
    v2_use_moe16 = v2_use_gpu_route && env_flag_default("HY4_FLASH_V2_MOE16", true);
    v2_use_wcache = v2_use_gpu_route && env_flag_default("HY4_FLASH_V2_WCACHE", true);
    pf_mla_v2 = env_flag_default("HY4_FLASH_V2_MLA_F16", true);
    v3_use_mla = env_flag_default("HY4_FLASH_V3_MLA", kv_w == 576 && kv_lora == 512);
    v3_use_hcp = env_flag_default("HY4_FLASH_V3_HCP", hc == 4 && n_embd == 3072);
    v3_head_f16 = env_flag_default("HY4_FLASH_V3_HEAD_F16", true);
    v4_use_unabs_swa = env_flag_default("HY4_FLASH_V4_UNABS_SWA", true);
    v4_use_dsa_mpp = use_mpp && env_flag_default("HY4_FLASH_V4_DSA_MPP", true);
    v4_use_moe_bucket = use_mpp && env_flag_default("HY4_FLASH_V4_MOE_BUCKET", true);
    v4_use_idx_mpp = use_mpp && env_flag_default("HY4_FLASH_V4_IDX_MPP", true);
    v4_use_hc_pf = env_flag_default("HY4_FLASH_V4_HC_PF", hc == 4 && (n_embd % 4) == 0);
    v4_use_post_hc = env_flag_default("HY4_FLASH_V4_POST_HC", hc == 4 && (n_embd % 4) == 0);

    p_v4_qb_hm = cx->pipeline(lib, "hy4_v4_qb_rope_to_hm_f16");
    p_v4_qb_hm_mrope = cx->pipeline(lib, "hy4_v4_qb_mrope_to_hm_f16");
    p_v4_pack_kv = cx->pipeline(lib, "hy4_v4_pack_kv_pad");
    p_v4_bgemm_m3 = cx->pipeline(lib, "hy4_v4_batched_gemm_m3_hm_h");
    p_v4_unabs_swa_m3 = cx->pipeline(lib, "hy4_v4_unabs_swa_m3");
    p_v4_q_pack_dsa = cx->pipeline(lib, "hy4_v4_q_pack_dsa_f16");
    p_v4_mm_scan_bucket = cx->pipeline(lib, "hy4_v4_mm_scan_bucket");
    p_v4_moe_swiglu_f16 = cx->pipeline(lib, "hy4_v4_moe_swiglu_f16");
    p_v4_mm_combine_f16 = cx->pipeline(lib, "hy4_v4_mm_combine_f16");
    p_v4_post_norm_hc_post = cx->pipeline(lib, "hy4_v4_post_norm_hc_post");
    if (use_mpp) {
        p_v4_bgemm_mpp_64 = cx->pipeline(lib, "hy4_v4_bgemm_mpp_hm_64_64_4");
        p_v4_bgemm_mpp_128 = cx->pipeline(lib, "hy4_v4_bgemm_mpp_hm_64_128_4");
        p_v4_unabs_swa_mpp = cx->pipeline(lib, "hy4_v4_unabs_swa_mpp");
        p_v4_dsa_mpp_f16 = cx->pipeline(lib, "hy4_v4_dsa_mla_mpp_h16_f16");
        p_v4_idx_score_pf_mpp = cx->pipeline(lib, "hy4_v4_idx_score_pf_mpp");
    }

    p_v2_act_f16 = cx->pipeline(lib, "hy4_v2_act_f16");
    p_v2_kpool_dense = cx->pipeline(lib, "hy4_v2_indexer_kpool_dense");
    p_v2_idx_score_t = cx->pipeline(lib, "hy4_v2_indexer_score_t");
    p_v2_idx_score_pf = cx->pipeline(lib, "hy4_v2_indexer_score_pf_f16");
    p_v2_idx_topk_part = cx->pipeline(lib, "hy4_v2_indexer_topk_part");
    p_v2_idx_topk_merge = cx->pipeline(lib, "hy4_v2_indexer_topk_merge");
    p_v2_mm_clear = cx->pipeline(lib, "hy4_v2_mm_clear");
    p_v2_mm_hist = cx->pipeline(lib, "hy4_v2_mm_hist");
    p_v2_mm_scan6 = cx->pipeline(lib, "hy4_v2_mm_scan6");
    p_v2_mm_place = cx->pipeline(lib, "hy4_v2_mm_place");
    p_v2_mm_gather_f16 = cx->pipeline(lib, "hy4_v2_mm_gather_f16");
    p_v2_mm_combine = cx->pipeline(lib, "hy4_v2_mm_combine");
    p_v2_verify_route_plan = cx->pipeline(lib, "hy4_v2_verify_route_plan");
    p_v2_moe_combine = cx->pipeline(lib, "hy4_flash_moe_combine_latent");
    if (v3_use_mla) {
        if (use_mpp) {
            p_v3_mla_mpp = cx->pipeline(lib, "hy4_v3_mla_mpp_part");
            p_v3_mla_mpp_tsh = cx->pipeline(lib, "hy4_v3_mla_mpp_tshared_part");
        }
        p_v3_mla_simd = cx->pipeline(lib, "hy4_v3_mla_simd_part");
        p_v3_mla_simd_tsh = cx->pipeline(lib, "hy4_v3_mla_simd_tshared_part");
        p_v3_mla_reduce = cx->pipeline(lib, "hy4_v3_mla_split_reduce");
    }
    p_v3_hc_reduce = cx->pipeline(lib, "hy4_v3_hc_reduce_norm_acc");
    p_v3_rms_f16 = cx->pipeline(lib, "hy4_v3_rmsnorm_f16");
    p_v3_gate_mul_f16 = cx->pipeline(lib, "hy4_v3_gate_mul_f16");
    p_v3_swiglu_f16 = cx->pipeline(lib, "hy4_v3_swiglu_f16");

    p_rms_w = cx->pipeline(lib, "hy4_flash_rmsnorm", mtl::Constants().b(40, true));
    p_rms_nw = cx->pipeline(lib, "hy4_flash_rmsnorm", mtl::Constants().b(40, false));
    p_rms_part = cx->pipeline(lib, "hy4_flash_rms_part");
    p_rms_apply_w = cx->pipeline(lib, "hy4_flash_rms_apply", mtl::Constants().b(40, true));
    p_rms_apply_nw = cx->pipeline(lib, "hy4_flash_rms_apply", mtl::Constants().b(40, false));
    p_rope = cx->pipeline(lib, "hy4_flash_rope_norm");
    // The image variants are built always and dispatched only when a picture is attached, so a
    // text-only request cannot reach them.
    p_rope_mrope = cx->pipeline(lib, "hy4_flash_rope_mrope");
    p_kv_finish_mrope = cx->pipeline(lib, "hy4_flash_kv_finish_mrope");
    p_glu = cx->pipeline(lib, "hy4_flash_swiglu_clamp");
    p_hc_mix = cx->pipeline(lib, "hy4_flash_hc_mix", mtl::Constants().b(41, true));
    p_hc_mix_norm = cx->pipeline(lib, "hy4_flash_hc_mix_norm", mtl::Constants().b(41, true));
    p_kv_finish = cx->pipeline(lib, "hy4_flash_kv_finish");
    p_swa_load = cx->pipeline(lib, "hy4_flash_swa_ring_load");
    p_swa_store = cx->pipeline(lib, "hy4_flash_swa_ring_store");
    p_hc_head = cx->pipeline(lib, "hy4_flash_hc_mix", mtl::Constants().b(41, false));
    p_hc_post = cx->pipeline(lib, "hy4_flash_hc_post");
    p_router = cx->pipeline(lib, "hy4_flash_router");
    p_idx_w = cx->pipeline(lib, "hy4_flash_indexer_weights");
    p_idx_kpool = cx->pipeline(lib, "hy4_flash_indexer_kpool",
                               mut.pool_rope_last ? mtl::Constants().i(53, 1) : mtl::Constants());
    p_idx_score = cx->pipeline(lib, "hy4_flash_indexer_score");
    // the prefill MMA kernels (hy4_flash_attn_pf.metal): built only when a prompt chunk can reach them, and only for the
    // shapes they support (32 heads a threadgroup; the indexer's 16 heads x 128)
    // HY4_FLASH_PREFILL_PROBE=1 is the attention SUB-BATCH offset's negative control, and the MMA attention runs a chunk
    // in one dispatch - there are no sub-batches for it to get wrong, so the probe would inject nothing and the
    // check would be vacuous.  The probe therefore keeps the decode attention (probe 3, the window one key too
    // wide, goes through AttnArgs::window and does reach the MMA kernel).
    const bool mma_asked = pf.chunk > Forward::kMaxWindow && pf.mma != 0 && pf.probe != 1;
    // HY4_FLASH_PREFILL_MMA: 1 = both, 2 = the attention only, 3 = the indexer score only (bisecting a judge failure)
    pf_mma_ok = mma_asked && pf.mma != 3 && kv_w == 576 && kv_lora == 512 && max_heads % 32 == 0;
    pf_mma_idx_ok = mma_asked && pf.mma != 2 && idx_heads == 16 && idx_dim == 128;
    // WHICH PREFILL ATTENTION A RUN IS ON, said once at startup.  A shape this engine's MMA kernels do not cover
    // falls back to the decode kernels, and a run that believes it is testing the MMA path must not be able to be
    // quietly on them instead.
    if (pf.chunk > Forward::kMaxWindow) {
        // ONE line, with the reason for each half when it is off: the judge greps every log for it.
        auto why = [&](bool on, bool asked_off, const char* only, const std::string& shape) {
            if (on) return std::string();
            if (pf.mma == 0) return std::string(" [HY4_FLASH_PREFILL_MMA=0]");
            if (pf.probe == 1) return std::string(" [HY4_FLASH_PREFILL_PROBE=1 needs the sub-batched attention]");
            if (asked_off) return std::string(" [") + only + "]";
            return " [" + shape + "]";
        };
        const std::string ashape = "shape: shared key " + std::to_string(kv_w) + " (576), latent " +
                                   std::to_string(kv_lora) + " (512), max heads " + std::to_string(max_heads) +
                                   " (a multiple of 32)";
        const std::string ishape = "indexer shape: " + std::to_string(idx_heads) + " x " + std::to_string(idx_dim) +
                                   " (16 x 128)";
        std::fprintf(stderr, "  prefill attn   mma %s%s, indexer score mma %s%s (chunk %d)\n",
                     pf_mma_ok ? "on" : "off", why(pf_mma_ok, pf.mma == 3, "HY4_FLASH_PREFILL_MMA=3, indexer only", ashape).c_str(),
                     pf_mma_idx_ok ? "on" : "off",
                     why(pf_mma_idx_ok, pf.mma == 2, "HY4_FLASH_PREFILL_MMA=2, attention only", ishape).c_str(), pf.chunk);
    }
    if (pf_mma_ok) {
        const char* mla_fn = pf_mla_v2 ? "hy4_v2_mla_pf_f16" : "hy4_flash_mla_pf5_s32";
        attn_pf_range = cx->pipeline(lib, mla_fn, mtl::Constants().b(43, false));
        attn_pf_sel = cx->pipeline(lib, mla_fn, mtl::Constants().b(43, true));
    }
    if (pf_mma_idx_ok) p_idx_score_pf = cx->pipeline(lib, "hy4_flash_indexer_score_pf");
    p_idx_topk = cx->pipeline(lib, "hy4_flash_indexer_topk",
                              mut.no_tail ? mtl::Constants().i(51, 3) : mtl::Constants());
    attn_range = attn_pipes(cx, lib, false);
    attn_sel = attn_pipes(cx, lib, true);
    p_argmax = cx->pipeline(lib, "hy4_flash_argmax");
    p_copy = cx->pipeline(lib, "hy4_flash_copy_f32");
    p_store_half = cx->pipeline(lib, "hy4_flash_store_half");
    p_add_row = cx->pipeline(lib, "hy4_flash_add_row");
    p_add = cx->pipeline(lib, "hy4_flash_add_f32");
    p_gate_mul = cx->pipeline(lib, "hy4_flash_gate_mul");
    p_eng_rows = cx->pipeline(lib, "hy4_flash_engram_rows");
    p_eng_gate = cx->pipeline(lib, "hy4_flash_engram_gate");
    p_eng_delta = cx->pipeline(lib, "hy4_flash_engram_delta");

    if (const std::string e = resolve(); !e.empty()) return e;
    if (const std::string e = alloc(); !e.empty()) return e;
    v2_all_dec_moe = v2_use_gpu_route && v2_use_moe16 && !mut.router_biased && n_trunk_ord > 0 &&
                     (size_t) n_trunk_ord <= mm.experts.size();
    for (int32_t o = 0; v2_all_dec_moe && o < n_trunk_ord; ++o) {
        const ExpertSlices& es = mm.experts[(size_t) o];
        if (!v2_moe16_pair_ok(es.type[kGate], es.type[kUp]) ||
            !strata_hy4_flash_metal::dense_mm_supports(es.type[kDown]) ||
            es.type[kDown] == hy4q::F32 || es.type[kDown] == hy4q::F16)
            v2_all_dec_moe = false;
    }
    for (const BW& b : blk)
        if (b.engram_table >= kEngramSlots) v2_all_dec_moe = false;
    refresh_v2_ro_keys();
    if (!mm.no_engram) {
        if (const std::string e = eng.open(mm, pack); !e.empty()) return "Engram: " + e;
        eng_ready = true;
    }
    return {};
}

std::string Forward::Impl::resolve() {
    const hy4_flash::Geometry& g = m->geo;
    blk.assign((size_t) g.trunk_blocks, BW());
    uint64_t kv_at = 0, idx_at = 0;
    int idx_n = 0;
    std::string missing;
    auto need = [&](BW& b, int slot, const std::string& name) {
        const gguf::Tensor* t = m->find(name);
        if (t == nullptr && missing.empty()) missing = "no tensor " + name;
        b.t[slot] = t;
    };
    // 30 sliding blocks use compact ring buffers (window + kMaxWindow, 16-aligned = 528) when ctx > ring,
    // keeping full-history MLA KV only on the 12 sparse blocks (128K FP16 KV: 5.91 GiB -> 1.70 GiB).
    const int ring_min = g.sliding_window + Forward::kMaxWindow + 16;
    swa_ring = (g.sliding_window > 0 && ctx > ring_min)
                   ? (uint32_t) ((g.sliding_window + Forward::kMaxWindow + 15) / 16 * 16)
                   : 0u;
    for (int l = 0; l < g.trunk_blocks; ++l) {
        BW& b = blk[(size_t) l];
        const hy4_flash::LayerSpec& s = g.block(l);
        b.id = l;
        b.heads = s.n_heads;
        b.ordinal = s.expert_ordinal;
        b.engram_table = m->no_engram ? -1 : s.engram_table;
        b.sliding = s.attention == hy4_flash::Attention::Sliding;
        b.has_indexer = s.has_indexer;
        b.dense_ffn = s.expert_ordinal < 0;
        b.base = b.sliding ? g.rope_theta_sliding : g.rope_theta_sparse;
        if (mut.rope_theta && b.sliding) b.base = g.rope_theta_sparse;   // the mutation, on a sliding block
        b.tscale = theta_scale_of(b.base, g.rope_dim);
        b.clamp = mut.clamp7 ? 7.0f : g.swiglu_clamp;
        b.kv_ring = b.sliding ? swa_ring : 0u;
        b.kv_off = kv_at;
        kv_at += (uint64_t) (b.kv_ring > 0 ? (int32_t) b.kv_ring : ctx) * (uint64_t) kv_w;
        const std::string p = "blk." + std::to_string(l) + ".";
        need(b, W_HCA_FN, p + "hc_attn_fn.weight");
        need(b, W_HCA_SCALE, p + "hc_attn_scale.weight");
        need(b, W_HCA_BASE, p + "hc_attn_base.weight");
        need(b, W_ATTN_NORM, p + "attn_norm.weight");
        need(b, W_Q_A, p + "attn_q_a.weight");
        need(b, W_Q_A_NORM, p + "attn_q_a_norm.weight");
        need(b, W_Q_B, p + "attn_q_b.weight");
        need(b, W_KV_A, p + "attn_kv_a_mqa.weight");
        need(b, W_KV_A_NORM, p + "attn_kv_a_norm.weight");
        need(b, W_K_B, p + "attn_k_b.weight");
        need(b, W_V_B, p + "attn_v_b.weight");
        need(b, W_SINKS, p + "attn_sinks.weight");
        need(b, W_AGATE, p + "attn_gate.weight");
        need(b, W_AOUT, p + "attn_output.weight");
        need(b, W_POST_ATTN, p + "post_attention_norm.weight");
        need(b, W_HCF_FN, p + "hc_ffn_fn.weight");
        need(b, W_HCF_SCALE, p + "hc_ffn_scale.weight");
        need(b, W_HCF_BASE, p + "hc_ffn_base.weight");
        need(b, W_FFN_NORM, p + "ffn_norm.weight");
        need(b, W_POST_FFW, p + "post_ffw_norm.weight");
        if (b.dense_ffn) {
            need(b, W_FGATE, p + "ffn_gate.weight");
            need(b, W_FUP, p + "ffn_up.weight");
            need(b, W_FDOWN, p + "ffn_down.weight");
        } else {
            need(b, W_GATE_INP, p + "ffn_gate_inp.weight");
            need(b, W_PROBS_B, p + "exp_probs_b.bias");
            need(b, W_RDOWN, p + "ffn_routed_down.weight");
            need(b, W_RUP, p + "ffn_routed_up.weight");
            need(b, W_SH_G, p + "ffn_gate_shexp.weight");
            need(b, W_SH_U, p + "ffn_up_shexp.weight");
            need(b, W_SH_D, p + "ffn_down_shexp.weight");
        }
        if (b.has_indexer) {
            b.idx_slot = idx_n++;
            b.idx_off = idx_at;
            idx_at += (uint64_t) ctx * (uint64_t) idxc_cols * (uint64_t) idx_dim;
            need(b, W_IQ_B, p + "indexer.attn_q_b.weight");
            need(b, W_IK, p + "indexer.attn_k.weight");
            need(b, W_IK_NORM, p + "indexer.k_norm.weight");
            need(b, W_IPROJ, p + "indexer.proj.weight");
            need(b, W_ICV, p + "indexer_compressor_value.weight");
            need(b, W_ICG, p + "indexer_compressor_gate.weight");
            need(b, W_IAPE, p + "indexer_compressor_ape.weight");
            need(b, W_ICNORM, p + "indexer_compressor_norm.weight");
        }
        if (b.engram_table >= 0) {
            need(b, W_E_LOOK, p + "engram_lookup_norm.weight");
            need(b, W_E_KV, p + "engram_kv.weight");
            need(b, W_E_KVB, p + "engram_kv_b.weight");
            need(b, W_E_GATE, p + "engram_gate.weight");
            need(b, W_E_HCS, p + "engram_hc_scale.weight");
            need(b, W_E_GAMMA, p + "engram_pre_gamma.weight");
        }
    }
    kv_total = kv_at;
    pools_done.assign((size_t) idx_n, 0);
    h_fn = m->find("output_hc_fn.weight");
    h_scale = m->find("output_hc_scale.weight");
    h_base = m->find("output_hc_base.weight");
    h_norm = m->find("output_norm.weight");
    h_out = m->find("output.weight");
    if (h_fn == nullptr || h_scale == nullptr || h_base == nullptr || h_norm == nullptr || h_out == nullptr)
        return "the output head's tensors are not all present";
    return missing;
}

/// The scratch a run of `Tm` positions needs (attention sub-batch `as`, MoE sub-batch `ms`), from allocator `get`.
/// Every buffer here is written before it is read within one window or chunk, so it carries no state between runs.
void Forward::Impl::alloc_scratch(int Tm, int as, int ms, const std::function<mtl::Buffer(size_t)>& get) {
    auto f32 = [&](size_t n) { return get(4 * n); };
    const size_t n_pool_max = (size_t) ctx / (size_t) idx_kpool + 1;
    const int cols = m->geo.engram_heads;
    const size_t swa_stage_rows =
        (Tm > Forward::kMaxWindow && swa_ring > 0) ? (size_t) (m->geo.sliding_window + 16 + Tm) : 1ull;
    swa_stage = get(2 * swa_stage_rows * (size_t) kv_w);
    hcA = f32((size_t) Tm * hcw);
    hcB = f32((size_t) Tm * hcw);
    hc_eng = f32((size_t) Tm * hcw);
    hc_mid = f32((size_t) Tm * hcw);
    flat = f32((size_t) Tm * hcw);
    mixes_a = f32((size_t) Tm * 2 * hc);
    mixes_f = f32((size_t) Tm * 2 * hc);
    pre_a = f32((size_t) Tm * hc);
    post_a = f32((size_t) Tm * hc);
    pre_f = f32((size_t) Tm * hc);
    post_f = f32((size_t) Tm * hc);
    cur = f32((size_t) Tm * n_embd);
    anorm = f32((size_t) Tm * n_embd);
    fnorm = f32((size_t) Tm * n_embd);
    fout = f32((size_t) Tm * n_embd);
    anorm_h = get(2 * (size_t) Tm * (size_t) n_embd);
    fnorm_h = get(2 * (size_t) Tm * (size_t) n_embd);
    rdown_h = get(2 * (size_t) Tm * (size_t) latent);
    const size_t max_act_w = (size_t) std::max({n_embd, hcw, max_heads * qk, max_heads * v_mla, max_heads * kv_lora,
                                                m->geo.dense_ff, expert_ff, latent, m->geo.engram_lookup_dim()});
    v2_act_h = get(2 * (size_t) Tm * max_act_w);
    if (Tm > Forward::kMaxWindow && use_mpp && v2_dense.enable_v2_prefill) {
        // Largest non-head dense projection weight in FP16 (attn_gate / attn_output 16384x3072 = 100.7 MiB).
        const size_t max_w_elems =
            std::max<size_t>((size_t) max_heads * (size_t) v_mla * (size_t) n_embd,
                             (size_t) std::max(m->geo.dense_ff, n_embd) * (size_t) n_embd);
        v2_w_h = get(2 * max_w_elems);
    } else {
        v2_w_h = mtl::Buffer{};
    }
    q_resid = f32((size_t) Tm * m->geo.q_lora_rank);
    qb = f32((size_t) Tm * max_heads * qk);
    Q = f32((size_t) Tm * max_heads * kv_w);
    qpe = f32((size_t) Tm * max_heads * rope_dim);
    kpe = f32((size_t) Tm * rope_dim);
    attn_o = f32((size_t) Tm * max_heads * kv_lora);
    kqv = f32((size_t) Tm * max_heads * v_mla);
    gproj = f32((size_t) Tm * max_heads * v_mla);
    gated = f32((size_t) Tm * max_heads * v_mla);
    attn_y = f32((size_t) Tm * n_embd);
    attn_out = f32((size_t) Tm * n_embd);
    kvp = f32((size_t) Tm * kv_w);
    kvn = f32((size_t) Tm * kv_lora);
    sc = f32((size_t) as * max_heads * Forward::kSelCap);
    pos_b = get(4 * (size_t) Tm);
    rope_pos = get(4 * 3 * (size_t) Tm);   // [3][Tm], the M-RoPE planes
    ik = f32((size_t) Tm * idx_dim);
    iv = f32((size_t) Tm * idx_dim);
    ig = f32((size_t) Tm * idx_dim);
    iq = f32((size_t) Tm * idx_heads * idx_dim);
    iwraw = f32((size_t) Tm * idx_heads);
    iw = f32((size_t) Tm * idx_heads);
    const int isub_cap = std::min(Tm, std::max(Forward::kMaxWindow, pf.idx_sub));
    score = f32((size_t) isub_cap * n_pool_max);
    sel = get(4 * (size_t) Tm * Forward::kSelCap);
    nsel = get(4 * (size_t) Tm);
    const size_t topk_cand_rows = std::max<size_t>((size_t) isub_cap * 8ull, (size_t) Forward::kMaxWindow * 32ull);
    v2_topk_cand = get(4 * topk_cand_rows * 512ull);
    v2_topk_ccnt = get(4 * topk_cand_rows);
    mlogits = f32((size_t) Tm * n_experts);
    ids = get(4 * (size_t) Tm * topk);
    rw = f32((size_t) Tm * topk);
    pred = f32((size_t) Tm * n_experts);
    pred2 = f32((size_t) Tm * n_experts);   // only written when STRATA_METAL_PREFETCH2 > 0 (stream.h ahead2)
    rdown = f32((size_t) Tm * latent);
    // THE PREPARED PLANES.  With every routed layer on the GEMM (mm_all) a prompt-sized plane is dead weight -
    // 1.64 GB of h plane at a 4096 chunk - because the GEMM reads h as the f32 it is and IQ2_XXS gate/up reads the
    // raw x plane.  But they are NOT dropped: `mm_active` picks the GEMM per WINDOW, from the real T, and a window
    // of T <= kMaxWindow takes the GEMV path even while this set is attached - the last chunk of a 4097-token
    // prompt is one position, and with HY4_FLASH_SCRATCH_SPLIT=0 ordinary decode runs on this set too.  So they are
    // sized for a kMaxWindow window instead of the chunk: 3.3 MB instead of 1.74 GB, and every path stays in
    // bounds.  Sizing them for the GEMM alone would let a GEMV tail write past them.
    const bool v2_pf_moe_scratch = v2_use_gpu_route && Tm > Forward::kMaxWindow;
    const bool mm_raw = (mm_all || v2_pf_moe_scratch) && ms > Forward::kMaxWindow;
    const uint32_t ms_prep = mm_raw ? (uint32_t) Forward::kMaxWindow : (uint32_t) ms;
    const size_t ms_he = v2_pf_moe_scratch ? (size_t) Forward::kMaxWindow : (size_t) ms;
    xp = f32(strata_hy4_flash_metal::xprep_floats((uint32_t) latent, ms_prep));
    hbuf = f32(ms_he * topk * expert_ff);
    hp = f32(strata_hy4_flash_metal::xprep_floats((uint32_t) expert_ff, (uint32_t) (ms_prep * topk)));
    ye = f32(ms_he * topk * latent);
    if (v2_pf_moe_scratch) {
        const uint32_t n_ent = (uint32_t) Tm * (uint32_t) topk;
        v2_max_rows = ((n_ent + 15u * (uint32_t) n_experts + 15u) / 16u) * 16u;
        v2_n_blocks = (n_ent + 1023u) / 1024u;
        v4_tile_cap = (uint32_t) ((size_t) n_experts + (size_t) (n_ent + 15u) / 16u + 16ull);
        v2_bcnt = get(4ull * v2_n_blocks * (size_t) n_experts);
        v2_boff = get(4ull * v2_n_blocks * (size_t) n_experts);
        v2_eoff = get(4ull * (size_t) n_experts);
        v2_tiles = get(8ull * 3ull * (size_t) v4_tile_cap);
        v2_meta = get(4ull * 32ull);
        v2_srt_tok = get(4ull * v2_max_rows);
        v2_srt_w = get(4ull * v2_max_rows);
        v2_pos = get(4ull * n_ent);
        v2_XS = get(2ull * v2_max_rows * (size_t) latent);
        v2_HS = get(2ull * v2_max_rows * (size_t) expert_ff);
        v2_YE = get(4ull * v2_max_rows * (size_t) latent);
        bool need_g_tmp = v4_use_moe_bucket && use_mpp;
        const int32_t n_trunk_ord = m->geo.n_expert_ordinals() - m->geo.n_mtp_blocks;
        for (int32_t o = 0; !need_g_tmp && o < n_trunk_ord && (size_t) o < m->experts.size(); ++o) {
            const ExpertSlices& es = m->experts[(size_t) o];
            if (v2::select_moe_v2_kernels(arch, es.type[kGate], es.type[kUp], es.type[kDown]).is_split)
                need_g_tmp = true;
        }
        v2_G_tmp = need_g_tmp ? get(4ull * v2_max_rows * (size_t) expert_ff) : mtl::Buffer{};
    } else {
        v4_tile_cap = 0;
        v2_bcnt = v2_boff = v2_eoff = v2_tiles = v2_meta = v2_srt_tok = v2_srt_w = v2_pos = mtl::Buffer{};
        v2_XS = v2_HS = v2_YE = v2_G_tmp = mtl::Buffer{};
    }
    mlat = f32((size_t) Tm * latent);
    upo = f32((size_t) Tm * n_embd);
    shg = f32((size_t) Tm * expert_ff);
    shu = f32((size_t) Tm * expert_ff);
    sha = f32((size_t) Tm * expert_ff);
    sho = f32((size_t) Tm * n_embd);
    ffn_sum = f32((size_t) Tm * n_embd);
    if (m->geo.dense_blocks > 0) {
        dg = f32((size_t) Tm * m->geo.dense_ff);
        du = f32((size_t) Tm * m->geo.dense_ff);
        da = f32((size_t) Tm * m->geo.dense_ff);
    }
    for (int es = 0; es < kEngramSlots; ++es) {
        const int rows_es = (es == 0 || m->resident_uma) ? Tm : std::min(Tm, Forward::kMaxWindow);
        eng_rows[es] = get(std::max<size_t>(16, (size_t) rows_es * (size_t) cols *
                                                    (m->engram_row_bytes != 0 ? m->engram_row_bytes : 1)));
        eng_valid[es] = f32((size_t) rows_es * cols);
        eng_any[es] = f32((size_t) rows_es);
    }
    eng_r = f32((size_t) Tm * m->geo.engram_lookup_dim());
    eng_kv = f32((size_t) Tm * (hc + 1) * n_embd);
    eng_dot = f32((size_t) Tm * hc);
    eng_gate = f32((size_t) Tm * hc);
    eng_delta = f32((size_t) Tm * hcw);
}

/// The prompt's scratch in a region of the arena (stream.h region/hold_region): the region's slots are emptied while a
/// prompt runs and are ordinary expert slots afterwards.  Sized by a dry pass of the same alloc_scratch.
std::string Forward::Impl::attach_prefill() {
    if (!split || !big.empty()) return {};
    const std::vector<mtl::Buffer*> ps = scratch_ptrs();
    std::vector<mtl::Buffer> dec;
    for (mtl::Buffer* b : ps) dec.push_back(*b);
    auto put = [&](const std::vector<mtl::Buffer>& v) { for (size_t i = 0; i < ps.size(); ++i) *ps[i] = v[i]; };
    constexpr size_t pg = 16384;
    auto round = [](size_t n) { return (std::max<size_t>(n, 1) + pg - 1) / pg * pg; };
    size_t need = 0;
    alloc_scratch(tcap, asub, msub, [&](size_t n) { need += round(n); return mtl::Buffer(); });
    uint8_t* at = m->stream.region(need);
    if (at == nullptr) { put(dec); return "no memory for the prompt's scratch"; }
    uint8_t* const end = at + need;
    alloc_scratch(tcap, asub, msub, [&](size_t n) {
        const mtl::Buffer b = cx->wrap(at, round(n));
        at += round(n);
        return b;
    });
    for (mtl::Buffer* b : ps) big.push_back(*b);
    put(dec);
    return at == end ? std::string() : "the prompt's scratch was not laid out as it was sized";
}
void Forward::Impl::swap_scratch() {
    const std::vector<mtl::Buffer*> ps = scratch_ptrs();
    for (size_t i = 0; i < ps.size(); ++i) std::swap(*ps[i], big[i]);
    big_in = !big_in;
}

void Forward::Impl::free_buffers() {
    if (cx == nullptr) return;
    if (split && big_in) swap_scratch();
    for (mtl::Buffer* bp : scratch_ptrs()) {
        if (bp != nullptr && bp->handle != nullptr) cx->free(*bp);
    }
    for (mtl::Buffer& b : big) {
        if (b.handle != nullptr) cx->free(b);
    }
    big.clear();
    mtl::Buffer* owned[] = {
        &kv, &idxc, &dense_pooled, &pool32, &v2_vplan, &v2_dec_hh, &v2_const_buf,
        &v3_mla_ws, &v3_hc_part, &stats_ids, &stats_rw, &plan, &plan_b, &rms_part,
        &moe_ind, &pplan, &mm_tiles, &mm_ind, &logits_b, &argmax_b, &dfly_sel,
        &dfly_nsel, &badflag, &mut_sinks, &mut_zero, &h_mixes, &h_cur, &h_rnorm,
        &masked_bias
    };
    for (mtl::Buffer* bp : owned) {
        if (bp != nullptr && bp->handle != nullptr) cx->free(*bp);
    }
}

std::string Forward::Impl::alloc() {
    // Tm is the widest run the scratch must hold: a decode window (8) with prefill off, the chunk size with it on.
    // Three stages are allocated for their SUB-BATCH instead, because at Tm = 1024 they are what does not fit:
    // the score rows (537 GB), the MoE's entry-indexed buffers (635 MB) and the logits (495 MB) - see forward.h.
    // HY4_FLASH_SCRATCH_SPLIT (default on): with a prefill chunk, only the DECODE scratch is allocated here; the prompt's
    // (1.47 GB at 1024 positions) goes into a region of the expert arena while a prompt runs (attach_prefill).
    split = !m->resident_uma && tcap > Forward::kMaxWindow && scratch_split_on();
    // F9 RELEASE BLOCKER FIX:
    // When streaming experts (!m->resident_uma), run_graph_seg splits each layer across MULTIPLE compute encoders
    // separated by host-signaled MTLSharedEvents (resident half vs late half). Metal does NOT order hazards across
    // encoders for MTLResourceHazardTrackingModeUntracked buffers, so streaming MUST use tracked shared buffers!
    // On ResidentUmaArena (m->resident_uma == true), every decode/prefill CB runs in ONE single concurrent encoder
    // with explicit memoryBarrierWithScope:MTLBarrierScopeBuffers, where untracked scratch is 100% hazard-safe!
    scratch_tracked = !m->resident_uma;
    if (const char* ft = std::getenv("STRATA_METAL_FORCE_TRACKED"); ft != nullptr && *ft != '\0' && std::atoi(ft) != 0)
        scratch_tracked = true;

    std::string oom_err;
    auto try_buf = [&](size_t bytes, bool tracked, const char* what) -> mtl::Buffer {
        if (!oom_err.empty()) return mtl::Buffer{};
        mtl::Buffer b = cx->try_alloc(bytes, tracked);
        if (b.handle == nullptr) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "Metal OOM: failed allocating %.1f MiB for %s (ctx=%d, prefill_chunk=%d)",
                          (double) bytes / (1024.0 * 1024.0), what, ctx, pf.chunk);
            oom_err = msg;
        }
        return b;
    };
    auto alloc_scr = [&](size_t n) { return try_buf(n, scratch_tracked, "scratch"); };
    if (split) alloc_scratch(Forward::kMaxWindow, Forward::kMaxWindow, Forward::kMaxWindow, alloc_scr);
    else alloc_scratch(tcap, asub, msub, alloc_scr);
    auto f32 = [&](size_t n) { return try_buf(4 * n, true, "f32_state"); };
    auto trk = [&](size_t n, const char* w) { return try_buf(n, true, w); };
    auto scr = [&](size_t n, const char* w) { return try_buf(n, scratch_tracked, w); };

    size_t idx_blocks = 0;
    for (const BW& b : blk)
        if (b.has_indexer) ++idx_blocks;
    kv = trk(2 * kv_total, "kv_cache");
    idxc = trk(2 * idx_blocks * (size_t) ctx * (size_t) idxc_cols * (size_t) idx_dim, "indexer_cache");
    const size_t n_pool_max = (size_t) ctx / (size_t) idx_kpool + 1;
    n_pool_max_ = n_pool_max;
    if (v2_use_dense_idx) {
        // +64 trailing safe padding pools so hy4_v4_idx_score_pf_mpp 64-pool edge tiles never OOB.
        dense_pooled = trk(2 * (idx_blocks * n_pool_max + 64ull) * (size_t) idx_dim, "dense_pooled_idx");
    }
    pool32 = f32(v2_use_dense_idx ? 16ull : (n_pool_max * (size_t) idx_dim));
    v2_vplan = scr(4 * (size_t) kV2VpInts, "v2_vplan");
    v2_dec_hh = scr(2ull * (size_t) Forward::kMaxWindow * (size_t) topk * (size_t) expert_ff, "v2_dec_hh");
    if (v3_use_mla) {
        v3_mla_ws = scr(4ull * (size_t) Forward::kMaxWindow * (size_t) max_heads *
                        (size_t) kV3MlaMaxSplits * (size_t) kV3MlaWsStride, "v3_mla_ws");
    }
    if (v3_use_hcp) {
        v3_hc_part = scr(4ull * (size_t) Forward::kMaxWindow * (size_t) kV3HcParts *
                         (size_t) kV3HcPartStride, "v3_hc_part");
    }
    if (oom_err.empty()) build_v2_const_buf();
    const int32_t n_trunk_ord_alloc = std::max(1, m->geo.n_expert_ordinals() - m->geo.n_mtp_blocks);
    exp_stats.init(n_trunk_ord_alloc, n_experts, topk);
    stats_ids = trk(4ull * (size_t) n_trunk_ord_alloc * (size_t) Forward::kMaxWindow * (size_t) topk, "stats_ids");
    stats_rw = trk(4ull * (size_t) n_trunk_ord_alloc * (size_t) Forward::kMaxWindow * (size_t) topk, "stats_rw");
    slots.layout((uint32_t) Forward::kMaxWindow, (uint32_t) topk, kMaxArenaChunks, (uint32_t) n_experts);
    plan = trk(4 * slots.buf.size(), "moe_plan");
    plan_b = trk(4 * slots.buf.size(), "moe_plan_b");
    rms_part = scr(4 * 8 * Forward::kMaxWindow, "rms_part");
    moe_ind = trk(4 * 3 * 2 * (size_t) kMaxArenaChunks * 2, "moe_ind");
    moe_gx.assign((size_t) std::max<int>(m->stream.n_layers(), (int) m->experts.size()), {0u, 0u});

    if (tcap > Forward::kMaxWindow && !v2_use_gpu_route) {
        pslots.layout((uint32_t) tcap, (uint32_t) topk, kMaxArenaChunks, (uint32_t) n_experts, (uint32_t) msub);
        pplan = trk(4 * pslots.buf.size(), "pf_moe_plan");
        if (moe_mm_mode() != MoeMm::Off) {
            // the tile lists and their grids: (sub-batch, chunk), worst case tiles each, (x, y, z) per kind
            const strata::hy4_flash::MoeMmTile mmt = moe_mm_tile(moe_mm_mode(), use_mpp);
            const int tm = mmt.tm;
            mm_cap = MoeMmF32::tile_cap(pslots.g_max, pslots.n_entry, tm);
            mm_slots = pslots.subs_for((uint32_t) tcap) * pslots.n_chunk;
            mm_tiles = trk(4ull * 2 * mm_cap * mm_slots, "mm_tiles");
            mm_ind = trk(4ull * 3 * 2 * mm_slots, "mm_ind");
            mm_gx.assign((size_t) m->stream.n_layers(), {0u, 0u});
            const size_t ent = (size_t) msub * topk;
            const double plane = 4.0 * (double) strata_hy4_flash_metal::xprep_floats((uint32_t) expert_ff, (uint32_t) ent);
            const size_t shipped_ent = (size_t) std::min(msub, pf.moe_sub) * topk;
            const double shipped = (double) (shipped_ent * (expert_ff + latent) * 4) +
                                   4.0 * (double) strata_hy4_flash_metal::xprep_floats((uint32_t) expert_ff,
                                                                           (uint32_t) shipped_ent) +
                                   4.0 * (double) strata_hy4_flash_metal::xprep_floats((uint32_t) latent,
                                                                           (uint32_t) std::min(msub, pf.moe_sub));
            const double mine = (double) (ent * (expert_ff + latent) * 4) + (double) (mm_tiles.bytes + mm_ind.bytes);
            const std::string saved =
                mm_all ? "; no prompt-sized prepared planes (" + std::to_string((long) (plane / 1e6)) +
                             " MB of h plane not allocated), prompt MoE scratch " +
                             std::to_string((long) ((mine - shipped) / 1e6)) + " MB against the GEMVs at sub-batch " +
                             std::to_string(std::min(msub, pf.moe_sub))
                       : " (a layer the GEMM does not cover keeps the GEMV sub-batch)";
            std::fprintf(stderr,
                         "  prefill moe    grouped GEMM %s (%s): tile %dx%dx%d, sub-batch %d of %d, %u tiles a (sub-batch, "
                         "chunk) list\n                 scratch h %.0f + ye %.0f MB, lists + grids %.2f MB%s\n",
                        strata_hy4_flash_metal::prefill_moe_mm_name(), use_mpp ? "Metal4 MPP" : "simdgroup_matrix",
                        tm, mmt.tn, mmt.tk, msub, tcap, mm_cap,
                        (double) (ent * expert_ff * 4) / 1e6, (double) (ent * latent * 4) / 1e6,
                        (double) (mm_tiles.bytes + mm_ind.bytes) / 1e6,
                        saved.c_str());
        }
    }
    logits_b = f32((size_t) hsub * vocab);
    argmax_b = trk(4 * (size_t) hsub, "argmax_b");
    last_log.assign((size_t) vocab, 0.0f);
    last_hid.assign((size_t) n_embd, 0.0f);
    dfly_sel = trk(4ull * 5 * (size_t) Forward::kMaxWindow * (size_t) Forward::kSelCap, "dfly_sel");
    dfly_nsel = trk(4ull * 5 * (size_t) Forward::kMaxWindow, "dfly_nsel");
    badflag = trk(16, "badflag");
    mut_sinks = f32((size_t) max_heads);
    mut_zero = f32((size_t) idx_kpool * (size_t) idx_dim);
    h_mixes = f32((size_t) hsub * hc);
    h_cur = f32((size_t) hsub * n_embd);
    h_rnorm = f32((size_t) hsub * n_embd);
    if (!oom_err.empty()) {
        free_buffers();
        return oom_err;
    }
    for (int i = 0; i < max_heads; ++i) mut_sinks.as<float>()[i] = -INFINITY;
    return {};
}

// ---- one block -----------------------------------------------------------------------------------------------------
void Forward::Impl::encode_block(std::vector<mtl::Dispatch>& ds, std::vector<int>& cuts, const BW& b,
                                 const mtl::Buffer& x_in, const mtl::Buffer& out, int T, bool want_dump) {
    const uint32_t uT = (uint32_t) T;
    const uint32_t H = (uint32_t) b.heads;
    const mtl::Buffer* resid = &x_in;

    // ---- Engram, BEFORE the attention pre-mix
    if (b.engram_table >= 0) {
        const int cols = m->geo.engram_heads;
        const int eslot = engram_slot(b, T);
        {
            mtl::Dispatch d;
            d.p = &p_eng_rows;
            EngramRowArgs a{(uint32_t) m->geo.engram_head_dim, (uint32_t) cols, m->engram_row_bytes,
                            (uint32_t) m->geo.engram_lookup_dim(), kEngramEps, m->engram_type};
            d.args = {mtl::Arg::B(eng_rows[eslot]), mtl::Arg::B(m->dense, b.t[W_E_LOOK]->offset),
                      mtl::Arg::B(eng_valid[eslot]), mtl::Arg::B(eng_r), mtl::Arg::V(a)};
            d.grid[0] = uT * (uint32_t) cols;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_flash_engram_rows");
            ds.push_back(d);
        }
        const gguf::Tensor* ekv = b.t[W_E_KV];
        gv_big(ekv).append(ds, m->dense, ekv->offset, eng_r, (uint32_t) m->geo.engram_lookup_dim(), eng_kv,
                           (uint32_t) ((hc + 1) * n_embd), 0, uT);
        {
            ElemArgs a{(uint32_t) ((hc + 1) * n_embd), (uint32_t) ((hc + 1) * n_embd), 0,
                       (uint32_t) ((hc + 1) * n_embd)};
            elem(ds, p_add_row,
                 {mtl::Arg::B(eng_kv), mtl::Arg::B(m->dense, b.t[W_E_KVB]->offset), mtl::Arg::B(eng_kv),
                  mtl::Arg::V(a)},
                 a.n, T, "hy4_flash_add_row");
        }
        EngramArgs ea{(uint32_t) n_embd, (uint32_t) hc, (uint32_t) hcw, (uint32_t) ((hc + 1) * n_embd),
                      std::sqrt((float) n_embd), kEngramEps};
        {
            mtl::Dispatch d;
            d.p = &p_eng_gate;
            d.args = {mtl::Arg::B(x_in), mtl::Arg::B(eng_kv), mtl::Arg::B(m->dense, b.t[W_E_GATE]->offset),
                      mtl::Arg::B(eng_dot), mtl::Arg::B(eng_gate), mtl::Arg::V(ea)};
            d.grid[0] = (uint32_t) hc;
            d.grid[1] = uT;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_flash_engram_gate");
            ds.push_back(d);
        }
        {
            mtl::Dispatch d;
            d.p = &p_eng_delta;
            d.args = {mtl::Arg::B(x_in), mtl::Arg::B(eng_kv), mtl::Arg::B(m->dense, b.t[W_E_GAMMA]->offset),
                      mtl::Arg::B(m->dense, b.t[W_E_HCS]->offset), mtl::Arg::B(eng_gate), mtl::Arg::B(eng_any[eslot]),
                      mtl::Arg::B(eng_delta), mtl::Arg::B(hc_eng), mtl::Arg::V(ea)};
            d.grid[0] = (uint32_t) hc;
            d.grid[1] = uT;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_flash_engram_delta");
            ds.push_back(d);
        }
        resid = &hc_eng;
    }

    // ---- attention pre-mix + MLA
    const gguf::Tensor* qa = b.t[W_Q_A];
    const gguf::Tensor* kva = b.t[W_KV_A];
    const gguf::Tensor* ag = b.t[W_AGATE];
    const DenseGemvF32& d_qa = gv_big(qa);
    const DenseGemvF32& d_kva = gv_big(kva);
    const DenseGemvF32& d_ag = gv_big(ag);
    const bool anorm_f16 = (T > Forward::kMaxWindow)
                               ? (d_qa.has_v2_prefill() && d_kva.has_v2_prefill() && d_ag.has_v2_prefill())
                               : (d_qa.has_v2_gemv16() && d_kva.has_v2_gemv16() && d_ag.has_v2_gemv16());
    const bool anorm_h_ready = hc_pre(ds, b, *resid, 0, T, b.t[W_ATTN_NORM], &anorm, eps,
                                      anorm_f16 ? &anorm_h : nullptr, want_dump);
    if (anorm_f16 && !anorm_h_ready) act_f16(ds, anorm, anorm_h, uT * (uint32_t) n_embd);
    if (anorm_f16) d_qa.append_f16x(ds, m->dense, qa->offset, anorm_h, (uint32_t) n_embd, q_resid,
                                    (uint32_t) m->geo.q_lora_rank, 0, uT);
    else d_qa.append(ds, m->dense, qa->offset, anorm, (uint32_t) n_embd, q_resid, (uint32_t) m->geo.q_lora_rank, 0, uT);
    const gguf::Tensor* qbw = b.t[W_Q_B];
    const DenseGemvF32& d_qb = gv_big(qbw);
    const bool qb_f16 = v3_use_hcp && !want_dump &&
                        ((T > Forward::kMaxWindow) ? d_qb.has_v2_prefill() : d_qb.has_v2_gemv16()) &&
                        (size_t) T * (size_t) m->geo.q_lora_rank * 2ull <= v2_act_h.bytes;
    if (qb_f16) {
        // Dual FP32 + FP16 q_a_norm: keeps FP32 q_resid for sparse indexer while skipping act_f16 before q_b!
        Hy4V3RmsF16Args ra{(uint32_t) m->geo.q_lora_rank, (uint32_t) m->geo.q_lora_rank,
                           (uint32_t) m->geo.q_lora_rank, (uint32_t) m->geo.q_lora_rank, eps,
                           (b.has_indexer ? 1u : 0u) | 2u | 4u};
        mtl::Dispatch d;
        d.p = &p_v3_rms_f16;
        d.args = {mtl::Arg::B(q_resid), mtl::Arg::B(m->dense, b.t[W_Q_A_NORM]->offset), mtl::Arg::B(q_resid),
                  mtl::Arg::B(v2_act_h), mtl::Arg::V(ra)};
        d.grid[0] = uT;
        d.tg[0] = 256;
        mtl::require_fit(d, "hy4_v3_rmsnorm_f16 (q_a_norm)");
        ds.push_back(d);
        d_qb.append_f16x(ds, m->dense, qbw->offset, v2_act_h, (uint32_t) m->geo.q_lora_rank, qb, H * (uint32_t) qk, 0, uT);
    } else {
        rms(ds, q_resid, 0, (uint32_t) m->geo.q_lora_rank, b.t[W_Q_A_NORM], q_resid, 0,
            (uint32_t) m->geo.q_lora_rank, (uint32_t) m->geo.q_lora_rank, T, eps);
        d_qb.append(ds, m->dense, qbw->offset, q_resid, (uint32_t) m->geo.q_lora_rank, qb, H * (uint32_t) qk, 0, uT);
    }
    const gguf::Tensor* kb = b.t[W_K_B];
    const gguf::Tensor* vb = b.t[W_V_B];
    const gguf::Tensor* ao = b.t[W_AOUT];
    const DenseGemvF32& d_ao = gv_big(ao);
    const uint32_t nope = (uint32_t) (qk - rope_dim);
    const size_t kb_head = (size_t) kv_lora * hy4q::row_bytes(kb->type, (int) nope);
    const size_t vb_head = (size_t) v_mla * hy4q::row_bytes(vb->type, kv_lora);
    const uint32_t hv_n = H * (uint32_t) v_mla;

    // Shared key projection & KV cache staging (needed identically by both Unabsorbed SWA and Absorbed MLA)
    if (anorm_f16) d_kva.append_f16x(ds, m->dense, kva->offset, anorm_h, (uint32_t) n_embd, kvp, (uint32_t) kv_w, 0, uT);
    else d_kva.append(ds, m->dense, kva->offset, anorm, (uint32_t) n_embd, kvp, (uint32_t) kv_w, 0, uT);
    const bool use_swa_stage = b.kv_ring > 0 && T > Forward::kMaxWindow;
    const int swa_win = m->geo.sliding_window + (mut.swa_plus1 || (pf.probe == 3 && pr_in_chunk) ? 1 : 0);
    const int swa_prev = use_swa_stage ? std::min(p0, swa_win) : 0;
    const int swa_stage_base = p0 - swa_prev;
    if (use_swa_stage && swa_prev > 0) {
        SwaCopyArgs sc_in{(uint32_t) kv_w, b.kv_ring, (uint32_t) swa_stage_base, (uint32_t) swa_prev};
        elem(ds, p_swa_load, {mtl::Arg::B(kv, 2 * (size_t) b.kv_off), mtl::Arg::B(swa_stage), mtl::Arg::V(sc_in)},
             (uint32_t) kv_w, swa_prev, "hy4_flash_swa_ring_load");
    }
    // rope on the tail, rms on the latent, both stores: one dispatch
    {
        mtl::Dispatch d;
        const bool mr = images();
        d.p = mr ? &p_kv_finish_mrope : &p_kv_finish;
        const bool ring_write = b.kv_ring > 0 && !use_swa_stage;
        KvFinishArgs a{(uint32_t) kv_lora, (uint32_t) rope_dim, (uint32_t) kv_w, (uint32_t) kv_lora, eps,
                       b.tscale, mr ? rope_plane() : 0u, mr ? (uint32_t) img_mlen1 : 0u,
                       mr ? (uint32_t) img_mlen2 : 0u, ring_write ? b.kv_ring : 0u,
                       ring_write ? (uint32_t) p0 : 0u};
        const mtl::Arg cache_arg =
            use_swa_stage ? mtl::Arg::B(swa_stage, 2 * (size_t) swa_prev * (size_t) kv_w)
                          : (ring_write ? mtl::Arg::B(kv, 2 * (size_t) b.kv_off)
                                        : mtl::Arg::B(kv, 2 * ((size_t) b.kv_off + (size_t) p0 * (size_t) kv_w)));
        d.args = {mtl::Arg::B(kvp), mtl::Arg::B(m->dense, b.t[W_KV_A_NORM]->offset), mtl::Arg::B(kvn),
                  cache_arg, mtl::Arg::B(mr ? rope_pos : pos_b), mtl::Arg::B(badflag), mtl::Arg::V(a)};
        d.grid[0] = uT;
        d.tg[0] = 256;
        mtl::require_fit(d, "hy4_flash_kv_finish");
        if (patch_rec != nullptr) {
            const uint32_t di = (uint32_t) ds.size();
            if (ring_write) {
                patch_rec->push_back({di, 6, (uint8_t) offsetof(KvFinishArgs, p0), sizeof(uint32_t),
                                      v2::PatchKind::kInlineBytes, kPatchSwaP0});
            } else {
                patch_rec->push_back({di, 3, 0, 0, v2::PatchKind::kBufferOffset, kPatchSparseKvBase + (uint32_t) b.id});
            }
        }
        ds.push_back(d);
    }
    if (want_dump) {   // the reference's k_pe node; nothing else reads kpe
        ElemArgs a{(uint32_t) rope_dim, (uint32_t) kv_w, 0, (uint32_t) rope_dim};
        elem(ds, p_copy, {mtl::Arg::B(kvp, 4 * (size_t) kv_lora), mtl::Arg::B(kpe), mtl::Arg::V(a)}, a.n, T,
             "hy4_flash_copy_f32 (k_pe dump)");
    }

    // Check eligibility for v4 Unabsorbed SWA Flash-MLA Prefill (2.125x less math + eliminates q_abs, v_up, gate_mul!)
    const uint32_t unabs_t_pad = ((uT + 31u) / 32u) * 32u;
    const uint32_t unabs_S = use_swa_stage ? (uint32_t) (swa_prev + T) : (uint32_t) (p0 + T);
    const uint32_t unabs_s_pad = ((unabs_S + 127u) / 128u) * 128u;
    const auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
    const size_t off_wkb = 0ull;
    const size_t off_wvb = align256(off_wkb + (size_t) H * 192ull * 512ull * 2ull);
    const size_t off_ckv = align256(off_wvb + (size_t) H * 256ull * 512ull * 2ull);
    const size_t off_kpe = align256(off_ckv + (size_t) unabs_s_pad * 512ull * 2ull);
    const size_t need_gated = off_kpe + (size_t) unabs_s_pad * 64ull * 2ull;
    const bool use_unabs_swa =
        v4_use_unabs_swa && !want_dump && T > Forward::kMaxWindow && b.sliding && !b.has_indexer && pf_mma_ok &&
        kv_w == 576 && kv_lora == 512 && qk == 256 && v_mla == 256 && rope_dim == 64 && (H % 16u == 0u) &&
        v3_hc_supports(kb->type) && strata_hy4_flash_metal::dense_mm_supports(vb->type) && d_ao.has_v2_prefill() &&
        (size_t) H * (size_t) unabs_t_pad * 256ull * 2ull <= Q.bytes &&
        (size_t) H * (size_t) unabs_s_pad * 192ull * 2ull <= attn_o.bytes &&
        (size_t) H * (size_t) unabs_s_pad * 256ull * 2ull <= kqv.bytes &&
        need_gated <= gated.bytes && (size_t) T * (size_t) hv_n * 2ull <= v2_act_h.bytes;

    if (use_unabs_swa) {
        // Compute attn_gate early so gproj is ready for the fused sigmoid(gproj) epilogue!
        if (anorm_f16) d_ag.append_f16x(ds, m->dense, ag->offset, anorm_h, (uint32_t) n_embd, gproj, hv_n, 0, uT);
        else d_ag.append(ds, m->dense, ag->offset, anorm, (uint32_t) n_embd, gproj, hv_n, 0, uT);

        // 1. Fused RoPE/M-RoPE + FP32->FP16 head-major transpose qb -> Q (Q_hm[H, T_pad, 256])
        {
            const bool mr = images();
            Hy4V4QbHmArgs qa{uT, unabs_t_pad, H, (uint32_t) qk, (uint32_t) rope_dim, b.tscale,
                             mr ? rope_plane() : 0u, mr ? (uint32_t) img_mlen1 : 0u, mr ? (uint32_t) img_mlen2 : 0u};
            mtl::Dispatch d;
            d.p = mr ? &p_v4_qb_hm_mrope : &p_v4_qb_hm;
            d.args = {mtl::Arg::B(qb), mtl::Arg::B(Q), mtl::Arg::B(mr ? rope_pos : pos_b), mtl::Arg::V(qa)};
            d.grid[0] = unabs_t_pad;
            d.grid[1] = H;
            d.tg[0] = 128;
            mtl::require_fit(d, "hy4_v4_qb_rope_to_hm_f16");
            ds.push_back(d);
        }
        // 2. Pack zero-padded c_kv[S_pad, 512] + k_pe[S_pad, 64] inside `gated`
        const size_t at_unabs_prep = ds.size();
        {
            Hy4V4PackKvArgs pa{unabs_S, unabs_s_pad, (uint32_t) kv_w};
            const mtl::Arg kv_src = use_swa_stage ? mtl::Arg::B(swa_stage) : mtl::Arg::B(kv, 2 * (size_t) b.kv_off);
            mtl::Dispatch d;
            d.p = &p_v4_pack_kv;
            d.args = {kv_src, mtl::Arg::B(gated, off_ckv), mtl::Arg::B(gated, off_kpe), mtl::Arg::V(pa)};
            d.grid[0] = unabs_s_pad;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_v4_pack_kv_pad");
            ds.push_back(d);
        }
        // 3. Dequantize+transpose W_K_B -> gated+off_wkb, and dequantize W_V_B -> gated+off_wvb (disjoint slices of `gated`)
        {
            Hy4V4DqTransKbArgs ta{H, (uint32_t) kv_lora, nope, (uint32_t) hy4q::row_bytes(kb->type, (int) nope),
                                  (uint32_t) kb_head};
            mtl::Dispatch d;
            d.p = &v4_dq_tkb_pipe(kb->type);
            d.args = {mtl::Arg::B(m->dense, kb->offset), mtl::Arg::B(gated, off_wkb), mtl::Arg::V(ta)};
            d.grid[0] = (uint32_t) kv_lora / 16u;
            d.grid[1] = nope / 16u;
            d.grid[2] = H;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_v4_dq_transpose_kb");
            ds.push_back(d);
        }
        {
            V2DqArgs da{(uint32_t) kv_lora, hv_n, (uint32_t) hy4q::row_bytes(vb->type, kv_lora), (uint32_t) kv_lora};
            mtl::Dispatch d;
            d.p = &v4_dq_f16_pipe(vb->type);
            d.args = {mtl::Arg::B(m->dense, vb->offset), mtl::Arg::B(gated, off_wvb), mtl::Arg::V(da)};
            d.grid[0] = ((((uint32_t) kv_lora / 32u) * 4u) + 63u) / 64u;
            d.grid[1] = hv_n;
            d.tg[0] = 64;
            mtl::require_fit(d, "hy4_v2_dq_f16 (unabs vb)");
            ds.push_back(d);
        }
        relax_after(ds, at_unabs_prep, kOverlapGemvSplit);
        // 4. Batched Head-Major GEMMs: K_nope_hm -> attn_o, V_hm -> kqv (independent outputs!)
        const size_t at_unabs_gemm = ds.size();
        {
            Hy4V4BatchedGemmArgs ka{(int32_t) unabs_s_pad, 192, 512, 192, 192ull * 512ull,
                                    (uint64_t) unabs_s_pad * 192ull};
            mtl::Dispatch d;
            d.p = use_mpp ? &p_v4_bgemm_mpp_64 : &p_v4_bgemm_m3;
            d.args = {mtl::Arg::B(gated, off_ckv), mtl::Arg::B(gated, off_wkb), mtl::Arg::B(attn_o), mtl::Arg::V(ka)};
            d.grid[0] = 192u / 64u;
            d.grid[1] = (unabs_s_pad + 63u) / 64u;
            d.grid[2] = H;
            d.tg[0] = 128;
            mtl::require_fit(d, "hy4_v4_bgemm_hm (K_nope)");
            ds.push_back(d);
        }
        {
            Hy4V4BatchedGemmArgs va{(int32_t) unabs_s_pad, 256, 512, 256, 256ull * 512ull,
                                    (uint64_t) unabs_s_pad * 256ull};
            mtl::Dispatch d;
            d.p = use_mpp ? &p_v4_bgemm_mpp_128 : &p_v4_bgemm_m3;
            d.args = {mtl::Arg::B(gated, off_ckv), mtl::Arg::B(gated, off_wvb), mtl::Arg::B(kqv), mtl::Arg::V(va)};
            d.grid[0] = use_mpp ? (256u / 128u) : (256u / 64u);
            d.grid[1] = (unabs_s_pad + 63u) / 64u;
            d.grid[2] = H;
            d.tg[0] = 128;
            mtl::require_fit(d, "hy4_v4_bgemm_hm (V)");
            ds.push_back(d);
        }
        relax_after(ds, at_unabs_gemm, kOverlapGemvSplit);
        // 5. Q-Blocked Unabsorbed SWA Flash-MLA + fused sigmoid(gproj) -> v2_act_h!
        {
            Hy4V4UnabsSwaArgs ua{uT, unabs_t_pad, H, use_swa_stage ? (uint32_t) swa_prev : (uint32_t) p0,
                                 unabs_S, unabs_s_pad, (uint32_t) swa_win, 1.0f / std::sqrt((float) qk)};
            const mtl::Arg sinks_arg = mut.no_sinks ? mtl::Arg::B(mut_sinks) : mtl::Arg::B(m->dense, b.t[W_SINKS]->offset);
            mtl::Dispatch d;
            d.p = use_mpp ? &p_v4_unabs_swa_mpp : &p_v4_unabs_swa_m3;
            d.args = {mtl::Arg::B(Q), mtl::Arg::B(attn_o), mtl::Arg::B(gated, off_kpe), mtl::Arg::B(kqv),
                      sinks_arg, mtl::Arg::B(gproj), mtl::Arg::B(v2_act_h), mtl::Arg::V(ua)};
            d.grid[0] = use_mpp ? ((uT + 31u) / 32u) : ((uT + 15u) / 16u);
            d.grid[1] = H;
            d.tg[0] = use_mpp ? 128u : 256u;
            mtl::require_fit(d, use_mpp ? "hy4_v4_unabs_swa_mpp" : "hy4_v4_unabs_swa_m3");
            ds.push_back(d);
            v2_stats.v4_unabs_swa_hits.fetch_add(1, std::memory_order_relaxed);
        }
        // 6. Commit tail of swa_stage back into ring buffer + attn_output directly from v2_act_h!
        if (use_swa_stage) {
            const int keep = std::min(T, (int) b.kv_ring);
            const int keep_pos = p0 + T - keep;
            const size_t stage_off = (size_t) (keep_pos - swa_stage_base) * (size_t) kv_w;
            SwaCopyArgs sc_out{(uint32_t) kv_w, b.kv_ring, (uint32_t) keep_pos, (uint32_t) keep};
            elem(ds, p_swa_store,
                 {mtl::Arg::B(swa_stage, 2 * stage_off), mtl::Arg::B(kv, 2 * (size_t) b.kv_off), mtl::Arg::V(sc_out)},
                 (uint32_t) kv_w, keep, "hy4_flash_swa_ring_store");
        }
        d_ao.append_f16x(ds, m->dense, ao->offset, v2_act_h, hv_n, attn_y, (uint32_t) n_embd, 0, uT);
        post_norm_hc_post(ds, attn_y, b.t[W_POST_ATTN], attn_out, *resid, post_a, hc_mid, T, want_dump);
    } else {
    rope(ds, qb, H, (uint32_t) qk, (uint32_t) (qk - rope_dim), H * (uint32_t) qk, b.tscale, T);
    // q_abs = wk_b[h] . q_nope[h], every head in one dispatch (grid.y = head, bitwise the per-head dispatches it
    // replaces - gemv.metal's note on function constants 10-12); then the rotated tail is copied in beside it
    gvh(kb->type, nope, (uint32_t) kv_lora, GemvHeads{(uint32_t) kb_head, (uint32_t) qk, (uint32_t) kv_w})
        .append_heads(ds, m->dense, kb->offset, qb, H * (uint32_t) qk, Q, H * (uint32_t) kv_w, 0, uT, H);
    const DenseGemvF32& d_vb =
        gvh(vb->type, (uint32_t) kv_lora, (uint32_t) v_mla,
            GemvHeads{(uint32_t) vb_head, (uint32_t) kv_lora, (uint32_t) v_mla});
    const bool use_v4_dsa_mpp =
        v4_use_dsa_mpp && use_mpp && !want_dump && T > Forward::kMaxWindow && b.has_indexer && pf_mma_ok &&
        kv_w == 576 && kv_lora == 512 && (H % 16u == 0u) && d_vb.has_v2_prefill() &&
        (size_t) T * (size_t) H * (size_t) kv_w * 2ull <= attn_o.bytes &&
        (size_t) T * (size_t) H * (size_t) kv_lora * 2ull <= v2_act_h.bytes;
    if (use_v4_dsa_mpp) {
        Hy4V4QPackDsaArgs qa{H, (uint32_t) qk, nope, (uint32_t) kv_lora, (uint32_t) kv_w};
        mtl::Dispatch d;
        d.p = &p_v4_q_pack_dsa;
        d.args = {mtl::Arg::B(Q), mtl::Arg::B(qb), mtl::Arg::B(attn_o), mtl::Arg::V(qa)};
        d.grid[0] = H;
        d.grid[1] = uT;
        d.tg[0] = 256;
        mtl::require_fit(d, "hy4_v4_q_pack_dsa_f16");
        ds.push_back(d);
    } else {
        ElemArgs a{(uint32_t) rope_dim, (uint32_t) qk, 0, (uint32_t) kv_w};
        elem(ds, p_copy,
             {mtl::Arg::B(qb, 4 * (size_t) nope), mtl::Arg::B(Q, 4 * (size_t) kv_lora), mtl::Arg::V(a)}, a.n,
             T * (int) H, "hy4_flash_copy_f32 (q_pe)");
        if (want_dump) {
            ElemArgs a2{(uint32_t) rope_dim, (uint32_t) qk, 0, (uint32_t) rope_dim};
            elem(ds, p_copy, {mtl::Arg::B(qb, 4 * (size_t) nope), mtl::Arg::B(qpe), mtl::Arg::V(a2)}, a2.n,
                 T * (int) H, "hy4_flash_copy_f32 (q_pe dump)");
        }
    }

    // ---- the indexer, on the sparse blocks
    uint32_t n_pool = 0;
    if (b.has_indexer) {
        const gguf::Tensor* ikw = b.t[W_IK];
        gv(ikw).append(ds, m->dense, ikw->offset, anorm, (uint32_t) n_embd, ik, (uint32_t) idx_dim, 0, uT);
        rms(ds, ik, 0, (uint32_t) idx_dim, b.t[W_IK_NORM], ik, 0, (uint32_t) idx_dim, (uint32_t) idx_dim, T, eps);
        const gguf::Tensor* cv = b.t[W_ICV];
        const gguf::Tensor* cg = b.t[W_ICG];
        gv(cv).append(ds, m->dense, cv->offset, ik, (uint32_t) idx_dim, iv, (uint32_t) idx_dim, 0, uT);
        gv(cg).append(ds, m->dense, cg->offset, ik, (uint32_t) idx_dim, ig, (uint32_t) idx_dim, 0, uT);
        const size_t irow = (size_t) b.idx_off + (size_t) p0 * (size_t) idxc_cols * (size_t) idx_dim;
        ElemArgs ia{(uint32_t) idx_dim, (uint32_t) idx_dim, 0, idxc_cols * (uint32_t) idx_dim};
        if (patch_rec != nullptr)
            patch_rec->push_back({(uint32_t) ds.size(), 1, 0, 0, v2::PatchKind::kBufferOffset,
                                  kPatchIdxIvBase + (uint32_t) b.idx_slot});
        elem(ds, p_store_half, {mtl::Arg::B(iv), mtl::Arg::B(idxc, 2 * irow), mtl::Arg::V(ia), mtl::Arg::B(badflag)},
             ia.n, T, "hy4_flash_store_half (indexer value)");
        if (patch_rec != nullptr)
            patch_rec->push_back({(uint32_t) ds.size(), 1, 0, 0, v2::PatchKind::kBufferOffset,
                                  kPatchIdxIgBase + (uint32_t) b.idx_slot});
        elem(ds, p_store_half,
             {mtl::Arg::B(ig), mtl::Arg::B(idxc, 2 * (irow + (size_t) idx_dim)), mtl::Arg::V(ia),
              mtl::Arg::B(badflag)},
             ia.n, T, "hy4_flash_store_half (indexer gate)");
        // the pooled keys of every group this window completed
        const int done = pools_done[(size_t) b.idx_slot];
        const int have = (p0 + T) / idx_kpool;
        n_pool = (uint32_t) have;
        const size_t dp_off = 2ull * (size_t) b.idx_slot * n_pool_max_ * (size_t) idx_dim;
        if (have > done) {
            mtl::Dispatch d;
            KpoolArgs a{(uint32_t) idx_dim,
                        (uint32_t) idx_kpool,
                        (uint32_t) done,
                        (uint32_t) (have - done),
                        idxc_cols * (uint32_t) idx_dim,
                        idxc_cols * (uint32_t) idx_dim,
                        (uint32_t) idx_dim,
                        (uint32_t) idx_dim,
                        v2_use_dense_idx ? (uint32_t) idx_dim : (idxc_cols * (uint32_t) idx_dim * (uint32_t) idx_kpool),
                        (uint32_t) rope_dim,
                        eps,
                        b.tscale};
            if (v2_use_dense_idx) {
                d.p = &p_v2_kpool_dense;
                d.args = {mtl::Arg::B(idxc, 2 * (size_t) b.idx_off),
                          mtl::Arg::B(idxc, 2 * ((size_t) b.idx_off + (size_t) idx_dim)),
                          mut.no_ape ? mtl::Arg::B(mut_zero) : mtl::Arg::B(m->dense, b.t[W_IAPE]->offset),
                          mtl::Arg::B(m->dense, b.t[W_ICNORM]->offset),
                          mtl::Arg::B(dense_pooled, dp_off),
                          mtl::Arg::V(a)};
                if (patch_rec != nullptr)
                    patch_rec->push_back({(uint32_t) ds.size(), 5, (uint8_t) offsetof(KpoolArgs, g0),
                                          sizeof(uint32_t), v2::PatchKind::kInlineBytes, kPatchKpoolG0});
            } else {
                const size_t pool16 = (size_t) b.idx_off +
                                      (size_t) done * (size_t) idx_kpool * (size_t) idxc_cols * (size_t) idx_dim +
                                      2ull * (size_t) idx_dim;
                d.p = &p_idx_kpool;
                d.args = {mtl::Arg::B(idxc, 2 * (size_t) b.idx_off),
                          mtl::Arg::B(idxc, 2 * ((size_t) b.idx_off + (size_t) idx_dim)),
                          mut.no_ape ? mtl::Arg::B(mut_zero) : mtl::Arg::B(m->dense, b.t[W_IAPE]->offset),
                          mtl::Arg::B(m->dense, b.t[W_ICNORM]->offset),
                          mtl::Arg::B(pool32, 4 * (size_t) done * (size_t) idx_dim),
                          mtl::Arg::B(idxc, 2 * pool16),
                          mtl::Arg::V(a)};
            }
            d.grid[0] = (uint32_t) (have - done);
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_flash_indexer_kpool");
            ds.push_back(d);
        }
        const gguf::Tensor* iqb = b.t[W_IQ_B];
        if (T > Forward::kMaxWindow && !want_dump && qb_f16 && gv_big(iqb).has_v2_prefill()) {
            gv_big(iqb).append_f16x(ds, m->dense, iqb->offset, v2_act_h, (uint32_t) m->geo.q_lora_rank, iq,
                                    (uint32_t) (idx_heads * idx_dim), 0, uT);
        } else {
            gv(iqb).append(ds, m->dense, iqb->offset, q_resid, (uint32_t) m->geo.q_lora_rank, iq,
                           (uint32_t) (idx_heads * idx_dim), 0, uT);
        }
        rope(ds, iq, (uint32_t) idx_heads, (uint32_t) idx_dim, (uint32_t) (idx_dim - rope_dim),
             (uint32_t) (idx_heads * idx_dim), b.tscale, T);
        const gguf::Tensor* ip = b.t[W_IPROJ];
        gv(ip).append(ds, m->dense, ip->offset, anorm, (uint32_t) n_embd, iwraw, (uint32_t) idx_heads, 0, uT);
        {
            IdxWeightArgs a{(uint32_t) idx_heads, (uint32_t) idx_heads, (uint32_t) idx_heads,
                            std::sqrt((float) (idx_dim * idx_heads))};
            elem(ds, p_idx_w, {mtl::Arg::B(iwraw), mtl::Arg::B(iw), mtl::Arg::V(a)}, a.n, T,
                 "hy4_flash_indexer_weights");
        }
        // Indexer score + topk: v2 dense pooled T-shared score_t / FP16 score_pf + 32-split parallel topk!
        {
            const int isub = T > Forward::kMaxWindow ? std::max(1, pf.idx_sub) : T;
            const uint32_t s_stride = (uint32_t) n_pool_max_;
            const mtl::Arg pool_arg =
                v2_use_dense_idx ? mtl::Arg::B(dense_pooled, dp_off)
                                 : mtl::Arg::B(idxc, 2 * ((size_t) b.idx_off + 2ull * (size_t) idx_dim));
            const uint32_t p_stride =
                v2_use_dense_idx ? (uint32_t) idx_dim : (idxc_cols * (uint32_t) idx_dim * (uint32_t) idx_kpool);
            for (int t0 = 0; t0 < T; t0 += isub) {
                const uint32_t nt = (uint32_t) std::min(isub, T - t0);
                if (n_pool > 0) {
                    ScoreArgs a{(uint32_t) idx_dim,
                                (uint32_t) idx_heads,
                                n_pool,
                                nt,
                                (uint32_t) idx_kpool,
                                (uint32_t) (idx_heads * idx_dim),
                                p_stride,
                                (uint32_t) idx_heads,
                                s_stride};
                    mtl::Dispatch d;
                    const bool mma = pf_mma_idx_ok && T > Forward::kMaxWindow;
                    d.args = {mtl::Arg::B(iq, 4 * (size_t) t0 * (size_t) (idx_heads * idx_dim)),
                              pool_arg,
                              mtl::Arg::B(iw, 4 * (size_t) t0 * (size_t) idx_heads),
                              mtl::Arg::B(pos_b, 4 * (size_t) t0),
                              mtl::Arg::B(score),
                              mtl::Arg::V(a)};
                    if (mma && v4_use_idx_mpp && use_mpp && v2_use_dense_idx) {
                        d.p = &p_v4_idx_score_pf_mpp;
                        d.grid[0] = (n_pool + 63u) / 64u;
                        d.grid[1] = (nt + 3u) / 4u;
                        d.tg[0] = 128;
                        v2_stats.v4_idx_mpp_hits.fetch_add(1, std::memory_order_relaxed);
                    } else if (mma) {
                        d.p = v2_use_dense_idx ? &p_v2_idx_score_pf : &p_idx_score_pf;
                        d.grid[0] = (n_pool + 31u) / 32u;
                        d.grid[1] = (nt + 3u) / 4u;
                        d.tg[0] = 256;
                    } else if (v2_use_dense_idx) {
                        d.p = &p_v2_idx_score_t;
                        d.grid[0] = (n_pool + 7u) / 8u;
                        d.grid[1] = 1;
                        d.tg[0] = 256;
                        if (patch_rec != nullptr) {
                            const uint32_t di = (uint32_t) ds.size();
                            patch_rec->push_back({di, 5, (uint8_t) offsetof(ScoreArgs, n_pool), sizeof(uint32_t),
                                                  v2::PatchKind::kInlineBytes, kPatchIdxNpool});
                            patch_rec->push_back({di, 0, 0, 0, v2::PatchKind::kGridX, kPatchIdxScoreGridX});
                        }
                    } else {
                        d.p = &p_idx_score;
                        d.grid[0] = n_pool;
                        d.grid[1] = nt;
                        d.tg[0] = 256;
                    }
                    mtl::require_fit(d, "hy4_flash_indexer_score");
                    ds.push_back(d);
                    if (v2_use_dense_idx) v2_stats.indexer_v2_hits.fetch_add(1, std::memory_order_relaxed);
                }
                if (inj == nullptr || inj->sel == nullptr) {
                    if (v2_use_dense_idx && !mut.no_tail && (uint32_t) (idx_topk / idx_kpool) <= 512u) {
                        const uint32_t n_split =
                            (T <= Forward::kMaxWindow) ? cur_idx_nsplit : ((n_pool > 8192u) ? 8u : ((n_pool > 2048u) ? 4u : 1u));
                        Hy4V2TopkArgs ta{(uint32_t) idx_kpool, (uint32_t) idx_topk, n_pool, nt, s_stride,
                                         (uint32_t) Forward::kSelCap, n_split, 512u};
                        {
                            mtl::Dispatch d;
                            d.p = &p_v2_idx_topk_part;
                            d.args = {mtl::Arg::B(score), mtl::Arg::B(pos_b, 4 * (size_t) t0),
                                      mtl::Arg::B(v2_topk_cand), mtl::Arg::B(v2_topk_ccnt), mtl::Arg::V(ta)};
                            d.grid[0] = n_split;
                            d.grid[1] = nt;
                            d.tg[0] = 512;
                            mtl::require_fit(d, "hy4_v2_indexer_topk_part");
                            if (patch_rec != nullptr)
                                patch_rec->push_back({(uint32_t) ds.size(), 4, (uint8_t) offsetof(Hy4V2TopkArgs, n_pool),
                                                      sizeof(uint32_t), v2::PatchKind::kInlineBytes, kPatchIdxNpool});
                            ds.push_back(d);
                        }
                        {
                            mtl::Dispatch d;
                            d.p = &p_v2_idx_topk_merge;
                            d.args = {mtl::Arg::B(score), mtl::Arg::B(pos_b, 4 * (size_t) t0),
                                      mtl::Arg::B(v2_topk_cand), mtl::Arg::B(v2_topk_ccnt),
                                      mtl::Arg::B(sel, 4 * (size_t) t0 * (size_t) Forward::kSelCap),
                                      mtl::Arg::B(nsel, 4 * (size_t) t0), mtl::Arg::V(ta)};
                            d.grid[0] = nt;
                            d.tg[0] = 512;
                            mtl::require_fit(d, "hy4_v2_indexer_topk_merge");
                            if (patch_rec != nullptr)
                                patch_rec->push_back({(uint32_t) ds.size(), 6, (uint8_t) offsetof(Hy4V2TopkArgs, n_pool),
                                                      sizeof(uint32_t), v2::PatchKind::kInlineBytes, kPatchIdxNpool});
                            ds.push_back(d);
                        }
                    } else {
                        mtl::Dispatch d;
                        d.p = &p_idx_topk;
                        TopkArgs a{(uint32_t) idx_kpool, (uint32_t) idx_topk, n_pool, nt, s_stride,
                                   (uint32_t) Forward::kSelCap};
                        d.args = {mtl::Arg::B(score),
                                  mtl::Arg::B(pos_b, 4 * (size_t) t0),
                                  mtl::Arg::B(sel, 4 * (size_t) t0 * (size_t) Forward::kSelCap),
                                  mtl::Arg::B(nsel, 4 * (size_t) t0),
                                  mtl::Arg::V(a)};
                        d.grid[0] = nt;
                        d.tg[0] = 256;
                        mtl::require_fit(d, "hy4_flash_indexer_topk");
                        ds.push_back(d);
                    }
                }
            }
        }
        // Capture sparse selections for DFly2.1's 5 target layers ([25, 29, 33, 37, 41]):
        // decode/verify (T <= kMaxWindow) captures all T rows; prefill captures the last token into slot 0.
        if (dfly_cap_on) {
            int di = -1;
            for (int i = 0; i < 5; ++i)
                if (dfly_layers[i] == b.id) { di = i; break; }
            if (di >= 0) {
                const int cap_t0 = T > Forward::kMaxWindow ? (T - 1) : 0;
                const int cap_n = T > Forward::kMaxWindow ? 1 : T;
                const size_t dst_sel_off =
                    4ull * (size_t) di * (size_t) Forward::kMaxWindow * (size_t) Forward::kSelCap;
                const size_t dst_nsel_off = 4ull * (size_t) di * (size_t) Forward::kMaxWindow;
                ElemArgs cs{(uint32_t) Forward::kSelCap, (uint32_t) Forward::kSelCap, 0, (uint32_t) Forward::kSelCap};
                elem(ds, p_copy,
                     {mtl::Arg::B(sel, 4 * (size_t) cap_t0 * (size_t) Forward::kSelCap),
                      mtl::Arg::B(dfly_sel, dst_sel_off), mtl::Arg::V(cs)},
                     cs.n, cap_n, "hy4_flash_copy_f32 (dfly sel)");
                ElemArgs cn{1u, 1u, 0, 1u};
                elem(ds, p_copy,
                     {mtl::Arg::B(nsel, 4 * (size_t) cap_t0), mtl::Arg::B(dfly_nsel, dst_nsel_off), mtl::Arg::V(cn)},
                     1u, cap_n, "hy4_flash_copy_f32 (dfly nsel)");
            }
        }
    }

    const bool attn_mma = pf_mma_ok && T > Forward::kMaxWindow && H % 32 == 0;
    const uint32_t attn_mode = b.has_indexer ? 2u : (b.sliding ? 1u : 0u);
    const bool attn_v3 = v3_use_mla && !attn_mma && !want_dump && T <= Forward::kMaxWindow &&
                         kv_w == 576 && kv_lora == 512 && (H % 8 == 0) && v3_mla_ws.handle != nullptr;
    const mtl::Arg attn_kv_arg = use_swa_stage ? mtl::Arg::B(swa_stage) : mtl::Arg::B(kv, 2 * (size_t) b.kv_off);
    if (attn_v3) {
        const uint32_t mode = attn_mode;
        // Strictly T-invariant Split-K count & kernel selection across T=1..8 (preserves 0-ULP DFly2.1 == Plain parity!)
        uint32_t n_split = 1u;
        if (mode == 2u) {
            n_split = (cur_mla_bucket == 0u) ? 1u : ((cur_mla_bucket == 1u) ? 2u : (use_mpp ? 8u : 4u));
        } else if (mode == 1u) {
            n_split = (cur_mla_bucket == 0u) ? 1u : (use_mpp ? 4u : 2u);
        } else {
            n_split = (cur_mla_bucket == 0u) ? 1u : 4u;
        }
        n_split = std::clamp(n_split, 1u, kV3MlaMaxSplits);
        Hy4V3MlaArgs ma{H,
                        (uint32_t) kv_w,
                        (uint32_t) kv_lora,
                        (uint32_t) kv_w,
                        H * (uint32_t) kv_w,
                        H * (uint32_t) kv_lora,
                        (uint32_t) Forward::kSelCap,
                        mode,
                        b.sliding ? (uint32_t) swa_win : 0u,
                        use_swa_stage ? 0u : b.kv_ring,
                        use_swa_stage ? swa_stage_base : 0,
                        uT,
                        n_split,
                        1.0f / std::sqrt((float) qk)};
        const mtl::Arg sinks_arg = mut.no_sinks ? mtl::Arg::B(mut_sinks) : mtl::Arg::B(m->dense, b.t[W_SINKS]->offset);
        {
            mtl::Dispatch d;
            if (use_mpp) {
                d.p = &p_v3_mla_mpp;
                d.args = {mtl::Arg::B(Q), attn_kv_arg, sinks_arg, mtl::Arg::B(sel), mtl::Arg::B(nsel),
                          mtl::Arg::B(pos_b), mtl::Arg::B(v3_mla_ws), mtl::Arg::V(ma)};
                d.grid[0] = (H + 15u) / 16u;
                d.grid[1] = n_split;
                d.grid[2] = uT;
                d.tg[0] = 128;
                mtl::require_fit(d, "hy4_v3_mla_mpp_part");
            } else {
                d.p = &p_v3_mla_simd;
                d.args = {mtl::Arg::B(Q), attn_kv_arg, sinks_arg, mtl::Arg::B(sel), mtl::Arg::B(nsel),
                          mtl::Arg::B(pos_b), mtl::Arg::B(v3_mla_ws), mtl::Arg::V(ma)};
                d.grid[0] = (H + 7u) / 8u;
                d.grid[1] = n_split;
                d.grid[2] = uT;
                d.tg[0] = 128;
                mtl::require_fit(d, "hy4_v3_mla_simd_part");
            }
            ds.push_back(d);
        }
        {
            mtl::Dispatch d;
            d.p = &p_v3_mla_reduce;
            d.args = {mtl::Arg::B(v3_mla_ws), mtl::Arg::B(attn_o), mtl::Arg::V(ma)};
            d.grid[0] = H;
            d.grid[1] = uT;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_v3_mla_split_reduce");
            ds.push_back(d);
        }
        v2_stats.trunk_mla_v3_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
    for (int t0 = 0; t0 < T; t0 += (attn_mma ? T : asub)) {
        const uint32_t nt = (uint32_t) std::min(attn_mma ? T : asub, T - t0);
        AttnArgs a{H,
                   (uint32_t) kv_w,
                   (uint32_t) kv_lora,
                   (uint32_t) kv_w,
                   H * (uint32_t) kv_w,
                   H * (uint32_t) kv_lora,
                   (uint32_t) Forward::kSelCap,
                   (uint32_t) Forward::kSelCap,
                   b.sliding ? (uint32_t) swa_win : 0u,
                   1.0f / std::sqrt((float) qk),
                   use_swa_stage ? 0u : b.kv_ring,
                   use_swa_stage ? swa_stage_base : 0};
        const size_t probe_pos = pf.probe == 1 && pr_in_chunk ? 0 : 4 * (size_t) t0;
        // the bound on a row's key count: the window for a sliding block, the scratch row for a selection
        const uint32_t n_cap = !b.has_indexer && a.window != 0 ? a.window : (uint32_t) Forward::kSelCap;
        const std::vector<mtl::Arg> args = {mtl::Arg::B(Q, 4 * (size_t) t0 * H * (size_t) kv_w),
                  attn_kv_arg,
                  mut.no_sinks ? mtl::Arg::B(mut_sinks) : mtl::Arg::B(m->dense, b.t[W_SINKS]->offset),
                  mtl::Arg::B(sel, 4 * (size_t) t0 * (size_t) Forward::kSelCap),
                  mtl::Arg::B(nsel, 4 * (size_t) t0),
                  mtl::Arg::B(pos_b, probe_pos),
                  mtl::Arg::B(sc),
                  mtl::Arg::B(attn_o, 4 * (size_t) t0 * H * (size_t) kv_lora),
                  mtl::Arg::V(a)};
        if (use_v4_dsa_mpp) {
            mtl::Dispatch d;
            d.p = &p_v4_dsa_mpp_f16;
            d.args = {mtl::Arg::B(attn_o), attn_kv_arg,
                      mut.no_sinks ? mtl::Arg::B(mut_sinks) : mtl::Arg::B(m->dense, b.t[W_SINKS]->offset),
                      mtl::Arg::B(sel), mtl::Arg::B(nsel), mtl::Arg::B(kqv), mtl::Arg::B(v2_act_h), mtl::Arg::V(a)};
            d.grid[0] = nt;
            d.grid[1] = (H + 15u) / 16u;
            d.tg[0] = 128;
            mtl::require_fit(d, "hy4_v4_dsa_mla_mpp_h16_f16");
            ds.push_back(d);
            v2_stats.v4_dsa_mpp_hits.fetch_add(1, std::memory_order_relaxed);
            v2_stats.mla_f16_hits.fetch_add(1, std::memory_order_relaxed);
        } else if (attn_mma) {
            // the MMA kernel's eight arguments: q, kv, sinks, sel, n_sel, pos, o, the args bytes (no score scratch)
            mtl::Dispatch d;
            d.p = b.has_indexer ? &attn_pf_sel : &attn_pf_range;
            d.args = {args[0], args[1], args[2], args[3], args[4], args[5], args[7], args[8]};
            d.grid[0] = nt;
            d.grid[1] = (H + 31) / 32;
            d.tg[0] = pf_mla_v2 ? 512u : 1024u;
            mtl::require_fit(d, pf_mla_v2 ? "hy4_v2_mla_pf_f16" : "hy4_flash_mla_pf5_s32");
            ds.push_back(d);
            if (pf_mla_v2) v2_stats.mla_f16_hits.fetch_add(1, std::memory_order_relaxed);
        } else {
            append_attn(ds, b.has_indexer ? attn_sel : attn_range, args, H, nt, n_cap, a.sc_stride, (uint32_t) kv_w,
                        (uint32_t) kv_lora, (uint32_t) kv_w, "hy4_flash_mla_attn");
        }
    }
    }
    // Commit the tail of staged prefill K/V rows back into this sliding layer's ring buffer.
    if (use_swa_stage) {
        const int keep = std::min(T, (int) b.kv_ring);
        const int keep_pos = p0 + T - keep;
        const size_t stage_off = (size_t) (keep_pos - swa_stage_base) * (size_t) kv_w;
        SwaCopyArgs sc_out{(uint32_t) kv_w, b.kv_ring, (uint32_t) keep_pos, (uint32_t) keep};
        elem(ds, p_swa_store,
             {mtl::Arg::B(swa_stage, 2 * stage_off), mtl::Arg::B(kv, 2 * (size_t) b.kv_off), mtl::Arg::V(sc_out)},
             (uint32_t) kv_w, keep, "hy4_flash_swa_ring_store");
    }

    // kqv = wv_b[h] . o[h]
    if (use_v4_dsa_mpp) {
        d_vb.append_f16x(ds, m->dense, vb->offset, v2_act_h, H * (uint32_t) kv_lora, kqv, H * (uint32_t) v_mla, 0, uT, H);
    } else {
        d_vb.append_heads(ds, m->dense, vb->offset, attn_o, H * (uint32_t) kv_lora, kqv, H * (uint32_t) v_mla, 0, uT, H);
    }
    if (anorm_f16) d_ag.append_f16x(ds, m->dense, ag->offset, anorm_h, (uint32_t) n_embd, gproj, H * (uint32_t) v_mla, 0, uT);
    else d_ag.append(ds, m->dense, ag->offset, anorm, (uint32_t) n_embd, gproj, H * (uint32_t) v_mla, 0, uT);
    const bool ao_f16 = v3_use_hcp && !want_dump &&
                        ((T > Forward::kMaxWindow) ? d_ao.has_v2_prefill() : d_ao.has_v2_gemv16()) &&
                        (size_t) T * (size_t) hv_n * 2ull <= v2_act_h.bytes;
    if (ao_f16) {
        Hy4V3ElemF16Args ga{hv_n, hv_n, hv_n, hv_n, hv_n, 2u, INFINITY};
        elem(ds, p_v3_gate_mul_f16,
             {mtl::Arg::B(kqv), mtl::Arg::B(gproj), mtl::Arg::B(gated), mtl::Arg::B(v2_act_h), mtl::Arg::V(ga)},
             hv_n, T, "hy4_v3_gate_mul_f16");
        d_ao.append_f16x(ds, m->dense, ao->offset, v2_act_h, hv_n, attn_y, (uint32_t) n_embd, 0, uT);
    } else {
        ElemArgs a{hv_n, hv_n, hv_n, hv_n};
        elem(ds, p_gate_mul, {mtl::Arg::B(kqv), mtl::Arg::B(gproj), mtl::Arg::B(gated), mtl::Arg::V(a)}, a.n, T,
             "hy4_flash_gate_mul");
        d_ao.append(ds, m->dense, ao->offset, gated, hv_n, attn_y, (uint32_t) n_embd, 0, uT);
    }
    post_norm_hc_post(ds, attn_y, b.t[W_POST_ATTN], attn_out, *resid, post_a, hc_mid, T, want_dump);
    }   // end else (!use_unabs_swa)

    // ---- the FFN half
    const bool ffn_want_h =
        b.dense_ffn
            ? ((T <= Forward::kMaxWindow && v2_dense.enable_gemv16) ||
               (T > Forward::kMaxWindow && v2_dense.enable_v2_prefill))
            : ((T <= Forward::kMaxWindow && v2_dense.enable_gemv16) ||
               (T > Forward::kMaxWindow && v2_dense.enable_v2_prefill));
    const bool fnorm_h_ready = hc_pre(ds, b, hc_mid, 1, T, b.t[W_FFN_NORM], &fnorm, eps,
                                      ffn_want_h ? &fnorm_h : nullptr, want_dump);
    const mtl::Buffer* ffn_result = nullptr;
    if (b.dense_ffn) {
        const gguf::Tensor* wg = b.t[W_FGATE];
        const gguf::Tensor* wu = b.t[W_FUP];
        const gguf::Tensor* wd = b.t[W_FDOWN];
        const DenseGemvF32& d_fg = gv_big(wg);
        const DenseGemvF32& d_fu = gv_big(wu);
        if (T <= Forward::kMaxWindow && v2_dense.enable_gemv16 && v2_pair_supports(wg->type, wu->type) &&
            n_embd % 32 == 0) {
            if (!fnorm_h_ready) act_f16(ds, fnorm, fnorm_h, uT * (uint32_t) n_embd);
            mtl::Dispatch d;
            d.p = &v2_pair_pipe(wg->type, wu->type, T);
            Hy4V2PairArgs pa{(uint32_t) n_embd, (uint32_t) m->geo.dense_ff, uT,
                             (uint32_t) hy4q::row_bytes(wg->type, n_embd),
                             (uint32_t) hy4q::row_bytes(wu->type, n_embd), (uint32_t) n_embd,
                             (uint32_t) m->geo.dense_ff, INFINITY};
            d.args = {mtl::Arg::B(m->dense, wg->offset), mtl::Arg::B(m->dense, wu->offset), mtl::Arg::B(fnorm_h),
                      mtl::Arg::B(da), mtl::Arg::V(pa)};
            d.grid[0] = ((uint32_t) m->geo.dense_ff + 7u) / 8u;
            d.tg[0] = 128;
            mtl::require_fit(d, "hy4_v2_gemv16_pair (dense)");
            ds.push_back(d);
            v2_stats.gemv16_hits.fetch_add(1, std::memory_order_relaxed);
        } else {
            const bool df_f16 = (T > Forward::kMaxWindow) ? (d_fg.has_v2_prefill() && d_fu.has_v2_prefill())
                                                          : (d_fg.has_v2_gemv16() && d_fu.has_v2_gemv16());
            if (df_f16) {
                if (!fnorm_h_ready) act_f16(ds, fnorm, fnorm_h, uT * (uint32_t) n_embd);
                d_fg.append_f16x(ds, m->dense, wg->offset, fnorm_h, (uint32_t) n_embd, dg, (uint32_t) m->geo.dense_ff, 0, uT);
                d_fu.append_f16x(ds, m->dense, wu->offset, fnorm_h, (uint32_t) n_embd, du, (uint32_t) m->geo.dense_ff, 0, uT);
            } else {
                d_fg.append(ds, m->dense, wg->offset, fnorm, (uint32_t) n_embd, dg, (uint32_t) m->geo.dense_ff, 0, uT);
                d_fu.append(ds, m->dense, wu->offset, fnorm, (uint32_t) n_embd, du, (uint32_t) m->geo.dense_ff, 0, uT);
            }
            const DenseGemvF32& d_fd = gv_big(wd);
            if (!want_dump && T > Forward::kMaxWindow && d_fd.has_v2_prefill() &&
                (size_t) T * (size_t) m->geo.dense_ff * 2ull <= v2_act_h.bytes) {
                const uint32_t dfn = (uint32_t) m->geo.dense_ff;
                Hy4V3ElemF16Args sa{dfn, dfn, dfn, dfn, dfn, 2u, INFINITY};
                elem(ds, p_v3_swiglu_f16,
                     {mtl::Arg::B(dg), mtl::Arg::B(du), mtl::Arg::B(da), mtl::Arg::B(v2_act_h), mtl::Arg::V(sa)},
                     dfn, T, "hy4_v3_swiglu_f16 (dense)");
                d_fd.append_f16x(ds, m->dense, wd->offset, v2_act_h, dfn, ffn_sum, (uint32_t) n_embd, 0, uT);
            } else {
                glu(ds, dg, du, da, (uint32_t) m->geo.dense_ff, T, INFINITY);   // the dense FFN does NOT clamp
                d_fd.append(ds, m->dense, wd->offset, da, (uint32_t) m->geo.dense_ff, ffn_sum, (uint32_t) n_embd, 0, uT);
            }
        }
        if (T <= Forward::kMaxWindow && v2_dense.enable_gemv16 && v2_pair_supports(wg->type, wu->type) &&
            n_embd % 32 == 0) {
            gv_big(wd).append(ds, m->dense, wd->offset, da, (uint32_t) m->geo.dense_ff, ffn_sum, (uint32_t) n_embd, 0, uT);
        }
        ffn_result = &ffn_sum;
    } else {
        const ExpertSlices& es = m->experts[(size_t) b.ordinal];
        const bool v2_pf_moe = v2_use_gpu_route && T > Forward::kMaxWindow && moe_mm_mode() != MoeMm::Off &&
                               pr_force == nullptr && !mut.router_biased && !want_dump && v2_XS.handle != nullptr;
        const bool v2_dec_moe = v2_use_gpu_route && v2_use_moe16 && T <= Forward::kMaxWindow && inj == nullptr &&
                                !mut.router_biased && v2_moe16_pair_ok(es.type[kGate], es.type[kUp]) &&
                                strata_hy4_flash_metal::dense_mm_supports(es.type[kDown]) &&
                                es.type[kDown] != hy4q::F32 && es.type[kDown] != hy4q::F16;
        const gguf::Tensor* gi = b.t[W_GATE_INP];
        const gguf::Tensor* sg = b.t[W_SH_G];
        const gguf::Tensor* su = b.t[W_SH_U];
        const gguf::Tensor* sd = b.t[W_SH_D];
        const gguf::Tensor* rd = b.t[W_RDOWN];
        const gguf::Tensor* ru = b.t[W_RUP];

        if (v2_pf_moe) {
            // 100% GPU-Routed Prefill MoE on ResidentUmaArena: ZERO host cuts, ZERO MoeSlots::fill(),
            // full Metal 4 MPP (64/32/16 bucket + fused Up+SwiGLU) on M5 & pure Metal 3 on M1-M4!
            const DenseGemvF32& d_sg = gv_big(sg);
            const DenseGemvF32& d_su = gv_big(su);
            const DenseGemvF32& d_sd = gv_big(sd);
            const DenseGemvF32& d_rd = gv_big(rd);
            const DenseGemvF32& d_ru = gv_big(ru);
            const DenseGemvF32& d_gi = gv_big(gi);
            const bool f_f16 = d_sg.has_v2_prefill() && d_su.has_v2_prefill() && d_rd.has_v2_prefill();
            if ((f_f16 || d_gi.has_v2_prefill()) && !fnorm_h_ready)
                act_f16(ds, fnorm, fnorm_h, uT * (uint32_t) n_embd);
            if (d_gi.has_v2_prefill())
                d_gi.append_f16x(ds, m->dense, gi->offset, fnorm_h, (uint32_t) n_embd, mlogits, (uint32_t) n_experts, 0, uT);
            else
                gv(gi).append(ds, m->dense, gi->offset, fnorm, (uint32_t) n_embd, mlogits, (uint32_t) n_experts, 0, uT);
            {
                mtl::Dispatch d;
                d.p = &p_router;
                RouterArgs a{(uint32_t) n_experts, (uint32_t) topk,   (uint32_t) n_experts, (uint32_t) topk,
                             (uint32_t) topk,      uT,                m->geo.routed_scale,  6.103515625e-5f};
                d.args = {mtl::Arg::B(mlogits), bias_arg(b), mtl::Arg::B(ids), mtl::Arg::B(rw), mtl::Arg::V(a)};
                d.grid[0] = uT;
                d.tg[0] = 256;
                mtl::require_fit(d, "hy4_flash_router (v2 pf)");
                ds.push_back(d);
            }
            const V2MoePfPipes& mp = v2_moe_pf(es.type[kGate], es.type[kUp], es.type[kDown]);
            const bool use_v4_moe_bucket =
                v4_use_moe_bucket && use_mpp && v2_G_tmp.handle != nullptr &&
                v4_moe_supports(es.type[kGate]) && v4_moe_supports(es.type[kUp]) && v4_moe_supports(es.type[kDown]) &&
                (latent % 32 == 0) && (expert_ff % 32 == 0);
            const uint32_t n_ent = uT * (uint32_t) topk;
            const uint32_t n_blocks = (n_ent + 1023u) / 1024u;
            const uint32_t gu_gx = use_v4_moe_bucket
                                       ? (((uint32_t) expert_ff + 127u) / 128u)
                                       : (((uint32_t) expert_ff + (uint32_t) mp.choice.tn_gu - 1u) / (uint32_t) mp.choice.tn_gu);
            const uint32_t dn_gx = use_v4_moe_bucket
                                       ? (((uint32_t) latent + 127u) / 128u)
                                       : (((uint32_t) latent + (uint32_t) mp.choice.tn_dn - 1u) / (uint32_t) mp.choice.tn_dn);
            Hy4V2MmPlanArgs pa{n_ent, (uint32_t) topk, (uint32_t) n_experts, (uint32_t) mp.choice.ms,
                               n_blocks, gu_gx, dn_gx, (uint32_t) latent, uT};
            // Shared expert + rdown share fnorm_h (already written by hy4_v4_hc_pre_norm_pf!)
            if (f_f16) {
                d_sg.append_f16x(ds, m->dense, sg->offset, fnorm_h, (uint32_t) n_embd, shg, (uint32_t) expert_ff, 0, uT);
                d_su.append_f16x(ds, m->dense, su->offset, fnorm_h, (uint32_t) n_embd, shu, (uint32_t) expert_ff, 0, uT);
                d_rd.append_f16x(ds, m->dense, rd->offset, fnorm_h, (uint32_t) n_embd, rdown, (uint32_t) latent, 0, uT);
            } else {
                d_sg.append(ds, m->dense, sg->offset, fnorm, (uint32_t) n_embd, shg, (uint32_t) expert_ff, 0, uT);
                d_su.append(ds, m->dense, su->offset, fnorm, (uint32_t) n_embd, shu, (uint32_t) expert_ff, 0, uT);
                d_rd.append(ds, m->dense, rd->offset, fnorm, (uint32_t) n_embd, rdown, (uint32_t) latent, 0, uT);
            }
            if (d_sd.has_v2_prefill() && (size_t) T * (size_t) expert_ff * 2ull <= v2_act_h.bytes) {
                const uint32_t efn = (uint32_t) expert_ff;
                Hy4V3ElemF16Args sa{efn, efn, efn, efn, efn, 2u, INFINITY};
                elem(ds, p_v3_swiglu_f16,
                     {mtl::Arg::B(shg), mtl::Arg::B(shu), mtl::Arg::B(sha), mtl::Arg::B(v2_act_h), mtl::Arg::V(sa)},
                     efn, T, "hy4_v3_swiglu_f16 (shexp)");
                d_sd.append_f16x(ds, m->dense, sd->offset, v2_act_h, efn, sho, (uint32_t) n_embd, 0, uT);
            } else {
                glu(ds, shg, shu, sha, (uint32_t) expert_ff, T, INFINITY);
                d_sd.append(ds, m->dense, sd->offset, sha, (uint32_t) expert_ff, sho, (uint32_t) n_embd, 0, uT);
            }

            // GPU ragged-tile planner: clear -> hist -> scan -> place -> gather_f16
            {
                mtl::Dispatch d;
                d.p = &p_v2_mm_clear;
                d.args = {mtl::Arg::B(v2_srt_tok), mtl::Arg::V(v2_max_rows)};
                d.grid[0] = (v2_max_rows + 255u) / 256u;
                d.tg[0] = 256;
                mtl::require_fit(d, "hy4_v2_mm_clear");
                ds.push_back(d);
            }
            {
                mtl::Dispatch d;
                d.p = &p_v2_mm_hist;
                d.args = {mtl::Arg::B(ids), mtl::Arg::B(v2_bcnt), mtl::Arg::V(pa)};
                d.grid[0] = n_blocks;
                d.tg[0] = 1024;
                mtl::require_fit(d, "hy4_v2_mm_hist");
                ds.push_back(d);
            }
            if (use_v4_moe_bucket) {
                Hy4V4BucketPlanArgs bpa{n_ent, (uint32_t) topk, (uint32_t) n_experts, n_blocks,
                                        gu_gx, dn_gx, (uint32_t) latent, (uint32_t) expert_ff, uT, v4_tile_cap};
                mtl::Dispatch d;
                d.p = &p_v4_mm_scan_bucket;
                d.args = {mtl::Arg::B(v2_bcnt), mtl::Arg::B(v2_boff), mtl::Arg::B(v2_eoff), mtl::Arg::B(v2_tiles),
                          mtl::Arg::B(v2_meta), mtl::Arg::V(bpa)};
                d.grid[0] = 1;
                d.tg[0] = (uint32_t) n_experts;
                mtl::require_fit(d, "hy4_v4_mm_scan_bucket");
                ds.push_back(d);
            } else {
                mtl::Dispatch d;
                d.p = &p_v2_mm_scan6;
                d.args = {mtl::Arg::B(v2_bcnt), mtl::Arg::B(v2_boff), mtl::Arg::B(v2_eoff), mtl::Arg::B(v2_tiles),
                          mtl::Arg::B(v2_meta), mtl::Arg::V(pa)};
                d.grid[0] = 1;
                d.tg[0] = (uint32_t) n_experts;
                mtl::require_fit(d, "hy4_v2_mm_scan6");
                ds.push_back(d);
            }
            {
                mtl::Dispatch d;
                d.p = &p_v2_mm_place;
                d.args = {mtl::Arg::B(ids), mtl::Arg::B(rw), mtl::Arg::B(v2_boff), mtl::Arg::B(v2_eoff),
                          mtl::Arg::B(v2_srt_tok), mtl::Arg::B(v2_srt_w), mtl::Arg::B(v2_pos), mtl::Arg::V(pa)};
                d.grid[0] = n_blocks;
                d.tg[0] = 1024;
                mtl::require_fit(d, "hy4_v2_mm_place");
                ds.push_back(d);
            }
            {
                mtl::Dispatch d;
                d.p = &p_v2_mm_gather_f16;
                d.args = {mtl::Arg::B(rdown), mtl::Arg::B(v2_srt_tok), mtl::Arg::B(v2_XS), mtl::Arg::V(pa)};
                d.indirect = &v2_meta;
                d.ind_off = (use_v4_moe_bucket ? 22u : 8u) * 4u;
                d.tg[0] = 256;
                mtl::require_fit(d, "hy4_v2_mm_gather_f16");
                ds.push_back(d);
            }
            v2_stats.gpu_route_hits.fetch_add(1, std::memory_order_relaxed);

            // Ragged-tile MoE GEMM (separate Wg/Wu/Wd bindings handle multi-chunk ResidentUmaArena transparently!)
            const mtl::Buffer& uma_W = m->expert_weights();
            if (use_v4_moe_bucket) {
                // Multi-bucket 64/32/16 x 128 x 32 SG=4 double-buffered Metal 4 MPP + fused Up+SwiGLU -> HS!
                // Eliminates standalone swiglu dispatch + 35 GB v2_YE DRAM round-trip per chunk!
                const Hy4V4MoeMatArgs ga{0ull, es.stride[kGate], (uint32_t) hy4q::row_bytes(es.type[kGate], latent),
                                         (uint32_t) latent, (uint32_t) expert_ff, b.clamp};
                const Hy4V4MoeMatArgs ua{0ull, es.stride[kUp], (uint32_t) hy4q::row_bytes(es.type[kUp], latent),
                                         (uint32_t) latent, (uint32_t) expert_ff, b.clamp};
                const Hy4V4MoeMatArgs da{0ull, es.stride[kDown], (uint32_t) hy4q::row_bytes(es.type[kDown], expert_ff),
                                         (uint32_t) expert_ff, (uint32_t) latent, b.clamp};
                const int bkts[3] = {64, 32, 16};
                const size_t t_offs[3] = {0ull, 8ull * (size_t) v4_tile_cap, 16ull * (size_t) v4_tile_cap};
                const uint32_t gu_ind[3] = {4u * 4u, 7u * 4u, 10u * 4u};
                const uint32_t dn_ind[3] = {13u * 4u, 16u * 4u, 19u * 4u};
                const size_t at_g = ds.size();
                for (int bi = 0; bi < 3; ++bi) {
                    mtl::Dispatch dg0;
                    dg0.p = &v4_moe_mm_pipe(es.type[kGate], bkts[bi]);
                    dg0.args = {mtl::Arg::B(uma_W, es.off[kGate]), mtl::Arg::B(v2_XS), mtl::Arg::B(v2_G_tmp),
                                mtl::Arg::B(v2_tiles, t_offs[bi]), mtl::Arg::V(ga)};
                    dg0.indirect = &v2_meta;
                    dg0.ind_off = gu_ind[bi];
                    dg0.tg[0] = 128;
                    mtl::require_fit(dg0, "hy4_v4_moe_mm (gate)");
                    ds.push_back(dg0);
                }
                relax_after(ds, at_g, kOverlapMoeGu);
                const size_t at_u = ds.size();
                for (int bi = 0; bi < 3; ++bi) {
                    mtl::Dispatch du0;
                    du0.p = &v4_moe_upglu_pipe(es.type[kUp], bkts[bi]);
                    du0.args = {mtl::Arg::B(uma_W, es.off[kUp]), mtl::Arg::B(v2_XS), mtl::Arg::B(v2_G_tmp),
                                mtl::Arg::B(v2_HS), mtl::Arg::B(v2_tiles, t_offs[bi]), mtl::Arg::V(ua)};
                    du0.indirect = &v2_meta;
                    du0.ind_off = gu_ind[bi];
                    du0.tg[0] = 128;
                    mtl::require_fit(du0, "hy4_v4_moe_upglu");
                    ds.push_back(du0);
                }
                relax_after(ds, at_u, kOverlapMoeGu);
                const size_t at_dn = ds.size();
                for (int bi = 0; bi < 3; ++bi) {
                    mtl::Dispatch dd0;
                    dd0.p = &v4_moe_mm_pipe(es.type[kDown], bkts[bi]);
                    dd0.args = {mtl::Arg::B(uma_W, es.off[kDown]), mtl::Arg::B(v2_HS), mtl::Arg::B(v2_YE),
                                mtl::Arg::B(v2_tiles, t_offs[bi]), mtl::Arg::V(da)};
                    dd0.indirect = &v2_meta;
                    dd0.ind_off = dn_ind[bi];
                    dd0.tg[0] = 128;
                    mtl::require_fit(dd0, "hy4_v4_moe_mm (down)");
                    ds.push_back(dd0);
                }
                relax_after(ds, at_dn, kOverlapMoeDown);
                v2_stats.v4_moe_bucket_hits.fetch_add(1, std::memory_order_relaxed);
                v2_stats.mpp_moe_hits.fetch_add(2, std::memory_order_relaxed);
                moe_mpp_hits += 2;
            } else {
                Hy4V2MoeMmArgs mma{};
                mma.gate_off = 0;
                mma.up_off = 0;
                mma.down_off = 0;
                mma.gate_stride = es.stride[kGate];
                mma.up_stride = es.stride[kUp];
                mma.down_stride = es.stride[kDown];
                mma.gate_row = (uint32_t) hy4q::row_bytes(es.type[kGate], latent);
                mma.up_row = (uint32_t) hy4q::row_bytes(es.type[kUp], latent);
                mma.down_row = (uint32_t) hy4q::row_bytes(es.type[kDown], expert_ff);
                mma.n_latent = (uint32_t) latent;
                mma.n_ff = (uint32_t) expert_ff;
                mma.n_tile = 0;
                mma.limit = b.clamp;
                mma.max_rows = v2_max_rows;

                if (!mp.choice.is_split) {
                    mtl::Dispatch d;
                    d.p = &mp.p_gu;
                    d.args = {mtl::Arg::B(uma_W, es.off[kGate]), mtl::Arg::B(uma_W, es.off[kUp]), mtl::Arg::B(v2_XS),
                              mtl::Arg::B(v2_HS), mtl::Arg::B(v2_tiles), mtl::Arg::V(mma)};
                    d.indirect = &v2_meta;
                    d.ind_off = 2u * 4u;
                    d.tg[0] = (uint32_t) mp.choice.sg_gu * 32u;
                    mtl::require_fit(d, "hy4_v2_mm_gu");
                    ds.push_back(d);
                } else {
                    mtl::Dispatch dg0;
                    dg0.p = &mp.p_gate;
                    dg0.args = {mtl::Arg::B(uma_W, es.off[kGate]), mtl::Arg::B(v2_XS), mtl::Arg::B(v2_G_tmp),
                                mtl::Arg::B(v2_HS), mtl::Arg::B(v2_tiles), mtl::Arg::V(mma)};
                    dg0.indirect = &v2_meta;
                    dg0.ind_off = 2u * 4u;
                    dg0.tg[0] = (uint32_t) mp.choice.sg_gu * 32u;
                    mtl::require_fit(dg0, "hy4_v2_mm_gate7");
                    ds.push_back(dg0);

                    mtl::Dispatch du0;
                    du0.p = &mp.p_up_glu;
                    du0.args = {mtl::Arg::B(uma_W, es.off[kUp]), mtl::Arg::B(v2_XS), mtl::Arg::B(v2_G_tmp),
                                mtl::Arg::B(v2_HS), mtl::Arg::B(v2_tiles), mtl::Arg::V(mma)};
                    du0.indirect = &v2_meta;
                    du0.ind_off = 2u * 4u;
                    du0.tg[0] = (uint32_t) mp.choice.sg_gu * 32u;
                    mtl::require_fit(du0, "hy4_v2_mm_up_glu7");
                    ds.push_back(du0);
                }
                {
                    mtl::Dispatch d;
                    d.p = &mp.p_dn;
                    d.args = {mtl::Arg::B(uma_W, es.off[kDown]), mtl::Arg::B(v2_HS), mtl::Arg::B(v2_YE),
                              mtl::Arg::B(v2_tiles), mtl::Arg::V(mma)};
                    d.indirect = &v2_meta;
                    d.ind_off = 5u * 4u;
                    d.tg[0] = (uint32_t) mp.choice.sg_dn * 32u;
                    mtl::require_fit(d, "hy4_v2_mm_down");
                    ds.push_back(d);
                }
                if (mp.choice.is_mpp) {
                    v2_stats.mpp_moe_hits.fetch_add(2, std::memory_order_relaxed);
                    moe_mpp_hits += 2;
                } else {
                    v2_stats.m3_moe_hits.fetch_add(2, std::memory_order_relaxed);
                    moe_sg_hits += 2;
                }
            }
            const bool ru_f16 = (latent % 4 == 0) && d_ru.has_v2_prefill() &&
                                (size_t) T * (size_t) latent * 2ull <= v2_act_h.bytes;
            if (latent % 4 == 0) {
                Hy4V4CombineArgs ca{(uint32_t) latent, (uint32_t) topk, uT, ru_f16 ? 2u : 1u};
                mtl::Dispatch d;
                d.p = &p_v4_mm_combine_f16;
                d.args = {mtl::Arg::B(v2_YE), mtl::Arg::B(v2_pos), mtl::Arg::B(v2_srt_w), mtl::Arg::B(mlat),
                          mtl::Arg::B(v2_act_h), mtl::Arg::V(ca)};
                d.grid[0] = (((uint32_t) latent / 4u) + 63u) / 64u;
                d.grid[1] = uT;
                d.tg[0] = 64;
                mtl::require_fit(d, "hy4_v4_mm_combine_f16");
                ds.push_back(d);
                if (ru_f16) d_ru.append_f16x(ds, m->dense, ru->offset, v2_act_h, (uint32_t) latent, upo, (uint32_t) n_embd, 0, uT);
                else d_ru.append(ds, m->dense, ru->offset, mlat, (uint32_t) latent, upo, (uint32_t) n_embd, 0, uT);
            } else {
                mtl::Dispatch d;
                d.p = &p_v2_mm_combine;
                d.args = {mtl::Arg::B(v2_YE), mtl::Arg::B(v2_pos), mtl::Arg::B(v2_srt_w), mtl::Arg::B(mlat),
                          mtl::Arg::V(pa)};
                d.grid[0] = ((uint32_t) latent + 255u) / 256u;
                d.grid[1] = uT;
                d.tg[0] = 256;
                mtl::require_fit(d, "hy4_v2_mm_combine");
                ds.push_back(d);
                d_ru.append(ds, m->dense, ru->offset, mlat, (uint32_t) latent, upo, (uint32_t) n_embd, 0, uT);
            }
            {
                ElemArgs a{(uint32_t) n_embd, (uint32_t) n_embd, (uint32_t) n_embd, (uint32_t) n_embd};
                elem(ds, p_add, {mtl::Arg::B(upo), mtl::Arg::B(sho), mtl::Arg::B(ffn_sum), mtl::Arg::V(a)}, a.n, T,
                     "hy4_flash_add_f32");
            }
            ffn_result = &ffn_sum;
        } else if (v2_dec_moe) {
            // 100% GPU-Routed Decode/Verify MoE on ResidentUmaArena: ZERO host cuts, single-pass NE=1..8 dedup
            // hy4_v2_moe_gu16 + M4-spill-free hy4_v2_moe_down16_m4, compatible with WindowGraphCache!
            gv(gi).append(ds, m->dense, gi->offset, fnorm, (uint32_t) n_embd, mlogits, (uint32_t) n_experts, 0, uT);
            {
                const uint32_t gu_gx = ((uint32_t) expert_ff + 15u) / 16u;
                const uint32_t dn_gx = ((uint32_t) latent + 15u) / 16u;
                Hy4V2VerifyRouteArgs ra{(uint32_t) n_experts, (uint32_t) topk, uT,
                                        (uint32_t) n_experts, (uint32_t) topk, (uint32_t) topk,
                                        gu_gx, dn_gx, m->geo.routed_scale, 6.103515625e-5f};
                const size_t st_off = 4ull * (size_t) b.ordinal * (size_t) Forward::kMaxWindow * (size_t) topk;
                mtl::Dispatch d;
                d.p = &p_v2_verify_route_plan;
                d.args = {mtl::Arg::B(mlogits), bias_arg(b), mtl::Arg::B(stats_ids, st_off),
                          mtl::Arg::B(stats_rw, st_off), mtl::Arg::B(v2_vplan), mtl::Arg::V(ra)};
                d.grid[0] = 1;
                d.tg[0] = (uint32_t) n_experts;
                mtl::require_fit(d, "hy4_v2_verify_route_plan");
                ds.push_back(d);
                v2_stats.gpu_route_hits.fetch_add(1, std::memory_order_relaxed);
            }
            const DenseGemvF32& d_sg = gv_big(sg);
            const DenseGemvF32& d_su = gv_big(su);
            const DenseGemvF32& d_rd = gv_big(rd);
            const bool pair_ok = v2_dense.enable_gemv16 && v2_pair_supports(sg->type, su->type) && n_embd % 32 == 0;
            const bool need_fnorm_h = pair_ok || d_sg.has_v2_gemv16() || d_su.has_v2_gemv16() || d_rd.has_v2_gemv16();
            if (need_fnorm_h && !fnorm_h_ready) act_f16(ds, fnorm, fnorm_h, uT * (uint32_t) n_embd);
            if (pair_ok) {
                mtl::Dispatch d;
                d.p = &v2_pair_pipe(sg->type, su->type, T);
                Hy4V2PairArgs pa{(uint32_t) n_embd, (uint32_t) expert_ff, uT,
                                 (uint32_t) hy4q::row_bytes(sg->type, n_embd),
                                 (uint32_t) hy4q::row_bytes(su->type, n_embd), (uint32_t) n_embd,
                                 (uint32_t) expert_ff, INFINITY};
                d.args = {mtl::Arg::B(m->dense, sg->offset), mtl::Arg::B(m->dense, su->offset), mtl::Arg::B(fnorm_h),
                          mtl::Arg::B(sha), mtl::Arg::V(pa)};
                d.grid[0] = ((uint32_t) expert_ff + 7u) / 8u;
                d.tg[0] = 128;
                mtl::require_fit(d, "hy4_v2_gemv16_pair (shexp)");
                ds.push_back(d);
                v2_stats.gemv16_hits.fetch_add(1, std::memory_order_relaxed);
            } else {
                if (d_sg.has_v2_gemv16()) d_sg.append_f16x(ds, m->dense, sg->offset, fnorm_h, (uint32_t) n_embd, shg, (uint32_t) expert_ff, 0, uT);
                else d_sg.append(ds, m->dense, sg->offset, fnorm, (uint32_t) n_embd, shg, (uint32_t) expert_ff, 0, uT);
                if (d_su.has_v2_gemv16()) d_su.append_f16x(ds, m->dense, su->offset, fnorm_h, (uint32_t) n_embd, shu, (uint32_t) expert_ff, 0, uT);
                else d_su.append(ds, m->dense, su->offset, fnorm, (uint32_t) n_embd, shu, (uint32_t) expert_ff, 0, uT);
                glu(ds, shg, shu, sha, (uint32_t) expert_ff, T, INFINITY);
            }
            gv_big(sd).append(ds, m->dense, sd->offset, sha, (uint32_t) expert_ff, sho, (uint32_t) n_embd, 0, uT);
            if (d_rd.has_v2_gemv16()) d_rd.append_f16x(ds, m->dense, rd->offset, fnorm_h, (uint32_t) n_embd, rdown, (uint32_t) latent, 0, uT);
            else d_rd.append(ds, m->dense, rd->offset, fnorm, (uint32_t) n_embd, rdown, (uint32_t) latent, 0, uT);
            act_f16(ds, rdown, rdown_h, uT * (uint32_t) latent);

            const V2MoeDecPipes& md = v2_moe_dec(es.type[kGate], es.type[kUp], es.type[kDown]);
            const mtl::Buffer& uma_W = m->expert_weights();
            const size_t va_off = v2_const_va_off(T, b.ordinal);
            const size_t comb_off = v2_const_comb_off(T, b.ordinal);
            {
                mtl::Dispatch d;
                d.p = &md.p_gu;
                d.args = {mtl::Arg::B(uma_W, es.off[kGate]), mtl::Arg::B(uma_W, es.off[kUp]), mtl::Arg::B(rdown_h),
                          mtl::Arg::B(v2_dec_hh), mtl::Arg::B(v2_vplan), mtl::Arg::B(v2_const_buf, va_off)};
                d.indirect = &v2_vplan;
                d.ind_off = kV2VpIgu * 4u;
                d.tg[0] = 128;
                mtl::require_fit(d, "hy4_v2_moe_gu16");
                ds.push_back(d);
            }
            {
                mtl::Dispatch d;
                d.p = &md.p_dn;
                d.args = {mtl::Arg::B(uma_W, es.off[kDown]), mtl::Arg::B(v2_dec_hh), mtl::Arg::B(ye),
                          mtl::Arg::B(v2_vplan), mtl::Arg::B(v2_const_buf, va_off)};
                d.indirect = &v2_vplan;
                d.ind_off = kV2VpIdn * 4u;
                d.tg[0] = 128;
                mtl::require_fit(d, "hy4_v2_moe_down16_m4");
                ds.push_back(d);
            }
            v2_stats.gemv16_hits.fetch_add(2, std::memory_order_relaxed);
            {
                mtl::Dispatch d;
                d.p = &p_v2_moe_combine;
                d.args = {mtl::Arg::B(ye), mtl::Arg::B(mlat), mtl::Arg::B(v2_vplan),
                          mtl::Arg::B(v2_const_buf, comb_off)};
                d.grid[0] = ((uint32_t) latent + 255u) / 256u;
                d.grid[1] = uT;
                d.tg[0] = 256;
                mtl::require_fit(d, "hy4_flash_moe_combine_latent (v2)");
                ds.push_back(d);
            }
            gv_big(ru).append(ds, m->dense, ru->offset, mlat, (uint32_t) latent, upo, (uint32_t) n_embd, 0, uT);
            {
                ElemArgs a{(uint32_t) n_embd, (uint32_t) n_embd, (uint32_t) n_embd, (uint32_t) n_embd};
                elem(ds, p_add, {mtl::Arg::B(upo), mtl::Arg::B(sho), mtl::Arg::B(ffn_sum), mtl::Arg::V(a)}, a.n, T,
                     "hy4_flash_add_f32");
            }
            ffn_result = &ffn_sum;
        } else {
        // Streaming / dump / forced-routing path: host router cut + ExpertStream
        if (T > Forward::kMaxWindow && !want_dump && gv_big(gi).has_v2_prefill()) {
            if (!fnorm_h_ready) act_f16(ds, fnorm, fnorm_h, uT * (uint32_t) n_embd);
            gv_big(gi).append_f16x(ds, m->dense, gi->offset, fnorm_h, (uint32_t) n_embd, mlogits,
                                   (uint32_t) n_experts, 0, uT);
        } else {
            gv(gi).append(ds, m->dense, gi->offset, fnorm, (uint32_t) n_embd, mlogits, (uint32_t) n_experts, 0, uT);
        }
        {
            mtl::Dispatch d;
            d.p = &p_router;
            RouterArgs a{(uint32_t) n_experts, (uint32_t) topk,   (uint32_t) n_experts, (uint32_t) topk,
                         (uint32_t) topk,      uT,                m->geo.routed_scale,  6.103515625e-5f};
            d.args = {mtl::Arg::B(mlogits), bias_arg(b), mtl::Arg::B(ids), mtl::Arg::B(rw), mtl::Arg::V(a)};
            d.grid[0] = uT;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_flash_router");
            ds.push_back(d);
        }
        // When every expert of every ordinal is resident in RAM (`m->stream.complete()`), SSD read-ahead (`pred`/
        // `pred2` router GEMVs) and the two-half MoE split (`kMoeSplitDefault=2`) do pure overhead with zero SSD
        // misses to overlap; skip both cleanly.
        const bool full_res = m->stream.complete();
        // the next ordinal's router on THIS ordinal's FFN input: the read-ahead's prediction.  Not in a
        // prefill chunk: `ExpertStream::at_layer`'s prompt path streams the WHOLE next layer in rather than a
        // predicted top-k, so the prediction would be computed and thrown away.
        if (!full_res && prefetch_enabled() && T <= Forward::kMaxWindow && b.ordinal + 1 < m->stream.n_layers()) {
            const BW* nb = nullptr;
            for (const BW& c : blk)
                if (c.ordinal == b.ordinal + 1) nb = &c;
            if (nb != nullptr && nb->t[W_GATE_INP] != nullptr) {
                const gguf::Tensor* ngi = nb->t[W_GATE_INP];
                gv(ngi).append(ds, m->dense, ngi->offset, fnorm, (uint32_t) n_embd, pred, (uint32_t) n_experts, 0,
                               uT);
            }
            // and the ordinal after it, from the same input (STRATA_METAL_PREFETCH2 = its top-k): a second, longer
            // lead for the read-ahead.  A GEMV into a buffer only the host reads - no trunk value depends on it.
            if (m->stream.ahead2() > 0 && b.ordinal + 2 < m->stream.n_layers()) {
                const BW* nb2 = nullptr;
                for (const BW& c : blk)
                    if (c.ordinal == b.ordinal + 2) nb2 = &c;
                if (nb2 != nullptr && nb2->t[W_GATE_INP] != nullptr) {
                    const gguf::Tensor* ngi = nb2->t[W_GATE_INP];
                    gv(ngi).append(ds, m->dense, ngi->offset, fnorm, (uint32_t) n_embd, pred2, (uint32_t) n_experts,
                                   0, uT);
                }
            }
        }
        cuts.push_back((int) ds.size());
        cut_block.push_back(b.id);
        // the MoE split (moe_split_min): decided here, from T + residency alone, so the encoder and at_cut agree
        const bool split = !full_res && moe_split_min() > 0 && T >= moe_split_min() && T <= Forward::kMaxWindow &&
                           plan_of(T).subs_for(uT) == 1;
        cut_role.push_back(split ? 1 : 0);

        // Between the router's signal and the wait for the host: what reads only fnorm.
        const DenseGemvF32& d_sg = gv_big(sg);
        const DenseGemvF32& d_su = gv_big(su);
        const DenseGemvF32& d_rd = gv_big(rd);
        const bool str_f16 = (T > Forward::kMaxWindow)
                                 ? (d_sg.has_v2_prefill() && d_su.has_v2_prefill() && d_rd.has_v2_prefill())
                                 : (d_sg.has_v2_gemv16() && d_su.has_v2_gemv16() && d_rd.has_v2_gemv16());
        if (str_f16 && !fnorm_h_ready) act_f16(ds, fnorm, fnorm_h, uT * (uint32_t) n_embd);
        auto shared_expert = [&] {
            if (str_f16 && T <= Forward::kMaxWindow && v2_pair_supports(sg->type, su->type) && n_embd % 32 == 0) {
                mtl::Dispatch d;
                d.p = &v2_pair_pipe(sg->type, su->type, T);
                Hy4V2PairArgs pa{(uint32_t) n_embd, (uint32_t) expert_ff, uT,
                                 (uint32_t) hy4q::row_bytes(sg->type, n_embd),
                                 (uint32_t) hy4q::row_bytes(su->type, n_embd), (uint32_t) n_embd,
                                 (uint32_t) expert_ff, INFINITY};
                d.args = {mtl::Arg::B(m->dense, sg->offset), mtl::Arg::B(m->dense, su->offset), mtl::Arg::B(fnorm_h),
                          mtl::Arg::B(sha), mtl::Arg::V(pa)};
                d.grid[0] = ((uint32_t) expert_ff + 7u) / 8u;
                d.tg[0] = 128;
                mtl::require_fit(d, "hy4_v2_gemv16_pair (stream shexp)");
                ds.push_back(d);
                v2_stats.gemv16_hits.fetch_add(1, std::memory_order_relaxed);
            } else if (str_f16) {
                d_sg.append_f16x(ds, m->dense, sg->offset, fnorm_h, (uint32_t) n_embd, shg, (uint32_t) expert_ff, 0, uT);
                d_su.append_f16x(ds, m->dense, su->offset, fnorm_h, (uint32_t) n_embd, shu, (uint32_t) expert_ff, 0, uT);
                glu(ds, shg, shu, sha, (uint32_t) expert_ff, T, INFINITY);
            } else {
                d_sg.append(ds, m->dense, sg->offset, fnorm, (uint32_t) n_embd, shg, (uint32_t) expert_ff, 0, uT);
                d_su.append(ds, m->dense, su->offset, fnorm, (uint32_t) n_embd, shu, (uint32_t) expert_ff, 0, uT);
                glu(ds, shg, shu, sha, (uint32_t) expert_ff, T, INFINITY);
            }
            gv_big(sd).append(ds, m->dense, sd->offset, sha, (uint32_t) expert_ff, sho, (uint32_t) n_embd, 0, uT);
        };
        const bool early = shared_early();
        if (early) shared_expert();
        if (str_f16) d_rd.append_f16x(ds, m->dense, rd->offset, fnorm_h, (uint32_t) n_embd, rdown, (uint32_t) latent, 0, uT);
        else d_rd.append(ds, m->dense, rd->offset, fnorm, (uint32_t) n_embd, rdown, (uint32_t) latent, 0, uT);
        cut_wait.push_back(early ? (int) ds.size() : cuts.back());
        const MoeF32& mo = moe(es.type[kGate], es.type[kUp], es.type[kDown]);
        MoeArgs ma{};
        ma.gate_off = 0;
        ma.up_off = m->stream.up_in_slot(b.ordinal);
        ma.down_off = m->stream.down_in_slot(b.ordinal);
        ma.gu_stride = 16384;   // the arena addresses a slot by its 16 KiB page (stream.h's smap)
        ma.d_stride = 16384;
        ma.gu_row = (uint32_t) hy4q::row_bytes(es.type[kGate], latent);
        ma.d_row = (uint32_t) hy4q::row_bytes(es.type[kDown], expert_ff);
        ma.n_latent = (uint32_t) latent;
        ma.n_ff = (uint32_t) expert_ff;
        ma.topk = (uint32_t) topk;
        ma.limit = b.clamp;
        const uint32_t up_row = (uint32_t) hy4q::row_bytes(es.type[kUp], latent);
        // The experts in SUB-BATCHES of positions (MoeSlots' note): h, its prepared plane and ye are indexed by
        // entry, so a chunk of 1024 x 16 entries would need 635 MB of them.  Every sub-batch reads the same
        // experts out of the arena - the SSD read happened once per chunk, at the cut above - and an entry's
        // arithmetic cannot see which sub-batch it is in, so this changes no value.
        MoeSlots& ps = plan_of(T);
        const mtl::Buffer& pb = plan_buf(T);
        // One dispatch per arena BUFFER, and only for the buffers the arena really has: the plan is laid out for
        // the maximum of four (its sections must exist before the arena is built - main.cpp's ordering), but a
        // dispatch for a buffer that does not exist has every group slot empty and STILL launches g_max x
        // (n_ff / rows per group) thread groups, 49k of them at a prefill chunk's g_max of 512.
        const uint32_t nch = std::min(ps.n_chunk, (uint32_t) std::max(1, m->stream.n_chunks()));
        for (uint32_t s = 0; s < ps.subs_for(uT); ++s) {
            const uint32_t t0 = ps.sub_first(s), nt = ps.sub_tokens(uT, s);
            MoeArgs sa = ma;
            sa.n_tok = nt;
            const size_t xo = 4 * (size_t) t0 * (size_t) latent;
            const size_t xo_in = pf.probe == 2 && pr_in_chunk ? 0 : xo;
            mo.append_xprep_x(ds, rdown, xo_in, xp, nt);   // nothing for IQ2_XXS gate/up (raw plane)
            // gate/up, prepare h, down - over the plan `p` (the whole plan, or one half of a split one)
            // a decode window's grids come from moe_ind (moe_indirect): exactly the groups of this half and chunk
            const bool ind = moe_indirect() && T <= Forward::kMaxWindow && ps.subs_for(uT) == 1 && nch <= kMaxArenaChunks;
            auto indirect = [&](int h, uint32_t c, int kind, size_t before) {
                if (!ind || ds.size() == before) return;   // append_* emitted nothing
                mtl::Dispatch& d = ds.back();
                moe_gx.at((size_t) b.ordinal)[(size_t) kind] = d.grid[0];
                d.indirect = &moe_ind;
                d.ind_off = 4 * 3 * (((size_t) h * kMaxArenaChunks + c) * 2 + (size_t) kind);
            };
            auto half = [&](const mtl::Buffer& p, int h) {
                if (mo.split_gu()) {
                    size_t at = ds.size();
                    for (uint32_t c = 0; c < nch; ++c) {
                        const size_t n0 = ds.size();
                        mo.append_gate(ds, ps.for_chunk(sa, c, s), m->stream.chunk((int) c), p, rdown, xo_in, xp, hbuf);
                        indirect(h, c, 0, n0);
                    }
                    relax_after(ds, at, kOverlapMoeGu);
                    MoeArgs sa_up = sa;
                    sa_up.gu_row = up_row;
                    at = ds.size();
                    for (uint32_t c = 0; c < nch; ++c) {
                        const size_t n0 = ds.size();
                        mo.append_up_glu(ds, ps.for_chunk(sa_up, c, s), m->stream.chunk((int) c), p, rdown, xo_in, xp, hbuf);
                        indirect(h, c, 0, n0);
                    }
                    relax_after(ds, at, kOverlapMoeGu);
                } else {
                    size_t at = ds.size();
                    for (uint32_t c = 0; c < nch; ++c) {
                        const size_t n0 = ds.size();
                        mo.append_gu(ds, ps.for_chunk(sa, c, s), m->stream.chunk((int) c), p, rdown, xo_in, xp, hbuf);
                        indirect(h, c, 0, n0);
                    }
                    relax_after(ds, at, kOverlapMoeGu);   // the arena chunks hold disjoint groups, so disjoint entry rows
                }
                mo.append_xprep_h(ds, hbuf, hp, nt * (uint32_t) topk);
                size_t at = ds.size();
                for (uint32_t c = 0; c < nch; ++c) {
                    const size_t n0 = ds.size();
                    mo.append_down(ds, ps.for_chunk(sa, c, s), m->stream.chunk((int) c), p, hbuf, hp, ye);
                    indirect(h, c, 1, n0);
                }
                relax_after(ds, at, kOverlapMoeDown);
            };
            // A PREFILL chunk's experts as a grouped GEMM (mm_active): the same plan, plus a tile list per
            // (sub-batch, chunk) that at_cut fills, and an indirect grid of exactly that list's length.  No
            // xprep of h - the down GEMM dequantizes Q4_K itself and reads h as the f32 it is - and gate/up reads
            // the raw x plane (IQ2_XXS always did).  The combine below is decode's, in slot order.
            if (mm_active(b.ordinal, T, nch)) {
                const MoeMmF32& mm = moe_mm(es.type[kGate], es.type[kDown]);
                Hy4FlashMmArgs mmb{};
                mmb.gate_off = ma.gate_off;
                mmb.up_off = ma.up_off;
                mmb.down_off = ma.down_off;
                mmb.gu_stride = ma.gu_stride;
                mmb.d_stride = ma.d_stride;
                mmb.gu_row = ma.gu_row;
                mmb.d_row = ma.d_row;
                mmb.n_latent = ma.n_latent;
                mmb.n_ff = ma.n_ff;
                mmb.n_tile = mm_cap;   // the guard's bound; the real count is the indirect grid's y
                mmb.limit = ma.limit;
                auto mm_ind_at = [&](uint32_t c, int kind, size_t before) {
                    if (ds.size() == before) return;
                    const size_t slot = (size_t) s * ps.n_chunk + c;
                    mtl::Dispatch& d = ds.back();
                    mm_gx.at((size_t) b.ordinal)[(size_t) kind] = d.grid[0];
                    d.indirect = &mm_ind;
                    d.ind_off = 4 * 3 * (slot * 2 + (size_t) kind);
                };
                size_t at = ds.size();
                for (uint32_t c = 0; c < nch; ++c) {
                    const MoeArgs ca = ps.for_chunk(sa, c, s);
                    Hy4FlashMmArgs a = mmb;
                    a.off_gexp = ca.off_gexp;
                    a.off_gstart = ca.off_gstart;
                    a.off_etok = ca.off_etok;
                    a.off_ew = ca.off_ew;
                    const size_t to = 4ull * 2 * mm_cap * ((size_t) s * ps.n_chunk + c);
                    const size_t n0 = ds.size();
                    mm.append_gu(ds, a, m->stream.chunk((int) c), pb, mm_tiles, rdown, xo_in, hbuf, to);
                    if (ds.size() > n0) (use_mpp ? moe_mpp_hits : moe_sg_hits)++;
                    mm_ind_at(c, 0, n0);
                }
                relax_after(ds, at, kOverlapMoeGu);
                at = ds.size();
                for (uint32_t c = 0; c < nch; ++c) {
                    const MoeArgs ca = ps.for_chunk(sa, c, s);
                    Hy4FlashMmArgs a = mmb;
                    a.off_gexp = ca.off_gexp;
                    a.off_gstart = ca.off_gstart;
                    a.off_etok = ca.off_etok;
                    a.off_ew = ca.off_ew;
                    const size_t to = 4ull * 2 * mm_cap * ((size_t) s * ps.n_chunk + c);
                    const size_t n0 = ds.size();
                    mm.append_down(ds, a, m->stream.chunk((int) c), pb, mm_tiles, hbuf, ye, to);
                    if (ds.size() > n0) (use_mpp ? moe_mpp_hits : moe_sg_hits)++;
                    mm_ind_at(c, 1, n0);
                }
                relax_after(ds, at, kOverlapMoeDown);
            } else if (split) {
                // The resident half runs between the second cut's signal and its wait, i.e. while the host waits
                // for the SSD (finish_layer); the late half after it.  The late half's prepare rewrites the resident
                // rows of the prepared plane from the same h, so they come out the same; Metal's hazard tracking
                // orders the two halves' encoders (every buffer here is a tracked shared buffer).
                cuts.push_back(cut_wait.back());
                cut_block.push_back(b.id);
                cut_role.push_back(2);
                half(pb, 0);
                cut_wait.push_back((int) ds.size());
                half(plan_b, 1);
            } else {
                half(pb, 0);
            }
            mo.append_combine(ds, ps.for_chunk(sa, 0, s), ye, pb, mlat, xo);
        }

        gv_big(ru).append(ds, m->dense, ru->offset, mlat, (uint32_t) latent, upo, (uint32_t) n_embd, 0, uT);
        if (!early) shared_expert();   // HY4_FLASH_SHARED_EARLY=0: after the routed experts, inside the wait
        {
            ElemArgs a{(uint32_t) n_embd, (uint32_t) n_embd, (uint32_t) n_embd, (uint32_t) n_embd};
            elem(ds, p_add, {mtl::Arg::B(upo), mtl::Arg::B(sho), mtl::Arg::B(ffn_sum), mtl::Arg::V(a)}, a.n, T,
                 "hy4_flash_add_f32");
        }
        ffn_result = &ffn_sum;
        }   // end else (!v2_pf_moe && !v2_dec_moe)
    }
    post_norm_hc_post(ds, *ffn_result, b.t[W_POST_FFW], fout, hc_mid, post_f, out, T, want_dump);
}

void Forward::Impl::encode_head(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, int x_t0, int T,
                                bool with_logits, bool want_dump) {
    const uint32_t uT = (uint32_t) T;
    const size_t xo = 4 * (size_t) x_t0 * (size_t) hcw;   // the head's own buffers are indexed from 0
    const DenseGemvF32& d_out = gv(h_out, v3_head_f16);
    const bool use_head_f16 =
        v3_head_f16 && with_logits && ((T > Forward::kMaxWindow) ? d_out.has_v2_prefill() : d_out.has_v2_gemv16());
    bool rnorm_h_ready = false;
    if (v3_use_hcp && !want_dump && T <= Forward::kMaxWindow && hc == 4 && n_embd == 3072 &&
        v3_hc_part.handle != nullptr && v3_hc_supports(h_fn->type)) {
        const uint32_t part_elems = (uint32_t) hcw / kV3HcParts;
        {
            Hy4V3HcPartArgs pa{(uint32_t) n_embd, (uint32_t) hcw,
                               (uint32_t) hy4q::row_bytes(h_fn->type, hcw), (uint32_t) hc, kV3HcParts, part_elems};
            mtl::Dispatch d;
            d.p = &v3_hc_part_pipe(h_fn->type);
            d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(m->dense, h_fn->offset), mtl::Arg::B(v3_hc_part),
                      mtl::Arg::V(pa)};
            d.grid[0] = uT;
            d.grid[1] = kV3HcParts;
            d.tg[0] = 128;
            mtl::require_fit(d, "hy4_v3_hc_mix_part (head)");
            ds.push_back(d);
        }
        {
            Hy4V3HcReduceArgs ra{(uint32_t) n_embd, (uint32_t) hcw, (uint32_t) n_embd, (uint32_t) n_embd,
                                 (uint32_t) n_embd, kV3HcParts, 0u,
                                 1u | (use_head_f16 ? 2u : 0u) | 8u,
                                 eps, eps, m->geo.hc_eps, m->geo.hc_magnitude};
            mtl::Dispatch d;
            d.p = &p_v3_hc_reduce;
            d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(v3_hc_part), mtl::Arg::B(m->dense, h_scale->offset),
                      mtl::Arg::B(m->dense, h_base->offset), mtl::Arg::B(pre_a), mtl::Arg::B(post_a),
                      mtl::Arg::B(h_cur), mtl::Arg::B(m->dense, h_norm->offset), mtl::Arg::B(v2_act_h),
                      mtl::Arg::B(h_rnorm), mtl::Arg::V(ra)};
            d.grid[0] = uT;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_v3_hc_reduce_norm_acc (head)");
            ds.push_back(d);
        }
        v2_stats.hcp_v3_hits.fetch_add(1, std::memory_order_relaxed);
        rnorm_h_ready = use_head_f16;
    } else {
        rms(ds, x, xo, (uint32_t) hcw, nullptr, flat, 0, (uint32_t) hcw, (uint32_t) hcw, T, eps);
        gv(h_fn).append(ds, m->dense, h_fn->offset, flat, (uint32_t) hcw, h_mixes, (uint32_t) hc, 0, uT);
        {
            mtl::Dispatch d;
            d.p = &p_hc_head;
            HcArgs a{(uint32_t) n_embd, (uint32_t) hcw, (uint32_t) hc, (uint32_t) n_embd, m->geo.hc_eps,
                     m->geo.hc_magnitude};
            d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(h_mixes), mtl::Arg::B(m->dense, h_scale->offset),
                      mtl::Arg::B(m->dense, h_base->offset), mtl::Arg::B(pre_a), mtl::Arg::B(post_a),
                      mtl::Arg::B(h_cur), mtl::Arg::V(a)};
            d.grid[0] = uT;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_flash_hc_mix (head)");
            ds.push_back(d);
        }
        rms(ds, h_cur, 0, (uint32_t) n_embd, h_norm, h_rnorm, 0, (uint32_t) n_embd, (uint32_t) n_embd, T, eps);
    }
    if (!with_logits) return;   // the MTP block's `h` only (PrefillSink::hidden)
    if (use_head_f16 && rnorm_h_ready) {
        d_out.append_f16x(ds, m->dense, h_out->offset, v2_act_h, (uint32_t) n_embd, logits_b, (uint32_t) vocab, 0, uT);
    } else {
        d_out.append(ds, m->dense, h_out->offset, h_rnorm, (uint32_t) n_embd, logits_b, (uint32_t) vocab, 0, uT);
    }
    {
        mtl::Dispatch d;
        d.p = &p_argmax;
        ArgmaxArgs a{(uint32_t) vocab, (uint32_t) vocab};
        d.args = {mtl::Arg::B(logits_b), mtl::Arg::B(argmax_b), mtl::Arg::V(a)};
        d.grid[0] = uT;
        d.tg[0] = 1024;   // hy4_flash_attn.metal: the winner does not depend on the thread count
        mtl::require_fit(d, "hy4_flash_argmax");
        ds.push_back(d);
    }
}

/// One head sub-batch as its own command buffer, and the last row kept (`last_token`).  T <= hsub.
std::string Forward::Impl::run_head(const mtl::Buffer& x, int x_t0, int T) {
    if (T < 1 || T > hsub)
        return "the head was asked for " + std::to_string(T) + " positions, its buffers hold " +
               std::to_string(hsub);
    std::vector<mtl::Dispatch> ds;
    encode_head(ds, x, x_t0, T);
    tm.gpu_ms += cx->run_graph(ds) * 1e3;
    std::memcpy(last_log.data(), logits_b.as<float>() + (size_t) (T - 1) * (size_t) vocab, 4 * (size_t) vocab);
    last_tok = argmax_b.as<int32_t>()[T - 1];
    return {};
}

/// The HC head and output_norm for T <= hsub positions, without the vocabulary GEMV: h_rnorm holds the rows after.
std::string Forward::Impl::run_hidden(const mtl::Buffer& x, int x_t0, int T) {
    if (T < 1 || T > hsub)
        return "the head was asked for " + std::to_string(T) + " positions, its buffers hold " +
               std::to_string(hsub);
    std::vector<mtl::Dispatch> ds;
    encode_head(ds, x, x_t0, T, false);
    tm.gpu_ms += cx->run_graph(ds) * 1e3;
    return {};
}

/// Every position >= p0 is about to be (re)written, so a pooled key whose group reaches p0 or past it is stale:
/// a rejected speculative window may have completed that group with a token that is not the sequence's.
/// For a run that only moves forward this is a no-op (pools_done is exactly p0 / kpool after the previous run).
void Forward::Impl::clamp_pools(int p0_) {
    const int keep = p0_ / idx_kpool;
    for (int32_t& d : pools_done) d = std::min(d, keep);
}

// ---- the host's turn -----------------------------------------------------------------------------------------------
void Forward::Impl::at_cut(int s) {
    const double t0 = mtl::now_s();
    moe_cuts++;
    if (cut_role[(size_t) s] == 2) {   // the split layer's second cut: wait for its late experts, then read ahead
        m->stream.finish_layer();
        tm.host_cut_ms += (mtl::now_s() - t0) * 1e3;
        return;
    }
    const bool split = cut_role[(size_t) s] == 1;
    const int l = cut_block[(size_t) s];
    const BW& b = blk[(size_t) l];
    const int o = b.ordinal;
    int32_t* id = ids.as<int32_t>();
    float* w = rw.as<float>();
    // THE ROUTER'S IDS CROSS FROM THE GPU TO THE HOST HERE, so they are checked here, BEFORE anything indexes
    // with them.  A nan anywhere upstream reaches the router as a nan logit, and a top-k scan whose comparisons
    // are all false yields values that are not expert ids at all; using one indexes `smap`, `mlogits` or the
    // router's bias row out of bounds, which SEGFAULTS the engine instead of ending the request.  The offenders
    // are clamped to 0 - the window's numbers are discarded by the caller anyway - and the request ends with the
    // `nonfinite` sentinel.
    //
    // It runs TWICE on purpose: once on what the GPU produced, and again after `--force-topk` has overwritten the
    // ids from a file, because that file is an untrusted input too.  Both calls must stay AHEAD of every use of
    // the ids: the forced path and the router_biased mutation below each index `mlogits` and the bias row with
    // them.
    auto guard_ids = [&](const char* whose) {
        int bad_id = -1, bad_at = -1;
        for (int i = 0; i < n_tok * topk; ++i)
            if (id[i] < 0 || id[i] >= n_experts) {
                if (bad_at < 0) { bad_id = id[i]; bad_at = i; }
                id[i] = 0;
            }
        if (bad_at >= 0 && cut_err.empty())
            cut_err = std::string(Forward::kNonfinite) + ": ordinal " + std::to_string(o) + " token " +
                      std::to_string(bad_at / topk) + ": " + whose + " expert " + std::to_string(bad_id) +
                      ", outside 0.." + std::to_string(n_experts - 1) + " - the request ends here (ADR §4.2)";
        return bad_at < 0;
    };
    if (!guard_ids("the router chose")) {
        tm.host_cut_ms += (mtl::now_s() - t0) * 1e3;
        return;
    }
    const int32_t* ftk = inj != nullptr ? inj->topk : nullptr;
    if (ftk == nullptr && pr_in_chunk && pr_force != nullptr) {
        if (p0 + n_tok <= pr_n) ftk = pr_force + ((size_t) o * pr_n + p0) * topk;
        else if (cut_err.empty())   // never silently unforced: the judge would compare a run it did not ask for
            cut_err = "set_prompt_routing was given " + std::to_string(pr_n) + " positions but the prompt reached " +
                      std::to_string(p0 + n_tok);
    }
    if (ftk != nullptr) {
        // the reference's routing, with OUR probabilities behind the weights (--force-topk removes the
        // near-tie flips without replacing the arithmetic)
        const float* lg = mlogits.as<float>();
        for (int t = 0; t < n_tok; ++t)
            for (int k = 0; k < topk; ++k) id[(size_t) t * topk + k] = ftk[(size_t) t * topk + k];
        if (!guard_ids("the injected --force-topk file names")) {
            tm.host_cut_ms += (mtl::now_s() - t0) * 1e3;
            return;
        }
        for (int t = 0; t < n_tok; ++t) {
            double sum = 0;
            for (int k = 0; k < topk; ++k) {
                const int32_t e = id[(size_t) t * topk + k];
                w[(size_t) t * topk + k] = 1.0f / (1.0f + std::exp(-lg[(size_t) t * n_experts + e]));
            }
            for (int k = 0; k < topk; ++k) sum += w[(size_t) t * topk + k];
            const float den = std::max((float) sum, 6.103515625e-5f);
            for (int k = 0; k < topk; ++k) w[(size_t) t * topk + k] = w[(size_t) t * topk + k] / den * m->geo.routed_scale;
        }
    }
    // for the read-ahead accuracy measurement: what this ordinal really wanted, and what the previous one predicted
    if (exp_stats_on) {
        exp_stats.observe_layer_host(pr_in_chunk ? StatsPhase::Prefill : StatsPhase::Decode, o, id, w, n_tok,
                                     m->geo.routed_scale);
    }
    if (!routed.empty()) {
        const size_t at = (size_t) o * n_tok * topk;
        if (at + (size_t) n_tok * topk <= routed.size())
            std::memcpy(&routed[at], id, (size_t) n_tok * topk * 4);
    }
    if (mut.router_biased) {
        // the mutation: the weight comes from the BIASED probability instead of the unbiased one, which costs the
        // weights most of their accuracy, so gate 1 must catch it.
        const float* lg = mlogits.as<float>();
        const float* bias = (const float*) ((const uint8_t*) m->dense.ptr + b.t[W_PROBS_B]->offset);
        for (int t = 0; t < n_tok; ++t) {
            float sum = 0;
            for (int k = 0; k < topk; ++k) {
                const int32_t e = id[(size_t) t * topk + k];
                w[(size_t) t * topk + k] = 1.0f / (1.0f + std::exp(-lg[(size_t) t * n_experts + e])) + bias[e];
                sum += w[(size_t) t * topk + k];
            }
            const float den = std::max(sum, 6.103515625e-5f);
            for (int k = 0; k < topk; ++k)
                w[(size_t) t * topk + k] = w[(size_t) t * topk + k] / den * m->geo.routed_scale;
        }
    }
    const bool full_res = m->stream.complete();
    const float* pr = (!full_res && prefetch_enabled()) ? pred.as<float>() : nullptr;
    if (pr != nullptr && !predicted.empty() && o + 1 < m->stream.n_layers()) {
        // the top-k of the prediction, the same rule the stream's read-ahead uses
        const size_t at = (size_t) (o + 1) * n_tok * topk;
        if (at + (size_t) n_tok * topk <= predicted.size())
            for (int t = 0; t < n_tok; ++t) {
                std::vector<int32_t> idx((size_t) n_experts);
                for (int e = 0; e < n_experts; ++e) idx[(size_t) e] = e;
                const float* row = pr + (size_t) t * n_experts;
                std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                                  [&](int32_t x, int32_t y) { return row[x] > row[y] || (row[x] == row[y] && x < y); });
                for (int k = 0; k < topk; ++k) predicted[at + (size_t) t * topk + k] = idx[(size_t) k];
            }
    }
    if (!all_logits.empty()) {
        const size_t at = (size_t) o * n_tok * n_experts;
        if (at + (size_t) n_tok * n_experts <= all_logits.size())
            std::memcpy(&all_logits[at], mlogits.ptr, (size_t) n_tok * n_experts * 4);
    }
    const float* pr2 = pr != nullptr && m->stream.ahead2() > 0 ? pred2.as<float>() : nullptr;
    if (split) m->stream.begin_layer(o, n_tok, topk, id, prefetch_enabled() ? pr : nullptr,
                                     prefetch_enabled() ? pr2 : nullptr);
    else strata::hy4_flash::at_cut(*m, o, n_tok, topk, id, pr, pr2);
    bool absent = false;
    MoeSlots& ps = plan_of(n_tok);
    std::function<bool(int32_t)> late;
    // THE PARTITION: an expert whose bytes are still on their way goes to the late half.  It must reach fill() -
    // without it every group lands in the resident half, which then reads slots the SSD is still writing.
    if (split) late = [&](int32_t ex) { return m->stream.pending(o, ex); };
    const std::string e = ps.fill(id, w, (uint32_t) n_tok, (uint32_t) topk, [&](int32_t ex) {
        // split: a late expert has its slot already, its bytes arrive before the late half runs
        const uint32_t code = split ? m->stream.slot_code_of(o, ex) : m->stream.smap_of(o, ex);
        if (code == 0xFFFFFFFFu) {
            absent = true;   // at_layer should have put every demanded expert in place; reading slot 0 would be
            return MoeSlots::Place{0, 0};   // another expert's bytes, so this ends the run instead
        }
        return MoeSlots::Place{(int32_t) (code & kArenaPageMask), (int) (code >> kArenaChunkShift)};
    }, late);
    if (absent && cut_err.empty())
        cut_err = "ordinal " + std::to_string(o) + ": an expert the window asked for is not in the arena";
    if (!e.empty() && cut_err.empty()) cut_err = "ordinal " + std::to_string(o) + ": " + e;
    if (split) {
        ps.split_plans(plan_a_host, plan_b_host);
        std::memcpy(plan_buf(n_tok).ptr, plan_a_host.data(), plan_a_host.size() * 4);
        std::memcpy(plan_b.ptr, plan_b_host.data(), plan_b_host.size() * 4);
    } else {
        std::memcpy(plan_buf(n_tok).ptr, ps.buf.data(), ps.buf.size() * 4);
    }
    // the prefill GEMM's tile lists and grids, for the layer this cut is about to release
    if (mm_active(o, n_tok, std::min(ps.n_chunk, (uint32_t) std::max(1, m->stream.n_chunks())))) {
        const int tm = moe_mm_tile(moe_mm_mode(), use_mpp).tm;
        for (uint32_t s = 0; s < ps.subs_for((uint32_t) n_tok); ++s)
            for (uint32_t c = 0; c < ps.n_chunk; ++c) {
                const size_t slot = (size_t) s * ps.n_chunk + c;
                if (slot >= mm_slots) break;   // laid out for tcap; a shorter window uses fewer slots
                const int32_t* gs = ps.buf.data() + (size_t) s * ps.plan_stride + ps.off_gstart + c * (ps.g_max + 1);
                const uint32_t n = MoeMmF32::tiles_into(gs, ps.g_max, tm,
                                                        mm_tiles.as<int32_t>() + 2 * mm_cap * slot, mm_cap);
                if (n > mm_cap) {
                    // tile_cap is provably enough, so this is unreachable - but the recovery must not leave the
                    // REST of the grids at the previous layer's values, because cut_err is only read after the
                    // command buffer has run.  Empty every slot, then stop.
                    std::memset(mm_ind.ptr, 0, mm_ind.bytes);
                    if (cut_err.empty())
                        cut_err = "ordinal " + std::to_string(o) + ": the MoE tile list of sub-batch " +
                                  std::to_string(s) + " chunk " + std::to_string(c) + " needs more than " +
                                  std::to_string(mm_cap) + " tiles";
                    return;
                }
                uint32_t* g = mm_ind.as<uint32_t>() + 3 * slot * 2;
                for (int kind = 0; kind < 2; ++kind) {
                    g[3 * kind] = mm_gx.at((size_t) o)[(size_t) kind];
                    g[3 * kind + 1] = n;
                    g[3 * kind + 2] = 1;
                }
            }
    }
    if (moe_indirect() && n_tok <= Forward::kMaxWindow && ps.subs_for((uint32_t) n_tok) == 1) {
        // the grids of this layer's MoE dispatches: (width, groups of that half in that chunk, 1).  The groups of a
        // chunk are packed from slot 0 (MoeSlots::fill), resident ones first when split (n_res).
        uint32_t* g = moe_ind.as<uint32_t>();
        for (uint32_t c = 0; c < ps.n_chunk && c < kMaxArenaChunks; ++c) {
            uint32_t total = 0;
            const int32_t* gs = ps.buf.data() + ps.off_gstart + c * (ps.g_max + 1);
            while (total < ps.g_max && gs[total + 1] > gs[total]) ++total;
            const uint32_t res = split ? ps.n_res[c] : total;
            for (int h = 0; h < 2; ++h)
                for (int kind = 0; kind < 2; ++kind) {
                    uint32_t* x = g + 3 * ((((size_t) h * kMaxArenaChunks) + c) * 2 + (size_t) kind);
                    x[0] = moe_gx.at((size_t) o)[(size_t) kind];
                    x[1] = h == 0 ? res : total - res;
                    x[2] = 1;
                }
        }
    }
    if (in_full_window && !pr_in_chunk && l + 1 < (int) blk.size()) {
        const BW& nb = blk[(size_t) (l + 1)];
        if (nb.engram_table >= 0 && nb.engram_table < kEngramSlots) {
            if (const std::string ee = engram_rows_for(nb.id, n_tok, engram_slot(nb, n_tok));
                !ee.empty() && cut_err.empty())
                cut_err = ee;
        }
    }
    tm.host_cut_ms += (mtl::now_s() - t0) * 1e3;
}

// ---- windows -------------------------------------------------------------------------------------------------------
std::string Forward::Impl::prepare_window(const int32_t* all_tokens, int p0_, int T, bool need_engram,
                                          bool zero_idx_scratch) {
    p0 = p0_;
    n_tok = T;
    cur_mla_bucket = (p0_ < 128) ? 0u : ((p0_ < 256) ? 1u : 2u);
    cut_err.clear();
    // Only zero indexer scratch when a dump or injection needs untouched tail columns to be deterministic:
    // normal decode/prefill kernels strictly read within [0, nv) written by the current window's score/topk kernels.
    if (zero_idx_scratch) {
        const size_t rows = (size_t) T;
        if (score.ptr != nullptr)
            std::memset(score.ptr, 0, std::min(score.bytes, 4 * rows * ((size_t) ctx / (size_t) idx_kpool + 1)));
        if (sel.ptr != nullptr) std::memset(sel.ptr, 0, std::min(sel.bytes, 4 * rows * (size_t) Forward::kSelCap));
        if (nsel.ptr != nullptr) std::memset(nsel.ptr, 0, std::min(nsel.bytes, 4 * rows));
    }
    int32_t* pb = pos_b.as<int32_t>();
    for (int t = 0; t < T; ++t) pb[t] = p0 + t;
    if (images()) {
        // The three RoPE planes, beside the sequential positions rather than instead of them: the indexer,
        // the KV cache and the causal bound all keep reading pos_b.  Inside the prompt the planes come from
        // the table the request supplied; past it every axis is `index + delta`, which is upstream's
        // "constant position offset after the prompt" and is why decode needs no table at all.
        int32_t* rp = rope_pos.as<int32_t>();
        const size_t plane = rope_plane();
        for (int t = 0; t < T; ++t) {
            const int64_t i = (int64_t) p0 + t;
            for (int ax = 0; ax < 3; ++ax)
                rp[(size_t) ax * plane + (size_t) t] =
                    (img_axes != nullptr && i < img_axes_len)
                        ? img_axes[(size_t) ax * (size_t) img_axes_len + (size_t) i]
                        : (int32_t) i + img_delta;
        }
    }
    if (!need_engram) return {};
    if (!eng_ready) return "a block with an Engram table was asked for, but Engram was not initialized";
    const int np = m->geo.engram_predecessors();
    std::vector<int32_t> prev((size_t) T * (size_t) std::max(np, 1), 0);
    for (int t = 0; t < T; ++t)
        for (int s = 1; s <= np; ++s) {
            const int p = p0 + t - s;
            prev[(size_t) t * np + (np - s)] = p >= 0 ? all_tokens[p] : 0;
        }
    if (const std::string e = eng.issue(all_tokens + p0, pb, prev.data(), T, p0_); !e.empty()) return e;
    return {};
}

void Forward::Impl::prefetch_next_engram(const int32_t* all_tokens, int next_p0, int next_T) {
    if (!eng_ready || all_tokens == nullptr || next_p0 < 0 || next_T <= 0) return;
    if (const char* e = std::getenv("STRATA_METAL_ENGRAM_PREFETCH"); e != nullptr && *e != '\0' && std::atoi(e) == 0)
        return;
    std::vector<int32_t> pb((size_t) next_T);
    for (int t = 0; t < next_T; ++t) pb[(size_t) t] = next_p0 + t;
    const int np = m->geo.engram_predecessors();
    std::vector<int32_t> prev((size_t) next_T * (size_t) std::max(np, 1), 0);
    for (int t = 0; t < next_T; ++t)
        for (int s = 1; s <= np; ++s) {
            const int p = next_p0 + t - s;
            prev[(size_t) t * np + (np - s)] = p >= 0 ? all_tokens[p] : 0;
        }
    (void) eng.prefetch_next(all_tokens + next_p0, pb.data(), prev.data(), next_T, next_p0);
}

void Forward::Impl::dump_block(const BW& b, int T, Dump* dump, const Inject& injected,
                              const mtl::Buffer& in_buf, const mtl::Buffer& out_buf) {
    if (dump == nullptr || !dump->on()) return;
    const std::string sfx = "-" + std::to_string(b.id);
    const int H = b.heads;
    auto per = [&](const char* name, const mtl::Buffer& buf, std::vector<int64_t> ne_one, int pos_axis,
                   size_t floats_per_pos) {
        dump->add(std::string(name) + sfx, "f32", std::move(ne_one), pos_axis, buf.ptr, 4 * floats_per_pos, T);
    };
    // the INPUT node under the reference's name for it, so gate 1 can check that the injection took (it demands
    // that this node be bitwise the reference's)
    const void* in_ptr = injected.hc != nullptr ? (const void*) injected.hc : (const void*) in_buf.ptr;
    if (b.id == 0)
        dump->add("hc_init", "f32", {n_embd, hc}, 1, in_ptr, 4 * (size_t) hcw, T);
    else
        dump->add("l_out-" + std::to_string(b.id - 1), "f32", {n_embd, hc}, 1, in_ptr, 4 * (size_t) hcw, T);
    if (b.engram_table >= 0) {
        dump->add("engram_rows_normed" + sfx, "f32", {m->geo.engram_lookup_dim()}, 2, eng_r.ptr,
                  4 * (size_t) m->geo.engram_lookup_dim(), T);
        per("engram_kv", eng_kv, {n_embd, hc + 1}, 1, (size_t) (hc + 1) * n_embd);
        per("engram_dot", eng_dot, {1, hc}, 1, (size_t) hc);
        per("engram_gate", eng_gate, {1, hc}, 1, (size_t) hc);
        per("engram_delta", eng_delta, {n_embd, hc}, 1, (size_t) hcw);
        per("engram_out", hc_eng, {n_embd, hc}, 1, (size_t) hcw);
    }
    // the reference dumps hc_mixes / hc_pre / hc_post_gate TWICE a block (once per half) and check_block.py's
    // Dump.get() returns the first, which is the attention half's - so that is the one written here.
    per("hc_mixes", mixes_a, {2 * hc}, 2, (size_t) 2 * hc);
    per("hc_pre", pre_a, {hc}, 2, (size_t) hc);
    per("hc_post_gate", post_a, {hc}, 2, (size_t) hc);
    per("attn_norm", anorm, {n_embd}, 2, (size_t) n_embd);
    per("q_resid", q_resid, {m->geo.q_lora_rank}, 2, (size_t) m->geo.q_lora_rank);
    per("kv_cmpr", kvn, {kv_lora}, 2, (size_t) kv_lora);
    per("k_pe", kpe, {rope_dim, 1}, 1, (size_t) rope_dim);
    per("q_pe", qpe, {rope_dim, H}, 1, (size_t) H * rope_dim);
    per("attn_kqv", kqv, {H * v_mla}, 2, (size_t) H * v_mla);
    per("attn_gated", gated, {H * v_mla}, 2, (size_t) H * v_mla);
    per("attn_out", attn_out, {n_embd}, 2, (size_t) n_embd);
    per("hc_attn_out", hc_mid, {n_embd, hc}, 1, (size_t) hcw);
    per("ffn_norm", fnorm, {n_embd}, 2, (size_t) n_embd);
    if (b.has_indexer) {
        per("indexer_k", ik, {idx_dim}, 2, (size_t) idx_dim);
        per("indexer_q", iq, {idx_dim, idx_heads}, 1, (size_t) idx_heads * idx_dim);
        per("indexer_weights", iw, {idx_heads}, 2, (size_t) idx_heads);
        // The score row is this engine's own width (max_context / kpool + 1) rather than the reference's padding.
        //
        // DUMPED ONLY OVER THE EXTENT THE QUERY ACTUALLY HAS, which is `nv = pos / kpool` pools: the score
        // buffer is ONE row per query but the dispatch is `n_pool = (p0 + T) / kpool` columns wide, shared by the
        // whole window, so columns in (nv, n_pool) hold -INF for this query (the mask) and exist at all only
        // because some LATER query in the same window needed them.  `hy4_flash_indexer_topk` reads g < nv and nothing
        // else reads the buffer, so those columns change nothing - but they make the dumped bytes a function of
        // the window size, which turns a T-invariance check on the dump into a false alarm.  Zeroing past nv
        // makes the artifact a function of the inputs alone; it does not hide a difference, because the extent
        // itself is compared.
        {
            const size_t w = (size_t) ctx / (size_t) idx_kpool + 1;
            score_dump.assign(w * (size_t) T, 0.0f);
            const float* src = score.as<float>();
            for (int t = 0; t < T; ++t) {
                const size_t nv = (size_t) ((p0 + t) / idx_kpool);
                const size_t take = nv < w ? nv : w;
                std::memcpy(&score_dump[(size_t) t * w], src + (size_t) t * w, 4 * take);
            }
            dump->add("indexer_score" + sfx, "f32", {(int64_t) w}, 2, score_dump.data(), 4 * w, T);
        }
        // THE SELECTED SET ITSELF.  The score is a continuous quantity and the selection is the discrete
        // decision taken from it, so a tie broken the other way shows up here and nowhere else - which is
        // exactly what a T-invariance check has to see ("same score, lower pool index wins").  The engine's own
        // buffers, so this is empty on a --force-sel run by construction: there the host wrote them.
        // i32, not f32: `per` is the float helper, and declaring int bytes as f32 would mislead any reader of
        // the manifest (the bytes would compare fine, the metadata would be a lie).
        dump->add("indexer_nsel" + sfx, "i32", {1}, 2, nsel.ptr, 4, T);
        dump->add("indexer_pool_sel" + sfx, "i32", {Forward::kSelCap}, 2, sel.ptr,
                  4 * (size_t) Forward::kSelCap, T);
    }
    if (!b.dense_ffn) {
        per("ffn_moe_logits", mlogits, {n_experts}, 2, (size_t) n_experts);
        dump->add("ffn_moe_topk" + sfx, "i32", {topk}, 2, ids.ptr, 4 * (size_t) topk, T);
        dump->add("ffn_moe_weights_scaled" + sfx, "f32", {1, topk}, 1, rw.ptr, 4 * (size_t) topk, T);
        per("ffn_moe_out", mlat, {latent}, 2, (size_t) latent);
        per("ffn_shexp", sho, {n_embd}, 2, (size_t) n_embd);
    } else {
        per("ffn_gate", dg, {m->geo.dense_ff}, 2, (size_t) m->geo.dense_ff);
        per("ffn_up", du, {m->geo.dense_ff}, 2, (size_t) m->geo.dense_ff);
        per("ffn_swiglu", da, {m->geo.dense_ff}, 2, (size_t) m->geo.dense_ff);
    }
    per("ffn_out", fout, {n_embd}, 2, (size_t) n_embd);
    per("l_out", out_buf, {n_embd, hc}, 1, (size_t) hcw);
}

// ---- the public face -----------------------------------------------------------------------------------------------
Forward::~Forward() { delete im_; }

std::string Forward::open(Model& m, mtl::Context& cx, const std::string& pack_dir, const Prefill& pf) {
    if (im_ != nullptr) return "already open";
    im_ = new Impl();
    const std::string e = im_->open(m, cx, pack_dir, pf);
    if (!e.empty()) {
        delete im_;
        im_ = nullptr;
    }
    return e;
}

// Called after the LAST flush of a window, i.e. after the command buffer that wrote the cache has completed -
// before that the flag is not readable.  Returns the `nonfinite` sentinel when this window added any: the request
// has to end HERE, not with a warning at the end of the run, by which time the value has been read by every
// later position.
std::string Forward::Impl::nonfinite_check() {
    if (badflag.ptr == nullptr) return {};
    const uint32_t now = *badflag.as<uint32_t>();
    if (now <= bad_reported) return {};
    const uint32_t added = now - bad_reported;
    bad_reported = now;
    return std::string(Forward::kNonfinite) + ": " + std::to_string(added) +
           " value(s) of this window could not enter an f16 cache (not finite, or past f16's 65504); they were "
           "stored as zero and the request ends here (ADR 0001 §4.2)";
}

/// The sub-batch sizes, overridable for a measurement (the defaults are in forward.h).
Prefill Prefill::from_env(int chunk) {
    Prefill p;
    p.chunk = chunk;
    auto num = [](const char* name, int& v) {
        if (const char* e = std::getenv(name))
            if (const int n = std::atoi(e); n > 0) v = n;
    };
    num("HY4_FLASH_PREFILL_ATTN", p.attn_sub);
    num("HY4_FLASH_PREFILL_MOE", p.moe_sub);
    num("HY4_FLASH_PREFILL_HEAD", p.head_sub);
    num("HY4_FLASH_PREFILL_IDX", p.idx_sub);
    // not num(): 0 is a value here (the decode kernels for the prompt), and num() only takes positives
    // *e != 0: an EMPTY value means unset (the default), as it does for the snapshot's mode list (main.cpp) -
    // atoi("") would have read 0 and silently selected the decode kernels for a snapshot recorded as default
    if (const char* e = std::getenv("HY4_FLASH_PREFILL_MMA"); e != nullptr && *e != 0) p.mma = std::atoi(e);
    num("HY4_FLASH_PREFILL_PROBE", p.probe);
    if (const char* e = std::getenv("HY4_FLASH_PREFILL_NOISE"))
        if (const double v = std::atof(e); v > 0) p.noise = v;
    if (p.noise > 0)
        std::fprintf(stdout, "strata_hy4_flash_metal: HY4_FLASH_PREFILL_NOISE=%g - the PREFILL path's block outputs carry a deliberate "
                             "relative perturbation of that size (a benign stand-in for a different fp32 summation "
                             "order; forward.h)\n", p.noise);
    if (p.probe != 0)
        std::fprintf(stdout, "strata_hy4_flash_metal: HY4_FLASH_PREFILL_PROBE=%d - the PREFILL path carries a deliberate %s and its "
                             "logits are WRONG ON PURPOSE; --prefill-consistency must FAIL (forward.h)\n", p.probe,
                     p.probe == 3 ? "sliding window one key too wide" : "sub-batch offset error");
    return p;
}

// ---- the prefill snapshot (prefill_snap.h) -------------------------------------------------------------------
//
// The regions are the whole `kv` and `idxc` ALLOCATIONS, not the used prefix of each block's slice.  The used
// prefix would be smaller, but it means knowing each buffer's internal layout, and `idxc`'s is set by the
// indexer kernels rather than here: a wrong stride would save the right number of bytes from the wrong places
// and only the bit-equality test would notice.  The whole allocation is 0.5 GB at 8K, which is cheap beside the
// prefill it saves.  `context` is part of the binding, which is what makes this safe - the stride is
// identical by construction.
void Forward::Impl::snap_regions(std::vector<SnapSlice>& v) {
    v.push_back({"kv", kv.ptr, kv.bytes});
    v.push_back({"idxc", idxc.ptr, idxc.bytes});
    if (v2_use_dense_idx && dense_pooled.ptr != nullptr)
        v.push_back({"dense_pooled", dense_pooled.ptr, dense_pooled.bytes});
    // Per sparse block: how many pooled keys its cache already holds.  `clamp_pools` resets these to p0/kpool
    // at the start of every window, so a load that forgot them would be silently repaired for a forward-only
    // run and silently wrong for anything else - saved rather than recomputed.
    v.push_back({"pools_done", pools_done.data(), 4 * (uint64_t) pools_done.size()});
    v.push_back({"last_logits", last_log.data(), 4 * (uint64_t) last_log.size()});
    // THE NON-FINITE FLAG IS STATE, not a derived number.  `cache_nonfinite()` reads this buffer, and
    // `prefill()` does not call `nonfinite_check()`, so a prompt can leave the flag above `bad_reported`:
    // zeroing it on load would delete the only record that cached values were replaced by zero, and the
    // continuation that would otherwise have reported them on its next window would stay silent.  Saved and
    // restored verbatim, with `bad_reported` beside it so the pair stays consistent.
    v.push_back({"badflag", badflag.ptr, badflag.ptr == nullptr ? 0ull : 16ull});
}

void Forward::Impl::snap_fill(SnapBinding& b) const {
    b.context = ctx;
    b.blocks = (int32_t) blk.size();
    b.kv_w = kv_w;
    b.idx_blocks = (int32_t) pools_done.size();
    b.idx_dim = idx_dim;
    b.vocab = vocab;
    b.last_tok = last_tok;
    b.bad_reported = bad_reported;
}

std::string Forward::snapshot_save(const std::string& path, SnapBinding b,
                                   const std::vector<SnapSlice>& extra) const {
    if (im_ == nullptr) return "the engine is not open";
    im_->snap_fill(b);
    b.used = im_->snap_used;
    if (b.used <= 0) return "nothing to save: no prompt has run in this process";
    std::vector<SnapSlice> v;
    im_->snap_regions(v);
    for (const SnapSlice& s : extra) v.push_back(s);
    return snap_save(path, b, v);
}

std::string Forward::snapshot_load(const std::string& path, SnapBinding want,
                                   const std::vector<SnapSlice>& extra) {
    if (im_ == nullptr) return "the engine is not open";
    im_->snap_fill(want);
    // `used` and `last_tok` come FROM the file - they are what is being restored, so they are not compared.
    want.used = 0;
    want.last_tok = -1;
    want.bad_reported = 0;
    std::vector<SnapSlice> v;
    im_->snap_regions(v);
    for (const SnapSlice& s : extra) v.push_back(s);
    SnapBinding got;
    if (const std::string e = snap_load(path, want, got, v); !e.empty()) {
        // A failed load may have installed part of the file (snap_load says so when it did), so the caches are
        // not the state they were.  POISON rather than leave them looking usable: `used` 0 and `last_tok` -1,
        // which the engine's own token check turns into a clean refusal if a caller ignores this error.
        im_->snap_used = 0;
        im_->last_tok = -1;
        return e;
    }
    im_->last_tok = got.last_tok;
    im_->bad_reported = got.bad_reported;
    im_->snap_used = got.used;
    return {};
}

int32_t Forward::snapshot_used() const { return im_ == nullptr ? -1 : im_->snap_used; }

void Forward::reset() {
    if (im_ == nullptr) return;
    im_->eng.cancel_prefetch();
    im_->snap_used = 0;
    im_->swa_journal.count = 0;
    std::fill(im_->pools_done.begin(), im_->pools_done.end(), 0);
    if (im_->badflag.ptr != nullptr) std::memset(im_->badflag.ptr, 0, 16);
    im_->bad_reported = 0;
}

void Forward::save_swa_journal(int p0, int T) {
    if (im_ == nullptr || im_->swa_ring == 0 || T <= 0 || im_->kv.ptr == nullptr) return;
    Impl& im = *im_;
    size_t n_swa = 0;
    for (const Impl::BW& b : im.blk)
        if (b.kv_ring > 0) ++n_swa;
    if (n_swa == 0) return;
    im.swa_journal.p0 = p0;
    im.swa_journal.count = T;
    im.swa_journal.rows.resize((size_t) T * n_swa * (size_t) im.kv_w);
    const uint16_t* kv16 = im.kv.as<uint16_t>();
    size_t idx = 0;
    for (int j = 0; j < T; ++j) {
        const uint32_t pos = (uint32_t) (p0 + j);
        for (const Impl::BW& b : im.blk) {
            if (b.kv_ring == 0) continue;
            const size_t slot = (size_t) (pos % b.kv_ring);
            std::memcpy(&im.swa_journal.rows[idx * (size_t) im.kv_w],
                        kv16 + b.kv_off + slot * (size_t) im.kv_w,
                        2 * (size_t) im.kv_w);
            ++idx;
        }
    }
}

void Forward::rollback_swa(int keep_len) {
    if (im_ == nullptr) return;
    Impl& im = *im_;
    if (keep_len < 0) keep_len = 0;
    im.snap_used = std::min(im.snap_used, keep_len);
    const int kpool_keep = keep_len / im.idx_kpool;
    for (int32_t& p : im.pools_done)
        if (p > kpool_keep) p = kpool_keep;
    if (im.swa_ring > 0 && im.swa_journal.count > 0 && im.kv.ptr != nullptr) {
        const int j0 = im.swa_journal.p0;
        const int j1 = j0 + im.swa_journal.count;
        if (keep_len >= j0 && keep_len < j1) {
            size_t n_swa = 0;
            for (const Impl::BW& b : im.blk)
                if (b.kv_ring > 0) ++n_swa;
            uint16_t* kv16 = im.kv.as<uint16_t>();
            for (int pos = keep_len; pos < j1; ++pos) {
                const int j = pos - j0;
                size_t bi = 0;
                for (const Impl::BW& b : im.blk) {
                    if (b.kv_ring == 0) continue;
                    const size_t slot = (size_t) ((uint32_t) pos % b.kv_ring);
                    const size_t src_row = (size_t) j * n_swa + bi;
                    std::memcpy(kv16 + b.kv_off + slot * (size_t) im.kv_w,
                                &im.swa_journal.rows[src_row * (size_t) im.kv_w],
                                2 * (size_t) im.kv_w);
                    ++bi;
                }
            }
        }
    }
    im.swa_journal.count = 0;
}

uint32_t Forward::swa_ring_len() const { return im_ == nullptr ? 0u : im_->swa_ring; }
size_t Forward::kv_cache_bytes() const { return im_ == nullptr ? 0 : im_->kv.bytes; }

const float* Forward::logits() const { return im_ == nullptr ? nullptr : im_->logits_b.as<float>(); }
const float* Forward::result_norm() const { return im_ == nullptr ? nullptr : im_->h_rnorm.as<float>(); }
const float* Forward::last_hidden() const { return im_ == nullptr ? nullptr : im_->last_hid.data(); }
void Forward::enable_dfly_capture(const int layers[5]) {
    if (im_ == nullptr) return;
    im_->dfly_cap_on = true;
    for (int i = 0; i < 5; ++i) im_->dfly_layers[i] = layers[i];
}
Forward::DflyTargetView Forward::dfly_target_view() const {
    DflyTargetView v;
    if (im_ == nullptr) return v;
    const Impl& im = *im_;
    v.kv = &im.kv;
    v.kv_stride = (uint32_t) im.kv_w;
    for (int i = 0; i < 5; ++i) {
        const int lid = im.dfly_layers[i];
        v.kv_off[i] = (lid >= 0 && (size_t) lid < im.blk.size()) ? im.blk[(size_t) lid].kv_off : 0;
    }
    v.sel = &im.dfly_sel;
    v.nsel = &im.dfly_nsel;
    v.last_sel_slot = im.dfly_last_slot;
    return v;
}
int Forward::library() const { return im_ == nullptr ? -1 : im_->lib; }
const V2DenseScratch* Forward::v2_dense_scratch() const { return im_ == nullptr ? nullptr : &im_->v2_dense; }
int32_t Forward::mrope_delta() const { return im_ == nullptr ? 0 : im_->img_delta; }
bool Forward::resident_uma() const { return im_ != nullptr && im_->m != nullptr && im_->m->resident_uma; }
uint32_t Forward::idxc_cols() const { return im_ == nullptr ? 2u : im_->idxc_cols; }
int32_t Forward::idx_top_k() const { return im_ == nullptr ? 2048 : im_->idx_topk; }
int32_t Forward::idx_kpool() const { return im_ == nullptr ? 4 : im_->idx_kpool; }
const int32_t* Forward::argmax() const { return im_ == nullptr ? nullptr : im_->argmax_b.as<int32_t>(); }
int32_t Forward::last_token() const { return im_ == nullptr ? -1 : im_->last_tok; }
const float* Forward::last_logits() const { return im_ == nullptr ? nullptr : im_->last_log.data(); }
int Forward::prefill_chunk() const { return im_ == nullptr ? 0 : im_->pf.chunk; }
int32_t Forward::vocab() const { return im_ == nullptr ? 0 : im_->vocab; }
const Timing& Forward::timing() const {
    // Engram keeps its own split; copy it in on read so Timing stays one struct for main.cpp.  `hash_ms` is the
    // self-check of this measurement: it is pure CPU over the window's tokens, so it must NOT grow with context.
    const EngramSupply::Timing& e = im_->eng.timing();
    im_->tm.eng_tail_ms = e.tail_us / 1e3;
    im_->tm.eng_hash_ms = e.hash_us / 1e3;
    im_->tm.eng_join_ms = e.join_us / 1e3;
    return im_->tm;
}

uint32_t Forward::cache_nonfinite() const {
    return im_ == nullptr || im_->badflag.ptr == nullptr ? 0 : *im_->badflag.as<uint32_t>();
}
const std::vector<int32_t>& Forward::routed_ids() const { return im_->routed; }
void Forward::set_prompt_routing(std::vector<int32_t>* record, const int32_t* force, int n) {
    im_->pr_n = n;
    im_->pr_record = record;
    im_->pr_force = force;
    if (record != nullptr) record->assign((size_t) im_->m->stream.n_layers() * (size_t) n * (size_t) im_->topk, -1);
}

void Forward::set_image_prompt(const std::vector<ImageSpanRows>* spans, const int32_t* axes,
                               int64_t axes_len, int32_t delta, int32_t mrope_len1, int32_t mrope_len2) {
    if (im_->img_mlen1 != mrope_len1 || im_->img_mlen2 != mrope_len2) {
        im_->wcache.clear();
        im_->wcache_counts.clear();
    }
    im_->img = spans;
    im_->img_axes = axes;
    im_->img_axes_len = axes_len;
    im_->img_delta = delta;
    im_->img_mlen1 = mrope_len1;
    im_->img_mlen2 = mrope_len2;
}

bool Forward::has_image_prompt() const { return im_->images(); }
const std::vector<int32_t>& Forward::predicted_ids() const { return im_->predicted; }

namespace {
void cut_tramp(void* u, int s) { ((Forward::Impl*) u)->at_cut(s); }
}  // namespace

int Forward::Impl::engram_slot(const BW& b, int T) const {
    return ((T <= Forward::kMaxWindow || m->resident_uma) && b.engram_table >= 0 && b.engram_table < kEngramSlots)
               ? b.engram_table
               : 0;
}

/// The window's Engram rows and validity into slot `slot` of the per-table Engram buffers (`eng_rows[4]`).
/// Separate per-table slots eliminate 4 of 5 synchronous CB flushes per decode step!
std::string Forward::Impl::engram_rows_for(int block_id, int T, int slot) {
    std::string err;
    const double t0 = mtl::now_s();
    const uint8_t* rows = eng.join(block_id, err);
    const double ms = (mtl::now_s() - t0) * 1e3;
    if (pr_in_chunk) tm.pf_engram_ms += ms;
    else tm.engram_wait_ms += ms;
    if (rows == nullptr) return "Engram block " + std::to_string(block_id) + ": " + err;
    const uint64_t cols = eng.rows_per_token();
    std::memcpy(eng_rows[slot].ptr, rows, (size_t) T * cols * eng.row_bytes());
    const float* v = eng.valid(block_id);
    std::memcpy(eng_valid[slot].ptr, v, (size_t) T * cols * 4);
    float* any = eng_any[slot].as<float>();
    for (int t = 0; t < T; ++t) {
        float s = 0;
        for (uint64_t c = 0; c < cols; ++c) s += v[(size_t) t * cols + c];
        // the reference masks the whole delta when no column is valid; the engram_delta2 mutation doubles it
        any[t] = s > 0 ? (mut.engram_delta2 ? 2.0f : 1.0f) : 0.0f;
    }
    return {};
}

/// hc_init: ONE embedding broadcast into all hc streams (hy-v4-flash.cpp:1241-1244, head.cu's note - not a
/// per-stream projection).  The rows are dequantized here rather than on the GPU: a window is at most 8 rows of
/// 3072 Q8_0 values, and `hy4q::dequant_row` is FORMAT-SPEC section 2 (d * q in float32, exact), so the result is the spec's.
std::string Forward::Impl::embed_window(const int32_t* all_tokens, int T) {
    const gguf::Tensor* te = m->find("token_embd.weight");
    if (te == nullptr) return "no tensor token_embd.weight";
    const size_t rb = hy4q::row_bytes(te->type, n_embd);
    float* dst = hcA.as<float>();
    const bool embd_res = m->on_file.find("token_embd.weight") == m->on_file.end() && m->dense.ptr != nullptr;
    if (embd_res && T >= 256) {
        for (int t = 0; t < T; ++t) {
            const int32_t tok = all_tokens[p0 + t];
            if (tok < 0 || tok >= vocab) return "token id " + std::to_string(tok) + " is outside the vocabulary";
            if (img != nullptr && !img->empty()) {
                const int64_t at = (int64_t) p0 + t;
                for (const Forward::ImageSpanRows& s : *img)
                    if (at >= s.start && at < s.start + s.count && s.rows == nullptr)
                        return "internal: image span at position " + std::to_string(at) + " was not encoded";
            }
        }
        const uint8_t* base = (const uint8_t*) m->dense.ptr + te->offset;
        const int n_th = 4;
        std::vector<std::thread> workers;
        workers.reserve((size_t) n_th);
        for (int wi = 0; wi < n_th; ++wi) {
            const int t_beg = (T * wi) / n_th;
            const int t_end = (T * (wi + 1)) / n_th;
            workers.emplace_back([&, t_beg, t_end]() {
                std::vector<float> row((size_t) n_embd);
                for (int t = t_beg; t < t_end; ++t) {
                    const int32_t tok = all_tokens[p0 + t];
                    hy4q::dequant_row(te->type, base + (uint64_t) tok * rb, row.data(), (size_t) n_embd);
                    const float* src = row.data();
                    if (img != nullptr && !img->empty()) {
                        const int64_t at = (int64_t) p0 + t;
                        for (const Forward::ImageSpanRows& s : *img)
                            if (at >= s.start && at < s.start + s.count) {
                                src = s.rows + (size_t) (at - s.start) * (size_t) n_embd;
                                break;
                            }
                    }
                    for (int i = 0; i < hc; ++i)
                        std::memcpy(dst + (size_t) t * hcw + (size_t) i * n_embd, src, 4 * (size_t) n_embd);
                }
            });
        }
        for (std::thread& th : workers) th.join();
        return {};
    }
    std::vector<float> row((size_t) n_embd);
    std::vector<uint8_t> raw(rb);
    for (int t = 0; t < T; ++t) {
        const int32_t tok = all_tokens[p0 + t];
        if (tok < 0 || tok >= vocab) return "token id " + std::to_string(tok) + " is outside the vocabulary";
        // the row's bytes from the dense buffer or, when token_embd is not resident (model.h on_file), the file
        if (!m->tensor_bytes("token_embd.weight", (uint64_t) tok * rb, rb, raw.data()))
            return "cannot read row " + std::to_string(tok) + " of token_embd.weight";
        hy4q::dequant_row(te->type, raw.data(), row.data(), (size_t) n_embd);
        // A picture's positions take the tower's row instead of the placeholder token's embedding, into all
        // four hyper-connection planes exactly as the token embedding goes.  Done here rather than with a
        // kernel because hcA is shared host-visible memory: upstream needs a scatter kernel only because
        // its state lives in device memory the host cannot write.
        const float* src = row.data();
        if (img != nullptr && !img->empty()) {
            const int64_t at = (int64_t) p0 + t;
            for (const Forward::ImageSpanRows& s : *img)
                if (at >= s.start && at < s.start + s.count) {
                    if (s.rows == nullptr)
                        return "internal: image span at position " + std::to_string(at) + " was not encoded";
                    src = s.rows + (size_t) (at - s.start) * (size_t) n_embd;
                    break;
                }
        }
        for (int i = 0; i < hc; ++i)
            std::memcpy(dst + (size_t) t * hcw + (size_t) i * n_embd, src, 4 * (size_t) n_embd);
    }
    return {};
}

/// THE BARRIERS A DISPATCH LIST REALLY NEEDS.  Every append puts a buffer-scope memory barrier before its dispatch
/// (Dispatch::barrier defaults to true) whether or not it depends on what ran since the last one, so two GEMVs that
/// read the same input into different outputs - the attention's q / kv projections, the shared expert's gate and up -
/// still run one after the other.  This drops a barrier when the dispatch shares NO written buffer with any dispatch
/// since the last barrier that stays.  "Written" is conservative: every buffer is assumed read AND written except the
/// ones in ro_keys, which no decode dispatch writes; two arguments are the same buffer when they are the same
/// MTLBuffer (a view or an offset into it counts as the same - no byte ranges are trusted).  So a barrier is only
/// removed between dispatches whose memory cannot interact, and no value can change.  The set restarts at every
/// encoder boundary (a cut or a wait), where the encoders are ordered anyway.
void Forward::Impl::prune_barriers(std::vector<mtl::Dispatch>& ds, const std::vector<int>& cuts,
                                   const std::vector<int>& waits) {
    if (!prune_on()) return;
    auto key = [](const mtl::Buffer* b) -> const void* { return b->chunks ? (const void*) b->chunks.get() : b->handle; };
    if (ro_keys.empty()) {   // here, not at alloc(): the arena is built after the forward's buffers
        // mm_tiles / mm_ind / pplan are written by the HOST at the cut and only read by the GPU, like plan and moe_ind
        for (const mtl::Buffer* b : {&m->dense, &v2_const_buf, &masked_bias, &plan, &plan_b, &pplan, &moe_ind, &mm_tiles, &mm_ind})
            if (b->ptr != nullptr) ro_keys.push_back(key(b));   // mm_* exist only with the GEMM on
        if (m->resident_uma && m->uma_arena.active()) ro_keys.push_back(key(&m->uma_arena.weights()));
        for (int c = 0; c < m->stream.n_chunks(); ++c) ro_keys.push_back(key(&m->stream.chunk(c)));
    }
    std::vector<size_t> bounds;
    for (int c : cuts) bounds.push_back((size_t) c);
    for (int w : waits) bounds.push_back((size_t) w);
    std::sort(bounds.begin(), bounds.end());
    size_t nb = 0;
    std::vector<const void*> live;   // the non-read-only buffers of every dispatch since the last kept barrier
    auto ro = [&](const void* k) { return std::find(ro_keys.begin(), ro_keys.end(), k) != ro_keys.end(); };
    std::vector<const void*> mine;
    for (size_t i = 0; i < ds.size(); ++i) {
        bool boundary = i == 0;
        while (nb < bounds.size() && bounds[nb] <= i) { if (bounds[nb] == i) boundary = true; ++nb; }
        mine.clear();
        for (const mtl::Arg& a : ds[i].args)
            if (a.buf != nullptr && !ro(key(a.buf))) mine.push_back(key(a.buf));
        if (ds[i].indirect != nullptr && !ro(key(ds[i].indirect))) mine.push_back(key(ds[i].indirect));
        if (boundary) { live = mine; continue; }
        if (!ds[i].barrier) { live.insert(live.end(), mine.begin(), mine.end()); continue; }
        ++pr_seen;
        if (pr_in_chunk) ++pf_pr_seen;
        bool clash = false;
        for (const void* k : mine)
            if (std::find(live.begin(), live.end(), k) != live.end()) { clash = true; break; }
        if (clash) { live = mine; continue; }
        ds[i].barrier = false;
        ++pr_dropped;
        if (pr_in_chunk) ++pf_pr_dropped;
        live.insert(live.end(), mine.begin(), mine.end());
    }
    static int calls = 0;
    if (++calls == 200 && std::getenv("HY4_FLASH_PRUNE_STATS"))
        std::fprintf(stderr, "strata_hy4_flash_metal: prune_barriers: %llu of %llu barriers dropped over %d dispatch lists\n",
                     (unsigned long long) pr_dropped, (unsigned long long) pr_seen, calls);
}

std::string Forward::window(const int32_t* all_tokens, int p0, int T, Dump* dump) {
    Impl& im = *im_;
    if (T < 1 || T > kMaxWindow)
        return "the window is " + std::to_string(T) + ", outside 1.." + std::to_string(kMaxWindow);
    if (!im.m->experts_ready()) return "the expert arena was not built (--no-arena cannot run a forward pass)";
    if (T > 1 && im.swa_ring > 0) save_swa_journal(p0, T);
    im.inj = nullptr;
    im.clamp_pools(p0);
    bool need_engram = false;
    for (const Impl::BW& b : im.blk)
        if (b.engram_table >= 0) need_engram = true;
    const bool want_dump = dump != nullptr && dump->on();
    const double te = mtl::now_s();
    if (const std::string e = im.prepare_window(all_tokens, p0, T, need_engram, want_dump); !e.empty()) return e;
    im.tm.engram_wait_ms += (mtl::now_s() - te) * 1e3;
    if (const std::string e = im.embed_window(all_tokens, T); !e.empty()) return e;
    const int n_ord = im.m->geo.n_expert_ordinals() - im.m->geo.n_mtp_blocks;
    im.routed.assign((size_t) std::max(0, n_ord) * (size_t) T * (size_t) im.topk, -1);
    im.predicted.assign((size_t) std::max(0, n_ord) * (size_t) T * (size_t) im.topk, -1);
    if (want_dump)
        im.all_logits.assign((size_t) std::max(0, n_ord) * (size_t) T * (size_t) im.n_experts, 0.0f);
    else
        im.all_logits.clear();

    // ---- v2 Single-CB Zero-Cut WindowGraphCache (`wcache_`) fast path on ResidentUmaArena ----
    if (im.v2_all_dec_moe && !want_dump) {
        for (const Impl::BW& b : im.blk) {
            if (b.engram_table >= 0) {
                if (const std::string e = im.engram_rows_for(b.id, T, im.engram_slot(b, T)); !e.empty()) return e;
                im.eng_slot_hits++;
            }
        }
        const int have = (p0 + T) / im.idx_kpool;
        const uint32_t n_pool = (uint32_t) have;
        im.cur_idx_nsplit = (n_pool <= 512u) ? 4u : ((n_pool <= 2048u) ? 8u : 32u);
        bool all_pools_eq = true;
        const int done0 = im.pools_done.empty() ? 0 : im.pools_done[0];
        for (int32_t d : im.pools_done)
            if (d != done0) all_pools_eq = false;
        const int kpool_n = std::max(0, have - done0);
        const bool use_cache = im.v2_use_wcache && all_pools_eq && kpool_n <= 15;

        auto patch_entry = [&](v2::CachedWindowGraph& entry) {
            const uint32_t up0 = (uint32_t) p0;
            const uint32_t ug0 = (uint32_t) done0;
            const uint32_t score_gx = (n_pool + 7u) / 8u;
            entry.patch_value<uint32_t>(kPatchSwaP0, up0);
            entry.patch_value<uint32_t>(kPatchKpoolG0, ug0);
            entry.patch_value<uint32_t>(kPatchIdxNpool, n_pool);
            entry.patch_grid_x(kPatchIdxScoreGridX, score_gx);
            for (const Impl::BW& b : im.blk) {
                if (b.kv_ring == 0) {
                    entry.patch_buffer_off(kPatchSparseKvBase + (uint32_t) b.id,
                                           2ull * ((size_t) b.kv_off + (size_t) p0 * (size_t) im.kv_w));
                }
                if (b.has_indexer) {
                    const size_t irow = (size_t) b.idx_off + (size_t) p0 * (size_t) im.idxc_cols * (size_t) im.idx_dim;
                    entry.patch_buffer_off(kPatchIdxIvBase + (uint32_t) b.idx_slot, 2ull * irow);
                    entry.patch_buffer_off(kPatchIdxIgBase + (uint32_t) b.idx_slot,
                                           2ull * (irow + (size_t) im.idx_dim));
                }
            }
        };

        v2::WindowCacheKey key;
        key.n_tok = T;
        key.head = true;
        key.sparse_sel = n_pool > 0;
        key.mrope = im.images();
        key.f16_decode = true;
        key.extra_flags = (kpool_n & 15) | (((int) im.cur_idx_nsplit & 63) << 4) | (im.dfly_cap_on ? (1 << 10) : 0) |
                          (im.exp_mask.active() ? (1 << 11) : 0) | (((int) im.cur_mla_bucket & 3) << 12);

        v2::CachedWindowGraph* hit = use_cache ? im.wcache.find(key) : nullptr;
        const double t0 = mtl::now_s();
        if (hit != nullptr) {
            patch_entry(*hit);
            im.tm.gpu_ms += im.wcache.replay(*im.cx, *hit, &im.v2_stats) * 1e3;
            auto cit = im.wcache_counts.find(key);
            if (cit != im.wcache_counts.end()) {
                im.v2_stats.gpu_route_hits.fetch_add(cit->second[0], std::memory_order_relaxed);
                im.v2_stats.indexer_v2_hits.fetch_add(cit->second[1], std::memory_order_relaxed);
                im.v2_stats.gemv16_hits.fetch_add(cit->second[2], std::memory_order_relaxed);
                im.v2_stats.trunk_mla_v3_hits.fetch_add(cit->second[3], std::memory_order_relaxed);
                im.v2_stats.hcp_v3_hits.fetch_add(cit->second[4], std::memory_order_relaxed);
            }
        } else {
            const uint64_t gr0 = im.v2_stats.gpu_route_hits.load(std::memory_order_relaxed);
            const uint64_t ix0 = im.v2_stats.indexer_v2_hits.load(std::memory_order_relaxed);
            const uint64_t gv0 = im.v2_stats.gemv16_hits.load(std::memory_order_relaxed);
            const uint64_t mv0 = im.v2_stats.trunk_mla_v3_hits.load(std::memory_order_relaxed);
            const uint64_t hc0 = im.v2_stats.hcp_v3_hits.load(std::memory_order_relaxed);
            std::vector<mtl::Dispatch> ds;
            std::vector<int> cuts;
            std::vector<v2::PatchSite> patches;
            im.cut_block.clear();
            im.cut_wait.clear();
            im.cut_role.clear();
            if (use_cache) im.patch_rec = &patches;
            const mtl::Buffer* in = &im.hcA;
            const mtl::Buffer* out = &im.hcB;
            for (size_t l = 0; l < im.blk.size(); ++l) {
                im.encode_block(ds, cuts, im.blk[l], *in, *out, T, false);
                std::swap(in, out);
            }
            im.encode_head(ds, *in, 0, T);
            im.patch_rec = nullptr;
            if (use_cache) {
                im.v2_stats.wcache_misses.fetch_add(1, std::memory_order_relaxed);
                auto& entry = im.wcache.insert(key, ds, std::move(patches), /*prune_barriers=*/true, nullptr,
                                               &im.v2_ro_keys);
                im.wcache_counts[key] = {
                    im.v2_stats.gpu_route_hits.load(std::memory_order_relaxed) - gr0,
                    im.v2_stats.indexer_v2_hits.load(std::memory_order_relaxed) - ix0,
                    im.v2_stats.gemv16_hits.load(std::memory_order_relaxed) - gv0,
                    im.v2_stats.trunk_mla_v3_hits.load(std::memory_order_relaxed) - mv0,
                    im.v2_stats.hcp_v3_hits.load(std::memory_order_relaxed) - hc0,
                };
                im.tm.gpu_ms += im.cx->run_graph_flat(entry.flat.data(), entry.flat.size()) * 1e3;
            } else {
                v2::prune_redundant_barriers(ds, nullptr, &im.v2_ro_keys);
                im.tm.gpu_ms += im.cx->run_graph(ds) * 1e3;
            }
        }
        im.tm.wall_ms += (mtl::now_s() - t0) * 1e3;
        im.decode_cbs++;
        im.decode_windows++;
        if (const std::string e = im.nonfinite_check(); !e.empty()) return e;

        // Validate router outputs (guard against NaN logits) and populate routed / expert_stats.
        const int32_t* sids = im.stats_ids.as<int32_t>();
        const float* srw = im.stats_rw.as<float>();
        for (int o = 0; o < n_ord; ++o) {
            const int32_t* oids = sids + (size_t) o * (size_t) kMaxWindow * (size_t) im.topk;
            const float* orw = srw + (size_t) o * (size_t) kMaxWindow * (size_t) im.topk;
            for (int i = 0; i < T * im.topk; ++i) {
                if (oids[i] < 0 || oids[i] >= im.n_experts) {
                    return std::string(Forward::kNonfinite) + ": ordinal " + std::to_string(o) + " token " +
                           std::to_string(i / im.topk) + ": the router chose expert " + std::to_string(oids[i]) +
                           ", outside 0.." + std::to_string(im.n_experts - 1) + " - the request ends here (ADR §4.2)";
                }
            }
            if (!im.routed.empty())
                std::memcpy(&im.routed[(size_t) o * (size_t) T * (size_t) im.topk], oids,
                            4 * (size_t) T * (size_t) im.topk);
            if (im.exp_stats_on)
                im.exp_stats.observe_layer_host(StatsPhase::Decode, o, oids, orw, T, im.m->geo.routed_scale);
        }

        std::memcpy(im.last_log.data(), im.logits_b.as<float>() + (size_t) (T - 1) * (size_t) im.vocab,
                    4 * (size_t) im.vocab);
        std::memcpy(im.last_hid.data(), im.h_rnorm.as<float>() + (size_t) (T - 1) * (size_t) im.n_embd,
                    4 * (size_t) im.n_embd);
        im.dfly_last_slot = T - 1;
        im.last_tok = im.argmax_b.as<int32_t>()[T - 1];
        im.snap_used = p0 + T;
        for (size_t i = 0; i < im.pools_done.size(); ++i) im.pools_done[i] = (p0 + T) / im.idx_kpool;
        im.tm.windows++;
        im.tm.positions += (uint64_t) T;
        return {};
    }

    std::vector<mtl::Dispatch> ds;
    std::vector<int> cuts;
    im.cut_block.clear();
    im.cut_wait.clear();
    im.cut_role.clear();
    // The inter-block state alternates between two buffers.  The dispatches hold POINTERS to them, so they are
    // never swapped by value - the pointers are.
    const mtl::Buffer* in = &im.hcA;
    const mtl::Buffer* out = &im.hcB;
    struct InFullWindow {
        bool& f;
        ~InFullWindow() { f = false; }
    } in_win{im.in_full_window};
    im.in_full_window = true;
    auto flush = [&]() -> std::string {
        if (ds.empty()) return {};
        im.prune_barriers(ds, cuts, im.cut_wait);
        const double t0 = mtl::now_s();
        im.tm.gpu_ms += im.cx->run_graph_seg(ds, cuts, im.cut_wait, cut_tramp, &im) * 1e3;
        im.tm.wall_ms += (mtl::now_s() - t0) * 1e3;
        im.decode_cbs++;
        ds.clear();
        cuts.clear();
        im.cut_block.clear();
        im.cut_wait.clear();
        im.cut_role.clear();
        return im.cut_err;
    };
    for (size_t l = 0; l < im.blk.size(); ++l) {
        const Impl::BW& b = im.blk[l];
        if (b.engram_table >= 0) {
            if (b.engram_table >= Impl::kEngramSlots) {
                if (const std::string e = flush(); !e.empty()) return e;
                if (const std::string e = im.engram_rows_for(b.id, T, 0); !e.empty()) return e;
            } else if (l == 0 || im.blk[l - 1].ordinal < 0) {
                // First Engram block (preceded by dense block 0): join into its own slot without flushing a CB.
                if (const std::string e = im.engram_rows_for(b.id, T, im.engram_slot(b, T)); !e.empty()) return e;
                im.eng_slot_hits++;
            } else {
                // Engram blocks 11/21/31 (preceded by MoE blocks 10/20/30): joined lazily in at_cut(l-1) into eng_rows[slot]!
                im.eng_slot_hits++;
            }
        }
        im.encode_block(ds, cuts, b, *in, *out, T, false);
        std::swap(in, out);
    }
    im.encode_head(ds, *in, 0, T);
    if (const std::string e = flush(); !e.empty()) return e;
    im.decode_windows++;
    // The cache is written; the flag is readable now and not before.
    if (const std::string e = im.nonfinite_check(); !e.empty()) return e;
    std::memcpy(im.last_log.data(), im.logits_b.as<float>() + (size_t) (T - 1) * (size_t) im.vocab,
                4 * (size_t) im.vocab);
    std::memcpy(im.last_hid.data(), im.h_rnorm.as<float>() + (size_t) (T - 1) * (size_t) im.n_embd,
                4 * (size_t) im.n_embd);
    im.dfly_last_slot = T - 1;
    im.last_tok = im.argmax_b.as<int32_t>()[T - 1];
    im.snap_used = p0 + T;   // what a snapshot would record: the caches now hold positions 0 .. p0 + T - 1
    for (size_t i = 0; i < im.pools_done.size(); ++i) im.pools_done[i] = (p0 + T) / im.idx_kpool;
    if (want_dump) {
        for (const Impl::BW& b : im.blk) {
            if (b.ordinal < 0) continue;
            const std::string sfx = "-" + std::to_string(b.id);
            dump->add("ffn_moe_topk" + sfx, "i32", {im.topk}, 2,
                      &im.routed[(size_t) b.ordinal * T * im.topk], 4 * (size_t) im.topk, T);
            dump->add("ffn_moe_logits" + sfx, "f32", {im.n_experts}, 2,
                      &im.all_logits[(size_t) b.ordinal * T * im.n_experts], 4 * (size_t) im.n_experts, T);
        }
        dump->add("hc_head", "f32", {im.n_embd}, 2, im.h_cur.ptr, 4 * (size_t) im.n_embd, T);
        dump->add("result_norm", "f32", {im.n_embd}, 2, im.h_rnorm.ptr, 4 * (size_t) im.n_embd, T);
    }
    im.tm.windows++;
    im.tm.positions += (uint64_t) T;
    im.tm.expert_wait_ms = im.m->stream.ready() ? im.m->stream.wait_ms() : 0.0;
    return {};
}

// ---- prefill -------------------------------------------------------------------------------------------------------
// One chunk, block by block.  Each block is its own command buffer with the SAME cut after its router as decode has,
// so `at_cut` -> `ExpertStream::at_layer` sees T = 1024 and takes its prompt path: the chunk's 16384 selections are
// reduced to the distinct experts of that layer and each is read from the SSD once, while the next layer's whole
// expert set streams in behind the compute (stream.cpp's `prompt` branch).
//
// WHY A COMMAND BUFFER PER BLOCK rather than one per chunk: a dense GEMV dispatch covers 8 positions, so one block
// of 1024 positions is already about 18,000 dispatches and the whole chunk would be 770,000 in a single encoder.
// The flush costs 42 commit/wait round trips a chunk, which is nothing beside the seconds a chunk takes.
std::string Forward::prefill(const int32_t* all_tokens, int p0, int T, const PrefillSink& sink, Dump* dump,
                             int next_p0, int next_T, const std::function<bool()>& cancelled) {
    Impl& im = *im_;
    if (cancelled && cancelled()) {
        im.eng.cancel_prefetch();
        return kCancelled;
    }
    if (im.tcap <= kMaxWindow) return "this engine was opened without prefill (--prefill-chunk 0)";
    if (im.split && !im.big_in)
        return "the prompt's scratch is not attached (call attach_prefill after the arena is built, and prompt())";
    if (T < 1 || T > im.tcap)
        return "the chunk is " + std::to_string(T) + ", outside 1.." + std::to_string(im.tcap);
    if (!im.m->experts_ready()) return "the expert arena was not built (--no-arena cannot run a forward pass)";
    if (p0 + T > im.ctx)
        return "the chunk ends at position " + std::to_string(p0 + T) + ", past --context " +
               std::to_string(im.ctx);
    im.inj = nullptr;
    im.clamp_pools(p0);
    const double t_chunk = mtl::now_s();
    const bool stream_on = im.m->stream.ready();
    const double wait0 = stream_on ? im.m->stream.prompt_wait_ms() : 0.0;
    const double host0 = stream_on ? im.m->stream.prompt_host_ms() : 0.0;
    struct Lag {
        metal_engine::ExpertStream* s;
        bool on;
        ~Lag() { if (on) s->set_fence_lag(1); }
    } lag{&im.m->stream, stream_on};
    if (stream_on) im.m->stream.set_fence_lag(0);
    bool need_engram = false;
    for (const Impl::BW& b : im.blk)
        if (b.engram_table >= 0) need_engram = true;
    const bool want_dump = dump != nullptr && dump->on();
    const double te = mtl::now_s();
    if (const std::string e = im.prepare_window(all_tokens, p0, T, need_engram, want_dump); !e.empty()) return e;
    if (need_engram) im.tm.pf_engram_ms += (mtl::now_s() - te) * 1e3;
    if (const std::string e = im.embed_window(all_tokens, T); !e.empty()) return e;
    const int n_ord = im.m->geo.n_expert_ordinals() - im.m->geo.n_mtp_blocks;
    im.predicted.clear();
    if (want_dump) {
        im.routed.assign((size_t) std::max(0, n_ord) * (size_t) T * (size_t) im.topk, -1);
        im.all_logits.assign((size_t) std::max(0, n_ord) * (size_t) T * (size_t) im.n_experts, 0.0f);
    } else {
        im.routed.clear();
        im.all_logits.clear();
    }
    if (im.pr_record != nullptr && im.routed.empty())
        im.routed.assign((size_t) std::max(0, n_ord) * (size_t) T * (size_t) im.topk, -1);
    struct InChunk {
        bool& f;
        ~InChunk() { f = false; }
    } in_chunk{im.pr_in_chunk};
    im.pr_in_chunk = true;

    const mtl::Buffer* in = &im.hcA;
    const mtl::Buffer* out = &im.hcB;
    std::vector<mtl::Dispatch> ds;
    std::vector<int> cuts;
    const bool v2_pf_batched = im.v2_use_gpu_route && T > kMaxWindow && moe_mm_mode() != MoeMm::Off &&
                               !want_dump && im.pr_record == nullptr && im.pr_force == nullptr &&
                               !im.exp_stats_on && im.pf.noise <= 0 && !im.mut.router_biased &&
                               im.v2_XS.handle != nullptr;
    if (v2_pf_batched) {
        // Optional per-operator prefill GPU profiler (HY4_FLASH_PF_PROFILE=1 or =<p0> to profile one chunk).
        static const int prof_mode = []() -> int {
            const char* e = std::getenv("HY4_FLASH_PF_PROFILE");
            if (e == nullptr || *e == '\0') return -2;
            if (std::string(e) == "all") return -1;
            return std::atoi(e);
        }();
        const bool do_prof = (prof_mode == -1) || (prof_mode >= 0 && p0 == prof_mode);
        struct ProfStat { uint64_t n = 0; double ms = 0.0; };
        std::map<std::string, ProfStat> prof_map;
        double prof_tot_gpu = 0.0, prof_eng_ms = 0.0;
        // 4-slot Engram prefill on ResidentUmaArena: flush block 0 first (overlaps GPU block 0 with async 4-thread
        // Engram SSD reads!), then join all 4 Engram tables into eng_rows[0..3] and run blocks 1..41 in ONE CB!
        bool eng0_loaded = false;
        bool all_eng_joined = false;
        auto flush_pf = [&]() {
            if (ds.empty()) return;
            const size_t seen = ds.size();
            const size_t drop = prune_on() ? v2::prune_redundant_barriers(ds, nullptr, &im.v2_ro_keys) : 0;
            im.pf_pr_seen += seen;
            im.pf_pr_dropped += drop;
            if (do_prof) {
                std::vector<mtl::Dispatch> one(1);
                for (const mtl::Dispatch& d : ds) {
                    one[0] = d;
                    one[0].barrier = true;
                    const double g = im.cx->run_graph(one) * 1e3;
                    im.tm.pf_gpu_ms += g;
                    prof_tot_gpu += g;
                    std::string k = d.p ? d.p->name : "unknown";
                    if (k.find("hy4_v2_gemm_f16") == 0 && d.args.size() >= 4 && d.args[3].bytes.size() >= 12) {
                        int32_t mnk[3];
                        std::memcpy(mnk, d.args[3].bytes.data(), 12);
                        k += "(" + std::to_string(mnk[1]) + "x" + std::to_string(mnk[2]) + ")";
                    } else if ((k.find("hy4_flash_mm_") == 0 || k.find("hy4_v2_qmm_") == 0) && d.args.size() >= 4 && d.args[3].bytes.size() >= 8) {
                        uint32_t io[2];
                        std::memcpy(io, d.args[3].bytes.data(), 8);
                        k += "(" + std::to_string(io[1]) + "x" + std::to_string(io[0]) + (d.grid[2] > 1 ? "xH" + std::to_string(d.grid[2]) : "") + ")";
                    } else if (k.find("hy4_v2_mla_pf") == 0 && d.args.size() >= 8 && d.args[7].bytes.size() >= 36) {
                        uint32_t win = 0;
                        std::memcpy(&win, d.args[7].bytes.data() + 32, 4);
                        k += (win > 0 ? "(SWA)" : "(DSA)");
                    }
                    ProfStat& ps = prof_map[k];
                    ps.n++;
                    ps.ms += g;
                }
            } else {
                const double g = im.cx->run_graph(ds) * 1e3;
                im.tm.pf_gpu_ms += g;
            }
            ds.clear();
            cuts.clear();
        };
        for (size_t l = 0; l < im.blk.size(); ++l) {
            const Impl::BW& b = im.blk[l];
            if (b.engram_table >= 0) {
                if (im.m->resident_uma && b.engram_table < Impl::kEngramSlots) {
                    if (!all_eng_joined) {
                        // Run block 0 on GPU while the 4 Engram worker threads finish reading in parallel!
                        if (!ds.empty()) flush_pf();
                        const double te0 = mtl::now_s();
                        for (const Impl::BW& eb : im.blk) {
                            if (eb.engram_table >= 0 && eb.engram_table < Impl::kEngramSlots) {
                                if (const std::string e = im.engram_rows_for(eb.id, T, im.engram_slot(eb, T)); !e.empty())
                                    return e;
                                im.eng_slot_hits++;
                            }
                        }
                        prof_eng_ms += (mtl::now_s() - te0) * 1e3;
                        all_eng_joined = true;
                        // X5: All 4 Engram tables for chunk c are now safely in eng_rows[0..3]!
                        // Launch async background SSD reads for chunk c+1 while GPU computes blocks 1..41 (~2.6-4.3s)!
                        if (next_p0 >= 0 && next_T > 0 && !(cancelled && cancelled())) {
                            im.prefetch_next_engram(all_tokens, next_p0, next_T);
                        }
                    }
                } else {
                    if (eng0_loaded) flush_pf();
                    const double te0 = mtl::now_s();
                    if (const std::string e = im.engram_rows_for(b.id, T, 0); !e.empty()) return e;
                    prof_eng_ms += (mtl::now_s() - te0) * 1e3;
                    eng0_loaded = true;
                }
            }
            const double t_enc = mtl::now_s();
            im.encode_block(ds, cuts, b, *in, *out, T, false);
            im.tm.pf_encode_ms += (mtl::now_s() - t_enc) * 1e3;
            std::swap(in, out);
        }
        if (cancelled && cancelled()) {
            im.eng.cancel_prefetch();
            return kCancelled;
        }
        flush_pf();
        if (do_prof) {
            std::vector<std::pair<double, std::string>> rows;
            rows.reserve(prof_map.size());
            for (const auto& kv : prof_map) rows.emplace_back(kv.second.ms, kv.first);
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::fprintf(stderr,
                         "\n=== HY4_FLASH_PF_PROFILE p0=%d T=%d sum_gpu=%.1f ms eng_join=%.1f ms wall_so_far=%.1f ms ===\n",
                         p0, T, prof_tot_gpu, prof_eng_ms, (mtl::now_s() - t_chunk) * 1e3);
            for (size_t i = 0; i < rows.size() && i < 40; ++i) {
                const ProfStat& ps = prof_map[rows[i].second];
                std::fprintf(stderr, "  %-44s n=%5llu  %7.1f ms (%5.1f%%)  %.3f ms/disp\n",
                             rows[i].second.c_str(), (unsigned long long) ps.n, ps.ms,
                             100.0 * ps.ms / std::max(1e-6, prof_tot_gpu), ps.ms / (double) ps.n);
            }
            std::fprintf(stderr, "=== END HY4_FLASH_PF_PROFILE ===\n\n");
        }
    } else {
        for (size_t l = 0; l < im.blk.size(); ++l) {
            if (cancelled && cancelled()) {
                im.eng.cancel_prefetch();
                return kCancelled;
            }
            const Impl::BW& b = im.blk[l];
            if (b.engram_table >= 0) {
                if (const std::string e = im.engram_rows_for(b.id, T, im.engram_slot(b, T)); !e.empty()) return e;
                // X5: On streaming path, once the final Engram table joins, overlap chunk c+1 reads with remaining blocks!
                if (next_p0 >= 0 && next_T > 0 && im.eng_ready && b.engram_table == im.eng.n_tables() - 1) {
                    im.prefetch_next_engram(all_tokens, next_p0, next_T);
                }
            }
            const double t_enc = mtl::now_s();
            ds.clear();
            cuts.clear();
            im.cut_block.clear();
            im.cut_wait.clear();
            im.cut_role.clear();
            im.encode_block(ds, cuts, b, *in, *out, T, want_dump);
            if (cuts.empty()) {
                const size_t seen = ds.size();
                const size_t drop = prune_on() ? v2::prune_redundant_barriers(ds, nullptr, &im.v2_ro_keys) : 0;
                im.pf_pr_seen += seen;
                im.pf_pr_dropped += drop;
            } else {
                im.prune_barriers(ds, cuts, im.cut_wait);
            }
            im.tm.pf_encode_ms += (mtl::now_s() - t_enc) * 1e3;
            const double g = cuts.empty()
                                 ? im.cx->run_graph(ds) * 1e3
                                 : im.cx->run_graph_seg(ds, cuts, im.cut_wait, cut_tramp, &im) * 1e3;
            im.tm.pf_gpu_ms += g;
            if (im.tm.pf_block_ms.size() != im.blk.size()) im.tm.pf_block_ms.assign(im.blk.size(), 0.0);
            im.tm.pf_block_ms[l] += g;
            if (!im.cut_err.empty()) return im.cut_err;
            if (cuts.empty() && b.ordinal >= 0) {
                const int32_t* oids = (T <= kMaxWindow && im.v2_use_gpu_route && im.v2_use_moe16)
                                          ? (im.stats_ids.as<int32_t>() + (size_t) b.ordinal * kMaxWindow * im.topk)
                                          : im.ids.as<int32_t>();
                const float* orw = (T <= kMaxWindow && im.v2_use_gpu_route && im.v2_use_moe16)
                                       ? (im.stats_rw.as<float>() + (size_t) b.ordinal * kMaxWindow * im.topk)
                                       : im.rw.as<float>();
                if (im.pr_record != nullptr && !im.routed.empty()) {
                    std::memcpy(&im.routed[(size_t) b.ordinal * (size_t) T * (size_t) im.topk], oids,
                                4 * (size_t) T * (size_t) im.topk);
                }
                if (im.exp_stats_on)
                    im.exp_stats.observe_layer_host(StatsPhase::Prefill, b.ordinal, oids, orw, T, im.m->geo.routed_scale);
            }
            if (im.pf.noise > 0) {
                float* o = out->as<float>();
                const size_t n = (size_t) T * (size_t) im.hcw;
                const double nz = im.pf.noise;
                for (size_t i = 0; i < n; ++i) {
                    uint64_t h = ((uint64_t) (p0 + (int) (i / (size_t) im.hcw)) << 40) ^ ((uint64_t) l << 32) ^
                                 (uint64_t) (i % (size_t) im.hcw);
                    h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ull; h ^= h >> 33;
                    const double r = (double) (h >> 11) * (2.0 / 9007199254740992.0) - 1.0;
                    o[i] = (float) ((double) o[i] * (1.0 + nz * r));
                }
            }
            if (want_dump) im.dump_block(b, T, dump, Inject{}, *in, *out);
            std::swap(in, out);
        }
    }
    if (im.pr_record != nullptr && p0 + T > im.pr_n)
        return "set_prompt_routing was given " + std::to_string(im.pr_n) + " positions but the prompt reached " +
               std::to_string(p0 + T);
    if (im.pr_record != nullptr)   // set_prompt_routing: [ordinal][pos][k]
        for (int o = 0; o < n_ord; ++o)
            std::memcpy(&(*im.pr_record)[((size_t) o * im.pr_n + p0) * im.topk], &im.routed[(size_t) o * T * im.topk],
                        4 * (size_t) T * im.topk);
    for (size_t i = 0; i < im.pools_done.size(); ++i) im.pools_done[i] = (p0 + T) / im.idx_kpool;
    im.snap_used = p0 + T;   // the caches now hold positions 0 .. p0 + T - 1 (prefill_snap.h)

    if (cancelled && cancelled()) {
        im.eng.cancel_prefetch();
        return kCancelled;
    }
    // the head, in its own command buffers: the logits of 1024 positions are 495 MB, so they are handed to the
    // caller a sub-batch at a time (forward.h's PrefillSink)
    const double t_head = mtl::now_s();
    if (sink.hidden) {
        for (int t0 = 0; t0 < T; t0 += im.hsub) {
            const int nt = std::min(im.hsub, T - t0);
            if (const std::string e = im.run_hidden(*in, t0, nt); !e.empty()) return e;
            sink.hidden(p0 + t0, nt, im.h_rnorm.as<float>());
        }
    }
    if (sink.all_positions) {
        int last_nt = 1;
        for (int t0 = 0; t0 < T; t0 += im.hsub) {
            const int nt = std::min(im.hsub, T - t0);
            last_nt = nt;
            if (const std::string e = im.run_head(*in, t0, nt); !e.empty()) return e;
            if (sink.logits) sink.logits(p0 + t0, nt, im.logits_b.as<float>());
        }
        std::memcpy(im.last_hid.data(), im.h_rnorm.as<float>() + (size_t) (last_nt - 1) * (size_t) im.n_embd,
                    4 * (size_t) im.n_embd);
    } else {
        if (const std::string e = im.run_head(*in, T - 1, 1); !e.empty()) return e;
        std::memcpy(im.last_hid.data(), im.h_rnorm.as<float>(), 4 * (size_t) im.n_embd);
        if (sink.logits) sink.logits(p0 + T - 1, 1, im.logits_b.as<float>());
    }
    im.dfly_last_slot = 0;
    im.tm.pf_head_ms += (mtl::now_s() - t_head) * 1e3;
    if (want_dump) {
        for (const Impl::BW& b : im.blk) {
            if (b.ordinal < 0) continue;
            const std::string sfx = "-" + std::to_string(b.id);
            dump->add("ffn_moe_topk" + sfx, "i32", {im.topk}, 2,
                      &im.routed[(size_t) b.ordinal * T * im.topk], 4 * (size_t) im.topk, T);
            dump->add("ffn_moe_logits" + sfx, "f32", {im.n_experts}, 2,
                      &im.all_logits[(size_t) b.ordinal * T * im.n_experts], 4 * (size_t) im.n_experts, T);
        }
    }
    im.tm.pf_wall_ms += (mtl::now_s() - t_chunk) * 1e3;
    if (stream_on) {
        im.tm.pf_host_ms += im.m->stream.prompt_host_ms() - host0;
        im.tm.pf_wait_ms += im.m->stream.prompt_wait_ms() - wait0;
        im.tm.pf_bytes_read = im.m->stream.bytes_read();
    }
    im.tm.pf_chunks++;
    im.tm.pf_positions += (uint64_t) T;
    return {};
}

std::string Forward::attach_prefill() { return im_ == nullptr ? std::string() : im_->attach_prefill(); }

std::string Forward::prompt(const int32_t* tokens, int n, const PrefillSink& sink, Dump* dump,
                            const std::function<bool()>& cancelled) {
    return prompt_from(tokens, n, 0, sink, dump, cancelled);
}

std::string Forward::prompt_from(const int32_t* tokens, int n, int start_pos, const PrefillSink& sink, Dump* dump,
                                 const std::function<bool()>& cancelled) {
    Impl& im = *im_;
    // C6 (#521): Cap Vision / multimodal prefill chunk size to <= 512 tokens to avoid large M-RoPE / image spikes.
    const int C = im.images() ? std::min(im.tcap, 512) : im.tcap;
    if (im.tcap <= kMaxWindow) return "this engine was opened without prefill (--prefill-chunk 0)";
    if (start_pos < 0 || start_pos >= n)
        return "prompt_from: invalid start_pos " + std::to_string(start_pos) + " for length " + std::to_string(n);
    struct Prompt {   // the prompt's scratch is in for exactly this call, on every way out
        Impl& im;
        bool on;
        explicit Prompt(Impl& i) : im(i), on(i.split && !i.big.empty() && !i.big_in) {
            if (on) { im.m->stream.hold_region(true); im.swap_scratch(); }
        }
        ~Prompt() {
            if (on) { im.swap_scratch(); im.m->stream.hold_region(false); }
        }
    } prompt_scratch(im);
    for (int p = start_pos; p < n; p += C) {
        if (cancelled && cancelled()) {
            im.eng.cancel_prefetch();
            return kCancelled;
        }
        const int nt = std::min(C, n - p);
        const int next_p = (p + nt < n) ? (p + nt) : -1;
        const int next_nt = (next_p >= 0) ? std::min(C, n - next_p) : 0;
        if (const std::string e = prefill(tokens, p, nt, sink, dump, next_p, next_nt, cancelled); !e.empty()) {
            if (is_cancelled(e)) return e;
            return "prefill at position " + std::to_string(p) + ": " + e;
        }
    }
    return {};
}

bool Forward::checkpoint_save_swa_ring(SwaRingCheckpoint& out, int32_t n_pos) const {
    if (im_ == nullptr || n_pos <= 0 || n_pos > im_->ctx || im_->kv.ptr == nullptr) return false;
    const Impl& im = *im_;
    out.used = n_pos;
    out.bad_reported = im.bad_reported;
    out.pools_done = im.pools_done;
    for (int32_t& p : out.pools_done)
        if (p > n_pos / im.idx_kpool) p = n_pos / im.idx_kpool;
    size_t n_swa = 0;
    for (const Impl::BW& b : im.blk)
        if (b.kv_ring > 0) ++n_swa;
    const size_t sw_row = (size_t) im.swa_ring * (size_t) im.kv_w;
    out.swa_kv.resize(n_swa * sw_row);
    const uint16_t* kv16 = im.kv.as<uint16_t>();
    size_t wi = 0;
    for (const Impl::BW& b : im.blk) {
        if (b.kv_ring > 0) {
            std::memcpy(out.swa_kv.data() + wi * sw_row, kv16 + b.kv_off, 2 * sw_row);
            ++wi;
        }
    }
    im.v2_stats.swa_ring_ckpt_saves.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool Forward::checkpoint_restore_swa_ring(const SwaRingCheckpoint& in) {
    if (im_ == nullptr || in.used <= 0 || in.used > im_->ctx || im_->kv.ptr == nullptr) return false;
    Impl& im = *im_;
    size_t n_swa = 0;
    for (const Impl::BW& b : im.blk)
        if (b.kv_ring > 0) ++n_swa;
    const size_t sw_row = (size_t) im.swa_ring * (size_t) im.kv_w;
    if (in.swa_kv.size() != n_swa * sw_row || in.pools_done.size() != im.pools_done.size()) return false;
    uint16_t* kv16 = im.kv.as<uint16_t>();
    size_t wi = 0;
    for (const Impl::BW& b : im.blk) {
        if (b.kv_ring > 0) {
            std::memcpy(kv16 + b.kv_off, in.swa_kv.data() + wi * sw_row, 2 * sw_row);
            ++wi;
        }
    }
    im.pools_done = in.pools_done;
    im.bad_reported = in.bad_reported;
    im.snap_used = in.used;
    im.swa_journal.count = 0;
    if (im.badflag.ptr != nullptr) *im.badflag.as<uint32_t>() = in.bad_reported;
    im.v2_stats.swa_ring_ckpt_restores.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool Forward::checkpoint_save(PrefixState& out, int32_t n_pos) const {
    if (im_ == nullptr || n_pos <= 0 || n_pos > im_->ctx || im_->kv.ptr == nullptr) return false;
    const Impl& im = *im_;
    out.used = n_pos;
    out.last_tok = im.last_tok;
    out.bad_reported = im.bad_reported;
    out.pools_done = im.pools_done;
    for (int32_t& p : out.pools_done)
        if (p > n_pos / im.idx_kpool) p = n_pos / im.idx_kpool;
    out.last_log = im.last_log;
    out.last_hid = im.last_hid;

    size_t n_sparse = 0, n_swa = 0, n_idx = 0;
    for (const Impl::BW& b : im.blk) {
        if (b.kv_ring > 0) ++n_swa;
        else ++n_sparse;
        if (b.has_indexer) ++n_idx;
    }
    const size_t sp_row = (size_t) n_pos * (size_t) im.kv_w;
    const size_t sw_row = (size_t) im.swa_ring * (size_t) im.kv_w;
    const size_t ix_row = (size_t) n_pos * (size_t) im.idxc_cols * (size_t) im.idx_dim;
    const size_t dp_row = (size_t) (n_pos / im.idx_kpool) * (size_t) im.idx_dim;
    out.sparse_kv.resize(n_sparse * sp_row);
    out.swa_kv.resize(n_swa * sw_row);
    out.idxc.resize(n_idx * ix_row);
    if (im.v2_use_dense_idx && im.dense_pooled.ptr != nullptr) out.dense_pooled.resize(n_idx * dp_row);
    else out.dense_pooled.clear();

    const uint16_t* kv16 = im.kv.as<uint16_t>();
    const uint16_t* ix16 = im.idxc.as<uint16_t>();
    const uint16_t* dp16 = (im.v2_use_dense_idx && im.dense_pooled.ptr != nullptr) ? im.dense_pooled.as<uint16_t>() : nullptr;
    size_t si = 0, wi = 0, ii = 0;
    for (const Impl::BW& b : im.blk) {
        if (b.kv_ring > 0) {
            std::memcpy(out.swa_kv.data() + wi * sw_row, kv16 + b.kv_off, 2 * sw_row);
            ++wi;
        } else {
            std::memcpy(out.sparse_kv.data() + si * sp_row, kv16 + b.kv_off, 2 * sp_row);
            ++si;
        }
        if (b.has_indexer) {
            std::memcpy(out.idxc.data() + ii * ix_row, ix16 + b.idx_off, 2 * ix_row);
            if (dp16 != nullptr && dp_row > 0)
                std::memcpy(out.dense_pooled.data() + ii * dp_row,
                            dp16 + ii * im.n_pool_max_ * (size_t) im.idx_dim, 2 * dp_row);
            ++ii;
        }
    }
    return true;
}

bool Forward::checkpoint_restore(const PrefixState& in) {
    if (im_ == nullptr || in.used <= 0 || in.used > im_->ctx || im_->kv.ptr == nullptr) return false;
    Impl& im = *im_;
    size_t n_sparse = 0, n_swa = 0, n_idx = 0;
    for (const Impl::BW& b : im.blk) {
        if (b.kv_ring > 0) ++n_swa;
        else ++n_sparse;
        if (b.has_indexer) ++n_idx;
    }
    const size_t sp_row = (size_t) in.used * (size_t) im.kv_w;
    const size_t sw_row = (size_t) im.swa_ring * (size_t) im.kv_w;
    const size_t ix_row = (size_t) in.used * (size_t) im.idxc_cols * (size_t) im.idx_dim;
    const size_t dp_row = (size_t) (in.used / im.idx_kpool) * (size_t) im.idx_dim;
    const size_t want_dp = (im.v2_use_dense_idx && im.dense_pooled.ptr != nullptr) ? (n_idx * dp_row) : 0ull;
    if (in.sparse_kv.size() != n_sparse * sp_row || in.swa_kv.size() != n_swa * sw_row ||
        in.idxc.size() != n_idx * ix_row || in.dense_pooled.size() != want_dp ||
        in.pools_done.size() != im.pools_done.size())
        return false;

    uint16_t* kv16 = im.kv.as<uint16_t>();
    uint16_t* ix16 = im.idxc.as<uint16_t>();
    uint16_t* dp16 = (im.v2_use_dense_idx && im.dense_pooled.ptr != nullptr) ? im.dense_pooled.as<uint16_t>() : nullptr;
    size_t si = 0, wi = 0, ii = 0;
    for (const Impl::BW& b : im.blk) {
        if (b.kv_ring > 0) {
            std::memcpy(kv16 + b.kv_off, in.swa_kv.data() + wi * sw_row, 2 * sw_row);
            ++wi;
        } else {
            std::memcpy(kv16 + b.kv_off, in.sparse_kv.data() + si * sp_row, 2 * sp_row);
            ++si;
        }
        if (b.has_indexer) {
            std::memcpy(ix16 + b.idx_off, in.idxc.data() + ii * ix_row, 2 * ix_row);
            if (dp16 != nullptr && dp_row > 0)
                std::memcpy(dp16 + ii * im.n_pool_max_ * (size_t) im.idx_dim,
                            in.dense_pooled.data() + ii * dp_row, 2 * dp_row);
            ++ii;
        }
    }
    im.pools_done = in.pools_done;
    im.last_log = in.last_log;
    if (in.last_hid.size() == im.last_hid.size()) im.last_hid = in.last_hid;
    im.last_tok = in.last_tok;
    im.bad_reported = in.bad_reported;
    im.snap_used = in.used;
    im.swa_journal.count = 0;
    if (im.badflag.ptr != nullptr) *im.badflag.as<uint32_t>() = in.bad_reported;
    return true;
}

std::string Forward::block_window(int L, const int32_t* all_tokens, int p0, int T, const Inject& inj, Dump* dump) {
    Impl& im = *im_;
    if (L < 0 || (size_t) L >= im.blk.size()) return "block " + std::to_string(L) + " is outside the trunk";
    if (T < 1 || T > kMaxWindow) return "the window is outside 1.." + std::to_string(kMaxWindow);
    const Impl::BW& b = im.blk[(size_t) L];
    if (b.ordinal >= 0 && !im.m->experts_ready()) return "the expert arena was not built";
    im.inj = &inj;
    if (const std::string e = im.prepare_window(all_tokens, p0, T, b.engram_table >= 0, true); !e.empty()) return e;
    if (b.engram_table >= 0)
        if (const std::string e = im.engram_rows_for(b.id, T, im.engram_slot(b, T)); !e.empty()) return e;
    if (inj.hc != nullptr) std::memcpy(im.hcA.ptr, inj.hc, 4 * (size_t) T * (size_t) im.hcw);
    if (inj.sel != nullptr && inj.n_sel != nullptr) {
        std::memcpy(im.sel.ptr, inj.sel, 4 * (size_t) T * (size_t) kSelCap);
        std::memcpy(im.nsel.ptr, inj.n_sel, 4 * (size_t) T);
    }
    im.routed.clear();
    im.predicted.clear();
    std::vector<mtl::Dispatch> ds;
    std::vector<int> cuts;
    im.cut_block.clear();
    im.cut_wait.clear();
    im.cut_role.clear();
    im.encode_block(ds, cuts, b, im.hcA, im.hcB, T, dump != nullptr);
    im.prune_barriers(ds, cuts, im.cut_wait);
    const double t0 = mtl::now_s();
    im.tm.gpu_ms += im.cx->run_graph_seg(ds, cuts, im.cut_wait, cut_tramp, &im) * 1e3;
    im.tm.wall_ms += (mtl::now_s() - t0) * 1e3;
    if (!im.cut_err.empty()) return im.cut_err;
    if (const std::string e = im.nonfinite_check(); !e.empty()) return e;   // only after the buffer ran
    im.dump_block(b, T, dump, inj, im.hcA, im.hcB);
    if (b.has_indexer) im.pools_done[(size_t) b.idx_slot] = (p0 + T) / im.idx_kpool;
    im.tm.windows++;
    im.tm.positions += (uint64_t) T;
    return {};
}

// No `nonfinite_check` here, and that is deliberate: the head writes no f16 cache (`encode_head` has no
// `hy4_flash_store_half` dispatch), so there is nothing for it to catch.
std::string Forward::head_window(const float* hc_in, int T, Dump* dump) {
    Impl& im = *im_;
    if (T < 1 || T > kMaxWindow) return "the window is outside 1.." + std::to_string(kMaxWindow);
    std::memcpy(im.hcA.ptr, hc_in, 4 * (size_t) T * (size_t) im.hcw);
    std::vector<mtl::Dispatch> ds;
    im.encode_head(ds, im.hcA, 0, T, true, dump != nullptr && dump->on());
    im.tm.gpu_ms += im.cx->run_graph(ds) * 1e3;
    if (dump != nullptr && dump->on()) {
        dump->add("hc_head", "f32", {im.n_embd}, 2, im.h_cur.ptr, 4 * (size_t) im.n_embd, T);
        dump->add("result_norm", "f32", {im.n_embd}, 2, im.h_rnorm.ptr, 4 * (size_t) im.n_embd, T);
        dump->add("result_output", "f32", {im.vocab}, 2, im.logits_b.ptr, 4 * (size_t) im.vocab, T);
    }
    return {};
}

bool Forward::using_mpp() const { return im_ != nullptr && im_->use_mpp; }
const v2::AppleArchProfile& Forward::arch_profile() const { return im_->arch; }
int Forward::recommended_draft_k() const {
    return 5;
}

std::string Forward::set_expert_mask(const ExpertMask& mask) {
    if (im_ == nullptr) return "the engine is not open";
    Impl& im = *im_;
    const int n_ord = im.m->geo.n_expert_ordinals() - im.m->geo.n_mtp_blocks;
    if (!mask.active()) {
        im.exp_mask.clear();
        im.wcache.clear();
        im.wcache_counts.clear();
        return {};
    }
    if (mask.n_layers() != n_ord || mask.n_experts() != im.n_experts) {
        return "expert mask shape (" + std::to_string(mask.n_layers()) + "x" + std::to_string(mask.n_experts()) +
               ") does not match trunk (" + std::to_string(n_ord) + "x" + std::to_string(im.n_experts) + ")";
    }
    im.exp_mask = mask;
    if (im.masked_bias.handle == nullptr) {
        im.masked_bias = im.cx->alloc(4ull * (size_t) n_ord * (size_t) im.n_experts);
    }
    float* dst = im.masked_bias.as<float>();
    for (const Impl::BW& b : im.blk) {
        if (b.ordinal < 0 || b.ordinal >= n_ord) continue;
        const float* orig = (const float*) ((const uint8_t*) im.m->dense.ptr + b.t[Impl::W_PROBS_B]->offset);
        im.exp_mask.build_masked_bias_row(b.ordinal, orig, dst + (size_t) b.ordinal * (size_t) im.n_experts);
    }
    im.refresh_v2_ro_keys();
    im.wcache.clear();
    im.wcache_counts.clear();
    return {};
}

bool Forward::expert_mask_active() const { return im_ != nullptr && im_->exp_mask.active(); }
void Forward::enable_expert_stats(bool on) {
    if (im_ == nullptr) return;
    im_->exp_stats_on = on;
}
void Forward::reset_expert_stats() {
    if (im_ != nullptr) im_->exp_stats.reset();
}
bool Forward::expert_stats_enabled() const { return im_ != nullptr && im_->exp_stats_on; }
const ExpertStats& Forward::expert_stats() const { return im_->exp_stats; }

void Forward::print_active_features(int dfly_rv) const {
    if (im_ == nullptr) return;
    const Impl& im = *im_;
    const MoeMm md = moe_mm_mode();
    const strata::hy4_flash::MoeMmTile mmt = moe_mm_tile(md, im.use_mpp);
    const char* dense_mm_str = !prefill_mm_enabled() ? "0" : (prefill_mm_half() ? "half" : "f32");
    const bool embd_res = im.m != nullptr && im.m->on_file.find("token_embd.weight") == im.m->on_file.end();
    const bool arena_full = im.m != nullptr && (im.m->resident_uma || im.m->stream.complete());
    const int arena_need = im.m != nullptr ? (im.m->geo.n_expert_ordinals() - im.m->geo.n_mtp_blocks) * im.n_experts : 0;
    const int arena_slots = (im.m != nullptr && im.m->resident_uma) ? arena_need
                                                                    : (im.m != nullptr ? im.m->stream.n_slots() : 0);
    std::fprintf(stderr,
                 "HY4_FLASH_ACTIVE_FEATURES device=\"%s\" metal4=%d mpp=%d moe_mm=%s moe_tk=%d moe_tn=%d "
                 "dense_mm=%s eng_rows_slots=%d prune_pf=%d iq_tab=1 embd_res=%d dfly_rv=%d "
                 "arena_full=%d arena_slots=%d/%d\n",
                 im.cx->device_name().c_str(), im.cx->supports_metal4() ? 1 : 0, im.use_mpp ? 1 : 0,
                 strata_hy4_flash_metal::prefill_moe_mm_name(), md == MoeMm::Off ? 0 : mmt.tk,
                 md == MoeMm::Off ? 0 : mmt.tn, dense_mm_str, Impl::kEngramSlots, prune_on() ? 1 : 0,
                 embd_res ? 1 : 0, dfly_rv, arena_full ? 1 : 0, arena_slots, arena_need);
    const std::string v2_line = v2::format_active_features(
        im.arch, im.m != nullptr && im.m->resident_uma, im.v2_use_gpu_route, im.v2_use_dense_idx,
        im.v2_use_wcache && im.v2_all_dec_moe, im.eng_ready ? im.eng.pool_workers() : 0);
    std::fprintf(stderr,
                 "%s dense_q8=%d expert_mask=%d expert_stats=%d mla_v3=%d hcp_v3=%d head_f16=%d "
                 "v4_unabs_swa=%d v4_dsa_mpp=%d v4_moe_bkt=%d v4_idx_mpp=%d v4_hc_pf=%d v4_post_hc=%d "
                 "scratch_tracked=%d engram_next_pf=1 fast_nosort=1 async_sess=1\n",
                 v2_line.c_str(), (im.m != nullptr && im.m->dense_is_q8) ? 1 : 0, im.exp_mask.active() ? 1 : 0,
                 im.exp_stats_on ? 1 : 0, im.v3_use_mla ? 1 : 0, im.v3_use_hcp ? 1 : 0, im.v3_head_f16 ? 1 : 0,
                 im.v4_use_unabs_swa ? 1 : 0, (im.v4_use_dsa_mpp && im.use_mpp) ? 1 : 0,
                 (im.v4_use_moe_bucket && im.use_mpp) ? 1 : 0, (im.v4_use_idx_mpp && im.use_mpp) ? 1 : 0,
                 im.v4_use_hc_pf ? 1 : 0, im.v4_use_post_hc ? 1 : 0, im.scratch_tracked ? 1 : 0);
}

void Forward::record_swa_ring_ckpt(bool is_restore) const {
    if (im_ == nullptr) return;
    if (is_restore) im_->v2_stats.swa_ring_ckpt_restores.fetch_add(1, std::memory_order_relaxed);
    else im_->v2_stats.swa_ring_ckpt_saves.fetch_add(1, std::memory_order_relaxed);
}

void Forward::print_dispatch_stats(uint64_t dfly_topn_hits, uint64_t dfly_cand_hits,
                                   uint64_t dfly_mla_batched_hits, uint64_t dfly_v2_gemv16_hits,
                                   uint64_t nosort_samples, uint64_t dfly_k0_skips) const {
    if (im_ == nullptr) return;
    const Impl& im = *im_;
    const uint64_t dm_tot = DenseMmCounters::total().load(std::memory_order_relaxed);
    const uint64_t dm_half = DenseMmCounters::half().load(std::memory_order_relaxed);
    std::fprintf(stderr,
                 "HY4_FLASH_DISPATCH_STATS mpp_moe_hits=%llu sg_moe_hits=%llu dense_mm_hits=%llu "
                 "dense_mm_half_hits=%llu decode_windows=%llu decode_cbs=%llu moe_cuts=%llu eng_slot_hits=%llu "
                 "pf_barriers_dropped=%llu/%llu dfly_topn_hits=%llu dfly_cand_hits=%llu\n",
                 (unsigned long long) im.moe_mpp_hits, (unsigned long long) im.moe_sg_hits,
                 (unsigned long long) dm_tot, (unsigned long long) dm_half,
                 (unsigned long long) im.decode_windows, (unsigned long long) im.decode_cbs,
                 (unsigned long long) im.moe_cuts, (unsigned long long) im.eng_slot_hits,
                 (unsigned long long) im.pf_pr_dropped, (unsigned long long) im.pf_pr_seen,
                 (unsigned long long) dfly_topn_hits, (unsigned long long) dfly_cand_hits);
    im.v2_stats.dfly_mla_batched_hits.store(dfly_mla_batched_hits, std::memory_order_relaxed);
    if (dfly_v2_gemv16_hits > 0)
        im.v2_stats.dfly_v2_gemv16_hits.store(dfly_v2_gemv16_hits, std::memory_order_relaxed);
    im.v2_stats.engram_pool_jobs.store(im.eng_ready ? im.eng.pool_jobs_completed() : 0, std::memory_order_relaxed);
    im.v2_stats.engram_next_chunk_hits.store(im.eng_ready ? im.eng.next_chunk_prefetch_hits() : 0,
                                             std::memory_order_relaxed);
    if (nosort_samples > 0)
        im.v2_stats.fast_nosort_samples.store(nosort_samples, std::memory_order_relaxed);
    if (dfly_k0_skips > 0)
        im.v2_stats.dfly_zero_draft_skips.store(dfly_k0_skips, std::memory_order_relaxed);
    std::fprintf(stderr, "%s\n", im.v2_stats.format_dispatch_stats().c_str());
}

}  // namespace strata::hy4_flash
