// src/ling32/ling32_model.hpp - the Ling-3.2-Air weights on the GPU (Mode A: everything resident) and the layer table.
//
// Section 1 (the trunk) is uploaded tensor by tensor into one arena; the routed experts (Section 4) go as one block, addressed through the
// Section 3 directory.  The MLA `kv_b_proj` ([H*(nope+v), kv_lora], BF16 on the real file) is split at load time into wk_b [H, nope, kv_lora]
// and wv_b [H, v, kv_lora] (the absorbed attention reads them as separate dense arrays).  The five KDA input projections q, k, v, f, g of a layer
// are placed back to back, so one GEMV over `qkvfg` ([5*C, D]) computes all of them.
#pragma once

#include "ling32_kernels.hpp"
#include "strata/ling32/ling32_file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::ling32 {

// An S_K matrix on the device: rows x cols (cols % 256 == 0), row-contiguous superblocks of codec `code` (4, 5, 6 or 8).
struct DevMat {
    const uint8_t* p = nullptr;
    int code = 0, rows = 0, cols = 0;
    const int8_t* qp = nullptr;   // S8_K only: the packed copy for single-token decode (build_packed_s8): q int8 [rows][cols] and the group scales ep fp32 [rows][cols / 64]
    const float* ep = nullptr;
    explicit operator bool() const { return p != nullptr; }
};

struct KdaLayer {
    DevMat qkvfg;                      // [5*C, D]: q, k, v, f, g stacked (the fused projection)
    DevMat o;                          // [D, C]
    const float *qconv = nullptr, *kconv = nullptr, *vconv = nullptr;  // [C, 4] each: tap j multiplies x[t-3+j], the last tap the current token
    const float *b_proj = nullptr;     // [H, D]  beta = sigmoid(b_proj h)
    const float *A_log = nullptr;      // [H]
    const float *dt_bias = nullptr;    // [C]
    const float *o_norm = nullptr;     // [hd]
};

struct MlaLayer {
    DevMat q, q_a, q_b, kva, dense;    // q [H*(nope+rope), D] (or q_a [q_lora, D] + q_b [H*(nope+rope), q_lora] when cfg.q_lora > 0), kv_a_proj_with_mqa [kv_lora+rope, D], dense [D, H*v]
    const float *q_a_ln = nullptr;     // [q_lora] when cfg.q_lora > 0
    const float *kva_ln = nullptr;     // [kv_lora]
    const float *g_proj = nullptr;     // [H, D]  head-wise sigmoid gate
    const uint16_t *wk_b = nullptr;    // BF16 [H, nope, kv_lora]
    const uint16_t *wv_b = nullptr;    // BF16 [H, v, kv_lora]
    const uint16_t *wk16 = nullptr, *wv16 = nullptr;   // fp16 x 256 copies of wk_b / wv_b for the expanded-form prefill (build_mla_expanded)
};

// Per core-layer Bailing Loop Adapter weights (allocated only when cfg.is_looped()).
struct LoopLayer {
    const float* msg_query = nullptr;      // [2, D] (row 0 = attn, row 1 = ffn)
    const float* ctrl_down[2] = {nullptr, nullptr};    // [rank, 2*D]
    const float* ctrl_gain[2] = {nullptr, nullptr};    // [D, rank]
    const float* ctrl_forget[2] = {nullptr, nullptr};  // [D, rank]
};

struct DenseMlp { DevMat gate, up, down; };

struct MoeLayer {
    const float *gate_w = nullptr;     // [E, D] router (F32)
    const float *gate_bias = nullptr;  // [E]    expert_bias: used for the selection only
    DevMat sh_gate, sh_up, sh_down;    // the shared expert (S8_K, no FWHT)
    DevMat look[2];                    // Section 2 lookahead routers k=2 (0) and k=4 (1): S8_K [E, D]
    const float* look_bias[2] = {nullptr, nullptr};
};

struct Layer {
    bool is_mla = false, is_moe = false;
    const float *in_ln = nullptr, *post_ln = nullptr;  // [D]
    KdaLayer kda;
    MlaLayer mla;
    DenseMlp dense;
    MoeLayer moe;
};

// The MTP layer (upstream layer 42, BailingMoeV3MTPLayer) from the sidecar Ling-3.2-Air-MTP.strata: an MLA + MoE layer like the trunk's, preceded by
// enorm / hnorm / eh_proj and followed by final_layernorm; it shares the target's embedding, lm_head and model.norm.  Its 512 experts live in their own
// block (sec4 + descriptors + slab table), addressed with base 0.
struct MtpWeights {
    bool loaded = false;
    Layer layer;                       // is_mla = is_moe = true; in_ln, post_ln, mla, moe (router, shared expert) of the MTP layer
    DevMat eh;                         // [D, 2D]  eh_proj
    DevMat dhead;                      // optional: a low-bit (S2..S4_K) copy of lm_head [V, D] for drafting: its top-64 are re-scored with the exact head rows (the sidecar tensor mtp.draft_head.weight)
    const float *enorm = nullptr, *hnorm = nullptr, *final_ln = nullptr;   // [D] each
    const uint8_t* d_sec4 = nullptr;
    ExpertDesc* d_experts = nullptr;
    const uint8_t* const* d_slab_ptrs = nullptr;
    int gu_code = 0, dn_code = 0, dense_code = 0, min_code = 8;   // codes declared by the manifest; min_code: the smallest code among the 512 experts (< 4: no grouped tensor-core path)
    uint64_t bytes = 0;
    std::string build, license_spdx;
    // GpuModel::mtp_pool: the 512 experts are NOT on the card; they sit in this pinned block (the sidecar's Section 4) and the tier store serves them like trunk experts (LRU slots)
    uint8_t* h_sec4 = nullptr;
    uint64_t sec4_bytes = 0;
    std::vector<ExpertDesc> h_desc;
};

struct LoadOptions {
    bool load_lookahead = false;       // Section 2 lookahead routers (Mode B / C use them; Mode A only for the coverage log)
    int lookahead_ks = 3;              // which of the Section 2 predictors to load: bit 0 = k 2, bit 1 = k 4 (51 MiB each)
    bool load_experts = true;          // false: the trunk only (tests of the trunk on a card too small for Mode A)
    bool map_experts = false;          // Linux, unified memory (GPU reads pageable host memory): map Section 4 of the file in place and let the kernels read the page cache; no copy, no 77 GiB of VRAM
    bool lock_mapped = false;          // mlock the mapping (needs RLIMIT_MEMLOCK); keeps the kernel from evicting slabs the GPU is reading
    int  map_threads = 8;              // threads that read the mapping once at load so that the page cache is warm
    bool verify_upload = true;         // compare a checksum of every uploaded tensor with the file's bytes
    int device = 0;
    uint64_t reserve_bytes = 0;        // VRAM to leave free (activations, KV, state)
    bool segmented_experts = false;    // do not allocate Section 4 as one block: 1 GiB chunks of device memory as far as the driver gives them (a Windows iGPU stops near 62 GiB per process), the rest in pinned host memory the GPU reads at the same speed; the slab table points into the chunks.  Chosen automatically when the single allocation fails.
    uint64_t host_free_floor = 8ull << 30;   // pinned host chunks only while this much system RAM stays free (Windows)
};

class GpuModel {
public:
    GpuModel() = default;
    ~GpuModel() { release(); }
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    bool load(const Ling32File& f, const LoadOptions& opt, std::string& err);
    // the MTP sidecar (Ling-3.2-Air-MTP.strata): uploads the MTP layer next to the loaded trunk (call after load()); fills `mtp`
    bool load_mtp(const std::string& path, std::string& err);
    MtpWeights mtp;
    bool mtp_pool = false;            // set before load_mtp: keep the sidecar's experts in pinned RAM for the tier store instead of on the card
    void drop_mtp_host();             // frees mtp.h_sec4 once the store copied it
    std::vector<void*> mtp_bufs_;
    // packed copies of the S8_K trunk matrices (gemv_s8p1); skipped (returns true, nothing built) when less than `keep_free` bytes of device memory would remain
    bool build_packed_s8(uint64_t keep_free, std::string& err);
    uint64_t packed_bytes = 0;
    std::vector<void*> packed_bufs_;
    bool build_mla_expanded(std::string& err);   // fp16 x 256 copies of wk_b / wv_b of every MLA layer (expanded-form prefill, CUDA)
    uint64_t mla_exp_bytes = 0;
    std::vector<void*> mla_exp_bufs_;
    void release();

    Cfg cfg;
    std::vector<Layer> layers;
    std::vector<LoopLayer> loop_layers;   // [loop_core_len()] when cfg.is_looped(), empty otherwise
    DevMat embed, head;                // S8_K [V, D]
    const float* final_norm = nullptr; // [D]
    const uint8_t* d_sec4 = nullptr;   // all routed-expert slabs
    std::vector<ExpertDesc> experts;   // host copy, [(il - first_k) * E + eid]
    ExpertDesc* d_experts = nullptr;   // device copy
    const uint8_t* const* d_slab_ptrs = nullptr;  // device table [(il - first_k) * E + eid] -> slab address (always filled after load when the experts are loaded)
    bool experts_mapped = false;       // the slabs are the file's pages (LoadOptions::map_experts)
    bool experts_segmented = false;    // the slabs live in chunks (device + pinned host), d_sec4 is null and only the slab table addresses them
    std::vector<const uint8_t*> seg_tab_host_;
    std::vector<uint16_t> rank_to_eid, eid_to_rank;  // Section 2 rank map [n_moe, E]

    // what load() did
    uint64_t trunk_bytes = 0, expert_bytes = 0, mla_split_bytes = 0, lookahead_bytes = 0, trunk_tensors_loaded = 0, trunk_tensors_skipped = 0;
    double load_seconds = 0;
    std::string report() const;

private:
    uint8_t* arena_ = nullptr;
    size_t arena_used_ = 0, arena_size_ = 0;
    uint8_t* sec4_ = nullptr;
    void* map_base_ = nullptr;
    const uint8_t* sec4_mapped_ = nullptr;
    size_t map_len_ = 0;
    const uint8_t** slab_tab_ = nullptr;
    std::vector<std::pair<void*, bool>> exp_chunks_;   // segmented experts: (chunk, is pinned host memory)
    friend struct LoaderImpl;
};

}  // namespace strata::ling32
