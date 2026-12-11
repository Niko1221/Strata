// include/strata/kernels/fitq_engine.hpp - Native FITQ GPU MoE engine & dense weight decoder.
//
// Stacks native FITQ 1.0 routed MoE execution (sm_86 INT8 Tensor Core + fused M=1 2-phase)
// and GPU load-time dense decoding onto Strata without disturbing any existing GGUF/pack path.
// Underlying FITQ CUDA kernels: Copyright 2026 Morrowmake (Apache-2.0).
#pragma once

#include "strata/core/fitq_reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

/// GDN 32-head permutation applied when converting HF/FITQ dense tensors to Strata GGUF layout.
enum class FitqGdnPerm : int {
    None = 0,
    QkvVRows = 1,  ///< [8192, 2048]: permute V rows [4096..8192) as 32 heads x 128
    GateRows = 2,  ///< [4096, 2048]: permute all 32 head row-blocks x 128
    OutCols = 3,   ///< [2048, 4096]: permute all 32 head col-blocks x 128
};

/// Decode a FITQ `packed` (t2..t6) or `plain8` 2D tensor [N, K] on GPU into unrotated FP32 [N, K]
/// in `d_out` (device pointer, N*K floats), optionally applying GDN 32-head permutation.
bool fitq_decode_dense_to_f32(const strata::core::FitqFile& file,
                              const strata::core::FitqTensor& tensor,
                              float* d_out,
                              FitqGdnPerm perm,
                              void* stream,
                              std::string& err);

/// Decode a FITQ `plain8` tensor with rot_out == 1 (e.g. lm_head [248320, 2048]) in bounded-VRAM
/// row chunks directly into GGML Q8_0 blocks in `d_q8` (peak temp VRAM <= 128 MiB).
bool fitq_decode_plain8_rows_to_q8_0(const strata::core::FitqFile& file,
                                     const strata::core::FitqTensor& tensor,
                                     void* d_q8,
                                     void* stream,
                                     std::string& err);

/// Quantize device FP32 [n_rows, n_cols] (n_cols % 32 == 0) into GGML Q8_0 blocks in `d_q8`.
void fitq_f32_to_q8_0(const float* d_in, void* d_q8, int64_t n_rows, int64_t n_cols, void* stream);

/// Quantize device BF16 [n_rows, n_cols] (n_cols % 32 == 0) into GGML Q8_0 blocks in `d_q8`.
void fitq_bf16_to_q8_0(const uint16_t* d_in, void* d_q8, int64_t n_rows, int64_t n_cols, void* stream);

/// Convert device FP32 [count] to IEEE round-to-nearest-even BF16 [count].
void fitq_f32_to_bf16(const float* d_in, uint16_t* d_bf16, int64_t count, void* stream);

/// Losslessly convert FITQ `int8row` (u8 + fp16 per-row scale) on host to GGML Q8_0 blocks.
void fitq_int8row_to_q8_0_host(const uint8_t* u8, const uint16_t* scale_f16,
                               void* q8_dst, int64_t n_rows, int64_t n_cols);

/// Native FITQ routed MoE store: holds all layers' repacked FITQ experts in one VRAM arena
/// plus preallocated CUDA-graph-safe scratch for both decode (T=1..64) and prefill (M=1..N).
class FitqMoeStore {
public:
    FitqMoeStore() = default;
    ~FitqMoeStore();
    FitqMoeStore(const FitqMoeStore&) = delete;
    FitqMoeStore& operator=(const FitqMoeStore&) = delete;

    /// Load routed experts for layers [lb, le) (default [0, n_layers)) into VRAM.
    bool load(const strata::core::FitqFile& file,
              int n_layers, int n_experts, int topk, int dims, int width,
              std::string& err, int lb = 0, int le = -1);

    void unload();

    bool loaded() const { return arena_ != nullptr; }
    uint64_t weight_bytes() const { return arena_bytes_; }
    uint64_t work_bytes() const { return work_bytes_; }
    int n_layers() const { return n_layers_; }
    int lb() const { return lb_; }
    int le() const { return le_; }
    int n_experts() const { return n_experts_; }
    int topk() const { return topk_; }
    int dims() const { return dims_; }
    int width() const { return width_; }

    /// Decode / verify path (CUDA-graph safe, zero host sync):
    ///   x_f32     : [T, dims] FP32 router input (`mixed_ + tb * N`)
    ///   ids       : [T * topk] int32 routed expert ids (`ids_ + tb * K`)
    ///   parts_out : [T * topk, dims] FP32 unweighted per-pair expert outputs (`parts_out`)
    void run_decode(int layer, int T, const float* x_f32, const int32_t* ids,
                    float* parts_out, void* stream) const;

    /// Prefill path (zero host sync, chunks M into <= 320 token slices automatically):
    ///   x_bf16   : [M, dims] BF16 router input (`m.mixed_bf`)
    ///   ids      : [M * topk] int32 routed expert ids (`m.ids`)
    ///   dm_out   : [M * topk, dims] FP32 unweighted per-pair outputs (`m.Dm`)
    ///   slot_dev : [M * topk] int32 identity map filled as `slot_dev[p] = p` (may be nullptr)
    void run_prefill(int layer, int M, const uint16_t* x_bf16, const int32_t* ids,
                     float* dm_out, int32_t* slot_dev, void* stream) const;
    void run_prefill_f32(int layer, int M, const float* x_f32, const int32_t* ids,
                         float* dm_out, int32_t* slot_dev, void* stream) const;

    /// Debug/parity helper: run directly from BF16 [T, dims] into FP32 [T * topk, dims].
    void run_bf16(int layer, int T, const uint16_t* x_bf16, const int32_t* ids,
                  float* parts_out, void* stream) const;

    /// Test/A-B helper: override STRATA_FITQ_U1F max T (-1=env, 0=off, 2..16) and STRATA_FITQ_PLANROT (-1=env, 0/1).
    void set_verify_overrides(int u1f_max_t, int planrot) {
        override_u1f_max_t_ = u1f_max_t;
        override_planrot_ = planrot;
    }
    int u1f_max_ctas() const { return u1f_max_ctas_; }

private:
    struct LayerDesc {
        uint64_t gu_w = 0;         ///< device MoeW[n_experts]
        uint64_t dn_w = 0;         ///< device MoeW[n_experts]
        uint64_t gu_signs = 0;     ///< device shared sign_in bits (uint32_t[dims/32])
        uint64_t dn_signs = 0;     ///< device per-expert sign_in bits (uint32_t[n_experts * dn_sstride])
        int dn_sstride = 0;        ///< u32 words per expert down sign_in
        uint64_t gu_of = 0;        ///< device uint8_t[n_experts] group index
        uint64_t dn_of = 0;        ///< device uint8_t[n_experts] group index
        int ngu = 0;
        int ndn = 0;
        uint8_t gu_codes[8] = {};
        uint8_t dn_codes[8] = {};
        int single_gu = -1;
        int single_dn = -1;
        int dn_rot_in = 256;
    };

    void* arena_ = nullptr;
    uint64_t arena_bytes_ = 0;
    void* work_ = nullptr;
    uint64_t work_bytes_ = 0;

    // Work scratch device pointers (offsets into work_)
    uint16_t* d_x_bf16_ = nullptr;
    int8_t* d_xin_ = nullptr;
    float* d_amax_in_ = nullptr;
    int32_t* d_sum_in_ = nullptr;
    uint16_t* d_hgu_ = nullptr;
    int8_t* d_xdn_ = nullptr;
    float* d_amax_dn_ = nullptr;
    int32_t* d_sum_dn_ = nullptr;
    int32_t* d_members_ = nullptr;
    int32_t* d_tok_ = nullptr;
    int32_t* d_sidx_ = nullptr;
    void* d_segs_gu_ = nullptr;
    void* d_segs_dn_ = nullptr;
    uint8_t* d_codes_gu_ = nullptr;
    uint8_t* d_codes_dn_ = nullptr;
    int32_t* d_live_ = nullptr;
    int32_t* d_ks_acc_ = nullptr;
    uint32_t* d_ks_cnt_ = nullptr;
    uint16_t* d_hdn_base_ = nullptr;  // symbolic base pointer for scatter first-row calculation

    int max_chunk_ = 320;
    int max_nseg_ = 0;
    int n_layers_ = 0;
    int lb_ = 0;
    int le_ = 0;
    int n_experts_ = 0;
    int topk_ = 0;
    int dims_ = 0;
    int width_ = 0;
    int sms_ = 0;
    int u1f_max_ctas_ = 0;
    int override_u1f_max_t_ = -1;
    int override_planrot_ = -1;
    std::vector<LayerDesc> layers_;
};

}  // namespace strata::kernels
