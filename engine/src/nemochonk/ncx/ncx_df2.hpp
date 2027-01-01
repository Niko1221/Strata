// ncx_df2.hpp - linear-only DFlash2 adapter for the standalone NemoChonk HIP runtime.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace ncx::df2 {

class LinearDrafter {
public:
    struct Target {
        const uint8_t* embedding_host = nullptr;
        uint64_t embedding_bytes = 0;
        int embedding_code = 0;
        int embedding_cols = 0;
        bool embedding_fwht = false;
        const uint8_t* e8p = nullptr;
        const int8_t* head_q = nullptr;
        const float* head_sc = nullptr;
        int head_rows = 0;
        int head_cols = 0;
        bool head_fwht = false;
    };

    LinearDrafter() = default;
    ~LinearDrafter();
    LinearDrafter(const LinearDrafter&) = delete;
    LinearDrafter& operator=(const LinearDrafter&) = delete;

    bool load(const std::string& pack_path, int device, std::string& err);
    bool bind_target(const Target& target, std::string& err);

    // Conservative host-only planning estimate for the supported NCX geometry.
    static uint64_t estimate_bytes(const std::string& pack_path, uint64_t target_embedding_bytes,
                                   int max_rows, std::string& err);

    void reset();
    bool context(const float* taps_dev, int n, int64_t pos0, std::string& err);
    bool draft_block_only(int64_t position, int32_t anchor, int32_t* drafts, float* probs,
                          std::string& err, int head_rows = -1);
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor,
               int32_t* drafts, float* probs, std::string& err);

    float* landing() const { return landing_; }
    cudaStream_t stream() const { return cs_; }
    int n_taps() const { return (int)taps_.size(); }
    int hidden() const { return N_; }
    int block_rows() const { return block_rows_; }
    int max_drafts() const { return block_rows_ - 1; }
    int top_k() const { return top_k_; }
    const std::string& arch() const { return arch_; }
    int layers() const { return L_; }
    int target_layers() const { return target_layers_; }
    int ring_slots() const { return kRing; }
    const std::vector<int>& tap_layers() const { return taps_; }
    const std::string& reduction() const { return reduction_; }
    bool capture_final_norm() const { return capture_final_norm_; }
    bool causal() const { return causal_; }
    int mask_token() const { return mask_token_; }
    const uint16_t* mask_embedding() const;
    uint64_t vram_bytes() const { return vram_; }
    bool loaded() const { return loaded_; }
    bool bound() const { return bound_; }

private:
    struct Tensor {
        std::string name, dtype;
        int64_t rows = 0, cols = 0;
        uint64_t off = 0, bytes = 0;
    };
    static constexpr int kRows = 8;
    static constexpr int kMaxLayers = 8;
    static constexpr int kRing = 2064;

    const Tensor& find(const std::string& name) const;
    const float* f32(const std::string& name) const {
        return reinterpret_cast<const float*>(blob_ + find(name).off);
    }
    int conv_stride() const { return 4 * (N_ / group_); }

    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs,
              int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool prefer_tc = false);
    bool alloc(std::string& err);
    bool alloc_target(std::string& err);
    void copy_meta(cudaStream_t cs);
    bool record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos);
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err);
    bool record_block(cudaStream_t cs, std::string& err, bool rope = true, int head_rows = -1);
    void embed_target_rows(const int32_t* tokens, int n, float* out, cudaStream_t cs);
    void run_head(const float* hidden, int n, float* logits, cudaStream_t cs);

    int device_ = -1;
    cudaStream_t cs_ = nullptr;
    bool loaded_ = false, bound_ = false;
    uint64_t vram_ = 0;

    std::vector<Tensor> tensors_;
    uint8_t* blob_ = nullptr;
    uint64_t blob_bytes_ = 0;
    bool q4_ = false, causal_ = false;
    int N_ = 0, L_ = 0, NH_ = 0, NKV_ = 0, HD_ = 0, I_ = 0;
    int window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 0;
    int block_rows_ = 8, top_k_ = 16;
    std::string arch_;
    int target_layers_ = 0;
    float theta_ = 10000.0f, eps_ = 1e-6f;
    std::vector<int> taps_;
    std::string reduction_ = "output", pack_source_;
    bool capture_final_norm_ = false;
    int64_t vocab_ = 0;

    Target target_{};
    uint8_t* embedding_dev_ = nullptr;
    size_t embedding_row_bytes_ = 0;
    uint8_t* embedding_rows_ = nullptr;
    const int8_t* head_q_ = nullptr;
    const float* head_sc_ = nullptr;
    int head_rows_ = 0, head_cols_ = 0;
    bool head_fwht_ = false;
    float* head_xh_ = nullptr;
    float* logits_ = nullptr;

    int32_t* d_meta_ = nullptr;
    int32_t* h_meta_ = nullptr;
    int32_t* m_meta_ = nullptr;
    int32_t* h_out_ = nullptr;
    int32_t* out_tok_ = nullptr;
    float* out_prob_ = nullptr;
    float* kring_[kMaxLayers] = {};
    float* vring_[kMaxLayers] = {};
    int64_t* tag_ = nullptr;
    float* rt_ctx_ = nullptr;
    float* rt_blk_ = nullptr;
    double* rope_inv_d_ = nullptr;

    uint8_t* xqp_ = nullptr;
    float* xdp_ = nullptr;
    uint8_t* xqc_ = nullptr;
    float* xdc_ = nullptr;
    float* fcy_ = nullptr;
    float* kc_ = nullptr;
    float* vc_ = nullptr;
    float *h_ = nullptr, *xn_ = nullptr, *xc_ = nullptr, *dyn_ = nullptr;
    float *q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr, *kblk_ = nullptr;
    float *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float* topval_ = nullptr;
    float* hsel_ = nullptr;
    int32_t* toptok_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    float* landing_ = nullptr;

    int64_t have_ctx_ = 0, ring_hi_ = 0;
    int32_t epoch_ = 0;
};

}  // namespace ncx::df2
