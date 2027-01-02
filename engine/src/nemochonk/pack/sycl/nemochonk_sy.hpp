#pragma once
// =============================================================================
// engine/src/nemochonk/sycl/nemochonk_sy.hpp
//
// Intel SYCL / Level Zero V2 kernel framework for NemoChonk-Nano-95B-A7B:
//   - Mandatory SG16 (`[[sycl::reqd_sub_group_size(16)]]`) across every kernel
//   - Level Zero V2 Immediate Command Lists & `sycl::ext::oneapi::experimental::command_graph`
//   - Xe-HPG (Arc A770), Xe2-Battlemage (Arc B580/B70), and Xe3 UMA detection
//   - 1-cycle Subgroup Register LUT (`kMxfp4DoubledInt8Lut`) for CODEC_MXFP4
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include <cuda_runtime.h>

#include <sycl/sycl.hpp>

#if __has_include(<sycl/ext/oneapi/experimental/graph.hpp>)
#include <sycl/ext/oneapi/experimental/graph.hpp>
#define NEMOCHONK_SYCL_HAS_GRAPH 1
#else
#define NEMOCHONK_SYCL_HAS_GRAPH 0
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace strata::nemochonk::sy {

constexpr int kSg = 16;
#define NC_SG16 [[sycl::reqd_sub_group_size(16)]]

struct SyclArchInfo {
    TargetArchFamily family = TargetArchFamily::SyclXeHpg;
    bool is_uma = false;
    bool has_xmx_int8 = false;
    bool has_l0_v2_imm = false;
    bool has_command_graph = false;
    int  max_compute_units = 0;
    size_t global_mem_bytes = 0;
    std::string device_name;
};

struct Blk {
    sycl::nd_item<1> it;

    int tid() const { return static_cast<int>(it.get_local_id(0)); }
    int bid() const { return static_cast<int>(it.get_group(0)); }
    int bdim() const { return static_cast<int>(it.get_local_range(0)); }
    int nblk() const { return static_cast<int>(it.get_group_range(0)); }
    int lane() const { return static_cast<int>(it.get_sub_group().get_local_linear_id()); }
    int sg_id() const { return tid() / kSg; }
    int num_sg() const { return bdim() / kSg; }

    void sync() const { sycl::group_barrier(it.get_group()); }
    void sg_sync() const { sycl::group_barrier(it.get_sub_group()); }

    template <class T>
    T shfl_xor(T v, int mask) const {
        return sycl::permute_group_by_xor(it.get_sub_group(), v, static_cast<unsigned>(mask));
    }
    template <class T>
    T shfl(T v, int src) const {
        return sycl::select_from_group(it.get_sub_group(), v, static_cast<unsigned>(src));
    }
    float sg_sum(float v) const {
        return sycl::reduce_over_group(it.get_sub_group(), v, sycl::plus<float>());
    }
    float sg_max(float v) const {
        return sycl::reduce_over_group(it.get_sub_group(), v, sycl::maximum<float>());
    }
};

template <class F>
inline void launch_sg16(cudaStream_t s, int grid, int block, size_t smem, F f) {
    auto& q = strata::sy::queue_of(s);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem ? smem : 1), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(grid) * static_cast<size_t>(block),
                              static_cast<size_t>(block)),
            [=](sycl::nd_item<1> it) NC_SG16 {
                f(Blk{it}, lm.get_multi_ptr<sycl::access::decorated::no>().get());
            });
    });
}

// 1-cycle Subgroup Register LUT for CODEC_MXFP4:
// Exact doubled E2M1 integer values in [-12, 12] fit in int8_t for 8x16x32 INT8 XMX!
inline constexpr int8_t kMxfp4DoubledInt8Lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

inline constexpr float kMxfp4FloatLut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) return sycl::bit_cast<float>(0x00400000u);
    return sycl::bit_cast<float>(static_cast<uint32_t>(e) << 23);
}

// Unaligned-safe 32-bit load across BS == 2 mod 4 superblocks
inline uint32_t ld32_u16(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
}

inline float h2f(uint16_t h) { return static_cast<float>(sycl::bit_cast<sycl::half>(h)); }
inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float siluf(float x) { return x / (1.0f + sycl::exp(-x)); }

struct Div255Table {
    float v[256];
    constexpr Div255Table() : v() {
        for (int i = 0; i < 256; ++i) v[i] = static_cast<float>(i) / 255.0f;
    }
};
inline constexpr Div255Table kDiv255{};

constexpr int sk_sb_bytes(int code) {
    return (code == 1) ? 58 :
           (code == 2) ? 70 :
           (code == 3) ? 102 :
           (code == 4) ? 134 :
           (code == 5) ? 166 :
           (code == 6) ? 198 :
           (code == 7) ? 70 :
           (code == 8) ? 262 :
           (code == 9) ? 136 : 0;
}

// Level Zero V2 Immediate Command Lists + command_graph capture/replay manager
class SyclGraphManager {
public:
    bool init(sycl::queue& q, std::string& err);
    bool begin_capture(std::string& err);
    bool end_capture(std::string& err);
    bool replay(sycl::queue& q, std::string& err);
    void reset();
    bool is_captured() const noexcept { return captured_; }

private:
    bool captured_ = false;
    bool recording_ = false;
#if NEMOCHONK_SYCL_HAS_GRAPH
    using ModifiableGraph = sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::modifiable>;
    using ExecutableGraph = sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>;
    std::unique_ptr<ModifiableGraph> mod_graph_;
    std::unique_ptr<ExecutableGraph> exec_graph_;
    sycl::queue* bound_queue_ = nullptr;
#endif
};

SyclArchInfo detect_sycl_arch_info(const sycl::device& dev);
void configure_l0_v2_immediate_command_lists();

// Core runtime & kernel launchers
void sy_wide_write_read_rmsnorm(float* H_streams, const float* sub_out, const float* norm_w,
                                float* norm_out, const WideResidualCoeffs& coeffs,
                                int N, int D, float eps, bool do_write, cudaStream_t s);

void sy_mxfp4_xmx_gemm(const uint8_t* W_e2m1, const uint8_t* W_ue8m0, const float* x,
                       float* out, int rows, int K, int N, bool accumulate, cudaStream_t s);

void sy_sk_gemv(int code, const uint8_t* W, const uint8_t* e8p_tbl, const float* x,
                float* out, int rows, int K, int N, bool accumulate, cudaStream_t s);

void sy_moe_sigmoid_top10_route(const float* logits, const float* sel_bias, int* out_idx,
                                float* out_w, int N, int E, int top_k, float routed_scale,
                                cudaStream_t s);

void sy_moe_clamped_relu2_fwht128(const float* w1_out, float* act_out, int total_elems,
                                  int N, int D, float clamp_val, cudaStream_t s);

void sy_moe_rmsnorm1_shortcut_combine(const float* routed_out, const float* route_w,
                                      const float* shared_out, float* y_out,
                                      int N, int D, int top_k, float eps, cudaStream_t s);

void sy_gdp_conv_silu_l2norm(const float* proj, const float* conv_w, float* conv_hist,
                             float* q_out, float* k_out, float* v_out,
                             int N, int H, int dk, int dv, int P, int proj_stride,
                             bool update_hist, cudaStream_t s);

void sy_gdp_p3_scan_and_norm(float* S_state, const float* q_in, const float* k_in, const float* v_in,
                             const float* f_gate, const float* beta_raw, const float* A_log,
                             const float* dt_bias, const float* g_raw, const float* o_norm_w,
                             float* y_out, int N, int H, int dk, int dv, int P,
                             float lower_bound, float eps, cudaStream_t s);

void sy_dsa_lightning_indexer_prune(const float* q_idx, const uint8_t* ik_cache,
                                    const float* block_env_hi, const float* block_env_lo,
                                    float* token_scores, int* active_blocks, uint32_t* active_count,
                                    float prune_tau, int ctx_len, int idx_heads, int idx_dim,
                                    cudaStream_t s);

void sy_dsa_sparse_mqa_forward(const float* Q, const uint8_t* kv_cache, const int* topk_indices,
                               const float* attn_sinks, float* part_o, float* part_ml,
                               float* out_ctx, int N, int k_sel, int row_stride, int kv_fmt,
                               float attn_scale, cudaStream_t s);

void sy_lm_head_bitplane_pass1_pass2(const uint8_t* W_hi, const uint8_t* W_lo,
                                     const float* row_scale, const float* lo_scale,
                                     const float* cs_err_norm, const float* x,
                                     float x_l2_norm, float tau_bound, int* surv_ids,
                                     float* surv_hi, uint32_t* surv_count, float* out_logits,
                                     int V, int D, int max_surv, cudaStream_t s);

void sy_dmtp5_lora_screen_verify_commit(const float* h_anchor, const float* emb_toks,
                                        const float* lora_A, const float* lora_B,
                                        const float* base_proj, float* h_draft_out,
                                        const uint8_t* W_e2m1, const uint8_t* W_ue8m0,
                                        const float* dyn_rows, float* screen_logits,
                                        float* S_anchor, const float* q_node, const float* k_node,
                                        const float* v_node, const float* decay_node,
                                        const float* beta_node, sycl::half* ring_k, sycl::half* ring_d,
                                        float* ring_decay, float* o_verify,
                                        int* rec_out_64b, const int* draft_ids, const int* tree_parents,
                                        const float* target_tv, const int* target_ti,
                                        const float* draft_qp, int D, int M_slots, int lora_rank,
                                        float lora_scale, int screen_vocab, int dyn_count,
                                        int n_nodes, int H, int dk, int dv, int K_topk,
                                        float temp, uint64_t seed, cudaStream_t s);

} // namespace strata::nemochonk::sy
