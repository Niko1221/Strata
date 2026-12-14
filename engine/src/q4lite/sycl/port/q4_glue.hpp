// src/q4lite/q4_glue.hpp - Qwen4-specific device ops, fused hyper-connection + FWHT/Q8_1 kernels,
// aligned packed S8_K/S6_K SG32 dp4a + 1-pass Xe2 XMX trunk GEMM, BF16 MTP GEMV, and GPU 27L ViT encoder.
#pragma once

#include "strata/ling32/ling32_vision.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::q4lite::gpu {

void hc_norm(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, cudaStream_t s);
void hc_norm_rot(const float* h, const float* w, int N, int hc, int D, float eps, float* hn,
                 float* rot_f32, void* out_q8, bool use_q8, cudaStream_t s);

void hc_down_act(float* t, int N, int rank, int hc, cudaStream_t s);
void hc_down_act_rot(float* t, int N, int rank, int hc, float* trot_f32, void* out_q8, bool use_q8, cudaStream_t s);

void hc_mix(const float* u, const float* hn, int N, int hc, int D, float* x, cudaStream_t s);
void hc_mix_rot(const float* u, const float* hn, int N, int hc, int D, float* x,
                float* xr_f32, void* out_q8, bool use_q8, cudaStream_t s);

void hc_inject(float* h, const float* y, const float* raw, int N, int hc, int D, cudaStream_t s);
void hc_repeat(const float* x, int N, int hc, int D, float* h, cudaStream_t s);

void route_topk(const float* logits, int N, int E, int top_k, bool norm_topk, int* idx, float* w, cudaStream_t s);
void gemv2_f32(const float* W1, int rows1, float* out1, const float* W2, int rows2, float* out2,
               int K, const float* x, int N, cudaStream_t s);

void moe_merge(const float* ye, const float* w, const float* sh, const float* sg, int N, int top_k, int D, float* y, cudaStream_t s);

void ple_gate(const float* key_n, const float* q_n, const float* value, int N, int hc, int D, float* gv, cudaStream_t s);
void ple_conv_add(float* h, const float* gv, const float* gvn, const float* w, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s);
void ple_hist_advance(const float* gvn, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s);

void repack_sk_s8(const uint8_t* W, int code, int rows, int K, int8_t* q, float* sc, cudaStream_t s);
void gemv_s8p_q8(const int8_t* q, const float* ep, int rows, int K, const void* act_q8, int N, float* out, int out_stride, cudaStream_t s);
void gemv_s8p_f32(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);
bool gemm_s8p_xmx(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s);

void gemv_bf16(const uint16_t* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s);

void rmsnorm_1pw(const float* x, const float* w_raw, int N, int D, float eps, float* y, cudaStream_t s);
void mtp_add_emb(float* r_m, const float* e2, int N, int hc, int D, cudaStream_t s);
void swiglu_f32(const float* g, const float* u, int total, float* out, cudaStream_t s);
void argmax_rows(const float* logits, int N, int V, int* out_ids, cudaStream_t s);

void loop_delta_rmsnorm(const float* r_exit, const float* r_entry, const float* w_raw, int N, int HD, float eps, float* dn, cudaStream_t s);
void loop_silu(float* x, int total, cudaStream_t s);
void loop_gate_add(const float* r_entry, const float* upd, const float* gate_w, int N, int HD, float* r_mixed, cudaStream_t s);
void loop_scale_add(float* y, const float* dy, const float* d_omega, float fixed_scale, int N, int D, cudaStream_t s);

void bias_gelu_erf(float* x, const float* b, int N, int D, cudaStream_t s);
void bias_add(float* x, const float* b, int N, int D, cudaStream_t s);
void df2_capture_tap(const float* x, float* taps_out, int N, int D, int n_taps, int tap_slot, cudaStream_t s);

struct Q4VisionGpuArena {
    uint8_t* arena = nullptr;
    size_t bytes = 0;
    uint16_t *patch_w = nullptr, *pos = nullptr;
    float *patch_b = nullptr, *merger_w = nullptr, *merger_b = nullptr;
    uint16_t *fc1_w = nullptr, *fc2_w = nullptr;
    float *fc1_b = nullptr, *fc2_b = nullptr;
    struct Blk {
        float *n1w, *n1b, *n2w, *n2b, *qkv_b, *proj_b, *fc1_b, *fc2_b;
        uint16_t *qkv_w, *proj_w, *fc1_w, *fc2_w;
    };
    std::vector<Blk> blk;
};
bool vision_gpu_upload(const strata::ling32::VisionWeights& w, const std::vector<float>& fc1_w, const std::vector<float>& fc1_b,
                       const std::vector<float>& fc2_w, const std::vector<float>& fc2_b, int device, Q4VisionGpuArena& out, std::string& err);
void vision_gpu_free(Q4VisionGpuArena& a, int device);
bool vision_gpu_encode(const strata::ling32::VisionCfg& c, const Q4VisionGpuArena& a, const strata::ling32::PreparedImage& img,
                       int device, std::vector<float>& out_embeds, std::string& err);

}  // namespace strata::q4lite::gpu
