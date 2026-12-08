// src/q4lite/q4_loop.hpp - the owner's Loop adapter (Qwen4-35B-A3B-Loop.safetensors, format strata_dual_coda_loop_v1) for strata-q4-lite.
//
// Math (the owner's trainer 03_train_dual_coda_loop.py, forward_looped):
//   pass 0 runs the stock layers 0..core_end-1; the anchor is the residual entering the core (layer 12), m_prev the residual after the core's last layer.
//   Extra pass p = 1 .. T-1: h = anchor; for every core layer il (12..27):
//       h = h + sigmoid(gate_il) * up_il( silu( down_il( rms(m_prev - h) * (1 + norm_il) ) ) )        (ONE rms over the whole hc*D vector, eps 1e-6)
//       the layer il runs with core_lora.pass_p.il on both sub-layers; m_prev = h after the pass.
//   LoRA: y += 0.25 * B (A x), x = the hyper-connection-mixed input of the sub-layer, y = the sub-layer's output before the inject; "attn" on the
//   token mixer, "mlp" on the MoE block.  The coda layers (28..39) carry coda_lora.<universal|compact>.il (T >= 2 only), their delta times
//   cd_omega[il - 28] on the tokens from the first </think> (248069) on.
// Off (loop_passes < 2) the engine never constructs this class.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

class LoopAdapter {
public:
    ~LoopAdapter() { destroy(); }
    // coda: "universal" | "compact";  max_tokens: the engine's widest forward()
    bool load(const std::string& path, const std::string& coda, int passes, int D, int hc, int n_layers, int max_tokens, int device, std::string& err);
    void destroy();

    int passes() const { return passes_; }
    int core_start() const { return core_start_; }
    int core_end() const { return core_end_; }
    bool is_core(int il) const { return il >= core_start_ && il < core_end_; }
    bool has_lora(int kind, int pass, int il) const;
    const std::string& summary() const { return summary_; }

    // the after-</think> flags of the N tokens at positions pos0 ..: call once per forward() (before the layers)
    void set_flags(const int* ids, int N, int pos0, cudaStream_t s);
    // h [N, hc*D] += sigmoid(gate) * up(silu(down(rms(m_prev - h) * (1 + norm)))) of core layer il
    void mixer(int il, float* h, const float* mprev, int N, cudaStream_t s);
    // y [N, D] += 0.25 * B(A x) of the (pass, il, kind) LoRA when there is one; kind 0 = attn (token mixer), 1 = mlp (MoE)
    void lora_add(int kind, int pass, int il, const float* x, float* y, int N, cudaStream_t s);

private:
    struct Lora { uint16_t *a = nullptr, *b = nullptr; int in = 0, out = 0, rank = 0; };
    struct Mix { float *norm1 = nullptr, *gate = nullptr; uint16_t *a = nullptr, *b = nullptr; };
    std::vector<void*> allocs_;
    std::vector<Mix> mix_;                 // [core layer]
    std::vector<Lora> core_;               // [(pass - 1) * core_len + core layer][2]
    std::vector<Lora> coda_;               // [coda layer][2]
    std::vector<float> cd_;                // cd_omega per coda layer
    float *d_ns_ = nullptr, *d_tmp_ = nullptr, *d_flag_ = nullptr;
    std::vector<float> h_flag_;
    int passes_ = 0, D_ = 0, hc_ = 0, n_layers_ = 0, max_tokens_ = 0, device_ = 0, rank_mix_ = 0;
    int core_start_ = 12, core_end_ = 28, coda_n_ = 12;
    int64_t close_pos_ = INT64_MAX;        // position of the first </think> token of the sequence (INT64_MAX: none yet)
    std::string summary_;
    float* up(const std::vector<float>& v, std::string& err);
    uint16_t* up_f16(const std::vector<float>& v, std::string& err);
};

}  // namespace strata::q4lite
