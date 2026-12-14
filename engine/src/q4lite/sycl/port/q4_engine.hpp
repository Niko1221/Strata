// src/q4lite/q4_engine.hpp - the Qwen4-35B-A3B forward pass on the GPU (Mode A: every weight resident).
//
// Supports plain / chunked prefill & decode, speculative verify (checkpoint / rollback + GPU top-1 fast path for MTP),
// Dual-Coda Recurrent Loop Adapter (L12..27 core + L28..39 coda), Vision embedding injection + 3D M-RoPE, and Q8_1 decode.
#pragma once

#include "q4_model.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace strata::kernels { class PleTable; }

namespace strata::q4lite {

class LoopAdapter;
struct Q4VisionSpan;

struct EngineOptions {
    int max_tokens = 256;        // tokens per forward() call
    int max_ctx = 8192;          // KV rows per attention layer
    int logits_rows = 0;         // rows of the logits buffer: 0 = max_tokens
    bool act_q8 = false;         // decode projections on Q8_1 + dp4a activations (N < moe_tc_min_n)
    bool capture = false;        // keep named intermediates on the host (tests): captures()
    int device = 0;
    int moe_tc_min_n = 16;       // routed experts of batches with at least this many tokens: grouped XMX/TC kernels
    int loop_passes = 0;         // >= 2 enables Dual-Coda Loop Adapter passes (2 = 1 extra pass, 3 = 2 extra passes)
};

class Mixers;

class Q4Engine {
public:
    Q4Engine();
    ~Q4Engine();
    Q4Engine(const Q4Engine&) = delete;
    Q4Engine& operator=(const Q4Engine&) = delete;

    bool init(GpuModel& model, const EngineOptions& opt, strata::kernels::PleTable* ple, std::string& err, const LoopAdapter* loop = nullptr);
    void destroy();

    void reset();
    int pos() const { return pos_; }

    // Standard forward: runs ids[0..N) at positions pos .. pos+N-1; copies last n_logits rows [n_logits][V] to `logits` when non-null.
    bool forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err);

    // Multimodal forward: replaces placeholder rows in [chunk_start, chunk_start + N) with Vision embeddings before hc_repeat.
    bool forward_multimodal(const int* ids, int N, const Q4VisionSpan* spans, size_t n_spans, int chunk_start,
                            int n_logits, std::vector<float>* logits, std::string& err);

    // Fast GPU-argmax forward: runs ids[0..N), computes top-1 token id on GPU for all N positions (`out_top1` [N]), copying only 4*N bytes D2H.
    bool forward_top1(const int* ids, int N, std::vector<int>& out_top1, std::string& err);

    // Speculative verify support (MTP): snapshot before a verify window of N <= 16 tokens, then commit first n_keep tokens.
    void checkpoint();
    bool rollback(int n_keep, std::string& err);

    // Multimodal 3D M-RoPE [cells * 3] table management (nullptr when cleared)
    bool set_mrope_table(const int32_t* h_tab_3d, int cells, std::string& err);
    void clear_mrope_table();

    // Per-request Loop bypass (`GEN loop_passes=1` runs stock 1-pass even when LoopAdapter is loaded)
    void set_loop_bypass(bool bypass);
    bool loop_bypass() const;

    // Optional DFlash2 block-input tap capture (zero overhead when not enabled)
    bool enable_taps(const std::vector<int>& layers, std::string& err);
    const float* taps_dev() const;
    int taps_width() const;
    cudaStream_t stream() const;

    // Exact runtime VRAM estimate (engine buffers + GDN state + QSA KV caches) for safe reserve & max_ctx sizing
    static size_t estimate_runtime_vram_bytes(const Q4Cfg& cfg, const EngineOptions& opt);

    // Residual streams [rows][hc*D] after layer 39 of the last forward()
    bool last_streams(std::vector<float>& out, int rows, std::string& err);
    const float* device_last_streams() const;

    const std::map<std::string, std::vector<float>>& captures() const { return cap_; }
    EngineOptions opt;
    double last_forward_ms = 0;

private:
    bool forward_impl(const int* ids, int N, const Q4VisionSpan* spans, size_t n_spans, int chunk_start,
                      int n_logits, std::vector<float>* logits, std::vector<int>* top1_out, std::string& err);

    struct Impl;
    std::unique_ptr<Impl> p_;
    GpuModel* m_ = nullptr;
    int pos_ = 0;
    std::map<std::string, std::vector<float>> cap_;
    friend class Mixers;
};

}  // namespace strata::q4lite
