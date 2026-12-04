// src/q4lite/q4_engine.hpp - the Qwen4-35B-A3B forward pass on the GPU (Mode A: every weight resident).
//
// forward() takes token ids, runs them at the next positions through the 40 layers (30 GatedDeltaNet + 10 QSA attention, all with a MoE block and two
// hyper-connections), and returns the logits of the last n_logits tokens.  One entry point serves decode (N = 1), a verify batch and prefill chunks
// (N up to max_tokens).  The recurrent state, the conv histories and the KV caches are the engine's; checkpoint() / restore() rewind them.
// The token mixers (GDN, QSA attention + indexer) are behind the Mixers interface (q4_mixers.hpp) so that the kernels of the other sub-workers plug in.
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

struct EngineOptions {
    int max_tokens = 256;        // tokens per forward() call
    int max_ctx = 8192;          // KV rows per attention layer
    int logits_rows = 0;         // rows of the logits buffer: 0 = max_tokens
    bool act_q8 = false;         // trunk projections on Q8_1 activations (the fast path); false = float activations (accuracy reference)
    bool capture = false;        // keep named intermediates on the host (tests): captures()
    int device = 0;
    bool profile = false;        // STRATA_Q4_PROFILE=1 or --profile: per-section GPU time (syncs between sections: relative numbers only)
    int loop_passes = 0;         // the owner's Loop (q4_loop.hpp): 0 = off (today's code path), 2 / 3 = recurrent core passes; CUDA graphs are off with it
    std::string loop_file;       // Qwen4-35B-A3B-Loop.safetensors
    std::string loop_coda = "universal";   // coda LoRA set: "compact" for the Compact tier, "universal" for Balanced / Ultra
    int loop_core_start = 12, loop_core_end = 28;   // set from the file when it is loaded (the mixers' extra state slots follow it)
    int moe_tc_min_n = 16;       // routed experts of batches with at least this many tokens: grouped tensor-core kernels (0 = per-pair)
};

class Mixers;   // q4_mixers.hpp

class Q4Engine {
public:
    Q4Engine();
    ~Q4Engine();
    Q4Engine(const Q4Engine&) = delete;
    Q4Engine& operator=(const Q4Engine&) = delete;

    // ple: the opened PLE table (PLE-Q4.gguf / PLE-Q8_0.gguf), not owned; may be null only for a test that skips PLE layers (the PLE layer then adds nothing)
    bool init(GpuModel& model, const EngineOptions& opt, strata::kernels::PleTable* ple, std::string& err);
    void destroy();

    void reset();                        // empty context: position 0, zero recurrent state / histories / caches
    int pos() const { return pos_; }
    // Runs ids[0..N) at positions pos .. pos+N-1.  Logits of the LAST n_logits of them go to `logits` [n_logits][V].
    bool forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err);
    // the residual streams [N][hc*D] after the last layer for the last forward() (for the R39 comparison)
    bool last_streams(std::vector<float>& out, int rows, std::string& err);

    // test hook: named intermediates "L<il>.<tag>" of the last forward() when opt.capture: [N][width] floats
    const std::map<std::string, std::vector<float>>& captures() const { return cap_; }
    std::string profile_report(bool reset = true);
    EngineOptions opt;
    double last_forward_ms = 0;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    GpuModel* m_ = nullptr;
    int pos_ = 0;
    std::map<std::string, std::vector<float>> cap_;
    std::map<std::string, double> prof_ms_;
    int prof_calls_ = 0;
    friend class Mixers;
};

}  // namespace strata::q4lite
