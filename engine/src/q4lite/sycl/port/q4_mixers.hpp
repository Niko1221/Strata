// src/q4lite/q4_mixers.hpp - the token mixers of Qwen4: GatedDeltaNet (30 layers) and QSA attention with indexer (10 layers).
#pragma once

#include "q4_engine.hpp"

namespace strata::q4lite {

class Mixers {
public:
    virtual ~Mixers() = default;
    virtual bool init(const GpuModel& m, const EngineOptions& opt, std::string& err) = 0;
    virtual void destroy() = 0;
    virtual void reset() = 0;
    virtual bool gdn(int il, const float* x, const void* act_rot, bool act_q8, int N, int pos0, float* y, cudaStream_t s, std::string& err, int pass = 0) = 0;
    virtual bool attn(int il, const float* x, const void* act_rot, bool act_q8, int N, int pos0, float* y, cudaStream_t s, std::string& err, int pass = 0) = 0;
    virtual void checkpoint() {}
    virtual bool rollback(int pos0, int n_keep, std::string&) { (void)pos0; (void)n_keep; return false; }
    virtual size_t state_bytes() const { return 0; }
};

std::unique_ptr<Mixers> make_mixers();

}  // namespace strata::q4lite
