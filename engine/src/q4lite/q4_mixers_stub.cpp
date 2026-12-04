// src/q4lite/q4_mixers_stub.cpp - the placeholder mixers (used until q4_mixers_fn.cu exists): the engine builds and runs the hyper-connection / MoE / head path;
// a token mixer call stops with a clear message.
#include "q4_mixers.hpp"

namespace strata::q4lite {
namespace {
class StubMixers final : public Mixers {
public:
    bool init(const GpuModel&, const EngineOptions&, std::string&) override { return true; }
    void destroy() override {}
    void reset() override {}
    bool gdn(int, const float*, const float*, int, int, float*, cudaStream_t, std::string& err) override { err = "GDN mixer not built (q4_mixers_fn.cu missing)"; return false; }
    bool attn(int, const float*, const float*, int, int, float*, cudaStream_t, std::string& err) override { err = "attention mixer not built (q4_mixers_fn.cu missing)"; return false; }
};
}  // namespace
std::unique_ptr<Mixers> make_mixers() { return std::make_unique<StubMixers>(); }
}  // namespace strata::q4lite
