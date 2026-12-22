// Xing4.0-29B-A4B's MTP (nextn) draft block and the draft KV it owns.
//
// One block, `blk.<trunk_blocks>.*`: a plain pre-norm residual layer (no hyper-connections) whose attention and
// MoE are the same MLA / sigmoid-MoE the trunk uses.  Its input is the token embedding and the trunk's normed
// hidden of the PREVIOUS position, mixed by nextn.eh_proj.  Its output is normalised by nextn.shared_head_norm
// and read through the model's own output head.  The nextn copies of the embedding and head in the GGUF are
// byte-identical to token_embd / output, so this class is handed the trunk's device pointers instead of holding
// a second 504 MiB.
//
// The draft KV is a one-block KvCache owned by the caller.  A forward call appends at `cache.len`; the caller
// rewinds `len` to drop rejected drafts.  Nothing here touches the trunk cache.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata {
class GgufModel;
}

namespace strata::xing4_0 {

struct Geometry;
struct KvCache;

class Mtp {
public:
    /// The GGUF is only read here: every weight is uploaded or copied into a private arena, so the mapping may be
    /// released with the caller's model.  `token_embd` / `output` are the trunk's resident device weights.
    static std::unique_ptr<Mtp> load(const strata::GgufModel& model, const Geometry& g, const void* token_embd,
                                     int token_embd_type, const void* output, int output_type, std::string& err);
    ~Mtp();
    Mtp(const Mtp&) = delete;
    Mtp& operator=(const Mtp&) = delete;

    /// Run `tokens.size()` rows of the draft block.  `seeds` is device [rows, hidden] - the trunk's normed
    /// hidden of each row's previous position.  The draft KV is advanced by `tokens.size()`.  `logits_last`
    /// (optional) receives the last row's vocabulary logits on the host; `hidden_last` (optional) receives the
    /// last row's normed block output on the device, which is the seed of a chained draft.
    bool forward(const std::vector<int32_t>& tokens, const float* seeds, KvCache& cache,
                 std::vector<float>* logits_last, float* hidden_last, std::string& err);

    /// Resident bytes of the block (non-expert weights + the 64-expert arena), for the startup line.
    std::size_t weight_bytes() const;

private:
    struct Impl;
    explicit Mtp(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::xing4_0
