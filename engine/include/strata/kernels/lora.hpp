// include/strata/kernels/lora.hpp - a LoRA adapter on the mixer's output projections: the engine's side of
// llama.cpp's `llama_adapter_lora` (`--lora` / `--lora-scaled`), for the two projections whose input is the
// mixer's output and whose output is the layer's residual write:
//
//   GDN layers:  ssm_out.weight       (ssm_value_dim -> n_embd)
//   QSA layers:  attn_output.weight   (n_head * head_dim -> n_embd)
//   and the QSA layers' attn_q / attn_k / attn_v (n_embd -> their rows; PEFT's q/k/v_proj), on the mixer's output
//
// For layer l with an adapter there, the projection's output y = W x becomes
//
//   y <- y + s B (A x)        A = lora_a (rank x n_in), B = lora_b (n_out x rank), s = scale * alpha / rank
//
// exactly llama.cpp's `llm_build_lora_mm` (alpha 0: s = scale).  The same holds for the output head (`output.weight`,
// n_embd -> n_vocab, on the final mixer's output that the head reads): its slot follows the layers' (LoraTarget).
// Several files are summed: their ranks are stacked,
// each B already multiplied by its own s.  A and B stay fp32 on every device that runs the layer (tens of MB), the
// products are fp32.  Off unless an adapter is loaded; the kernels read a device on/off flag (on once uploaded;
// --serve does not switch it per request), so the captured graphs are the same either way.  With the flag off the projection's output is untouched: the
// result is bit-identical to the engine without an adapter.  The MTP draft layer never has one (it drafts; the
// verified tokens are the adapted model's).
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {

/// One layer's adapter as the loader builds it (host): `a` rank x n_in, `b` n_out x rank, B already scaled.
struct LoraLayerHost {
    int64_t rank = 0, n_in = 0, n_out = 0;
    std::vector<float> a, b;
    bool stack(int64_t in, int64_t out, int64_t r, float s, const std::vector<float>& add_a, const std::vector<float>& add_b);
};

/// Feeds every loaded slot to a session identity builder (SessionIdentityBuilder).  The slot number goes in with the
/// tables, so the same tensors on another target or layer give another identity.
template <class Builder>
void lora_identity(Builder& b, const std::vector<LoraLayerHost>& slots) {
    for (size_t i = 0; i < slots.size(); ++i) {
        const LoraLayerHost& h = slots[i];
        if (h.rank == 0) continue;
        b.u64("slot", (uint64_t) i);
        b.i64("rank", h.rank);
        b.bytes("a", h.a.data(), h.a.size() * sizeof(float));
        b.bytes("b", h.b.data(), h.b.size() * sizeof(float));
    }
}

/// Largest summed rank of one layer (a block holds a chunk of tokens' A x in shared memory).
constexpr int64_t kLoraMaxRank = 512;
/// Tokens a call may pass while its stream is being captured (the decode and verify windows); a longer call (the
/// prompt path, eager) uses a scratch grown on demand.
constexpr int64_t kLoraCaptureTokens = 64;

inline bool LoraLayerHost::stack(int64_t in, int64_t out, int64_t r, float s,
                                 const std::vector<float>& add_a, const std::vector<float>& add_b) {
    const int64_t r0 = rank, rn = r0 + r;
    if (rn > kLoraMaxRank) return false;
    n_in = in;
    n_out = out;
    a.insert(a.end(), add_a.begin(), add_a.end());
    std::vector<float> nb((size_t) (out * rn));
    for (int64_t i = 0; i < out; ++i) {
        for (int64_t k = 0; k < r0; ++k) nb[(size_t) (i * rn + k)] = b[(size_t) (i * r0 + k)];
        for (int64_t k = 0; k < r; ++k) nb[(size_t) (i * rn + r0 + k)] = s * add_b[(size_t) (i * r + k)];
    }
    b = std::move(nb);
    rank = rn;
    return true;
}

/// What a table slot adapts.  Slot `target * n_layers + layer`: target 0 keeps the slot = the layer (the mixer's
/// output projection, ssm_out / attn_output), the output head is one slot, lora_slot(LoraTarget::kHead).
enum class LoraTarget : int64_t {
    kMixerOut = 0,   ///< blk.<l>.ssm_out.weight (GDN) / blk.<l>.attn_output.weight (QSA)
    kHead = 1,       ///< output.weight (n_embd -> n_vocab), layer 0 only
    kDraftHead = 2,  ///< the MTP draft head's rows of output.weight (its token subset), made by lora_add_rows
    kAttnQ = 3,      ///< blk.<l>.attn_q.weight (QSA: n_embd -> n_head * 2 * head_dim, the q|gate rows), on the mixer's output
    kAttnK = 4,      ///< blk.<l>.attn_k.weight (QSA: n_embd -> n_head_kv * head_dim)
    kAttnV = 5,      ///< blk.<l>.attn_v.weight (QSA: n_embd -> n_head_kv * head_dim)
    kGdnQkv = 6,     ///< blk.<l>.attn_qkv.weight (GDN: n_embd -> the q|k|v rows, V block in the GGUF's tiled head order)
    kGdnZ = 7,       ///< blk.<l>.attn_gate.weight (GDN: n_embd -> ssm_value_dim, the z gate)
    kShGate = 8,     ///< blk.<l>.ffn_gate_shexp.weight (the shared expert: n_embd -> n_ff_shexp)
    kShUp = 9,       ///< blk.<l>.ffn_up_shexp.weight
    kShDown = 10,    ///< blk.<l>.ffn_down_shexp.weight (n_ff_shexp -> n_embd)
    kGdnBeta = 11,   ///< blk.<l>.ssm_beta.weight (GDN: n_embd -> ssm_v_heads)
    kGdnAlpha = 12,  ///< blk.<l>.ssm_alpha.weight (GDN: n_embd -> ssm_v_heads)
    kHcDown = 13,    ///< blk.<l>.hc_attn_down.weight (HC: hc*n_embd -> hc_lr)
    kHcInject = 14,  ///< blk.<l>.hc_attn_inject.weight (HC: hc*n_embd -> hc)
    kHcUp = 15,      ///< blk.<l>.hc_attn_up.weight (HC: hc_lr -> hc*n_embd)
    kOutHcDown = 16, ///< output_hc_down.weight (final HC: hc*n_embd -> hc_lr), layer 0 only
    kOutHcUp = 17,   ///< output_hc_up.weight (final HC: hc_lr -> hc*n_embd), layer 0 only
    kCount = 18,
};

struct Lora {
    bool loaded = false;
    int64_t rank_max = 0;          ///< the largest summed rank of any slot
    int64_t n_layers = 0;          ///< slots per target
    std::vector<bool> adapted;     ///< per slot: an adapter there
    std::vector<int64_t> n_out;    ///< per slot: the rows it adds to (0 where none)
    /// Slot `slot` (a layer's output projection, see LoraTarget) is followed by the adapter.  Decided at load time,
    /// never per request: it adds kernels to the graphs, so the graphs depend on it.
    bool covers(int64_t slot) const { return loaded && slot >= 0 && slot < (int64_t) adapted.size() && adapted[(size_t) slot]; }
    int64_t slot(LoraTarget t, int64_t layer = 0) const { return (int64_t) t * n_layers + layer; }
    bool covers(LoraTarget t, int64_t layer = 0) const { return loaded && covers(slot(t, layer)); }
};

/// The loaded adapter (empty until `lora_upload`).
const Lora& lora();

/// Upload the adapter built by the loader (`slots` has n_layers * k entries, k <= LoraTarget::kCount, laid out as
/// LoraTarget says; rank 0 = none there).  Starts ON.  Once, before any graph is captured (the graphs hold the
/// tables' addresses).  The first form: the mixers' output projections only (n_layers = slots.size()).
bool lora_upload(const std::vector<LoraLayerHost>& slots, std::string& err);
bool lora_upload(const std::vector<LoraLayerHost>& slots, int64_t n_layers, std::string& err);

/// A slot whose B is `src`'s rows `rows` (A the same): the MTP draft head, which reads a subset of output.weight's rows,
/// gets the head's adapter on the same rows.  No-op (true) when `src` is not covered.  Before any graph that applies
/// `dst` is captured; again with the same rows is a no-op.
bool lora_add_rows(LoraTarget dst, LoraTarget src, const std::vector<int32_t>& rows, std::string& err);

/// A layer split: put the loaded adapter's tables on the CURRENT device too (lora_apply uses the tables of the
/// device it runs on).  No-op without an adapter or when this device has them already.
bool lora_replicate(std::string& err);

/// Turns the loaded adapter on or off on every device that holds it.  Synchronizes them when it changes.
void lora_set_enabled(bool on);
bool lora_enabled();

/// Device bytes of the tables on one device (the VRAM a layer split's stage pays for them).
uint64_t lora_device_bytes();
/// The same for tables the loader built, before anything is uploaded (a layer split's VRAM estimate).
uint64_t lora_device_bytes(const std::vector<LoraLayerHost>& layers);

/// y[t * ldy + o] += s B (A x[t * ldx + :]) for t < n, o < n_out, gated by the device flag (off: nothing written).
/// `layer` is the slot (Lora::slot; a layer's own number for its mixer output).  No-op for a slot the adapter does not cover.  ldx / ldy 0 = dense rows.  Capturable for n <= kLoraCaptureTokens
/// (two kernels per 8 tokens through the layer's own scratch, the second a programmatic dependent launch where
/// the device has it; no host sync); a longer eager call runs two tiled
/// products through a per-stream scratch grown on demand.
void lora_apply(int64_t layer, const float* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream);
/// The same with x as FP16 bits (the prompt path's gated attention, `attn_h`).
void lora_apply_f16(int64_t layer, const uint16_t* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream);

struct LoraGroupItem {
    int64_t slot = -1;
    float* y = nullptr;
    int64_t ldy = 0;
};
/// Apply up to 3 slots sharing input `x` without recomputing A*x: one batched `down` launch + one batched `up` launch.
void lora_apply_group(const LoraGroupItem* items, int count, const float* x, int64_t ldx, int64_t n, void* stream);

}  // namespace strata::kernels
