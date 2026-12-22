// Xing4.0-29B-A4B's standard MoE and dense MLP, CUDA orchestration.
//
// The routed experts read the hidden state directly (there is no latent projection), so this is not the
// hy4-flash latent_moe path.  It reuses the engine's existing exact matvec/grouped-matvec and SwiGLU
// quantiser: the arithmetic stays the one every other Q6_K/Q4_K projection uses, and this file only
// arranges the groups (token, selected expert) and the final weighted combine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::xing4_0 {

/// Device weight views. `*_type` are ggml's stable ids (0 F32, 1 F16, 8 Q8_0, 12 Q4_K, 14 Q6_K, ...).
/// Routed expert layouts are [n_expert][n_ff][n_embd] for gate/up and [n_expert][n_embd][n_ff] for down.
/// The shared expert is one [n_shared_ff][n_embd] gate/up and [n_embd][n_shared_ff] down.
struct MoeGpuWeights {
    const void* router = nullptr;      ///< [n_expert][n_embd], usually F32
    int router_type = 0;
    const float* router_bias = nullptr;///< exp_probs_b.bias, [n_expert], or nullptr
    const void* expert_gate = nullptr;
    const void* expert_up = nullptr;
    const void* expert_down = nullptr;
    int expert_type = 0;
    const void* shared_gate = nullptr;
    const void* shared_up = nullptr;
    const void* shared_down = nullptr;
    int shared_type = 0;
    /// The prompt's full arena can keep one expert's gate, up and down rows in ONE blob ([gate | up | down],
    /// the layout the fused prompt kernels read).  Then expert_gate/up/down are three offsets inside blob 0,
    /// expert_blob_stride is one blob's bytes, and every expert e starts at expert_gate + e * expert_blob_stride.
    /// Decode caches and the grouped/MMQ paths keep the three-plane layout (expert_packed false).
    bool expert_packed = false;
    std::size_t expert_blob_stride = 0;
};

/// Host-side protection set for the verify-window pipeline.  While token t's grouped launches are still reading
/// the arena, the uploader for token t+1 must not pick one of token t's slots as its victim.  `slots[0..count)`
/// are the global/per-layer slot numbers that must stay untouched; the caller resets `count` once per layer.
struct MoeStageProtect {
    int32_t* slots = nullptr;
    int capacity = 0;
    int count = 0;
};

/// Called once a layer, after routing and before the expert launches, with the device ids read back to the host:
/// the caller then uploads only the experts this call selected (decode picks top-4 of 64, and a whole 64-expert
/// layer is about 576 MB).  `ids` holds n_tok*top_k expert ordinals.  Null = a caller that filled the arena itself.
struct MoeStage {
    /// Fills `slots[g]` with the arena row the caller put expert `ids[g]` in.  The grouped kernels then read
    /// `arena + slots[g] * stride`; a cache can keep a bounded set of experts per layer and reuse them across
    /// tokens.  `slots[g] == ids[g]` is the no-cache identity mapping.
    bool (*fn)(void* ctx, const int32_t* ids, int32_t* slots, int count, void* stream, std::string* err) = nullptr;
    void* ctx = nullptr;
    /// True only when `slots[g] == ids[g]` for every staged row.  The prompt MMQ indexes the expert weight plane by
    /// these ids, so it must stay off for a cache/global slot mapping and for a prefetch window at a nonzero base.
    bool identity_ids = false;
    /// Set together with `identity_ids` when the arena already holds every expert at its own id, as with a
    /// prefetched window at base 0.  Nothing has to move: the router's ids are the arena slots, so skip the host
    /// readback, the staging callback and the slot upload for this layer.
    bool direct_ids = false;
    /// Optional overlap path: route readback and expert uploads run on `aux_stream`, so the shared expert's
    /// matvecs on the main stream can execute while the copy engine is busy.  All four handles must be set to
    /// enable it; `host_ids`/`host_slots` are pinned arrays of at least n_tok*top_k elements.
    void* aux_stream = nullptr;
    void* route_ready_event = nullptr;
    void* ids_ready_event = nullptr;
    void* copies_done_event = nullptr;
    int32_t* host_ids = nullptr;
    int32_t* host_slots = nullptr;
    /// Opt-in verify-window pipeline (`STRATA_XING4_VERIFY_PIPE=1`).  When set and `n_tok` is 2..4, the routed
    /// experts are staged one token at a time on `aux_stream`; `verify_events[t]` marks "token t's copies and
    /// slot ids are ready", and the main stream waits on it before computing token t.  `verify_protect` keeps the
    /// slots another token is still reading out of the uploader's victim set.  All four events and the protect
    /// set must be provided; otherwise the old whole-window path runs unchanged.
    bool verify_pipeline = false;
    MoeStageProtect* verify_protect = nullptr;
    void* verify_events[4] = {nullptr, nullptr, nullptr, nullptr};
};

std::size_t standard_moe_scratch_bytes(int n_tok, int n_embd, int n_ff, int n_expert, int top_k, int n_shared_ff);

/// Compute router logits, sigmoid/top-k with the model's correction bias and scale, run the selected experts
/// with one grouped gate/up launch and one grouped down launch, then add the shared expert from the original
/// row. `ids` and `topk_weights` are caller-owned device arrays [n_tok*top_k]. `scratch` is at least
/// `standard_moe_scratch_bytes(...)` bytes.
void standard_moe(const float* x, const MoeGpuWeights& w, int n_tok, int n_embd, int n_ff, int n_expert, int top_k,
                  int n_shared_ff, float routed_scale, int32_t* ids, float* topk_weights, float* out, void* scratch,
                  void* stream, const MoeStage* stage = nullptr);

/// XING4_DEBUG_MOE=<dir> beyond standard_moe_debug(): write parts/weights/shared/out for a multi-token call.
void standard_moe_debug(const char* dir, int layer);

std::size_t dense_mlp_scratch_bytes(int n_tok, int n_embd, int n_ff);

/// The two leading blocks' plain SwiGLU MLP. gate/up are [n_ff][n_embd], down [n_embd][n_ff].
void dense_mlp(const float* x, const void* gate, int gate_type, const void* up, int up_type, const void* down,
               int down_type, int n_tok, int n_embd, int n_ff, float* out, void* scratch, void* stream);

}  // namespace strata::xing4_0
