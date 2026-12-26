#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/remote_shm.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {
class RemoteExpertOpt;

/// A static, profile-filled expert tier on another CUDA device. CUDA0 keeps all
/// dense weights and state; results return through the existing pinned CPU rows.
class RemoteExperts {
public:
    RemoteExperts() = default;
    ~RemoteExperts();
    RemoteExperts(const RemoteExperts&) = delete;
    RemoteExperts& operator=(const RemoteExperts&) = delete;

    /// Initialise the device before the host expert arena registers
    /// tens of GiB of portable mapped memory with CUDA.
    static bool preflight(int device, double& free_gib, std::string& err);
    bool open(int device, int slots, int64_t layers, int64_t experts,
              const std::vector<std::pair<int32_t, int32_t>>& ranked,
              const ExpertCache& primary, ExpertSource& source,
              std::vector<uint8_t>& claimed, std::string& err, bool auto_size = false);
    void close();

    /// `kind` is the primary verifier's classification (-1 = CPU candidate),
    /// or null on the one-token path. Entries already served on CUDA0 are excluded.
    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
               int64_t k, const int32_t* kind, const int32_t* primary_res,
               std::string& err);
    bool owns(int64_t index) const { return owned_[(size_t) index] != 0; }
    /// This helper's cache holds (layer, expert): begin() will take its rows unless the plan gave them away.
    bool holds(int64_t layer, int32_t expert) const {
        if (shm_) {
            const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            return layer >= 0 && expert >= 0 && expert < n_expert_ && i < shm_held_.size() && shm_held_[i] != 0;
        }
        return cache_.slot_of(layer, expert) >= 0;
    }
    bool optimized_decode() const { return remote_opt_ != nullptr; }
    bool finish(float* out, std::string& err);
    int64_t resident() const { return shm_ ? shm_resident_ : cache_.resident(); }
    int64_t computed() const { return computed_; }
    int64_t launched_layers() const { return launched_layers_; }
    double gib() const { return shm_ ? (double) shm_bytes_ / 1073741824.0 : cache_.gib(); }
    uint64_t returned_bytes() const { return returned_bytes_; }
    uint64_t full_row_bytes() const { return full_row_bytes_; }
    /// host time spent in begin() (staging + launches) and in finish() (waiting for this GPU), cumulative
    double ms_begin() const { return ms_begin_; }
    double ms_wait() const { return ms_wait_; }

    /// STRATA_PREFILL_HELPER_SOURCE (opt-in): copy up to `n` cached blobs into the host buffers `dst[i]`
    /// on this helper's own stream and wait.  `hit[i]` is set where this helper held (layer, expert); the
    /// bytes are the ones open() filled from the same source, so the prompt path gets identical bytes.
    /// Misses are left to the caller.  False with `err` on a CUDA failure; the hits copied so far are
    /// complete (the stream is drained), so the caller falls back for the rest.  Safe from several threads
    /// (one stream, one lock): the prompt path's stager is threaded.
    bool copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n,
                           uint8_t* hit, std::string& err);

    /// --remote-expert-shm NAME (lead side): the tier lives in another process (`strata --remote-expert-serve NAME`, any
    /// vendor's build), reached through the shm block of remote_shm.hpp.  The ranked pairs the primary does not hold and
    /// `claimed` does not name go to the helper, as many as its offered VRAM holds; begin() / finish() then hand the
    /// layer-window's rows over through the block instead of launching on a local device.  False with `err` when the
    /// helper cannot be reached or refuses the session.
    bool open_shm(const std::string& name, int slots, int64_t layers, int64_t experts,
                  const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                  std::vector<uint8_t>& claimed, std::string& err);
    bool shm() const { return shm_; }
    /// The helper is gone or does not answer (`why`): it holds nothing from here on, begin() claims no row and finish() waits for
    /// none, so the experts it had are misses the CPU pool computes from RAM.  The rows of the layer in flight are still owns()'s:
    /// the dispatch computes them itself.  Leaves a mark beside the block, which shm_lost() reads at the next start.
    void drop_shm(const std::string& why);
    bool shm_dropped() const { return shm_lost_; }
    double shm_wait_max_ms() const { return shm_wait_max_ms_; }   ///< the longest wait for one layer-window's rows
    /// At a start: the helper `name` was lost while a lead ran, and no new one has taken its place (`why` says which).
    static bool shm_lost(const std::string& name, std::string& why);
    const char* shm_device() const;
    double shm_load_s() const;
    /// The helper process: `strata --remote-expert-serve NAME --pack DIR --native GGUF [--device N]`.  Serves lead sessions
    /// one after another until killed; returns the process exit code.
    static int serve_shm_main(int argc, char** argv);

private:
    friend class RemoteExpertOpt;
    bool begin_shm_(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                    const int32_t* primary_res, std::string& err);
    bool finish_shm_(float* out, std::string& err);
    void close_shm_();
    // helper side
    bool serve_alloc_(int device, std::string& err);
    bool serve_load_(const std::vector<std::pair<int32_t, int32_t>>& pairs, ExpertSource& source, int64_t layers,
                     int64_t experts, std::string& err);
    bool serve_job_(void* hdr, uint32_t seq, std::string& err, cudaStream_t s, bool wait);
    bool pipe_setup_(void* hdr, int64_t layers, int64_t experts, std::string& err);
    bool pipe_slots_(int64_t layers, int64_t experts, std::string& err);
    std::pair<uint64_t, uint64_t> serve_pipe_(void* hdr, int lead, uint32_t session, std::string& err);
    bool shm_ = false;
    bool shm_lost_ = false;
    double shm_wait_max_ms_ = 0.0;
    std::string shm_name_;
    void* shm_base_ = nullptr;
    uint64_t shm_size_ = 0;
    int shm_helper_pid_ = 0;
    uint32_t shm_seq_ = 0;
    uint32_t shm_timeout_ms_ = 30000;
    int64_t shm_resident_ = 0;
    uint64_t shm_bytes_ = 0;
    std::vector<uint8_t> shm_held_;
    float* z_shm_x_ = nullptr;     ///< helper: the block's x as its GPU sees it
    float* z_shm_out_ = nullptr;   ///< helper: the block's result rows as its GPU sees it
    uint32_t* z_shm_done_ = nullptr; ///< helper: the block's done line as its GPU sees it
    bool serve_signal_ = false;      ///< helper: mapped group table + in-stream completion (STRATA_RSHM_SIGNAL)
    bool pipe_ = false;              ///< helper: jobs taken by queued kernels (STRATA_RSHM_PIPE)
    std::vector<int32_t> class_of_;  ///< helper, pipe: per layer its expert format class
    std::vector<strata::kernels::NativeExpertLayout> class_L_;
    int32_t* d_class_of_ = nullptr;
    unsigned long long* d_slot_ptr_ = nullptr;   ///< helper, pipe: per (layer, expert) its slot's device address, 0 = not here
    void* d_pmeta_ = nullptr;
    uint32_t* d_skip_ = nullptr;
    cudaStream_t stream2_ = nullptr;
    rshm::PipeView pv_{};
    double prof_us_[3] = {0, 0, 0}; ///< helper: per-session host time in the metadata copy, the launches, the kernel wait
    RemoteExpertOpt* remote_opt_ = nullptr;
    int device_ = -1;
    int64_t n_expert_ = 0;
    int32_t groups_ = 0;
    int64_t computed_ = 0;
    int64_t launched_layers_ = 0;
    uint64_t returned_bytes_ = 0;
    uint64_t full_row_bytes_ = 0;
    double ms_begin_ = 0, ms_wait_ = 0;
    ExpertCache cache_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t read_stream_ = nullptr;   ///< STRATA_PREFILL_HELPER_SOURCE: cache -> host copies
    std::mutex read_mu_;                   ///< one cache reader at a time (the stager is threaded)
    float* h_x_ = nullptr;
    float* h_out_ = nullptr;
    void* h_meta_ = nullptr;
    float* d_x_ = nullptr;
    float* z_x_ = nullptr;     ///< h_x_ as the helper GPU sees it (zero-copy: no input copy per layer)
    float* z_out_ = nullptr;   ///< h_out_ as the helper GPU sees it (zero-copy: no result copy)
    bool zero_copy_ = false;
    float* d_out_ = nullptr;
    uint8_t* d_q8_ = nullptr;
    float* d_scales_ = nullptr;
    float* d_xr_ = nullptr;                 // APR: the Hadamard-rotated expert input (CAP x H)
    const float* d_sx_ = nullptr;           // APR: device sign vectors (x: H, h: FF); nullptr = identity
    const float* d_sh_ = nullptr;
    void* d_scratch_ = nullptr;
    void* d_meta_ = nullptr;  ///< one contiguous upload of grouped indices, instead of five small copies
    int32_t* d_start_ = nullptr;
    int32_t* d_dst_ = nullptr;
    int32_t* d_tok_ = nullptr;
    int32_t* d_count_ = nullptr;
    unsigned long long* d_ptr_ = nullptr;
    std::vector<uint8_t> owned_;
    std::vector<uint8_t> layers_present_;
    std::vector<int32_t> group_of_, group_id_;
    std::vector<int32_t> start_, dst_, tok_, original_row_;
    std::vector<unsigned long long> ptr_;
};

/// STRATA_PREFILL_HELPER_SOURCE (opt-in): the prompt path's view of the expert tiers, where a blob a helper
/// GPU already holds in its VRAM cache is copied from that cache instead of being read from the files again.
/// Everything else is forwarded to `fallback` unchanged, so its batched unbuffered reads, its pinned RAM copy
/// and the prompt path's own decisions keep their meaning.  Nothing is cached here: every call asks the
/// helpers, so an entry an adaptive tier moves between requests is a miss (a file read), never a wrong blob.
///
/// The serve loop builds this only for a serial request path (no batch slots, no layer split), while the
/// helpers are idle: during a prompt read the helper GPUs compute nothing, so their caches can be read
/// without ordering the copies against their kernel streams.
class RemotePrefillSource final : public ExpertSource {
public:
    RemotePrefillSource(ExpertSource& fallback, const std::vector<RemoteExperts*>& helpers)
        : fallback_(fallback), helpers_(helpers) {}

    /// Whether any helper's VRAM cache holds (layer, expert) right now.
    bool from_helper(int64_t layer, int64_t expert) const {
        for (const RemoteExperts* h : helpers_) if (h->holds(layer, (int32_t) expert)) return true;
        return false;
    }
    /// Blobs / bytes this source has taken from the helpers so far (the per-request evidence line).
    uint64_t helper_blobs() const { return helper_blobs_.load(std::memory_order_relaxed); }
    uint64_t helper_bytes() const { return helper_bytes_.load(std::memory_order_relaxed); }

    const uint8_t* blob(int64_t layer, int64_t expert) override { return fallback_.blob(layer, expert); }
    const uint8_t* blob_stable(int64_t layer, int64_t expert) override {
        return fallback_.blob_stable(layer, expert);
    }
    int blob_parts(int64_t layer, int64_t expert, BlobPart* out) override {
        return from_helper(layer, expert) ? 0 : fallback_.blob_parts(layer, expert, out);
    }
    int64_t reads() const override { return fallback_.reads(); }
    bool pinned(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? false : fallback_.pinned(layer, expert);
    }
    void begin_layer(int64_t layer, const int32_t* ids, int64_t k) override {
        fallback_.begin_layer(layer, ids, k);
    }
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? nullptr : fallback_.device_alias(layer, expert);
    }
    void prefetch(int64_t layer, int64_t expert) override { fallback_.prefetch(layer, expert); }
    uint64_t release(int64_t layer, int64_t expert) override {
        return from_helper(layer, expert) ? 0 : fallback_.release(layer, expert);
    }
    bool pcie_layer(int64_t layer) const override { return fallback_.pcie_layer(layer); }
    /// True where a helper holds the blob: the prompt path's stager must then take the copy_blob(s) route,
    /// which is where the cache-to-host copy happens.  Everywhere else the fallback answers as it always did.
    bool transient(int64_t layer, int64_t expert) const override {
        return from_helper(layer, expert) ? true : fallback_.transient(layer, expert);
    }
    double cached_share(int64_t samples) const override { return fallback_.cached_share(samples); }
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    bool copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) override;
    void prefetch(int64_t layer, const int64_t* experts, int64_t n) override {
        fallback_.prefetch(layer, experts, n);
    }
    void warm(int64_t layer, const int64_t* experts, int64_t n) override {
        fallback_.warm(layer, experts, n);
    }
    bool warms() const override { return fallback_.warms(); }
    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const override {
        return fallback_.advise_pairs(pairs, n);
    }

private:
    void warn(const std::string& err);
    ExpertSource& fallback_;
    std::vector<RemoteExperts*> helpers_;
    std::atomic<uint64_t> helper_blobs_{0}, helper_bytes_{0};
    std::atomic<bool> warned_{false};
};
} // namespace strata::core
