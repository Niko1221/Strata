// include/strata/prefill/tp2_prefill_q4.hpp - Cleanroom 2-GPU Tensor-Parallel (TP=2) prompt prefill for q4_lite.
// Compiled and linked ONLY when STRATA_Q4_LITE is active on CUDA (zero impact on flash_next or other engines).
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"
#include "strata/core/tp2_comm.hpp"
#include "strata/core/weights.hpp"
#include "strata/prefill/prefill.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace strata::prefill {

class Tp2PrefillQ4 {
public:
    Tp2PrefillQ4();
    ~Tp2PrefillQ4();
    Tp2PrefillQ4(const Tp2PrefillQ4&) = delete;
    Tp2PrefillQ4& operator=(const Tp2PrefillQ4&) = delete;

    /// Initialize one TP=2 rank's prefill workspace on `device`.
    /// `g_local` is the sharded per-rank ModelGeometry (`make_tp2_geometry(full)`).
    /// `host_res` is this rank's residency table `[n_layers * n_expert]`, `peer_host_res` is the peer rank's table.
    /// `src_mutex` guards concurrent `ExpertSource::blob()` / `blob_parts()` calls when both ranks stream misses.
    bool init(int rank, int device, core::Tp2Comm* comm, const core::WeightTable& wt,
              const core::ModelGeometry& g_local, core::SessionState& ss,
              core::ExpertSource* src, std::mutex* src_mutex,
              const core::ExpertCache* cache, const int32_t* host_res, const int32_t* peer_host_res,
              int64_t max_chunk, void* stream, std::string& err);

    void release();

    int64_t chunk() const noexcept { return max_chunk_; }
    const PrefillStats& stats() const noexcept { return stats_; }

    /// Vision hook (same contract as Prefill::embd_rows): host rows [n_embd] indexed by absolute position.
    const float* const* embd_rows = nullptr;

    /// Called on Rank 0 after each chunk finishes with device `R_rows` [T, hc*n_embd] (stream synchronized).
    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk;

    /// DFlash-2 prompt tap hooks (Rank 0 only; identical contract to Prefill::set_taps / on_taps).
    void set_taps(const std::vector<int>& layers, int64_t first_pos, int64_t cap_rows, bool block_input = false);
    void clear_taps();
    bool reserve_taps(const std::vector<int>& layers, int64_t cap_rows, int64_t n_embd,
                      std::string& err, bool block_input = false);
    std::function<bool(const float* taps, int64_t rows, int64_t pos0, std::string& err)> on_taps;

    /// Optional cooperative cancel check before each chunk.
    std::function<bool()> should_stop;

    /// Run prompt prefill for positions `[pos0, pos0 + n)` concurrently across Rank 0 (this) and Rank 1 (`peer`).
    bool run(const int64_t* tokens, int64_t n, int64_t pos0,
             Tp2PrefillQ4* peer, core::Tp2Worker* worker, std::string& err);

private:
    bool run_chunk_rank(const int64_t* tokens, int64_t c0, int64_t T, int64_t p0, std::string& err);
    bool ensure_taps(std::string& err);

    struct Impl;
    std::unique_ptr<Impl> p_;
    int64_t max_chunk_ = 0;
    PrefillStats stats_{};

    std::vector<int> tap_layers_;
    int64_t tap_first_ = 0;
    int64_t tap_cap_ = 0;
    bool tap_block_ = false;
    float* tap_dev_ = nullptr;
    int64_t tap_dev_floats_ = 0;
};

}  // namespace strata::prefill
