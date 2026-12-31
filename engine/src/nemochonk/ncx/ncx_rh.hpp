// ncx_rh.hpp - cross-process (cross-vendor) expert helper for ncx.
//
// The lead runs the whole model; a helper process (any build: CUDA or HIP) holds the routed experts that the lead does not
// hold and computes their pairs. Transport and protocol: ncx_rh_shm.hpp. The lead side plugs in under PeerExperts (the
// engine's EP-2 call sites stay unchanged); the helper side is a separate entry point (rh_serve_main).
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"
#include "ncx_rh_shm.hpp"

namespace ncx {

class RhLead {
public:
    ~RhLead();
    // open the helper's block, check that it serves the same pack, wait until the helper is idle. tmax: the engine's own chunk, which the helper must take;
    // want_rows: the larger chunk a prompt may borrow (pp_begin), given up to what the helper takes (rows())
    bool open(const std::string& name, const Pack& pack, int tmax, int want_rows, std::string& err, bool& starting);
    int rows() const { return tmax_; }  // most rows of one forward
    uint64_t helper_free() const { return hdr_ ? hdr_->helper_free : 0; }
    const char* helper_dev() const { return hdr_ ? hdr_->helper_dev : ""; }
    // publish the owner mask (1 = helper) and start the session; blocks until the helper has loaded its experts
    bool start(const std::vector<uint8_t>& owner, float clamp, std::string& err);
    uint64_t helper_shard_bytes() const { return hdr_ ? hdr_->helper_shard_bytes : 0; }
    double helper_load_s() const { return hdr_ ? hdr_->helper_load_s : 0; }

    // per forward (host): tell the helper that a forward of T rows follows
    void begin_token(int T);
    // per MoE layer, on the engine stream
    void dispatch(int T, const int32_t* d_ids, const float* d_wts, const __nv_bfloat16* d_lat, cudaStream_t st);
    void finish(int T, const int32_t* d_ids, const float* d_wts, const float* d_y0, const uint8_t* d_own1, __nv_bfloat16* d_out,
                cudaStream_t st);

    // after the GPU finished a forward, before its result is used: ends the process when a wait of that forward was given up
    void check_result() { if (rh::hload(hdr_->dead) != rh::DEAD_NONE) fail(); }

private:
    void check_alive();
    [[noreturn]] void fail(const char* reason = nullptr);
    void watch();  // thread: notices the end of the helper process, also in the middle of a forward
    std::thread watch_;
    std::atomic<bool> watch_stop_{false};
    std::string name_;
    void* base_ = nullptr;
    uint64_t bytes_ = 0;
    rh::Hdr* hdr_ = nullptr;     // host view
    rh::Hdr* dhdr_ = nullptr;    // device view (mapped)
    uint8_t* dbase_ = nullptr;
    bool registered_ = false;
    int tmax_ = 0;
    uint32_t session_ = 0;
    unsigned long long tmo_ticks_ = 0;
    uint32_t* d_c0_ = nullptr;  // layer call counter (device, so graph replays advance it)
    float* d_ps_ = nullptr;     // helper partial sums copied in for T > 8 [tmax, 768]
    uint32_t ring_head_ = 0;
    int helper_pid_ = 0;
};

// helper process entry point: ncx --rhelper-serve NAME --model PACK [--rh-max-t N] [--rh-chunk N]
int rh_serve_main(const std::string& model, const std::string& name, int max_T, int chunk);

}  // namespace ncx
