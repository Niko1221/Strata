// src/core/peer_experts.cpp - see include/strata/core/peer_experts.hpp.
#include "strata/core/peer_experts.hpp"

#include "strata/core/device.hpp"   // primary_device() (STRATA_PRIMARY_DEVICE)
#include "strata/core/p2p_safe.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include "../comm/uniep.hpp"   // STRATA_UNIEP_MULTICAST (opt-in): the window rows with no slot on the peer stay home
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#if defined(__linux__)
#include <cctype>
#include <climits>
#include <unistd.h>
#endif

namespace strata::core {

static bool g_peer_portable = false;
void set_peer_portable(bool on) { g_peer_portable = on; }
bool peer_portable() { return g_peer_portable; }

namespace {

constexpr int64_t H = strata::kernels::cpu::H;
constexpr int64_t CAP = strata::kernels::kWindowMaxT * 10;   // entries per layer: a window's rows x top-10

struct Meta {                           // one block, uploaded with one copy per layer
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count[4];                   // [0] groups, [1] entries
    int32_t out_row[CAP];               // multi-GPU: compact row -> entry row in the host `out`
};

/// Switches the calling thread to `dev` and back.  The engine's own thread lives on device 0.
struct On {
    int prev = 0;
    explicit On(int dev) { cudaGetDevice(&prev); if (prev != dev) cudaSetDevice(dev); }
    ~On() { int cur = 0; cudaGetDevice(&cur); if (cur != prev) cudaSetDevice(prev); }
};

/// #2666: a host bridge can report peer access and enable it while a peer copy moves nothing. #7203/#7843:
/// a test running beside expert-fill traffic must not race its own memset/copy or use a timing limit.  All test
/// copies here are synchronous and ordered per device, and a failure never enables a half-working mapping.
bool p2p_copies_data(int a, int b, std::string& why) {
    constexpr size_t kN = 1 << 14;   // 64 KiB of floats each way
    std::vector<float> h(kN), back(kN);
    for (size_t i = 0; i < kN; ++i) {
        const uint32_t x = (uint32_t) (i * 2654435761u) ^ 0x9e3779b9u;
        h[i] = (float) (int32_t) (x ^ (x >> 16)) * 0.0001220703125f;
    }
    const int dev[2] = {a, b};
    float* d[2] = {nullptr, nullptr};
    bool alloc_ok = true;
    for (int k = 0; k < 2 && alloc_ok; ++k) {
        On on(dev[k]);
        if (cudaMalloc((void**) &d[k], kN * 4) != cudaSuccess) { cudaGetLastError(); alloc_ok = false; }
    }
    bool ok = alloc_ok;
    if (!alloc_ok) why = "a test buffer allocation failed";
    for (int from = 0; from < 2 && ok; ++from) {
        const int to = 1 - from;
        {
            On on(dev[from]);
            if (cudaMemcpy(d[from], h.data(), kN * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                why = "uploading the P2P test pattern failed";
                ok = false;
                break;
            }
        }
        {
            On on(dev[to]);
            // keep the zeroing ordered before the peer copy (the #7843 stream-race failure)
            if (cudaMemset(d[to], 0, kN * 4) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                why = "clearing the P2P test buffer failed";
                ok = false;
                break;
            }
        }
        // synchronous copy: no host-side timeout and no outstanding stream work to reorder it
        if (cudaMemcpyPeer(d[to], dev[to], d[from], dev[from], kN * 4) != cudaSuccess) {
            cudaGetLastError();
            why = "a test copy between the cards failed";
            ok = false;
            break;
        }
        {
            On on(dev[to]);
            if (cudaMemcpy(back.data(), d[to], kN * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaGetLastError();
                why = "reading back the P2P test pattern failed";
                ok = false;
            }
        }
        if (std::memcmp(back.data(), h.data(), kN * 4) != 0) {
            why = "a test copy between the cards arrived wrong";
            ok = false;
        }
    }
    for (int k = 0; k < 2; ++k)
        if (d[k] != nullptr) {
            On on(dev[k]);
            cudaFree(d[k]);
        }
    return ok;
}

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("peer experts: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

bool enable_p2p_pair(int a, int b, std::string& why) {
    why.clear();
    if (a == b) { why = "same CUDA device"; return false; }
    if (a < 0 || b < 0) { why = "invalid CUDA device"; return false; }
    int ab = 0, ba = 0;
    if (cudaDeviceCanAccessPeer(&ab, a, b) != cudaSuccess || cudaDeviceCanAccessPeer(&ba, b, a) != cudaSuccess) {
        cudaGetLastError();
        why = "cudaDeviceCanAccessPeer failed";
        return false;
    }
    if (!ab || !ba) { why = "the cards report no peer access"; return false; }
    int prev = 0;
    cudaGetDevice(&prev);
    const int dev[2] = {a, b};
    bool newly[2] = {false, false};
    bool ok = true;
    for (int k = 0; k < 2 && ok; ++k) {
        On on(dev[k]);
        const cudaError_t e = cudaDeviceEnablePeerAccess(dev[1 - k], 0);
        if (e == cudaSuccess) newly[k] = true;
        else if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else {
            cudaGetLastError();
            why = "cudaDeviceEnablePeerAccess on CUDA" + std::to_string(dev[k]) + " failed";
            ok = false;
        }
    }
    if (ok) ok = p2p_copies_data(a, b, why);
    if (!ok) {
        for (int k = 0; k < 2; ++k)
            if (newly[k]) {
                On on(dev[k]);
                cudaDeviceDisablePeerAccess(dev[1 - k]);
                cudaGetLastError();
            }
    }
    cudaGetLastError();
    int cur = 0;
    cudaGetDevice(&cur);
    if (cur != prev) cudaSetDevice(prev);
    return ok;
}

PeerExperts::~PeerExperts() { close(); }

void PeerExperts::close() {
    if (device_ < 0) return;
    if (rows_window > 0)   // STRATA_UNIEP_MULTICAST: what the compaction kept home (rows of 4 * n_embd bytes)
        std::fprintf(stderr, "strata peer: STRATA_UNIEP_MULTICAST sent %lld of %lld window rows (-%.1f%%, %.1f MiB kept off the link)\n",
                     (long long) rows_sent, (long long) rows_window, 100.0 * (1.0 - (double) rows_sent / (double) rows_window),
                     (double) (rows_window - rows_sent) * (double) H * 4.0 / 1048576.0);
    {
        On on(device_);
        if (stream_) cudaStreamSynchronize(stream_);
        if (refill_) cudaStreamSynchronize(refill_);
        cache_.close();
        if (d_x_) cudaFree(d_x_);
        if (d_out_) cudaFree(d_out_);
        if (d_meta_) cudaFree(d_meta_);
        if (d_q8_) cudaFree(d_q8_);
        if (d_scratch_) cudaFree(d_scratch_);
        if (h_x_) cudaFreeHost(h_x_);
        if (h_out_) cudaFreeHost(h_out_);
        if (h_meta_) cudaFreeHost(h_meta_);
        if (d_gate_vals_) cudaFree(d_gate_vals_);
        if (h_gate_) cudaFreeHost((void*) h_gate_);
        if (h_done_seq_) cudaFreeHost((void*) h_done_seq_);
        if (res_ev_) cudaEventDestroy(res_ev_);
        if (h_res_pin_) cudaFreeHost((void*) h_res_pin_);
        if (d_res_peer_) cudaFree(d_res_peer_);
        if (d_slot_off_peer_) cudaFree(d_slot_off_peer_);
        if (d_plans_) cudaFree(d_plans_);
        if (d_blocks_finished_arr_) cudaFree(d_blocks_finished_arr_);
        if (refill_ev_) cudaEventDestroy(refill_ev_);
        if (stream_) cudaStreamDestroy(stream_);
        if (refill_) cudaStreamDestroy(refill_);
    }
    d_x_ = d_out_ = h_x_ = h_out_ = nullptr;
    d_meta_ = h_meta_ = d_scratch_ = nullptr;
    d_q8_ = nullptr;
    d_sx_ = d_sh_ = nullptr;
    d_gate_vals_ = nullptr;
    h_gate_ = nullptr;
    h_done_seq_ = nullptr;
    res_ev_ = nullptr;
    h_res_pin_ = nullptr;
    res_ev_pending_ = false;
    d_done_seq_ = nullptr;
    d_blocks_finished_ = nullptr;
    d_res_peer_ = nullptr;
    d_slot_off_peer_ = nullptr;
    d_plans_ = nullptr;
    d_blocks_finished_arr_ = nullptr;
    for (int i = 0; i < 2; ++i) {
        d_seq_[i] = nullptr;
        d_target_flag_p_[i] = nullptr;
        d_m_x_[i] = nullptr;
        d_m_ids_[i] = nullptr;
        d_m_ymiss_[i] = nullptr;
    }
    h_target_flag_ = nullptr;
    d_target_flag_ = nullptr;
    signaled_target_flag_ = false;
    autonomous_ = false;
    seq_ = 0;
    stream_ = refill_ = nullptr;
    refill_ev_ = nullptr;
    device_ = -1;
}

bool PeerExperts::open(int device, const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                       ExpertSource& src, int64_t n_layers, int64_t n_expert, int reserve_mib, int64_t max_slots,
                       std::string& err) {
    close();
    int count = 0;
    if (!ck(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err)) return false;
    if (device < 0 || device >= count || device == primary_device()) {
        err = "peer experts: CUDA device " + std::to_string(device) + " is not a valid secondary GPU (" + std::to_string(count) +
              " devices, primary=" + std::to_string(primary_device()) + "; set CUDA_VISIBLE_DEVICES)";
        return false;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    src_ = &src;
    res_.assign((size_t) (n_layers * n_expert), kNotResident);
    {   // direct access both ways (NVLink or another P2P path): the prompt path copies activations and results over it
        p2p_ = true;
        if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && std::atoi(np) != 0)
            p2p_ = false;   // test knob: pretend the pair has no P2P
        // Unified PCIe P2P + Linux strict-IOMMU topology gate lives in strata/core/p2p_safe.hpp
        if (p2p_ && !p2p_topology_safe(primary_device(), device)) {
            std::fprintf(stderr, "strata: peer GPU %d: GPUs sit behind a PCIe host bridge (PHB/SYS, no shared PCIe switch or NVLink); "
                                 "using portable host-pinned staging instead of P2P (STRATA_PEER_NO_P2P=0 overrides)\n", device);
            p2p_ = false;
        }
        if (p2p_) {
            // ordered, race-free enable + one copy test each way (#2666, #7203/#7843); rolls back on failure
            std::string why;
            p2p_ = enable_p2p_pair(primary_device(), device, why);
            if (!p2p_)
                std::fprintf(stderr, "strata: peer GPU %d: %s: the prompt path takes the host route instead "
                                     "(STRATA_PEER_NO_P2P=1 does that by hand)\n", device, why.c_str());
        }
    }
    On on(device);
    device_ = device;
    // scratch first, so the slots take what is really left
    int64_t ff = strata::kernels::cpu::FF;
    if (lay.native)
        for (const auto& f : lay.fmt) ff = std::max<int64_t>(ff, f.n_ff);
    const size_t scratch = std::max<size_t>((size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, H, ff),
                                            strata::kernels::native_expert_scratch_bytes(CAP, ff));
    const bool alloc_ok =
        ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err) &&
        ck(cudaStreamCreateWithFlags(&refill_, cudaStreamNonBlocking), "refill stream", err) &&
        ck(cudaEventCreateWithFlags(&refill_ev_, cudaEventDisableTiming), "event", err) &&
        ck(cudaHostAlloc((void**) &h_x_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err) &&
        ck(cudaHostAlloc((void**) &h_out_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err) &&
        ck(cudaHostAlloc(&h_meta_, sizeof(Meta), cudaHostAllocPortable | cudaHostAllocMapped), "plan staging", err) &&
        ck(cudaMalloc((void**) &d_x_, (size_t) CAP * H * sizeof(float)), "input", err) &&
        ck(cudaMalloc((void**) &d_out_, (size_t) CAP * H * sizeof(float)), "result", err) &&
        ck(cudaMalloc(&d_meta_, sizeof(Meta)), "plan", err) &&
        ck(cudaMalloc((void**) &d_q8_, (size_t) CAP * (H / 32) * 36), "activations", err) &&
        ck(cudaMalloc(&d_scratch_, scratch), "scratch", err);
    if (!alloc_ok) { close(); return false; }
    if (strata::kernels::cpu::hadamard_spec().any()) {   // APR: this device's copies of the sign vectors
        d_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) H), (int) H);
        d_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) ff), (int) ff);
    }

    // the pairs the primary does not hold, in rank order, as many as fit
    size_t free_b = 0, total_b = 0;
    if (!ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) { close(); return false; }
    const uint64_t reserve = (uint64_t) std::max(reserve_mib, 128) << 20;
    const uint64_t budget = free_b > reserve ? free_b - reserve : 0;
    std::vector<std::pair<int32_t, int32_t>> pick;
    std::vector<int64_t> sizes;
    uint64_t used = 0;
    for (const auto& pr : ranked) {
        if (primary.slot_of(pr.first, pr.second) >= 0) continue;
#if defined(STRATA_HAVE_Q4S)
        const uint64_t b = lay.blob_bytes(pr.first, pr.second);
#else
        const uint64_t b = lay.blob_bytes(pr.first);
#endif
        const uint64_t b256 = lay.native ? (b + 255) / 256 * 256 : lay.max_blob;
        if (used + b256 > budget) break;
        if (max_slots > 0 && (int64_t) pick.size() >= max_slots) break;
        used += b256;
        pick.push_back(pr);
        sizes.push_back((int64_t) b);
    }
    if (pick.empty()) { err = "peer experts: no room or no expert left for the peer"; close(); return false; }
    const bool opened = lay.native ? cache_.open_sized(sizes, n_layers, n_expert, err)
                                   : cache_.open((int64_t) pick.size(), n_layers, n_expert, (int64_t) lay.max_blob, err);
    if (!opened) { err = "peer experts: " + err; close(); return false; }
    // open() zeroes the arena with cudaMemset on the legacy stream, which is not ordered against the non-blocking
    // refill stream: wait for it, or the zeroing can land on top of the fills
    if (!ck(cudaDeviceSynchronize(), "arena zeroing", err)) { close(); return false; }
    // mapped reads: advise the next kAhead pairs so their reads overlap
    constexpr size_t kAhead = 256;
    const bool advise = src.advise_pairs(pick.data(), (int64_t) std::min(kAhead, pick.size()));
    for (size_t i = 0; i < pick.size(); ++i) {
        const auto& pr = pick[i];
        if (advise && i + kAhead < pick.size()) (void) src.advise_pairs(&pick[i + kAhead], 1);
        const int32_t slot = cache_.admit(pr.first, pr.second);
        const uint8_t* b = src.blob(pr.first, pr.second);
#if defined(STRATA_HAVE_Q4S)
        if (slot < 0 || b == nullptr || !cache_.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first, pr.second))) {
#else
        if (slot < 0 || b == nullptr || !cache_.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first))) {
#endif
            err = "peer experts: fill failed: " + err;
            close();
            return false;
        }
        res_[(size_t) (pr.first * n_expert + pr.second)] = slot;
    }
    const auto& f0 = pick.front();
    if (!cache_.verify_slot(res_[(size_t) (f0.first * n_expert + f0.second)], src.blob(f0.first, f0.second), err,
#if defined(STRATA_HAVE_Q4S)
                            (int64_t) lay.blob_bytes(f0.first, f0.second))) {
#else
                            (int64_t) lay.blob_bytes(f0.first))) {
#endif
        err = "peer experts: " + err;
        close();
        return false;
    }
    resident_ = (int64_t) pick.size();
    static const bool auto_env = [] {
        const char* e = std::getenv("STRATA_PEER_AUTONOMOUS");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (auto_env && direct_mode()) {
        if (cudaMalloc((void**) &d_res_peer_, res_.size() * sizeof(int32_t)) == cudaSuccess) {
            cudaMemcpy(d_res_peer_, res_.data(), res_.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        }
        if (cache_.slot_offsets() != nullptr) {
            size_t n_slots = (size_t) cache_.slots();
            if (cudaMalloc((void**) &d_slot_off_peer_, (n_slots + 1) * sizeof(unsigned long long)) == cudaSuccess) {
                cudaMemcpy(d_slot_off_peer_, cache_.slot_offsets(), (n_slots + 1) * sizeof(unsigned long long), cudaMemcpyHostToDevice);
            }
        }
        cudaMalloc((void**) &d_plans_, 256 * sizeof(PeerPlanDevice));
        cudaMalloc((void**) &d_blocks_finished_arr_, 256 * sizeof(int));
        cudaMemset(d_blocks_finished_arr_, 0, 256 * sizeof(int));
        autonomous_ = (d_res_peer_ != nullptr && d_plans_ != nullptr && d_blocks_finished_arr_ != nullptr);
        if (autonomous_) {   // the table's later uploads (apply_pending, flip_pending) go from pinned memory and are ordered by an event
            autonomous_ = cudaHostAlloc((void**) &h_res_pin_, res_.size() * sizeof(int32_t), cudaHostAllocPortable) == cudaSuccess &&
                          cudaEventCreateWithFlags(&res_ev_, cudaEventDisableTiming) == cudaSuccess;
            if (!autonomous_) (void) cudaGetLastError();
        }
    } else {
        autonomous_ = false;
    }
    if (auto_env) {
        std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS requested: buffers %s (p2p=%d, direct=%d); the main card and the experts decide below\n",
                     autonomous_ ? "ready" : "not available", (int) p2p_, (int) direct_mode());
    }
    return true;
}

bool PeerExperts::direct_mode() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PEER_DIRECT"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}

void PeerExperts::set_target_flag(volatile uint32_t* h_flag) {
    h_target_flag_ = h_flag;
    d_target_flag_ = nullptr;
    if (h_flag != nullptr && device_ >= 0) {
        On on(device_);
        cudaError_t e = cudaHostGetDevicePointer((void**) &d_target_flag_, (void*) h_flag, 0);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "strata peer: cudaHostGetDevicePointer failed for target flag: %s\n",
                         cudaGetErrorString(e));
            (void) cudaGetLastError();
            d_target_flag_ = nullptr;
        } else {
            static const bool ds = [] { const char* e = std::getenv("STRATA_PEER_DIRECT_SIGNAL"); return e != nullptr && std::atoi(e) != 0; }();
            if (ds)   // (the mapped flag is bound whenever a peer exists; it is only signalled with STRATA_PEER_DIRECT_SIGNAL=1)
                std::fprintf(stderr, "strata peer: direct hardware flag handoff enabled (d_target_flag_=%p)\n", (void*) d_target_flag_);
        }
    }
}

bool PeerExperts::bind_verifier_buffers(int par, volatile uint32_t* h_seq, volatile uint32_t* h_flag,
                                       const float* h_x, const int32_t* h_ids, float* h_ymiss) {
    if (device_ < 0 || par < 0 || par >= 2) return false;
    On on(device_);
    bool ok = true;
    if (h_seq) ok &= (cudaHostGetDevicePointer((void**) &d_seq_[par], (void*) h_seq, 0) == cudaSuccess);
    if (h_flag) ok &= (cudaHostGetDevicePointer((void**) &d_target_flag_p_[par], (void*) h_flag, 0) == cudaSuccess);
    if (h_x) ok &= (cudaHostGetDevicePointer((void**) &d_m_x_[par], (void*) h_x, 0) == cudaSuccess);
    if (h_ids) ok &= (cudaHostGetDevicePointer((void**) &d_m_ids_[par], (void*) h_ids, 0) == cudaSuccess);
    if (h_ymiss) ok &= (cudaHostGetDevicePointer((void**) &d_m_ymiss_[par], (void*) h_ymiss, 0) == cudaSuccess);
    if (!ok) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata peer: bind_verifier_buffers failed for par=%d\n", par);
        return false;
    }
    if (par == 0 && d_target_flag_p_[0]) d_target_flag_ = d_target_flag_p_[0];
    return true;
}

bool PeerExperts::launch_window(int par, int64_t lb, int64_t le, int T, int k, uint32_t want_flag_start, int G) {
    if (device_ < 0 || par < 0 || par >= 2 || !autonomous_) return false;
    uint32_t* const d_seq = d_seq_[par];
    uint32_t* const d_flag = d_target_flag_p_[par];
    const float* const d_x_m = d_m_x_[par];
    const int32_t* const d_ids_m = d_m_ids_[par];
    float* const d_ymiss_m = d_m_ymiss_[par];
    if (!d_seq || !d_flag || !d_x_m || !d_ids_m || !d_ymiss_m || !d_plans_ || !d_res_peer_) return false;

    if (G < 1) G = 1;
    On on(device_);
    const cudaStream_t s = stream_;
    // the residency table follows the swaps' copies on refill_: this window's plan kernels read it only after the upload landed
    if (res_ev_pending_ && res_ev_ != nullptr) { cudaStreamWaitEvent(s, res_ev_, 0); res_ev_pending_ = false; }
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native) return false;

    // nothing is queued for a window the plan cannot hold: a refusal half way would leave the peer's wait kernels spinning
    if ((int64_t) (G == 2 ? (T + 1) / 2 : T) * k > kPeerPlanCap || (int64_t) (G == 2 ? (T + 1) / 2 : T) * k > CAP) return false;
    const int64_t total_steps = (le - lb) * G;
    for (int64_t step = 0; step < total_steps; ++step) {
        const int64_t l = lb + step / G;
        const int grp = (int) (step % G);
        const uint32_t want = want_flag_start + (uint32_t) step;
        const int tb = G == 2 ? (grp == 0 ? 0 : (T + 1) / 2) : 0;
        const int te = G == 2 ? (grp == 0 ? (T + 1) / 2 : T) : T;
        const int n = te - tb;
        const int n_entries = n * k;
        if (n_entries > CAP || n_entries > kPeerPlanCap) return false;   // (the plan's arrays hold kPeerPlanCap entries)

        const auto& f = lay.fmt[(size_t) l];

        strata::kernels::wait_flag_ge(d_seq, want, s);

        PeerPlanDevice* pl = d_plans_ + (step % 256);
        strata::kernels::peer_plan(
            d_ids_m + (size_t) tb * k, (int) n_entries, k,
            d_res_peer_ + (size_t) l * (size_t) n_expert_, (int) n_expert_,
            cache_.device_slot(0), d_slot_off_peer_, (long long) lay.blob_bytes(l),
            pl->ptr, pl->start, pl->count, pl->dst, pl->tok, pl->out_row, s
        );

        const float* cur_x = d_x_m + (size_t) tb * H;
        if (f.had_gu) {
            strata::kernels::hadamard_rows(cur_x, d_x_, n, H, f.had_block, d_sx_, s);
            strata::kernels::quantize_q8_1_rows(d_x_, n, H, d_q8_, s);
        } else {
            strata::kernels::quantize_q8_1_rows(cur_x, n, H, d_q8_, s);
        }

        auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        if (f.had_d) { L.had_block = f.had_block; L.d_signs = d_sh_; }
        strata::kernels::native_expert_grouped(
            L, pl->ptr, pl->start, pl->count, pl->dst, pl->tok,
            CAP, CAP, d_q8_, d_scratch_, d_out_, s
        );

        strata::kernels::scatter_rows_and_signal_fixed_f32(
            d_out_, d_ymiss_m + (size_t) tb * k * H, pl->out_row, pl->count + 1, (int) n_entries, H,
            d_blocks_finished_arr_ + (step % 256), s, d_flag, want
        );
    }
    (void) cudaStreamQuery(s);   // #2188: hand the window to the GPU now (WDDM batches a stream's work until a driver call)
    return true;
}

bool PeerExperts::launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                         const int32_t* kind, std::string& err, float* out, uint32_t want_flag) {
    if (autonomous_) {
        signaled_target_flag_ = true;
        launched_direct_ = true;
        return true;
    }
    const bool direct = direct_mode() && out != nullptr;
    struct Timer {
        double& acc;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
    } timer{ms_launch};
    launched_direct_ = false;
    signaled_target_flag_ = false;
    launched_rows_ = 0;
    row_of_.clear();
    const int64_t n = n_tok * k;
    if (n > CAP) { err = "peer experts: window too large"; return false; }
    Meta& m = *(Meta*) h_meta_;
    int groups = 0, rows = 0;
    // distinct experts in routing order; each one's entries become compact rows
    for (int64_t i = 0; i < n; ++i) {
        if (kind[i] != 2) continue;
        bool seen = false;
        for (int64_t j = 0; j < i; ++j)
            if (kind[j] == 2 && ids[j] == ids[i]) { seen = true; break; }
        if (seen) continue;
        const int32_t slot = res_[(size_t) (layer * n_expert_ + ids[i])];
        if (slot < 0) { err = "peer experts: an entry was planned for the peer but is not resident"; return false; }
        m.ptr[groups] = (unsigned long long) cache_.device_slot(slot);
        m.start[groups] = rows;
        for (int64_t j = i; j < n; ++j)
            if (kind[j] == 2 && ids[j] == ids[i]) {
                m.dst[rows] = rows;
                m.tok[rows] = (int32_t) (j / k);
                m.out_row[rows] = (int32_t) j;
                row_of_.push_back((int32_t) j);
                ++rows;
            }
        ++groups;
        ++experts_;
    }
    if (groups == 0) return true;
    m.start[groups] = rows;
    m.count[0] = groups;
    m.count[1] = rows;
    entries_ += rows;
    launched_rows_ = rows;
    // STRATA_UNIEP_MULTICAST=1 (opt-in, src/comm/uniep.hpp): each token already crosses once whatever number of its slots
    // the peer computes; with the switch only the rows with at least one such slot cross (gathered into the pinned staging,
    // the plan's token indices renumbered to the compact rows).  The peer computes every row it gets from the same values
    // with the same row-wise kernels, so its results are bit-identical; the rows it does not get were never read.
    static const bool uniep = strata::comm::uniep::multicast_on();
    int64_t n_x = n_tok;   // the rows that cross
    if (uniep) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr, "strata peer: STRATA_UNIEP_MULTICAST: only the window rows with a slot on the peer are sent\n");
        }
        n_x = strata::comm::uniep::compact_rows(kind, n_tok, k, 2, uniep_sent_, uniep_compact_);
        for (int r = 0; r < rows; ++r) m.tok[r] = uniep_compact_[(size_t) m.tok[r]];
        for (int64_t c = 0; c < n_x; ++c)
            std::memcpy(h_x_ + c * H, x + (int64_t) uniep_sent_[(size_t) c] * H, (size_t) H * sizeof(float));
        rows_sent += n_x;
        rows_window += n_tok;
    } else {
    // direct: x is the verifier's pinned (portable) doorbell row block - copied from where it is
    if (!direct) std::memcpy(h_x_, x, (size_t) (n_tok * H) * sizeof(float));
    }
    On on(device_);
    const cudaStream_t s = stream_;
    if (!ck(cudaMemcpyAsync(d_x_, (direct && !uniep) ? x : h_x_, (size_t) (n_x * H) * sizeof(float), cudaMemcpyHostToDevice, s), "input", err) ||
        !ck(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(Meta), cudaMemcpyHostToDevice, s), "plan", err))
        return false;
    Meta* dm = (Meta*) d_meta_;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native) {
        const auto& f = lay.fmt[(size_t) layer];
        // APR: Hadamard-folded gate/up take H (s * x); d_x_ is this device's private copy, rotated in place
        if (f.had_gu) strata::kernels::hadamard_rows(d_x_, d_x_, n_x, H, f.had_block, d_sx_, s);
        strata::kernels::quantize_q8_1_rows(d_x_, n_x, H, d_q8_, s);
        auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        if (f.had_d) { L.had_block = f.had_block; L.d_signs = d_sh_; }
        strata::kernels::native_expert_grouped(L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, groups, rows, d_q8_,
                                               d_scratch_, d_out_, s);
    } else {
        err = "peer experts: only native packs are supported";
        return false;
    }
    ++seq_;
    static const bool direct_signal_env = [] {
        const char* e = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        return e != nullptr && std::atoi(e) != 0;
    }();
    uint32_t* const flag_target = (direct && direct_signal_env && want_flag > 0) ? d_target_flag_ : nullptr;
    if (direct) {   // the rows straight into the host `out` (zero-copy, coalesced float4 writes)
        try {
            if (d_blocks_finished_ != nullptr) {
                strata::kernels::scatter_rows_and_signal_f32(d_out_, out, dm->out_row, rows, H, d_done_seq_, seq_,
                                                             d_blocks_finished_, s, flag_target, want_flag);
            } else {
                strata::kernels::scatter_rows_f32(d_out_, out, dm->out_row, rows, H, s);
                if (flag_target != nullptr) strata::kernels::signal_stream_done(flag_target, want_flag, s);
                if (d_done_seq_ != nullptr) strata::kernels::signal_stream_done(d_done_seq_, seq_, s);
            }
        } catch (const std::exception& e) { err = std::string("peer experts: scatter: ") + e.what(); return false; }
        launched_direct_ = true;
        if (flag_target != nullptr) {
            signaled_target_flag_ = true;
            // #2188: finish() does not touch the stream in this case, so hand its work to the GPU now (WDDM batches it)
            (void) cudaStreamQuery(s);
        }
        return true;
    }
    return ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * H * sizeof(float), cudaMemcpyDeviceToHost, s),
              "results", err);
}

bool PeerExperts::finish(float* out, std::string& err) {
    if (autonomous_) return true;
    if (launched_rows_ == 0) return true;
    ++launches;
    if (signaled_target_flag_) {
        signaled_target_flag_ = false;
        launched_rows_ = 0;
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    {
        On on(device_);
        // spin on the stream (a blocking sync would sleep the pool thread and wake it late)
        cudaError_t e;
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
        }
        if (!ck(e, "finish", err)) return false;
    }
    ms_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (launched_direct_) { launched_rows_ = 0; return true; }
    for (size_t r = 0; r < row_of_.size(); ++r)
        std::memcpy(out + (size_t) row_of_[r] * H, h_out_ + r * H, (size_t) H * sizeof(float));
    launched_rows_ = 0;
    return true;
}

bool PeerExperts::adapt(const float* usage, const int32_t* res0, int max_swaps, std::string& err) {
    if (!pending_.empty() || max_swaps <= 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    struct Swap { float gain; int32_t layer, in, out; };
    std::vector<Swap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < n_layers_; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage + l * n_expert_;
        const int32_t* r0 = res0 + l * n_expert_;
        const int32_t* r1 = res_.data() + l * n_expert_;
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
            if (r1[e] >= 0) vict.emplace_back(u[e], e);
            else if (r0[e] < 0 && u[e] >= 2.0f) cand.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    if (swaps.empty()) return true;
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
    const bool gated = gate_landed_ != nullptr;
    if (gated) {   // the copies go in layer order and each layer's landing raises the gate's counter
        std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.layer < b.layer; });
        gate_landed_->store(-1, std::memory_order_release);
        if (h_gate_ != nullptr) *h_gate_ = -1;
        gate_has_->assign((size_t) n_layers_, 0);
        *gate_last_ = -1;
    }
    On on(device_);
    int32_t issued_layer = -1;   // the layer whose copies are on the stream and not yet ticked
    auto tick = [&](int32_t layer) -> bool {
        if ((h_gate_ != nullptr
                 ? cudaMemcpyAsync((void*) h_gate_, d_gate_vals_ + layer, 4, cudaMemcpyDeviceToHost, refill_)
                 : cudaLaunchHostFunc(refill_, [](void* p) {
                auto* t = (Tick*) p;
                int32_t cur = t->counter->load(std::memory_order_relaxed);
                while (cur < t->layer && !t->counter->compare_exchange_weak(cur, t->layer, std::memory_order_release)) {}
            }, &ticks_[(size_t) layer])) == cudaSuccess)
            return true;
        (void) cudaGetLastError();
        cudaStreamSynchronize(refill_);   // no callback: wait here, the gate opens at once
        gate_landed_->store((int32_t) n_layers_, std::memory_order_release);
        return false;
    };
    for (const Swap& s : swaps) {
        const size_t in = (size_t) (s.layer * n_expert_ + s.in), out = (size_t) (s.layer * n_expert_ + s.out);
        const int32_t slot = res_[out];
#if defined(STRATA_HAVE_Q4S)
        if (lay.sk) {   // Qwen4 .strata (Q4S): a variable-size blob in pieces (header + mapped body), checked against the slot
            const uint64_t need_bytes = lay.blob_bytes(s.layer, s.in);
            if (slot < 0 || cache_.slot_capacity(slot) < (size_t) need_bytes) continue;
            BlobPart bp[4];
            const int np = src_->blob_parts(s.layer, s.in, bp);
            if (gated && issued_layer >= 0 && issued_layer != s.layer) tick(issued_layer);
            if (np > 0) {
                if (!cache_.fill_slot_parts(slot, bp, np, refill_, err)) return false;
            } else {
                const uint8_t* b = src_->blob(s.layer, s.in);
                if (b == nullptr) continue;
                if (!ck(cudaMemcpyAsync(cache_.device_slot(slot), b, (size_t) need_bytes, cudaMemcpyHostToDevice,
                                        refill_), "refill", err))
                    return false;
            }
        } else {
            const uint8_t* b = src_->blob(s.layer, s.in);
            if (slot < 0 || b == nullptr) continue;
            if (gated && issued_layer >= 0 && issued_layer != s.layer) tick(issued_layer);
            if (!ck(cudaMemcpyAsync(cache_.device_slot(slot), b, (size_t) lay.blob_bytes(s.layer), cudaMemcpyHostToDevice,
                                    refill_), "refill", err))
                return false;
        }
#else
        const uint8_t* b = src_->blob(s.layer, s.in);
        if (slot < 0 || b == nullptr) continue;
        if (gated && issued_layer >= 0 && issued_layer != s.layer) tick(issued_layer);
        if (!ck(cudaMemcpyAsync(cache_.device_slot(slot), b, (size_t) lay.blob_bytes(s.layer), cudaMemcpyHostToDevice,
                                refill_), "refill", err))
            return false;
#endif
        if (gated) {
            (*gate_has_)[(size_t) s.layer] = 1;
            *gate_last_ = std::max(*gate_last_, s.layer);
            issued_layer = s.layer;
        }
        res_[out] = kNotResident;              // evicted now: the CPU computes it meanwhile
        pending_.emplace_back((int32_t) in, slot);
        ++swaps_;
    }
    if (gated && issued_layer >= 0) tick(issued_layer);
    if (!ck(cudaEventRecord(refill_ev_, refill_), "refill event", err)) return false;
    // #2188: hand the copies and their landing signals to the GPU now (WDDM batches a stream's work until a driver
    // call flushes it, and the verify window only spins on the pinned int; Linux submits at once: a no-op)
    if (gated && h_gate_ != nullptr && issued_layer >= 0) (void) cudaStreamQuery(refill_);
    return true;
}

volatile int32_t* PeerExperts::set_overlap_gate(std::atomic<int32_t>* landed, std::vector<uint8_t>* has, int32_t* last,
                                                bool copy_signal) {
    gate_landed_ = landed;
    gate_has_ = has;
    gate_last_ = last;
    ticks_.resize((size_t) n_layers_);
    for (int64_t l = 0; l < n_layers_; ++l) ticks_[(size_t) l] = {landed, (int32_t) l};
    if (copy_signal && h_gate_ == nullptr) {
        On on(device_);
        std::vector<int32_t> iota((size_t) n_layers_);
        for (size_t i = 0; i < iota.size(); ++i) iota[i] = (int32_t) i;
        int32_t* vals = nullptr;
        void* hp = nullptr;
        if (cudaMalloc((void**) &vals, iota.size() * 4) == cudaSuccess &&
            cudaMemcpy(vals, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaHostAlloc(&hp, 64, cudaHostAllocPortable) == cudaSuccess) {
            *(volatile int32_t*) hp = -1;
            d_gate_vals_ = vals;
            h_gate_ = (volatile int32_t*) hp;
        } else {   // host functions then
            (void) cudaGetLastError();
            if (vals) cudaFree(vals);
        }
    }
    return h_gate_;
}

void PeerExperts::upload_device_table() {
    if (d_res_peer_ == nullptr || h_res_pin_ == nullptr || res_ev_ == nullptr) return;
    On on(device_);
    cudaEventSynchronize(res_ev_);   // the previous upload has read the pinned copy (an event never recorded returns at once)
    std::copy(res_.begin(), res_.end(), h_res_pin_);
    cudaMemcpyAsync(d_res_peer_, h_res_pin_, res_.size() * sizeof(int32_t), cudaMemcpyHostToDevice, refill_);
    cudaEventRecord(res_ev_, refill_);   // after the swaps' blob copies (queued earlier on refill_): a window that waits on it sees them landed
    res_ev_pending_ = true;
}

void PeerExperts::flip_pending() {
    for (const auto& [i, slot] : pending_) res_[(size_t) i] = slot;
    upload_device_table();   // (STRATA_ADAPT_OVERLAP: the host table flips now; the device table must follow, not wait for apply_pending)
}

void PeerExperts::apply_pending(bool wait) {
    if (pending_.empty()) return;
    {
        On on(device_);
        if (wait) cudaEventSynchronize(refill_ev_);
        else if (cudaEventQuery(refill_ev_) != cudaSuccess) return;
    }
    for (const auto& [i, slot] : pending_) res_[(size_t) i] = slot;
    upload_device_table();
    pending_.clear();
}

}  // namespace strata::core
