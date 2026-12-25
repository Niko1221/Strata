// src/core/peer_experts.cpp - see include/strata/core/peer_experts.hpp.
#include "strata/core/peer_experts.hpp"

#include "strata/core/device.hpp"   // primary_device() (STRATA_PRIMARY_DEVICE)
#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/p2p_safe.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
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

static bool nvlink_ptx_db_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_PEER_NVLINK_PTX");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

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

/// #2666: `cudaDeviceCanAccessPeer` said yes and `cudaDeviceEnablePeerAccess` succeeded, and on a pair of GPUs behind a host bridge
/// (2x RTX A4000, "PHB" in nvidia-smi topo) `cudaMemcpyPeerAsync` then returned success having moved nothing: the peer's input rows
/// were zeros and the rows it sent back never arrived, so the first prompt's MoE output was garbage and the logits NaN.  Without
/// peer access enabled the same copies are right (the driver stages them).  So the pair is asked once, with a small copy each way,
/// whether the direct path really carries data.  true = both ways exact (or nothing could be tested: the old trust is kept).
/// Unified PCIe P2P + Linux strict-IOMMU topology gate lives in strata/core/p2p_safe.hpp (`strata::core::p2p_topology_safe`).

bool p2p_copies_data(int device) {
    constexpr size_t kN = 1 << 14;   // floats
    std::vector<float> h(kN), back(kN);
    for (size_t i = 0; i < kN; ++i) h[i] = 1.0f + (float) ((i * 2654435761u) % 4093u);
    float* d[2] = {nullptr, nullptr};
    cudaStream_t st[2] = {nullptr, nullptr};
    const int dev[2] = {primary_device(), device};
    bool ok = true, tested = true;
    for (int k = 0; k < 2 && tested; ++k) {
        On on(dev[k]);
        if (cudaMalloc((void**) &d[k], kN * 4) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st[k], cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            tested = false;
        }
    }
    double copy_ms = 0.0;
    for (int dir = 0; dir < 2 && tested && ok; ++dir) {   // 0: primary -> peer, 1: peer -> primary
        const int from = dir == 0 ? 0 : 1, to = 1 - from;
        {
            On on(dev[from]);
            // Sync dev[from] after H2D so dev[to]'s non-blocking peer copy stream never reads stale bytes.
            if (cudaMemcpy(d[from], h.data(), kN * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) { tested = false; break; }
        }
        {
            On on(dev[to]);
            // the memset runs on this device's stream and the peer copy on another: without the wait it can land after
            // the copy (HIP, gfx1100 pair: every test copy into the peer read back as zeros) and fake a broken P2P path
            if (cudaMemset(d[to], 0, kN * 4) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                tested = false;
                break;
            }
            // Warm up once before timing so cold NVLink/driver wakeup jitter does not falsely trip the 2 ms PHB guard.
            if (cudaMemcpyPeerAsync(d[to], dev[to], d[from], dev[from], kN * 4, st[to]) != cudaSuccess ||
                cudaStreamSynchronize(st[to]) != cudaSuccess ||
                cudaMemset(d[to], 0, kN * 4) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) {
                tested = false;
                break;
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (cudaMemcpyPeerAsync(d[to], dev[to], d[from], dev[from], kN * 4, st[to]) != cudaSuccess ||
                cudaStreamSynchronize(st[to]) != cudaSuccess) { tested = false; break; }
            copy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (cudaMemcpy(back.data(), d[to], kN * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { tested = false; break; }
        }
        ok = std::memcmp(back.data(), h.data(), kN * 4) == 0;
        if (copy_ms > 5.0) break;
    }
    for (int k = 0; k < 2; ++k) {
        On on(dev[k]);
        if (st[k] != nullptr) cudaStreamDestroy(st[k]);
        if (d[k] != nullptr) cudaFree(d[k]);
    }
    if (!tested) { cudaGetLastError(); return false; }
    if (!ok) {
        std::fprintf(stderr, "strata: peer GPU %d: P2P test copy data mismatch (copy_ms=%.3f)\n", device, copy_ms);
        return false;
    }
    if (copy_ms > 2.0) {
        std::fprintf(stderr, "strata: peer GPU %d: P2P test copy data exact but slow (copy_ms=%.3f > 2.0 ms)\n", device, copy_ms);
        return false;
    }
    return true;
}

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("peer experts: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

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
        clear_graphs();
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
    free_tp_resources();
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
    tp_ready_ = false;
    tp_rec_active_ = false;
    tp_rec_steps_.clear();
    tp_arena_ = nullptr;
    tp_layers_.clear();
    tp_stream_ = nullptr;
    tp_rel_primary_ = tp_rel_peer_ = nullptr;
    tp_flag_[0] = tp_flag_[1] = tp_seq_[0] = tp_seq_[1] = nullptr;
    tp_xq_ = tp_xil_ = nullptr;
    tp_y0_ = tp_y1_ = nullptr;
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
        int a = 0, b = 0;
        cudaDeviceCanAccessPeer(&a, primary_device(), device);
        cudaDeviceCanAccessPeer(&b, device, primary_device());
        if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && std::atoi(np) != 0) a = 0;   // test knob: pretend the pair has no P2P
        p2p_ = a && b;
        if (p2p_ && !p2p_topology_safe(primary_device(), device)) {
            std::fprintf(stderr, "strata: peer GPU %d: GPUs sit behind a PCIe host bridge (PHB/SYS, no shared PCIe switch or NVLink); "
                                 "using portable host-pinned staging instead of P2P (STRATA_PEER_NO_P2P=0 overrides)\n", device);
            p2p_ = false;
        }
        if (p2p_) {
            On on0(primary_device());
            cudaError_t e0 = cudaDeviceEnablePeerAccess(device, 0);
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e0 = cudaSuccess; }
            On on1(device);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(primary_device(), 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e1 = cudaSuccess; }
            p2p_ = e0 == cudaSuccess && e1 == cudaSuccess;
            // recommend, never force: the direct path is used only if a test copy each way arrives exact (#2666)
            if (p2p_ && !p2p_copies_data(device)) {
                std::fprintf(stderr, "strata: peer GPU %d: peer access is enabled but a test copy between the two GPUs arrived wrong "
                                     "(a host bridge between them, no real P2P): the prompt path takes the host route instead "
                                     "(STRATA_PEER_NO_P2P=1 does that by hand)\n", device);
                { On q0(primary_device()); cudaDeviceDisablePeerAccess(device); cudaGetLastError(); }
                { On q1(device); cudaDeviceDisablePeerAccess(primary_device()); cudaGetLastError(); }
                p2p_ = false;
            }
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

bool PeerExperts::bind_verifier_p2p_buffers(int par, uint32_t* d_seq, uint32_t* d_flag,
                                            const float* d_x, const int32_t* d_ids, float* d_ymiss) {
    if (device_ < 0 || par < 0 || par >= 2 || !p2p_) return false;
    if (!d_seq || !d_flag || !d_x || !d_ids || !d_ymiss) return false;
    d_seq_[par] = d_seq;
    d_target_flag_p_[par] = d_flag;
    d_m_x_[par] = d_x;
    d_m_ids_[par] = d_ids;
    d_m_ymiss_[par] = d_ymiss;
    if (par == 0) d_target_flag_ = d_flag;
    return true;
}

bool PeerExperts::reset_seq_sync(int par) {
    if (device_ < 0 || par < 0 || par >= 2 || d_seq_[par] == nullptr || stream_ == nullptr) return false;
    On on(device_);
    const cudaError_t e0 = cudaMemsetAsync(d_seq_[par], 0, sizeof(uint32_t), stream_);
    const cudaError_t e1 = e0 == cudaSuccess ? cudaStreamSynchronize(stream_) : e0;
    if (e1 != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata peer: reset_seq_sync failed for par=%d: %s\n", par, cudaGetErrorString(e1));
        return false;
    }
    return true;
}

bool PeerExperts::init_dense_tp(const WeightTable& wt, const ModelGeometry& g, std::string& err) {
    (void) err;
    static const bool want = [] {
        const char* e = std::getenv("STRATA_PEER_TP");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!want || !p2p_ || device_ < 0 || device_ == primary_device() || tp_ready_) return true;
    static const bool nv_on = [] {
        const char* e = std::getenv("STRATA_PEER_NVLINK");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!autonomous_ || !nv_on) {
        std::fprintf(stderr, "strata peer: STRATA_PEER_TP=1 requires STRATA_PEER_AUTONOMOUS=1 and STRATA_PEER_NVLINK=1; skipping\n");
        return true;
    }
    if (g.n_layers <= 0 || g.n_embd <= 0) return true;

    const int64_t N = g.n_embd;
    const int64_t HK = g.ssm_k_heads, HV = g.ssm_v_heads, SS = g.ssm_state_size;
    const int64_t C = 2 * HK * SS + HV * SS;
    const int64_t ZV = HV * SS;
    const int64_t NH = g.n_head, NKV = g.n_head_kv, HD = g.head_dim;
    const int64_t NQ = NH * 2 * HD;
    const int64_t NK = NKV * HD;
    constexpr int kMaxT = (int) strata::kernels::kVerifyMaxT;
    const bool tp_out_on = [] {
        const char* e = std::getenv("STRATA_PEER_TP_OUT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    const bool tp_kv_on = [] {
        const char* e = std::getenv("STRATA_PEER_TP_KV");
        return e != nullptr && std::atoi(e) != 0;
    }();
    const int max_in = (int) std::max<int64_t>({N, tp_out_on ? ZV : 0, tp_out_on ? (NH * HD) : 0});
    const int max_y = (int) std::max<int64_t>({C, NQ, N});
    auto align256 = [](uint64_t b) { return (b + 255u) & ~255ull; };
    auto check_bytes = [](const WeightRef* w, int n_in, int rows) -> uint64_t {
        if (!w || !w->native_data || w->native_bytes == 0 || rows <= 0) return 0;
        if (!strata::kernels::native_mmvq_supported(w->native_type) || strata::kernels::native_q8_0_is_inplace(w->native_data)) return 0;
        return (uint64_t) strata::kernels::native_mmvq_weight_bytes(w->native_type, n_in, rows);
    };
    struct CopyItem { const void* src; uint64_t off, bytes; };
    std::vector<CopyItem> copies;
    std::vector<TpLayer> layers((size_t) g.n_layers);
    uint64_t total = 0;
    int n_slices = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const LayerView v(wt, l);
        TpLayer& tl = layers[(size_t) l];
        if (!is_qsa_layer(g, l)) {
            const WeightRef* wqkv = v.get("attn_qkv.weight");
            const WeightRef* wg = v.get("attn_gate.weight");
            const int c0 = (int) std::min<int64_t>(C - 256, (((C + ZV) * 53 / 100) & ~255));
            const uint64_t q0 = check_bytes(wqkv, (int) N, c0), q1 = check_bytes(wqkv, (int) N, (int) (C - c0));
            const uint64_t zb = check_bytes(wg, (int) N, (int) ZV);
            if (q0 > 0 && q1 > 0 && q0 + q1 == wqkv->native_bytes && zb > 0 && zb == wg->native_bytes) {
                copies.push_back({static_cast<const uint8_t*>(wqkv->native_data) + q0, total, q1});
                tl.gdn_qkv = {wqkv->native_type, (int) N, c0, (int) (C - c0), wqkv->native_data, (const void*) (uintptr_t) total};
                total += align256(q1);
                copies.push_back({wg->native_data, total, zb});
                tl.gdn_z = {wg->native_type, (int) N, 0, (int) ZV, nullptr, (const void*) (uintptr_t) total};
                total += align256(zb);
                n_slices += 2;
            }
            if (tp_out_on) {
                const WeightRef* wout = v.get("ssm_out.weight");
                const int o0_rows = (int) ((N / 2) & ~255);
                const uint64_t ob0 = check_bytes(wout, (int) ZV, o0_rows);
                const uint64_t ob1 = check_bytes(wout, (int) ZV, (int) (N - o0_rows));
                if (ob0 > 0 && ob1 > 0 && ob0 + ob1 == wout->native_bytes) {
                    copies.push_back({static_cast<const uint8_t*>(wout->native_data) + ob0, total, ob1});
                    tl.gdn_out = {wout->native_type, (int) ZV, o0_rows, (int) (N - o0_rows), wout->native_data, (const void*) (uintptr_t) total};
                    total += align256(ob1);
                    ++n_slices;
                }
            }
        } else {
            const WeightRef* wq = v.get("attn_q.weight");
            const WeightRef* wk = tp_kv_on ? v.get("attn_k.weight") : nullptr;
            const WeightRef* wv = tp_kv_on ? v.get("attn_v.weight") : nullptr;
            const uint64_t kb = tp_kv_on ? check_bytes(wk, (int) N, (int) NK) : 0;
            const uint64_t vb = tp_kv_on ? check_bytes(wv, (int) N, (int) NK) : 0;
            const bool kv_ok = tp_kv_on && kb > 0 && kb == wk->native_bytes && vb > 0 && vb == wv->native_bytes;
            const int q0_rows = kv_ok ? (int) (((NQ + 2 * NK) / 2) & ~255) : (int) ((NQ * 53 / 100) & ~255);
            const uint64_t qb0 = check_bytes(wq, (int) N, q0_rows), qb1 = check_bytes(wq, (int) N, (int) (NQ - q0_rows));
            if (qb0 > 0 && qb1 > 0 && qb0 + qb1 == wq->native_bytes) {
                copies.push_back({static_cast<const uint8_t*>(wq->native_data) + qb0, total, qb1});
                tl.qsa_q = {wq->native_type, (int) N, q0_rows, (int) (NQ - q0_rows), wq->native_data, (const void*) (uintptr_t) total};
                total += align256(qb1);
                ++n_slices;
                if (kv_ok) {
                    copies.push_back({wk->native_data, total, kb});
                    tl.qsa_k = {wk->native_type, (int) N, 0, (int) NK, nullptr, (const void*) (uintptr_t) total};
                    total += align256(kb);
                    copies.push_back({wv->native_data, total, vb});
                    tl.qsa_v = {wv->native_type, (int) N, 0, (int) NK, nullptr, (const void*) (uintptr_t) total};
                    total += align256(vb);
                    n_slices += 2;
                }
            }
            if (tp_out_on) {
                const WeightRef* wo = v.get("attn_output.weight");
                const int o0_rows = (int) ((N / 2) & ~255);
                const uint64_t ob0 = check_bytes(wo, (int) (NH * HD), o0_rows);
                const uint64_t ob1 = check_bytes(wo, (int) (NH * HD), (int) (N - o0_rows));
                if (ob0 > 0 && ob1 > 0 && ob0 + ob1 == wo->native_bytes) {
                    copies.push_back({static_cast<const uint8_t*>(wo->native_data) + ob0, total, ob1});
                    tl.qsa_o = {wo->native_type, (int) (NH * HD), o0_rows, (int) (N - o0_rows), wo->native_data, (const void*) (uintptr_t) total};
                    total += align256(ob1);
                    ++n_slices;
                }
            }
        }
    }
    if (n_slices == 0 || total == 0) {
        std::fprintf(stderr, "strata peer: STRATA_PEER_TP=1 skipped (no eligible native dense projections)\n");
        return true;
    }

    const int pdev = primary_device();
    bool ok = true;
    {
        On on0(pdev);
        ok = cudaStreamCreateWithFlags(&tp_rel_primary_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaMalloc((void**) &tp_flag_[0], 64) == cudaSuccess && cudaMemset(tp_flag_[0], 0, 64) == cudaSuccess &&
             cudaMalloc((void**) &tp_flag_[1], 64) == cudaSuccess && cudaMemset(tp_flag_[1], 0, 64) == cudaSuccess &&
             cudaMalloc((void**) &tp_y0_, (size_t) kMaxT * (size_t) max_y * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &tp_y1_, (size_t) kMaxT * (size_t) max_y * sizeof(float)) == cudaSuccess;
    }
    if (ok) {
        On on1(device_);
        ok = cudaStreamCreateWithFlags(&tp_stream_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&tp_rel_peer_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaMalloc((void**) &tp_seq_[0], 64) == cudaSuccess && cudaMemset(tp_seq_[0], 0, 64) == cudaSuccess &&
             cudaMalloc((void**) &tp_seq_[1], 64) == cudaSuccess && cudaMemset(tp_seq_[1], 0, 64) == cudaSuccess &&
             cudaMalloc(&tp_arena_, (size_t) total) == cudaSuccess &&
             cudaMalloc(&tp_xq_, strata::kernels::native_q8_1_bytes(max_in, kMaxT)) == cudaSuccess &&
             cudaMalloc(&tp_xil_, strata::kernels::native_q8_1_il_bytes(max_in, std::max(4, kMaxT))) == cudaSuccess;
        uint8_t* const base = static_cast<uint8_t*>(tp_arena_);
        for (const auto& c : copies) {
            if (!ok) break;
            ok = cudaMemcpyPeer(base + c.off, device_, c.src, pdev, (size_t) c.bytes) == cudaSuccess;
        }
        if (ok) {
            auto rebase = [&](TpSlice& s) { if (s.type >= 0) s.w1 = base + (uintptr_t) s.w1; };
            for (auto& tl : layers) {
                rebase(tl.gdn_qkv); rebase(tl.gdn_z); rebase(tl.gdn_out);
                rebase(tl.qsa_q); rebase(tl.qsa_k); rebase(tl.qsa_v); rebase(tl.qsa_o);
            }
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        free_tp_resources();
        std::fprintf(stderr, "strata peer: STRATA_PEER_TP=1 allocation failed; keeping dense projections on primary\n");
        return true;
    }
    tp_layers_ = std::move(layers);
    tp_ready_ = true;
    std::fprintf(stderr, "strata peer: STRATA_PEER_TP=1: mirrored %d dense TP slices (%.1f MiB) on peer GPU %d (doorbell graph)\n",
                 n_slices, (double) total / 1048576.0, device_);
    return true;
}

void PeerExperts::free_tp_resources() {
    if (device_ >= 0 && (tp_stream_ || tp_rel_peer_ || tp_arena_ || tp_xq_ || tp_xil_ || tp_seq_[0] || tp_seq_[1])) {
        On on1(device_);
        if (tp_rel_peer_) cudaStreamSynchronize(tp_rel_peer_);
        if (tp_stream_) cudaStreamSynchronize(tp_stream_);
        clear_tp_graphs();
        if (tp_arena_) cudaFree(tp_arena_);
        if (tp_xq_) cudaFree(tp_xq_);
        if (tp_xil_) cudaFree(tp_xil_);
        for (int p = 0; p < 2; ++p) if (tp_seq_[p]) cudaFree(tp_seq_[p]);
        if (tp_rel_peer_) cudaStreamDestroy(tp_rel_peer_);
        if (tp_stream_) cudaStreamDestroy(tp_stream_);
    }
    if (tp_y0_ || tp_y1_ || tp_flag_[0] || tp_flag_[1] || tp_rel_primary_) {
        On on0(primary_device());
        if (tp_rel_primary_) cudaStreamSynchronize(tp_rel_primary_);
        if (tp_y0_) cudaFree(tp_y0_);
        if (tp_y1_) cudaFree(tp_y1_);
        for (int p = 0; p < 2; ++p) if (tp_flag_[p]) cudaFree(tp_flag_[p]);
        if (tp_rel_primary_) cudaStreamDestroy(tp_rel_primary_);
    }
    tp_arena_ = tp_xq_ = tp_xil_ = nullptr;
    tp_y0_ = tp_y1_ = nullptr;
    tp_stream_ = tp_rel_primary_ = tp_rel_peer_ = nullptr;
    tp_flag_[0] = tp_flag_[1] = tp_seq_[0] = tp_seq_[1] = nullptr;
    tp_layers_.clear();
    tp_ready_ = tp_rec_active_ = false;
    tp_rec_steps_.clear();
}

void PeerExperts::clear_tp_graphs() {
    if (tp_graphs_.empty()) return;
    if (device_ >= 0) {
        On on1(device_);
        if (tp_stream_) cudaStreamSynchronize(tp_stream_);
        for (auto& g : tp_graphs_) if (g.exec != nullptr) cudaGraphExecDestroy(g.exec);
    }
    tp_graphs_.clear();
}

void PeerExperts::begin_tp_record(int par) {
    tp_rec_active_ = tp_ready_ && par >= 0 && par < 2;
    tp_rec_par_ = par;
    tp_rec_seq_ = 0;
    tp_rec_steps_.clear();
}

bool PeerExperts::end_tp_record(int par, int sel_long, int ar_off, int T, bool ok) {
    const bool was_active = tp_rec_active_;
    tp_rec_active_ = false;
    if (!was_active || !ok || par < 0 || par >= 2) { tp_rec_steps_.clear(); return true; }
    if (tp_rec_steps_.empty()) {
        for (size_t i = 0; i < tp_graphs_.size();) {
            if (tp_graphs_[i].par == par && tp_graphs_[i].sel_long == sel_long &&
                tp_graphs_[i].ar_off == ar_off && tp_graphs_[i].T == T) {
                if (tp_graphs_[i].exec != nullptr) {
                    On on1(device_);
                    cudaGraphExecDestroy(tp_graphs_[i].exec);
                }
                tp_graphs_.erase(tp_graphs_.begin() + (ptrdiff_t) i);
            } else {
                ++i;
            }
        }
        return true;
    }
    On on1(device_);
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t ce = cudaStreamBeginCapture(tp_stream_, cudaStreamCaptureModeThreadLocal);
    if (ce == cudaSuccess) {
        auto mm_peer = [&](const TpSlice& s, bool il, float* dst, int n) {
            if (il) strata::kernels::native_mmvq_il(s.type, s.w1, tp_xq_, tp_xil_, dst, s.n_in, s.rows1, n, tp_stream_);
            else strata::kernels::native_mmvq(s.type, s.w1, tp_xq_, dst, s.n_in, s.rows1, n, tp_stream_);
        };
        for (const TpStep& st : tp_rec_steps_) {
            const TpLayer& tl = tp_layers_[(size_t) st.layer];
            if (nvlink_ptx_db_on()) strata::kernels::wait_flag_ge_ptx(tp_seq_[par], st.seq, tp_stream_);
            else strata::kernels::wait_flag_ge(tp_seq_[par], st.seq, tp_stream_);
            if (st.kind == 0) {
                mm_peer(tl.gdn_qkv, st.use_il1, st.dst1, st.n);
                mm_peer(tl.gdn_z, st.use_il2, st.dst2, st.n);
            } else if (st.kind == 1) {
                mm_peer(tl.qsa_q, st.use_il1, st.dst1, st.n);
            } else if (st.kind == 2) {
                mm_peer(tl.gdn_out, st.use_il1, st.dst1, st.n);
            } else if (st.kind == 3) {
                mm_peer(tl.qsa_o, st.use_il1, st.dst1, st.n);
            } else if (st.kind == 4) {
                mm_peer(tl.qsa_q, st.use_il1, st.dst1, st.n);
                mm_peer(tl.qsa_k, st.use_il2, st.dst2, st.n);
                mm_peer(tl.qsa_v, st.use_il3, st.dst3, st.n);
            }
            if (nvlink_ptx_db_on()) strata::kernels::signal_stream_done_ptx(tp_flag_[par], st.seq, tp_stream_);
            else strata::kernels::signal_stream_done(tp_flag_[par], st.seq, tp_stream_);
        }
        const cudaError_t ee = cudaStreamEndCapture(tp_stream_, &gr);
        ce = (ee == cudaSuccess && gr != nullptr) ? cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0) : ee;
    }
    if (gr != nullptr) cudaGraphDestroy(gr);
    const size_t nsteps = tp_rec_steps_.size();
    tp_rec_steps_.clear();
    if (ce != cudaSuccess || exec == nullptr) {
        (void) cudaGetLastError();
        if (exec != nullptr) cudaGraphExecDestroy(exec);
        std::fprintf(stderr, "strata peer: TP graph capture failed for par=%d T=%d (%s)\n", par, T, cudaGetErrorString(ce));
        return false;
    }
    for (auto& g : tp_graphs_) {
        if (g.par == par && g.sel_long == sel_long && g.ar_off == ar_off && g.T == T) {
            if (g.exec != nullptr) cudaGraphExecDestroy(g.exec);
            g.exec = exec;
            return true;
        }
    }
    tp_graphs_.push_back({par, sel_long, ar_off, T, exec});
    static bool logged_once = false;
    if (!logged_once) {
        logged_once = true;
        std::fprintf(stderr, "strata peer: captured peer TP CUDA graph (par=%d T=%d steps=%zu)\n", par, T, nsteps);
    }
    return true;
}

bool PeerExperts::reset_tp_doorbells(int par) {
    if (!tp_ready_ || par < 0 || par >= 2) return true;
    {
        On on0(primary_device());
        const cudaError_t e0 = cudaMemsetAsync(tp_flag_[par], 0, sizeof(uint32_t), tp_rel_primary_);
        if ((e0 == cudaSuccess ? cudaStreamSynchronize(tp_rel_primary_) : e0) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    }
    {
        On on1(device_);
        const cudaError_t e0 = cudaMemsetAsync(tp_seq_[par], 0, sizeof(uint32_t), tp_stream_);
        if ((e0 == cudaSuccess ? cudaStreamSynchronize(tp_stream_) : e0) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    }
    return true;
}

void PeerExperts::release_tp_waits(int par) {
    if (!tp_ready_ || par < 0 || par >= 2) return;
    if (tp_flag_[par] && tp_rel_primary_) {
        On on0(primary_device());
        static const uint32_t kMaxFlag = UINT32_MAX;
        cudaMemcpyAsync(tp_flag_[par], &kMaxFlag, sizeof(uint32_t), cudaMemcpyHostToDevice, tp_rel_primary_);
        (void) cudaStreamQuery(tp_rel_primary_);
    }
    if (tp_seq_[par] && tp_rel_peer_) {
        On on1(device_);
        static const uint32_t kMaxSeq = 0x40000000u;
        cudaMemcpyAsync(tp_seq_[par], &kMaxSeq, sizeof(uint32_t), cudaMemcpyHostToDevice, tp_rel_peer_);
        (void) cudaStreamQuery(tp_rel_peer_);
    }
}

bool PeerExperts::wait_release_drained(int timeout_ms) {
    if (device_ < 0) return true;
    On on1(device_);
    const auto t0 = std::chrono::steady_clock::now();
    for (cudaStream_t s : {stream_, tp_stream_}) {
        if (s == nullptr) continue;
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
            if (ms > timeout_ms) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return true;
}

bool PeerExperts::has_tp_graph(int par, int sel_long, int ar_off, int T) const {
    if (!tp_ready_ || par < 0 || par >= 2) return false;
    for (const auto& g : tp_graphs_) {
        if (g.par == par && g.sel_long == sel_long && g.ar_off == ar_off && g.T == T && g.exec != nullptr)
            return true;
    }
    return false;
}

bool PeerExperts::launch_tp_window(int par, int sel_long, int ar_off, int T) {
    if (!tp_ready_ || par < 0 || par >= 2) return false;
    for (const auto& g : tp_graphs_) {
        if (g.par == par && g.sel_long == sel_long && g.ar_off == ar_off && g.T == T && g.exec != nullptr) {
            On on1(device_);
            const cudaError_t le = cudaGraphLaunch(g.exec, tp_stream_);
            if (le == cudaSuccess) { (void) cudaStreamQuery(tp_stream_); return true; }
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata peer: TP graph launch failed (%s)\n", cudaGetErrorString(le));
            return false;
        }
    }
    std::fprintf(stderr, "strata peer: TP graph missing for par=%d sel_long=%d ar_off=%d T=%d\n", par, sel_long, ar_off, T);
    return false;
}

bool PeerExperts::can_tp_gdn_qkvz(int64_t layer) const {
    return tp_ready_ && layer >= 0 && (size_t) layer < tp_layers_.size() &&
           tp_layers_[(size_t) layer].gdn_qkv.type >= 0 && tp_layers_[(size_t) layer].gdn_z.type >= 0;
}

bool PeerExperts::can_tp_gdn_out(int64_t layer) const {
    return tp_ready_ && layer >= 0 && (size_t) layer < tp_layers_.size() &&
           tp_layers_[(size_t) layer].gdn_out.type >= 0;
}

bool PeerExperts::can_tp_qsa_q(int64_t layer) const {
    return tp_ready_ && layer >= 0 && (size_t) layer < tp_layers_.size() &&
           tp_layers_[(size_t) layer].qsa_q.type >= 0;
}

bool PeerExperts::can_tp_qsa_kv(int64_t layer) const {
    return tp_ready_ && layer >= 0 && (size_t) layer < tp_layers_.size() &&
           tp_layers_[(size_t) layer].qsa_q.type >= 0 &&
           tp_layers_[(size_t) layer].qsa_k.type >= 0 &&
           tp_layers_[(size_t) layer].qsa_v.type >= 0;
}

bool PeerExperts::can_tp_qsa_o(int64_t layer) const {
    return tp_ready_ && layer >= 0 && (size_t) layer < tp_layers_.size() &&
           tp_layers_[(size_t) layer].qsa_o.type >= 0;
}

void PeerExperts::run_tp_gdn_qkvz(int64_t layer, const void* xq0, void* xil0, bool& il_ready, bool use_il,
                                    float* qkv_dev0, float* z_dev0, int n, void* stream0) {
    const TpLayer& tl = tp_layers_[(size_t) layer];
    const TpSlice& sq = tl.gdn_qkv;
    const TpSlice& sz = tl.gdn_z;
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const bool il_q0 = use_il && strata::kernels::native_mmvq_il_supported(sq.type, n, sq.rows0);
    const bool il_q1 = use_il && strata::kernels::native_mmvq_il_supported(sq.type, n, sq.rows1);
    const bool il_z = use_il && strata::kernels::native_mmvq_il_supported(sz.type, n, sz.rows1);
    if ((il_q0 || il_q1 || il_z) && !il_ready && n >= 2) {
        strata::kernels::native_q8_1_interleave(xq0, xil0, sq.n_in, n, cs0);
        il_ready = true;
    }
    const size_t xq_bytes = strata::kernels::native_q8_1_bytes(sq.n_in, n);
    const size_t xil_bytes = ((il_q1 || il_z) && n >= 2) ? strata::kernels::native_q8_1_il_bytes(sq.n_in, n) : 0;
    const uint32_t seq = ++tp_rec_seq_;
    float* const q1_dst = (n == 1) ? (qkv_dev0 + sq.rows0) : tp_y1_;
    if (nvlink_ptx_db_on()) strata::kernels::push_q8_and_signal_ptx(xq0, tp_xq_, xq_bytes, xil0, tp_xil_, xil_bytes, tp_seq_[tp_rec_par_], seq, cs0);
    else strata::kernels::push_q8_and_signal(xq0, tp_xq_, xq_bytes, xil0, tp_xil_, xil_bytes, tp_seq_[tp_rec_par_], seq, cs0);
    tp_rec_steps_.push_back({seq, n, 0, layer, il_q1, il_z, false, q1_dst, z_dev0, nullptr});
    float* const q0_dst = (n == 1) ? qkv_dev0 : tp_y0_;
    if (il_q0) strata::kernels::native_mmvq_il(sq.type, sq.w0, xq0, xil0, q0_dst, sq.n_in, sq.rows0, n, cs0);
    else strata::kernels::native_mmvq(sq.type, sq.w0, xq0, q0_dst, sq.n_in, sq.rows0, n, cs0);
    if (nvlink_ptx_db_on()) strata::kernels::wait_flag_ge_ptx(tp_flag_[tp_rec_par_], seq, cs0);
    else strata::kernels::wait_flag_ge(tp_flag_[tp_rec_par_], seq, cs0);
    if (n > 1) strata::kernels::concat_halves_f32(qkv_dev0, tp_y0_, tp_y1_, n, sq.rows0, sq.rows1, cs0);
}

void PeerExperts::run_tp_gdn_out(int64_t layer, const void* xq0, void* xil0, bool& il_ready, bool use_il,
                                 float* out_dev0, int n, void* stream0) {
    const TpSlice& s = tp_layers_[(size_t) layer].gdn_out;
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const bool il0 = use_il && strata::kernels::native_mmvq_il_supported(s.type, n, s.rows0);
    const bool il1 = use_il && strata::kernels::native_mmvq_il_supported(s.type, n, s.rows1);
    if ((il0 || il1) && !il_ready && n >= 2) {
        strata::kernels::native_q8_1_interleave(xq0, xil0, s.n_in, n, cs0);
        il_ready = true;
    }
    const size_t xq_bytes = strata::kernels::native_q8_1_bytes(s.n_in, n);
    const size_t xil_bytes = (il1 && n >= 2) ? strata::kernels::native_q8_1_il_bytes(s.n_in, n) : 0;
    const uint32_t seq = ++tp_rec_seq_;
    float* const p1_dst = (n == 1) ? (out_dev0 + s.rows0) : tp_y1_;
    if (nvlink_ptx_db_on()) strata::kernels::push_q8_and_signal_ptx(xq0, tp_xq_, xq_bytes, xil0, tp_xil_, xil_bytes, tp_seq_[tp_rec_par_], seq, cs0);
    else strata::kernels::push_q8_and_signal(xq0, tp_xq_, xq_bytes, xil0, tp_xil_, xil_bytes, tp_seq_[tp_rec_par_], seq, cs0);
    tp_rec_steps_.push_back({seq, n, 2, layer, il1, false, false, p1_dst, nullptr, nullptr});
    float* const p0_dst = (n == 1) ? out_dev0 : tp_y0_;
    if (il0) strata::kernels::native_mmvq_il(s.type, s.w0, xq0, xil0, p0_dst, s.n_in, s.rows0, n, cs0);
    else strata::kernels::native_mmvq(s.type, s.w0, xq0, p0_dst, s.n_in, s.rows0, n, cs0);
    if (nvlink_ptx_db_on()) strata::kernels::wait_flag_ge_ptx(tp_flag_[tp_rec_par_], seq, cs0);
    else strata::kernels::wait_flag_ge(tp_flag_[tp_rec_par_], seq, cs0);
    if (n > 1) strata::kernels::concat_halves_f32(out_dev0, tp_y0_, tp_y1_, n, s.rows0, s.rows1, cs0);
}

void PeerExperts::run_tp_qsa_q(int64_t layer, const void* xq0, void* xil0, bool& il_ready, bool use_il,
                               float* out_dev0, int n, void* stream0) {
    const TpSlice& s = tp_layers_[(size_t) layer].qsa_q;
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const bool il0 = use_il && strata::kernels::native_mmvq_il_supported(s.type, n, s.rows0);
    const bool il1 = use_il && strata::kernels::native_mmvq_il_supported(s.type, n, s.rows1);
    if ((il0 || il1) && !il_ready && n >= 2) {
        strata::kernels::native_q8_1_interleave(xq0, xil0, s.n_in, n, cs0);
        il_ready = true;
    }
    const size_t xq_bytes = strata::kernels::native_q8_1_bytes(s.n_in, n);
    const size_t xil_bytes = (il1 && n >= 2) ? strata::kernels::native_q8_1_il_bytes(s.n_in, n) : 0;
    const uint32_t seq = ++tp_rec_seq_;
    float* const p1_dst = (n == 1) ? (out_dev0 + s.rows0) : tp_y1_;
    if (nvlink_ptx_db_on()) strata::kernels::push_q8_and_signal_ptx(xq0, tp_xq_, xq_bytes, xil0, tp_xil_, xil_bytes, tp_seq_[tp_rec_par_], seq, cs0);
    else strata::kernels::push_q8_and_signal(xq0, tp_xq_, xq_bytes, xil0, tp_xil_, xil_bytes, tp_seq_[tp_rec_par_], seq, cs0);
    tp_rec_steps_.push_back({seq, n, 1, layer, il1, false, false, p1_dst, nullptr, nullptr});
    float* const p0_dst = (n == 1) ? out_dev0 : tp_y0_;
    if (il0) strata::kernels::native_mmvq_il(s.type, s.w0, xq0, xil0, p0_dst, s.n_in, s.rows0, n, cs0);
    else strata::kernels::native_mmvq(s.type, s.w0, xq0, p0_dst, s.n_in, s.rows0, n, cs0);
    if (nvlink_ptx_db_on()) strata::kernels::wait_flag_ge_ptx(tp_flag_[tp_rec_par_], seq, cs0);
    else strata::kernels::wait_flag_ge(tp_flag_[tp_rec_par_], seq, cs0);
    if (n > 1) strata::kernels::concat_halves_f32(out_dev0, tp_y0_, tp_y1_, n, s.rows0, s.rows1, cs0);
}

void PeerExperts::run_tp_qsa_qkv(int64_t layer, const void* xq0, void* xil0, bool& il_ready, bool use_il,
                                 float* q_dev0, float* k_dev0, float* v_dev0, int n, void* stream0) {
    const TpLayer& tl = tp_layers_[(size_t) layer];
    const TpSlice& sq = tl.qsa_q;
    const TpSlice& sk = tl.qsa_k;
    const TpSlice& sv = tl.qsa_v;
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const bool il_q0 = use_il && strata::kernels::native_mmvq_il_supported(sq.type, n, sq.rows0);
    const bool il_q1 = use_il && strata::kernels::native_mmvq_il_supported(sq.type, n, sq.rows1);
    const bool il_k = use_il && strata::kernels::native_mmvq_il_supported(sk.type, n, sk.rows1);
    const bool il_v = use_il && strata::kernels::native_mmvq_il_supported(sv.type, n, sv.rows1);
    if ((il_q0 || il_q1 || il_k || il_v) && !il_ready && n >= 2) {
        strata::kernels::native_q8_1_interleave(xq0, xil0, sq.n_in, n, cs0);
        il_ready = true;
    }
    const size_t xq_bytes = strata::kernels::native_q8_1_bytes(sq.n_in, n);
    const size_t xil_bytes = ((il_q1 || il_k || il_v) && n >= 2) ? strata::kernels::native_q8_1_il_bytes(sq.n_in, n) : 0;
    const uint32_t seq = ++tp_rec_seq_;
    float* const q1_dst = (n == 1) ? (q_dev0 + sq.rows0) : tp_y1_;
    if (nvlink_ptx_db_on()) strata::kernels::push_q8_and_signal_ptx(xq0, tp_xq_, xq_bytes, xil0, tp_xil_, xil_bytes, tp_seq_[tp_rec_par_], seq, cs0);
    else strata::kernels::push_q8_and_signal(xq0, tp_xq_, xq_bytes, xil0, tp_xil_, xil_bytes, tp_seq_[tp_rec_par_], seq, cs0);
    tp_rec_steps_.push_back({seq, n, 4, layer, il_q1, il_k, il_v, q1_dst, k_dev0, v_dev0});
    float* const q0_dst = (n == 1) ? q_dev0 : tp_y0_;
    if (il_q0) strata::kernels::native_mmvq_il(sq.type, sq.w0, xq0, xil0, q0_dst, sq.n_in, sq.rows0, n, cs0);
    else strata::kernels::native_mmvq(sq.type, sq.w0, xq0, q0_dst, sq.n_in, sq.rows0, n, cs0);
    if (nvlink_ptx_db_on()) strata::kernels::wait_flag_ge_ptx(tp_flag_[tp_rec_par_], seq, cs0);
    else strata::kernels::wait_flag_ge(tp_flag_[tp_rec_par_], seq, cs0);
    if (n > 1) strata::kernels::concat_halves_f32(q_dev0, tp_y0_, tp_y1_, n, sq.rows0, sq.rows1, cs0);
}

void PeerExperts::run_tp_qsa_o(int64_t layer, const void* xq0, void* xil0, bool& il_ready, bool use_il,
                               float* out_dev0, int n, void* stream0) {
    const TpSlice& s = tp_layers_[(size_t) layer].qsa_o;
    auto cs0 = static_cast<cudaStream_t>(stream0);
    const bool il0 = use_il && strata::kernels::native_mmvq_il_supported(s.type, n, s.rows0);
    const bool il1 = use_il && strata::kernels::native_mmvq_il_supported(s.type, n, s.rows1);
    if ((il0 || il1) && !il_ready && n >= 2) {
        strata::kernels::native_q8_1_interleave(xq0, xil0, s.n_in, n, cs0);
        il_ready = true;
    }
    const size_t xq_bytes = strata::kernels::native_q8_1_bytes(s.n_in, n);
    const size_t xil_bytes = (il1 && n >= 2) ? strata::kernels::native_q8_1_il_bytes(s.n_in, n) : 0;
    const uint32_t seq = ++tp_rec_seq_;
    float* const p1_dst = (n == 1) ? (out_dev0 + s.rows0) : tp_y1_;
    if (nvlink_ptx_db_on()) strata::kernels::push_q8_and_signal_ptx(xq0, tp_xq_, xq_bytes, xil0, tp_xil_, xil_bytes, tp_seq_[tp_rec_par_], seq, cs0);
    else strata::kernels::push_q8_and_signal(xq0, tp_xq_, xq_bytes, xil0, tp_xil_, xil_bytes, tp_seq_[tp_rec_par_], seq, cs0);
    tp_rec_steps_.push_back({seq, n, 3, layer, il1, false, false, p1_dst, nullptr, nullptr});
    float* const p0_dst = (n == 1) ? out_dev0 : tp_y0_;
    if (il0) strata::kernels::native_mmvq_il(s.type, s.w0, xq0, xil0, p0_dst, s.n_in, s.rows0, n, cs0);
    else strata::kernels::native_mmvq(s.type, s.w0, xq0, p0_dst, s.n_in, s.rows0, n, cs0);
    if (nvlink_ptx_db_on()) strata::kernels::wait_flag_ge_ptx(tp_flag_[tp_rec_par_], seq, cs0);
    else strata::kernels::wait_flag_ge(tp_flag_[tp_rec_par_], seq, cs0);
    if (n > 1) strata::kernels::concat_halves_f32(out_dev0, tp_y0_, tp_y1_, n, s.rows0, s.rows1, cs0);
}

void PeerExperts::clear_graphs() {
    for (auto& g : graphs_) {
        if (g.exec != nullptr) cudaGraphExecDestroy(g.exec);
        g.exec = nullptr;
    }
    graphs_.clear();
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

    static const bool peer_graph_on = [] {
        const char* g = std::getenv("STRATA_PEER_GRAPH");
        if (g != nullptr && g[0] != '\0') return std::atoi(g) != 0;
        const char* n = std::getenv("STRATA_PEER_NVLINK");
        return n != nullptr && std::atoi(n) != 0;
    }();
    auto enqueue_steps = [&]() -> bool {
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

            if (nvlink_ptx_db_on()) strata::kernels::wait_flag_ge_ptx(d_seq, want, s);
            else strata::kernels::wait_flag_ge(d_seq, want, s);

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
        return true;
    };

    if (peer_graph_on) {
        for (const auto& ge : graphs_) {
            if (ge.par == par && ge.lb == lb && ge.le == le && ge.T == T && ge.k == k && ge.G == G &&
                ge.want_flag_start == want_flag_start && ge.exec != nullptr) {
                const cudaError_t le_err = cudaGraphLaunch(ge.exec, s);
                if (le_err == cudaSuccess) {
                    (void) cudaStreamQuery(s);
                    return true;
                }
                (void) cudaGetLastError();
                std::fprintf(stderr, "strata peer: graph launch failed (%s), falling back to direct launch\n",
                             cudaGetErrorString(le_err));
                break;
            }
        }
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        bool ok_enq = false;
        if (ce == cudaSuccess) {
            ok_enq = enqueue_steps();
            const cudaError_t ee = cudaStreamEndCapture(s, &gr);
            if (ce == cudaSuccess && ok_enq && ee == cudaSuccess && gr != nullptr) {
                ce = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
            } else if (ee != cudaSuccess) {
                ce = ee;
            }
        }
        if (gr != nullptr) cudaGraphDestroy(gr);
        if (ok_enq && ce == cudaSuccess && exec != nullptr) {
            graphs_.push_back({par, lb, le, T, k, G, want_flag_start, exec});
            static bool logged_once = false;
            if (!logged_once) {
                logged_once = true;
                std::fprintf(stderr, "strata peer: captured peer window CUDA graph (par=%d T=%d G=%d layers=%lld-%lld)\n",
                             par, T, G, (long long) lb, (long long) (le - 1));
            }
            const cudaError_t le_err = cudaGraphLaunch(exec, s);
            if (le_err == cudaSuccess) {
                (void) cudaStreamQuery(s);
                return true;
            }
            (void) cudaGetLastError();
        } else {
            (void) cudaGetLastError();
            if (exec != nullptr) cudaGraphExecDestroy(exec);
            std::fprintf(stderr, "strata peer: graph capture failed for T=%d G=%d (%s), using direct launch\n",
                         T, G, cudaGetErrorString(ce));
        }
    }
    if (!enqueue_steps()) return false;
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
