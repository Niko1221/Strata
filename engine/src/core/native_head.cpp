#include "strata/core/native_head.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/env_flag.hpp"
#include "strata/core/ep2_policy.hpp"
#include "strata/core/spill_gate.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "strata/kernels/ep2_kernels.hpp"
#define STRATA_HAS_EP2_KERNELS 1
#endif
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core {

namespace {
struct ScopedDev {
    int prev = -1;
    bool switched = false;
    explicit ScopedDev(int dev) {
        if (dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            cudaSetDevice(dev);
            switched = true;
        }
    }
    ~ScopedDev() { if (switched) (void) cudaSetDevice(prev); }
};

#if defined(STRATA_HAS_EP2_KERNELS)
// The EP2 P2P allreduce probe (Ep2Decode::probe_p2p) runs after the head is loaded, but EP2 wants the head split over
// P2P.  A split over a link that moves bytes wrongly gave 64 '!' on two TITAN Xp (#9420), so with EP2 the split is
// decided here by the same check: the same allreduce kernel on both cards over a mailbox on each (40 rounds, bit-exact),
// plus the copy-engine path the split head uses (cudaMemcpyPeerAsync, both directions, byte-compared).  Any doubt is a
// failure, and a failure leaves the head whole on the primary card.
bool ep2_head_p2p_probe(int d0, int d1, int n_floats, std::string& why) {
    if (n_floats <= 0 || (n_floats & 3) != 0) { why = "bad probe width"; return false; }
    const size_t N = (size_t) n_floats;
    const size_t buf_bytes = 2 * N * sizeof(float);
    float *b0 = nullptr, *b1 = nullptr, *x0 = nullptr, *x1 = nullptr;
    uint32_t *f0 = nullptr, *f1 = nullptr, *g0 = nullptr, *g1 = nullptr;
    uint8_t *c0 = nullptr, *c1 = nullptr;
    void* herr_h = nullptr;
    uint32_t* herr_d = nullptr;
    cudaStream_t s0 = nullptr, s1 = nullptr;
    bool ok = false;
    constexpr size_t kCopyBytes = 1u << 20;
    constexpr int kReps = 40;
    auto cleanup = [&]() {
        { ScopedDev on(d0); if (s0) cudaStreamDestroy(s0); cudaFree(b0); cudaFree(x0); cudaFree(f0); cudaFree(g0); cudaFree(c0); }
        { ScopedDev on(d1); if (s1) cudaStreamDestroy(s1); cudaFree(b1); cudaFree(x1); cudaFree(f1); cudaFree(g1); cudaFree(c1); }
        if (herr_h) cudaFreeHost(herr_h);
        (void) cudaGetLastError();
    };
    int khz0 = 0, khz1 = 0;
    cudaDeviceGetAttribute(&khz0, cudaDevAttrClockRate, d0);
    cudaDeviceGetAttribute(&khz1, cudaDevAttrClockRate, d1);
    if (khz0 <= 0 || khz1 <= 0) { (void) cudaGetLastError(); why = "no clock rate"; return false; }
    if (cudaHostAlloc(&herr_h, 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &herr_d, herr_h, 0) != cudaSuccess) {
        cleanup();
        why = "no mapped error flag";
        return false;
    }
    std::vector<float> a(N), b(N), got0(N), got1(N);
    for (size_t i = 0; i < N; ++i) {
        a[i] = 1.0f + 0.001f * (float) (i % 97);
        b[i] = -0.5f + 0.002f * (float) ((i * 13) % 89);
    }
    std::vector<uint8_t> pat(kCopyBytes), back(kCopyBytes);
    for (size_t i = 0; i < kCopyBytes; ++i) pat[i] = (uint8_t) ((i * 131u + 7u) ^ (i >> 8));
    bool alloc_ok = true;
    {
        ScopedDev on(d0);
        alloc_ok = alloc_ok && cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking) == cudaSuccess &&
                   cudaMalloc((void**) &b0, buf_bytes) == cudaSuccess && cudaMalloc((void**) &x0, N * 4) == cudaSuccess &&
                   cudaMalloc((void**) &f0, 64) == cudaSuccess && cudaMalloc((void**) &g0, 64) == cudaSuccess &&
                   cudaMalloc((void**) &c0, kCopyBytes) == cudaSuccess &&
                   cudaMemset(f0, 0, 64) == cudaSuccess && cudaMemset(g0, 0, 64) == cudaSuccess &&
                   cudaMemcpy(x0, a.data(), N * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(c0, pat.data(), kCopyBytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    {
        ScopedDev on(d1);
        alloc_ok = alloc_ok && cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) == cudaSuccess &&
                   cudaMalloc((void**) &b1, buf_bytes) == cudaSuccess && cudaMalloc((void**) &x1, N * 4) == cudaSuccess &&
                   cudaMalloc((void**) &f1, 64) == cudaSuccess && cudaMalloc((void**) &g1, 64) == cudaSuccess &&
                   cudaMalloc((void**) &c1, kCopyBytes) == cudaSuccess &&
                   cudaMemset(f1, 0, 64) == cudaSuccess && cudaMemset(g1, 0, 64) == cudaSuccess &&
                   cudaMemcpy(x1, b.data(), N * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemset(c1, 0, kCopyBytes) == cudaSuccess;
    }
    if (!alloc_ok) {
        cleanup();
        why = "probe allocation failed";
        return false;
    }
    *(volatile uint32_t*) herr_h = 0u;
    const unsigned long long to0 = (unsigned long long) khz0 * 1000ull * 3ull, to1 = (unsigned long long) khz1 * 1000ull * 3ull;
    auto round = [&](uint32_t step) {
        { ScopedDev on(d0); strata::kernels::ep2_allreduce_f32(x0, n_floats, b1, b0, n_floats, f1, f0, herr_d, g0, step, 0, to0, s0); }
        { ScopedDev on(d1); strata::kernels::ep2_allreduce_f32(x1, n_floats, b0, b1, n_floats, f0, f1, herr_d, g1, step, 1, to1, s1); }
    };
    { ScopedDev on(d0); strata::kernels::ep2_window_prologue(g0, nullptr, nullptr, s0); }
    { ScopedDev on(d1); strata::kernels::ep2_window_prologue(g1, nullptr, nullptr, s1); }
    round(0);
    cudaError_t e0 = cudaSuccess, e1 = cudaSuccess;
    { ScopedDev on(d0); e0 = cudaStreamSynchronize(s0); }
    { ScopedDev on(d1); e1 = cudaStreamSynchronize(s1); }
    bool exact = e0 == cudaSuccess && e1 == cudaSuccess && *(volatile uint32_t*) herr_h == 0u;
    auto check_sum = [&](int scale_exp) {
        { ScopedDev on(d0); if (cudaMemcpy(got0.data(), x0, N * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false; }
        { ScopedDev on(d1); if (cudaMemcpy(got1.data(), x1, N * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false; }
        for (size_t i = 0; i < N; ++i) {
            const float want = std::ldexp(a[i] + b[i], scale_exp);
            if (std::memcmp(&got0[i], &want, 4) != 0 || std::memcmp(&got1[i], &want, 4) != 0) return false;
        }
        return true;
    };
    if (exact) exact = check_sum(0);
    if (exact) {
        for (int s = 0; s < kReps; ++s) round((uint32_t) (s + 1));
        { ScopedDev on(d0); e0 = cudaStreamSynchronize(s0); }
        { ScopedDev on(d1); e1 = cudaStreamSynchronize(s1); }
        exact = e0 == cudaSuccess && e1 == cudaSuccess && *(volatile uint32_t*) herr_h == 0u && check_sum(kReps);
    }
    if (exact) {
        // copy engine, both directions: d0 -> d1 -> (host), then d1 -> d0 of the same bytes -> (host)
        ok = true;
        { ScopedDev on(d0); ok = cudaMemcpyPeerAsync(c1, d1, c0, d0, kCopyBytes, s0) == cudaSuccess && cudaStreamSynchronize(s0) == cudaSuccess; }
        if (ok) { ScopedDev on(d1); ok = cudaMemcpy(back.data(), c1, kCopyBytes, cudaMemcpyDeviceToHost) == cudaSuccess && back == pat; }
        if (ok) { ScopedDev on(d0); ok = cudaMemset(c0, 0, kCopyBytes) == cudaSuccess; }
        if (ok) { ScopedDev on(d1); ok = cudaMemcpyPeerAsync(c0, d0, c1, d1, kCopyBytes, s1) == cudaSuccess && cudaStreamSynchronize(s1) == cudaSuccess; }
        if (ok) { ScopedDev on(d0); ok = cudaMemcpy(back.data(), c0, kCopyBytes, cudaMemcpyDeviceToHost) == cudaSuccess && back == pat; }
        if (!ok) why = "cudaMemcpyPeer moved the wrong bytes";
    } else {
        why = "allreduce probe was not bit-exact or timed out";
    }
    cleanup();
    return ok;
}
#endif

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
}  // namespace

NativeHead::~NativeHead() {
    unload();
}

#ifdef STRATA_RTX30_CUDA
bool NativeHead::ensure_bitplane(uint64_t min_free_bytes) const {
    if (bitplane_ != nullptr) return true;
    if (host_ != nullptr || weights_ == nullptr) return false;
    if (!(type_ == 8 || type_ == 12 || type_ == 13 || type_ == 14)) return false;
    if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled()) return false;
    const char* env_vh = std::getenv("STRATA_VHEAD_BITPLANE");
    if (env_vh != nullptr && env_vh[0] == '0') return false;
    if (!strata::kernels::vhead_bitplane_supported()) return false;
    ScopedDev on_dev(device_);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > min_free_bytes) {
        bitplane_ = strata::kernels::vhead_bitplane_create(type_, weights_, n_in_, n_out_);
        if (bitplane_ != nullptr) {
            std::fprintf(stderr, "strata: exact bit-plane LM head enabled (%s, +%.1f MiB VRAM; STRATA_VHEAD_BITPLANE=0 disables)\n",
                         strata::gguf_type_name((uint32_t) type_),
                         (double) strata::kernels::vhead_bitplane_bytes(bitplane_) / (1024.0 * 1024.0));
            return true;
        }
    } else {
        (void) cudaGetLastError();
    }
    return false;
}

#endif  // STRATA_RTX30_CUDA
void NativeHead::unload() {
    if (bitplane_) { strata::kernels::vhead_bitplane_destroy(bitplane_); bitplane_ = nullptr; }
    if (peer_device_ >= 0) {
        ScopedDev on1(peer_device_);
        if (ev_done_) cudaEventDestroy((cudaEvent_t) ev_done_);
        if (peer_stream_) cudaStreamDestroy((cudaStream_t) peer_stream_);
        if (peer_weights_) cudaFree(peer_weights_);
        if (peer_xq_) cudaFree(peer_xq_);
        if (peer_xil_) cudaFree(peer_xil_);
        if (peer_logits_) cudaFree(peer_logits_);
        if (peer_arg_scratch_) cudaFree(peer_arg_scratch_);
        if (peer_max_val_) cudaFree(peer_max_val_);
        if (peer_max_idx_) cudaFree(peer_max_idx_);
        if (peer_nf_) cudaFree(peer_nf_);
        if (peer_pick_scr_) cudaFree(peer_pick_scr_);
        if (peer_stat_) cudaFree(peer_stat_);
        (void) cudaGetLastError();
    }
    if (device_ >= 0) {
        ScopedDev on0(device_);
        if (ev_in_) cudaEventDestroy((cudaEvent_t) ev_in_);
        if (max_val0_) cudaFree(max_val0_);
        if (max_idx0_) cudaFree(max_idx0_);
        if (max_val1_) cudaFree(max_val1_);
        if (max_idx1_) cudaFree(max_idx1_);
        if (nf1_) cudaFree(nf1_);
        if (split_pick_scr0_) cudaFree(split_pick_scr0_);
        if (split_stat0_) cudaFree(split_stat0_);
        if (split_stat1_) cudaFree(split_stat1_);
        if (weights_) strata::kernels::native_q6_k_unpack(weights_);
        if (weights_) strata::kernels::native_q8_0_sm60_release(weights_);
        if (scratch_) cudaFree(scratch_);
        if (host_) cudaFreeHost(host_);   // the mapped-host fallback (weights_ is its device alias)
        else if (weights_) cudaFree(weights_);
        (void) cudaGetLastError();
    } else {
        if (weights_) strata::kernels::native_q6_k_unpack(weights_);
        if (weights_) strata::kernels::native_q8_0_sm60_release(weights_);
        if (scratch_) cudaFree(scratch_);
        if (host_) cudaFreeHost(host_);
        else if (weights_) cudaFree(weights_);
    }
    scratch_ = nullptr;
    weights_ = nullptr;
    host_ = nullptr;
    peer_device_ = -1;
    split_rows0_ = split_rows1_ = max_split_t_ = 0;
    peer_weights_ = peer_stream_ = ev_in_ = ev_done_ = nullptr;
    peer_xq_ = peer_xil_ = peer_arg_scratch_ = nullptr;
    peer_logits_ = max_val0_ = max_val1_ = peer_max_val_ = nullptr;
    max_idx0_ = max_idx1_ = peer_max_idx_ = nullptr;
    nf1_ = peer_nf_ = nullptr;
    split_pick_scr0_ = peer_pick_scr_ = nullptr;
    split_stat0_ = split_stat1_ = peer_stat_ = nullptr;
    bytes_ = 0;
    n_in_ = n_out_ = 0;
    type_ = -1;
    device_ = -1;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err,
                      int peer_device, bool force_split) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const strata::TensorInfo* tensor = model.find("output.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!tensor || !strata::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        void* weights = nullptr;
        void* scratch = nullptr;
        void* host = nullptr;
        int dev0 = -1;
        if (cudaGetDevice(&dev0) != cudaSuccess) { (void) cudaGetLastError(); dev0 = -1; }
        const bool ask_host = std::getenv("STRATA_HEAD_HOST") != nullptr;
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
        const char* sp = std::getenv("STRATA_PEER_HEAD_SPLIT");
        const char* np = std::getenv("STRATA_PEER_NO_P2P");
        const bool want_split = force_split || (sp != nullptr && std::atoi(sp) != 0);
        if (want_split && peer_device >= 0 && peer_device != dev0 && dev0 >= 0 && !ask_host &&
            !strata::kernels::native_q6_k_packed_enabled() && !(tensor->type == 8 && strata::core::env_flag_is_exact_1(std::getenv("STRATA_Q8_SM60"))) &&
            n_out >= 2 && !(np != nullptr && std::atoi(np) != 0)) {
            int p01 = 0, p10 = 0;
            cudaDeviceCanAccessPeer(&p01, dev0, peer_device);
            cudaDeviceCanAccessPeer(&p10, peer_device, dev0);
            if (p01 && p10) {
                cudaError_t e0 = cudaDeviceEnablePeerAccess(peer_device, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e0 = cudaSuccess; }
                cudaError_t e1 = cudaSuccess;
                {
                    ScopedDev on1(peer_device);
                    e1 = cudaDeviceEnablePeerAccess(dev0, 0);
                    if (e1 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e1 = cudaSuccess; }
                }
                bool p2p_sound = true;
#if defined(STRATA_HAS_EP2_KERNELS)
                if (force_split && e0 == cudaSuccess && e1 == cudaSuccess) {
                    // EP2: the split needs the same P2P the EP2 allreduce probe checks, and that probe runs later.
                    const bool host_mbox = strata::core::ep2_env_on(std::getenv("STRATA_EP2_HOST_MBOX"));
                    const bool probe_fail = strata::core::ep2_env_on(std::getenv("STRATA_EP2_PROBE_FAIL"));
                    bool ran = false, passed = false;
                    std::string why;
                    if (!host_mbox && !probe_fail) {
                        ran = true;
                        passed = ep2_head_p2p_probe(dev0, peer_device, (int) n_in, why);
                    } else {
                        why = host_mbox ? "STRATA_EP2_HOST_MBOX=1 (host mailbox forced)" : "STRATA_EP2_PROBE_FAIL=1 (probe forced to fail)";
                    }
                    p2p_sound = strata::core::ep2_head_may_split_p2p(host_mbox, probe_fail, ran, passed);
                    if (!p2p_sound)
                        std::fprintf(stderr, "strata generate: STRATA_EP2=1: P2P check between GPU %d and GPU %d failed (%s): "
                                             "the output head stays whole on GPU %d, not split over P2P\n",
                                     dev0, peer_device, why.c_str(), dev0);
                }
#endif
                if (p2p_sound && e0 == cudaSuccess && e1 == cudaSuccess) {
                    const int rows0 = (int) (n_out / 2), rows1 = (int) (n_out - rows0);
                    const uint64_t row_b = bytes / (uint64_t) n_out;
                    const uint64_t bytes0 = (uint64_t) rows0 * row_b, bytes1 = (uint64_t) rows1 * row_b;
                    const int qcols = (int) strata::kernels::kVerifyMaxT;
                    const int max_st = std::max((int) strata::kernels::kVerifyLongT, qcols);
                    bool ok0 = false, ok1 = false;
                    cudaEvent_t ein = nullptr, edone = nullptr;
                    cudaStream_t ps = nullptr;
                    device_ = dev0;
                    peer_device_ = peer_device;
                    ok0 = cudaMalloc(&weights_, bytes0) == cudaSuccess &&
                          cudaMalloc(&scratch_, strata::kernels::native_q8_1_bytes((int) n_in, 1)) == cudaSuccess &&
                          cudaEventCreateWithFlags(&ein, cudaEventDisableTiming) == cudaSuccess &&
                          cudaMalloc((void**) &max_val0_, (size_t) max_st * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &max_idx0_, (size_t) max_st * sizeof(int32_t)) == cudaSuccess &&
                          cudaMalloc((void**) &max_val1_, (size_t) max_st * sizeof(float)) == cudaSuccess &&
                          cudaMalloc((void**) &max_idx1_, (size_t) max_st * sizeof(int32_t)) == cudaSuccess &&
                          cudaMalloc((void**) &nf1_, (size_t) max_st * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t)) == cudaSuccess;
#if defined(STRATA_HAS_EP2_KERNELS)
                    const size_t pick_scr_bytes = strata::kernels::ep2_logits_max_sumexp_half_scratch_bytes();
                    if (ok0) {
                        ok0 = cudaMalloc(&split_pick_scr0_, pick_scr_bytes) == cudaSuccess &&
                              cudaMemset(split_pick_scr0_, 0, pick_scr_bytes) == cudaSuccess &&
                              cudaMalloc((void**) &split_stat0_, 4 * sizeof(float)) == cudaSuccess &&
                              cudaMalloc((void**) &split_stat1_, 4 * sizeof(float)) == cudaSuccess;
                    }
#endif
                    ev_in_ = ein;
                    if (ok0) {
                        ScopedDev on1(peer_device);
                        ok1 = cudaMalloc(&peer_weights_, bytes1) == cudaSuccess &&
                              cudaStreamCreateWithFlags(&ps, cudaStreamNonBlocking) == cudaSuccess &&
                              cudaEventCreateWithFlags(&edone, cudaEventDisableTiming) == cudaSuccess &&
                              cudaMalloc((void**) &peer_xq_, strata::kernels::native_q8_1_bytes((int) n_in, qcols)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_xil_, strata::kernels::native_q8_1_il_bytes((int) n_in, std::max(4, qcols))) == cudaSuccess &&
                              cudaMalloc((void**) &peer_logits_, (size_t) max_st * (size_t) rows1 * sizeof(float)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_arg_scratch_, strata::kernels::argmax_rows_scratch_bytes(max_st)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_max_val_, (size_t) max_st * sizeof(float)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_max_idx_, (size_t) max_st * sizeof(int32_t)) == cudaSuccess &&
                              cudaMalloc((void**) &peer_nf_, (size_t) max_st * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t)) == cudaSuccess;
                        peer_stream_ = ps;
                        ev_done_ = edone;
                        if (ok1) ok1 = cudaMemset(peer_arg_scratch_, 0, strata::kernels::argmax_rows_scratch_bytes(max_st)) == cudaSuccess;
#if defined(STRATA_HAS_EP2_KERNELS)
                        if (ok1) {
                            ok1 = cudaMalloc(&peer_pick_scr_, pick_scr_bytes) == cudaSuccess &&
                                  cudaMemset(peer_pick_scr_, 0, pick_scr_bytes) == cudaSuccess &&
                                  cudaMalloc((void**) &peer_stat_, 4 * sizeof(float)) == cudaSuccess;
                        }
#endif
                    }
                    if (ok0 && ok1) {
                        const auto* raw = static_cast<const uint8_t*>(gguf.tensor_data(*tensor));
                        strata::platform::advise_willneed(raw, bytes);
                        ok0 = cudaMemcpy(weights_, raw, bytes0, cudaMemcpyHostToDevice) == cudaSuccess;
                        if (ok0) {
                            ScopedDev on1(peer_device);
                            ok1 = cudaMemcpy(peer_weights_, raw + bytes0, bytes1, cudaMemcpyHostToDevice) == cudaSuccess;
                        }
                    }
                    if (ok0 && ok1) {
                        split_rows0_ = rows0;
                        split_rows1_ = rows1;
                        max_split_t_ = max_st;
                        bytes_ = bytes;
                        n_in_ = (int) n_in;
                        n_out_ = (int) n_out;
                        type_ = (int) tensor->type;
                        std::fprintf(stderr,
                                     "strata generate: %s: split output head (%s) across GPU %d (%d rows, %.1f MiB) "
                                     "and peer GPU %d (%d rows, %.1f MiB) over P2P\n",
                                     force_split ? "STRATA_EP2=1" : "STRATA_PEER_HEAD_SPLIT=1",
                                     strata::gguf_type_name(tensor->type), dev0, rows0, (double) bytes0 / 1048576.0,
                                     peer_device, rows1, (double) bytes1 / 1048576.0);
                        return true;
                    }
                    (void) cudaGetLastError();
                    unload();
                    std::fprintf(stderr, "strata generate: STRATA_PEER_HEAD_SPLIT=1 fell back to single-GPU output head (P2P allocation failed)\n");
                }
            }
        }
#else
        (void) peer_device;
        (void) force_split;
#endif
        // SHORT OF VRAM: the head in mapped pinned host memory.  The head (about 0.4 GiB) is the one buffer a card that holds its sessions and weights but not this can
        // spill whole; every logits row then reads it over PCIe (about 18 ms per row at 28 GB/s), so decode is slower, but the start works.  Taken only when the
        // allocation in VRAM fails (or STRATA_HEAD_HOST=1 asks for it); the GEMV kernels read the same pointer either way.  Q5_K and the plain MMVQ types: the
        // repacked Q6_K / SM60 layouts rewrite the weights in place and stay in VRAM.
        cudaError_t status = ask_host ? cudaErrorMemoryAllocation : cudaMalloc(&weights, bytes);
        bool discrete = false;
        { int d = 0; cudaDeviceProp pr{}; if (cudaGetDevice(&d) == cudaSuccess && cudaGetDeviceProperties(&pr, d) == cudaSuccess) discrete = strata::spill_allowed(strata::kSpillMetalBuild, pr.integrated != 0); else (void) cudaGetLastError(); }
        if (status != cudaSuccess && discrete && std::getenv("STRATA_HEAD_HOST_OFF") == nullptr && !strata::kernels::native_q6_k_packed_enabled()) {
            (void) cudaGetLastError();
            void* hp = nullptr;
            void* dp = nullptr;
            if (cudaHostAlloc(&hp, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess) {
                std::memcpy(hp, gguf.tensor_data(*tensor), bytes);
                host = hp;
                weights = dp;
                status = cudaSuccess;
                std::fprintf(stderr, "strata generate: short of GPU memory: the output head (%llu MiB) stays in pinned host memory and is read over PCIe for every logits row: "
                                     "decode is slower%s", (unsigned long long) (bytes >> 20), "\n");
            } else {
                if (hp) cudaFreeHost(hp);
                (void) cudaGetLastError();
            }
        }
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, strata::kernels::native_q8_1_bytes((int) n_in, 1));
        strata::platform::advise_willneed(gguf.tensor_data(*tensor), bytes);
        if (status == cudaSuccess && host == nullptr)
            status = cudaMemcpy(weights, gguf.tensor_data(*tensor), bytes, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            if (host) cudaFreeHost(host);
            weights = host ? nullptr : weights;
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        weights_ = weights;
        host_ = host;
        { int d = -1; if (cudaGetDevice(&d) == cudaSuccess) device_ = d; }
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // STRATA_Q6_PACKED=1
            strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
        if (type_ == 8)   // STRATA_Q8_SM60=1 (a no-op otherwise); the MTP draft head reads the same matrix
            strata::kernels::native_q8_0_sm60_pack(weights_, n_in_, n_out_, "output head");
        if (host_ == nullptr && (type_ == 8 || type_ == 12 || type_ == 13 || type_ == 14) &&
            strata::kernels::vhead_bitplane_enabled() &&
            !(type_ == 14 && strata::kernels::native_q6_k_packed_enabled() && !strata::core::kqp_amd_active())) {
#ifdef STRATA_RTX30_CUDA
            (void) ensure_bitplane(1536ull << 20);
#else  // not STRATA_RTX30_CUDA: the base text
            size_t free_b = 0, total_b = 0;
            // Require >= 1.5 GiB VRAM headroom so small-VRAM cards keep their expert slots.
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (1536ull << 20)) {
                bitplane_ = strata::kernels::vhead_bitplane_create(type_, weights_, n_in_, n_out_);
                if (bitplane_ != nullptr) {
                    std::fprintf(stderr, "strata: exact bit-plane LM head enabled (%s, +%.1f MiB VRAM; STRATA_VHEAD_BITPLANE=0 disables)\n",
                                 strata::gguf_type_name((uint32_t) type_),
                                 (double) strata::kernels::vhead_bitplane_bytes(bitplane_) / (1024.0 * 1024.0));
                }
            } else {
                (void) cudaGetLastError();
            }
#endif  // STRATA_RTX30_CUDA
        }
        if (strata::core::manifest::enabled()) {   // STRATA_MANIFEST: what the head holds and where
            namespace mf = strata::core::manifest;
            mf::instance().tensors("head", strata::gguf_type_name((uint32_t) type_), 1, bytes);
            mf::instance().path("head", "output.weight", true,
                                host_ != nullptr ? "held in mapped pinned host memory (short of VRAM or STRATA_HEAD_HOST)" : "held in VRAM",
                                std::string("type ") + strata::gguf_type_name((uint32_t) type_) +
                                    (type_ == 14 && strata::kernels::native_q6_k_packed_enabled() ? ", repacked (STRATA_Q6_PACKED)" : "") +
                                    (type_ == 8 && strata::core::env_flag_is_exact_1(std::getenv("STRATA_Q8_SM60")) ? ", repacked (STRATA_Q8_SM60)" : ""));
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::to_host(std::string& err) {
    if (is_split() || weights_ == nullptr || host_ != nullptr || (type_ == 14 && strata::kernels::native_q6_k_packed_enabled()) || (type_ == 8 && strata::core::env_flag_is_exact_1(std::getenv("STRATA_Q8_SM60")))) return false;   // (repacked/split stays in VRAM)
    if (bitplane_) { strata::kernels::vhead_bitplane_destroy(bitplane_); bitplane_ = nullptr; }
    { int d = 0; cudaDeviceProp pr{}; if (cudaGetDevice(&d) != cudaSuccess || cudaGetDeviceProperties(&pr, d) != cudaSuccess || !strata::spill_allowed(strata::kSpillMetalBuild, pr.integrated != 0)) { (void) cudaGetLastError(); return false; } }   // (Q6_K / Q8_0 may be repacked in place: those stay)
    void* hp = nullptr;
    void* dp = nullptr;
    if (cudaHostAlloc(&hp, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "native head: no pinned host memory for the head";
        return false;
    }
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || cudaMemcpy(hp, weights_, bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFreeHost(hp);
        err = "native head: the head could not be moved to host memory";
        return false;
    }
    cudaFree(weights_);
    weights_ = dp;
    host_ = hp;
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (is_split()) {
            auto cs0 = static_cast<cudaStream_t>(stream);
            auto ps = static_cast<cudaStream_t>(peer_stream_);
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, cs0);
            ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "native head ev_in");
            {
                ScopedDev on1(peer_device_);
                ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "native head wait ev_in");
                ck_cuda(cudaMemcpyPeerAsync(peer_xq_, peer_device_, scratch_, device_,
                                            (size_t) strata::kernels::native_q8_1_bytes(n_in_, 1), ps),
                        "native head push q8");
                strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, peer_logits_, n_in_, split_rows1_, 1, ps);
                ck_cuda(cudaMemcpyPeerAsync(logits + split_rows0_, device_, peer_logits_, peer_device_,
                                            (size_t) split_rows1_ * sizeof(float), ps),
                        "native head pull logits");
                ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "native head ev_done");
            }
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, split_rows0_, 1, cs0);
            ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "native head wait ev_done");
            return true;
        }
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

bool NativeHead::gather_rows(const int32_t* vocab_host, int64_t n_rows, int dst_dev, uint8_t* dst, std::string& err) const {
    if (!is_split() || vocab_host == nullptr || n_rows <= 0 || dst == nullptr) {
        err = "native head gather_rows: split head not active or invalid arguments";
        return false;
    }
    const size_t rb = row_bytes();
    std::vector<int32_t> id0, id1;
    std::vector<int64_t> pos0, pos1;
    id0.reserve((size_t) n_rows);
    id1.reserve((size_t) n_rows);
    pos0.reserve((size_t) n_rows);
    pos1.reserve((size_t) n_rows);
    for (int64_t i = 0; i < n_rows; ++i) {
        const int32_t id = vocab_host[i];
        if (id < 0 || id >= n_out_) {
            err = "native head gather_rows: vocabulary id out of range";
            return false;
        }
        if (id < split_rows0_) {
            id0.push_back(id);
            pos0.push_back(i);
        } else {
            id1.push_back(id - split_rows0_);
            pos1.push_back(i);
        }
    }
    auto gather_half = [&](int dev, const void* wsrc, const std::vector<int32_t>& ids, const std::vector<int64_t>& pos,
                           std::vector<uint8_t>& h_dst) -> bool {
        if (ids.empty()) return true;
        ScopedDev on_dev(dev);
        int32_t* dv = nullptr;
        uint8_t* tmp = nullptr;
        const size_t bytes = ids.size() * rb;
        if (cudaMalloc((void**) &dv, ids.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &tmp, bytes) != cudaSuccess) {
            if (dv) cudaFree(dv);
            if (tmp) cudaFree(tmp);
            (void) cudaGetLastError();
            err = "native head gather_rows: device temporary allocation failed";
            return false;
        }
        std::vector<uint8_t> h_tmp(bytes);
        const bool ok = cudaMemcpy(dv, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
        if (ok) {
            strata::kernels::gather_rows((const uint8_t*) wsrc, (int64_t) rb, dv, (int64_t) ids.size(), tmp, nullptr);
        }
        const bool ok2 = ok && cudaDeviceSynchronize() == cudaSuccess &&
                           cudaMemcpy(h_tmp.data(), tmp, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
        cudaFree(dv);
        cudaFree(tmp);
        if (!ok2) {
            (void) cudaGetLastError();
            err = "native head gather_rows: device gather failed";
            return false;
        }
        for (size_t k = 0; k < ids.size(); ++k)
            std::memcpy(h_dst.data() + (size_t) pos[k] * rb, h_tmp.data() + k * rb, rb);
        return true;
    };
    std::vector<uint8_t> h_dst((size_t) n_rows * rb);
    if (!gather_half(device_, weights_, id0, pos0, h_dst)) return false;
    if (!gather_half(peer_device_, peer_weights_, id1, pos1, h_dst)) return false;
    ScopedDev on_dst(dst_dev);
    if (cudaMemcpy(dst, h_dst.data(), (size_t) n_rows * rb, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "native head gather_rows: destination upload failed";
        return false;
    }
    return true;
}

void NativeHead::run_verify_split(const void* xq, void* xil, float* head_logits_dev0, int h0, int HT, bool use_il,
                                  void* arg_scratch0, int32_t* m_out_row, uint32_t* m_nf_row, void* stream0) const {
    if (!is_split() || HT <= 0) throw std::runtime_error("run_verify_split: split head not active");
    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(peer_stream_);
    const size_t q8_bytes = (size_t) strata::kernels::native_q8_1_bytes(n_in_, HT);

    ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "split head ev_in");
    {
        ScopedDev on1(peer_device_);
        ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "split head peer wait");
        ck_cuda(cudaMemcpyAsync(peer_xq_, xq, q8_bytes, cudaMemcpyDefault, ps), "split head peer xq");
        float* const pl = peer_logits_ + (size_t) h0 * (size_t) split_rows1_;
        const bool il1 = use_il && strata::kernels::native_mmvq_il_supported(type_, HT, split_rows1_);
        if (il1) {
            if (HT >= 2) strata::kernels::native_q8_1_interleave(peer_xq_, peer_xil_, n_in_, HT, ps);
            strata::kernels::native_mmvq_il(type_, peer_weights_, peer_xq_, peer_xil_, pl, n_in_, split_rows1_, HT, ps);
        } else {
            strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, pl, n_in_, split_rows1_, HT, ps);
        }
        strata::kernels::argmax_rows_val_idx(pl, HT, split_rows1_, split_rows0_, peer_arg_scratch_, peer_max_val_,
                                             peer_max_idx_, ps);
        if (m_nf_row != nullptr)
            strata::kernels::logits_nonfinite_rows(pl, HT, split_rows1_, peer_nf_, ps);
        ck_cuda(cudaMemcpyAsync(max_val1_, peer_max_val_, (size_t) HT * sizeof(float), cudaMemcpyDefault, ps),
                "split head max_val1");
        ck_cuda(cudaMemcpyAsync(max_idx1_, peer_max_idx_, (size_t) HT * sizeof(int32_t), cudaMemcpyDefault, ps),
                "split head max_idx1");
        if (m_nf_row != nullptr)
            ck_cuda(cudaMemcpyAsync(nf1_, peer_nf_, (size_t) HT * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t),
                                    cudaMemcpyDefault, ps),
                    "split head nf1");
        ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "split head ev_done");
    }

    float* const hl0 = head_logits_dev0 + (size_t) h0 * (size_t) split_rows0_;
    const bool il0 = use_il && strata::kernels::native_mmvq_il_supported(type_, HT, split_rows0_);
    if (il0) {
        if (HT >= 2) strata::kernels::native_q8_1_interleave(xq, xil, n_in_, HT, cs0);
        strata::kernels::native_mmvq_il(type_, weights_, xq, xil, hl0, n_in_, split_rows0_, HT, cs0);
    } else {
        strata::kernels::native_mmvq(type_, weights_, xq, hl0, n_in_, split_rows0_, HT, cs0);
    }
    strata::kernels::argmax_rows_val_idx(hl0, HT, split_rows0_, 0, arg_scratch0, max_val0_, max_idx0_, cs0);
    if (m_nf_row != nullptr)
        strata::kernels::logits_nonfinite_rows(hl0, HT, split_rows0_, m_nf_row, cs0);
    ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split head join ev_done");
    strata::kernels::argmax_merge_halves(max_val0_, max_idx0_, max_val1_, max_idx1_, HT, m_out_row, cs0);
    if (m_nf_row != nullptr)
        strata::kernels::or_u32_rows(m_nf_row, nf1_, HT * strata::kernels::kNonfiniteBlocks, cs0);
}

void NativeHead::run_logits_split(const void* xq, float* head_logits_dev0, int T, void* stream0) const {
    if (!is_split() || head_logits_dev0 == nullptr || T <= 0 || T > max_split_t_) {
        throw std::runtime_error("run_logits_split: split head not active or invalid T");
    }
    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(peer_stream_);
    const size_t q8_bytes = (size_t) strata::kernels::native_q8_1_bytes(n_in_, T);

    ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "split logits ev_in");
    {
        ScopedDev on1(peer_device_);
        ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "split logits peer wait");
        ck_cuda(cudaMemcpyAsync(peer_xq_, xq, q8_bytes, cudaMemcpyDefault, ps), "split logits peer xq");
        strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, peer_logits_, n_in_, split_rows1_, T, ps);
        if (T == 1) {
            ck_cuda(cudaMemcpyAsync(head_logits_dev0 + (size_t) split_rows0_, peer_logits_,
                                    (size_t) split_rows1_ * sizeof(float), cudaMemcpyDefault, ps),
                    "split logits copy1");
        } else {
            ck_cuda(cudaMemcpy2DAsync(head_logits_dev0 + (size_t) split_rows0_, (size_t) n_out_ * sizeof(float),
                                      peer_logits_, (size_t) split_rows1_ * sizeof(float),
                                      (size_t) split_rows1_ * sizeof(float), (size_t) T, cudaMemcpyDefault, ps),
                    "split logits copy2d");
        }
        ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "split logits ev_done");
    }
    if (T == 1) {
        strata::kernels::native_mmvq(type_, weights_, xq, head_logits_dev0, n_in_, split_rows0_, 1, cs0);
    } else {
        const size_t col_b = (size_t) strata::kernels::native_q8_1_bytes(n_in_, 1);
        for (int t = 0; t < T; ++t) {
            strata::kernels::native_mmvq(type_, weights_, static_cast<const uint8_t*>(xq) + (size_t) t * col_b,
                                         head_logits_dev0 + (size_t) t * (size_t) n_out_, n_in_, split_rows0_, 1, cs0);
        }
    }
    ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split logits join ev_done");
}

bool NativeHead::run_greedy_prob_split(const void* xq, float* head_logits_dev0,
                                       const float* R_src, int64_t R_stride, const int32_t* row_dev, float* R_dst,
                                       int32_t* out_ids, float* out_probs, int32_t* tok_dst, int32_t* m_out,
                                       int j, float* m_prob, void* stream0) const {
#if defined(STRATA_HAS_EP2_KERNELS)
    if (!is_split() || head_logits_dev0 == nullptr || split_pick_scr0_ == nullptr || peer_pick_scr_ == nullptr ||
        split_stat0_ == nullptr || split_stat1_ == nullptr || peer_stat_ == nullptr) {
        return false;
    }
    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = static_cast<cudaStream_t>(peer_stream_);
    const size_t q8_bytes = (size_t) strata::kernels::native_q8_1_bytes(n_in_, 1);

    ck_cuda(cudaEventRecord((cudaEvent_t) ev_in_, cs0), "split greedy ev_in");
    {
        ScopedDev on1(peer_device_);
        ck_cuda(cudaStreamWaitEvent(ps, (cudaEvent_t) ev_in_, 0), "split greedy peer wait");
        ck_cuda(cudaMemcpyAsync(peer_xq_, xq, q8_bytes, cudaMemcpyDefault, ps), "split greedy peer xq");
        strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, peer_logits_, n_in_, split_rows1_, 1, ps);
        strata::kernels::ep2_logits_max_sumexp_half(peer_logits_, split_rows1_, split_rows0_, peer_pick_scr_, peer_stat_,
                                                    ps);
        ck_cuda(cudaMemcpyAsync(split_stat1_, peer_stat_, 4 * sizeof(float), cudaMemcpyDefault, ps),
                "split greedy pull stat1");
        ck_cuda(cudaEventRecord((cudaEvent_t) ev_done_, ps), "split greedy ev_done");
    }
    strata::kernels::native_mmvq(type_, weights_, xq, head_logits_dev0, n_in_, split_rows0_, 1, cs0);
    strata::kernels::ep2_logits_max_sumexp_half(head_logits_dev0, split_rows0_, 0, split_pick_scr0_, split_stat0_, cs0);
    ck_cuda(cudaStreamWaitEvent(cs0, (cudaEvent_t) ev_done_, 0), "split greedy join ev_done");
    strata::kernels::ep2_logits_merge_select_prob(split_stat0_, split_stat1_, R_src, R_stride, row_dev, R_dst, out_ids,
                                                  out_probs, tok_dst, m_out, j, m_prob, cs0);
    return true;
#else
    (void) xq; (void) head_logits_dev0; (void) R_src; (void) R_stride; (void) row_dev; (void) R_dst;
    (void) out_ids; (void) out_probs; (void) tok_dst; (void) m_out; (void) j; (void) m_prob; (void) stream0;
    return false;
#endif
}

void NativeHead::materialize_logits(float* head_logits_dev0, int T, void* stream0) const {
    if (!is_split() || head_logits_dev0 == nullptr || T <= 0 || T > max_split_t_) return;
    auto cs0 = static_cast<cudaStream_t>(stream0);
    for (int t = T - 1; t >= 1; --t) {
        cudaMemcpyAsync(head_logits_dev0 + (size_t) t * (size_t) n_out_,
                        head_logits_dev0 + (size_t) t * (size_t) split_rows0_,
                        (size_t) split_rows0_ * sizeof(float), cudaMemcpyDeviceToDevice, cs0);
    }
    for (int t = 0; t < T; ++t) {
        cudaMemcpyAsync(head_logits_dev0 + (size_t) t * (size_t) n_out_ + (size_t) split_rows0_,
                        peer_logits_ + (size_t) t * (size_t) split_rows1_,
                        (size_t) split_rows1_ * sizeof(float), cudaMemcpyDefault, cs0);
    }
}

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err) {
    try {
        const strata::GgufModel model(shards);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "strata-embd": only its tensor is checked
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "strata-embd" ? std::string() : strata::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const strata::TensorInfo* t = model.find("token_embd.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !strata::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = strata::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || strata::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        strata::platform::advise_willneed(gguf.tensor_data(*t), bytes_);   // copied out of the mapping below
        // STRATA_EMBED_VRAM=1: the table in the current device's VRAM instead of mapped host memory. The same
        // bytes, read by the same gather kernels through dev_ (bitwise the same rows); what changes is where a
        // prompt's scattered row reads go: over a PCIe Gen2 x4 link they cost more than the table's size in VRAM
        // is worth. Taken only with the table plus 512 MiB free; otherwise, or when the upload fails, the mapped
        // placement below is used as before (and the fallback is said).
        if (const char* ev = std::getenv("STRATA_EMBED_VRAM"); ev != nullptr && ev[0] == '1') {
            size_t free_b = 0, total_b = 0;
            const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
            void* d = nullptr;
            if (have_free && (uint64_t) free_b > bytes_ + ((uint64_t) 512 << 20) &&
                cudaMalloc(&d, bytes_) == cudaSuccess) {
                if (cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) == cudaSuccess) {
                    std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1: %llu MiB placed in VRAM "
                                         "(%llu MiB were free)\n",
                                 (unsigned long long) (bytes_ >> 20), (unsigned long long) (free_b >> 20));
                    dev_ = d;   // host_ stays null: the destructor frees dev_
                    type_ = (int) t->type;
                    n_embd_ = n_embd;
                    n_vocab_ = n_vocab;
                    return true;
                }
                (void) cudaFree(d);
            }
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1 not taken (%llu MiB free, the table "
                                 "needs %llu MiB plus 512 MiB): kept in mapped host memory\n",
                         (unsigned long long) (have_free ? free_b >> 20 : 0), (unsigned long long) (bytes_ >> 20));
        }
        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
        if (host_err != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d) cudaFree(d);
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                      cudaGetErrorString(host_err) + ", nor place it in VRAM";
                return false;
            }
            std::fprintf(stderr, "strata: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            std::memcpy(host_, gguf.tensor_data(*t), bytes_);
            void* d = nullptr;
#if defined(STRATA_USE_HIP)
            // #325: the Windows HIP stack can refuse the device alias of a mapped allocation (and, when it gives
            // one, it is the host address itself - unified addressing; kernels read it correctly there, a
            // device-to-device copy into it does not land: tests/hip/mapped_alias). The table is only gathered from,
            // so without an alias it goes into VRAM like the unpinnable case above, instead of failing the start.
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                cudaGetLastError();
                d = nullptr;
                if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                    cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d) cudaFree(d);
                    cudaGetLastError();
                    err = "native embedding: no device alias for the mapped table, and no VRAM to copy it into";
                    return false;
                }
                cudaFreeHost(host_);   // the destructor frees dev_ when host_ is null
                host_ = nullptr;
                std::fprintf(stderr, "strata: native embedding: no device alias for the mapped table, kept in VRAM\n");
            }
#else
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
#endif
            dev_ = d;
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace strata::core
