#include "strata/core/remote_experts.hpp"
#include "strata/core/remote_shm.hpp"
#include "strata/core/device.hpp"   // primary_device() (STRATA_PRIMARY_DEVICE)
#include "strata/core/remote_expert_opt.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int64_t FF = strata::kernels::cpu::FF;
constexpr int64_t CAP = strata::kernels::kWindowMaxT * 10;   // a window's rows x top-10

// Small enough to copy as one pinned buffer per layer. The kernels read the
// individual arrays through pointers into the same device allocation.
struct RemoteMeta {
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count;
};

struct DeviceScope {
    int previous = -1;
    bool ok = false;
    cudaError_t status = cudaSuccess;
    const char* failed_step = nullptr;
    explicit DeviceScope(int device) {
        status = cudaGetDevice(&previous);
        if (status != cudaSuccess) {
            previous = -1;
            failed_step = "cudaGetDevice";
            return;
        }
        status = cudaSetDevice(device);
        if (status != cudaSuccess) {
            failed_step = "cudaSetDevice";
            return;
        }
        ok = true;
    }
    ~DeviceScope() { if (previous >= 0) cudaSetDevice(previous); }
    std::string error(int device) const {
        return std::string("CUDA") + std::to_string(device) + " experts: " +
               (failed_step ? failed_step : "device switch") +
               "(" + std::to_string(device) + ") failed: " + cudaGetErrorString(status) +
               " (CUDA error " + std::to_string((int) status) + ")";
    }
};

bool check(cudaError_t result, const char* what, std::string& err, int device) {
    if (result == cudaSuccess) return true;
    err = "CUDA" + std::to_string(device) + " experts: " + what + ": " + cudaGetErrorString(result);
    return false;
}
} // namespace

RemoteExperts::~RemoteExperts() { close(); }

bool RemoteExperts::preflight(int device, double& free_gib, std::string& err) {
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 0 || device >= count) {
        err = "CUDA" + std::to_string(device) + " experts: CUDA device is not visible";
        return false;
    }
    if (device == primary_device()) {   // the primary may be any visible ordinal; the helper cannot be it
        err = "CUDA" + std::to_string(device) + " experts: the helper cannot be the primary device "
                                                 "(STRATA_PRIMARY_DEVICE)";
        return false;
    }
    // The layer waits for this GPU on the CPU pool's critical path: spin instead of sleeping, whose wake-up
    // costs more than a small expert batch takes (measured: ~0.3 ms per round trip on Windows).  Only possible
    // before the device's context exists, so first thing; STRATA_REMOTE_SPIN=0 keeps the driver's default.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    const char* spin = std::getenv("STRATA_REMOTE_SPIN");
    if (!(spin && spin[0] == '0')) cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
    cudaGetLastError();
#endif
    // HIP has no cudaInitDevice equivalent; retain its default scheduling policy.
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "preflight free memory", err, device)) return false;
    free_gib = (double) free_bytes / 1073741824.0;
    return true;
}

void RemoteExperts::close() {
    if (shm_) close_shm_();
    if (device_ < 0) return;
    DeviceScope scope(device_);
    if (scope.ok) {
        if (stream_) cudaStreamSynchronize(stream_);
        if (read_stream_) cudaStreamSynchronize(read_stream_);
        cache_.close();
        if (d_x_) cudaFree(d_x_);
        if (d_out_) cudaFree(d_out_);
        if (d_q8_) cudaFree(d_q8_);
        if (d_scales_) cudaFree(d_scales_);
        if (d_xr_) cudaFree(d_xr_);
        if (d_scratch_) cudaFree(d_scratch_);
        if (d_meta_) cudaFree(d_meta_);
        if (h_x_) cudaFreeHost(h_x_);
        if (h_out_) cudaFreeHost(h_out_);
        if (h_meta_) cudaFreeHost(h_meta_);
        if (stream_) cudaStreamDestroy(stream_);
        if (read_stream_) cudaStreamDestroy(read_stream_);
    }
    device_ = -1;
    stream_ = nullptr;
    read_stream_ = nullptr;
    h_x_ = h_out_ = d_x_ = d_out_ = nullptr;
    h_meta_ = d_meta_ = nullptr;
    d_q8_ = nullptr;
    d_scales_ = nullptr;
    d_xr_ = nullptr;
    d_sx_ = d_sh_ = nullptr;
    d_scratch_ = nullptr;
    d_start_ = d_dst_ = d_tok_ = d_count_ = nullptr;
    d_ptr_ = nullptr;
    original_row_.clear();
    layers_present_.clear();
}

bool RemoteExperts::open(int device, int slots, int64_t layers, int64_t experts,
                         const std::vector<std::pair<int32_t, int32_t>>& ranked,
                         const ExpertCache& primary, ExpertSource& source,
                         std::vector<uint8_t>& claimed, std::string& err, bool auto_size) {
    close();
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 0 || device >= count || slots <= 0 || ranked.empty() ||
        layers <= 0 || experts <= 0 || claimed.size() != (size_t) layers * (size_t) experts ||
        device == primary_device()) {   // the helper cannot be the primary device (any visible ordinal)
        err = "CUDA" + std::to_string(device) + " experts: need the device, ranked experts and positive slot count";
        return false;
    }
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    device_ = device;
    n_expert_ = experts;
    const auto& lay = strata::kernels::cpu::expert_layout();
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory", err, device)) { close(); return false; }
    uint64_t needed = 0;
    std::vector<std::pair<int32_t, int32_t>> selected;
    selected.reserve((size_t) std::min<int64_t>(slots, layers * experts));
    std::vector<uint8_t> picked(claimed.size(), 0);
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (primary.slot_of(pair.first, pair.second) < 0 && !claimed[index] && !picked[index]) {
#if defined(STRATA_HAVE_Q4S)
            const uint64_t bytes = lay.native ? (lay.blob_bytes(pair.first, pair.second) + 255) / 256 * 256 : lay.max_blob;
#else
            const uint64_t bytes = lay.native ? (lay.blob_bytes(pair.first) + 255) / 256 * 256 : lay.max_blob;
#endif
            if (auto_size && needed + bytes + (512ull << 20) > free_bytes) break;
            selected.push_back(pair);
            needed += bytes;
            picked[index] = 1;
            if ((int) selected.size() >= slots) break;
        }
    }
    if (selected.empty()) {
        err = "CUDA" + std::to_string(device) + (auto_size ? " experts: no unclaimed expert fits with 512 MiB free"
                                                          : " experts: no unclaimed experts remain");
        close(); return false;
    }
    std::vector<int64_t> sizes;
    if (lay.native) {
        sizes.reserve(selected.size());
#if defined(STRATA_HAVE_Q4S)
        for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first, pair.second));
#else
        for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first));
#endif
    }
    // Leave room for the CUDA context, staging and later driver allocations, especially under WDDM.
    if (needed + (512ull << 20) > free_bytes) {
        err = "CUDA" + std::to_string(device) + " experts: slots leave less than 512 MiB free; reduce --expert-cache-device" + std::to_string(device);
        close(); return false;
    }
    const bool cache_ok = lay.native ? cache_.open_sized(sizes, layers, experts, err)
                                     : cache_.open((int64_t) selected.size(), layers, experts,
                                                   (int64_t) lay.max_blob, err);
    if (!cache_ok) { err = "CUDA" + std::to_string(device) + " experts: " + err; close(); return false; }
    for (const auto& pair : selected) {
        const int32_t slot = cache_.admit(pair.first, pair.second);
        const uint8_t* blob = source.blob(pair.first, pair.second);
#if defined(STRATA_HAVE_Q4S)
        if (slot < 0 || !blob || !cache_.fill_slot_blocking(slot, blob, err, (int64_t) lay.blob_bytes(pair.first, pair.second))) {
#else
        if (slot < 0 || !blob || !cache_.fill_slot_blocking(slot, blob, err, (int64_t) lay.blob_bytes(pair.first))) {
#endif
            err = "CUDA" + std::to_string(device) + " experts: " +
                  (err.empty() ? "cache fill failed" : err);
            close(); return false;
        }
    }
    const auto& first = selected.front();
    if (!cache_.verify_slot(cache_.slot_of(first.first, first.second), source.blob(first.first, first.second),
#if defined(STRATA_HAVE_Q4S)
                            err, (int64_t) lay.blob_bytes(first.first, first.second))) {
#else
                            err, (int64_t) lay.blob_bytes(first.first))) {
#endif
        err = "CUDA" + std::to_string(device) + " experts: " + err;
        close(); return false;
    }

    const size_t scratch = std::max<size_t>(
        (size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, H, FF),
        strata::kernels::native_expert_scratch_bytes(CAP, FF));
    const size_t meta_bytes = sizeof(RemoteMeta) + (remote_opt_ ? remote_opt_->metadata_bytes() : 0);
    const bool allocated =
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err, device) &&
        check(cudaHostAlloc((void**) &h_x_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err, device) &&
        check(cudaHostAlloc((void**) &h_out_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err, device) &&
        check(cudaHostAlloc(&h_meta_, meta_bytes, cudaHostAllocPortable), "metadata staging", err, device) &&
        check(cudaMalloc((void**) &d_x_, (size_t) CAP * H * sizeof(float)), "input", err, device) &&
        check(cudaMalloc((void**) &d_out_, (size_t) CAP * H * sizeof(float)), "result", err, device) &&
        check(cudaMalloc((void**) &d_q8_, (size_t) CAP * (H / 32) * 36), "activation", err, device) &&
        check(cudaMalloc((void**) &d_scales_, (size_t) CAP * (H / 32) * sizeof(float)), "activation scales", err, device) &&
        check(cudaMalloc(&d_scratch_, scratch), "scratch", err, device) &&
        check(cudaMalloc(&d_meta_, meta_bytes), "group metadata", err, device) &&
        (!strata::kernels::cpu::hadamard_spec().any() ||
         check(cudaMalloc((void**) &d_xr_, (size_t) CAP * H * sizeof(float)), "rotated input", err, device));
    if (!allocated) { close(); return false; }
    if (!check(cudaStreamCreateWithFlags(&read_stream_, cudaStreamNonBlocking), "cache read stream", err, device)) {
        close();
        return false;
    }
    if (strata::kernels::cpu::hadamard_spec().any()) {   // APR: this device's copies of the sign vectors
        d_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) H), (int) H);
        d_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) FF), (int) FF);
    }
    // Zero-copy: the helper reads its input from, and writes its compact rows into, the pinned host buffers
    // directly - two copies fewer per layer, each of which is a PCIe round trip.  STRATA_REMOTE_ZEROCOPY=0 copies.
    const char* zc = std::getenv("STRATA_REMOTE_ZEROCOPY");
    zero_copy_ = !(zc && zc[0] == '0') &&
                 cudaHostGetDevicePointer((void**) &z_x_, h_x_, 0) == cudaSuccess &&
                 cudaHostGetDevicePointer((void**) &z_out_, h_out_, 0) == cudaSuccess;
    cudaGetLastError();
    auto* meta = (RemoteMeta*) d_meta_;
    d_ptr_ = meta->ptr;
    d_start_ = meta->start;
    d_dst_ = meta->dst;
    d_tok_ = meta->tok;
    d_count_ = &meta->count;
    owned_.resize(CAP);
    layers_present_.assign((size_t) layers, 0);
    group_of_.resize(CAP);
    group_id_.reserve(CAP);
    ptr_.reserve(CAP);
    start_.reserve(CAP + 1);
    dst_.reserve(CAP);
    tok_.reserve(CAP);
    original_row_.reserve(CAP);
    computed_ = 0;
    launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    for (const auto& pair : selected) {
        layers_present_[(size_t) pair.first] = 1;
        claimed[(size_t) pair.first * (size_t) experts + (size_t) pair.second] = 1;
    }
    return true;
}

bool RemoteExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                          int64_t k, const int32_t* kind, const int32_t* primary_res,
                          std::string& err) {
    // cumulative host time in here (staging and launches), reported per request by the driver
    if (shm_) return begin_shm_(layer, x, ids, n_tok, k, kind, primary_res, err);
    struct Timer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } timer{ms_begin_};
    const int64_t n = n_tok * k;
    if (n <= 0 || n > CAP || n_tok > strata::kernels::kWindowMaxT || k != (int) strata::core::kCompiledGeometry.n_expert_used || layer < 0 ||
        (size_t) layer >= layers_present_.size() || device_ < 0) {
        err = "CUDA" + std::to_string(device_) + " experts: invalid layer, routing width or window size";
        return false;
    }
    std::fill(owned_.begin(), owned_.begin() + n, 0);
    group_id_.clear(); ptr_.clear(); start_.clear(); dst_.clear(); tok_.clear(); original_row_.clear();
    if (!layers_present_[(size_t) layer]) return true;
    std::fill(group_of_.begin(), group_of_.begin() + n, -1);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if ((kind && kind[i] != -1) || e < 0 || e >= n_expert_ ||
            (primary_res && primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) e] >= 0)) continue;
        const int32_t slot = cache_.slot_of(layer, e);
        if (slot < 0) continue;
        owned_[(size_t) i] = 1;
        int32_t group = -1;
        for (size_t g = 0; g < group_id_.size(); ++g)
            if (group_id_[g] == e) { group = (int32_t) g; break; }
        if (group < 0) {
            group = (int32_t) group_id_.size();
            group_id_.push_back(e);
            ptr_.push_back((unsigned long long) cache_.device_slot(slot));
        }
        group_of_[(size_t) i] = group;
        ++computed_;
    }
    if (group_id_.empty()) return true;
    for (size_t g = 0; g < group_id_.size(); ++g) {
        start_.push_back((int32_t) dst_.size());
        for (int64_t i = 0; i < n; ++i) if (group_of_[(size_t) i] == (int32_t) g) {
            // The grouped kernels read the activation from `tok`, so their
            // output row can instead be packed densely for the USB4 return.
            original_row_.push_back((int32_t) i);
            dst_.push_back((int32_t) dst_.size());
            tok_.push_back((int32_t) (i / k));
        }
    }
    start_.push_back((int32_t) dst_.size());
    // Private pinned buffers survive until this GPU has consumed them. The CPU
    // pool can write other output rows without a cross-device race.
    std::memcpy(h_x_, x, (size_t) n_tok * H * sizeof(float));
    auto* meta = (RemoteMeta*) h_meta_;
    std::memcpy(meta->ptr, ptr_.data(), ptr_.size() * sizeof(ptr_[0]));
    std::memcpy(meta->start, start_.data(), start_.size() * sizeof(start_[0]));
    std::memcpy(meta->dst, dst_.data(), dst_.size() * sizeof(dst_[0]));
    std::memcpy(meta->tok, tok_.data(), tok_.size() * sizeof(tok_[0]));
    meta->count = (int32_t) group_id_.size();
    const bool reduce = remote_opt_ && remote_opt_->active();
    if (reduce) remote_opt_->prepare(*this, meta + 1);
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    groups_ = (int32_t) group_id_.size();
    const cudaStream_t s = stream_;
    const bool staged =
        (zero_copy_ || check(cudaMemcpyAsync(d_x_, h_x_, (size_t) n_tok * H * sizeof(float), cudaMemcpyHostToDevice, s), "copy input", err, device_)) &&
        check(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(RemoteMeta) + (reduce ? remote_opt_->metadata_bytes() : 0),
                              cudaMemcpyHostToDevice, s), "copy group metadata", err, device_);
    if (!staged) return false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native) {
        const auto& fmt = lay.fmt[(size_t) layer];
        const float* xe = zero_copy_ ? z_x_ : d_x_;
        if (fmt.had_gu) {   // APR: Hadamard-folded gate/up take H (s * x)
            strata::kernels::hadamard_rows(xe, d_xr_, n_tok, H, fmt.had_block, d_sx_, s);
            xe = d_xr_;
        }
        strata::kernels::quantize_q8_1_rows(xe, n_tok, H, d_q8_, s);
        auto L = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
        if (fmt.had_d) { L.had_block = fmt.had_block; L.d_signs = d_sh_; }
        strata::kernels::native_expert_grouped(L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               groups_, (int64_t) dst_.size(), d_q8_, d_scratch_, zero_copy_ && !reduce ? z_out_ : d_out_, s);
    } else {
        strata::kernels::quantize_q8_0_scaled(zero_copy_ ? z_x_ : d_x_, d_q8_, d_scales_, n_tok * H, s);
        strata::kernels::moe_grouped_s2_window(d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               groups_, (int64_t) dst_.size(), d_q8_, d_scales_, d_scratch_, zero_copy_ && !reduce ? z_out_ : d_out_, s,
                                               (int) n_tok);
    }
    const uint64_t compact_bytes = (uint64_t) (reduce ? n_tok : dst_.size()) * H * sizeof(float);
    if (reduce) {
        if (!remote_opt_->reduce(*this, (RemoteMeta*) d_meta_ + 1, err)) return false;
    } else if (!zero_copy_ && !check(cudaMemcpyAsync(h_out_, d_out_, (size_t) compact_bytes, cudaMemcpyDeviceToHost, s),
               "copy results", err, device_)) return false;
    ++launched_layers_;
    returned_bytes_ += compact_bytes;
    full_row_bytes_ += (uint64_t) n * H * sizeof(float);
    return true;
}

bool RemoteExperts::finish(float* out, std::string& err) {
    if (shm_) return finish_shm_(out, err);
    if (group_id_.empty()) return true;
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const auto w0 = std::chrono::steady_clock::now();
    // Spin on the stream like PeerExperts::finish instead of the blocking sync: the layer waits for this helper
    // on the CPU pool's critical path, and a blocking sync's wake-up costs more than the helper's small batch
    // takes - on HIP especially, where the CUDA branch's cudaInitDevice(ScheduleSpin) does not exist and the
    // device keeps its default policy.  STRATA_REMOTE_SPIN=0 keeps the blocking sync (the same switch the CUDA
    // branch reads).
#if defined(STRATA_USE_HIP)   // HIP only: the CUDA branch's cudaInitDevice(ScheduleSpin) already makes the sync spin
    static const bool spin = [] {
        const char* v = std::getenv("STRATA_REMOTE_SPIN");
        return !(v != nullptr && v[0] == '0');
    }();
    if (spin) {
        cudaError_t e;
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
        }
        if (!check(e, "finish", err, device_)) return false;
    } else if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) {
        return false;
    }
#else
    if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) return false;
#endif
    ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    if (remote_opt_ && remote_opt_->active()) { remote_opt_->accumulate(*this); return true; }
    for (size_t i = 0; i < original_row_.size(); ++i)
        std::memcpy(out + (size_t) original_row_[i] * H, h_out_ + i * H, (size_t) H * sizeof(float));
    return true;
}

bool RemoteExperts::copy_cached_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst,
                                      size_t n, uint8_t* hit, std::string& err) {
    std::fill(hit, hit + n, 0);
    if (device_ < 0 || read_stream_ == nullptr || n == 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    std::lock_guard<std::mutex> lock(read_mu_);
    bool queued = false;
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr) continue;
        const int32_t slot = cache_.slot_of(layers[i], experts[i]);
        if (slot < 0) continue;
#if defined(STRATA_HAVE_Q4S)
        const size_t bytes = (size_t) lay.blob_bytes(layers[i], experts[i]);
#else
        const size_t bytes = (size_t) lay.blob_bytes(layers[i]);
#endif
        if (!check(cudaMemcpyAsync(dst[i], cache_.device_slot(slot), bytes, cudaMemcpyDeviceToHost, read_stream_),
                   "cache read", err, device_)) {
            // Nothing may still be writing a caller's buffer when this returns.  If the drain succeeds, the
            // hits queued before the failure are complete and the caller may keep them; if it does not,
            // forget every hit and let the caller refill all of them from its fallback.
            if (cudaStreamSynchronize(read_stream_) != cudaSuccess) std::fill(hit, hit + n, 0);
            return false;
        }
        hit[i] = 1;
        queued = true;
    }
    if (queued && !check(cudaStreamSynchronize(read_stream_), "cache read wait", err, device_)) {
        std::fill(hit, hit + n, 0);   // a failed wait means no copied buffer may be trusted
        return false;
    }
    return true;
}

bool RemotePrefillSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (dst != nullptr && from_helper(layer, expert)) {
        const int32_t l = (int32_t) layer, e = (int32_t) expert;
        uint8_t* d = dst;
        std::string err;
        for (RemoteExperts* h : helpers_) {
            uint8_t got = 0;
            const bool ok = h->copy_cached_blobs(&l, &e, &d, 1, &got, err);
            if (got) {
                helper_blobs_.fetch_add(1, std::memory_order_relaxed);
#if defined(STRATA_HAVE_Q4S)
                helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer, expert),
#else
                helper_bytes_.fetch_add(strata::kernels::cpu::expert_layout().blob_bytes(layer),
#endif
                                        std::memory_order_relaxed);
                return true;
            }
            if (!ok) break;
        }
        warn(err);
    }
    return fallback_.copy_blob(layer, expert, dst);
}

bool RemotePrefillSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if (helpers_.empty() || n == 0) return fallback_.copy_blobs(layers, experts, dst, n);
    thread_local std::vector<int32_t> hl, he;
    thread_local std::vector<uint8_t*> hd;
    thread_local std::vector<size_t> idx;
    thread_local std::vector<uint8_t> got;
    thread_local std::vector<uint8_t> served;
    thread_local std::vector<int32_t> ml, me;
    thread_local std::vector<uint8_t*> md;
    thread_local std::vector<int> which;
    which.assign(n, -1);
    served.assign(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] == nullptr) continue;
        for (size_t k = 0; k < helpers_.size(); ++k)
            if (helpers_[k]->holds(layers[i], experts[i])) { which[i] = (int) k; break; }
    }
    // One stream batch per helper, so several hits pay one wait; the misses go to the file source in one
    // call, which keeps its own batched-read merging for them.
    uint64_t blobs = 0, bytes = 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (size_t k = 0; k < helpers_.size(); ++k) {
        hl.clear(); he.clear(); hd.clear(); idx.clear();
        for (size_t i = 0; i < n; ++i)
            if (which[i] == (int) k) {
                hl.push_back(layers[i]); he.push_back(experts[i]); hd.push_back(dst[i]); idx.push_back(i);
            }
        if (hl.empty()) continue;
        got.assign(hl.size(), 0);
        std::string err;
        if (!helpers_[k]->copy_cached_blobs(hl.data(), he.data(), hd.data(), hl.size(), got.data(), err)) warn(err);
        for (size_t j = 0; j < got.size(); ++j)
            if (got[j]) {
                served[idx[j]] = 1;
                ++blobs;
#if defined(STRATA_HAVE_Q4S)
                bytes += lay.blob_bytes(hl[j], he[j]);
#else
                bytes += lay.blob_bytes(hl[j]);
#endif
            }
    }
    if (blobs != 0) {
        helper_blobs_.fetch_add(blobs, std::memory_order_relaxed);
        helper_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }
    ml.clear(); me.clear(); md.clear();
    for (size_t i = 0; i < n; ++i)
        if (!served[i]) { ml.push_back(layers[i]); me.push_back(experts[i]); md.push_back(dst[i]); }
    if (ml.empty()) return true;
    return fallback_.copy_blobs(ml.data(), me.data(), md.data(), ml.size());
}

void RemotePrefillSource::warn(const std::string& err) {
    if (err.empty() || warned_.exchange(true)) return;
    std::fprintf(stderr, "prefill: a helper cache read failed (%s); the file source fills that blob instead\n",
                 err.c_str());
}

// ================================ --remote-expert-shm: the tier in another process ================================
// The lead keeps the in-process grouping (begin() decides which rows the helper owns and groups them by expert), and hands
// the group table and x over through the shm block of remote_shm.hpp; the helper process (`strata --remote-expert-serve`,
// any vendor's build) maps the experts to its slots, runs the same grouped kernels on x read in place and writes the compact
// rows into the block; finish() copies them into the pinned output rows, as the zero-copy in-process tier does.

namespace rshm {
#if defined(_WIN32)
void* shm_create(const std::string&, uint64_t, std::string& err) { err = "not available on Windows"; return nullptr; }
void* shm_open_existing(const std::string&, uint64_t&, std::string& err) { err = "not available on Windows"; return nullptr; }
void shm_close(void*, uint64_t) {}
void shm_remove(const std::string&) {}
bool pid_alive(int) { return true; }
#else
void* shm_create(const std::string& name, uint64_t bytes, std::string& err) {
    const std::string n = "/" + name;
    shm_unlink(n.c_str());
    const int fd = shm_open(n.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) { err = "shm_open(" + n + "): " + std::strerror(errno); return nullptr; }
    if (ftruncate(fd, (off_t) bytes) != 0) { err = "ftruncate(" + n + "): " + std::strerror(errno); ::close(fd); shm_unlink(n.c_str()); return nullptr; }
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { err = "mmap(" + n + "): " + std::strerror(errno); shm_unlink(n.c_str()); return nullptr; }
    std::memset(p, 0, bytes);
    return p;
}
void* shm_open_existing(const std::string& name, uint64_t& bytes, std::string& err) {
    const std::string n = "/" + name;
    const int fd = shm_open(n.c_str(), O_RDWR, 0);
    if (fd < 0) { err = "shm_open(" + n + "): " + std::strerror(errno) + " (is the helper running?)"; return nullptr; }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < (off_t) sizeof(Hdr)) { err = "shm " + n + ": bad size"; ::close(fd); return nullptr; }
    bytes = (uint64_t) sb.st_size;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { err = "mmap(" + n + "): " + std::strerror(errno); return nullptr; }
    return p;
}
void shm_close(void* p, uint64_t bytes) { if (p) munmap(p, bytes); }
void shm_remove(const std::string& name) { shm_unlink(("/" + name).c_str()); }
bool pid_alive(int pid) { return pid > 0 && (kill(pid, 0) == 0 || errno != ESRCH); }
#endif
}  // namespace rshm

namespace {
inline void spin_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}
double rshm_now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// FNV-1a over what both processes must agree on: geometry, window, and the expert layout (formats and blob sizes)
uint64_t rshm_layout_sig() {
    const auto& lay = strata::kernels::cpu::expert_layout();
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { for (int i = 0; i < 8; ++i) { h ^= (v >> (8 * i)) & 0xffu; h *= 1099511628211ull; } };
    mix((uint64_t) H); mix((uint64_t) FF); mix((uint64_t) lay.native); mix((uint64_t) lay.n_layers); mix((uint64_t) lay.n_expert);
    mix(lay.total);
    for (int64_t l = 0; l < lay.n_layers; ++l) {
        mix(lay.native ? lay.bytes[(size_t) l] : (uint64_t) lay.max_blob);
        if (lay.native) {
            const auto& f = lay.fmt[(size_t) l];
            mix((uint64_t) (uint32_t) f.gu_type); mix((uint64_t) (uint32_t) f.d_type); mix((uint64_t) f.n_embd);
            mix((uint64_t) f.n_ff); mix((uint64_t) f.had_block); mix((uint64_t) f.had_gu); mix((uint64_t) f.had_d);
        }
    }
    return h;
}

uint64_t rshm_blob_bytes(int64_t layer, int64_t expert) {
    const auto& lay = strata::kernels::cpu::expert_layout();
#if defined(STRATA_HAVE_Q4S)
    return lay.blob_bytes(layer, expert);
#else
    (void) expert;
    return lay.blob_bytes(layer);
#endif
}

uint32_t env_u32(const char* name, uint32_t dflt) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? (uint32_t) std::strtoul(v, nullptr, 10) : dflt;
}

#if !defined(_WIN32)
volatile sig_atomic_t g_rshm_stop = 0;
void rshm_on_signal(int) { g_rshm_stop = 1; }
#endif
}  // namespace

const char* RemoteExperts::shm_device() const { return shm_base_ ? ((const rshm::Hdr*) shm_base_)->helper_dev : ""; }
double RemoteExperts::shm_load_s() const { return shm_base_ ? ((const rshm::Hdr*) shm_base_)->load_s : 0.0; }

namespace {
std::string rshm_mark(const std::string& name) { return "/dev/shm/" + name + ".lost"; }
}  // namespace

void RemoteExperts::drop_shm(const std::string& why) {
    if (!shm_ || shm_lost_) return;
    shm_lost_ = true;
    std::fill(shm_held_.begin(), shm_held_.end(), (uint8_t) 0);   // read by the adaptive tier: never resized while it runs
    shm_resident_ = 0;
    if (shm_base_ != nullptr) rshm::hstore(((rshm::Hdr*) shm_base_)->quit, 1);   // a helper that comes back to life ends the session
    if (std::FILE* f = std::fopen(rshm_mark(shm_name_).c_str(), "w"); f != nullptr) {
        std::fprintf(f, "%d\n", shm_helper_pid_);
        std::fclose(f);
    }
    std::fprintf(stderr, "strata: HELPER LOST: %s (%s). This engine goes on without it: its experts are computed on the CPU from RAM, "
                         "and the hot ones move to this card over the next windows; slower, the same model\n", shm_name_.c_str(), why.c_str());
}

bool RemoteExperts::shm_lost(const std::string& name, std::string& why) {
    int mark = 0;
    if (std::FILE* f = std::fopen(rshm_mark(name).c_str(), "r"); f != nullptr) {
        if (std::fscanf(f, "%d", &mark) != 1) mark = -1;
        std::fclose(f);
    }
    uint64_t bytes = 0;
    std::string e;
    void* base = rshm::shm_open_existing(name, bytes, e);
    if (base == nullptr) {
        why = "it stopped while an engine used it";
        return mark != 0;                       // never seen: a wrong name or a helper not started yet, open_shm() says so
    }
    const auto* hd = (const rshm::Hdr*) base;
    const bool ours = bytes >= sizeof(rshm::Hdr) && hd->magic == rshm::kMagic && hd->version == rshm::kVersion;
    const int pid = ours ? (int) hd->helper_pid : 0;
    const bool served = ours && hd->lead_pid != 0, alive = ours && rshm::pid_alive(pid);
    rshm::shm_close(base, bytes);
    if (!ours) return false;
    if (!alive && (served || mark != 0)) { why = "its process " + std::to_string(pid) + " is gone"; return true; }
    if (alive && mark == pid) { why = "its process " + std::to_string(pid) + " stopped answering"; return true; }
    if (alive && mark != 0) (void) std::remove(rshm_mark(name).c_str());   // a new helper
    return false;
}

void RemoteExperts::close_shm_() {
    if (shm_base_ != nullptr) {
        auto* hd = (rshm::Hdr*) shm_base_;
        rshm::hstore(hd->quit, 1);
        rshm::shm_close(shm_base_, shm_size_);
    }
    shm_ = false;
    shm_base_ = nullptr;
    shm_size_ = 0;
    shm_held_.clear();
    shm_resident_ = 0;
    shm_bytes_ = 0;
    layers_present_.clear();
    original_row_.clear();
    group_id_.clear();
}

bool RemoteExperts::open_shm(const std::string& name, int slots, int64_t layers, int64_t experts,
                             const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                             std::vector<uint8_t>& claimed, std::string& err) {
    close();
    const std::string who = "helper " + name + ": ";
    if (slots <= 0 || ranked.empty() || layers <= 0 || experts <= 0 || claimed.size() != (size_t) layers * (size_t) experts) {
        err = who + "need ranked experts and a positive slot count";
        return false;
    }
    uint64_t bytes = 0;
    void* base = rshm::shm_open_existing(name, bytes, err);
    if (base == nullptr) { err = who + err; return false; }
    auto* hd = (rshm::Hdr*) base;
    auto fail = [&](const std::string& why) { err = who + why; rshm::shm_close(base, bytes); return false; };
    if (hd->magic != rshm::kMagic || hd->version != rshm::kVersion || hd->total_bytes != bytes)
        return fail("the shm block is not a version-" + std::to_string(rshm::kVersion) + " expert helper block");
    if (hd->h != (uint32_t) H || hd->ff != (uint32_t) FF || hd->n_layers != (uint32_t) layers || hd->n_expert != (uint32_t) experts)
        return fail("the helper was built for another model geometry");
    if (hd->cap < (uint32_t) CAP || hd->max_t < (uint32_t) strata::kernels::kWindowMaxT)
        return fail("the helper's window (" + std::to_string(hd->max_t) + " rows) is narrower than this engine's (" +
                    std::to_string(strata::kernels::kWindowMaxT) + ")");
    if (hd->layout_sig != rshm_layout_sig()) return fail("the helper loaded another expert layout (another --pack / model)");
    // wait until the helper is between sessions (a previous lead's session ends when its pid is gone)
    const int hpid = (int) hd->helper_pid;
    for (const double t0 = rshm_now_s(); rshm::hload(hd->helper_state) != rshm::ST_IDLE;) {
        if (!rshm::pid_alive(hpid)) return fail("the helper process is gone");
        if (rshm_now_s() - t0 > 120.0) return fail("the helper did not become idle within 120 s (another lead?)");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    // the same choice as open(): ranked pairs the primary does not hold and nothing claimed, as many as the helper's VRAM takes
    const uint64_t budget = hd->helper_free;
    uint64_t needed = 0;
    std::vector<std::pair<int32_t, int32_t>> selected;
    std::vector<uint8_t> picked(claimed.size(), 0);
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (primary.slot_of(pair.first, pair.second) >= 0 || claimed[index] || picked[index]) continue;
        const uint64_t b = (rshm_blob_bytes(pair.first, pair.second) + 255) / 256 * 256;
        if (needed + b > budget) break;
        selected.push_back(pair);
        needed += b;
        picked[index] = 1;
        if ((int) selected.size() >= slots) break;
    }
    if (selected.empty()) return fail("no unclaimed expert fits the helper's " + std::to_string(budget >> 20) + " MiB");
    auto* pairs = (int32_t*) ((uint8_t*) base + hd->off_pairs);
    for (size_t i = 0; i < selected.size(); ++i) { pairs[2 * i] = selected[i].first; pairs[2 * i + 1] = selected[i].second; }
    hd->n_pairs = (uint32_t) selected.size();
#if defined(_WIN32)
    hd->lead_pid = 0;
#else
    hd->lead_pid = (uint32_t) getpid();
#endif
    // a layer-window's rows take well under a millisecond; past this the lead computes them itself (drop_shm), so a limit that is
    // too short costs the helper, never the answer
    hd->timeout_ms = env_u32("STRATA_RSHM_TIMEOUT_MS", 2000);
    hd->helper_err[0] = '\0';
    rshm::hstore(hd->job_seq, 0);
    rshm::hstore(hd->done_seq, 0);
    rshm::hstore(hd->passed_seq, 0);
    rshm::hstore(hd->redo_seq, 0);
    rshm::hstore(hd->quit, 0);
    const uint32_t session = rshm::hload(hd->lead_ready) + 1;
    rshm::hstore(hd->lead_ready, session);
    std::fprintf(stderr, "strata generate: helper %s (%s): %zu experts, %.2f GiB requested; waiting for its upload\n",
                 name.c_str(), hd->helper_dev, selected.size(), (double) needed / 1073741824.0);
    const double load_tmo = (double) env_u32("STRATA_RSHM_LOAD_TIMEOUT_S", 900);
    for (const double t0 = rshm_now_s(); rshm::hload(hd->helper_ready) != session;) {
        if (rshm::hload(hd->helper_state) == rshm::ST_FAILED) return fail(std::string("the helper failed: ") + hd->helper_err);
        if (!rshm::pid_alive(hpid)) return fail("the helper process is gone");
        if (rshm_now_s() - t0 > load_tmo) return fail("the helper did not load its experts within " + std::to_string((int) load_tmo) + " s");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    shm_ = true;
    shm_lost_ = false;
    shm_wait_max_ms_ = 0.0;
    shm_name_ = name;
    shm_base_ = base;
    shm_size_ = bytes;
    shm_helper_pid_ = hpid;
    shm_seq_ = 0;
    shm_timeout_ms_ = hd->timeout_ms;
    n_expert_ = experts;
    shm_resident_ = (int64_t) selected.size();
    shm_bytes_ = hd->shard_bytes;
    shm_held_.assign((size_t) layers * (size_t) experts, 0);
    layers_present_.assign((size_t) layers, 0);
    for (const auto& pair : selected) {
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        shm_held_[index] = 1;
        layers_present_[(size_t) pair.first] = 1;
        claimed[index] = 1;
    }
    owned_.assign(CAP, 0);
    group_of_.resize(CAP);
    group_id_.reserve(CAP);
    start_.reserve(CAP + 1);
    dst_.reserve(CAP);
    tok_.reserve(CAP);
    original_row_.reserve(CAP);
    computed_ = 0;
    launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    return true;
}

bool RemoteExperts::begin_shm_(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                               const int32_t* kind, const int32_t* primary_res, std::string& err) {
    struct Timer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } timer{ms_begin_};
    const int64_t n = n_tok * k;
    if (n <= 0 || n > CAP || n_tok > strata::kernels::kWindowMaxT || k != (int) strata::core::kCompiledGeometry.n_expert_used ||
        layer < 0 || (size_t) layer >= layers_present_.size()) {
        err = "helper experts: invalid layer, routing width or window size";
        return false;
    }
    std::fill(owned_.begin(), owned_.begin() + n, 0);
    group_id_.clear(); start_.clear(); dst_.clear(); tok_.clear(); original_row_.clear();
    if (shm_lost_) return true;   // drop_shm: no row is claimed
    auto* hd = (rshm::Hdr*) shm_base_;
    // v2: every layer-window is a job, so the helper knows each job's layer before it comes; the ring keeps the lead from
    // running more than a ring ahead of the helper's stream
    const uint32_t seq = shm_seq_ + 1;
    if ((int32_t) (seq - rshm::hload(hd->passed_seq)) >= (int32_t) rshm::kRing - 16) {
        const auto g0 = std::chrono::steady_clock::now();
        for (uint32_t it = 1; (int32_t) (seq - rshm::hload(hd->passed_seq)) >= (int32_t) rshm::kRing - 16; ++it) {
            spin_pause();
            if ((it & 0x3fffu) == 0 &&
                (!rshm::pid_alive(shm_helper_pid_) ||
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count() > (double) shm_timeout_ms_)) {
                err = "helper experts: the helper's stream does not move";
                return false;
            }
        }
    }
    auto post_empty = [&] {
        hd->ring[seq & rshm::kRingMask] = -(int32_t) layer - 1;
        shm_seq_ = seq;
        rshm::hstore(hd->job_seq, seq);
        return true;
    };
    if (!layers_present_[(size_t) layer]) return post_empty();
    std::fill(group_of_.begin(), group_of_.begin() + n, -1);
    const uint8_t* held = shm_held_.data() + (size_t) layer * (size_t) n_expert_;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if ((kind && kind[i] != -1) || e < 0 || e >= n_expert_ ||
            (primary_res && primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) e] >= 0)) continue;
        if (!held[e]) continue;
        owned_[(size_t) i] = 1;
        int32_t group = -1;
        for (size_t g = 0; g < group_id_.size(); ++g)
            if (group_id_[g] == e) { group = (int32_t) g; break; }
        if (group < 0) {
            group = (int32_t) group_id_.size();
            group_id_.push_back(e);
        }
        group_of_[(size_t) i] = group;
        ++computed_;
    }
    if (group_id_.empty()) return post_empty();
    for (size_t g = 0; g < group_id_.size(); ++g) {
        start_.push_back((int32_t) dst_.size());
        for (int64_t i = 0; i < n; ++i) if (group_of_[(size_t) i] == (int32_t) g) {
            original_row_.push_back((int32_t) i);
            dst_.push_back((int32_t) dst_.size());
            tok_.push_back((int32_t) (i / k));
        }
    }
    start_.push_back((int32_t) dst_.size());
    uint8_t* base = (uint8_t*) shm_base_;
    void* gt = base + hd->off_groups;
    const uint32_t cap = hd->cap;
    std::memcpy(rshm::Groups::expert(gt, cap), group_id_.data(), group_id_.size() * sizeof(int32_t));
    std::memcpy(rshm::Groups::start(gt, cap), start_.data(), start_.size() * sizeof(int32_t));
    std::memcpy(rshm::Groups::dst(gt, cap), dst_.data(), dst_.size() * sizeof(int32_t));
    std::memcpy(rshm::Groups::tok(gt, cap), tok_.data(), tok_.size() * sizeof(int32_t));
    std::memcpy(base + hd->off_x, x, (size_t) n_tok * H * sizeof(float));
    hd->job.layer = (int32_t) layer;
    hd->job.n_tok = (int32_t) n_tok;
    hd->job.groups = (int32_t) group_id_.size();
    hd->job.rows = (int32_t) dst_.size();
    hd->job.status = 0;
    hd->ring[seq & rshm::kRingMask] = (int32_t) layer;
    shm_seq_ = seq;
    rshm::hstore(hd->job_seq, seq);
    ++launched_layers_;
    returned_bytes_ += (uint64_t) dst_.size() * H * sizeof(float);
    full_row_bytes_ += (uint64_t) n * H * sizeof(float);
    return true;
}

bool RemoteExperts::finish_shm_(float* out, std::string& err) {
    if (group_id_.empty()) return true;
    auto* hd = (rshm::Hdr*) shm_base_;
    const auto w0 = std::chrono::steady_clock::now();
    for (uint32_t it = 1; (int32_t) (rshm::hload(hd->done_seq) - shm_seq_) < 0; ++it) {
        spin_pause();
        if ((it & 0x3fffu) == 0) {
            const double waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
            if (rshm::hload(hd->helper_state) != rshm::ST_SERVING || !rshm::pid_alive(shm_helper_pid_)) {
                err = "helper experts: the helper process left the session";
                return false;
            }
            if (waited > (double) shm_timeout_ms_) {
                err = "helper experts: no answer from the helper within " + std::to_string(shm_timeout_ms_) + " ms";
                return false;
            }
        }
    }
    const double waited_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    ms_wait_ += waited_ms;
    shm_wait_max_ms_ = std::max(shm_wait_max_ms_, waited_ms);
    if (hd->job.status != 0) {
        err = std::string("helper experts: ") + hd->helper_err;
        return false;
    }
    const float* rows = (const float*) ((const uint8_t*) shm_base_ + hd->off_out);
    for (size_t i = 0; i < original_row_.size(); ++i)
        std::memcpy(out + (size_t) original_row_[i] * H, rows + i * H, (size_t) H * sizeof(float));
    return true;
}

// ---- helper side ----

bool RemoteExperts::serve_alloc_(int device, std::string& err) {
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 0 || device >= count) { err = "GPU " + std::to_string(device) + " is not visible"; return false; }
    if (!check(cudaSetDevice(device), "cudaSetDevice", err, device)) return false;
    device_ = device;
    const size_t scratch = std::max<size_t>(
        (size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, H, FF),
        strata::kernels::native_expert_scratch_bytes(CAP, FF));
    const bool allocated =
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err, device) &&
        check(cudaHostAlloc(&h_meta_, sizeof(RemoteMeta), cudaHostAllocPortable | cudaHostAllocMapped), "metadata staging", err, device) &&
        check(cudaMalloc((void**) &d_q8_, (size_t) CAP * (H / 32) * 36), "activation", err, device) &&
        check(cudaMalloc((void**) &d_scales_, (size_t) CAP * (H / 32) * sizeof(float)), "activation scales", err, device) &&
        check(cudaMalloc(&d_scratch_, scratch), "scratch", err, device) &&
        check(cudaMalloc(&d_meta_, sizeof(RemoteMeta)), "group metadata", err, device) &&
        check(cudaMalloc((void**) &d_out_, (size_t) CAP * H * sizeof(float)), "result", err, device) &&
        (!strata::kernels::cpu::hadamard_spec().any() ||
         check(cudaMalloc((void**) &d_xr_, (size_t) CAP * H * sizeof(float)), "rotated input", err, device));
    if (!allocated) return false;
    if (strata::kernels::cpu::hadamard_spec().any()) {
        d_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) H), (int) H);
        d_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) FF), (int) FF);
    }
    // STRATA_RSHM_SIGNAL (default 1): the kernels read the group table from mapped host memory (no DMA per job, whose start
    // latency on the R9700 is most of a small job) and a last kernel publishes the job's completion on the shared line itself
    // (no stream query on the host).  0: the table is copied to the device and the host waits for the stream, as in-process.
    serve_signal_ = env_u32("STRATA_RSHM_SIGNAL", 1) != 0;
    void* z_meta = nullptr;
    if (serve_signal_ && cudaHostGetDevicePointer(&z_meta, h_meta_, 0) != cudaSuccess) { cudaGetLastError(); serve_signal_ = false; }
    auto* meta = (RemoteMeta*) (serve_signal_ ? z_meta : d_meta_);
    d_ptr_ = meta->ptr;
    d_start_ = meta->start;
    d_dst_ = meta->dst;
    d_tok_ = meta->tok;
    d_count_ = &meta->count;
    return true;
}

bool RemoteExperts::serve_load_(const std::vector<std::pair<int32_t, int32_t>>& pairs, ExpertSource& source, int64_t layers,
                                int64_t experts, std::string& err) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    cache_.close();
    layers_present_.assign((size_t) layers, 0);
    n_expert_ = experts;
    bool ok = false;
    if (lay.native) {
        std::vector<int64_t> sizes;
        sizes.reserve(pairs.size());
        for (const auto& pr : pairs) sizes.push_back((int64_t) rshm_blob_bytes(pr.first, pr.second));
        ok = cache_.open_sized(sizes, layers, experts, err);
    } else {
        ok = cache_.open((int64_t) pairs.size(), layers, experts, (int64_t) lay.max_blob, err);
    }
    if (!ok) return false;
    std::vector<int32_t> slot(pairs.size());
    for (size_t i = 0; i < pairs.size(); ++i) {
        slot[i] = cache_.admit(pairs[i].first, pairs[i].second);
        if (slot[i] < 0) { err = "cache admission failed"; return false; }
    }
    // the blobs are assembled from the files on several threads into two pinned staging buffers, and uploaded from one
    // while the other fills
    const size_t stage_bytes = (size_t) env_u32("STRATA_RSHM_STAGE_MIB", 256) << 20;
    const int threads = (int) std::max<uint32_t>(1, env_u32("STRATA_RSHM_LOAD_THREADS", 16));
    uint8_t* stage[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
    bool used[2] = {false, false};
    auto cleanup = [&] {
        for (int b = 0; b < 2; ++b) {
            if (done[b]) { cudaEventSynchronize(done[b]); cudaEventDestroy(done[b]); }
            if (stage[b]) cudaFreeHost(stage[b]);
        }
    };
    for (int b = 0; b < 2; ++b)
        if (!check(cudaHostAlloc((void**) &stage[b], stage_bytes, cudaHostAllocPortable), "load staging", err, device_) ||
            !check(cudaEventCreateWithFlags(&done[b], cudaEventDisableTiming), "load event", err, device_)) { cleanup(); return false; }
    std::atomic<bool> read_ok{true};
    int buf = 0;
    for (size_t at = 0; at < pairs.size();) {
        size_t end = at, fill = 0;
        std::vector<size_t> off;
        while (end < pairs.size()) {
            const size_t b = (size_t) rshm_blob_bytes(pairs[end].first, pairs[end].second);
            if (b > stage_bytes) { err = "one expert is larger than the load staging buffer"; cleanup(); return false; }
            if (fill + b > stage_bytes) break;
            off.push_back(fill);
            fill += (b + 255) / 256 * 256;
            ++end;
        }
        if (used[buf] && !check(cudaEventSynchronize(done[buf]), "load wait", err, device_)) { cleanup(); return false; }
        std::vector<std::thread> pool;
        const size_t cnt = end - at;
        for (int t = 0; t < threads && (size_t) t < cnt; ++t)
            pool.emplace_back([&, t] {
                for (size_t i = (size_t) t; i < cnt; i += (size_t) threads)
                    if (!source.copy_blob(pairs[at + i].first, pairs[at + i].second, stage[buf] + off[i])) read_ok = false;
            });
        for (auto& th : pool) th.join();
        if (!read_ok) { err = "the expert source could not read a blob"; cleanup(); return false; }
        for (size_t i = 0; i < cnt; ++i) {
            const size_t b = (size_t) rshm_blob_bytes(pairs[at + i].first, pairs[at + i].second);
            if (!check(cudaMemcpyAsync(cache_.device_slot(slot[at + i]), stage[buf] + off[i], b, cudaMemcpyHostToDevice, stream_),
                       "expert upload", err, device_)) { cleanup(); return false; }
        }
        if (!check(cudaEventRecord(done[buf], stream_), "load record", err, device_)) { cleanup(); return false; }
        used[buf] = true;
        buf ^= 1;
        at = end;
    }
    cleanup();
    if (!check(cudaStreamSynchronize(stream_), "load finish", err, device_)) return false;
    // one slot read back and compared, as open() does
    {
        const auto& first = pairs.front();
        std::vector<uint8_t> blob((size_t) rshm_blob_bytes(first.first, first.second));
        if (!source.copy_blob(first.first, first.second, blob.data()) ||
            !cache_.verify_slot(cache_.slot_of(first.first, first.second), blob.data(), err, (int64_t) blob.size())) {
            if (err.empty()) err = "the expert source could not read a blob";
            return false;
        }
    }
    for (const auto& pr : pairs) layers_present_[(size_t) pr.first] = 1;
    return true;
}

bool RemoteExperts::serve_job_(void* hp, uint32_t seq, std::string& err, cudaStream_t s, bool wait) {
    auto* hd = (rshm::Hdr*) hp;
    const rshm::Job j = hd->job;
    const uint32_t cap = hd->cap;
    if (j.layer < 0 || (size_t) j.layer >= layers_present_.size() || j.n_tok < 1 || j.n_tok > (int32_t) hd->max_t ||
        j.groups < 1 || j.groups > (int32_t) CAP || j.rows < j.groups || j.rows > (int32_t) CAP) {
        err = "invalid job (layer " + std::to_string(j.layer) + ", " + std::to_string(j.n_tok) + " tokens, " +
              std::to_string(j.groups) + " groups, " + std::to_string(j.rows) + " rows)";
        return false;
    }
    void* gt = (uint8_t*) hp + hd->off_groups;
    const int32_t* ge = rshm::Groups::expert(gt, cap);
    auto* meta = (RemoteMeta*) h_meta_;
    for (int32_t g = 0; g < j.groups; ++g) {
        const int32_t sl = cache_.slot_of(j.layer, ge[g]);
        if (sl < 0) { err = "expert " + std::to_string(ge[g]) + " of layer " + std::to_string(j.layer) + " is not held here"; return false; }
        meta->ptr[g] = (unsigned long long) cache_.device_slot(sl);
    }
    std::memcpy(meta->start, rshm::Groups::start(gt, cap), (size_t) (j.groups + 1) * sizeof(int32_t));
    std::memcpy(meta->dst, rshm::Groups::dst(gt, cap), (size_t) j.rows * sizeof(int32_t));
    std::memcpy(meta->tok, rshm::Groups::tok(gt, cap), (size_t) j.rows * sizeof(int32_t));
    meta->count = j.groups;
    const auto p0 = std::chrono::steady_clock::now();
    if (!serve_signal_ &&
        !check(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(RemoteMeta), cudaMemcpyHostToDevice, s), "copy group metadata", err, device_))
        return false;
    const auto p1 = std::chrono::steady_clock::now();
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native) {
        const auto& fmt = lay.fmt[(size_t) j.layer];
        const float* xe = z_shm_x_;
        if (fmt.had_gu) {
            strata::kernels::hadamard_rows(xe, d_xr_, j.n_tok, H, fmt.had_block, d_sx_, s);
            xe = d_xr_;
        }
        strata::kernels::quantize_q8_1_rows(xe, j.n_tok, H, d_q8_, s);
        auto L = strata::kernels::native_expert_layout(fmt.gu_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
        if (fmt.had_d) { L.had_block = fmt.had_block; L.d_signs = d_sh_; }
        strata::kernels::native_expert_grouped(L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_, j.groups, (int64_t) j.rows, d_q8_,
                                               d_scratch_, z_shm_out_, s);
    } else {
        strata::kernels::quantize_q8_0_scaled(z_shm_x_, d_q8_, d_scales_, (int64_t) j.n_tok * H, s);
        strata::kernels::moe_grouped_s2_window(d_ptr_, d_start_, d_count_, d_dst_, d_tok_, j.groups, (int64_t) j.rows, d_q8_,
                                               d_scales_, d_scratch_, z_shm_out_, s, (int) j.n_tok);
    }
    const auto p2 = std::chrono::steady_clock::now();
    cudaError_t e;
    if (serve_signal_ && !wait) {   // the stream publishes done_seq itself; the host only checks that everything was queued
        e = rshm::signal_async(z_shm_done_, seq, s);
        prof_us_[0] += std::chrono::duration<double, std::micro>(p1 - p0).count();
        prof_us_[1] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - p1).count();
        return check(e, "expert kernels", err, device_);
    }
    while ((e = cudaStreamQuery(s)) == cudaErrorNotReady) spin_pause();
    const auto p3 = std::chrono::steady_clock::now();
    prof_us_[0] += std::chrono::duration<double, std::micro>(p1 - p0).count();
    prof_us_[1] += std::chrono::duration<double, std::micro>(p2 - p1).count();
    prof_us_[2] += std::chrono::duration<double, std::micro>(p3 - p2).count();
    return check(e, "expert kernels", err, device_);
}

// STRATA_RSHM_PIPE (default 1): each job's kernels are queued before the job comes - a one-block kernel waits for it inside the
// GPU (no launch latency once the lead posts it), fills the group table from the block, the grouped kernels run with device
// counts, and a last kernel publishes done.  The layer format of a queued job is predicted (the jobs are the layers in order); a
// job of another format, or with more groups than the queued kernels' grid, is published on redo_seq and this host runs it on a
// second stream the classic way.
bool RemoteExperts::pipe_setup_(void* hp, int64_t layers, int64_t experts, std::string& err) {
    pipe_ = false;
    if (env_u32("STRATA_RSHM_PIPE", 1) == 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native) return true;
    class_of_.assign((size_t) layers, -1);
    class_L_.clear();
    std::vector<int64_t> keys;
    for (int64_t l = 0; l < layers; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        if (f.had_gu || f.had_d) return true;   // Hadamard-folded layers: the classic path only
        const int64_t key = ((int64_t) f.gu_type << 48) ^ ((int64_t) f.d_type << 32) ^ (f.n_embd << 16) ^ f.n_ff;
        int c = -1;
        for (size_t i = 0; i < keys.size(); ++i) if (keys[i] == key) c = (int) i;
        if (c < 0) {
            c = (int) keys.size();
            keys.push_back(key);
            class_L_.push_back(strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff));
        }
        class_of_[(size_t) l] = c;
    }
    auto* hd = (rshm::Hdr*) hp;
    uint8_t* base = (uint8_t*) hp;
    void* z = nullptr;
    auto map = [&](void* host, void** dev) { return cudaHostGetDevicePointer(dev, host, 0) == cudaSuccess; };
    rshm::PipeView v{};
    bool ok = map(&hd->job_seq.v, &z); v.job_seq = (const uint32_t*) z;
    ok = ok && map(&hd->cancel.v, &z); v.cancel = (const uint32_t*) z;
    ok = ok && map(hd->ring, &z); v.ring = (const int32_t*) z;
    ok = ok && map(&hd->job, &z); v.job = (const rshm::Job*) z;
    ok = ok && map(base + hd->off_groups, &z); v.groups = (const int32_t*) z;
    ok = ok && map(&hd->done_seq.v, &z); v.done = (uint32_t*) z;
    ok = ok && map(&hd->passed_seq.v, &z); v.passed = (uint32_t*) z;
    ok = ok && map(&hd->redo_seq.v, &z); v.redo = (uint32_t*) z;
    v.cap = hd->cap;
    if (!ok) { cudaGetLastError(); err = "cannot map the block for the queued kernels"; return false; }
    pv_ = v;
    if (!check(cudaMalloc((void**) &d_class_of_, (size_t) layers * sizeof(int32_t)), "layer formats", err, device_) ||
        !check(cudaMemcpy(d_class_of_, class_of_.data(), (size_t) layers * sizeof(int32_t), cudaMemcpyHostToDevice), "layer formats", err, device_) ||
        !check(cudaMalloc((void**) &d_slot_ptr_, (size_t) layers * (size_t) experts * sizeof(unsigned long long)), "slot table", err, device_) ||
        !check(cudaMalloc(&d_pmeta_, sizeof(RemoteMeta)), "queued group table", err, device_) ||
        !check(cudaMalloc((void**) &d_skip_, rshm::kRing * sizeof(uint32_t)), "queued job states", err, device_) ||
        !check(cudaStreamCreateWithFlags(&stream2_, cudaStreamNonBlocking), "redo stream", err, device_))
        return false;
    pipe_ = true;
    return true;
}

bool RemoteExperts::pipe_slots_(int64_t layers, int64_t experts, std::string& err) {
    if (!pipe_) return true;
    std::vector<unsigned long long> t((size_t) layers * (size_t) experts, 0ull);
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t e = 0; e < experts; ++e) {
            const int32_t sl = cache_.slot_of(l, (int32_t) e);
            if (sl >= 0) t[(size_t) l * (size_t) experts + (size_t) e] = (unsigned long long) cache_.device_slot(sl);
        }
    return check(cudaMemcpy(d_slot_ptr_, t.data(), t.size() * sizeof(t[0]), cudaMemcpyHostToDevice), "slot table", err, device_);
}

std::pair<uint64_t, uint64_t> RemoteExperts::serve_pipe_(void* hp, int lead, uint32_t session, std::string& err) {
    // The next job's wait-and-take kernel and its activation quantization are always queued ahead, so the GPU is already running
    // when the lead posts it.  This host thread watches job_seq too and, the moment a job is posted, queues its grouped kernels
    // for that job's layer format (read from the block, no prediction) and the completion kernel, then the next job's head.
    auto* hd = (rshm::Hdr*) hp;
    auto* pm = (RemoteMeta*) d_pmeta_;
    const rshm::PipeMeta meta{pm->ptr, pm->start, pm->dst, pm->tok, &pm->count};
    const int64_t max_t = (int64_t) hd->max_t;
    const int64_t layers = (int64_t) class_of_.size();
    uint64_t jobs = 0, empty = 0;
    auto head = [&](uint32_t n) -> bool {   // wait + take + quantize for job n
        if (!check(rshm::take_async(pv_, n, -1, (int32_t) CAP, d_slot_ptr_, d_class_of_, (int32_t) n_expert_, meta,
                                    d_skip_ + (n & rshm::kRingMask), stream_), "queued take", err, device_)) return false;
        strata::kernels::quantize_q8_1_rows(z_shm_x_, max_t, H, d_q8_, stream_);
        return true;
    };
    uint32_t cur = 1, last_redo = rshm::hload(hd->redo_seq);
    bool alive = head(cur);
    auto t_act = std::chrono::steady_clock::now();
    for (uint32_t it = 1; alive && !g_rshm_stop && err.empty(); ++it) {
        const uint32_t rd = rshm::hload(hd->redo_seq);
        if (rd != last_redo) {   // a job the take kernel refused (an expert not held here, a bad table): the classic way, on stream 2
            last_redo = rd;
            while ((int32_t) (rshm::hload(hd->passed_seq) - rd) < 0 && !g_rshm_stop) spin_pause();
            std::string jerr;
            const bool jok = serve_job_(hp, rd, jerr, stream2_, true);
            if (!jok) {
                std::snprintf(hd->helper_err, sizeof hd->helper_err, "%s", jerr.c_str());
                std::fprintf(stderr, "strata --remote-expert-serve: job %u: %s\n", rd, jerr.c_str());
            }
            hd->job.status = jok ? 0 : 1;
            rshm::hstore(hd->done_seq, rd);
            continue;
        }
        const uint32_t js = rshm::hload(hd->job_seq);
        if ((int32_t) (js - cur) >= 0) {
            const int32_t r = hd->ring[cur & rshm::kRingMask];
            if (r >= 0 && r < layers) {
                const int32_t groups = hd->job.groups, rows = hd->job.rows;
                strata::kernels::native_expert_grouped(class_L_[(size_t) class_of_[(size_t) r]], meta.ptr, meta.start, meta.count, meta.dst,
                                                       meta.tok, std::max(1, std::min<int32_t>(groups, (int32_t) CAP)),
                                                       std::max(1, std::min<int32_t>(rows, (int32_t) CAP)), d_q8_, d_scratch_, z_shm_out_,
                                                       stream_);
                ++jobs;
            } else {
                ++empty;
            }
            if (!check(rshm::give_async(pv_, cur, d_skip_ + (cur & rshm::kRingMask), stream_), "queued give", err, device_)) break;
            ++cur;
            if (!head(cur)) break;
            t_act = std::chrono::steady_clock::now();
            continue;
        }
        if ((it & 0x3ffu) == 0 &&
            (rshm::hload(hd->quit) != 0 || !rshm::pid_alive(lead) || rshm::hload(hd->lead_ready) != session)) alive = false;
        if (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_act).count() > 20000.0)
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        else
            spin_pause();
    }
    rshm::hstore(hd->cancel, 1);   // the queued head ends without publishing done
    cudaStreamSynchronize(stream_);
    cudaGetLastError();
    rshm::hstore(hd->cancel, 0);
    return {jobs, empty};
}

int RemoteExperts::serve_shm_main(int argc, char** argv) {
#if defined(_WIN32)
    (void) argc; (void) argv;
    std::fprintf(stderr, "--remote-expert-serve is not available on Windows\n");
    return 2;
#else
    std::string name, pack, native;
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--remote-expert-serve") name = next();
        else if (a == "--pack") pack = next();
        else if (a == "--native") native = next();
        else if (a == "--device") device = std::atoi(next().c_str());
        else { std::fprintf(stderr, "strata --remote-expert-serve: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (name.empty() || pack.empty()) {
        std::fprintf(stderr, "usage: strata --remote-expert-serve NAME --pack DIR [--native GGUF] [--device N]\n");
        return 2;
    }
    const auto& g = strata::core::kCompiledGeometry;
    std::string err;
    if (!strata::kernels::cpu::expert_layout_load(pack, g.n_layers, g.n_expert, err)) {
        std::fprintf(stderr, "strata --remote-expert-serve: %s\n", err.c_str());
        return 1;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
        const auto& f = lay.fmt[(size_t) l];
        if (!strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)) {
            std::fprintf(stderr, "strata --remote-expert-serve: layer %lld's expert formats have no GPU kernels here\n", (long long) l);
            return 1;
        }
    }
    FileExpertSource src;
    if (!native.empty()) src.set_gguf(native);
    if (!src.open(pack, g.n_layers, g.n_expert, err)) {
        std::fprintf(stderr, "strata --remote-expert-serve: %s\n", err.c_str());
        return 1;
    }
    // Read the experts unbuffered (O_DIRECT): through the file cache, the ~30 GiB this process uploads once would push the lead's
    // page-cache-backed data out of RAM - its PLE table (--ple-io ram without a memlock grant) was measured at 16 of 26.8 GiB
    // resident after a helper load, and the lead's prompt reads and decode slowed down (20K prompt 5.5 -> 12.7 s).
    // STRATA_RSHM_BUFFERED=1 reads through the file cache.
    if (env_u32("STRATA_RSHM_BUFFERED", 0) == 0) {
        std::string why;
        const bool ub = src.set_unbuffered(0, why, true);
        std::fprintf(stderr, "strata --remote-expert-serve: the experts are read %s (%s)\n", ub ? "unbuffered" : "through the file cache",
                     why.c_str());
    }
    RemoteExperts helper;
    if (!helper.serve_alloc_(device, err)) {
        std::fprintf(stderr, "strata --remote-expert-serve: %s\n", err.c_str());
        return 1;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);
    size_t free_b = 0, total_b = 0;
    if (!check(cudaMemGetInfo(&free_b, &total_b), "free memory", err, device)) {
        std::fprintf(stderr, "strata --remote-expert-serve: %s\n", err.c_str());
        return 1;
    }
    const uint64_t reserve = (uint64_t) env_u32("STRATA_RSHM_RESERVE_MIB", 512) << 20;
    const uint64_t offer = free_b > reserve ? free_b - reserve : 0;
    const uint32_t max_t = (uint32_t) strata::kernels::kWindowMaxT;
    const rshm::Layout L = rshm::layout((uint32_t) g.n_layers, (uint32_t) g.n_expert, (uint32_t) CAP, max_t, (uint32_t) H);
    void* base = rshm::shm_create(name, L.total, err);
    if (base == nullptr) { std::fprintf(stderr, "strata --remote-expert-serve: %s\n", err.c_str()); return 1; }
    auto* hd = (rshm::Hdr*) base;
    hd->total_bytes = L.total;
    hd->helper_pid = (uint32_t) getpid();
    hd->cap = (uint32_t) CAP;
    hd->max_t = max_t;
    hd->h = (uint32_t) H;
    hd->ff = (uint32_t) FF;
    hd->n_layers = (uint32_t) g.n_layers;
    hd->n_expert = (uint32_t) g.n_expert;
    hd->layout_sig = rshm_layout_sig();
    hd->helper_free = offer;
    std::snprintf(hd->helper_dev, sizeof hd->helper_dev, "%s", prop.name);
    hd->off_pairs = L.off_pairs;
    hd->off_groups = L.off_groups;
    hd->off_x = L.off_x;
    hd->off_out = L.off_out;
    // the GPU reads x and writes the result rows in place
    if (!check(cudaHostRegister(base, L.total, cudaHostRegisterMapped | cudaHostRegisterPortable), "register the shm block", err, device) ||
        !check(cudaHostGetDevicePointer((void**) &helper.z_shm_x_, (uint8_t*) base + L.off_x, 0), "map x", err, device) ||
        !check(cudaHostGetDevicePointer((void**) &helper.z_shm_out_, (uint8_t*) base + L.off_out, 0), "map the result rows", err, device) ||
        !check(cudaHostGetDevicePointer((void**) &helper.z_shm_done_, &hd->done_seq.v, 0), "map the done line", err, device)) {
        std::fprintf(stderr, "strata --remote-expert-serve: %s\n", err.c_str());
        rshm::shm_remove(name);
        return 1;
    }
    if (!helper.pipe_setup_(base, g.n_layers, g.n_expert, err)) {
        std::fprintf(stderr, "strata --remote-expert-serve: %s\n", err.c_str());
        rshm::shm_remove(name);
        return 1;
    }
    hd->version = rshm::kVersion;
    __atomic_store_n(&hd->magic, rshm::kMagic, __ATOMIC_RELEASE);
    signal(SIGTERM, rshm_on_signal);
    signal(SIGINT, rshm_on_signal);
    signal(SIGHUP, rshm_on_signal);
    if (const char* c = std::getenv("STRATA_RSHM_CPU"); c != nullptr && c[0] != '\0') {   // pin the serving thread
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(std::atoi(c), &set);
        sched_setaffinity(0, sizeof set, &set);
    }
    rshm::hstore(hd->helper_state, rshm::ST_IDLE);
    std::fprintf(stderr, "strata --remote-expert-serve: %s on GPU %d (%s): %.2f GiB VRAM offered for experts, window %u rows, %s; /dev/shm/%s\n",
                 name.c_str(), device, prop.name, (double) offer / 1073741824.0, max_t,
                 helper.pipe_ ? "jobs taken by queued kernels" : "jobs launched per layer", name.c_str());
    const uint32_t spin_us = env_u32("STRATA_RSHM_SPIN_US", 20000);
    std::vector<std::pair<int32_t, int32_t>> loaded;
    uint32_t seen = rshm::hload(hd->lead_ready);
    while (!g_rshm_stop) {
        const uint32_t ls = rshm::hload(hd->lead_ready);
        if (ls == seen) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
        seen = ls;
        rshm::hstore(hd->helper_state, rshm::ST_LOADING);
        const int lead = (int) hd->lead_pid;
        std::vector<std::pair<int32_t, int32_t>> pairs(hd->n_pairs);
        const auto* pp = (const int32_t*) ((const uint8_t*) base + L.off_pairs);
        bool valid = hd->n_pairs > 0 && (uint64_t) hd->n_pairs <= (uint64_t) g.n_layers * (uint64_t) g.n_expert;
        for (size_t i = 0; valid && i < pairs.size(); ++i) {
            pairs[i] = {pp[2 * i], pp[2 * i + 1]};
            valid = pairs[i].first >= 0 && pairs[i].first < g.n_layers && pairs[i].second >= 0 && pairs[i].second < g.n_expert;
        }
        const double t0 = rshm_now_s();
        bool ok = valid;
        const bool reuse = valid && pairs == loaded;
        if (!valid) err = "the lead's pair list is invalid";
        else if (!reuse) {
            loaded.clear();
            ok = helper.serve_load_(pairs, src, g.n_layers, g.n_expert, err) && helper.pipe_slots_(g.n_layers, g.n_expert, err);
            if (ok) loaded = pairs;
        }
        if (!ok) {
            std::snprintf(hd->helper_err, sizeof hd->helper_err, "%s", err.c_str());
            std::fprintf(stderr, "strata --remote-expert-serve: session %u: %s\n", ls, err.c_str());
            rshm::hstore(hd->helper_state, rshm::ST_FAILED);
            while (!g_rshm_stop && rshm::pid_alive(lead) && rshm::hload(hd->quit) == 0 && rshm::hload(hd->lead_ready) == ls)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            rshm::hstore(hd->helper_state, rshm::ST_IDLE);
            continue;
        }
        hd->shard_bytes = (uint64_t) helper.cache_.bytes();
        hd->helper_experts = (uint32_t) pairs.size();
        hd->load_s = (float) (rshm_now_s() - t0);
        std::fprintf(stderr, "strata --remote-expert-serve: session %u (lead pid %d): %zu experts, %.2f GiB, %s in %.1f s\n", ls, lead,
                     pairs.size(), (double) hd->shard_bytes / 1073741824.0, reuse ? "kept" : "loaded", hd->load_s);
        rshm::hstore(hd->helper_state, rshm::ST_SERVING);
        rshm::hstore(hd->helper_ready, ls);
        uint32_t last = 0;
        uint64_t jobs = 0;
        double busy_s = 0;
        auto t_last = std::chrono::steady_clock::now();
        if (helper.pipe_) {
            std::string perr;
            const auto r = helper.serve_pipe_(hd, lead, ls, perr);
            if (!perr.empty()) std::fprintf(stderr, "strata --remote-expert-serve: %s\n", perr.c_str());
            std::fprintf(stderr, "strata --remote-expert-serve: session %u ended: %llu jobs through the queued kernels, %llu layer-windows "
                                 "with no rows here\n", ls, (unsigned long long) r.first,
                         (unsigned long long) r.second);
            rshm::hstore(hd->helper_state, rshm::ST_IDLE);
            continue;
        }
        for (uint32_t it = 1; !g_rshm_stop; ++it) {
            const uint32_t js = rshm::hload(hd->job_seq);
            if (js != last && hd->ring[js & rshm::kRingMask] < 0) {   // no rows here: nothing to compute, the lead does not wait
                last = js;
                rshm::hstore(hd->done_seq, js);
                rshm::hstore(hd->passed_seq, js);
                continue;
            }
            if (js != last) {
                const auto j0 = std::chrono::steady_clock::now();
                std::string jerr;
                const bool jok = helper.serve_job_(hd, js, jerr, helper.stream_, false);
                if (!jok) {
                    std::snprintf(hd->helper_err, sizeof hd->helper_err, "%s", jerr.c_str());
                    std::fprintf(stderr, "strata --remote-expert-serve: job %u: %s\n", js, jerr.c_str());
                }
                hd->job.status = jok ? 0 : 1;
                last = js;
                if (!jok || !helper.serve_signal_) rshm::hstore(hd->done_seq, js);   // else the stream publishes it
                rshm::hstore(hd->passed_seq, js);
                t_last = std::chrono::steady_clock::now();
                busy_s += std::chrono::duration<double>(t_last - j0).count();
                ++jobs;
                continue;
            }
            if ((it & 0xfffu) == 0) {
                if (rshm::hload(hd->quit) != 0 || !rshm::pid_alive(lead) || rshm::hload(hd->lead_ready) != ls) break;
            }
            if (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_last).count() > (double) spin_us)
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            else
                spin_pause();
        }
        std::fprintf(stderr, "strata --remote-expert-serve: session %u ended: %llu jobs, %.1f s on the GPU side (per job: %.1f us metadata "
                             "copy, %.1f us launches, %.1f us waiting for the kernels)\n", ls, (unsigned long long) jobs, busy_s,
                     helper.prof_us_[0] / (double) std::max<uint64_t>(jobs, 1), helper.prof_us_[1] / (double) std::max<uint64_t>(jobs, 1),
                     helper.prof_us_[2] / (double) std::max<uint64_t>(jobs, 1));
        helper.prof_us_[0] = helper.prof_us_[1] = helper.prof_us_[2] = 0;
        rshm::hstore(hd->helper_state, rshm::ST_IDLE);
    }
    cudaHostUnregister(base);
    rshm::shm_remove(name);
    rshm::shm_close(base, L.total);
    std::fprintf(stderr, "strata --remote-expert-serve: stopped\n");
    return 0;
#endif
}
} // namespace strata::core
