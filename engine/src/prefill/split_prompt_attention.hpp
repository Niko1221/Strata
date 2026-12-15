#pragma once

// The split KV pools and their page maps stay on the cards that decode them.
// Only the new rows and the primary indexer's selections cross the host bridge.
#include <cstdio>
#include <cstdlib>
#include "strata/core/layer.hpp"
#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "strata/core/split_kv_ops.hpp"
#include "strata/core/ep2_policy.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#endif

namespace strata::prefill {

#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
cudaError_t split_copy_rows(void*, int, const void*, int, int, int, bool, bool, cudaStream_t);
cudaError_t split_identity(int32_t*, int, const int32_t*, int, cudaStream_t);
#endif

class SplitPromptAttention {
public:
#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    static bool enabled(const core::QsaState& st) {
        const auto* kv = st.ep2_kv;
        return st.kv_external && kv && !kv->p2p && kv->rank[0] && kv->rank[1] &&
               core::tp_partition(core::kCompiledGeometry, 2).valid &&
               core::split_kv_format_supported(st) && core::split_kv_format_supported(*kv->rank[0]) &&
               core::split_kv_format_supported(*kv->rank[1]) &&
               kv->rank[0]->kv_mode == kv->rank[1]->kv_mode;
    }

    SplitPromptAttention() = default;
    SplitPromptAttention(const SplitPromptAttention&) = delete;
    SplitPromptAttention& operator=(const SplitPromptAttention&) = delete;
    ~SplitPromptAttention() {
        if (device_ < 0) return;
        {
            core::OnDevice on(device_);
            if (remote_) cudaStreamSynchronize(remote_);
            for (auto& slot : slots_) {
                if (slot.received) cudaEventDestroy(slot.received);
                if (slot.buf) cudaFree(slot.buf);
            }
            if (scratch_) cudaFree(scratch_);
            if (remote_) cudaStreamDestroy(remote_);
        }
        core::OnDevice on(primary_);
        for (auto& slot : slots_) {
            if (slot.sent) cudaEventDestroy(slot.sent);
            if (slot.local) cudaFree(slot.local);
            if (slot.host) cudaFreeHost(slot.host);
        }
    }

    template<class Buffers>
    bool append(const core::QsaState& st, const core::ModelGeometry& g, Buffers& m, int64_t rows, std::string& err) {
        using namespace kernels;
        const auto& kv = *st.ep2_kv;
        const auto sh = core::qsa_shapes(core::ep2_half_geometry(g));
        const int w = (int) (sh.n_head_kv * sh.head_dim);
        if (!prepare(kv, sh, m.cap, err)) return false;
        for (int64_t t = 0; t < rows; t += batch) {
            auto& slot = slots_[(t / batch) % 2];
            const int n = (int) std::min(batch, rows - t);
            auto* steps = m.steps_dev + t * kStepCount;
            auto* k = m.Kc + t * 2 * w;
            auto* v = m.Vc + t * 2 * w;
            const size_t bytes = 2 * n * w * sizeof(float);
            const size_t positions = n * qsa_step_bytes();
            auto pack = [&](int offset) {
                return check(split_copy_rows(slot.local, w, k + offset, 2*w, w, int(n), false, false, m.cs), err) &&
                       check(split_copy_rows(slot.local + n*w, w, v + offset, 2*w, w, int(n), false, false, m.cs), err);
            };
            if (t >= 2 * batch && !check(cudaStreamWaitEvent(m.cs, slot.received, 0), err)) return false;
            if (!pack(w) ||
                !check(cudaMemcpyAsync(slot.host, slot.local, bytes, cudaMemcpyDeviceToHost, m.cs), err) ||
                !check(cudaMemcpyAsync(slot.host + bytes, steps, positions, cudaMemcpyDeviceToHost, m.cs), err) ||
                !check(cudaEventRecord(slot.sent, m.cs), err)) return false;
            {
                core::OnDevice on(device_);
                if (!upload(slot, bytes + positions, err)) return false;
                core::qsa_kv_append_steps(*kv.rank[1], reinterpret_cast<int32_t*>(slot.buf + 2*n*w),
                                          slot.buf, slot.buf + n*w, n, sh, remote_);
                if (!check(cudaEventRecord(slot.received, remote_), err)) return false;
            }
            if (!pack(0)) return false;
            core::qsa_kv_append_steps(*kv.rank[0], steps, slot.local, slot.local + n*w, n, sh, m.cs);
        }
        // The last event also covers earlier appends on the same remote stream.
        return !rows || check(cudaStreamWaitEvent(m.cs, slots_[((rows-1)/batch)%2].received, 0), err);
    }

    template<class Buffers>
    bool attend(const core::QsaState& st, const core::ModelGeometry& g, Buffers& m, int64_t rows,
                int64_t start, bool old_attn, std::string& err) {
        using namespace kernels;
        const auto& kv = *st.ep2_kv;
        const auto gh = core::ep2_half_geometry(g);
        const auto sh = core::qsa_shapes(gh);
        const int w = int(sh.n_head * sh.head_dim);
        const size_t pitch = w * (half_ ? sizeof(uint16_t) : sizeof(float));
        // A selection consists of whole indexer blocks and possibly a partial tail.
        const int64_t pages = (m.cap + sh.page_size - 1) / sh.page_size + 1;
        const int64_t slots = std::min(kv.rank[0]->n_slots, kv.rank[1]->n_slots);
        for (int64_t t = 0; t < rows; t += batch) {
            const int64_t n = std::min(batch, rows - t);
            // Before the prefix exceeds the window even disjoint selections
            // cannot name more than the pages written so far. Afterwards use
            // the worst case for a group of rows with no pages in common.
            const bool fits = start + t + n <= slots * sh.page_size;
            const int64_t tile = kv.rank[0]->kv_mode == 1 && !fits ? std::min(n, slots / pages) : n;
            if (tile <= 0) { err = "prefill: split KV window cannot hold one selection"; return false; }
            auto* steps = m.steps_dev + t * kStepCount;
            auto* ids = m.sel_ids + t * m.cap;
            auto* q = m.q + t * 2 * w;
            auto* out = m.attn + t * 2 * w;
            auto& slot = slots_[(t / batch) % 2];
            if (!finish(slot, w, m.cs, err)) return false;
            const bool identity = start + t + n <= m.cap &&
                                  qsa_selection_width(start + t + n, sh) == start + t + n;
            const size_t plane = n * pitch, selection = identity ? 0 : n * m.cap * sizeof(int32_t);
            // The pending fp16 gate has room for one compact fp32 half.
            auto* left = reinterpret_cast<float*>(m.attn_h);
            if (!check(split_copy_rows(slot.local, w, q+w, 2*w, w, int(n), half_, false, m.cs), err) ||
                !check(cudaMemcpyAsync(slot.host, slot.local, plane, cudaMemcpyDeviceToHost, m.cs), err) ||
                !check(cudaMemcpyAsync(slot.host + plane, steps, n * qsa_step_bytes(), cudaMemcpyDeviceToHost, m.cs), err) ||
                (selection && !check(cudaMemcpyAsync(slot.host + plane + n * qsa_step_bytes(), ids, selection,
                                                      cudaMemcpyDeviceToHost, m.cs), err)) ||
                !check(cudaEventRecord(slot.sent, m.cs), err) ||
                !check(split_copy_rows(left, w, q, 2*w, w, int(n), false, false, m.cs), err)) return false;
            auto attention = [&](const core::QsaState& rank, const float* query, const int32_t* sel, const int32_t* pos,
                                 float* scratch, float* result, cudaStream_t stream) {
                const auto pools = core::qsa_attn_pools(rank);
                for (int64_t i = 0; i < n; i += tile) {
                    const int64_t count = std::min(tile, n - i);
                    const auto* pick = sel + i * m.cap;
                    const auto* step = pos + i * kStepCount;
                    // Finish reading these pages before the clock sweep can evict them.
                    core::qsa_kv_resolve(rank, gh, pick, step, count, m.cap, stream);
                    if (old_attn || !qsa_prompt_attn_batch(query + i * w, pools, pick, step, m.cap, sh,
                                                           result + i * w, count, stream)) {
                        const int64_t limit = std::min(scratch_rows, m.attn_batch);
                        for (int64_t j = 0; j < count; j += limit)
                            qsa_decode_attn_batch(query + (i + j) * w, pools, pick + j * m.cap,
                                                  step + j * kStepCount, m.cap, sh, scratch, result + (i + j) * w,
                                                  std::min(limit, count - j), stream);
                    }
                }
            };
            {
                core::OnDevice on(device_);
                const size_t bytes = plane + selection + n * qsa_step_bytes();
                if (!upload(slot, bytes, err)) return false;
                auto* pos = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(slot.buf) + plane);
                auto* pick = pos + n * kStepCount;
                auto* result = slot.buf + data_words_;
                auto* query = half_ ? result + batch*w : slot.buf;
                if (identity && !check(split_identity(pick, int(m.cap), pos, int(n), remote_), err)) return false;
                if (half_ && !check(split_copy_rows(query, w, slot.buf, w, w, int(n), false, true, remote_), err)) return false;
                attention(*kv.rank[1], query, pick, pos, scratch_, result, remote_);
                if (half_ && !check(split_copy_rows(slot.buf, w, result, w, w, int(n), true, false, remote_), err)) return false;
                if (!check(cudaMemcpyAsync(slot.host, half_ ? slot.buf : result, plane, cudaMemcpyDeviceToHost, remote_), err) ||
                    !check(cudaEventRecord(slot.received, remote_), err)) return false;
            }
            slot.out = out + w;
            slot.rows = int(n);
            attention(*kv.rank[0], left, ids, steps, m.attn_scratch, q, m.cs);
            if (!check(split_copy_rows(out, 2*w, q, w, w, int(n), false, false, m.cs), err)) return false;
        }
        for (auto& slot : slots_) if (!finish(slot, w, m.cs, err)) return false;
        return true;
    }

private:
    static constexpr int64_t batch = 256, scratch_rows = 16;
    struct Slot {
        cudaEvent_t sent = nullptr, received = nullptr;
        float *local = nullptr, *buf = nullptr, *out = nullptr;
        uint8_t* host = nullptr;
        int rows = 0;
    } slots_[2];
    int device_ = -1, primary_ = -1;
    cudaStream_t remote_ = nullptr;
    float* scratch_ = nullptr;
    bool half_ = false;
    size_t data_words_ = 0;

    // Delay the return wait until reuse, allowing another batch in flight.
    bool finish(Slot& slot, int w, cudaStream_t cs, std::string& err) {
        if (!slot.rows) return true;
        const size_t bytes = slot.rows * w * (half_ ? sizeof(uint16_t) : sizeof(float));
        if (!check(cudaStreamWaitEvent(cs, slot.received, 0), err) ||
            !check(cudaMemcpyAsync(slot.local, slot.host, bytes, cudaMemcpyHostToDevice, cs), err) ||
            !check(split_copy_rows(slot.out, 2*w, slot.local, w, w, slot.rows, false, half_, cs), err)) return false;
        slot.rows = 0;
        return true;
    }

    static bool check(cudaError_t status, std::string& err) {
        if (status == cudaSuccess) return true;
        err = std::string("prefill: split KV attention: ") + cudaGetErrorString(status);
        return false;
    }
    bool upload(Slot& slot, size_t bytes, std::string& err) {
        return check(cudaStreamWaitEvent(remote_, slot.sent, 0), err) &&
               check(cudaMemcpyAsync(slot.buf, slot.host, bytes, cudaMemcpyHostToDevice, remote_), err);
    }
    bool prepare(const core::Ep2KvSplit& kv, const kernels::QsaShapes& sh, int64_t cap, std::string& err) {
        if (scratch_) return true;
        if (sh.page_size != sh.idx_block) {
            err = "prefill: split KV page and index block sizes differ";
            return false;
        }
        auto flag = [](const char* name) {
            const char* v = std::getenv(name);
            return v && *v && *v != '0';
        };
        half_ = !flag("STRATA_DETERMINISTIC") && !flag("STRATA_SPLIT_ATTN_FP32");
        primary_ = kv.dev[0];
        device_ = kv.dev[1];
        const int64_t width = sh.n_head * sh.head_dim;
        const int64_t local = std::max(width, 2 * sh.n_head_kv * sh.head_dim);
        data_words_ = batch * (std::max(local, width + cap) + kernels::kStepCount);
        for (auto& slot : slots_) {
            if (!check(cudaHostAlloc((void**)&slot.host, data_words_ * sizeof(float), cudaHostAllocPortable), err) ||
                !check(cudaEventCreateWithFlags(&slot.sent, cudaEventDisableTiming), err) ||
                !check(cudaMalloc((void**)&slot.local, batch * local * sizeof(float)), err)) return false;
        }
        core::OnDevice on(device_);
        if (!check(cudaStreamCreateWithFlags(&remote_, cudaStreamNonBlocking), err)) return false;
        const size_t words = data_words_ + batch * width * (half_ ? 2 : 1);
        for (auto& slot : slots_) {
            if (!check(cudaEventCreateWithFlags(&slot.received, cudaEventDisableTiming), err) ||
                !check(cudaMalloc((void**)&slot.buf, words * sizeof(float)), err)) return false;
        }
        const size_t work = scratch_rows * kernels::qsa_decode_attn_scratch_floats(cap, sh);
        if (!check(cudaMalloc((void**)&scratch_, work * sizeof(float)), err)) return false;
        std::fprintf(stderr, "strata prefill: rank-local split attention (%lld slots, %s, %s bridge)\n",
                     (long long) kv.rank[0]->n_slots, kv.rank[0]->kv_mode == 1 ? "streamed" : "resident",
                     half_ ? "FP16" : "FP32");
        return true;
    }
#else
    static constexpr bool enabled(const core::QsaState&) { return false; }
    template<class... Args> bool append(Args&&...) { return false; }
    template<class... Args> bool attend(Args&&...) { return false; }
#endif
};

}  // namespace strata::prefill
