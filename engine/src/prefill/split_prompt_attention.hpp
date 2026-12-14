#pragma once

// The split KV pools and their page maps stay on the cards that decode them.
// Only the new rows and the primary indexer's selections cross the host bridge.
#include <cstdio>
#include "strata/core/layer.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/ep2_policy.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

namespace strata::prefill {

class SplitPromptAttention {
public:
#if defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    static bool enabled(const core::QsaState& st) {
        const auto* kv = st.ep2_kv;
        return core::kCompiledGeometry.n_head == 16 && core::kCompiledGeometry.n_head_kv == 2 &&
               st.kv_external && st.kv_int8 && !kernels::kv_fp8_enabled() && kv && !kv->p2p &&
               kv->rank[0] && kv->rank[1] && kv->rank[0]->kv_mode == kv->rank[1]->kv_mode &&
               (kv->rank[0]->kv_mode == 0 || kv->rank[0]->kv_mode == 1);
    }

    SplitPromptAttention() = default;
    SplitPromptAttention(const SplitPromptAttention&) = delete;
    SplitPromptAttention& operator=(const SplitPromptAttention&) = delete;
    ~SplitPromptAttention() {
        if (sent_) cudaEventDestroy(sent_);
        core::OnDevice on(device_);
        if (remote_) cudaStreamSynchronize(remote_);
        if (received_) cudaEventDestroy(received_);
        if (remote_) cudaStreamDestroy(remote_);
        if (buf_) cudaFree(buf_);
        if (pinned_) cudaFreeHost(pinned_);
    }

    template<class Buffers>
    bool append(const core::QsaState& st, const core::ModelGeometry& g, Buffers& m, int64_t rows, std::string& err) {
        using namespace kernels;
        const auto& kv = *st.ep2_kv;
        const auto sh = core::qsa_shapes(core::ep2_half_geometry(g));
        const int w = (int) (sh.n_head_kv * sh.head_dim);
        if (!prepare(kv, sh, m.cap, err)) return false;
        if (st.kv_rot) {
            fwht256_inplace_cuda(m.Kc, rows * g.n_head_kv, m.cs);
            fwht256_inplace_cuda(m.Vc, rows * g.n_head_kv, m.cs);
        }
        for (int64_t t = 0; t < rows; t += batch) {
            const int n = (int) std::min(batch, rows - t);
            auto* steps = m.steps_dev + t * kStepCount;
            auto* k = m.Kc + t * 2 * w;
            auto* v = m.Vc + t * 2 * w;
            auto add = [&](const core::QsaState& rank, const int32_t* pos, const float* keys, const float* values,
                           int stride, cudaStream_t stream) {
                kv_append_q8_steps(rank.k_q, rank.v_q, rank.k_scale, rank.v_scale, rank.page_table, pos,
                                   kStepCount, keys, values, stride, n, sh, stream, rank.host.present() ? &rank.host : nullptr);
            };
            add(*kv.rank[0], steps, k, v, 2 * w, m.cs);
            // The second head of each row and its position form one contiguous upload.
            auto* host = pinned_ ? pinned_ : kv.stage_bounce;
            const size_t pitch = w * sizeof(float), plane = n * pitch, positions = n * qsa_step_bytes();
            if (!check(cudaMemcpy2DAsync(host, pitch, k + w, 2 * pitch, pitch, n, cudaMemcpyDeviceToHost, m.cs), err) ||
                !check(cudaMemcpy2DAsync(host + plane, pitch, v + w, 2 * pitch, pitch, n, cudaMemcpyDeviceToHost, m.cs), err) ||
                !check(cudaMemcpyAsync(host + 2 * plane, steps, positions, cudaMemcpyDeviceToHost, m.cs), err) ||
                !check(cudaEventRecord(sent_, m.cs), err)) return false;
            {
                core::OnDevice on(device_);
                if (!upload(host, 2 * plane + positions, err)) return false;
                add(*kv.rank[1], reinterpret_cast<int32_t*>(buf_ + 2 * n * w), buf_, buf_ + n * w, w, remote_);
                if (!check(cudaEventRecord(received_, remote_), err)) return false;
            }
            // Also covers KVA state-only visits, which never reach attention.
            if (!check(cudaStreamWaitEvent(m.cs, received_, 0), err)) return false;
        }
        return true;
    }

    template<class Buffers>
    bool attend(const core::QsaState& st, const core::ModelGeometry& g, Buffers& m, int64_t rows,
                int64_t start, bool old_attn, std::string& err) {
        using namespace kernels;
        const auto& kv = *st.ep2_kv;
        const auto gh = core::ep2_half_geometry(g);
        const auto sh = core::qsa_shapes(gh);
        const int64_t w = sh.n_head * sh.head_dim;
        const size_t pitch = w * sizeof(float);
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
            auto* host = pinned_ ? pinned_ : kv.stage_bounce;
            const size_t plane = n * pitch, selection = n * m.cap * sizeof(int32_t);
            // The pending fp16 gate output has room for one fp32 half. Once the
            // queries are packed the source is free for rank 0's compact result.
            auto* left = reinterpret_cast<float*>(m.attn_h);
            if (!check(cudaMemcpy2DAsync(left, pitch, q, 2 * pitch, pitch, n, cudaMemcpyDeviceToDevice, m.cs), err) ||
                !check(cudaMemcpy2DAsync(host, pitch, q + w, 2 * pitch, pitch, n, cudaMemcpyDeviceToHost, m.cs), err) ||
                !check(cudaMemcpyAsync(host + plane, ids, selection, cudaMemcpyDeviceToHost, m.cs), err) ||
                !check(cudaMemcpyAsync(host + plane + selection, steps, n * qsa_step_bytes(), cudaMemcpyDeviceToHost, m.cs), err) ||
                !check(cudaEventRecord(sent_, m.cs), err)) return false;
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
                if (!upload(host, bytes, err)) return false;
                auto* pick = reinterpret_cast<int32_t*>(buf_ + n * w);
                auto* result = scratch_ - batch * w;   // aligned even for odd row counts
                attention(*kv.rank[1], buf_, pick, pick + n * m.cap, scratch_, result, remote_);
                if (!check(cudaMemcpyAsync(host, result, plane, cudaMemcpyDeviceToHost, remote_), err) ||
                    !check(cudaEventRecord(received_, remote_), err)) return false;
            }
            attention(*kv.rank[0], left, ids, steps, m.attn_scratch, q, m.cs);
            if (!check(cudaMemcpy2DAsync(out, 2 * pitch, q, pitch, pitch, n, cudaMemcpyDeviceToDevice, m.cs), err) ||
                !check(cudaStreamWaitEvent(m.cs, received_, 0), err) ||
                !check(cudaMemcpy2DAsync(out + w, 2 * pitch, host, pitch, pitch, n, cudaMemcpyHostToDevice, m.cs), err))
                return false;
        }
        return true;
    }

private:
    static constexpr int64_t batch = 256, scratch_rows = 16;
    int device_ = -1;
    cudaStream_t remote_ = nullptr;
    cudaEvent_t sent_ = nullptr, received_ = nullptr;
    float *buf_ = nullptr, *scratch_ = nullptr;
    uint8_t* pinned_ = nullptr;

    static bool check(cudaError_t status, std::string& err) {
        if (status == cudaSuccess) return true;
        err = std::string("prefill: split KV attention: ") + cudaGetErrorString(status);
        return false;
    }
    bool upload(const void* host, size_t bytes, std::string& err) {
        return check(cudaStreamWaitEvent(remote_, sent_, 0), err) &&
               check(cudaMemcpyAsync(buf_, host, bytes, cudaMemcpyHostToDevice, remote_), err);
    }
    bool prepare(const core::Ep2KvSplit& kv, const kernels::QsaShapes& sh, int64_t cap, std::string& err) {
        if (scratch_) return true;
        const int64_t width = sh.n_head * sh.head_dim;
        const size_t words = batch * (width + cap + kernels::kStepCount);
        if ((kv.stage_bounce && kv.stage_bounce_bytes < words * sizeof(float)) || sh.page_size != sh.idx_block ||
            width < 2 * sh.n_head_kv * sh.head_dim) {
            err = "prefill: split KV staging buffer or geometry mismatch";
            return false;
        }
        // Streamed caches already provide portable pinned storage. Resident
        // caches need only a single transfer batch, independent of context.
        if (!kv.stage_bounce &&
            !check(cudaHostAlloc((void**) &pinned_, words * sizeof(float), cudaHostAllocPortable), err)) return false;
        if (!check(cudaEventCreateWithFlags(&sent_, cudaEventDisableTiming), err)) return false;
        device_ = kv.dev[1];
        core::OnDevice on(device_);
        const size_t data = words + batch * width;
        const size_t work = scratch_rows * kernels::qsa_decode_attn_scratch_floats(cap, sh);
        if (!check(cudaStreamCreateWithFlags(&remote_, cudaStreamNonBlocking), err) ||
            !check(cudaEventCreateWithFlags(&received_, cudaEventDisableTiming), err) ||
            !check(cudaMalloc((void**) &buf_, (data + work) * sizeof(float)), err)) return false;
        scratch_ = buf_ + data;
        std::fprintf(stderr, "strata prefill: rank-local split INT8 attention (%lld slots, %s)\n",
                     (long long) kv.rank[0]->n_slots, kv.rank[0]->kv_mode == 1 ? "streamed" : "resident");
        return true;
    }
#else
    static constexpr bool enabled(const core::QsaState&) { return false; }
    template<class... Args> bool append(Args&&...) { return false; }
    template<class... Args> bool attend(Args&&...) { return false; }
#endif
};

}  // namespace strata::prefill
