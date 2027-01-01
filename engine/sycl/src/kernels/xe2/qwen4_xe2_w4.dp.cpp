// SPDX-License-Identifier: MIT
// qwen4_xe2_w4.dp.cpp - Wave-4 Intel Arc Pro B70 / B580 (Xe2 / BMG, GRF128, 0 B spills)
// fused LM-head + argmax (`xe2_fused_head_sample`) for Qwen4-35B-A3B (`q4_lite` ONLY).
// NOTE: Include xe2_* headers BEFORE strata/sycl_queue.hpp so Windows <windows.h> macros never collide!
#include "strata/xe2/xe2_gemm2_api.hpp"
#include "strata/xe2/xe2_head.hpp"
#include "strata/xe2/xe2_q5_k.hpp"
#include "strata/xe2/xe2_q6_k.hpp"
#include "strata/xe2/xe2_q8_0.hpp"
#include "strata/xe2/xe2_qwen4_formats.hpp"
#include "strata/xe2/xe2_raw_q4_k.hpp"

#include "strata/kernels/qwen4_xe2_w3.hpp"
#include "strata/sycl_queue.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::kernels {

namespace {

using namespace strata::xe2;

constexpr int kQtQ8_0 = 8;
constexpr int kQtQ4_K = 12;
constexpr int kQtQ5_K = 13;
constexpr int kQtQ6_K = 14;

std::atomic<uint64_t> g_w4_head_hits{0};
std::atomic<uint64_t> g_w4_head_logits_hits{0};

bool env_flag(const char* name, bool def_val) noexcept {
    if (const char* v = std::getenv(name); v != nullptr && v[0] != '\0') return v[0] != '0';
    return def_val;
}

bool is_bmg_stream(void* stream) noexcept {
    if (!stream) return false;
    sycl::queue* q = strata::q_of(stream);
    if (!q || !q->is_in_order()) return false;
    const auto dev = q->get_device();
    return strata::intel_gpu_gen(dev) == strata::IntelGpuGen::Battlemage && !strata::intel_gpu_xe3(dev);
}

template <class F, int T>
struct Qwen4W4HeadKernel {
    static constexpr bool kTogether = true, kStateful = true;
    HeadArgs a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<(uint32_t) head_slm(T)>();
        head_thread<F, T>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)));
    }
};

template <class F>
void launch_head_fmt(sycl::queue& q, const HeadArgs& a) {
    const sycl::nd_range<1> r(
        static_cast<size_t>(head_groups(a.V)) * kHeadThreads,
        static_cast<size_t>(kHeadThreads));
    const int T = head_tokens(a.M);
    q.submit([&](sycl::handler& h) {
        if (T == 8) {
            h.parallel_for(r, Qwen4W4HeadKernel<F, 8>{a});
        } else if constexpr (!IsRaw<F>::value) {
            if (T == 16) h.parallel_for(r, Qwen4W4HeadKernel<F, 16>{a});
            else h.parallel_for(r, Qwen4W4HeadKernel<F, 32>{a});
        } else {
            h.parallel_for(r, Qwen4W4HeadKernel<F, 32>{a});
        }
    });
}

template <class F>
void pack_weights_mt(const uint8_t* gguf, uint8_t* out, int N, int K) {
    const size_t total = packed_bytes<F>(N, K);
    std::memset(out, 0, total);
    const int n_panels = (N + 15) / 16;
    const int nb = K / F::BW;
    const size_t pstride = panel_stride<F>(K);
    const int nt = std::max(1, std::min<int>(8, std::min<int>(n_panels, static_cast<int>(std::thread::hardware_concurrency()))));
    auto work = [=](int p0, int p1) {
        const int r0 = p0 * 16;
        const int r1 = std::min(N, p1 * 16);
        for (int r = r0; r < r1; ++r) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* from = gguf + ((size_t) r * nb + b) * F::BB;
                uint8_t* to = out + (size_t) (r / 16) * pstride + (size_t) (b * F::BW / F::TW) * F::TB;
                F::pack(from, to, r % 16, b * F::BW % F::TW / 32);
            }
        }
    };
    if (nt <= 1) {
        work(0, n_panels);
        return;
    }
    std::vector<std::thread> th;
    th.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
        const int p0 = (n_panels * t) / nt;
        const int p1 = (n_panels * (t + 1)) / nt;
        if (p0 < p1) th.emplace_back(work, p0, p1);
    }
    for (auto& t : th) t.join();
}

struct W4HeadState {
    sycl::queue* q = nullptr;
    int qt = -1;
    int V = 0;
    int K = 0;
    int max_t = 0;
    const void* key_ptr = nullptr;
    const uint8_t* w_use = nullptr;
    uint8_t* w_owned = nullptr;
    uint8_t* d_act = nullptr;
    HeadResult* d_out = nullptr;
    uint8_t* d_work = nullptr;
    size_t work_bytes = 0;
    bool ready = false;

    void release() noexcept {
        if (q) {
            try {
                if (w_owned) sycl::free(w_owned, *q);
                if (d_act) sycl::free(d_act, *q);
                if (d_out) sycl::free(d_out, *q);
                if (d_work) sycl::free(d_work, *q);
            } catch (...) {}
        }
        q = nullptr;
        qt = -1;
        V = K = max_t = 0;
        key_ptr = nullptr;
        w_use = nullptr;
        w_owned = nullptr;
        d_act = nullptr;
        d_out = nullptr;
        d_work = nullptr;
        work_bytes = 0;
        ready = false;
    }
};

std::mutex g_w4_head_mu;
W4HeadState g_w4_head;

}  // namespace

void qwen4_xe2_w4_head_release_internal() noexcept {
    std::lock_guard<std::mutex> lk(g_w4_head_mu);
    g_w4_head.release();
}

void qwen4_xe2_w4_head_get_counts(uint64_t& argmax_hits, uint64_t& logits_hits) noexcept {
    argmax_hits = g_w4_head_hits.load(std::memory_order_relaxed);
    logits_hits = g_w4_head_logits_hits.load(std::memory_order_relaxed);
}

bool qwen4_xe2_w4_head_is_active() noexcept {
    std::lock_guard<std::mutex> lk(g_w4_head_mu);
    return g_w4_head.ready;
}

bool qwen4_xe2_w4_head_enabled(void* stream) noexcept {
    return is_bmg_stream(stream) && env_flag("STRATA_B70_W4_HEAD", true);
}

bool qwen4_xe2_w4_prewarm_head_host(int quant_type, const void* host_gguf, const void* dev_weights,
                                    int V, int K, int max_t, void* stream) noexcept {
    if (!qwen4_xe2_w4_head_enabled(stream) || !dev_weights || V < 1 || K < 256 || (K % 256) != 0) return false;
    if (quant_type != kQtQ6_K && quant_type != kQtQ5_K && quant_type != kQtQ8_0 && quant_type != kQtQ4_K) return false;
    if (quant_type == kQtQ4_K && ((reinterpret_cast<uintptr_t>(dev_weights) & 3u) != 0u)) return false;

    const int cap_t = std::min(std::max(1, max_t), kHeadTokens);
    std::lock_guard<std::mutex> lk(g_w4_head_mu);
    try {
        sycl::queue* q = strata::q_of(stream);
        if (g_w4_head.ready && g_w4_head.q && g_w4_head.q->get_device() == q->get_device() &&
            g_w4_head.q->get_context() == q->get_context() && g_w4_head.qt == quant_type &&
            g_w4_head.key_ptr == dev_weights && g_w4_head.V == V && g_w4_head.K == K && g_w4_head.max_t >= cap_t) {
            return true;
        }
        g_w4_head.release();

        const Act act_t = (quant_type == kQtQ8_0) ? Act::Q8_0 : Act::Q8_K;
        const size_t act_b = act2_bytes(act_t, cap_t, K);
        const size_t work_b = head_work_bytes(cap_t, V, 1);

        const uint8_t* w_use = nullptr;
        uint8_t* w_owned = nullptr;
        if (quant_type == kQtQ4_K) {
            w_use = static_cast<const uint8_t*>(dev_weights);
        } else {
            size_t raw_b = 0, pack_b = 0;
            if (quant_type == kQtQ6_K) {
                raw_b = static_cast<size_t>(V) * static_cast<size_t>(K / Q6_K::BW) * Q6_K::BB;
                pack_b = packed_bytes<Q6_K>(V, K);
            } else if (quant_type == kQtQ5_K) {
                raw_b = static_cast<size_t>(V) * static_cast<size_t>(K / Q5_K::BW) * Q5_K::BB;
                pack_b = packed_bytes<Q5_K>(V, K);
            } else {
                raw_b = static_cast<size_t>(V) * static_cast<size_t>(K / Q8_0::BW) * Q8_0::BB;
                pack_b = packed_bytes<Q8_0>(V, K);
            }
            // Protect tight-VRAM cards (e.g. 12-16 GiB Arc B580) from spending 350-417 MiB on a duplicate
            // packed Q5_K/Q6_K head copy when that VRAM is more valuable for hot expert residency.
            // Zero-extra-VRAM RawQ4_K stays active on all Battlemage cards; packed Q5_K/Q6_K auto-enables
            // on >= 20 GiB cards (B60 24 GiB / B70 32 GiB) unless explicitly forced via STRATA_B70_W4_HEAD=1.
            const size_t total_vram = q->get_device().get_info<sycl::info::device::global_mem_size>();
            const char* env_v = std::getenv("STRATA_B70_W4_HEAD");
            const bool explicit_on = env_v != nullptr && env_v[0] != '\0' && env_v[0] != '0';
            if (!explicit_on && total_vram < (20ull << 30)) {
                return false;
            }
            size_t free_b = 0;
            try {
                if (q->get_device().has(sycl::aspect::ext_intel_free_memory)) {
                    free_b = q->get_device().get_info<sycl::ext::intel::info::device::free_memory>();
                }
            } catch (...) {}
            if (free_b > 0 && free_b < pack_b + act_b + work_b + (512ull << 20)) {
                return false;
            }
            std::vector<uint8_t> h_raw_owned;
            const uint8_t* raw_ptr = static_cast<const uint8_t*>(host_gguf);
            if (!raw_ptr) {
                h_raw_owned.resize(raw_b);
                q->memcpy(h_raw_owned.data(), dev_weights, raw_b).wait();
                raw_ptr = h_raw_owned.data();
            }
            std::vector<uint8_t> h_pack(pack_b);
            if (quant_type == kQtQ6_K) pack_weights_mt<Q6_K>(raw_ptr, h_pack.data(), V, K);
            else if (quant_type == kQtQ5_K) pack_weights_mt<Q5_K>(raw_ptr, h_pack.data(), V, K);
            else pack_weights_mt<Q8_0>(raw_ptr, h_pack.data(), V, K);

            w_owned = sycl::aligned_alloc_device<uint8_t>(64, pack_b, *q);
            if (!w_owned) return false;
            q->memcpy(w_owned, h_pack.data(), pack_b).wait();
            w_use = w_owned;
        }

        uint8_t* d_act = sycl::aligned_alloc_device<uint8_t>(64, act_b, *q);
        HeadResult* d_out = sycl::aligned_alloc_device<HeadResult>(64, 1, *q);
        uint8_t* d_work = sycl::aligned_alloc_device<uint8_t>(64, work_b, *q);
        if (!d_act || !d_out || !d_work) {
            if (w_owned) sycl::free(w_owned, *q);
            if (d_act) sycl::free(d_act, *q);
            if (d_out) sycl::free(d_out, *q);
            if (d_work) sycl::free(d_work, *q);
            return false;
        }
        q->memset(d_out, 0, sizeof(HeadResult));
        q->memset(d_work, 0, kHeadState);
        q->wait();

        g_w4_head.q = q;
        g_w4_head.qt = quant_type;
        g_w4_head.V = V;
        g_w4_head.K = K;
        g_w4_head.max_t = cap_t;
        g_w4_head.key_ptr = dev_weights;
        g_w4_head.w_use = w_use;
        g_w4_head.w_owned = w_owned;
        g_w4_head.d_act = d_act;
        g_w4_head.d_out = d_out;
        g_w4_head.d_work = d_work;
        g_w4_head.work_bytes = work_b;
        g_w4_head.ready = true;

        std::fprintf(stderr, "strata xe2-w4: fused head ready (qt=%d V=%d K=%d max_t=%d)\n",
                     quant_type, V, K, cap_t);
        return true;
    } catch (...) {
        g_w4_head.release();
        return false;
    }
}

void qwen4_xe2_w4_rebind_head_key(const void* old_dev_weights, const void* new_dev_weights) noexcept {
    std::lock_guard<std::mutex> lk(g_w4_head_mu);
    if (g_w4_head.ready && g_w4_head.key_ptr == old_dev_weights) {
        g_w4_head.key_ptr = new_dev_weights;
    }
}

bool qwen4_xe2_w4_head_ready(int quant_type, const void* dev_weights, int V, int K, int M, void* stream) noexcept {
    if (!qwen4_xe2_w4_head_enabled(stream) || M < 1) return false;
    std::lock_guard<std::mutex> lk(g_w4_head_mu);
    sycl::queue* q = strata::q_of(stream);
    return g_w4_head.ready && g_w4_head.q &&
           g_w4_head.q->get_device() == q->get_device() &&
           g_w4_head.q->get_context() == q->get_context() &&
           g_w4_head.qt == quant_type &&
           g_w4_head.key_ptr == dev_weights &&
           g_w4_head.V == V && g_w4_head.K == K && M <= g_w4_head.max_t;
}

static bool run_w4_head_common(const float* x_f32, int M, int32_t* out_ids, float* logits_out, void* stream) noexcept {
    if (!x_f32 || M < 1 || !stream) return false;
    std::lock_guard<std::mutex> lk(g_w4_head_mu);
    try {
        sycl::queue* q = strata::q_of(stream);
        if (!g_w4_head.ready || !g_w4_head.q ||
            g_w4_head.q->get_device() != q->get_device() ||
            g_w4_head.q->get_context() != q->get_context() ||
            M > g_w4_head.max_t) {
            return false;
        }

        if (g_w4_head.qt == kQtQ8_0) quantize2<Q4_0>(*q, ActArgs{x_f32, g_w4_head.d_act, M, g_w4_head.K});
        else quantize2<Q4_K>(*q, ActArgs{x_f32, g_w4_head.d_act, M, g_w4_head.K});

        HeadArgs a{};
        a.w = g_w4_head.w_use;
        a.table = nullptr;
        a.act = g_w4_head.d_act;
        a.M = M;
        a.V = g_w4_head.V;
        a.K = g_w4_head.K;
        a.k = 1;
        a.out = g_w4_head.d_out;
        a.logits = logits_out;
        a.work = g_w4_head.d_work;

        switch (g_w4_head.qt) {
            case kQtQ6_K: launch_head_fmt<Q6_K>(*q, a); break;
            case kQtQ5_K: launch_head_fmt<Q5_K>(*q, a); break;
            case kQtQ8_0: launch_head_fmt<Q8_0>(*q, a); break;
            case kQtQ4_K: launch_head_fmt<RawQ4_K>(*q, a); break;
            default: return false;
        }
        if (out_ids != nullptr) {
            q->memcpy(out_ids, g_w4_head.d_out->token, static_cast<size_t>(M) * sizeof(int32_t));
        }
        if (logits_out != nullptr) g_w4_head_logits_hits.fetch_add(1, std::memory_order_relaxed);
        else g_w4_head_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w4_try_head_argmax(const float* x_f32, int M, int32_t* out_ids, void* stream) noexcept {
    if (!out_ids) return false;
    return run_w4_head_common(x_f32, M, out_ids, nullptr, stream);
}

bool qwen4_xe2_w4_try_head_logits(const float* x_f32, int M, float* logits_out, void* stream) noexcept {
    if (!logits_out) return false;
    return run_w4_head_common(x_f32, M, nullptr, logits_out, stream);
}

}  // namespace strata::kernels
