// SPDX-License-Identifier: MIT
// qwen4_xe2_w4_moep.dp.cpp - Wave-4 Intel Arc Pro B70 / B580 (Xe2 / BMG, GRF128, 0 B spills)
// single-launch raw-GGUF prompt MoE (`xe2_prompt_moe_gemm`) for Qwen4-35B-A3B (`q4_lite` ONLY).
// NOTE: Include xe2_* headers BEFORE strata/sycl_queue.hpp so Windows <windows.h> macros never collide!
#include "strata/xe2/xe2_gemm2_api.hpp"
#include "strata/xe2/xe2_prompt_moe_api.hpp"
#include "strata/xe2/xe2_qwen4_formats.hpp"

#include "strata/kernels/qwen4_xe2_w3.hpp"
#include "strata/sycl_queue.hpp"

// Pull Strata's own IQ codebook tables privately for F::make_table() upload (zero exported symbols).
namespace {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#undef GGML_COMMON_IMPL_CPP
}  // namespace

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace strata::xe2 {
namespace {

template <class F, class FD>
struct PromptMoeKernel {
    static constexpr bool kTogether = true;
    MoepArgs a;
    Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        moep_worker<F, FD>(a, static_cast<int>(it.get_local_id(0)), slm);
    }
};

template <class R>
struct PromptRouteKernel {
    static constexpr bool kTogether = true;
    MoepRoute a;
    Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        moep_route_thread<R>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), slm);
    }
};

}  // namespace

template <class F, class FD>
sycl::event prompt_moe(sycl::queue& q, const MoepLayer* layer, const std::vector<sycl::event>& deps, int workers) {
    if (!layer) throw std::invalid_argument("xe2 prompt_moe: no layer");
    MoepArgs a{layer, workers, 0};
    if (a.workers <= 0)
        a.workers = 2 * std::max(1, static_cast<int>(q.get_device().get_info<sycl::info::device::max_compute_units>()) / 8);
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(a.workers) * kMoepThreads, kMoepThreads),
                       PromptMoeKernel<F, FD>{a, Slm::of(h, kMoepSlm)});
    });
}

template <class R>
sycl::event prompt_route(sycl::queue& q, const MoepRoute& route, const std::vector<sycl::event>& deps) {
    MoepRoute a = route;
    if (a.M < 1 || a.E < 16 || a.E > kRouterExperts || a.E % 16 || a.top < 1 || a.top > kMoepTop || a.top > a.E)
        throw std::invalid_argument("xe2 prompt_route: invalid E/top");
    if (!a.logits || !a.plan || !a.state)
        throw std::invalid_argument("xe2 prompt_route: buffer missing");
    a.parts = moep_route_parts<R>(a.E);
    const size_t groups = static_cast<size_t>(MoepLayout{a.M, a.E, a.top}.blocks()) * a.parts;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(groups * kRouterThreads, kRouterThreads),
                       PromptRouteKernel<R>{a, Slm::of(h, kMoepRouteSlm)});
    });
}

template sycl::event prompt_route<Given>(sycl::queue&, const MoepRoute&, const std::vector<sycl::event>&);
template sycl::event prompt_moe<RawQ4_K, RawQ4_K>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);
template sycl::event prompt_moe<RawQ4_K, RawIQ4_NL_Q4>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);
template sycl::event prompt_moe<RawIQ4_XS_Q4, RawQ4_K>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);
template sycl::event prompt_moe<RawIQ4_XS_Q4, RawIQ4_XS_Q4>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);
template sycl::event prompt_moe<RawIQ4_NL_Q4, RawIQ4_NL_Q4>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);
template sycl::event prompt_moe<RawIQ2_XS, RawIQ2_XS>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);
template sycl::event prompt_moe<RawIQ2_XS, RawQ4_K>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);
template sycl::event prompt_moe<RawIQ3_XXS, RawIQ3_XXS>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);
template sycl::event prompt_moe<RawIQ3_XXS, RawQ4_K>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);
template sycl::event prompt_moe<RawIQ3_S, RawIQ3_S>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);
template sycl::event prompt_moe<RawIQ3_S, RawIQ4_NL_Q4>(sycl::queue&, const MoepLayer*, const std::vector<sycl::event>&, int);

}  // namespace strata::xe2

namespace strata::kernels {
namespace {

using namespace strata::xe2;

constexpr int kQtQ4K    = 12;
constexpr int kQtIQ2XS  = 17;
constexpr int kQtIQ3XXS = 18;
constexpr int kQtIQ4NL  = 20;
constexpr int kQtIQ3S   = 21;
constexpr int kQtIQ4XS  = 23;

std::atomic<uint64_t> g_w4_moep_hits{0};
std::atomic<uint64_t> g_w4_moep_gave_up{0};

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

struct MoepIqTables {
    uint8_t* iq2_xs = nullptr;
    uint8_t* iq3_xxs = nullptr;
    uint8_t* iq3_s = nullptr;

    void release(sycl::queue& q) noexcept {
        try {
            if (iq2_xs) { sycl::free(iq2_xs, q); iq2_xs = nullptr; }
            if (iq3_xxs) { sycl::free(iq3_xxs, q); iq3_xxs = nullptr; }
            if (iq3_s) { sycl::free(iq3_s, q); iq3_s = nullptr; }
        } catch (...) {}
    }

    template <class F, class GridT>
    static uint8_t* upload_table(sycl::queue& q, const GridT* grid) {
        std::vector<uint8_t> host(F::TABLE, 0);
        F::make_table(host.data(), grid);
        auto* dev = sycl::aligned_alloc_device<uint8_t>(64, F::TABLE, q);
        if (!dev) return nullptr;
        q.memcpy(dev, host.data(), F::TABLE).wait();
        return dev;
    }

    const uint8_t* table_for(sycl::queue& q, int qt) {
        switch (qt) {
            case kQtIQ2XS:  if (!iq2_xs) iq2_xs = upload_table<IQ2_XS>(q, iq2xs_grid); return iq2_xs;
            case kQtIQ3XXS: if (!iq3_xxs) iq3_xxs = upload_table<IQ3_XXS>(q, iq3xxs_grid); return iq3_xxs;
            case kQtIQ3S:   if (!iq3_s) iq3_s = upload_table<IQ3_S>(q, iq3s_grid); return iq3_s;
            default: return nullptr;
        }
    }
};

struct DeviceW4Moep {
    sycl::device dev;
    sycl::context ctx;
    std::unique_ptr<sycl::queue> own_q;
    int cores = 1;
    size_t l2_bytes = 0;

    int cap_m = 0;
    int cap_e = 0;
    int cap_top = 0;
    int cap_d = 0;
    int cap_h = 0;

    MoepIqTables tables;
    uint8_t* d_plan = nullptr;
    size_t d_plan_bytes = 0;
    uint8_t* d_work = nullptr;
    size_t d_work_bytes = 0;
    uint32_t* d_state = nullptr;
    size_t d_state_bytes = 0;
    uint32_t* d_route_state = nullptr;
    size_t d_route_state_bytes = 0;
    static constexpr int kExpRing = 64;
    Moe3Expert* d_experts = nullptr;
    Moe3Expert* h_experts_ring = nullptr;
    uint32_t* h_gave_up = nullptr;
    int exp_ring_idx = 0;
    int d_experts_cap = 0;
    MoepLayer* d_layer = nullptr;
    int32_t* d_count = nullptr;

    void release() noexcept {
        if (own_q) {
            try {
                if (d_plan) sycl::free(d_plan, *own_q);
                if (d_work) sycl::free(d_work, *own_q);
                if (d_state) sycl::free(d_state, *own_q);
                if (d_route_state) sycl::free(d_route_state, *own_q);
                if (d_experts) sycl::free(d_experts, *own_q);
                if (h_experts_ring) sycl::free(h_experts_ring, *own_q);
                if (h_gave_up) sycl::free(h_gave_up, *own_q);
                if (d_layer) sycl::free(d_layer, *own_q);
                if (d_count) sycl::free(d_count, *own_q);
            } catch (...) {}
            tables.release(*own_q);
            own_q.reset();
        }
        d_plan = nullptr; d_plan_bytes = 0;
        d_work = nullptr; d_work_bytes = 0;
        d_state = nullptr; d_state_bytes = 0;
        d_route_state = nullptr; d_route_state_bytes = 0;
        d_experts = nullptr; h_experts_ring = nullptr; h_gave_up = nullptr; exp_ring_idx = 0; d_experts_cap = 0;
        d_layer = nullptr; d_count = nullptr;
        cap_m = cap_e = cap_top = cap_d = cap_h = 0;
    }

    uint32_t read_gave_up() noexcept {
        return h_gave_up ? h_gave_up[0] : 0u;
    }
};

std::mutex g_w4_moep_mu;
std::vector<DeviceW4Moep> g_w4_moep_devs;

DeviceW4Moep& moep_dev_for(sycl::queue& q) {
    const sycl::device dev = q.get_device();
    const sycl::context ctx = q.get_context();
    for (auto& d : g_w4_moep_devs) {
        if (d.dev == dev && d.ctx == ctx && d.own_q) return d;
    }
    DeviceW4Moep fresh;
    fresh.dev = dev;
    fresh.ctx = ctx;
    fresh.own_q = std::make_unique<sycl::queue>(ctx, dev, sycl::property::queue::in_order{});
    fresh.cores = std::max(1, static_cast<int>(dev.get_info<sycl::info::device::max_compute_units>()) / 8);
    try {
        fresh.l2_bytes = dev.get_info<sycl::info::device::global_mem_cache_size>();
    } catch (...) {
        fresh.l2_bytes = 0;
    }
    g_w4_moep_devs.push_back(std::move(fresh));
    return g_w4_moep_devs.back();
}

Act act_of_qt(int qt) noexcept {
    return qt == kQtIQ4NL ? Act::Q8_0 : Act::Q8_K;
}

void add_shared_gated_f32(sycl::queue& q, float* out_bo, const float* shared_out, const float* shared_gate,
                          const uint32_t* d_state, uint32_t* h_gave_up, int T, int D) {
    if (!shared_out && !h_gave_up) return;
    const size_t total = shared_out ? static_cast<size_t>(T) * static_cast<size_t>(D) : size_t{1};
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        if (i == 0 && d_state != nullptr && h_gave_up != nullptr) {
            const uint32_t gu = d_state[kMoepGaveUp];
            if (gu != 0u) h_gave_up[0] += gu;
        }
        if (shared_out == nullptr) return;
        const int t = static_cast<int>(i / static_cast<size_t>(D));
        float s = shared_out[i];
        if (shared_gate != nullptr) {
            const float g = shared_gate[t];
            s *= 1.0f / (1.0f + sycl::exp(-g));
        }
        out_bo[i] += s;
    });
}

template <class F, class FD>
bool dispatch_moep_pair(sycl::queue& q, const MoepShape& z, const DeviceW4Moep& st,
                        const float* mixed_x, float* out_bo, const uint8_t* tbl_gu, const uint8_t* tbl_d) {
    const MoepLayer host_layer = moep_layer<F, FD>(
        z, st.d_experts, mixed_x, st.d_plan, st.d_work, st.d_state, out_bo, tbl_gu, tbl_d, 0.0f);
    MoepLayer* d_layer = st.d_layer;
    // Capture MoepLayer (256 B) by value so async submission never reads a destroyed host stack variable.
    q.single_task([=]() { *d_layer = host_layer; });
    prompt_moe<F, FD>(q, d_layer);
    return true;
}

}  // namespace

void qwen4_xe2_w4_moep_release_internal() noexcept {
    std::lock_guard<std::mutex> lk(g_w4_moep_mu);
    for (auto& d : g_w4_moep_devs) {
        g_w4_moep_gave_up.fetch_add(d.read_gave_up(), std::memory_order_relaxed);
        d.release();
    }
    g_w4_moep_devs.clear();
}

void qwen4_xe2_w4_moep_get_counts(uint64_t& hits, uint64_t& gave_up) noexcept {
    hits = g_w4_moep_hits.load(std::memory_order_relaxed);
    uint64_t live_gu = g_w4_moep_gave_up.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_w4_moep_mu);
    for (auto& d : g_w4_moep_devs) live_gu += d.read_gave_up();
    gave_up = live_gu;
}

bool qwen4_xe2_w4_moep_enabled(void* stream) noexcept {
    // Arc Pro B70 ABBA (Q4_K_S 2K PP): #11972 packed BMG INT8 XMX prompt path beats W4_MOEP by +4.9%
    // (5607.9 vs 5345.3 tok/s, -4.68% regression with W4_MOEP=1). Keep opt-in only via STRATA_B70_W4_MOEP=1.
    return is_bmg_stream(stream) && env_flag("STRATA_B70_W4_MOEP", false);
}

bool qwen4_xe2_w4_moep_pair_supported(int gu_type, int d_type) noexcept {
    return (gu_type == kQtQ4K && (d_type == kQtQ4K || d_type == kQtIQ4NL)) ||
           (gu_type == kQtIQ4XS && (d_type == kQtQ4K || d_type == kQtIQ4XS)) ||
           (gu_type == kQtIQ4NL && d_type == kQtIQ4NL) ||
           (gu_type == kQtIQ2XS && (d_type == kQtIQ2XS || d_type == kQtQ4K)) ||
           (gu_type == kQtIQ3XXS && (d_type == kQtIQ3XXS || d_type == kQtQ4K)) ||
           (gu_type == kQtIQ3S && (d_type == kQtIQ3S || d_type == kQtIQ4NL));
}

bool qwen4_xe2_w4_try_prompt_moe(int gu_type, int d_type, const uint8_t* const* expert_blobs,
                                 size_t up_off, size_t down_off, int n_expert, int top_k,
                                 int n_embd, int n_ff, int T, const float* router_logits,
                                 const float* mixed_x, const float* shared_out,
                                 const float* shared_gate, float* out_bo, void* stream) noexcept {
    if (!qwen4_xe2_w4_moep_enabled(stream) || !qwen4_xe2_w4_moep_pair_supported(gu_type, d_type)) return false;
    if (!expert_blobs || !router_logits || !mixed_x || !out_bo) return false;
    if (mixed_x == out_bo || shared_out == out_bo) return false;
#if defined(__linux__)
    constexpr int kMaxMoepT = 2048;  // stay well inside Linux xe CCS heartbeat window per launch
#else
    constexpr int kMaxMoepT = 4096;
#endif
    if (T < 64 || T > kMaxMoepT) return false;
    if (n_expert < 16 || n_expert > kRouterExperts || (n_expert % 16) != 0) return false;
    if (top_k < 1 || top_k > kMoepTop || top_k > n_expert) return false;
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff < 256 || (n_ff % 256) != 0) return false;
    if (((up_off | down_off) & 3u) != 0u) return false;

    std::vector<Moe3Expert> hexp(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) {
        const uint8_t* base = expert_blobs[e];
        if (!base || (reinterpret_cast<uintptr_t>(base) & 3u) != 0u) return false;
        hexp[static_cast<size_t>(e)] = Moe3Expert{base, base + up_off, base + down_off, nullptr};
    }

    std::lock_guard<std::mutex> lk(g_w4_moep_mu);
    try {
        sycl::queue* q = strata::q_of(stream);
        DeviceW4Moep& st = moep_dev_for(*q);

        const int alloc_m = std::max(T, st.cap_m);
        const MoepShape z{T, n_expert, top_k, n_embd, n_ff, n_embd, st.cores, st.l2_bytes};
        const MoepShape z_alloc{alloc_m, n_expert, top_k, n_embd, n_ff, n_embd, st.cores, st.l2_bytes};

        const size_t need_plan = moep_plan_bytes(z_alloc);
        const size_t need_work = std::max(
            MoepWork(z_alloc, act_of_qt(gu_type), act_of_qt(d_type)).bytes(),
            MoepWork(z_alloc, Act::Q8_K, Act::Q8_K).bytes());
        const size_t need_state = moep_state_bytes(z_alloc);
        const size_t need_rstate = moep_route_state_bytes(alloc_m);

        const bool need_grow = !st.d_plan || !st.d_work || !st.d_state || !st.d_route_state ||
                               !st.d_layer || !st.d_count || !st.h_experts_ring || !st.h_gave_up ||
                               st.d_experts_cap < n_expert ||
                               st.d_plan_bytes < need_plan || st.d_work_bytes < need_work ||
                               st.d_state_bytes < need_state || st.d_route_state_bytes < need_rstate;
        if (need_grow) {
            size_t free_b = 0;
            try {
                if (q->get_device().has(sycl::aspect::ext_intel_free_memory))
                    free_b = q->get_device().get_info<sycl::ext::intel::info::device::free_memory>();
            } catch (...) {}
            const size_t add_b = need_plan + need_work + need_state + need_rstate +
                                 static_cast<size_t>(n_expert) * sizeof(Moe3Expert) + 4096u;
            if (free_b > 0 && free_b < add_b + (256ull << 20)) {
                return false;
            }
            // Wait on caller queue before freeing buffers that an earlier layer's kernel may still read.
            q->wait();
            if (st.d_plan) { sycl::free(st.d_plan, *st.own_q); st.d_plan = nullptr; }
            if (st.d_work) { sycl::free(st.d_work, *st.own_q); st.d_work = nullptr; }
            if (st.d_state) { sycl::free(st.d_state, *st.own_q); st.d_state = nullptr; }
            if (st.d_route_state) { sycl::free(st.d_route_state, *st.own_q); st.d_route_state = nullptr; }
            if (st.d_experts) { sycl::free(st.d_experts, *st.own_q); st.d_experts = nullptr; }
            if (st.h_experts_ring) { sycl::free(st.h_experts_ring, *st.own_q); st.h_experts_ring = nullptr; }
            if (st.h_gave_up) {
                g_w4_moep_gave_up.fetch_add(st.h_gave_up[0], std::memory_order_relaxed);
                sycl::free(st.h_gave_up, *st.own_q); st.h_gave_up = nullptr;
            }
            if (st.d_layer) { sycl::free(st.d_layer, *st.own_q); st.d_layer = nullptr; }
            if (st.d_count) { sycl::free(st.d_count, *st.own_q); st.d_count = nullptr; }

            st.d_plan = sycl::aligned_alloc_device<uint8_t>(64, need_plan, *st.own_q);
            st.d_work = sycl::aligned_alloc_device<uint8_t>(64, need_work, *st.own_q);
            st.d_state = sycl::aligned_alloc_device<uint32_t>(64, need_state / 4, *st.own_q);
            st.d_route_state = sycl::aligned_alloc_device<uint32_t>(64, need_rstate / 4, *st.own_q);
            st.d_experts = sycl::aligned_alloc_device<Moe3Expert>(64, static_cast<size_t>(n_expert), *st.own_q);
            st.h_experts_ring = sycl::malloc_host<Moe3Expert>(
                static_cast<size_t>(DeviceW4Moep::kExpRing) * static_cast<size_t>(n_expert), *st.own_q);
            st.h_gave_up = sycl::malloc_host<uint32_t>(1, *st.own_q);
            st.d_layer = sycl::aligned_alloc_device<MoepLayer>(64, 1, *st.own_q);
            st.d_count = sycl::aligned_alloc_device<int32_t>(64, 1, *st.own_q);
            if (!st.d_plan || !st.d_work || !st.d_state || !st.d_route_state ||
                !st.d_experts || !st.h_experts_ring || !st.h_gave_up || !st.d_layer || !st.d_count) {
                st.release();
                return false;
            }
            st.h_gave_up[0] = 0u;
            st.d_plan_bytes = need_plan;
            st.d_work_bytes = need_work;
            st.d_state_bytes = need_state;
            st.d_route_state_bytes = need_rstate;
            st.d_experts_cap = n_expert;
            st.exp_ring_idx = 0;
            st.cap_m = alloc_m;
            st.cap_e = n_expert;
            st.cap_top = top_k;
            st.cap_d = n_embd;
            st.cap_h = n_ff;
            st.own_q->memset(st.d_state, 0, need_state);
            st.own_q->memset(st.d_route_state, 0, need_rstate);
            st.own_q->wait();
        }

        const uint8_t* tbl_gu = st.tables.table_for(*st.own_q, gu_type);
        const uint8_t* tbl_d = st.tables.table_for(*st.own_q, d_type);
        if ((gu_type == kQtIQ2XS || gu_type == kQtIQ3XXS || gu_type == kQtIQ3S) && !tbl_gu) return false;
        if ((d_type == kQtIQ2XS || d_type == kQtIQ3XXS || d_type == kQtIQ3S) && !tbl_d) return false;

        // Copy expert pointers via persistent host-USM ring (safe for async multi-layer enqueue, zero stack UAF).
        Moe3Expert* h_slot = st.h_experts_ring +
                             static_cast<size_t>(st.exp_ring_idx) * static_cast<size_t>(st.d_experts_cap);
        st.exp_ring_idx = (st.exp_ring_idx + 1) % DeviceW4Moep::kExpRing;
        std::memcpy(h_slot, hexp.data(), static_cast<size_t>(n_expert) * sizeof(Moe3Expert));
        q->memcpy(st.d_experts, h_slot, static_cast<size_t>(n_expert) * sizeof(Moe3Expert));
        q->memset(st.d_route_state, 0, moep_route_state_bytes(T));
        q->memset(st.d_state, 0, moep_state_bytes(z));

        MoepRoute rt{};
        rt.logits = const_cast<float*>(router_logits);
        rt.w = nullptr;
        rt.x = nullptr;
        rt.bias = nullptr;
        rt.count = nullptr;
        rt.plan = st.d_plan;
        rt.state = st.d_route_state;
        rt.M = T;
        rt.E = n_expert;
        rt.D = n_embd;
        rt.top = top_k;
        rt.score = Score::Softmax;
        rt.norm = 1;
        rt.scale = 1.0f;
        prompt_route<Given>(*q, rt);

        bool launched = false;
        if (gu_type == kQtQ4K && d_type == kQtQ4K)
            launched = dispatch_moep_pair<RawQ4_K, RawQ4_K>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);
        else if (gu_type == kQtQ4K && d_type == kQtIQ4NL)
            launched = dispatch_moep_pair<RawQ4_K, RawIQ4_NL_Q4>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);
        else if (gu_type == kQtIQ4XS && d_type == kQtQ4K)
            launched = dispatch_moep_pair<RawIQ4_XS_Q4, RawQ4_K>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);
        else if (gu_type == kQtIQ4XS && d_type == kQtIQ4XS)
            launched = dispatch_moep_pair<RawIQ4_XS_Q4, RawIQ4_XS_Q4>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);
        else if (gu_type == kQtIQ4NL && d_type == kQtIQ4NL)
            launched = dispatch_moep_pair<RawIQ4_NL_Q4, RawIQ4_NL_Q4>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);
        else if (gu_type == kQtIQ2XS && d_type == kQtIQ2XS)
            launched = dispatch_moep_pair<RawIQ2_XS, RawIQ2_XS>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);
        else if (gu_type == kQtIQ2XS && d_type == kQtQ4K)
            launched = dispatch_moep_pair<RawIQ2_XS, RawQ4_K>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);
        else if (gu_type == kQtIQ3XXS && d_type == kQtIQ3XXS)
            launched = dispatch_moep_pair<RawIQ3_XXS, RawIQ3_XXS>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);
        else if (gu_type == kQtIQ3XXS && d_type == kQtQ4K)
            launched = dispatch_moep_pair<RawIQ3_XXS, RawQ4_K>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);
        else if (gu_type == kQtIQ3S && d_type == kQtIQ3S)
            launched = dispatch_moep_pair<RawIQ3_S, RawIQ3_S>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);
        else if (gu_type == kQtIQ3S && d_type == kQtIQ4NL)
            launched = dispatch_moep_pair<RawIQ3_S, RawIQ4_NL_Q4>(*q, z, st, mixed_x, out_bo, tbl_gu, tbl_d);

        if (!launched) return false;
        add_shared_gated_f32(*q, out_bo, shared_out, shared_gate, st.d_state, st.h_gave_up, T, n_embd);

        const uint64_t n_hits = g_w4_moep_hits.fetch_add(1, std::memory_order_relaxed);
        if (n_hits == 0) {
            std::fprintf(stderr,
                         "strata xe2-w4: prompt MoE active (gu=%d d=%d T=%d E=%d K=%d cores=%d l2=%zu MiB)\n",
                         gu_type, d_type, T, n_expert, top_k, st.cores, st.l2_bytes >> 20);
        }
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace strata::kernels
