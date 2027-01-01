// SPDX-License-Identifier: MIT
// qwen4_xe2_w4_stream.dp.cpp - Wave-4 Intel Arc Pro B70 / B580 (Xe2 / BMG, GRF128, 0 B spills)
// zero-stall partial-VRAM expert streaming (`xe2_expert_stream`) for Qwen4-35B-A3B (`q4_lite` ONLY).
//
// Reads resident experts directly from VRAM and non-resident experts seamlessly over PCIe from
// Strata's existing pinned host-USM mirror (`GgufExpertSource::device_alias`) with zero duplicate
// RAM allocation, zero CPU doorbells, a 2nd in-order copy-engine queue for non-blocking usage
// readback (`note_usage` + `Tick` + `ExpertHeat`), and safe sync with `ExpertCache` slot changes.
// NOTE: Include xe2_* headers BEFORE strata/sycl_queue.hpp so Windows <windows.h> macros never collide!
#include "strata/xe2/xe2_gemm2_api.hpp"
#include "strata/xe2/xe2_moe3_api.hpp"
#include "strata/xe2/xe2_qwen4_formats.hpp"
#include "strata/xe2/xe2_router_api.hpp"
#include "strata/xe2/xe2_stream.hpp"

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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// --- Core xe2::note_usage & xe2::ExpertStream implementation (format-independent, GRF128, 0 B spills) ---
namespace strata::xe2 {
namespace {

struct NoteUsage {
    static constexpr bool kStateful = true;
    UsageArgs a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        note_usage_thread(a, static_cast<int>(it.get_global_id(0)));
    }
};

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("xe2 stream: ") + what);
}

template <class T>
T* device(sycl::queue& q, size_t n) {
    T* p = sycl::aligned_alloc_device<T>(64, n, q);
    need(p != nullptr, "not enough VRAM");
    return p;
}

bool finished(sycl::event& e) {
    return e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
}

}  // namespace

sycl::event note_usage(sycl::queue& q, const UsageArgs& a, const std::vector<sycl::event>& deps) {
    need(a.ids && a.offsets && a.step && a.seen && a.layers > 0 && a.experts > 0 && a.entries > 0 && a.tokens > 0,
         "note_usage: a buffer or a size is missing");
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(a.layers), 1), NoteUsage{a});
    });
}

ExpertStream::ExpertStream(sycl::queue& chain, sycl::queue& copies, const ExpertShape& s,
                           const uint8_t* ram, int slots, int entries)
    : chain_(chain), copies_(copies), s_(s), ram_(ram), slots_(slots), entries_(entries),
      event_(kTickets), filled_(static_cast<size_t>(std::max(slots, 1))), open_(kTickets, 0) {
    need(ram && reinterpret_cast<uintptr_t>(ram) % 64 == 0 && s.layers > 0 && s.experts > 0 && slots > 0 && entries > 0,
         "the experts in RAM (aligned to 64 bytes) or a size is missing");
    const size_t n = static_cast<size_t>(s.layers) * static_cast<size_t>(s.experts);
    need(n < (static_cast<size_t>(1) << 31), "too many experts");
    vram_ = device<uint8_t>(chain_, static_cast<size_t>(slots) * s.bytes());
    table_ = device<Moe3Expert>(chain_, n);
    ids_ = device<int32_t>(chain_, static_cast<size_t>(s.layers) * static_cast<size_t>(entries));
    offsets_ = device<int32_t>(chain_, static_cast<size_t>(s.layers) * static_cast<size_t>(entries + 1));
    spare_ = device<int32_t>(chain_, 1024);
    seen_ = device<uint32_t>(chain_, n);
    here_ = sycl::aligned_alloc_host<uint32_t>(64, n, chain_);
    notes_ = sycl::aligned_alloc_host<Moe3Expert>(64, kTickets, chain_);
    need(here_ && notes_, "not enough RAM");
    last_.assign(n, 0);
    std::vector<Moe3Expert> t(n);
    for (size_t e = 0; e < n; ++e) t[e] = entry(this->ram(static_cast<int>(e)));
    chain_.memcpy(table_, t.data(), n * sizeof(Moe3Expert)).wait();
    chain_.memset(seen_, 0, n * 4).wait();
    chain_.memset(offsets_, 0x7F, static_cast<size_t>(s.layers) * static_cast<size_t>(entries + 1) * 4).wait();
}

ExpertStream::~ExpertStream() {
    try { copies_.wait(); chain_.wait(); } catch (...) {}
    for (void* p : {static_cast<void*>(vram_), static_cast<void*>(table_), static_cast<void*>(ids_),
                    static_cast<void*>(offsets_), static_cast<void*>(spare_), static_cast<void*>(seen_),
                    static_cast<void*>(here_), static_cast<void*>(notes_)}) {
        if (p) sycl::free(p, chain_);
    }
}

const uint32_t* ExpertStream::seen() {
    if (asking_ && finished(asked_)) {
        std::copy_n(here_, last_.size(), last_.begin());
        now_ = last_.empty() ? 0 : *std::max_element(last_.begin(), last_.end());
        asking_ = false;
    }
    if (!asking_) {
        asked_ = copies_.memcpy(here_, seen_, last_.size() * 4);
        asking_ = true;
    }
    return last_.data();
}

uint64_t ExpertStream::point(int expert, int slot) {
    const uint64_t t = next_++;
    const size_t i = t % kTickets;
    need(!open_[i] || finished(event_[i]), "too many swaps at once");
    notes_[i] = entry(slot < 0 ? ram(expert) : this->slot(slot));
    event_[i] = slot < 0
        ? chain_.memcpy(table_ + expert, notes_ + i, sizeof(Moe3Expert))
        : chain_.memcpy(table_ + expert, notes_ + i, sizeof(Moe3Expert), filled_[slot]);
    open_[i] = 1;
    return t;
}

uint64_t ExpertStream::copy(int slot, int expert) {
    const uint64_t t = next_++;
    const size_t i = t % kTickets;
    need(!open_[i] || finished(event_[i]), "too many swaps at once");
    event_[i] = copies_.memcpy(this->slot(slot), ram(expert), s_.bytes());
    filled_[slot] = event_[i];
    open_[i] = 1;
    return t;
}

bool ExpertStream::done(uint64_t t) {
    const size_t i = t % kTickets;
    if (t + kTickets < next_ || !open_[i]) return true;
    if (!finished(event_[i])) return false;
    open_[i] = 0;
    return true;
}

void ExpertStream::wait(const std::vector<uint64_t>& tickets) {
    for (uint64_t t : tickets) {
        if (t + kTickets >= next_ && open_[t % kTickets]) event_[t % kTickets].wait();
    }
}

}  // namespace strata::xe2

// --- Strata Qwen4 partial-VRAM Wave-4 ExpertStream adapter ---
namespace strata::kernels {
namespace {

using namespace strata::xe2;

constexpr int kQtQ4K    = 12;
constexpr int kQtIQ2XS  = 17;
constexpr int kQtIQ3XXS = 18;
constexpr int kQtIQ4NL  = 20;
constexpr int kQtIQ3S   = 21;
constexpr int kQtIQ4XS  = 23;

std::atomic<uint64_t> g_w4_stream_layer_hits{0};
std::atomic<uint64_t> g_w4_stream_vram_hits{0};
std::atomic<uint64_t> g_w4_stream_pcie_reads{0};
std::atomic<uint64_t> g_w4_stream_swaps{0};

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

bool stream_pair_supported(int gu_type, int d_type) noexcept {
    return (gu_type == kQtQ4K && (d_type == kQtQ4K || d_type == kQtIQ4NL)) ||
           (gu_type == kQtIQ4XS && (d_type == kQtQ4K || d_type == kQtIQ4XS)) ||
           (gu_type == kQtIQ2XS && d_type == kQtIQ2XS) ||
           (gu_type == kQtIQ3XXS && d_type == kQtIQ3XXS) ||
           (gu_type == kQtIQ3S && (d_type == kQtIQ3S || d_type == kQtIQ4NL)) ||
           (gu_type == kQtIQ4NL && d_type == kQtIQ4NL);
}

Cost2 stream_pair_cost(int qt) noexcept {
    switch (qt) {
        case kQtQ4K:    return cost2<RawQ4_K>();
        case kQtIQ4XS:  return cost2<RawIQ4_XS_Q4>();
        case kQtIQ2XS:  return cost2<RawIQ2_XS>();
        case kQtIQ3XXS: return cost2<RawIQ3_XXS>();
        case kQtIQ3S:   return cost2<RawIQ3_S>();
        case kQtIQ4NL:  return cost2<RawIQ4_NL_Q4>();
        default:        return cost2<RawQ4_K>();
    }
}

struct StreamIqTables {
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

struct StreamLayerCache {
    int gu_type = -1;
    int d_type = -1;
    std::vector<Moe3Layer*> dlayers;
    std::vector<Moe3Head*> dheads;
};

struct W4StreamState {
    sycl::queue* q = nullptr;
    std::unique_ptr<sycl::queue> copies_q;  // 2nd in-order queue in caller context for async readback / updates
    int n_layers = 0;
    int n_expert = 0;
    int top_k = 0;
    int n_embd = 0;
    int n_ff = 0;
    int max_m = 0;
    int entries = 0;
    int cores = 1;
    bool ready = false;

    StreamIqTables tables;
    Moe3Expert* d_table = nullptr;   // [n_layers * n_expert]: VRAM slot or pinned host-USM alias
    uint8_t* d_act = nullptr;
    size_t d_act_bytes = 0;
    uint8_t* d_h = nullptr;
    size_t d_h_bytes = 0;
    uint32_t* d_state = nullptr;
    size_t d_state_bytes = 0;
    uint8_t* d_plan = nullptr;
    size_t d_plan_bytes = 0;
    uint32_t* d_router_ctr = nullptr;
    float* d_y = nullptr;
    size_t d_y_elems = 0;

    // Usage tracking (`xe2::Tick` + `xe2::note_usage` + `xe2::ExpertHeat`)
    int32_t* d_ids = nullptr;        // [n_layers * entries]
    int32_t* d_offsets = nullptr;    // [n_layers * (entries + 1)]
    int32_t* d_spare = nullptr;      // [1024] spare tokens/weights sink for router list emission
    int32_t* d_step = nullptr;       // [1] monotonically incremented by xe2::Tick
    uint32_t* d_seen = nullptr;      // [n_layers * n_expert]
    uint32_t* h_seen = nullptr;      // host USM readback buffer
    sycl::event seen_ev;
    bool seen_inflight = false;
    std::vector<uint32_t> last_seen;
    std::vector<int> used_scratch;
    std::unique_ptr<ExpertHeat> heat;

    std::vector<Qwen4W3MoeLayerDesc> layer_descs;
    std::vector<int32_t> h_res_snap;
    std::vector<const uint8_t*> host_aliases;
    std::vector<StreamLayerCache> layers;

    void release() noexcept {
        if (copies_q) { try { copies_q->wait(); } catch (...) {} }
        if (q) { try { q->wait(); } catch (...) {} }
        sycl::queue* dq = copies_q ? copies_q.get() : q;
        if (dq) {
            for (auto& lc : layers) {
                for (auto* p : lc.dlayers) if (p) { try { sycl::free(p, *dq); } catch (...) {} }
                for (auto* p : lc.dheads) if (p) { try { sycl::free(p, *dq); } catch (...) {} }
            }
            for (void* p : {static_cast<void*>(d_table), static_cast<void*>(d_act), static_cast<void*>(d_h),
                            static_cast<void*>(d_state), static_cast<void*>(d_plan), static_cast<void*>(d_router_ctr),
                            static_cast<void*>(d_y), static_cast<void*>(d_ids), static_cast<void*>(d_offsets),
                            static_cast<void*>(d_spare), static_cast<void*>(d_step), static_cast<void*>(d_seen),
                            static_cast<void*>(h_seen)}) {
                if (p) { try { sycl::free(p, *dq); } catch (...) {} }
            }
            tables.release(*dq);
        }
        layers.clear();
        layer_descs.clear();
        h_res_snap.clear();
        host_aliases.clear();
        last_seen.clear();
        used_scratch.clear();
        heat.reset();
        copies_q.reset();
        q = nullptr;
        d_table = nullptr; d_act = nullptr; d_h = nullptr; d_state = nullptr;
        d_plan = nullptr; d_router_ctr = nullptr; d_y = nullptr;
        d_ids = nullptr; d_offsets = nullptr; d_spare = nullptr;
        d_step = nullptr; d_seen = nullptr; h_seen = nullptr;
        seen_inflight = false;
        ready = false;
    }
};

std::mutex g_w4_stream_mu;
W4StreamState g_w4_stream;

void stream_add_shared(sycl::queue& q, const float* routed_y, const float* shared_out,
                       const float* shared_gate, float* out_bo, int n_tok, int n_embd) {
    const size_t total = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        float v = routed_y[i];
        if (shared_out != nullptr) {
            float s = shared_out[i];
            if (shared_gate != nullptr) {
                const int t = static_cast<int>(i / static_cast<size_t>(n_embd));
                const float g = shared_gate[t];
                s *= 1.0f / (1.0f + sycl::exp(-g));
            }
            v += s;
        }
        out_bo[i] = v;
    });
}

}  // namespace

void qwen4_xe2_w4_stream_release_internal() noexcept {
    std::lock_guard<std::mutex> lk(g_w4_stream_mu);
    g_w4_stream.release();
}

void qwen4_xe2_w4_stream_get_counts(uint64_t& layer_hits, uint64_t& vram_hits,
                                    uint64_t& pcie_reads, uint64_t& swaps) noexcept {
    layer_hits = g_w4_stream_layer_hits.load(std::memory_order_relaxed);
    vram_hits = g_w4_stream_vram_hits.load(std::memory_order_relaxed);
    pcie_reads = g_w4_stream_pcie_reads.load(std::memory_order_relaxed);
    swaps = g_w4_stream_swaps.load(std::memory_order_relaxed);
}

bool qwen4_xe2_w4_stream_enabled(void* stream) noexcept {
    // Scoped opt-in (STRATA_B70_W4_STREAM=1): requires uniform supported quant layers (no Q2_K/Q3_K)
    // and --stream-experts host-USM mirror. Keep default-OFF until Q2_K/Q3_K support & B580 ABBA win.
    return is_bmg_stream(stream) && env_flag("STRATA_B70_W4_STREAM", false);
}

bool qwen4_xe2_w4_prewarm_stream(int n_layers, int n_expert, int top_k, int n_embd, int n_ff, int max_t,
                                 const Qwen4W3MoeLayerDesc* layers, const int32_t* h_res,
                                 const uint8_t* cache_base, const uint64_t* slot_off, int64_t blob_stride,
                                 const uint8_t* const* host_aliases, void* stream) noexcept {
    if (!qwen4_xe2_w4_stream_enabled(stream)) return false;
    if (!layers || !h_res || !host_aliases || n_layers <= 0 || n_expert < 16 || n_expert > kRouterExperts ||
        (n_expert % 16) != 0 || top_k < 1 || top_k > kRouterTop || (n_embd % 256) != 0 || (n_ff % 256) != 0)
        return false;

    const int capped_m = std::min(std::max(1, max_t), kMoe3Batch);
    const size_t total_exp = static_cast<size_t>(n_layers) * static_cast<size_t>(n_expert);

    // Every layer must be supported and every expert must have a valid aligned VRAM slot or pinned host-USM alias.
    size_t n_vram = 0, n_host = 0;
    std::vector<Moe3Expert> htable(total_exp);
    for (int l = 0; l < n_layers; ++l) {
        const auto& ld = layers[l];
        if (!stream_pair_supported(ld.gu_type, ld.d_type)) return false;
        if (((ld.up_off | ld.down_off) & 3u) != 0u) return false;
        for (int e = 0; e < n_expert; ++e) {
            const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(n_expert) + static_cast<size_t>(e);
            const int32_t slot = h_res[idx];
            const uint8_t* base = nullptr;
            if (slot >= 0) {
                if (!cache_base) return false;
                const uint64_t off = slot_off ? slot_off[slot] : static_cast<uint64_t>(slot) * static_cast<uint64_t>(blob_stride);
                base = cache_base + off;
                ++n_vram;
            } else {
                base = host_aliases[idx];
                if (!base || (reinterpret_cast<uintptr_t>(base) & 63u) != 0u) return false;
                ++n_host;
            }
            if ((reinterpret_cast<uintptr_t>(base) & 3u) != 0u) return false;
            htable[idx] = Moe3Expert{base, base + ld.up_off, base + ld.down_off, nullptr};
        }
    }
    if (n_host == 0) return false;  // all-resident runs do not need partial-VRAM streaming

    std::lock_guard<std::mutex> lk(g_w4_stream_mu);
    try {
        sycl::queue* q = strata::q_of(stream);
        g_w4_stream.release();

        g_w4_stream.q = q;
        g_w4_stream.copies_q = std::make_unique<sycl::queue>(
            q->get_context(), q->get_device(), sycl::property::queue::in_order{});
        g_w4_stream.n_layers = n_layers;
        g_w4_stream.n_expert = n_expert;
        g_w4_stream.top_k = top_k;
        g_w4_stream.n_embd = n_embd;
        g_w4_stream.n_ff = n_ff;
        g_w4_stream.max_m = capped_m;
        g_w4_stream.entries = router_entries(capped_m, n_expert, top_k);
        g_w4_stream.cores = std::max(1, static_cast<int>(q->get_device().get_info<sycl::info::device::max_compute_units>()) / 8);

        const Moe3Layout max_at = router_layout(capped_m, n_expert, top_k);
        g_w4_stream.d_act_bytes = std::max(act2_bytes(Act::Q8_K, capped_m, n_embd), act2_bytes(Act::Q8_0, capped_m, n_embd));
        g_w4_stream.d_h_bytes = std::max(moe3_hidden_bytes(Act::Q8_K, max_at.entries, n_ff),
                                         moe3_hidden_bytes(Act::Q8_0, max_at.entries, n_ff));
        g_w4_stream.d_state_bytes = moe3_state_bytes(max_at.entries, n_ff);
        g_w4_stream.d_plan_bytes = max_at.bytes();
        g_w4_stream.d_y_elems = static_cast<size_t>(capped_m) * static_cast<size_t>(n_embd);

        sycl::queue& cq = *g_w4_stream.copies_q;
        g_w4_stream.d_table = sycl::aligned_alloc_device<Moe3Expert>(64, total_exp, cq);
        g_w4_stream.d_act = sycl::aligned_alloc_device<uint8_t>(64, g_w4_stream.d_act_bytes, cq);
        g_w4_stream.d_h = sycl::aligned_alloc_device<uint8_t>(64, g_w4_stream.d_h_bytes, cq);
        g_w4_stream.d_state = sycl::aligned_alloc_device<uint32_t>(64, g_w4_stream.d_state_bytes / 4, cq);
        g_w4_stream.d_plan = sycl::aligned_alloc_device<uint8_t>(64, g_w4_stream.d_plan_bytes, cq);
        g_w4_stream.d_router_ctr = sycl::aligned_alloc_device<uint32_t>(64, 16, cq);
        g_w4_stream.d_y = sycl::aligned_alloc_device<float>(64, g_w4_stream.d_y_elems, cq);
        g_w4_stream.d_ids = sycl::aligned_alloc_device<int32_t>(64, static_cast<size_t>(n_layers) * g_w4_stream.entries, cq);
        g_w4_stream.d_offsets = sycl::aligned_alloc_device<int32_t>(64, static_cast<size_t>(n_layers) * (g_w4_stream.entries + 1), cq);
        g_w4_stream.d_spare = sycl::aligned_alloc_device<int32_t>(64, 1024, cq);
        g_w4_stream.d_step = sycl::aligned_alloc_device<int32_t>(64, 1, cq);
        g_w4_stream.d_seen = sycl::aligned_alloc_device<uint32_t>(64, total_exp, cq);
        g_w4_stream.h_seen = sycl::aligned_alloc_host<uint32_t>(64, total_exp, cq);
        if (!g_w4_stream.d_table || !g_w4_stream.d_act || !g_w4_stream.d_h || !g_w4_stream.d_state ||
            !g_w4_stream.d_plan || !g_w4_stream.d_router_ctr || !g_w4_stream.d_y || !g_w4_stream.d_ids ||
            !g_w4_stream.d_offsets || !g_w4_stream.d_spare || !g_w4_stream.d_step || !g_w4_stream.d_seen ||
            !g_w4_stream.h_seen) {
            g_w4_stream.release();
            return false;
        }

        cq.memcpy(g_w4_stream.d_table, htable.data(), total_exp * sizeof(Moe3Expert));
        cq.memset(g_w4_stream.d_state, 0, g_w4_stream.d_state_bytes);
        cq.memset(g_w4_stream.d_router_ctr, 0, 64);
        cq.memset(g_w4_stream.d_step, 0, sizeof(int32_t));
        cq.memset(g_w4_stream.d_seen, 0, total_exp * sizeof(uint32_t));
        cq.memset(g_w4_stream.d_offsets, 0x7F, static_cast<size_t>(n_layers) * (g_w4_stream.entries + 1) * sizeof(int32_t));

        g_w4_stream.layer_descs.assign(layers, layers + n_layers);
        g_w4_stream.h_res_snap.assign(h_res, h_res + total_exp);
        g_w4_stream.host_aliases.assign(host_aliases, host_aliases + total_exp);
        g_w4_stream.last_seen.assign(total_exp, 0u);
        g_w4_stream.heat = std::make_unique<ExpertHeat>(static_cast<int>(total_exp), 512.0f);
        g_w4_stream.layers.resize(static_cast<size_t>(n_layers));

        for (int l = 0; l < n_layers; ++l) {
            const auto& ld = layers[l];
            const uint8_t* tbl_gu = g_w4_stream.tables.table_for(cq, ld.gu_type);
            const uint8_t* tbl_d = g_w4_stream.tables.table_for(cq, ld.d_type);
            if ((ld.gu_type == kQtIQ2XS || ld.gu_type == kQtIQ3XXS || ld.gu_type == kQtIQ3S) && !tbl_gu) {
                g_w4_stream.release();
                return false;
            }
            if ((ld.d_type == kQtIQ2XS || ld.d_type == kQtIQ3XXS || ld.d_type == kQtIQ3S) && !tbl_d) {
                g_w4_stream.release();
                return false;
            }
            auto& lc = g_w4_stream.layers[static_cast<size_t>(l)];
            lc.gu_type = ld.gu_type;
            lc.d_type = ld.d_type;
            lc.dlayers.resize(static_cast<size_t>(capped_m) + 1, nullptr);
            lc.dheads.resize(static_cast<size_t>(capped_m) + 1, nullptr);
            const Moe3Expert* layer_experts = g_w4_stream.d_table + static_cast<size_t>(l) * static_cast<size_t>(n_expert);
            for (int m = 1; m <= capped_m; ++m) {
                const Moe3Layout at = router_layout(m, n_expert, top_k);
                const Moe3Shape sh{m, n_embd, n_ff, n_embd, g_w4_stream.cores,
                                   stream_pair_cost(ld.gu_type), stream_pair_cost(ld.d_type)};
                const std::vector<Moe3Head> hh = router_heads(n_expert, top_k, sh);
                lc.dheads[static_cast<size_t>(m)] = sycl::aligned_alloc_device<Moe3Head>(64, hh.size(), cq);
                lc.dlayers[static_cast<size_t>(m)] = sycl::aligned_alloc_device<Moe3Layer>(64, 1, cq);
                if (!lc.dheads[static_cast<size_t>(m)] || !lc.dlayers[static_cast<size_t>(m)]) {
                    g_w4_stream.release();
                    return false;
                }
                cq.memcpy(lc.dheads[static_cast<size_t>(m)], hh.data(), hh.size() * sizeof(Moe3Head));
                const Moe3Layer ml = Moe3Layer::of(at, layer_experts, g_w4_stream.d_act, g_w4_stream.d_h,
                                                   g_w4_stream.d_state, g_w4_stream.d_y, n_embd, n_ff, n_embd,
                                                   tbl_gu, tbl_d);
                cq.memcpy(lc.dlayers[static_cast<size_t>(m)], &ml, sizeof(Moe3Layer));
            }
        }
        cq.wait();
        g_w4_stream.ready = true;
        std::fprintf(stderr,
                     "strata xe2-w4: partial-VRAM expert stream active (%zu VRAM + %zu host-USM PCIe experts, max_m=%d, cores=%d)\n",
                     n_vram, n_host, capped_m, g_w4_stream.cores);
        return true;
    } catch (...) {
        g_w4_stream.release();
        return false;
    }
}

void qwen4_xe2_w4_stream_refresh_slots(const int32_t* h_res, const uint8_t* cache_base,
                                       const uint64_t* slot_off, int64_t blob_stride, void* stream,
                                       bool force) noexcept {
    if (!h_res || !stream) return;
    std::lock_guard<std::mutex> lk(g_w4_stream_mu);
    if (!g_w4_stream.ready || !g_w4_stream.q || g_w4_stream.q != strata::q_of(stream)) return;
    const size_t total = static_cast<size_t>(g_w4_stream.n_layers) * static_cast<size_t>(g_w4_stream.n_expert);
    if (!force && g_w4_stream.h_res_snap.size() == total &&
        std::memcmp(g_w4_stream.h_res_snap.data(), h_res, total * sizeof(int32_t)) == 0)
        return;
    try {
        std::vector<Moe3Expert> htable(total);
        uint64_t changed = 0;
        for (int l = 0; l < g_w4_stream.n_layers; ++l) {
            const auto& ld = g_w4_stream.layer_descs[static_cast<size_t>(l)];
            for (int e = 0; e < g_w4_stream.n_expert; ++e) {
                const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(g_w4_stream.n_expert) + static_cast<size_t>(e);
                const int32_t slot = h_res[idx];
                if (g_w4_stream.h_res_snap[idx] != slot) ++changed;
                const uint8_t* base = nullptr;
                if (slot >= 0 && cache_base != nullptr) {
                    const uint64_t off = slot_off ? slot_off[slot] : static_cast<uint64_t>(slot) * static_cast<uint64_t>(blob_stride);
                    base = cache_base + off;
                } else {
                    base = g_w4_stream.host_aliases[idx];
                }
                htable[idx] = Moe3Expert{base, base + ld.up_off, base + ld.down_off, nullptr};
            }
        }
        // Submit on the main compute queue so pointer swaps are strictly ordered between steps.
        g_w4_stream.q->memcpy(g_w4_stream.d_table, htable.data(), total * sizeof(Moe3Expert)).wait();
        g_w4_stream.h_res_snap.assign(h_res, h_res + total);
        if (changed > 0) g_w4_stream_swaps.fetch_add(changed, std::memory_order_relaxed);
    } catch (...) {}
}

bool qwen4_xe2_w4_stream_ready(void* stream) noexcept {
    if (!qwen4_xe2_w4_stream_enabled(stream)) return false;
    std::lock_guard<std::mutex> lk(g_w4_stream_mu);
    return g_w4_stream.ready && g_w4_stream.q == strata::q_of(stream);
}

bool qwen4_xe2_w4_try_stream_moe_layer(int layer, int gu_type, int d_type, int n_tok, int n_embd, int n_ff,
                                       int n_expert, int top_k, const float* router_logits, const float* xm,
                                       const float* shared_out, const float* shared_gate, float* out_bo,
                                       void* stream, void* shared_join_event) noexcept {
    if (!router_logits || !xm || !out_bo || !stream) return false;
    std::lock_guard<std::mutex> lk(g_w4_stream_mu);
    if (!g_w4_stream.ready || g_w4_stream.q != strata::q_of(stream)) return false;
    if (layer < 0 || layer >= g_w4_stream.n_layers || n_tok < 1 || n_tok > g_w4_stream.max_m ||
        n_embd != g_w4_stream.n_embd || n_ff != g_w4_stream.n_ff ||
        n_expert != g_w4_stream.n_expert || top_k != g_w4_stream.top_k)
        return false;
    const auto& lc = g_w4_stream.layers[static_cast<size_t>(layer)];
    if (lc.gu_type != gu_type || lc.d_type != d_type || !lc.dlayers[static_cast<size_t>(n_tok)]) return false;

    try {
        sycl::queue& q = *g_w4_stream.q;
        if (gu_type == kQtIQ4NL) quantize2<Q4_0>(q, ActArgs{xm, g_w4_stream.d_act, n_tok, n_embd});
        else quantize2<Q4_K>(q, ActArgs{xm, g_w4_stream.d_act, n_tok, n_embd});

        RouterArgs ra{};
        ra.logits = const_cast<float*>(router_logits);
        ra.heads = lc.dheads[static_cast<size_t>(n_tok)];
        ra.plan = g_w4_stream.d_plan;
        ra.ids = g_w4_stream.d_ids + static_cast<size_t>(layer) * static_cast<size_t>(g_w4_stream.entries);
        ra.offsets = g_w4_stream.d_offsets + static_cast<size_t>(layer) * static_cast<size_t>(g_w4_stream.entries + 1);
        ra.tokens = g_w4_stream.d_spare;
        ra.weights = reinterpret_cast<float*>(g_w4_stream.d_spare + 512);
        ra.state = g_w4_stream.d_router_ctr;
        ra.M = n_tok;
        ra.E = n_expert;
        ra.D = n_embd;
        ra.top = top_k;
        ra.score = Score::Softmax;
        ra.norm = 1;
        ra.scale = 1.0f;
        router<Given>(q, ra);

        const int tpt = router_tokens(n_tok);
        const Moe3Layer* dlayer = lc.dlayers[static_cast<size_t>(n_tok)];
        if (gu_type == kQtQ4K && d_type == kQtQ4K)
            moe3<RawQ4_K, RawQ4_K>(q, tpt, n_tok, dlayer, g_w4_stream.d_plan);
        else if (gu_type == kQtQ4K && d_type == kQtIQ4NL)
            moe3<RawQ4_K, RawIQ4_NL_Q4>(q, tpt, n_tok, dlayer, g_w4_stream.d_plan);
        else if (gu_type == kQtIQ4XS && d_type == kQtQ4K)
            moe3<RawIQ4_XS_Q4, RawQ4_K>(q, tpt, n_tok, dlayer, g_w4_stream.d_plan);
        else if (gu_type == kQtIQ4XS && d_type == kQtIQ4XS)
            moe3<RawIQ4_XS_Q4, RawIQ4_XS_Q4>(q, tpt, n_tok, dlayer, g_w4_stream.d_plan);
        else if (gu_type == kQtIQ2XS && d_type == kQtIQ2XS)
            moe3<RawIQ2_XS, RawIQ2_XS>(q, tpt, n_tok, dlayer, g_w4_stream.d_plan);
        else if (gu_type == kQtIQ3XXS && d_type == kQtIQ3XXS)
            moe3<RawIQ3_XXS, RawIQ3_XXS>(q, tpt, n_tok, dlayer, g_w4_stream.d_plan);
        else if (gu_type == kQtIQ3S && d_type == kQtIQ3S)
            moe3<RawIQ3_S, RawIQ3_S>(q, tpt, n_tok, dlayer, g_w4_stream.d_plan);
        else if (gu_type == kQtIQ3S && d_type == kQtIQ4NL)
            moe3<RawIQ3_S, RawIQ4_NL_Q4>(q, tpt, n_tok, dlayer, g_w4_stream.d_plan);
        else if (gu_type == kQtIQ4NL && d_type == kQtIQ4NL)
            moe3<RawIQ4_NL_Q4, RawIQ4_NL_Q4>(q, tpt, n_tok, dlayer, g_w4_stream.d_plan);
        else
            return false;

        if (shared_join_event != nullptr) {
            q.ext_oneapi_submit_barrier({*static_cast<sycl::event*>(shared_join_event)});
        }
        stream_add_shared(q, g_w4_stream.d_y, shared_out, shared_gate, out_bo, n_tok, n_embd);
        g_w4_stream_layer_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        return false;
    }
}

void qwen4_xe2_w4_stream_note_step(int n_tok, void* stream) noexcept {
    if (n_tok < 1 || !stream) return;
    std::lock_guard<std::mutex> lk(g_w4_stream_mu);
    if (!g_w4_stream.ready || !g_w4_stream.q || g_w4_stream.q != strata::q_of(stream)) return;
    try {
        sycl::queue& q = *g_w4_stream.q;
        sycl::queue& cq = *g_w4_stream.copies_q;
        q.parallel_for(sycl::nd_range<1>(1, 1), Tick{g_w4_stream.d_step});
        const UsageArgs ua{g_w4_stream.d_ids, g_w4_stream.d_offsets, g_w4_stream.d_step, g_w4_stream.d_seen,
                           g_w4_stream.n_layers, g_w4_stream.n_expert, g_w4_stream.entries,
                           n_tok * g_w4_stream.top_k};
        note_usage(q, ua);

        // Non-blocking readback of previous step's seen[] on the 2nd copy-engine queue -> update ExpertHeat & telemetry.
        if (g_w4_stream.seen_inflight &&
            g_w4_stream.seen_ev.get_info<sycl::info::event::command_execution_status>() ==
                sycl::info::event_command_status::complete) {
            const size_t n = g_w4_stream.last_seen.size();
            std::copy_n(g_w4_stream.h_seen, n, g_w4_stream.last_seen.begin());
            const uint32_t now = n ? *std::max_element(g_w4_stream.last_seen.begin(), g_w4_stream.last_seen.end()) : 0u;
            g_w4_stream.heat->update(g_w4_stream.last_seen.data(), now, g_w4_stream.used_scratch);
            uint64_t vh = 0, pr = 0;
            for (int e : g_w4_stream.used_scratch) {
                if (e >= 0 && static_cast<size_t>(e) < g_w4_stream.h_res_snap.size() &&
                    g_w4_stream.h_res_snap[static_cast<size_t>(e)] >= 0) ++vh;
                else ++pr;
            }
            g_w4_stream_vram_hits.fetch_add(vh, std::memory_order_relaxed);
            g_w4_stream_pcie_reads.fetch_add(pr, std::memory_order_relaxed);
            g_w4_stream.seen_inflight = false;
        }
        if (!g_w4_stream.seen_inflight) {
            g_w4_stream.seen_ev = cq.memcpy(g_w4_stream.h_seen, g_w4_stream.d_seen,
                                            g_w4_stream.last_seen.size() * sizeof(uint32_t));
            g_w4_stream.seen_inflight = true;
        }
    } catch (...) {}
}

}  // namespace strata::kernels
