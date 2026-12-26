// SPDX-License-Identifier: MIT
// qwen4_xe2_w3.dp.cpp - Wave-3 Intel Arc Pro B70 (Xe2 / BMG) Qwen4-35B-A3B engine adapter.
#include "strata/kernels/qwen4_xe2_w3.hpp"

#include "strata/sycl_queue.hpp"
#include "strata/xe2/xe2_gdn_api.hpp"
#include "strata/xe2/xe2_gemm2_api.hpp"
#include "strata/xe2/xe2_iqx_api.hpp"
#include "strata/xe2/xe2_kvpack_api.hpp"
#include "strata/xe2/xe2_moe3_api.hpp"
#include "strata/xe2/xe2_norm3_api.hpp"
#include "strata/xe2/xe2_qwen4_formats.hpp"
#include "strata/xe2/xe2_replay.hpp"
#include "strata/xe2/xe2_router_api.hpp"

// Pull Strata's own IQ codebook tables privately for F::make_table() upload (zero exported symbols).
namespace {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#undef GGML_COMMON_IMPL_CPP
}  // namespace

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace strata::kernels {
namespace {

using namespace strata::xe2;

// Quant type IDs matching GGUF / Strata native expert layout.
constexpr int kQtQ4K    = 12;
constexpr int kQtIQ2XXS = 16;
constexpr int kQtIQ2XS  = 17;
constexpr int kQtIQ3XXS = 18;
constexpr int kQtIQ4NL  = 20;
constexpr int kQtIQ3S   = 21;
constexpr int kQtIQ2S   = 22;

bool flag_on(const char* specific, const char* master = "STRATA_B70_W3") noexcept {
    if (const char* v = std::getenv(specific); v != nullptr && v[0] != '\0')
        return v[0] != '0';
    if (master != nullptr) {
        if (const char* m = std::getenv(master); m != nullptr && m[0] != '\0')
            return m[0] != '0';
    }
    return false;
}

bool is_bmg_stream(void* stream) noexcept {
    if (!stream) return false;
    sycl::queue* q = strata::q_of(stream);
    if (!q || !q->is_in_order()) return false;
    const auto dev = q->get_device();
    return strata::intel_gpu_gen(dev) == strata::IntelGpuGen::Battlemage && !strata::intel_gpu_xe3(dev);
}

struct IqTables {
    uint8_t* iq2_xs = nullptr;
    uint8_t* iq3_xxs = nullptr;
    uint8_t* iq3_s = nullptr;
    uint8_t* iq2_s = nullptr;
    uint8_t* iq2_xxs = nullptr;

    void release(sycl::queue& q) {
        if (iq2_xs) { sycl::free(iq2_xs, q); iq2_xs = nullptr; }
        if (iq3_xxs) { sycl::free(iq3_xxs, q); iq3_xxs = nullptr; }
        if (iq3_s) { sycl::free(iq3_s, q); iq3_s = nullptr; }
        if (iq2_s) { sycl::free(iq2_s, q); iq2_s = nullptr; }
        if (iq2_xxs) { sycl::free(iq2_xxs, q); iq2_xxs = nullptr; }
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
            case kQtIQ2XS:
                if (!iq2_xs) iq2_xs = upload_table<IQ2_XS>(q, iq2xs_grid);
                return iq2_xs;
            case kQtIQ3XXS:
                if (!iq3_xxs) iq3_xxs = upload_table<IQ3_XXS>(q, iq3xxs_grid);
                return iq3_xxs;
            case kQtIQ3S:
                if (!iq3_s) iq3_s = upload_table<IQ3_S>(q, iq3s_grid);
                return iq3_s;
            case kQtIQ2S:
                if (!iq2_s) iq2_s = upload_table<IQ2_S>(q, iq2s_grid);
                return iq2_s;
            case kQtIQ2XXS:
                if (!iq2_xxs) iq2_xxs = upload_table<IQ2_XXS>(q, iq2xxs_grid);
                return iq2_xxs;
            default:
                return nullptr;
        }
    }
};

struct MoeW3LayerCache {
    int gu_type = -1;
    int d_type = -1;
    Moe3Expert* dexperts = nullptr;
    // One prebuilt device Moe3Layer per batch width M in [1..max_m], because router_layout(M, E, top) depends on M.
    std::vector<Moe3Layer*> dlayers;
    std::vector<Moe3Head*> dheads;
};

struct MoeW3Context {
    sycl::queue* q = nullptr;
    int n_layers = 0;
    int n_expert = 0;
    int top_k = 0;
    int n_embd = 0;
    int n_ff = 0;
    int max_m = 0;
    int cores = 1;
    bool ready = false;

    IqTables tables;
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
    uint8_t* d_iq_act = nullptr;
    size_t d_iq_act_bytes = 0;
    float* d_iq_xf32 = nullptr;
    size_t d_iq_xf32_elems = 0;

    std::vector<Qwen4W3MoeLayerDesc> layer_descs;
    std::vector<int32_t> h_res_snap;
    std::vector<MoeW3LayerCache> layers;

    void release() {
        if (!q) return;
        for (auto& lc : layers) {
            if (lc.dexperts) sycl::free(lc.dexperts, *q);
            for (auto* p : lc.dlayers) if (p) sycl::free(p, *q);
            for (auto* p : lc.dheads) if (p) sycl::free(p, *q);
        }
        layers.clear();
        layer_descs.clear();
        h_res_snap.clear();
        if (d_act) { sycl::free(d_act, *q); d_act = nullptr; }
        if (d_h) { sycl::free(d_h, *q); d_h = nullptr; }
        if (d_state) { sycl::free(d_state, *q); d_state = nullptr; }
        if (d_plan) { sycl::free(d_plan, *q); d_plan = nullptr; }
        if (d_router_ctr) { sycl::free(d_router_ctr, *q); d_router_ctr = nullptr; }
        if (d_y) { sycl::free(d_y, *q); d_y = nullptr; }
        if (d_iq_act) { sycl::free(d_iq_act, *q); d_iq_act = nullptr; }
        if (d_iq_xf32) { sycl::free(d_iq_xf32, *q); d_iq_xf32 = nullptr; }
        d_act_bytes = d_h_bytes = d_state_bytes = d_plan_bytes = d_y_elems = d_iq_act_bytes = d_iq_xf32_elems = 0;
        tables.release(*q);
        ready = false;
        q = nullptr;
    }
};

std::mutex g_w3_mu;
MoeW3Context g_w3;

double pair_gu_cost(int gu_type) noexcept {
    switch (gu_type) {
        case kQtQ4K: return cost2<RawQ4_K>();
        case kQtIQ2XS: return cost2<RawIQ2_XS>();
        case kQtIQ3XXS: return cost2<RawIQ3_XXS>();
        case kQtIQ3S: return cost2<RawIQ3_S>();
        case kQtIQ4NL: return cost2<RawIQ4_NL_Q4>();
        default: return 0.0;
    }
}

double pair_d_cost(int d_type) noexcept {
    switch (d_type) {
        case kQtQ4K: return cost2<RawQ4_K>();
        case kQtIQ2XS: return cost2<RawIQ2_XS>();
        case kQtIQ3XXS: return cost2<RawIQ3_XXS>();
        case kQtIQ3S: return cost2<RawIQ3_S>();
        case kQtIQ4NL: return cost2<RawIQ4_NL_Q4>();
        default: return 0.0;
    }
}

Act act_type_of(int qt) noexcept {
    return qt == kQtIQ4NL ? Act::Q8_0 : Act::Q8_K;
}

bool launch_moe3_pair(sycl::queue& q, int gu_type, int d_type, int tokens, int M,
                      const Moe3Layer* dlayer, const uint8_t* plan) {
    if (gu_type == kQtQ4K && d_type == kQtQ4K) {
        moe3<RawQ4_K, RawQ4_K>(q, tokens, M, dlayer, plan);
        return true;
    }
    if (gu_type == kQtQ4K && d_type == kQtIQ4NL) {
        moe3<RawQ4_K, RawIQ4_NL_Q4>(q, tokens, M, dlayer, plan);
        return true;
    }
    if (gu_type == kQtIQ2XS && d_type == kQtIQ2XS) {
        moe3<RawIQ2_XS, RawIQ2_XS>(q, tokens, M, dlayer, plan);
        return true;
    }
    if (gu_type == kQtIQ3XXS && d_type == kQtIQ3XXS) {
        moe3<RawIQ3_XXS, RawIQ3_XXS>(q, tokens, M, dlayer, plan);
        return true;
    }
    if (gu_type == kQtIQ3S && d_type == kQtIQ3S) {
        moe3<RawIQ3_S, RawIQ3_S>(q, tokens, M, dlayer, plan);
        return true;
    }
    if (gu_type == kQtIQ3S && d_type == kQtIQ4NL) {
        moe3<RawIQ3_S, RawIQ4_NL_Q4>(q, tokens, M, dlayer, plan);
        return true;
    }
    if (gu_type == kQtIQ4NL && d_type == kQtIQ4NL) {
        moe3<RawIQ4_NL_Q4, RawIQ4_NL_Q4>(q, tokens, M, dlayer, plan);
        return true;
    }
    return false;
}

struct WidenF16ToF32Kernel {
    const uint16_t* src;
    float* dst;
    size_t n;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        sycl::half h;
        std::memcpy(&h, src + i, sizeof(h));
        dst[i] = static_cast<float>(h);
    }
};

}  // namespace

bool qwen4_xe2_w3_compiled() noexcept { return true; }
bool qwen4_xe2_w3_supported(void* stream) noexcept { return is_bmg_stream(stream); }

bool qwen4_xe2_w3_moe_enabled(void* stream) noexcept {
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_MOE");
}
bool qwen4_xe2_w3_gdn_enabled(void* stream) noexcept {
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_GDN");
}
bool qwen4_xe2_w3_iq_dpas_enabled(void* stream) noexcept {
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_IQ_DPAS");
}
bool qwen4_xe2_w3_rmsnorm_q81_enabled(void* stream) noexcept {
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_RMSNORM_Q81");
}
bool qwen4_xe2_w3_kvpack_enabled(void* stream) noexcept {
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_QKV_ROPE_KV");
}
bool qwen4_xe2_w3_l0_replay_enabled(void* stream) noexcept {
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_L0_REPLAY");
}

bool qwen4_xe2_w3_moe_pair_supported(int gu_type, int d_type) noexcept {
    return (gu_type == kQtQ4K && (d_type == kQtQ4K || d_type == kQtIQ4NL)) ||
           (gu_type == kQtIQ2XS && d_type == kQtIQ2XS) ||
           (gu_type == kQtIQ3XXS && d_type == kQtIQ3XXS) ||
           (gu_type == kQtIQ3S && (d_type == kQtIQ3S || d_type == kQtIQ4NL)) ||
           (gu_type == kQtIQ4NL && d_type == kQtIQ4NL);
}

bool qwen4_xe2_w3_prewarm_moe(int n_layers, int n_expert, int top_k, int n_embd, int n_ff, int max_t,
                              const Qwen4W3MoeLayerDesc* layers, const int32_t* h_res,
                              const uint8_t* cache_base, const uint64_t* slot_off, int64_t blob_stride,
                              void* stream) noexcept {
    if (!qwen4_xe2_w3_moe_enabled(stream)) return false;
    if (!layers || !h_res || !cache_base || n_layers <= 0 || n_expert < 16 || n_expert > kRouterExperts ||
        (n_expert % 16) != 0 || top_k < 1 || top_k > kRouterTop || (n_embd % 256) != 0 || (n_ff % 256) != 0)
        return false;

    const int capped_m = std::min(std::max(1, max_t), kMoe3Batch);
    std::lock_guard<std::mutex> lk(g_w3_mu);
    try {
        sycl::queue* q = strata::q_of(stream);
        if (g_w3.ready && g_w3.q == q && g_w3.n_layers == n_layers && g_w3.n_expert == n_expert &&
            g_w3.top_k == top_k && g_w3.n_embd == n_embd && g_w3.n_ff == n_ff && g_w3.max_m >= capped_m)
            return true;

        g_w3.release();
        g_w3.q = q;
        g_w3.n_layers = n_layers;
        g_w3.n_expert = n_expert;
        g_w3.top_k = top_k;
        g_w3.n_embd = n_embd;
        g_w3.n_ff = n_ff;
        g_w3.max_m = capped_m;
        g_w3.cores = std::max(1, (int) q->get_device().get_info<sycl::info::device::max_compute_units>() / 8);

        const Moe3Layout max_at = router_layout(capped_m, n_expert, top_k);
        g_w3.d_act_bytes = std::max(act2_bytes(Act::Q8_K, capped_m, n_embd), act2_bytes(Act::Q8_0, capped_m, n_embd));
        g_w3.d_h_bytes = std::max(moe3_hidden_bytes(Act::Q8_K, max_at.entries, n_ff),
                                  moe3_hidden_bytes(Act::Q8_0, max_at.entries, n_ff));
        g_w3.d_state_bytes = moe3_state_bytes(max_at.entries, n_ff);
        g_w3.d_plan_bytes = max_at.bytes();

        g_w3.d_act = sycl::aligned_alloc_device<uint8_t>(64, g_w3.d_act_bytes, *q);
        g_w3.d_h = sycl::aligned_alloc_device<uint8_t>(64, g_w3.d_h_bytes, *q);
        g_w3.d_state = sycl::aligned_alloc_device<uint32_t>(64, g_w3.d_state_bytes / 4, *q);
        g_w3.d_plan = sycl::aligned_alloc_device<uint8_t>(64, g_w3.d_plan_bytes, *q);
        g_w3.d_router_ctr = sycl::aligned_alloc_device<uint32_t>(64, 16, *q);
        g_w3.d_y_elems = (size_t) capped_m * (size_t) n_embd;
        g_w3.d_y = sycl::aligned_alloc_device<float>(64, g_w3.d_y_elems, *q);
        if (!g_w3.d_act || !g_w3.d_h || !g_w3.d_state || !g_w3.d_plan || !g_w3.d_router_ctr || !g_w3.d_y) {
            g_w3.release();
            return false;
        }
        q->memset(g_w3.d_state, 0, g_w3.d_state_bytes);
        q->memset(g_w3.d_router_ctr, 0, 64);

        g_w3.layer_descs.assign(layers, layers + n_layers);
        g_w3.h_res_snap.assign(h_res, h_res + (size_t) n_layers * (size_t) n_expert);
        g_w3.layers.resize((size_t) n_layers);
        int built_layers = 0;
        for (int l = 0; l < n_layers; ++l) {
            const auto& ld = layers[l];
            if (!qwen4_xe2_w3_moe_pair_supported(ld.gu_type, ld.d_type)) continue;
            // Verify every expert in this layer is resident in VRAM and 4-byte aligned for FmtRaw.
            std::vector<Moe3Expert> hexp((size_t) n_expert);
            bool all_ok = true;
            for (int e = 0; e < n_expert; ++e) {
                const int32_t slot = h_res[(size_t) l * (size_t) n_expert + (size_t) e];
                if (slot < 0) { all_ok = false; break; }
                const uint64_t off = slot_off ? slot_off[slot] : (uint64_t) slot * (uint64_t) blob_stride;
                const uint8_t* base = cache_base + off;
                const uint8_t* gptr = base;
                const uint8_t* uptr = base + ld.up_off;
                const uint8_t* dptr = base + ld.down_off;
                if (((uintptr_t) gptr & 3u) || ((uintptr_t) uptr & 3u) || ((uintptr_t) dptr & 3u)) {
                    all_ok = false;
                    break;
                }
                hexp[(size_t) e] = Moe3Expert{gptr, uptr, dptr, nullptr};
            }
            if (!all_ok) continue;

            const uint8_t* tbl_gu = g_w3.tables.table_for(*q, ld.gu_type);
            const uint8_t* tbl_d = g_w3.tables.table_for(*q, ld.d_type);

            auto& lc = g_w3.layers[(size_t) l];
            lc.gu_type = ld.gu_type;
            lc.d_type = ld.d_type;
            lc.dexperts = sycl::aligned_alloc_device<Moe3Expert>(64, (size_t) n_expert, *q);
            if (!lc.dexperts) { g_w3.release(); return false; }
            q->memcpy(lc.dexperts, hexp.data(), (size_t) n_expert * sizeof(Moe3Expert));

            lc.dlayers.resize((size_t) capped_m + 1, nullptr);
            lc.dheads.resize((size_t) capped_m + 1, nullptr);
            for (int m = 1; m <= capped_m; ++m) {
                const Moe3Layout at = router_layout(m, n_expert, top_k);
                const Moe3Shape sh{m, n_embd, n_ff, n_embd, g_w3.cores, pair_gu_cost(ld.gu_type), pair_d_cost(ld.d_type)};
                const std::vector<Moe3Head> hh = router_heads(n_expert, top_k, sh);
                lc.dheads[(size_t) m] = sycl::aligned_alloc_device<Moe3Head>(64, hh.size(), *q);
                if (!lc.dheads[(size_t) m]) { g_w3.release(); return false; }
                q->memcpy(lc.dheads[(size_t) m], hh.data(), hh.size() * sizeof(Moe3Head));

                const Moe3Layer ml = Moe3Layer::of(at, lc.dexperts, g_w3.d_act, g_w3.d_h, g_w3.d_state,
                                                   g_w3.d_y, n_embd, n_ff, n_embd, tbl_gu, tbl_d);
                lc.dlayers[(size_t) m] = sycl::aligned_alloc_device<Moe3Layer>(64, 1, *q);
                if (!lc.dlayers[(size_t) m]) { g_w3.release(); return false; }
                q->memcpy(lc.dlayers[(size_t) m], &ml, sizeof(Moe3Layer));
            }
            ++built_layers;
        }
        q->wait();
        if (built_layers == 0) {
            g_w3.release();
            return false;
        }
        g_w3.ready = true;
        std::fprintf(stderr, "strata xe2-w3: prewarmed single-launch grouped MoE for %d/%d layers (max_m=%d, cores=%d)\n",
                     built_layers, n_layers, capped_m, g_w3.cores);
        return true;
    } catch (...) {
        g_w3.release();
        return false;
    }
}

void qwen4_xe2_w3_refresh_moe_slots(const int32_t* h_res, const uint8_t* cache_base,
                                    const uint64_t* slot_off, int64_t blob_stride, void* stream) noexcept {
    if (!h_res || !cache_base || !stream) return;
    std::lock_guard<std::mutex> lk(g_w3_mu);
    if (!g_w3.ready || !g_w3.q || g_w3.q != strata::q_of(stream)) return;
    const size_t total = (size_t) g_w3.n_layers * (size_t) g_w3.n_expert;
    if (g_w3.h_res_snap.size() == total && std::memcmp(g_w3.h_res_snap.data(), h_res, total * sizeof(int32_t)) == 0)
        return;
    try {
        std::vector<Moe3Expert> hexp((size_t) g_w3.n_expert);
        for (int l = 0; l < g_w3.n_layers; ++l) {
            auto& lc = g_w3.layers[(size_t) l];
            if (!lc.dexperts) continue;
            const auto& ld = g_w3.layer_descs[(size_t) l];
            bool all_ok = true;
            for (int e = 0; e < g_w3.n_expert; ++e) {
                const int32_t slot = h_res[(size_t) l * (size_t) g_w3.n_expert + (size_t) e];
                if (slot < 0) { all_ok = false; break; }
                const uint64_t off = slot_off ? slot_off[slot] : (uint64_t) slot * (uint64_t) blob_stride;
                const uint8_t* base = cache_base + off;
                hexp[(size_t) e] = Moe3Expert{base, base + ld.up_off, base + ld.down_off, nullptr};
            }
            if (all_ok) g_w3.q->memcpy(lc.dexperts, hexp.data(), (size_t) g_w3.n_expert * sizeof(Moe3Expert));
        }
        g_w3.q->wait();
        g_w3.h_res_snap.assign(h_res, h_res + total);
    } catch (...) {
    }
}

bool qwen4_xe2_w3_layer_ready(int layer, int gu_type, int d_type, int n_tok, int n_embd, int n_ff,
                              int n_expert, int top_k, void* stream) noexcept {
    if (!qwen4_xe2_w3_moe_enabled(stream) || n_tok < 1 || n_tok > kMoe3Batch) return false;
    std::lock_guard<std::mutex> lk(g_w3_mu);
    if (!g_w3.ready || !g_w3.q || g_w3.q != strata::q_of(stream)) return false;
    if (layer < 0 || layer >= g_w3.n_layers || n_tok > g_w3.max_m ||
        n_embd != g_w3.n_embd || n_ff != g_w3.n_ff || n_expert != g_w3.n_expert || top_k != g_w3.top_k)
        return false;
    const auto& lc = g_w3.layers[(size_t) layer];
    return lc.gu_type == gu_type && lc.d_type == d_type && lc.dlayers[(size_t) n_tok] != nullptr &&
           lc.dheads[(size_t) n_tok] != nullptr;
}

void qwen4_xe2_w3_release() noexcept {
    std::lock_guard<std::mutex> lk(g_w3_mu);
    g_w3.release();
}

// Combine Wave-3 routed output + shared expert output into out_bo (graph-capture safe).
namespace {
struct WriteOutWithSharedKernel {
    const float* routed;
    const float* shared;
    const float* gate;
    float* out_bo;
    int n_tok;
    int n_embd;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t total = (size_t) n_tok * (size_t) n_embd;
        if (idx >= total) return;
        float s = shared ? shared[idx] : 0.0f;
        if (gate) {
#pragma clang fp contract(off)
            const int t = (int) (idx / (size_t) n_embd);
            const float g = 1.0f / (1.0f + sycl::native::exp(-gate[t]));
            s = s * g;
        }
        out_bo[idx] = routed[idx] + s;
    }
};
}  // namespace

bool qwen4_xe2_w3_try_moe_layer(int layer, int gu_type, int d_type, int n_tok, int n_embd, int n_ff,
                                int n_expert, int top_k, const float* router_logits, const float* xm,
                                const float* shared_out, const float* shared_gate, float* out_bo,
                                void* stream, void* shared_join_event) noexcept {
    if (!qwen4_xe2_w3_moe_enabled(stream)) return false;
    if (!router_logits || !xm || !out_bo || n_tok < 1 || n_tok > kMoe3Batch) return false;
    std::lock_guard<std::mutex> lk(g_w3_mu);
    if (!g_w3.ready || layer < 0 || layer >= g_w3.n_layers || n_tok > g_w3.max_m ||
        n_embd != g_w3.n_embd || n_ff != g_w3.n_ff || n_expert != g_w3.n_expert || top_k != g_w3.top_k)
        return false;
    const auto& lc = g_w3.layers[(size_t) layer];
    if (lc.gu_type != gu_type || lc.d_type != d_type || !lc.dlayers[(size_t) n_tok] || !lc.dheads[(size_t) n_tok])
        return false;

    try {
        sycl::queue& q = *strata::q_of(stream);
        if (&q != g_w3.q) return false;
        if (!g_w3.d_y || g_w3.d_y_elems < (size_t) n_tok * (size_t) n_embd) return false;

        // 1. Quantize post-RMSNorm MoE input xm [n_tok][n_embd] -> d_act (Act::Q8_K or Act::Q8_0).
        if (act_type_of(gu_type) == Act::Q8_0)
            quantize2<Q4_0>(q, ActArgs{xm, g_w3.d_act, n_tok, n_embd});
        else
            quantize2<Q4_K>(q, ActArgs{xm, g_w3.d_act, n_tok, n_embd});

        // 2. Single-launch fused router (Given logits -> softmax -> top-k -> renormalize -> device Moe3Plan).
        RouterArgs r{};
        r.logits = const_cast<float*>(router_logits);
        r.heads = lc.dheads[(size_t) n_tok];
        r.plan = g_w3.d_plan;
        r.state = g_w3.d_router_ctr;
        r.M = n_tok;
        r.E = n_expert;
        r.D = n_embd;
        r.top = top_k;
        r.score = Score::Softmax;
        r.norm = 1;
        r.scale = 1.0f;
        router<Given>(q, r);

        // 3. Single-launch masked grouped MoE (Gate + Up + SwiGLU + Q8 quant + Down + router-weighted sum -> g_w3.d_y).
        if (!launch_moe3_pair(q, gu_type, d_type, router_tokens(n_tok), n_tok,
                              lc.dlayers[(size_t) n_tok], g_w3.d_plan))
            return false;

        // 4. Synchronize forked shared-expert stream (if active) right before combining shared + routed -> out_bo.
        if (shared_join_event != nullptr)
            q.ext_oneapi_submit_barrier({*static_cast<sycl::event*>(shared_join_event)});

        const size_t total = (size_t) n_tok * (size_t) n_embd;
        const size_t local = 256;
        const size_t global = ((total + local - 1) / local) * local;
        q.parallel_for(sycl::nd_range<1>(global, local),
                       WriteOutWithSharedKernel{g_w3.d_y, shared_out, shared_gate, out_bo, n_tok, n_embd});
        return true;
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w3_try_iq_gemm(int quant_type, const uint8_t* w_raw, const float* x_f32, float* y_f32,
                              int M, int N, int K, void* stream) noexcept {
    if (!qwen4_xe2_w3_iq_dpas_enabled(stream)) return false;
    if (!w_raw || !x_f32 || !y_f32 || M < 64 || N < 1 || K < 256 || (K % 256) != 0 || ((uintptr_t) w_raw & 3u) != 0)
        return false;
    if (quant_type != kQtIQ2XS && quant_type != kQtIQ3XXS && quant_type != kQtIQ3S &&
        quant_type != kQtIQ2S && quant_type != kQtIQ2XXS)
        return false;

    std::lock_guard<std::mutex> lk(g_w3_mu);
    try {
        sycl::queue& q = *strata::q_of(stream);
        const int cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8);
        const size_t need = act2_bytes(Act::Q8_K, M, K);
        if (!g_w3.d_iq_act || g_w3.d_iq_act_bytes < need || (g_w3.q && g_w3.q != &q)) {
            if (g_w3.d_iq_act && g_w3.q) sycl::free(g_w3.d_iq_act, *g_w3.q);
            g_w3.d_iq_act = sycl::aligned_alloc_device<uint8_t>(64, need, q);
            if (!g_w3.d_iq_act) return false;
            g_w3.d_iq_act_bytes = need;
            if (!g_w3.q) g_w3.q = &q;
        }
        const uint8_t* tbl = g_w3.tables.table_for(q, quant_type);
        if (!tbl) return false;
        quantize2<Q4_K>(q, ActArgs{x_f32, g_w3.d_iq_act, M, K});
        const IqArgs args{w_raw, g_w3.d_iq_act, y_f32, M, N, K, tbl};
        switch (quant_type) {
            case kQtIQ2XS:  iq_gemm<RawIQ2_XS>(q, plan_iq<RawIQ2_XS>(M, N, K, cores), args); return true;
            case kQtIQ3XXS: iq_gemm<RawIQ3_XXS>(q, plan_iq<RawIQ3_XXS>(M, N, K, cores), args); return true;
            case kQtIQ3S:   iq_gemm<RawIQ3_S>(q, plan_iq<RawIQ3_S>(M, N, K, cores), args); return true;
            case kQtIQ2S:   iq_gemm<RawIQ2_S>(q, plan_iq<RawIQ2_S>(M, N, K, cores), args); return true;
            case kQtIQ2XXS: iq_gemm<RawIQ2_XXS>(q, plan_iq<RawIQ2_XXS>(M, N, K, cores), args); return true;
            default: return false;
        }
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w3_try_iq_gemm_f16(int quant_type, const uint8_t* w_raw, const uint16_t* x_f16, float* y_f32,
                                  int M, int N, int K, void* stream) noexcept {
    if (!qwen4_xe2_w3_iq_dpas_enabled(stream)) return false;
    if (!w_raw || !x_f16 || !y_f32 || M < 64 || N < 1 || K < 256 || (K % 256) != 0 || ((uintptr_t) w_raw & 3u) != 0)
        return false;
    if (quant_type != kQtIQ2XS && quant_type != kQtIQ3XXS && quant_type != kQtIQ3S &&
        quant_type != kQtIQ2S && quant_type != kQtIQ2XXS)
        return false;

    float* xf32 = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_w3_mu);
        try {
            sycl::queue& q = *strata::q_of(stream);
            const size_t elems = (size_t) M * (size_t) K;
            if (!g_w3.d_iq_xf32 || g_w3.d_iq_xf32_elems < elems || (g_w3.q && g_w3.q != &q)) {
                if (g_w3.d_iq_xf32 && g_w3.q) sycl::free(g_w3.d_iq_xf32, *g_w3.q);
                g_w3.d_iq_xf32 = sycl::aligned_alloc_device<float>(64, elems, q);
                if (!g_w3.d_iq_xf32) return false;
                g_w3.d_iq_xf32_elems = elems;
                if (!g_w3.q) g_w3.q = &q;
            }
            xf32 = g_w3.d_iq_xf32;
            const size_t local = 256;
            const size_t global = ((elems + local - 1) / local) * local;
            q.parallel_for(sycl::nd_range<1>(global, local), WidenF16ToF32Kernel{x_f16, xf32, elems});
        } catch (...) {
            return false;
        }
    }
    return qwen4_xe2_w3_try_iq_gemm(quant_type, w_raw, xf32, y_f32, M, N, K, stream);
}

bool qwen4_xe2_w3_try_rmsnorm_q8_1(float* x_inout, const float* add0, const float* weight,
                                   float* v_out, void* q8_1_out, int M, int K, float eps,
                                   void* stream) noexcept {
    if (!qwen4_xe2_w3_rmsnorm_q81_enabled(stream)) return false;
    if (!x_inout || !q8_1_out || M < 1 || K < 64 || (K % 64) != 0 || K > 16384 || ((uintptr_t) q8_1_out & 63u) != 0)
        return false;
    try {
        sycl::queue& q = *strata::q_of(stream);
        Norm3Args a{};
        a.x = x_inout;
        a.add[0] = add0;
        a.scale[0] = add0 ? 1.0f : 0.0f;
        a.weight = weight;
        a.v = v_out;
        a.act = static_cast<uint8_t*>(q8_1_out);
        a.M = M;
        a.K = K;
        a.streams = 1;
        a.tok_step = 1;
        a.eps = eps;
        norm3<Act::Q8_0>(q, Out3::Q8_1, a);
        return true;
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w3_replay_supported(void* stream, bool may_change, std::string* why) noexcept {
    if (!is_bmg_stream(stream)) {
        if (why) *why = "not a Battlemage in-order SYCL queue";
        return false;
    }
    try {
        return Replay::possible(*strata::q_of(stream), may_change, why);
    } catch (...) {
        return false;
    }
}

}  // namespace strata::kernels
