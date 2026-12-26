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
    sycl::queue* pf_q = nullptr;
    sycl::queue* iq_q = nullptr;
    uint8_t* d_iq_act = nullptr;
    size_t d_iq_act_bytes = 0;
    float* d_iq_xf32 = nullptr;
    size_t d_iq_xf32_elems = 0;

    // --- Wave-3 Gated DeltaNet (`xe2_gdn`) decode + prefill state ---
    bool gdn_ready = false;
    int gdn_layers = 0;
    int gdn_hk = 0, gdn_hv = 0, gdn_dv = 0, gdn_max_t = 0;
    GdnShape gdn_shape{};
    std::vector<uint8_t*> d_gdn_states;
    uint8_t** d_gdn_states_ptr = nullptr;
    std::vector<float*> d_gdn_taps;
    std::vector<float*> d_gdn_gain;
    std::vector<const float*> d_gdn_bias;
    std::vector<const float*> d_gdn_norm_w;
    float* d_gdn_ab = nullptr;
    // Flat-state sync tracking (auto-syncs after prefill / reset / new session)
    float* gdn_synced_ss = nullptr;
    int64_t gdn_synced_ord0 = 0;
    uint64_t gdn_synced_floats = 0;
    int64_t gdn_synced_pos = -1;
    bool gdn_decode_dirty = false;
    // Prefill scratch + cached transposed taps/gains keyed by conv_w pointer
    uint8_t* d_gdn_pf_state = nullptr;
    size_t d_gdn_pf_state_bytes = 0;
    uint8_t* d_gdn_pf_work = nullptr;
    size_t d_gdn_pf_work_bytes = 0;
    float* d_gdn_pf_out = nullptr;
    size_t d_gdn_pf_out_elems = 0;
    std::unordered_map<const float*, float*> pf_taps_cache;
    std::unordered_map<const float*, float*> pf_gain_cache;

    std::vector<Qwen4W3MoeLayerDesc> layer_descs;
    std::vector<int32_t> h_res_snap;
    std::vector<MoeW3LayerCache> layers;

    void release() {
        if (!q && !pf_q && !iq_q) return;
        if (q) {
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
            for (auto* p : d_gdn_states) if (p) sycl::free(p, *q);
            d_gdn_states.clear();
            if (d_gdn_states_ptr) { sycl::free(d_gdn_states_ptr, *q); d_gdn_states_ptr = nullptr; }
            for (auto* p : d_gdn_taps) if (p) sycl::free(p, *q);
            d_gdn_taps.clear();
            for (auto* p : d_gdn_gain) if (p) sycl::free(p, *q);
            d_gdn_gain.clear();
            d_gdn_bias.clear();
            d_gdn_norm_w.clear();
            if (d_gdn_ab) { sycl::free(d_gdn_ab, *q); d_gdn_ab = nullptr; }
            tables.release(*q);
            q = nullptr;
        } else if (iq_q) {
            tables.release(*iq_q);
        }
        if (iq_q) {
            if (d_iq_act) { sycl::free(d_iq_act, *iq_q); d_iq_act = nullptr; }
            if (d_iq_xf32) { sycl::free(d_iq_xf32, *iq_q); d_iq_xf32 = nullptr; }
            iq_q = nullptr;
        }
        if (pf_q) {
            if (d_gdn_pf_state) { sycl::free(d_gdn_pf_state, *pf_q); d_gdn_pf_state = nullptr; }
            if (d_gdn_pf_work) { sycl::free(d_gdn_pf_work, *pf_q); d_gdn_pf_work = nullptr; }
            if (d_gdn_pf_out) { sycl::free(d_gdn_pf_out, *pf_q); d_gdn_pf_out = nullptr; }
            for (auto& kv : pf_taps_cache) if (kv.second) sycl::free(kv.second, *pf_q);
            pf_taps_cache.clear();
            for (auto& kv : pf_gain_cache) if (kv.second) sycl::free(kv.second, *pf_q);
            pf_gain_cache.clear();
            pf_q = nullptr;
        }
        gdn_ready = false;
        gdn_layers = gdn_hk = gdn_hv = gdn_dv = gdn_max_t = 0;
        gdn_synced_ss = nullptr; gdn_synced_pos = -1; gdn_decode_dirty = false;
        d_gdn_pf_state_bytes = d_gdn_pf_work_bytes = d_gdn_pf_out_elems = 0;
        d_act_bytes = d_h_bytes = d_state_bytes = d_plan_bytes = d_y_elems = d_iq_act_bytes = d_iq_xf32_elems = 0;
        ready = false;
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
        if (!g_w3.d_iq_act || g_w3.d_iq_act_bytes < need || (g_w3.iq_q && g_w3.iq_q != &q)) {
            if (g_w3.d_iq_act && g_w3.iq_q) sycl::free(g_w3.d_iq_act, *g_w3.iq_q);
            g_w3.d_iq_act = sycl::aligned_alloc_device<uint8_t>(64, need, q);
            if (!g_w3.d_iq_act) return false;
            g_w3.d_iq_act_bytes = need;
            g_w3.iq_q = &q;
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
            if (!g_w3.d_iq_xf32 || g_w3.d_iq_xf32_elems < elems || (g_w3.iq_q && g_w3.iq_q != &q)) {
                if (g_w3.d_iq_xf32 && g_w3.iq_q) sycl::free(g_w3.d_iq_xf32, *g_w3.iq_q);
                g_w3.d_iq_xf32 = sycl::aligned_alloc_device<float>(64, elems, q);
                if (!g_w3.d_iq_xf32) return false;
                g_w3.d_iq_xf32_elems = elems;
                g_w3.iq_q = &q;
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
#if defined(_WIN32)
    (void) stream;
    (void) may_change;
    if (why) *why = "Windows WDDM uses SYCL command_graph; raw L0 Replay disabled";
    return false;
#else
    if (!is_bmg_stream(stream)) {
        if (why) *why = "not a Battlemage in-order SYCL queue";
        return false;
    }
    try {
        return Replay::possible(*strata::q_of(stream), may_change, why);
    } catch (...) {
        return false;
    }
#endif
}

namespace {

// Pack Strata flat GDN state [128][Hv][128] + conv [C][3] -> xe2 ring state (at pos=0).
struct GdnPackFromFlatKernel {
    const float* state_flat;
    const float* conv_flat;
    uint8_t* state_ring;
    GdnShape s;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const int Hv = s.Hv, Dv = s.Dv, C = s.C;
        const size_t n_state = (size_t) Hv * 128 * (size_t) Dv;
        if (idx < n_state) {
            const int h = (int) (idx / (128u * (size_t) Dv));
            const int rem = (int) (idx % (128u * (size_t) Dv));
            const int k = rem / Dv;
            const int col = rem % Dv;
            const int cb = col / 8, j = col % 8, c = k / 16, r = k % 16;
            const float v = state_flat[((size_t) k * Hv + h) * Dv + col];
            float* blk = reinterpret_cast<float*>(state_ring + gdn_block_bytes(s) * ((size_t) h * gdn_blocks(s) + cb));
            blk[(c * 8 + j) * 16 + r] = v;
        }
        if (idx < (size_t) C) {
            float* rows = reinterpret_cast<float*>(state_ring + gdn_rows_at(s));
            rows[(size_t) 29 * C + idx] = conv_flat[idx * 3 + 0];
            rows[(size_t) 30 * C + idx] = conv_flat[idx * 3 + 1];
            rows[(size_t) 31 * C + idx] = conv_flat[idx * 3 + 2];
        }
        const size_t n_cnt = (size_t) (Hv * Dv + 4095) / 4096 * 16;
        if (idx < n_cnt) {
            reinterpret_cast<uint32_t*>(state_ring + gdn_count_at(s))[idx] = 0u;
        }
    }
};

// Unpack xe2 ring state (at ring cursor `pos`) -> Strata flat GDN state [128][Hv][128] + conv [C][3].
struct GdnUnpackToFlatKernel {
    const uint8_t* state_ring;
    float* state_flat;
    float* conv_flat;
    GdnShape s;
    int pos;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const int Hv = s.Hv, Dv = s.Dv, C = s.C;
        const size_t n_state = (size_t) Hv * 128 * (size_t) Dv;
        if (idx < n_state) {
            const int h = (int) (idx / (128u * (size_t) Dv));
            const int rem = (int) (idx % (128u * (size_t) Dv));
            const int k = rem / Dv;
            const int col = rem % Dv;
            const int cb = col / 8, j = col % 8, c = k / 16, r = k % 16;
            const float* blk = reinterpret_cast<const float*>(state_ring + gdn_block_bytes(s) * ((size_t) h * gdn_blocks(s) + cb));
            state_flat[((size_t) k * Hv + h) * Dv + col] = blk[(c * 8 + j) * 16 + r];
        }
        if (idx < (size_t) C) {
            const float* rows = reinterpret_cast<const float*>(state_ring + gdn_rows_at(s));
            const int r0 = (pos - 3) & (kGdnRing - 1);
            const int r1 = (pos - 2) & (kGdnRing - 1);
            const int r2 = (pos - 1) & (kGdnRing - 1);
            conv_flat[idx * 3 + 0] = rows[(size_t) r0 * C + idx];
            conv_flat[idx * 3 + 1] = rows[(size_t) r1 * C + idx];
            conv_flat[idx * 3 + 2] = rows[(size_t) r2 * C + idx];
        }
    }
};

// Raw BF16 projection for a [n_tok][Hv] and b [n_tok][Hv] interleaved as [n_tok][2*Hv] FP32.
struct GdnAbRawKernel {
    const float* x;
    const uint16_t* wa;
    const uint16_t* wb;
    float* ab_out;
    int n_embd;
    int Hv;
    int n_tok;
    void operator()(sycl::nd_item<1> it) const {
        const int row = (int) it.get_group(0);
        const int lane = (int) it.get_local_id(0);
        if (row >= 2 * Hv) return;
        const bool is_b = row >= Hv;
        const int r = is_b ? row - Hv : row;
        const uint16_t* w = (is_b ? wb : wa) + (size_t) r * n_embd;
        float acc[16];
        for (int t = 0; t < n_tok; ++t) acc[t] = 0.0f;
        for (int j = lane; j < n_embd; j += 32) {
            const float wf = sycl::bit_cast<float>((uint32_t) w[j] << 16);
            for (int t = 0; t < n_tok; ++t)
                acc[t] = sycl::fma(wf, x[(size_t) t * n_embd + j], acc[t]);
        }
        auto sg = it.get_sub_group();
        for (int t = 0; t < n_tok; ++t) {
            const float sum = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (lane == 0) ab_out[(size_t) t * (2 * Hv) + row] = sum;
        }
    }
};

// Shift conv ring history rows[29..31] forward by 1 after self-commit 1-token step (rows[0] -> rows[31]).
struct GdnShiftConv1Kernel {
    uint8_t* state_ring;
    GdnShape s;
    void operator()(sycl::nd_item<1> it) const {
        const int ch = (int) it.get_global_id(0);
        if (ch >= s.C) return;
        float* rows = reinterpret_cast<float*>(state_ring + gdn_rows_at(s));
        const float r30 = rows[(size_t) 30 * s.C + ch];
        const float r31 = rows[(size_t) 31 * s.C + ch];
        const float r0  = rows[ch];
        rows[(size_t) 29 * s.C + ch] = r30;
        rows[(size_t) 30 * s.C + ch] = r31;
        rows[(size_t) 31 * s.C + ch] = r0;
    }
};

// Commit `keep = commit_dev[0]` tokens from ring (slots 0..keep-1) into S across all GDN layers (1 launch).
struct GdnCommitSAllKernel {
    uint8_t* const* states;
    const int32_t* commit_dev;
    GdnShape s;
    int n_layers;
    void operator()(sycl::nd_item<1> it) const {
        const int keep = commit_dev[0];
        if (keep <= 0) return;
        const int blk_id = (int) it.get_group(0);
        const int k = (int) it.get_local_id(0);  // 0..127
        const int blocks_per_h = gdn_blocks(s);
        const int blocks_per_l = s.Hv * blocks_per_h;
        const int gi = blk_id / blocks_per_l;
        if (gi >= n_layers) return;
        const int rem = blk_id % blocks_per_l;
        const int h = rem / blocks_per_h;
        const int cb = rem % blocks_per_h;
        const int kh = h % s.Hk;
        uint8_t* st = states[gi];
        uint8_t* blk_b = st + gdn_block_bytes(s) * ((size_t) h * blocks_per_h + cb);
        float* blk = reinterpret_cast<float*>(blk_b);
        const float* d0 = reinterpret_cast<const float*>(blk_b + 4096);
        const float* alphas = reinterpret_cast<const float*>(st + gdn_alpha_at(s)) + (size_t) h * kGdnRing;
        const float* keys = reinterpret_cast<const float*>(st + gdn_keys_at(s)) + (size_t) kh * kGdnRing * 128;
        const int c = k / 16, r = k % 16;
        float sv[8];
        for (int j = 0; j < 8; ++j) sv[j] = blk[(c * 8 + j) * 16 + r];
        for (int t = 0; t < keep; ++t) {
            const float alpha = alphas[t];
            const float kv = keys[(size_t) t * 128 + k];
            const float* dt = d0 + (size_t) t * 8;
            for (int j = 0; j < 8; ++j) sv[j] = sycl::fma(kv, dt[j], sv[j] * alpha);
        }
        for (int j = 0; j < 8; ++j) blk[(c * 8 + j) * 16 + r] = sv[j];
    }
};

// Shift conv ring history rows[29..31] forward by `keep = commit_dev[0]` across all GDN layers (1 launch).
struct GdnCommitConvAllKernel {
    uint8_t* const* states;
    const int32_t* commit_dev;
    GdnShape s;
    int n_layers;
    void operator()(sycl::nd_item<1> it) const {
        const int keep = commit_dev[0];
        if (keep <= 0) return;
        const size_t idx = it.get_global_id(0);
        const size_t total = (size_t) n_layers * (size_t) s.C;
        if (idx >= total) return;
        const int gi = (int) (idx / (size_t) s.C);
        const int ch = (int) (idx % (size_t) s.C);
        float* rows = reinterpret_cast<float*>(states[gi] + gdn_rows_at(s));
        const float h0 = rows[(size_t) 29 * s.C + ch];
        const float h1 = rows[(size_t) 30 * s.C + ch];
        const float h2 = rows[(size_t) 31 * s.C + ch];
        auto pick = [&](int p) -> float {
            if (p == 0) return h0;
            if (p == 1) return h1;
            if (p == 2) return h2;
            return rows[(size_t) (p - 3) * s.C + ch];
        };
        const float n0 = pick(keep + 0);
        const float n1 = pick(keep + 1);
        const float n2 = pick(keep + 2);
        rows[(size_t) 29 * s.C + ch] = n0;
        rows[(size_t) 30 * s.C + ch] = n1;
        rows[(size_t) 31 * s.C + ch] = n2;
    }
};

struct F32ToF16StridedKernel {
    const float* src;
    uint16_t* dst;
    int T;
    int D;
    int ld_y;
    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_id(0);
        const size_t total = (size_t) T * (size_t) D;
        if (idx >= total) return;
        const int t = (int) (idx / (size_t) D);
        const int d = (int) (idx % (size_t) D);
        const sycl::half h(src[idx]);
        uint16_t bits;
        std::memcpy(&bits, &h, 2);
        dst[(size_t) t * ld_y + d] = bits;
    }
};

float* upload_taps_transposed(sycl::queue& q, const float* dev_conv_w, int C) {
    std::vector<float> hraw((size_t) C * 4);
    q.memcpy(hraw.data(), dev_conv_w, hraw.size() * 4).wait();
    std::vector<float> htaps = gdn_taps(hraw.data(), C);
    float* dt = sycl::aligned_alloc_device<float>(64, htaps.size(), q);
    if (!dt) return nullptr;
    q.memcpy(dt, htaps.data(), htaps.size() * 4).wait();
    return dt;
}

float* upload_negated_gain(sycl::queue& q, const float* dev_ssm_a, int Hv) {
    std::vector<float> ha((size_t) Hv);
    q.memcpy(ha.data(), dev_ssm_a, (size_t) Hv * 4).wait();
    for (float& v : ha) v = -v;
    float* dg = sycl::aligned_alloc_device<float>(64, (size_t) Hv, q);
    if (!dg) return nullptr;
    q.memcpy(dg, ha.data(), (size_t) Hv * 4).wait();
    return dg;
}

}  // namespace

bool qwen4_xe2_w3_prewarm_gdn(int n_gdn_layers, int Hk, int Hv, int Dv, int max_t,
                              const Qwen4W3GdnLayerDesc* layers, void* stream) noexcept {
    if (!qwen4_xe2_w3_gdn_enabled(stream)) return false;
    if (!layers || n_gdn_layers <= 0 || Hk <= 0 || Hv < Hk || (Hv % Hk) != 0 ||
        (Dv != 64 && Dv != 128 && Dv != 256) || max_t < 1 || max_t > kGdnMaxStep)
        return false;

    std::lock_guard<std::mutex> lk(g_w3_mu);
    try {
        sycl::queue* q = strata::q_of(stream);
        if (g_w3.gdn_ready && g_w3.q == q && g_w3.gdn_layers == n_gdn_layers &&
            g_w3.gdn_hk == Hk && g_w3.gdn_hv == Hv && g_w3.gdn_dv == Dv && g_w3.gdn_max_t >= max_t)
            return true;

        if (g_w3.q && g_w3.q != q) g_w3.release();
        if (!g_w3.q) g_w3.q = q;

        // Release any previous GDN decode allocations cleanly
        for (auto* p : g_w3.d_gdn_states) if (p) sycl::free(p, *q);
        g_w3.d_gdn_states.clear();
        if (g_w3.d_gdn_states_ptr) { sycl::free(g_w3.d_gdn_states_ptr, *q); g_w3.d_gdn_states_ptr = nullptr; }
        for (auto* p : g_w3.d_gdn_taps) if (p) sycl::free(p, *q);
        g_w3.d_gdn_taps.clear();
        for (auto* p : g_w3.d_gdn_gain) if (p) sycl::free(p, *q);
        g_w3.d_gdn_gain.clear();
        if (g_w3.d_gdn_ab) { sycl::free(g_w3.d_gdn_ab, *q); g_w3.d_gdn_ab = nullptr; }

        const GdnShape s = gdn_fused(Hk, Hv, Dv, 1);
        const size_t sb = gdn_state_bytes(s);
        g_w3.gdn_shape = s;
        g_w3.gdn_layers = n_gdn_layers;
        g_w3.gdn_hk = Hk;
        g_w3.gdn_hv = Hv;
        g_w3.gdn_dv = Dv;
        g_w3.gdn_max_t = max_t;
        g_w3.d_gdn_states.resize((size_t) n_gdn_layers, nullptr);
        g_w3.d_gdn_taps.resize((size_t) n_gdn_layers, nullptr);
        g_w3.d_gdn_gain.resize((size_t) n_gdn_layers, nullptr);
        g_w3.d_gdn_bias.resize((size_t) n_gdn_layers, nullptr);
        g_w3.d_gdn_norm_w.resize((size_t) n_gdn_layers, nullptr);

        for (int gi = 0; gi < n_gdn_layers; ++gi) {
            if (!layers[gi].conv_w || !layers[gi].ssm_a || !layers[gi].dt_bias || !layers[gi].norm_w)
                return false;
            g_w3.d_gdn_states[(size_t) gi] = sycl::aligned_alloc_device<uint8_t>(64, sb, *q);
            g_w3.d_gdn_taps[(size_t) gi] = upload_taps_transposed(*q, layers[gi].conv_w, s.C);
            g_w3.d_gdn_gain[(size_t) gi] = upload_negated_gain(*q, layers[gi].ssm_a, Hv);
            g_w3.d_gdn_bias[(size_t) gi] = layers[gi].dt_bias;
            g_w3.d_gdn_norm_w[(size_t) gi] = layers[gi].norm_w;
            if (!g_w3.d_gdn_states[(size_t) gi] || !g_w3.d_gdn_taps[(size_t) gi] || !g_w3.d_gdn_gain[(size_t) gi])
                return false;
            q->memset(g_w3.d_gdn_states[(size_t) gi], 0, sb);
        }
        g_w3.d_gdn_states_ptr = sycl::aligned_alloc_device<uint8_t*>(64, (size_t) n_gdn_layers, *q);
        g_w3.d_gdn_ab = sycl::aligned_alloc_device<float>(64, (size_t) max_t * (size_t) (2 * Hv), *q);
        if (!g_w3.d_gdn_states_ptr || !g_w3.d_gdn_ab) return false;
        q->memcpy(g_w3.d_gdn_states_ptr, g_w3.d_gdn_states.data(), (size_t) n_gdn_layers * sizeof(uint8_t*)).wait();

        g_w3.gdn_synced_ss = nullptr;
        g_w3.gdn_synced_pos = -1;
        g_w3.gdn_decode_dirty = false;
        g_w3.gdn_ready = true;
        std::fprintf(stderr, "strata xe2-w3: prewarmed 1-launch fused GDN decode for %d layers (%.1f MiB ring states)\n",
                     n_gdn_layers, (double) n_gdn_layers * (double) sb / 1048576.0);
        return true;
    } catch (...) {
        return false;
    }
}

void qwen4_xe2_w3_gdn_ensure_synced(float* ss_gdn_state, int64_t gdn_ord0, uint64_t gdn_floats,
                                    int64_t pos0, void* stream) noexcept {
    if (!ss_gdn_state || !stream) return;
    std::lock_guard<std::mutex> lk(g_w3_mu);
    if (!g_w3.gdn_ready || !g_w3.q || g_w3.q != strata::q_of(stream)) return;
    if (g_w3.gdn_synced_ss == ss_gdn_state && g_w3.gdn_synced_ord0 == gdn_ord0 &&
        g_w3.gdn_synced_pos == pos0)
        return;
    try {
        sycl::queue& q = *g_w3.q;
        const GdnShape s = g_w3.gdn_shape;
        const size_t state_floats = (size_t) 128 * (size_t) s.Hv * (size_t) s.Dv;
        const size_t total = std::max(state_floats, (size_t) s.C);
        const size_t local = 256;
        const size_t global = ((total + local - 1) / local) * local;
        for (int gi = 0; gi < g_w3.gdn_layers; ++gi) {
            const float* st_flat = ss_gdn_state + (size_t) (gi - gdn_ord0) * gdn_floats;
            const float* cv_flat = st_flat + state_floats;
            q.parallel_for(sycl::nd_range<1>(global, local),
                           GdnPackFromFlatKernel{st_flat, cv_flat, g_w3.d_gdn_states[(size_t) gi], s});
        }
        g_w3.gdn_synced_ss = ss_gdn_state;
        g_w3.gdn_synced_ord0 = gdn_ord0;
        g_w3.gdn_synced_floats = gdn_floats;
        g_w3.gdn_synced_pos = pos0;
        g_w3.gdn_decode_dirty = false;
    } catch (...) {
    }
}

void qwen4_xe2_w3_gdn_note_commit(int64_t new_pos) noexcept {
    std::lock_guard<std::mutex> lk(g_w3_mu);
    if (g_w3.gdn_ready) {
        g_w3.gdn_synced_pos = new_pos;
        g_w3.gdn_decode_dirty = true;
    }
}

void qwen4_xe2_w3_gdn_flush_to_flat(float* ss_gdn_state, int64_t gdn_ord0, uint64_t gdn_floats,
                                    void* stream) noexcept {
    if (!ss_gdn_state || !stream) return;
    std::lock_guard<std::mutex> lk(g_w3_mu);
    if (!g_w3.gdn_ready || !g_w3.gdn_decode_dirty || !g_w3.q || g_w3.q != strata::q_of(stream)) return;
    if (g_w3.gdn_synced_ss != ss_gdn_state || g_w3.gdn_synced_ord0 != gdn_ord0) return;
    try {
        sycl::queue& q = *g_w3.q;
        const GdnShape s = g_w3.gdn_shape;
        const size_t state_floats = (size_t) 128 * (size_t) s.Hv * (size_t) s.Dv;
        const size_t total = std::max(state_floats, (size_t) s.C);
        const size_t local = 256;
        const size_t global = ((total + local - 1) / local) * local;
        for (int gi = 0; gi < g_w3.gdn_layers; ++gi) {
            float* st_flat = ss_gdn_state + (size_t) (gi - gdn_ord0) * gdn_floats;
            float* cv_flat = st_flat + state_floats;
            q.parallel_for(sycl::nd_range<1>(global, local),
                           GdnUnpackToFlatKernel{g_w3.d_gdn_states[(size_t) gi], st_flat, cv_flat, s, 0});
        }
        g_w3.gdn_decode_dirty = false;
        g_w3.gdn_synced_pos = -1;  // force re-sync on next decode turn after prefill modifies flat state
    } catch (...) {
    }
}

bool qwen4_xe2_w3_try_gdn_decode(int gdn_idx, int n_tok, int n_embd, int Hk, int Hv, int Dv,
                                 const float* xm, const uint16_t* wa_bf16, const uint16_t* wb_bf16,
                                 const float* qkv, const float* z, float eps, bool self_commit,
                                 float* y_scratch, void* xq_out, void* stream) noexcept {
    if (!qwen4_xe2_w3_gdn_enabled(stream)) return false;
    if (!xm || !wa_bf16 || !wb_bf16 || !qkv || !z || !y_scratch || !xq_out) return false;
    if (n_tok < 1 || n_tok > kGdnMaxStep || ((uintptr_t) qkv & 63u) != 0) return false;

    std::lock_guard<std::mutex> lk(g_w3_mu);
    if (!g_w3.gdn_ready || !g_w3.q || g_w3.q != strata::q_of(stream)) return false;
    if (gdn_idx < 0 || gdn_idx >= g_w3.gdn_layers || n_tok > g_w3.gdn_max_t ||
        Hk != g_w3.gdn_hk || Hv != g_w3.gdn_hv || Dv != g_w3.gdn_dv)
        return false;

    try {
        sycl::queue& q = *g_w3.q;
        const GdnShape s = g_w3.gdn_shape;

        // 1. Project raw a, b [n_tok][2*Hv] from BF16 weights wa, wb.
        q.parallel_for(sycl::nd_range<1>((size_t) (2 * Hv) * 32, 32),
                       GdnAbRawKernel{xm, wa_bf16, wb_bf16, g_w3.d_gdn_ab, n_embd, Hv, n_tok});

        // 2. 1-launch fused Qwen4 GDN step -> writes Q8_1 blocks directly into xq_out!
        GdnArgs g{};
        g.s = s;
        g.M = n_tok;
        g.x = qkv;
        g.x_tok = s.C;
        g.w = g_w3.d_gdn_taps[(size_t) gdn_idx];
        g.silu = true;
        g.unit = true;
        g.eps_unit = eps;
        g.q_scale = 1.0f / std::sqrt((float) kGdnKey);
        g.k_scale = 1.0f;
        g.a = g_w3.d_gdn_ab;
        g.a_tok = 2 * Hv;
        g.a_head = 1;
        g.gain = g_w3.d_gdn_gain[(size_t) gdn_idx];
        g.bias = g_w3.d_gdn_bias[(size_t) gdn_idx];
        g.b = g_w3.d_gdn_ab + Hv;
        g.b_tok = 2 * Hv;
        g.b_head = 1;
        g.b_sub = 0;
        g.beta_scale = 1.0f;
        g.z = z;
        g.z_tok = Hv * Dv;
        g.gate_sigmoid = true;
        g.key_mod = true;
        g.weight = g_w3.d_gdn_norm_w[(size_t) gdn_idx];
        g.weight_head = 0;
        g.eps_norm = eps;
        g.out = y_scratch;
        g.act = static_cast<uint8_t*>(xq_out);
        g.state = g_w3.d_gdn_states[(size_t) gdn_idx];

        GdnCursor at_fixed{0, 0};
        gdn_step<Act::Q8_0>(q, Out3::Q8_1, g, at_fixed, {}, self_commit ? 0 : 16);

        // 3. On 1-token self-commit, shift conv history rows[29..31] forward by 1 so pos=0 stays invariant.
        if (self_commit) {
            const size_t local = 256;
            const size_t global = (((size_t) s.C + local - 1) / local) * local;
            q.parallel_for(sycl::nd_range<1>(global, local),
                           GdnShiftConv1Kernel{g_w3.d_gdn_states[(size_t) gdn_idx], s});
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w3_gdn_commit_all(const int32_t* commit_dev, void* stream) noexcept {
    if (!qwen4_xe2_w3_gdn_enabled(stream) || !commit_dev) return false;
    std::lock_guard<std::mutex> lk(g_w3_mu);
    if (!g_w3.gdn_ready || !g_w3.q || g_w3.q != strata::q_of(stream)) return false;
    try {
        sycl::queue& q = *g_w3.q;
        const GdnShape s = g_w3.gdn_shape;
        const size_t n_blk = (size_t) g_w3.gdn_layers * (size_t) s.Hv * (size_t) gdn_blocks(s);
        q.parallel_for(sycl::nd_range<1>(n_blk * 128, 128),
                       GdnCommitSAllKernel{g_w3.d_gdn_states_ptr, commit_dev, s, g_w3.gdn_layers});
        const size_t n_conv = (size_t) g_w3.gdn_layers * (size_t) s.C;
        const size_t local = 256;
        const size_t global = ((n_conv + local - 1) / local) * local;
        q.parallel_for(sycl::nd_range<1>(global, local),
                       GdnCommitConvAllKernel{g_w3.d_gdn_states_ptr, commit_dev, s, g_w3.gdn_layers});
        return true;
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w3_try_gdn_prefill(int gdn_idx, int Hk, int Hv, int Dv, int T,
                                  float* state_flat, float* conv_flat,
                                  const float* qkv, const float* ab, const float* z,
                                  const float* conv_w, const float* dt_bias, const float* ssm_a,
                                  const float* norm_w, uint16_t* y_h, int ld_y, float eps,
                                  void* stream) noexcept {
    (void) gdn_idx;
    if (!qwen4_xe2_w3_gdn_enabled(stream)) return false;
    if (!state_flat || !conv_flat || !qkv || !ab || !z || !conv_w || !dt_bias || !ssm_a || !norm_w || !y_h)
        return false;
    if (T < 1 || Hk <= 0 || Hv < Hk || (Hv % Hk) != 0 || (Dv != 64 && Dv != 128 && Dv != 256) ||
        ((uintptr_t) qkv & 63u) != 0)
        return false;

    std::lock_guard<std::mutex> lk(g_w3_mu);
    try {
        sycl::queue& q = *strata::q_of(stream);
        if (g_w3.pf_q && g_w3.pf_q != &q) {
            if (g_w3.d_gdn_pf_state) { sycl::free(g_w3.d_gdn_pf_state, *g_w3.pf_q); g_w3.d_gdn_pf_state = nullptr; }
            if (g_w3.d_gdn_pf_work) { sycl::free(g_w3.d_gdn_pf_work, *g_w3.pf_q); g_w3.d_gdn_pf_work = nullptr; }
            if (g_w3.d_gdn_pf_out) { sycl::free(g_w3.d_gdn_pf_out, *g_w3.pf_q); g_w3.d_gdn_pf_out = nullptr; }
            for (auto& kv : g_w3.pf_taps_cache) if (kv.second) sycl::free(kv.second, *g_w3.pf_q);
            g_w3.pf_taps_cache.clear();
            for (auto& kv : g_w3.pf_gain_cache) if (kv.second) sycl::free(kv.second, *g_w3.pf_q);
            g_w3.pf_gain_cache.clear();
            g_w3.d_gdn_pf_state_bytes = g_w3.d_gdn_pf_work_bytes = g_w3.d_gdn_pf_out_elems = 0;
        }
        g_w3.pf_q = &q;

        const GdnShape s = gdn_fused(Hk, Hv, Dv, 1);
        const size_t sb = gdn_state_bytes(s);
        if (!g_w3.d_gdn_pf_state || g_w3.d_gdn_pf_state_bytes < sb) {
            if (g_w3.d_gdn_pf_state) sycl::free(g_w3.d_gdn_pf_state, q);
            g_w3.d_gdn_pf_state = sycl::aligned_alloc_device<uint8_t>(64, sb, q);
            if (!g_w3.d_gdn_pf_state) return false;
            g_w3.d_gdn_pf_state_bytes = sb;
        }
        const size_t wb = std::min(gdn_work_bytes(s, T), gdn_work_bytes(s, std::min(T, 512)));
        if (!g_w3.d_gdn_pf_work || g_w3.d_gdn_pf_work_bytes < wb) {
            if (g_w3.d_gdn_pf_work) sycl::free(g_w3.d_gdn_pf_work, q);
            g_w3.d_gdn_pf_work = sycl::aligned_alloc_device<uint8_t>(64, wb, q);
            if (!g_w3.d_gdn_pf_work) return false;
            g_w3.d_gdn_pf_work_bytes = wb;
        }
        const int D = Hv * Dv;
        const size_t out_elems = (size_t) T * (size_t) D;
        if (!g_w3.d_gdn_pf_out || g_w3.d_gdn_pf_out_elems < out_elems) {
            if (g_w3.d_gdn_pf_out) sycl::free(g_w3.d_gdn_pf_out, q);
            g_w3.d_gdn_pf_out = sycl::aligned_alloc_device<float>(64, out_elems, q);
            if (!g_w3.d_gdn_pf_out) return false;
            g_w3.d_gdn_pf_out_elems = out_elems;
        }

        float*& dtaps = g_w3.pf_taps_cache[conv_w];
        if (!dtaps) {
            dtaps = upload_taps_transposed(q, conv_w, s.C);
            if (!dtaps) return false;
        }
        float*& dgain = g_w3.pf_gain_cache[ssm_a];
        if (!dgain) {
            dgain = upload_negated_gain(q, ssm_a, Hv);
            if (!dgain) return false;
        }

        const size_t state_floats = (size_t) 128 * (size_t) Hv * (size_t) Dv;
        const size_t pack_total = std::max(state_floats, (size_t) s.C);
        const size_t local = 256;
        const size_t pack_global = ((pack_total + local - 1) / local) * local;
        q.parallel_for(sycl::nd_range<1>(pack_global, local),
                       GdnPackFromFlatKernel{state_flat, conv_flat, g_w3.d_gdn_pf_state, s});

        GdnArgs g{};
        g.s = s;
        g.M = T;
        g.x = qkv;
        g.x_tok = s.C;
        g.w = dtaps;
        g.silu = true;
        g.unit = true;
        g.eps_unit = eps;
        g.q_scale = 1.0f / std::sqrt((float) kGdnKey);
        g.k_scale = 1.0f;
        g.a = ab;
        g.a_tok = 2 * Hv;
        g.a_head = 1;
        g.gain = dgain;
        g.bias = dt_bias;
        g.b = ab + Hv;
        g.b_tok = 2 * Hv;
        g.b_head = 1;
        g.b_sub = 0;
        g.beta_scale = 1.0f;
        g.z = z;
        g.z_tok = D;
        g.gate_sigmoid = true;
        g.key_mod = true;
        g.weight = norm_w;
        g.weight_head = 0;
        g.eps_norm = eps;
        g.out = g_w3.d_gdn_pf_out;
        g.state = g_w3.d_gdn_pf_state;
        g.work = g_w3.d_gdn_pf_work;
        g.work_bytes = g_w3.d_gdn_pf_work_bytes;

        GdnCursor at{0, 0};
        gdn_prefill(q, g, at);

        q.parallel_for(sycl::nd_range<1>(pack_global, local),
                       GdnUnpackToFlatKernel{g_w3.d_gdn_pf_state, state_flat, conv_flat, s, at.pos});

        const size_t conv_global = ((out_elems + local - 1) / local) * local;
        q.parallel_for(sycl::nd_range<1>(conv_global, local),
                       F32ToF16StridedKernel{g_w3.d_gdn_pf_out, y_h, T, D, ld_y});
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace strata::kernels
