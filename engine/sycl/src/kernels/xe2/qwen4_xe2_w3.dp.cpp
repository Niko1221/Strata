// SPDX-License-Identifier: MIT
// qwen4_xe2_w3.dp.cpp - Wave-3 Intel Arc Pro B70 (Xe2 / BMG) Qwen4-35B-A3B engine adapter (MoE, IQ-DPAS, Norm3, Replay).
// NOTE: Include xe2_* headers BEFORE strata/sycl_queue.hpp so Windows <windows.h> macros (FAR, MSG) never collide!
#include "strata/xe2/xe2_gemm2_api.hpp"
#include "strata/xe2/xe2_iqx_api.hpp"
#include "strata/xe2/xe2_kvpack_api.hpp"
#include "strata/xe2/xe2_moe3_api.hpp"
#include "strata/xe2/xe2_norm3_api.hpp"
#include "strata/xe2/xe2_qwen4_formats.hpp"
#include "strata/xe2/xe2_replay.hpp"
#include "strata/xe2/xe2_router_api.hpp"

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
#include <vector>

namespace strata::kernels {

void qwen4_xe2_w3_gdn_release_internal() noexcept;
void qwen4_xe2_w3_gdn_get_counts(uint64_t& dec_hits, uint64_t& pf_hits, uint64_t& commit_hits) noexcept;
void qwen4_xe2_w4_head_release_internal() noexcept;
void qwen4_xe2_w4_head_get_counts(uint64_t& argmax_hits, uint64_t& logits_hits) noexcept;
#ifdef STRATA_Q4_LITE
bool qwen4_xe2_w4_head_is_active() noexcept;
#endif
#ifdef STRATA_Q4_LITE
void qwen4_xe2_w4_moep_release_internal() noexcept;
void qwen4_xe2_w4_moep_get_counts(uint64_t& hits, uint64_t& gave_up) noexcept;
void qwen4_xe2_w4_stream_release_internal() noexcept;
void qwen4_xe2_w4_stream_get_counts(uint64_t& layer_hits, uint64_t& vram_hits,
                                    uint64_t& pcie_reads, uint64_t& swaps) noexcept;
#endif

namespace {

std::atomic<uint64_t> g_w3_moe_hits{0};
std::atomic<uint64_t> g_w3_iq_dpas_hits{0};
std::atomic<uint64_t> g_w3_norm3_hits{0};
std::atomic<uint64_t> g_w3_jobs_hits{0};
std::atomic<uint64_t> g_w3_kvpack_hits{0};

using namespace strata::xe2;

constexpr int kQtQ4_0   = 2;
constexpr int kQtQ8_0   = 8;
constexpr int kQtQ4K    = 12;
constexpr int kQtIQ2XXS = 16;
constexpr int kQtIQ2XS  = 17;
constexpr int kQtIQ3XXS = 18;
constexpr int kQtIQ4NL  = 20;
constexpr int kQtIQ3S   = 21;
constexpr int kQtIQ2S   = 22;

bool flag_on(const char* specific, const char* master = "STRATA_B70_W3", bool default_val = false) noexcept {
    if (const char* v = std::getenv(specific); v != nullptr && v[0] != '\0')
        return v[0] != '0';
    if (master != nullptr) {
        if (const char* m = std::getenv(master); m != nullptr && m[0] != '\0')
            return m[0] != '0';
    }
    return default_val;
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
            case kQtIQ2XS:  if (!iq2_xs) iq2_xs = upload_table<IQ2_XS>(q, iq2xs_grid); return iq2_xs;
            case kQtIQ3XXS: if (!iq3_xxs) iq3_xxs = upload_table<IQ3_XXS>(q, iq3xxs_grid); return iq3_xxs;
            case kQtIQ3S:   if (!iq3_s) iq3_s = upload_table<IQ3_S>(q, iq3s_grid); return iq3_s;
            case kQtIQ2S:   if (!iq2_s) iq2_s = upload_table<IQ2_S>(q, iq2s_grid); return iq2_s;
            case kQtIQ2XXS: if (!iq2_xxs) iq2_xxs = upload_table<IQ2_XXS>(q, iq2xxs_grid); return iq2_xxs;
            default: return nullptr;
        }
    }
};

struct MoeW3LayerCache {
    int gu_type = -1;
    int d_type = -1;
    Moe3Expert* dexperts = nullptr;
    std::vector<Moe3Layer*> dlayers;
    std::vector<Moe3Head*> dheads;
};

struct Gemm2JobsEntry {
    int quant_type = -1;
    int M = 0;
    int K = 0;
    int n_jobs = 0;
    uint8_t* act_ptr = nullptr;
    const uint8_t* w[8] = {};
    float* y[8] = {};
    int N[8] = {};
    JobPlan2 plan{};
    int groups = 0;
    Gemm2Job* d_jobs = nullptr;
    Gemm2Place* d_place = nullptr;
};

struct RopeTableCache {
    int n_rot = 0;
    double rope_base = 0.0;
    int max_ctx = 0;
    float* d_data = nullptr;
    size_t coarse_at = 0;
};

#ifdef STRATA_Q4_LITE
struct DeviceRopeCache {
    sycl::device dev;
    sycl::context ctx;
    std::unique_ptr<sycl::queue> own_q;
    int n_rot = 0;
    double rope_base = 0.0;
    int max_ctx = 0;
    float* d_data = nullptr;
    size_t coarse_at = 0;
};

struct DeviceW3Aux {
    sycl::device dev;
    sycl::context ctx;
    std::unique_ptr<sycl::queue> own_q;
    IqTables tables;
    uint8_t* d_iq_act = nullptr;
    size_t d_iq_act_bytes = 0;
    float* d_iq_xf32 = nullptr;
    size_t d_iq_xf32_elems = 0;
    uint8_t* d_jobs_act = nullptr;
    size_t d_jobs_act_bytes = 0;
    std::vector<Gemm2JobsEntry> jobs_cache;

    void release() {
        if (own_q) {
            for (auto& e : jobs_cache) {
                if (e.d_jobs) sycl::free(e.d_jobs, *own_q);
                if (e.d_place) sycl::free(e.d_place, *own_q);
            }
            jobs_cache.clear();
            if (d_jobs_act) { sycl::free(d_jobs_act, *own_q); d_jobs_act = nullptr; }
            d_jobs_act_bytes = 0;
            if (d_iq_act) { sycl::free(d_iq_act, *own_q); d_iq_act = nullptr; }
            d_iq_act_bytes = 0;
            if (d_iq_xf32) { sycl::free(d_iq_xf32, *own_q); d_iq_xf32 = nullptr; }
            d_iq_xf32_elems = 0;
            tables.release(*own_q);
            own_q.reset();
        }
    }
};
#endif

struct MoeW3Context {
    sycl::queue* q = nullptr;
    sycl::queue* iq_q = nullptr;
    std::unique_ptr<sycl::queue> setup_q;   // non-capturing helper queue sharing caller context for descriptor/table uploads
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
    uint8_t* d_jobs_act = nullptr;
    size_t d_jobs_act_bytes = 0;
    std::vector<Gemm2JobsEntry> jobs_cache;
#ifdef STRATA_Q4_LITE
    std::vector<DeviceRopeCache> rope_caches;
    std::vector<DeviceW3Aux> aux_caches;
#else
    RopeTableCache rope_cache;
#endif

    std::vector<Qwen4W3MoeLayerDesc> layer_descs;
    std::vector<int32_t> h_res_snap;
    std::vector<MoeW3LayerCache> layers;

#ifdef STRATA_Q4_LITE
    DeviceW3Aux& aux_for(sycl::queue& ref) {
        const sycl::device dev = ref.get_device();
        const sycl::context ctx = ref.get_context();
        for (auto& a : aux_caches) {
            if (a.dev == dev && a.ctx == ctx && a.own_q) return a;
        }
        DeviceW3Aux fresh;
        fresh.dev = dev;
        fresh.ctx = ctx;
        fresh.own_q = std::make_unique<sycl::queue>(ctx, dev, sycl::property::queue::in_order{});
        aux_caches.push_back(std::move(fresh));
        return aux_caches.back();
    }
#endif

    sycl::queue& helper_queue(sycl::queue& ref) {
        if (!setup_q || setup_q->get_device() != ref.get_device() || setup_q->get_context() != ref.get_context()) {
            release_aux();
            setup_q = std::make_unique<sycl::queue>(ref.get_context(), ref.get_device(), sycl::property::queue::in_order{});
        }
        return *setup_q;
    }

    void release_aux() {
        if (setup_q) {
            for (auto& e : jobs_cache) {
                if (e.d_jobs) sycl::free(e.d_jobs, *setup_q);
                if (e.d_place) sycl::free(e.d_place, *setup_q);
            }
            jobs_cache.clear();
            if (d_jobs_act) { sycl::free(d_jobs_act, *setup_q); d_jobs_act = nullptr; }
            d_jobs_act_bytes = 0;
#ifndef STRATA_Q4_LITE
            if (rope_cache.d_data) { sycl::free(rope_cache.d_data, *setup_q); rope_cache.d_data = nullptr; }
            rope_cache = {};
#endif
            tables.release(*setup_q);
            setup_q.reset();
        }
    }

    void release() {
#ifdef STRATA_Q4_LITE
        if (!q && !iq_q && !setup_q && rope_caches.empty() && aux_caches.empty()) return;
#else
        if (!q && !iq_q && !setup_q) return;
#endif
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
            if (!setup_q) tables.release(*q);
            q = nullptr;
        } else if (iq_q && !setup_q) {
            tables.release(*iq_q);
        }
        if (iq_q) {
            if (d_iq_act) { sycl::free(d_iq_act, *iq_q); d_iq_act = nullptr; }
            if (d_iq_xf32) { sycl::free(d_iq_xf32, *iq_q); d_iq_xf32 = nullptr; }
            iq_q = nullptr;
        }
        release_aux();
#ifdef STRATA_Q4_LITE
        for (auto& rc : rope_caches) {
            if (rc.d_data && rc.own_q) {
                sycl::free(rc.d_data, *rc.own_q);
                rc.d_data = nullptr;
            }
        }
        rope_caches.clear();
        for (auto& a : aux_caches) a.release();
        aux_caches.clear();
#endif
        d_act_bytes = d_h_bytes = d_state_bytes = d_plan_bytes = d_y_elems = d_iq_act_bytes = d_iq_xf32_elems = 0;
        ready = false;
    }
};

std::mutex g_w3_mu;
MoeW3Context g_w3;

Cost2 pair_cost(int qt) noexcept {
    switch (qt) {
        case kQtQ4K: return cost2<RawQ4_K>();
        case kQtIQ2XS: return cost2<RawIQ2_XS>();
        case kQtIQ3XXS: return cost2<RawIQ3_XXS>();
        case kQtIQ3S: return cost2<RawIQ3_S>();
        case kQtIQ4NL: return cost2<RawIQ4_NL_Q4>();
        default: return Cost2{};
    }
}

Act act_type_of(int qt) noexcept {
    return qt == kQtIQ4NL ? Act::Q8_0 : Act::Q8_K;
}

bool launch_moe3_pair(sycl::queue& q, int gu_type, int d_type, int tokens, int M,
                      const Moe3Layer* dlayer, const uint8_t* plan) {
    if (gu_type == kQtQ4K && d_type == kQtQ4K)       { moe3<RawQ4_K, RawQ4_K>(q, tokens, M, dlayer, plan); return true; }
    if (gu_type == kQtQ4K && d_type == kQtIQ4NL)     { moe3<RawQ4_K, RawIQ4_NL_Q4>(q, tokens, M, dlayer, plan); return true; }
    if (gu_type == kQtIQ2XS && d_type == kQtIQ2XS)   { moe3<RawIQ2_XS, RawIQ2_XS>(q, tokens, M, dlayer, plan); return true; }
    if (gu_type == kQtIQ3XXS && d_type == kQtIQ3XXS) { moe3<RawIQ3_XXS, RawIQ3_XXS>(q, tokens, M, dlayer, plan); return true; }
    if (gu_type == kQtIQ3S && d_type == kQtIQ3S)     { moe3<RawIQ3_S, RawIQ3_S>(q, tokens, M, dlayer, plan); return true; }
    if (gu_type == kQtIQ3S && d_type == kQtIQ4NL)    { moe3<RawIQ3_S, RawIQ4_NL_Q4>(q, tokens, M, dlayer, plan); return true; }
    if (gu_type == kQtIQ4NL && d_type == kQtIQ4NL)   { moe3<RawIQ4_NL_Q4, RawIQ4_NL_Q4>(q, tokens, M, dlayer, plan); return true; }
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

bool qwen4_xe2_w3_compiled() noexcept { return true; }
bool qwen4_xe2_w3_supported(void* stream) noexcept { return is_bmg_stream(stream); }

bool qwen4_xe2_w3_moe_enabled(void* stream) noexcept {
    // Default OFF on Arc Pro B70: even with xe2_sync.hpp atomic-load fix, graph-captured strata.exe hits
    // UR_RESULT_ERROR_DEVICE_LOST on Q4_K_S warmup; keep Wave-2 qwen4_grouped_merge_down default-ON.
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_MOE", "STRATA_B70_W3", false);
}
bool qwen4_xe2_w3_gdn_enabled(void* stream) noexcept {
    // Default OFF on Arc Pro B70: Qwen4 SYCL already ships default-ON Battlemage ESIMD dense_gdn() + qwen4_gdn_mixer_c16.
    // Real-silicon Q4_K_S A/B proved W3_GDN_DEC regresses decode -5.7% plain (98.5->92.9) / -7.0% DF2 (125.6->116.8) /
    // -20.3% partial-VRAM DF2 (62.7->50.0), and W3_GDN_PF regresses 2K PP -4.2% (5114.9->4900.7) + diverges at tok 1.
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_GDN", "STRATA_B70_W3", false);
}
bool qwen4_xe2_w3_gdn_decode_enabled(void* stream) noexcept {
    if (!is_bmg_stream(stream)) return false;
    if (const char* v = std::getenv("STRATA_B70_W3_GDN_DECODE"); v != nullptr && v[0] != '\0')
        return v[0] != '0';
    return flag_on("STRATA_B70_W3_GDN", "STRATA_B70_W3", false);
}
bool qwen4_xe2_w3_gdn_prefill_enabled(void* stream) noexcept {
    if (!is_bmg_stream(stream)) return false;
    if (const char* v = std::getenv("STRATA_B70_W3_GDN_PREFILL"); v != nullptr && v[0] != '\0')
        return v[0] != '0';
    return flag_on("STRATA_B70_W3_GDN", "STRATA_B70_W3", false);
}
bool qwen4_xe2_w3_iq_dpas_enabled(void* stream) noexcept {
    // Promoted default-ON on Arc Pro B70: raw IQ2/IQ3 DPAS prefill (M>=64) delivers +35%..+84% (up to 126.3 TF),
    // 0 B spills at GRF128, rel_l2 <= 3.7e-7, and 0 overhead on Q8_0-trunk models (4854.2 -> 4905.4 PP on Q3_K_XXS).
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_IQ_DPAS", "STRATA_B70_W3", true);
}
bool qwen4_xe2_w3_gemm_jobs_enabled(void* stream) noexcept {
    // Default OFF on Arc Pro B70: W3_JOBS regressed plain decode TG by -5.7% (98.3 -> 92.7 t/s) on 8K GSQ-RCO Q4_K_S,
    // while keeping W3_KVPACK ON alone preserves +18.1% PP (4530.5 -> 5352.5 t/s) with 0.0% TG drop (98.3 t/s).
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_JOBS", "STRATA_B70_W3", false);
}
bool qwen4_xe2_w3_rmsnorm_q81_enabled(void* stream) noexcept {
    // Promoted default-ON on Arc Pro B70: fused RMSNorm + Q8_1 quantize (0 B spills, rel_l2=6.4e-8, 7.8 us),
    // verified +0.7% MTP decode (134.7 -> 135.7 t/s, identical 36/81 acceptance) on real B70 Q4_K_S.
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_RMSNORM_Q81", "STRATA_B70_W3", true);
}
bool qwen4_xe2_w3_kvpack_enabled(void* stream) noexcept {
    // Verified on live Arc Pro B70: +2.4% decode (200.2 -> 205.1 t/s), +6.8% combined with W3_JOBS (213.8 t/s), 64/64 exact, 0 B spills.
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_QKV_ROPE_KV", "STRATA_B70_W3", true);
}
bool qwen4_xe2_w3_l0_replay_enabled(void* stream) noexcept {
    // Default OFF on Arc Pro B70: raw L0 zeCommandListImmediateAppendCommandListsExp hangs Windows WDDM driver;
    // SYCL command_graph is already default-ON (5.86x issue speedup, 0 hangs).
    return is_bmg_stream(stream) && flag_on("STRATA_B70_W3_L0_REPLAY", nullptr, false);
}

void qwen4_xe2_w3_print_startup_features(void* stream) noexcept {
    const bool bmg = is_bmg_stream(stream);
#ifdef STRATA_Q4_LITE
    std::fprintf(stderr,
                 "QWEN4_SYCL_ACTIVE_FEATURES bmg=%d w3_moe=%d w3_gdn_dec=%d w3_gdn_pf=%d w3_iq_dpas=%d w3_norm3=%d w3_kvpack=%d w3_jobs=%d w3_l0_replay=%d w4_head=%d w4_moep=%d w4_stream=%d\n",
                 bmg ? 1 : 0,
                 qwen4_xe2_w3_moe_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_gdn_decode_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_gdn_prefill_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_iq_dpas_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_rmsnorm_q81_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_kvpack_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_gemm_jobs_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_l0_replay_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w4_head_is_active() ? 1 : 0,
                 qwen4_xe2_w4_moep_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w4_stream_enabled(stream) ? 1 : 0);
#else
    std::fprintf(stderr,
                 "QWEN4_SYCL_ACTIVE_FEATURES bmg=%d w3_moe=%d w3_gdn_dec=%d w3_gdn_pf=%d w3_iq_dpas=%d w3_norm3=%d w3_kvpack=%d w3_jobs=%d w3_l0_replay=%d w4_head=%d\n",
                 bmg ? 1 : 0,
                 qwen4_xe2_w3_moe_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_gdn_decode_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_gdn_prefill_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_iq_dpas_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_rmsnorm_q81_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_kvpack_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_gemm_jobs_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w3_l0_replay_enabled(stream) ? 1 : 0,
                 qwen4_xe2_w4_head_enabled(stream) ? 1 : 0);
#endif
}

void qwen4_xe2_w3_print_dispatch_stats() noexcept {
    uint64_t gdn_dec = 0, gdn_pf = 0, gdn_com = 0;
    qwen4_xe2_w3_gdn_get_counts(gdn_dec, gdn_pf, gdn_com);
    uint64_t w4_head = 0, w4_head_lg = 0;
    qwen4_xe2_w4_head_get_counts(w4_head, w4_head_lg);
#ifdef STRATA_Q4_LITE
    uint64_t w4_moep = 0, w4_moep_gu = 0;
    qwen4_xe2_w4_moep_get_counts(w4_moep, w4_moep_gu);
    uint64_t w4_st = 0, w4_st_vram = 0, w4_st_pcie = 0, w4_st_swaps = 0;
    qwen4_xe2_w4_stream_get_counts(w4_st, w4_st_vram, w4_st_pcie, w4_st_swaps);
    std::fprintf(stderr,
                 "QWEN4_SYCL_W3_DISPATCH_STATS w3_moe=%llu w3_gdn_dec=%llu w3_gdn_pf=%llu w3_gdn_commit=%llu w3_iq_dpas=%llu w3_norm3=%llu w3_kvpack=%llu w3_jobs=%llu w4_head=%llu w4_head_logits=%llu w4_moep=%llu w4_moep_gave_up=%llu w4_stream=%llu w4_stream_vram=%llu w4_stream_pcie=%llu w4_stream_swaps=%llu\n",
                 (unsigned long long) g_w3_moe_hits.load(std::memory_order_relaxed),
                 (unsigned long long) gdn_dec,
                 (unsigned long long) gdn_pf,
                 (unsigned long long) gdn_com,
                 (unsigned long long) g_w3_iq_dpas_hits.load(std::memory_order_relaxed),
                 (unsigned long long) g_w3_norm3_hits.load(std::memory_order_relaxed),
                 (unsigned long long) g_w3_kvpack_hits.load(std::memory_order_relaxed),
                 (unsigned long long) g_w3_jobs_hits.load(std::memory_order_relaxed),
                 (unsigned long long) w4_head,
                 (unsigned long long) w4_head_lg,
                 (unsigned long long) w4_moep,
                 (unsigned long long) w4_moep_gu,
                 (unsigned long long) w4_st,
                 (unsigned long long) w4_st_vram,
                 (unsigned long long) w4_st_pcie,
                 (unsigned long long) w4_st_swaps);
#else
    std::fprintf(stderr,
                 "QWEN4_SYCL_W3_DISPATCH_STATS w3_moe=%llu w3_gdn_dec=%llu w3_gdn_pf=%llu w3_gdn_commit=%llu w3_iq_dpas=%llu w3_norm3=%llu w3_kvpack=%llu w3_jobs=%llu w4_head=%llu w4_head_logits=%llu\n",
                 (unsigned long long) g_w3_moe_hits.load(std::memory_order_relaxed),
                 (unsigned long long) gdn_dec,
                 (unsigned long long) gdn_pf,
                 (unsigned long long) gdn_com,
                 (unsigned long long) g_w3_iq_dpas_hits.load(std::memory_order_relaxed),
                 (unsigned long long) g_w3_norm3_hits.load(std::memory_order_relaxed),
                 (unsigned long long) g_w3_kvpack_hits.load(std::memory_order_relaxed),
                 (unsigned long long) g_w3_jobs_hits.load(std::memory_order_relaxed),
                 (unsigned long long) w4_head,
                 (unsigned long long) w4_head_lg);
#endif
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

#ifdef STRATA_Q4_LITE
            DeviceW3Aux& aux = g_w3.aux_for(*q);
            const uint8_t* tbl_gu = aux.tables.table_for(*aux.own_q, ld.gu_type);
            const uint8_t* tbl_d = aux.tables.table_for(*aux.own_q, ld.d_type);
#else
            const uint8_t* tbl_gu = g_w3.tables.table_for(g_w3.helper_queue(*q), ld.gu_type);
            const uint8_t* tbl_d = g_w3.tables.table_for(g_w3.helper_queue(*q), ld.d_type);
#endif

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
                const Moe3Shape sh{m, n_embd, n_ff, n_embd, g_w3.cores, pair_cost(ld.gu_type), pair_cost(ld.d_type)};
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
                                    const uint64_t* slot_off, int64_t blob_stride, void* stream,
                                    bool force) noexcept {
    if (!h_res || !cache_base || !stream) return;
    std::lock_guard<std::mutex> lk(g_w3_mu);
    if (!g_w3.ready || !g_w3.q || g_w3.q != strata::q_of(stream)) return;
    const size_t total = (size_t) g_w3.n_layers * (size_t) g_w3.n_expert;
    if (!force && g_w3.h_res_snap.size() == total &&
        std::memcmp(g_w3.h_res_snap.data(), h_res, total * sizeof(int32_t)) == 0)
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
    static std::atomic<bool> printed{false};
    if (!printed.exchange(true, std::memory_order_relaxed)) {
        qwen4_xe2_w3_print_dispatch_stats();
        std::fflush(stderr);
    }
    {
        std::lock_guard<std::mutex> lk(g_w3_mu);
        g_w3.release();
    }
    qwen4_xe2_w3_gdn_release_internal();
    qwen4_xe2_w4_head_release_internal();
#ifdef STRATA_Q4_LITE
    qwen4_xe2_w4_moep_release_internal();
    qwen4_xe2_w4_stream_release_internal();
#endif
}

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

        if (act_type_of(gu_type) == Act::Q8_0)
            quantize2<Q4_0>(q, ActArgs{xm, g_w3.d_act, n_tok, n_embd});
        else
            quantize2<Q4_K>(q, ActArgs{xm, g_w3.d_act, n_tok, n_embd});

        RouterArgs r{};
        r.logits = const_cast<float*>(router_logits);
        r.heads = lc.dheads[(size_t) n_tok];
        r.plan = g_w3.d_plan;
        r.state = g_w3.d_router_ctr;
        r.M = n_tok; r.E = n_expert; r.D = n_embd; r.top = top_k;
        r.score = Score::Softmax; r.norm = 1; r.scale = 1.0f;
        router<Given>(q, r);

        if (!launch_moe3_pair(q, gu_type, d_type, router_tokens(n_tok), n_tok,
                              lc.dlayers[(size_t) n_tok], g_w3.d_plan))
            return false;

        if (shared_join_event != nullptr)
            q.ext_oneapi_submit_barrier({*static_cast<sycl::event*>(shared_join_event)});

        const size_t total = (size_t) n_tok * (size_t) n_embd;
        const size_t local = 256;
        const size_t global = ((total + local - 1) / local) * local;
        q.parallel_for(sycl::nd_range<1>(global, local),
                       WriteOutWithSharedKernel{g_w3.d_y, shared_out, shared_gate, out_bo, n_tok, n_embd});
        g_w3_moe_hits.fetch_add(1, std::memory_order_relaxed);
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
#ifdef STRATA_Q4_LITE
        DeviceW3Aux& aux = g_w3.aux_for(q);
        if (!aux.d_iq_act || aux.d_iq_act_bytes < need) {
            if (aux.d_iq_act) { q.wait(); sycl::free(aux.d_iq_act, *aux.own_q); aux.d_iq_act = nullptr; }
            aux.d_iq_act = sycl::aligned_alloc_device<uint8_t>(64, need, *aux.own_q);
            if (!aux.d_iq_act) return false;
            aux.d_iq_act_bytes = need;
        }
        const uint8_t* tbl = aux.tables.table_for(*aux.own_q, quant_type);
        if (!tbl) return false;
        quantize2<Q4_K>(q, ActArgs{x_f32, aux.d_iq_act, M, K});
        const IqArgs args{w_raw, aux.d_iq_act, y_f32, M, N, K, tbl};
#else
        if (!g_w3.d_iq_act || g_w3.d_iq_act_bytes < need || (g_w3.iq_q && g_w3.iq_q != &q)) {
            if (g_w3.d_iq_act && g_w3.iq_q) sycl::free(g_w3.d_iq_act, *g_w3.iq_q);
            g_w3.d_iq_act = sycl::aligned_alloc_device<uint8_t>(64, need, q);
            if (!g_w3.d_iq_act) return false;
            g_w3.d_iq_act_bytes = need;
            g_w3.iq_q = &q;
        }
        const uint8_t* tbl = g_w3.tables.table_for(g_w3.helper_queue(q), quant_type);
        if (!tbl) return false;
        quantize2<Q4_K>(q, ActArgs{x_f32, g_w3.d_iq_act, M, K});
        const IqArgs args{w_raw, g_w3.d_iq_act, y_f32, M, N, K, tbl};
#endif
        switch (quant_type) {
            case kQtIQ2XS:  iq_gemm<RawIQ2_XS>(q, plan_iq<RawIQ2_XS>(M, N, K, cores), args); g_w3_iq_dpas_hits.fetch_add(1, std::memory_order_relaxed); return true;
            case kQtIQ3XXS: iq_gemm<RawIQ3_XXS>(q, plan_iq<RawIQ3_XXS>(M, N, K, cores), args); g_w3_iq_dpas_hits.fetch_add(1, std::memory_order_relaxed); return true;
            case kQtIQ3S:   iq_gemm<RawIQ3_S>(q, plan_iq<RawIQ3_S>(M, N, K, cores), args); g_w3_iq_dpas_hits.fetch_add(1, std::memory_order_relaxed); return true;
            case kQtIQ2S:   iq_gemm<RawIQ2_S>(q, plan_iq<RawIQ2_S>(M, N, K, cores), args); g_w3_iq_dpas_hits.fetch_add(1, std::memory_order_relaxed); return true;
            case kQtIQ2XXS: iq_gemm<RawIQ2_XXS>(q, plan_iq<RawIQ2_XXS>(M, N, K, cores), args); g_w3_iq_dpas_hits.fetch_add(1, std::memory_order_relaxed); return true;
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
#ifdef STRATA_Q4_LITE
            DeviceW3Aux& aux = g_w3.aux_for(q);
            if (!aux.d_iq_xf32 || aux.d_iq_xf32_elems < elems) {
                if (aux.d_iq_xf32) { q.wait(); sycl::free(aux.d_iq_xf32, *aux.own_q); aux.d_iq_xf32 = nullptr; }
                aux.d_iq_xf32 = sycl::aligned_alloc_device<float>(64, elems, *aux.own_q);
                if (!aux.d_iq_xf32) return false;
                aux.d_iq_xf32_elems = elems;
            }
            xf32 = aux.d_iq_xf32;
#else
            if (!g_w3.d_iq_xf32 || g_w3.d_iq_xf32_elems < elems || (g_w3.iq_q && g_w3.iq_q != &q)) {
                if (g_w3.d_iq_xf32 && g_w3.iq_q) sycl::free(g_w3.d_iq_xf32, *g_w3.iq_q);
                g_w3.d_iq_xf32 = sycl::aligned_alloc_device<float>(64, elems, q);
                if (!g_w3.d_iq_xf32) return false;
                g_w3.d_iq_xf32_elems = elems;
                g_w3.iq_q = &q;
            }
            xf32 = g_w3.d_iq_xf32;
#endif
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
        a.x = x_inout; a.add[0] = add0; a.scale[0] = add0 ? 1.0f : 0.0f;
        a.weight = weight; a.v = v_out; a.act = static_cast<uint8_t*>(q8_1_out);
        a.M = M; a.K = K; a.streams = 1; a.tok_step = 1; a.eps = eps;
        norm3<Act::Q8_0>(q, Out3::Q8_1, a);
        g_w3_norm3_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        return false;
    }
}

namespace {

bool gemm_jobs_qt_ok(int qt, int M, int K) noexcept {
    switch (qt) {
        case kQtQ4_0:
        case kQtIQ4NL:
            return M >= 1 && M <= 32 && K >= 32 && (K % 32) == 0;
        case kQtQ8_0:
            return M >= 1 && M <= 16 && K >= 64 && (K % 64) == 0;
        case kQtQ4K:
        case kQtIQ2XXS:
        case kQtIQ2XS:
        case kQtIQ3XXS:
        case kQtIQ3S:
        case kQtIQ2S:
            return M >= 1 && M <= 32 && K >= 256 && (K % 256) == 0;
        default:
            return false;
    }
}

Act gemm_jobs_act_of(int qt) noexcept {
    return (qt == kQtQ4_0 || qt == kQtQ8_0 || qt == kQtIQ4NL) ? Act::Q8_0 : Act::Q8_K;
}

bool launch_gemm2_jobs_qt(sycl::queue& q, int qt, JobPlan2 p, const Gemm2Jobs& l, int groups) {
    switch (qt) {
        case kQtQ4_0:   gemm2_jobs<RawQ4_0>(q, p, l, groups); return true;
        case kQtQ8_0:   gemm2_jobs<RawQ8_0>(q, p, l, groups); return true;
        case kQtQ4K:    gemm2_jobs<RawQ4_K>(q, p, l, groups); return true;
        case kQtIQ4NL:  gemm2_jobs<RawIQ4_NL_Q4>(q, p, l, groups); return true;
        case kQtIQ2XXS: gemm2_jobs<RawIQ2_XXS>(q, p, l, groups); return true;
        case kQtIQ2XS:  gemm2_jobs<RawIQ2_XS>(q, p, l, groups); return true;
        case kQtIQ3XXS: gemm2_jobs<RawIQ3_XXS>(q, p, l, groups); return true;
        case kQtIQ3S:   gemm2_jobs<RawIQ3_S>(q, p, l, groups); return true;
        case kQtIQ2S:   gemm2_jobs<RawIQ2_S>(q, p, l, groups); return true;
        default:        return false;
    }
}

}  // namespace

bool qwen4_xe2_w3_try_gemm_jobs(int quant_type, const Qwen4W3GemmJob* jobs, int n_jobs,
                                const float* x_f32, int M, int K, void* stream) noexcept {
    if (!qwen4_xe2_w3_gemm_jobs_enabled(stream)) return false;
    if (!jobs || !x_f32 || n_jobs < 1 || n_jobs > 8 || !gemm_jobs_qt_ok(quant_type, M, K)) return false;
    for (int i = 0; i < n_jobs; ++i) {
        if (!jobs[i].w_raw || !jobs[i].y_f32 || jobs[i].N < 1 || ((uintptr_t) jobs[i].w_raw & 3u) != 0)
            return false;
    }

    std::lock_guard<std::mutex> lk(g_w3_mu);
    try {
        sycl::queue& q = *strata::q_of(stream);
#ifdef STRATA_Q4_LITE
        DeviceW3Aux& aux = g_w3.aux_for(q);
        sycl::queue& hq = *aux.own_q;
        auto& d_jobs_act = aux.d_jobs_act;
        auto& d_jobs_act_bytes = aux.d_jobs_act_bytes;
        auto& jobs_cache = aux.jobs_cache;
        auto& tables = aux.tables;
#else
        sycl::queue& hq = g_w3.helper_queue(q);
        auto& d_jobs_act = g_w3.d_jobs_act;
        auto& d_jobs_act_bytes = g_w3.d_jobs_act_bytes;
        auto& jobs_cache = g_w3.jobs_cache;
        auto& tables = g_w3.tables;
#endif
        const Act act_t = gemm_jobs_act_of(quant_type);
        const size_t need_act = act2_bytes(act_t, 32, std::max(K, 8192));
        if (!d_jobs_act || d_jobs_act_bytes < need_act) {
            if (d_jobs_act) {
                for (auto& e : jobs_cache) {
                    if (e.d_jobs) sycl::free(e.d_jobs, hq);
                    if (e.d_place) sycl::free(e.d_place, hq);
                }
                jobs_cache.clear();
                sycl::free(d_jobs_act, hq);
                d_jobs_act = nullptr;
            }
            d_jobs_act = sycl::aligned_alloc_device<uint8_t>(64, need_act, hq);
            if (!d_jobs_act) return false;
            d_jobs_act_bytes = need_act;
        }
        const uint8_t* tbl = tables.table_for(hq, quant_type);
        const bool need_tbl = (quant_type == kQtIQ2XS || quant_type == kQtIQ3XXS || quant_type == kQtIQ3S ||
                               quant_type == kQtIQ2S || quant_type == kQtIQ2XXS);
        if (need_tbl && !tbl) return false;

        Gemm2JobsEntry* hit = nullptr;
        for (auto& e : jobs_cache) {
            if (e.quant_type == quant_type && e.M == M && e.K == K && e.n_jobs == n_jobs &&
                e.act_ptr == d_jobs_act) {
                bool same = true;
                for (int i = 0; i < n_jobs; ++i) {
                    if (e.w[i] != jobs[i].w_raw || e.y[i] != jobs[i].y_f32 || e.N[i] != jobs[i].N) {
                        same = false;
                        break;
                    }
                }
                if (same) { hit = &e; break; }
            }
        }
        if (!hit) {
            if (jobs_cache.size() >= 256) return false;
            const int cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8);
            std::vector<Gemm2Job> hj((size_t) n_jobs);
            for (int i = 0; i < n_jobs; ++i) {
                hj[(size_t) i] = Gemm2Job{jobs[i].w_raw, d_jobs_act, jobs[i].y_f32, M, jobs[i].N, K, 1, 1, {}};
            }
            JobPlan2 plan = plan_jobs2(hj.data(), n_jobs, cores);
            const int groups = gemm2_place(hj.data(), n_jobs, plan.tokens, nullptr);
            if (groups < 1) return false;
            std::vector<Gemm2Place> hp((size_t) groups);
            gemm2_place(hj.data(), n_jobs, plan.tokens, hp.data());

            Gemm2Job* dj = sycl::aligned_alloc_device<Gemm2Job>(64, (size_t) n_jobs, hq);
            Gemm2Place* dp = sycl::aligned_alloc_device<Gemm2Place>(64, (size_t) groups, hq);
            if (!dj || !dp) {
                if (dj) sycl::free(dj, hq);
                if (dp) sycl::free(dp, hq);
                return false;
            }
            hq.memcpy(dj, hj.data(), (size_t) n_jobs * sizeof(Gemm2Job));
            hq.memcpy(dp, hp.data(), (size_t) groups * sizeof(Gemm2Place));
            hq.wait();

            Gemm2JobsEntry ne{};
            ne.quant_type = quant_type;
            ne.M = M;
            ne.K = K;
            ne.n_jobs = n_jobs;
            ne.act_ptr = d_jobs_act;
            for (int i = 0; i < n_jobs; ++i) {
                ne.w[i] = jobs[i].w_raw;
                ne.y[i] = jobs[i].y_f32;
                ne.N[i] = jobs[i].N;
            }
            ne.plan = plan;
            ne.groups = groups;
            ne.d_jobs = dj;
            ne.d_place = dp;
            jobs_cache.push_back(ne);
            hit = &jobs_cache.back();
        }

        if (act_t == Act::Q8_0) quantize2<Q4_0>(q, ActArgs{x_f32, d_jobs_act, M, K});
        else quantize2<Q4_K>(q, ActArgs{x_f32, d_jobs_act, M, K});

        const Gemm2Jobs desc{hit->d_jobs, hit->d_place, tbl};
        const bool ok = launch_gemm2_jobs_qt(q, quant_type, hit->plan, desc, hit->groups);
        if (ok) g_w3_jobs_hits.fetch_add(1, std::memory_order_relaxed);
        return ok;
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w3_prewarm_kvpack(int n_rot, double rope_base, int max_ctx, void* stream) noexcept {
    if (!qwen4_xe2_w3_kvpack_enabled(stream)) return false;
    if (n_rot < 32 || (n_rot % 32) != 0 || rope_base <= 1.0 || max_ctx < 256) return false;
    std::lock_guard<std::mutex> lk(g_w3_mu);
    try {
        sycl::queue& q = *strata::q_of(stream);
        const int want_ctx = std::max(max_ctx, 262144);
#ifdef STRATA_Q4_LITE
        const sycl::device dev = q.get_device();
        const sycl::context ctx = q.get_context();
        DeviceRopeCache* hit = nullptr;
        for (auto& rc : g_w3.rope_caches) {
            if (rc.dev == dev && rc.ctx == ctx) { hit = &rc; break; }
        }
        if (hit && hit->d_data && hit->n_rot == n_rot &&
            hit->rope_base == rope_base && hit->max_ctx >= want_ctx)
            return true;
        if (!hit) {
            DeviceRopeCache fresh{dev, ctx,
                                  std::make_unique<sycl::queue>(ctx, dev, sycl::property::queue::in_order{}),
                                  0, 0.0, 0, nullptr, 0};
            g_w3.rope_caches.push_back(std::move(fresh));
            hit = &g_w3.rope_caches.back();
        }
        sycl::queue& rq = *hit->own_q;
        if (hit->d_data) {
            sycl::free(hit->d_data, rq);
            hit->d_data = nullptr;
            hit->max_ctx = 0;
        }
        const auto freqs = rope_freqs(n_rot, rope_base);
        const RopeTables rt = rope_tables(freqs, want_ctx);
        float* d_data = sycl::aligned_alloc_device<float>(64, rt.data.size(), rq);
        if (!d_data) return false;
        rq.memcpy(d_data, rt.data.data(), rt.data.size() * sizeof(float)).wait();
        hit->n_rot = n_rot;
        hit->rope_base = rope_base;
        hit->max_ctx = want_ctx;
        hit->d_data = d_data;
        hit->coarse_at = rt.coarse_at;
        return true;
#else
        sycl::queue& hq = g_w3.helper_queue(q);
        if (g_w3.rope_cache.d_data && g_w3.rope_cache.n_rot == n_rot &&
            g_w3.rope_cache.rope_base == rope_base && g_w3.rope_cache.max_ctx >= want_ctx)
            return true;
        if (g_w3.rope_cache.d_data) {
            sycl::free(g_w3.rope_cache.d_data, hq);
            g_w3.rope_cache = {};
        }
        const auto freqs = rope_freqs(n_rot, rope_base);
        const RopeTables rt = rope_tables(freqs, want_ctx);
        float* d_data = sycl::aligned_alloc_device<float>(64, rt.data.size(), hq);
        if (!d_data) return false;
        hq.memcpy(d_data, rt.data.data(), rt.data.size() * sizeof(float)).wait();
        g_w3.rope_cache = RopeTableCache{n_rot, rope_base, want_ctx, d_data, rt.coarse_at};
        return true;
#endif
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w3_try_kvpack_q(const float* q_in, int q_tok, int q_head, const float* qw,
                               float* q_out, int M, int H, int Dk, int n_rot, float eps,
                               const int32_t* pos_dev, void* stream) noexcept {
    if (!qwen4_xe2_w3_kvpack_enabled(stream)) return false;
    if (!q_in || !q_out || q_in == q_out || !pos_dev || M < 1 || H < 1 ||
        Dk < 32 || Dk > 512 || (Dk % 32) != 0 || n_rot < 32 || (n_rot % 32) != 0 || n_rot > Dk)
        return false;
    std::lock_guard<std::mutex> lk(g_w3_mu);
    try {
        sycl::queue& q = *strata::q_of(stream);
#ifdef STRATA_Q4_LITE
        const sycl::device dev = q.get_device();
        const sycl::context ctx = q.get_context();
        const DeviceRopeCache* rc = nullptr;
        for (const auto& e : g_w3.rope_caches) {
            if (e.dev == dev && e.ctx == ctx) { rc = &e; break; }
        }
        if (!rc || !rc->d_data || rc->n_rot != n_rot) return false;
        const float* fine_ptr = rc->d_data;
        const float* coarse_ptr = rc->d_data + rc->coarse_at;
#else
        if (!g_w3.rope_cache.d_data || g_w3.rope_cache.n_rot != n_rot) return false;
        const float* fine_ptr = g_w3.rope_cache.d_data;
        const float* coarse_ptr = g_w3.rope_cache.d_data + g_w3.rope_cache.coarse_at;
#endif
        KvPackArgs a{};
        a.q = q_in;
        a.q_tok = q_tok;
        a.q_head = q_head;
        a.M = M;
        a.H = H;
        a.HKV = 0;
        a.Dk = Dk;
        a.Dv = Dk;
        a.norm = qw ? 1 : 0;
        a.eps = eps;
        a.qw = qw;
        a.rope = Rope::Neox;
        a.rot_at = 0;
        a.n_rot = n_rot;
        a.fine = fine_ptr;
        a.coarse = coarse_ptr;
        a.pos0 = 0;
        a.pos = pos_dev;
        a.qo = q_out;
        kvpack<KvF16>(q, a);
        g_w3_kvpack_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (...) {
        return false;
    }
}

bool qwen4_xe2_w3_replay_supported(void* stream, bool may_change, std::string* why) noexcept {
#if defined(_WIN32)
    (void) stream; (void) may_change;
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

}  // namespace strata::kernels
