// engine/src/dsv41/sycl/ds4_sycl_w3_esimd.dp.cpp
// Cleanroom Wave-3 Intel Xe2 Battlemage (bmg-g31 Arc Pro B70 / bmg-g21 B580) ESIMD XMX DPAS adapters
// for DeepSeek-V4.1-Flash (`strata-dsv41`).
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0. GRF128 + 0 B spills.

#include "ds4_sycl_w3_esimd.hpp"
#include "ds4_sycl_rt.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#if defined(SYCL_EXT_ONEAPI_GRAPH)
#define DS4_W3_HAS_SYCL_GRAPH 1
#else
#define DS4_W3_HAS_SYCL_GRAPH 0
#endif

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace ds4_w3_cb {
#include "strata/quant/strata-quant-common.h"
}

#include "xe2_w3/xe2_core.hpp"
#include "xe2_w3/xe2_raw.hpp"
#include "xe2_w3/xe2_gemm2_api.hpp"
#include "xe2_w3/xe2_moe3_api.hpp"
#include "xe2_w3/xe2_iqx_api.hpp"
#include "xe2_w3/xe2_router_api.hpp"
#include "xe2_w3/xe2_norm3_api.hpp"
#include "xe2_w3/xe2_replay.hpp"
#include "xe2_w3/xe2_raw_q1_0.hpp"
#include "xe2_w3/xe2_raw_q4_k.hpp"
#include "xe2_w3/xe2_raw_iq4.hpp"
#include "xe2_w3/xe2_raw_iq2.hpp"
#include "xe2_w3/xe2_raw_iq3.hpp"

namespace strata::ds4::sycl_w3 {

namespace {

namespace xe = strata::xe2;
namespace iq = strata::ds4::gguf::iq;
namespace gg = strata::ds4::gguf;

struct Ds4Iq4Codes {
    static constexpr int at(int i) { return ds4_w3_cb::kvalues_iq4nl[i]; }
};
using RawIQ4NL = xe::RawIQ4_NL<Ds4Iq4Codes>;

constexpr int kMaxDevs = 16;
constexpr int kMaxWinT = 16;
constexpr int kMaxWinK = 8;
constexpr int kMaxWinEntries = kMaxWinT * kMaxWinK;  // 128

bool env_flag(const char* name, bool def_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return std::atoi(v) != 0;
}

bool w3_master_on() {
    static const bool on = env_flag("DS4_SYCL_W3", true);
    return on;
}
bool w3_moe_on() {
    // Verified on live Arc Pro B70: gave_up=0, 0 B spills, 2.0x-13.8x on Q4_K/IQ4_NL/IQ2/IQ3 and 1.24x on Q1_0 T>4.
    static const bool on = env_flag("DS4_SYCL_W3_MOE", true);
    return on;
}
bool w3_mv_on() {
    // Opt-in for v0.2.45: standalone W3Gemm2 passes unit parity (3.67x-9.41x, 0 B spills) but hits L0 error 40
    // on full-model 30+ GB VRAM slab in 1.25.gguf; deferred to v0.2.46 while OOTB keeps zero-crash Wave-2 MV.
    static const bool on = env_flag("DS4_SYCL_W3_MV", false);
    return on;
}
bool w3_set_on() {
    // Opt-in for v0.2.45: standalone W3 set_gate_up/set_down passes unit parity (14.6-18.7 TF, 0 B spills) but hits
    // L0 error 40 on full-model chunked 128-tok 1.25.gguf; OOTB keeps proven Wave-2 + XMX FP16 busy-expert prefill.
    static const bool on = env_flag("DS4_SYCL_W3_SET", false);
    return on;
}
bool w3_jobs_on() {
    // Wired into ds4_sycl_gguf::mv() (0 B spills, 18/18 exact); opt-in on 1.25.gguf where Wave-2 Q1_0 is faster.
    static const bool on = env_flag("DS4_SYCL_W3_JOBS", false);
    return on;
}
bool w3_router_on() {
    // Wired into ds4_sycl_engine::route() (0 B spills, 18/18 exact); opt-in on 1.25.gguf where CSR unpack overhead is flat.
    static const bool on = env_flag("DS4_SYCL_W3_ROUTER", false);
    return on;
}
bool w3_norm3_on() {
    // Verified on live Arc Pro B70: +3.6% decode (12.09 -> 12.53 t/s, 14.33 t/s on prompt 1), 16/16 exact, 0 B spills.
    static const bool on = env_flag("DS4_SYCL_W3_NORM3", true);
    return on;
}
bool w3_graph_on() {
    // Wired into win_experts & mv_jobs via SYCL command_graph (0 B spills, bit-exact); opt-in until graph reuse beats eager on 1.25.gguf.
    static const bool on = env_flag("DS4_SYCL_W3_GRAPH", false);
    return on;
}

// ================================================================
// Per-device Wave-3 state (codebooks + reusable scratch buffers)
// ================================================================
struct W3DevState {
    std::mutex mu;
    bool initialized = false;
    bool ok = false;
    int cores = 1;
    size_t max_slm = 65536;

    // Device codebook tables built via Iq2Base/Iq3Base::make_table
    uint8_t* tbl_iq2_xxs = nullptr;
    uint8_t* tbl_iq2_xs = nullptr;
    uint8_t* tbl_iq2_s = nullptr;
    uint8_t* tbl_iq3_xxs = nullptr;
    uint8_t* tbl_iq3_s = nullptr;

    // Reusable scratch for win_experts (Moe3)
    xe::Moe3Expert* d_experts = nullptr;  // [kMaxWinEntries]
    xe::Moe3Layer* d_layer = nullptr;     // [1]
    uint8_t* d_plan = nullptr;            // Moe3Layout(1, kMaxWinEntries, kMaxWinEntries * 16)
    xe::Moe3Head* d_heads = nullptr;      // [kMaxWinEntries + 1]
    uint32_t* d_state = nullptr;          // moe3_state_bytes(kMaxWinEntries, 2304)
    uint8_t* d_act = nullptr;             // dynamic grow
    size_t cap_act = 0;
    uint8_t* d_hidden = nullptr;          // dynamic grow
    size_t cap_hidden = 0;
    float* d_y = nullptr;                 // dynamic grow (also used by set_gate_up / set_down / mv)
    size_t cap_y = 0;
    float* d_y2 = nullptr;                // dynamic grow (up output in set_gate_up)
    size_t cap_y2 = 0;
    float* d_xf32 = nullptr;              // dynamic grow (F16->F32 unpack in set_down or strided x pack)
    size_t cap_xf32 = 0;
    uint32_t* d_router_state = nullptr;   // [16]
    xe::Moe3Head* d_router_heads = nullptr;
    size_t cap_router_heads = 0;

    // Reusable scratch for real forward-pass router (`w3_route_tokens_esimd`) & fused RMSNorm+Q8 (`w3_finish_rmsnorm_q8_esimd`).
    float* d_rlog_pack = nullptr;
    size_t cap_rlog_pack = 0;
    uint8_t* d_rplan = nullptr;
    size_t cap_rplan = 0;
    int32_t* d_rids = nullptr;
    size_t cap_rids = 0;
    int32_t* d_roff = nullptr;
    size_t cap_roff = 0;
    int32_t* d_rtok = nullptr;
    size_t cap_rtok = 0;
    float* d_rw = nullptr;
    size_t cap_rw = 0;

    uint8_t* d_norm3_q8 = nullptr;
    size_t cap_norm3_q8 = 0;
    const void* norm3_cache_ptr = nullptr;
    const sycl::queue* norm3_cache_q = nullptr;
    int norm3_cache_m = 0;
    int norm3_cache_k = 0;

    // Reusable scratch & cached descriptors for 1-launch narrow GEMV lists (`gemm2_jobs`).
    uint8_t* d_jobs_act = nullptr;
    size_t cap_jobs_act = 0;
    float* d_jobs_xtmp = nullptr;
    size_t cap_jobs_xtmp = 0;
    float* d_jobs_ytmp = nullptr;
    size_t cap_jobs_ytmp = 0;

    struct CachedJobList {
        xe::Gemm2Job* d_jobs = nullptr;
        xe::Gemm2Place* d_place = nullptr;
        xe::JobPlan2 plan{8, 16};
        int groups = 0;
    };
    struct JobListKey {
        const sycl::queue* q = nullptr;
        int type = 0, n_jobs = 0;
        const uint8_t* w[16] = {};
        const uint8_t* act[16] = {};
        float* y[16] = {};
        int M[16] = {}, N[16] = {}, K[16] = {};
        bool operator==(const JobListKey& o) const noexcept {
            if (q != o.q || type != o.type || n_jobs != o.n_jobs) return false;
            for (int i = 0; i < n_jobs; ++i) {
                if (w[i] != o.w[i] || act[i] != o.act[i] || y[i] != o.y[i] ||
                    M[i] != o.M[i] || N[i] != o.N[i] || K[i] != o.K[i]) return false;
            }
            return true;
        }
    };
    struct JobListKeyHash {
        size_t operator()(const JobListKey& k) const noexcept {
            size_t h = reinterpret_cast<uintptr_t>(k.q) ^ (static_cast<size_t>(k.type) << 8) ^ static_cast<size_t>(k.n_jobs);
            for (int i = 0; i < k.n_jobs; ++i) {
                h = h * 1099511628211ull ^ reinterpret_cast<uintptr_t>(k.w[i]);
                h = h * 1099511628211ull ^ reinterpret_cast<uintptr_t>(k.act[i]);
                h = h * 1099511628211ull ^ reinterpret_cast<uintptr_t>(k.y[i]);
                h = h * 1099511628211ull ^ (static_cast<size_t>(k.M[i]) << 20 ^ static_cast<size_t>(k.N[i]) << 8 ^ static_cast<size_t>(k.K[i]));
            }
            return h;
        }
    };
    std::unordered_map<JobListKey, CachedJobList, JobListKeyHash> job_lists;

#if DS4_W3_HAS_SYCL_GRAPH
    using ExecGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    struct WinGraphKey {
        const sycl::queue* q = nullptr;
        int T = 0, k = 0, D = 0, H = 0, tg = 0, td = 0;
        const void* x = nullptr;
        void* out = nullptr;
        const void* sh_out = nullptr;
        const void* cpu_part = nullptr;
        const void* cpu_flag = nullptr;
        const void* grp_ptr = nullptr;
        const void* grp_start = nullptr;
        const void* grp_ent = nullptr;
        const void* n_groups = nullptr;
        const void* plan_w = nullptr;
        size_t tr0 = 0, tr1 = 0, tr2 = 0;
        bool operator==(const WinGraphKey& o) const noexcept {
            return q == o.q && T == o.T && k == o.k && D == o.D && H == o.H && tg == o.tg && td == o.td &&
                   x == o.x && out == o.out && sh_out == o.sh_out && cpu_part == o.cpu_part && cpu_flag == o.cpu_flag &&
                   grp_ptr == o.grp_ptr && grp_start == o.grp_start && grp_ent == o.grp_ent && n_groups == o.n_groups &&
                   plan_w == o.plan_w && tr0 == o.tr0 && tr1 == o.tr1 && tr2 == o.tr2;
        }
    };
    struct WinGraphKeyHash {
        size_t operator()(const WinGraphKey& k) const noexcept {
            size_t h = reinterpret_cast<uintptr_t>(k.q) ^ (static_cast<size_t>(k.T) << 16) ^ (static_cast<size_t>(k.tg) << 8) ^ static_cast<size_t>(k.td);
            auto mix = [&](uintptr_t v) { h = h * 1099511628211ull ^ v; };
            mix(reinterpret_cast<uintptr_t>(k.x));
            mix(reinterpret_cast<uintptr_t>(k.out));
            mix(reinterpret_cast<uintptr_t>(k.sh_out));
            mix(reinterpret_cast<uintptr_t>(k.cpu_part));
            mix(reinterpret_cast<uintptr_t>(k.cpu_flag));
            mix(reinterpret_cast<uintptr_t>(k.grp_ptr));
            mix(reinterpret_cast<uintptr_t>(k.n_groups));
            mix(k.tr0 ^ (k.tr1 << 1) ^ (k.tr2 << 2));
            return h;
        }
    };
    std::unordered_map<WinGraphKey, std::unique_ptr<ExecGraph>, WinGraphKeyHash> win_graphs;
    std::unordered_map<JobListKey, std::unique_ptr<ExecGraph>, JobListKeyHash> job_graphs;
    bool graph_broken = false;
#endif

    // Cache of last uploaded Moe3Head table keys
    uint64_t heads_key = 0;
    uint64_t router_heads_key = 0;
    xe::Moe3Layout win_layout{1, kMaxWinEntries, kMaxWinEntries * kMaxWinT, 0};

    template <typename T>
    bool ensure_buf(sycl::queue& q, T*& ptr, size_t& cap_bytes, size_t need_bytes) {
        if (need_bytes <= cap_bytes && ptr != nullptr) return true;
        const size_t alloc_b = std::max<size_t>(need_bytes, 4096u);
        if (ptr) {
            q.wait();
            sycl::free(ptr, q);
            ptr = nullptr;
            cap_bytes = 0;
        }
        ptr = static_cast<T*>(sycl::aligned_alloc_device(64, alloc_b, q));
        if (!ptr) return false;
        cap_bytes = alloc_b;
        return true;
    }

    const uint8_t* table_for(int t) const {
        switch (t) {
            case iq::kIQ2_XXS: return tbl_iq2_xxs;
            case iq::kIQ2_XS:  return tbl_iq2_xs;
            case iq::kIQ2_S:   return tbl_iq2_s;
            case iq::kIQ3_XXS: return tbl_iq3_xxs;
            case iq::kIQ3_S:   return tbl_iq3_s;
            default:           return nullptr;
        }
    }
};

W3DevState g_w3[kMaxDevs];

bool ensure_w3(sycl::queue& q, int dev, W3DevState*& out) {
    if (!w3_master_on() || dev < 0 || dev >= kMaxDevs) return false;
    const auto& info = sycl_rt::device_info(dev);
    if (!info.is_bmg) return false;

    W3DevState& st = g_w3[dev];
    if (st.initialized) {
        out = &st;
        return st.ok;
    }

    std::lock_guard<std::mutex> lk(st.mu);
    if (st.initialized) {
        out = &st;
        return st.ok;
    }

    st.cores = std::max(1, static_cast<int>(info.max_compute_units) / 8);
    try {
        const size_t lm = q.get_device().get_info<sycl::info::device::local_mem_size>();
        // Keep per-workgroup SLM <= 64 KB on Windows WDDM / Level Zero V2 to avoid UR_RESULT_ERROR_OUT_OF_RESOURCES (40).
        if (lm >= 32768u) st.max_slm = std::min<size_t>(lm, 65536u);
    } catch (...) {
        st.max_slm = 65536u;
    }

    auto upload_tbl = [&](uint8_t*& dst, const std::vector<uint8_t>& host) -> bool {
        dst = sycl::aligned_alloc_device<uint8_t>(64, host.size(), q);
        if (!dst) return false;
        q.memcpy(dst, host.data(), host.size()).wait();
        return true;
    };

    std::vector<uint8_t> t_xxs(xe::RawIQ2_XXS::TABLE);
    xe::Iq2Base<xe::Iq2XxsBlock>::make_table(t_xxs.data(), ds4_w3_cb::iq2xxs_grid);
    std::vector<uint8_t> t_xs(xe::RawIQ2_XS::TABLE);
    xe::Iq2Base<xe::Iq2XsBlock>::make_table(t_xs.data(), ds4_w3_cb::iq2xs_grid);
    std::vector<uint8_t> t_s(xe::RawIQ2_S::TABLE);
    xe::Iq2Base<xe::Iq2SBlock>::make_table(t_s.data(), ds4_w3_cb::iq2s_grid);
    std::vector<uint8_t> t_3xxs(xe::RawIQ3_XXS::TABLE);
    xe::Iq3Base<xe::Iq3XxsBlock>::make_table(t_3xxs.data(), ds4_w3_cb::iq3xxs_grid);
    std::vector<uint8_t> t_3s(xe::RawIQ3_S::TABLE);
    xe::Iq3Base<xe::Iq3SBlock>::make_table(t_3s.data(), ds4_w3_cb::iq3s_grid);

    const size_t state_bytes = xe::moe3_state_bytes(kMaxWinEntries, 4096);
    const size_t plan_bytes = static_cast<size_t>(st.win_layout.bytes());
    bool ok =
        upload_tbl(st.tbl_iq2_xxs, t_xxs) &&
        upload_tbl(st.tbl_iq2_xs, t_xs) &&
        upload_tbl(st.tbl_iq2_s, t_s) &&
        upload_tbl(st.tbl_iq3_xxs, t_3xxs) &&
        upload_tbl(st.tbl_iq3_s, t_3s);

    if (ok) {
        st.d_experts = sycl::aligned_alloc_device<xe::Moe3Expert>(64, kMaxWinEntries, q);
        st.d_layer = sycl::aligned_alloc_device<xe::Moe3Layer>(64, 1, q);
        st.d_plan = sycl::aligned_alloc_device<uint8_t>(64, plan_bytes, q);
        st.d_heads = sycl::aligned_alloc_device<xe::Moe3Head>(64, kMaxWinEntries + 1, q);
        st.d_state = sycl::aligned_alloc_device<uint32_t>(64, state_bytes / sizeof(uint32_t), q);
        st.d_router_state = sycl::aligned_alloc_device<uint32_t>(64, 16, q);
        ok = st.d_experts && st.d_layer && st.d_plan && st.d_heads && st.d_state && st.d_router_state;
        if (ok) {
            q.memset(st.d_state, 0, state_bytes);
            q.memset(st.d_router_state, 0, 16 * sizeof(uint32_t));
            q.wait();
        }
    }

    st.ok = ok;
    st.initialized = true;
    out = &st;
    return st.ok;
}

// ================================================================
// ESIMD Wave-3 Kernel Launchers (instantiated for DSV41 raw formats)
// ================================================================
template <class F>
struct W3Quantize2 {
    xe::ActArgs a;
    const int32_t* pick;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::act2_thread<F::A>(a, static_cast<int>(it.get_global_id(0)), pick);
    }
};

template <class F>
void launch_quantize2(sycl::queue& q, const xe::ActArgs& a, const int32_t* pick = nullptr) {
    const size_t t = static_cast<size_t>(xe::act2_threads(a.M, a.K));
    if (t == 0) return;
    const size_t local = (t % 4u == 0u) ? 4u : ((t % 2u == 0u) ? 2u : 1u);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(t, local), W3Quantize2<F>{a, pick});
    });
}

template <class F, int G>
struct W3Gemm2 {
    xe::Gemm2Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::gemm2_thread<F, G, false>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), xe::Slm{});
    }
};

template <class F, int G>
struct W3Gemm2Split {
    xe::Gemm2Args a;
    xe::Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::gemm2_thread<F, G, true>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), slm);
    }
};

template <class F, int G>
struct W3Gemm2Jobs {
    static constexpr bool kTogether = true;
    xe::Gemm2Jobs l;
    xe::Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::gemm2_job_thread<F, G>(l, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), slm);
    }
};

template <class F, int G>
void launch_gemm2_jobs_g(sycl::queue& q, xe::JobPlan2 p, const xe::Gemm2Jobs& l, int groups) {
    const size_t local = static_cast<size_t>(p.width);
    const size_t global = static_cast<size_t>(groups) * local;
    const int slm_bytes = p.width * G * 512;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(global, local), W3Gemm2Jobs<F, G>{l, xe::Slm::of(h, slm_bytes)});
    });
}

template <class F>
void launch_gemm2_jobs(sycl::queue& q, xe::JobPlan2 p, const xe::Gemm2Jobs& l, int groups) {
    if (p.tokens == 8) launch_gemm2_jobs_g<F, 1>(q, p, l, groups);
    else if (p.tokens == 16) launch_gemm2_jobs_g<F, 2>(q, p, l, groups);
    else launch_gemm2_jobs_g<F, 4>(q, p, l, groups);
}

template <class F, int G>
void launch_gemm2_g(sycl::queue& q, const xe::Gemm2Args& a) {
    const size_t local = static_cast<size_t>(a.rows * a.split);
    const size_t global = static_cast<size_t>(xe::gemm2_groups<G>(a)) * local;
    q.submit([&](sycl::handler& h) {
        if (a.split == 1) h.parallel_for(sycl::nd_range<1>(global, local), W3Gemm2<F, G>{a});
        else h.parallel_for(sycl::nd_range<1>(global, local), W3Gemm2Split<F, G>{a, xe::Slm::of(h, xe::gemm2_slm<G>(a))});
    });
}

template <class F>
void launch_gemm2(sycl::queue& q, int tokens, const xe::Gemm2Args& a) {
    if (tokens == 8) launch_gemm2_g<F, 1>(q, a);
    else if (tokens == 16) launch_gemm2_g<F, 2>(q, a);
    else launch_gemm2_g<F, 4>(q, a);
}

template <class F, int G>
struct W3Iqx {
    xe::IqxArgs a;
    xe::Local slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::iqx_thread<F, G>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), slm);
    }
};

template <class F, int G>
void launch_iqx_g(sycl::queue& q, const xe::IqxArgs& a) {
    const size_t local = static_cast<size_t>(xe::iqx_threads(a));
    const size_t global = static_cast<size_t>(xe::iqx_groups<8 * G>(a)) * local;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(global, local),
                       W3Iqx<F, G>{a, xe::Local::of(h, xe::iqx_slm<F>(8 * G, a.share, a.rows, a.split))});
    });
}

template <class F>
void launch_iqx_or_gemm2(sycl::queue& q, int cores, size_t max_slm, const uint8_t* w, const uint8_t* act, float* y,
                         int M, int N, int K, const uint8_t* table) {
    if constexpr (std::is_same_v<F, xe::RawIQ2_XXS> || std::is_same_v<F, xe::RawIQ2_XS> ||
                  std::is_same_v<F, xe::RawIQ2_S> || std::is_same_v<F, xe::RawIQ3_XXS> ||
                  std::is_same_v<F, xe::RawIQ3_S>) {
        if (M >= xe::kShareFrom<F> && (K % 256) == 0 && table != nullptr) {
            const xe::PlanX px = xe::plan_iqx<F>(M, N, K, cores);
            const xe::IqxArgs ia{w, act, y, M, N, K, px.share, px.rows, px.split, table};
            const size_t slm_need = static_cast<size_t>(xe::iqx_slm<F>(px.tokens, px.share, px.rows, px.split));
            if (slm_need <= max_slm && px.split <= K / 256 && xe::iqx_threads(ia) <= 64) {
                if (px.tokens == 8) { launch_iqx_g<F, 1>(q, ia); return; }
                if (px.tokens == 16) { launch_iqx_g<F, 2>(q, ia); return; }
                if constexpr (xe::Cut<F>::PLANES == 2) {
                    if (px.tokens == 24) { launch_iqx_g<F, 3>(q, ia); return; }
                } else {
                    if (px.tokens == 32) { launch_iqx_g<F, 4>(q, ia); return; }
                }
            }
        }
    }
    const int want_t = (M <= 8) ? 8 : (M <= 16 ? 16 : 0);
    xe::Plan2 p = xe::plan_gemm2<F>(M, N, K, cores, want_t);
    const int g = (p.tokens == 8) ? 1 : (p.tokens == 16 ? 2 : 4);
    const size_t slm_need = p.split > 1 ? static_cast<size_t>(p.rows) * static_cast<size_t>(p.split) * static_cast<size_t>(g) * 512u : 0u;
    if (slm_need > max_slm || (p.split > 1 && p.rows * p.split > 32)) {
        p.split = 1;
        p.rows = std::max(1, std::min(p.rows, 32));
    }
    launch_gemm2<F>(q, p.tokens, xe::Gemm2Args{w, act, y, M, N, K, p.split, p.rows, table});
}

template <class F, class FD, int G>
struct W3Moe3 {
    xe::Moe3Args a;
    uint32_t step;
    xe::Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::moe3_worker<F, FD, G>(a, static_cast<int>(it.get_local_id(0)), step, slm);
    }
};

template <class F, class FD>
void launch_moe3(sycl::queue& q, int cores, int tokens, int M, const xe::Moe3Layer* layer, const uint8_t* plan) {
    const xe::Moe3Args a{layer, plan, 2 * std::max(1, cores)};
    auto go = [&](auto Gtag) {
        constexpr int G = decltype(Gtag)::value;
        const int slm = xe::moe3_slm<G>(M);
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(a.workers) * xe::kMoe3Threads, xe::kMoe3Threads),
                           W3Moe3<F, FD, G>{a, static_cast<uint32_t>(slm / xe::kMoe3Threads), xe::Slm::of(h, slm)});
        });
    };
    if (tokens <= 8) go(std::integral_constant<int, 1>{});
    else if (tokens <= 16) go(std::integral_constant<int, 2>{});
    else go(std::integral_constant<int, 4>{});
}

template <class R, int T>
struct W3Router {
    xe::RouterArgs a;
    xe::Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::router_thread<R, T>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), slm);
    }
};

template <class R, int T>
void launch_router_t(sycl::queue& q, xe::RouterArgs a) {
    const xe::Moe3Layout at = xe::router_layout(a.M, a.E, a.top);
    a.entries_at = at.entries_at();
    a.slots_at = at.slots_at();
    xe::RouterCut<R>::set(a, T);
    const int slm = xe::router_slm<R>(a, T);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(a.groups) * xe::kRouterThreads, xe::kRouterThreads),
                       W3Router<R, T>{a, xe::Slm::of(h, slm)});
    });
}

template <xe::Act T, xe::Out3 O, int S>
struct W3Norm3 {
    xe::Norm3Args a;
    xe::Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::norm3_thread<T, O, S>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), slm);
    }
};

template <xe::Act T, xe::Out3 O>
void launch_norm3_o(sycl::queue& q, const xe::Norm3Args& a) {
    const size_t w = static_cast<size_t>(xe::norm2_width(a.K));
    const int slm = xe::norm2_slm(a.K);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(a.M) * w, w), W3Norm3<T, O, 1>{a, xe::Slm::of(h, slm)});
    });
}

// ================================================================
// Helpers for win_experts (on-device Moe3 plan builder & combine)
// ================================================================
bool format_supported_w3(int t) {
    switch (t) {
        case iq::kQ1_0:
        case iq::kQ4_K:
        case iq::kIQ4_NL:
        case iq::kIQ2_XXS:
        case iq::kIQ2_XS:
        case iq::kIQ2_S:
        case iq::kIQ3_XXS:
        case iq::kIQ3_S:
            return true;
        default:
            return false;
    }
}

template <class F, class FD>
bool run_win_experts_typed(sycl::queue& q, W3DevState& st, const gg::x3::WinArgs& a, int tg, int td) {
    const int T = a.T;
    const int K_exp = a.k;
    const int D = a.n_embd;
    const int H = a.n_ff;
    const int max_e = T * K_exp;
    if (T < 1 || T > kMaxWinT || K_exp < 1 || K_exp > kMaxWinK || max_e > kMaxWinEntries) return false;
    if (H > 4096 || (D % F::BW) != 0 || (H % FD::BW) != 0 || (H % 256) != 0) return false;
    if ((a.lay.trellis[0] & 3u) != 0u || (a.lay.trellis[1] & 3u) != 0u || (a.lay.trellis[2] & 3u) != 0u) return false;
    if (a.x_stride != static_cast<size_t>(D)) return false;

    const int tokens = T <= 8 ? 8 : 16;
    const size_t act_bytes = xe::act2_bytes(F::A, T, D);
    const size_t hid_bytes = xe::moe3_hidden_bytes(FD::A, max_e, H);
    const size_t y_bytes = static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float);
    if (!st.ensure_buf(q, st.d_act, st.cap_act, act_bytes) ||
        !st.ensure_buf(q, st.d_hidden, st.cap_hidden, hid_bytes) ||
        !st.ensure_buf(q, st.d_y, st.cap_y, y_bytes)) {
        return false;
    }

    // Upload precomputed Moe3Head[0..kMaxWinEntries] once per (T, D, H, tg, td) with sync before host vector dies.
    const uint64_t hkey = (static_cast<uint64_t>(T) << 48) ^ (static_cast<uint64_t>(D) << 32) ^
                          (static_cast<uint64_t>(H) << 16) ^ (static_cast<uint64_t>(tg) << 8) ^ static_cast<uint64_t>(td);
    if (st.heads_key != hkey) {
        const xe::Moe3Shape z{T, D, H, D, st.cores, xe::cost2<F>(), xe::cost2<FD>()};
        std::vector<xe::Moe3Head> hh(kMaxWinEntries + 1);
        hh[0] = xe::Moe3Head{};
        for (int n = 1; n <= kMaxWinEntries; ++n) {
            hh[n] = xe::moe3_head_of(n, 1, xe::moe3_cut(n, 1, tokens, z), z);
        }
        q.memcpy(st.d_heads, hh.data(), hh.size() * sizeof(xe::Moe3Head)).wait();
        st.heads_key = hkey;
    }

    // Exact per-call Moe3Layout so layer.entries == max_e matches st.d_hidden allocation size exactly.
    const xe::Moe3Layout at{1, max_e, max_e * T, 0};
    const xe::Moe3Layer layer_host = xe::Moe3Layer::of(
        at, st.d_experts, st.d_act, st.d_hidden, st.d_state, st.d_y, D, H, D,
        st.table_for(tg), st.table_for(td), a.limit);

    // Zero st.d_y in case n_vram_groups == 0 (all experts on CPU lane) so combine always sees valid 0.0f.
    auto emit_pipeline = [&]() {
        q.memset(st.d_y, 0, y_bytes);

        // 1. Write Moe3Layer and build Moe3Expert[] + Moe3Plan directly on GPU (ZERO host sync, async-safe).
        xe::Moe3Layer* d_layer = st.d_layer;
        xe::Moe3Expert* d_exp = st.d_experts;
        uint8_t* d_plan = st.d_plan;
        const xe::Moe3Head* d_heads = st.d_heads;
        const unsigned long long* grp_ptr = a.grp_ptr;
        const int* grp_start = a.grp_start;
        const int* grp_ent = a.grp_ent;
        const int* n_groups_ptr = a.n_groups;
        const float* plan_w = a.plan_w;
        const size_t tr0 = a.lay.trellis[0], tr1 = a.lay.trellis[1], tr2 = a.lay.trellis[2];
        const int begin_at = at.begin_at(), entries_at = at.entries_at(), slots_at = at.slots_at();

        q.single_task([=]() {
            *d_layer = layer_host;
            const int ng_raw = *n_groups_ptr;
            const int ng = (ng_raw > max_e) ? max_e : (ng_raw < 0 ? 0 : ng_raw);
            int active = 0;
            auto* entries = reinterpret_cast<xe::Moe3Entry*>(d_plan + entries_at);
            auto* slots = reinterpret_cast<xe::Moe3Slot*>(d_plan + slots_at);
            for (int g = 0; g < ng; ++g) {
                const unsigned long long base = grp_ptr[g];
                if (base == 0ull) continue;
                const int s0 = grp_start[g], s1 = grp_start[g + 1];
                if (s1 <= s0) continue;
                const auto* bp = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(base));
                d_exp[active] = xe::Moe3Expert{bp + tr0, bp + tr1, bp + tr2, nullptr};
                const int sl_base = active * T;
                entries[active] = xe::Moe3Entry{active, sl_base, T, 0};
                for (int t = 0; t < T; ++t) slots[sl_base + t] = xe::Moe3Slot{t, 0.0f};
                for (int idx = s0; idx < s1; ++idx) {
                    const int ent = grp_ent[idx];
                    const int tok = ent / 8;  // moe_win_group indexes entries with stride kPicks = 8
                    if (tok >= 0 && tok < T) slots[sl_base + tok].p += plan_w[ent];
                }
                ++active;
            }
            auto* head_dst = reinterpret_cast<xe::Moe3Head*>(d_plan);
            *head_dst = d_heads[active];
            auto* begin_dst = reinterpret_cast<int32_t*>(d_plan + begin_at);
            begin_dst[0] = 0;
            begin_dst[1] = active;
        });

        // 2. Quantize T input rows once.
        launch_quantize2<F>(q, xe::ActArgs{a.x, st.d_act, T, D});

        // 3. ONE-LAUNCH Masked Grouped MoE (gate + up + clamped SwiGLU + quant + down + weighted sum -> st.d_y).
        launch_moe3<F, FD>(q, st.cores, tokens, T, st.d_layer, st.d_plan);

        // 4. Optional CPU-lane completion spin.
        if (a.wait_ptr != nullptr) {
            unsigned* wp = const_cast<unsigned*>(a.wait_ptr);
            const unsigned wv = a.wait_val;
            q.single_task([=]() {
                sycl::atomic_ref<unsigned, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                                 sycl::access::address_space::global_space>
                    aref(*wp);
                while (aref.load(sycl::memory_order::acquire) != wv) {}
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
            });
        }

        // 5. Final lightweight combine: matches mx_combine_sycl exactly (vram_y + cpu_part[t] + sh_out[t]).
        const float* vram_y = st.d_y;
        const float* sh_out = a.sh_out;
        const float* cpu_part = a.cpu_part;
        const int* cpu_flag = a.cpu_flag;
        const size_t cpu_stride = a.cpu_stride != 0 ? a.cpu_stride : static_cast<size_t>(D);
        float* out = a.out;
        const size_t out_stride = a.out_stride != 0 ? a.out_stride : static_cast<size_t>(D);

        const size_t total = static_cast<size_t>(T) * static_cast<size_t>(D);
        q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t idx = id[0];
            const int t = static_cast<int>(idx / static_cast<size_t>(D));
            const int d = static_cast<int>(idx - static_cast<size_t>(t) * static_cast<size_t>(D));
            float acc = vram_y[idx];
            if (cpu_flag != nullptr && cpu_flag[t] != 0 && cpu_part != nullptr) {
                acc += cpu_part[static_cast<size_t>(t) * cpu_stride + d];
            }
            if (sh_out != nullptr) acc += sh_out[static_cast<size_t>(t) * static_cast<size_t>(D) + d];
            out[static_cast<size_t>(t) * out_stride + d] = acc;
        });
    };

#if DS4_W3_HAS_SYCL_GRAPH
    if (w3_graph_on() && !st.graph_broken && a.wait_ptr == nullptr && q.is_in_order()) {
        W3DevState::WinGraphKey gkey{&q, T, K_exp, D, H, tg, td, a.x, a.out, a.sh_out, a.cpu_part, a.cpu_flag,
                                     a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups, a.plan_w,
                                     a.lay.trellis[0], a.lay.trellis[1], a.lay.trellis[2]};
        auto it = st.win_graphs.find(gkey);
        if (it == st.win_graphs.end()) {
            try {
                if (st.win_graphs.size() >= 128u) {
                    q.wait();
                    st.win_graphs.clear();
                }
                namespace sg = sycl::ext::oneapi::experimental;
                sg::command_graph<sg::graph_state::modifiable> gr(q.get_context(), q.get_device());
                gr.begin_recording(q);
                emit_pipeline();
                gr.end_recording(q);
                auto exec = std::make_unique<W3DevState::ExecGraph>(gr.finalize());
                it = st.win_graphs.emplace(gkey, std::move(exec)).first;
            } catch (const std::exception& ex) {
                st.graph_broken = true;
                std::fprintf(stderr, "[dsv41-w3] SYCL command_graph fallback to eager: %s\n", ex.what());
                emit_pipeline();
                return true;
            }
        }
        q.ext_oneapi_graph(*it->second);
        return true;
    }
#endif
    emit_pipeline();
    return true;
}

template <class F>
bool run_mv_typed(sycl::queue& q, W3DevState& st, const uint8_t* w, const float* xf, size_t xf_cs,
                  float* y, size_t ycs, const float* bias, float alpha, int N, int K, int ncol, int type) {
    if (ncol < 1 || ncol > 16 || N < 1 || K < F::BW || (K % F::BW) != 0) return false;
    if (((uintptr_t) w & 3u) != 0u) return false;
    const uint8_t* tbl = st.table_for(type);
    if constexpr (F::TABLE > 0) {
        if (!tbl) return false;
    }

    const size_t act_bytes = xe::act2_bytes(F::A, ncol, K);
    const bool need_pack_x = (ncol > 1 && xf_cs != static_cast<size_t>(K));
    const bool need_tmp_y = (ncol > 1 && ycs != static_cast<size_t>(N)) || bias != nullptr || alpha != 1.0f;
    if (!st.ensure_buf(q, st.d_act, st.cap_act, act_bytes)) return false;
    if (need_pack_x && !st.ensure_buf(q, st.d_xf32, st.cap_xf32, static_cast<size_t>(ncol) * K * sizeof(float))) return false;
    if (need_tmp_y && !st.ensure_buf(q, st.d_y, st.cap_y, static_cast<size_t>(ncol) * N * sizeof(float))) return false;

    const float* x_in = xf;
    if (need_pack_x) {
        float* dst = st.d_xf32;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(ncol) * K), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const int r = static_cast<int>(i / static_cast<size_t>(K));
            const int c = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(K));
            dst[i] = xf[static_cast<size_t>(r) * xf_cs + c];
        });
        x_in = dst;
    }

    launch_quantize2<F>(q, xe::ActArgs{x_in, st.d_act, ncol, K});
    float* y_dst = need_tmp_y ? st.d_y : y;
    launch_iqx_or_gemm2<F>(q, st.cores, st.max_slm, w, st.d_act, y_dst, ncol, N, K, tbl);

    if (need_tmp_y) {
        q.parallel_for(sycl::range<1>(static_cast<size_t>(ncol) * N), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const int r = static_cast<int>(i / static_cast<size_t>(N));
            const int c = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(N));
            float v = y_dst[i] * alpha;
            if (bias != nullptr) v += bias[c];
            y[static_cast<size_t>(r) * ycs + c] = v;
        });
    }
    return true;
}

template <class F>
bool run_mv_jobs_typed(sycl::queue& q, W3DevState& st, const W3MvJobDesc* jobs, int n_jobs, int type) {
    if (n_jobs < 1 || n_jobs > 16) return false;
    const uint8_t* tbl = st.table_for(type);
    if constexpr (F::TABLE > 0) {
        if (!tbl) return false;
    }

    // Deduplicate activations across jobs sharing (xf, xf_cs, ncol, K).
    struct ActSlot {
        const float* xf;
        size_t xf_cs;
        int ncol;
        int K;
        bool need_pack;
        size_t act_off;
        size_t xtmp_off;
    };
    ActSlot slots[16];
    int n_slots = 0;
    int job_slot[16];
    size_t total_act = 0, total_xtmp = 0, total_ytmp = 0;
    bool any_epilogue = false;
    size_t ytmp_off[16] = {};
    bool job_epilogue[16] = {};

    auto align64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    for (int i = 0; i < n_jobs; ++i) {
        const W3MvJobDesc& j = jobs[i];
        if (!j.w || !j.xf || !j.y || j.ncol < 1 || j.ncol > 16 || j.N < 1 || j.K < F::BW || (j.K % F::BW) != 0) return false;
        if (((uintptr_t) j.w & 3u) != 0u) return false;
        const size_t rb = gg::type_row_bytes(type, j.K);
        if (rb == 0 || j.ld != rb || static_cast<size_t>(j.N) * rb > 0xFFFFFFFFull) return false;
        const size_t xcs = j.ncol > 1 ? j.xf_cs : static_cast<size_t>(j.K);
        int found = -1;
        for (int s = 0; s < n_slots; ++s) {
            if (slots[s].xf == j.xf && slots[s].xf_cs == xcs && slots[s].ncol == j.ncol && slots[s].K == j.K) {
                found = s;
                break;
            }
        }
        if (found < 0) {
            found = n_slots++;
            const bool np = (j.ncol > 1 && xcs != static_cast<size_t>(j.K));
            slots[found] = {j.xf, xcs, j.ncol, j.K, np, total_act, total_xtmp};
            total_act = align64(total_act + xe::act2_bytes(F::A, j.ncol, j.K));
            if (np) total_xtmp = align64(total_xtmp + static_cast<size_t>(j.ncol) * j.K * sizeof(float));
        }
        job_slot[i] = found;
        const bool ep = (j.ncol > 1 && j.ycs != static_cast<size_t>(j.N)) || j.bias != nullptr || j.alpha != 1.0f;
        job_epilogue[i] = ep;
        if (ep) {
            any_epilogue = true;
            ytmp_off[i] = total_ytmp;
            total_ytmp = align64(total_ytmp + static_cast<size_t>(j.ncol) * j.N * sizeof(float));
        }
    }

    if (!st.ensure_buf(q, st.d_jobs_act, st.cap_jobs_act, total_act)) return false;
    if (total_xtmp > 0 && !st.ensure_buf(q, st.d_jobs_xtmp, st.cap_jobs_xtmp, total_xtmp)) return false;
    if (total_ytmp > 0 && !st.ensure_buf(q, st.d_jobs_ytmp, st.cap_jobs_ytmp, total_ytmp)) return false;

    W3DevState::JobListKey key{};
    key.q = &q;
    key.type = type;
    key.n_jobs = n_jobs;
    for (int i = 0; i < n_jobs; ++i) {
        const W3MvJobDesc& j = jobs[i];
        key.w[i] = j.w;
        key.act[i] = st.d_jobs_act + slots[job_slot[i]].act_off;
        key.y[i] = job_epilogue[i]
            ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(st.d_jobs_ytmp) + ytmp_off[i])
            : j.y;
        key.M[i] = j.ncol;
        key.N[i] = j.N;
        key.K[i] = j.K;
    }

    W3DevState::CachedJobList cached{};
    auto it = st.job_lists.find(key);
    if (it != st.job_lists.end()) {
        cached = it->second;
    } else {
        if (st.job_lists.size() >= 1024u) {
            q.wait();
            for (auto& kv : st.job_lists) {
                if (kv.second.d_jobs) sycl::free(kv.second.d_jobs, q);
                if (kv.second.d_place) sycl::free(kv.second.d_place, q);
            }
            st.job_lists.clear();
#if DS4_W3_HAS_SYCL_GRAPH
            st.job_graphs.clear();
#endif
        }
        std::vector<xe::Gemm2Job> hj(static_cast<size_t>(n_jobs));
        for (int i = 0; i < n_jobs; ++i) {
            hj[static_cast<size_t>(i)] = xe::Gemm2Job{
                key.w[i], key.act[i], key.y[i], key.M[i], key.N[i], key.K[i], 1, 1, {0, 0, 0, 0, 0}
            };
        }
        const xe::JobPlan2 plan = xe::plan_jobs2(hj.data(), n_jobs, st.cores);
        const int groups = xe::gemm2_place(hj.data(), n_jobs, plan.tokens, nullptr);
        if (groups <= 0) return false;
        std::vector<xe::Gemm2Place> hp(static_cast<size_t>(groups));
        xe::gemm2_place(hj.data(), n_jobs, plan.tokens, hp.data());

        auto* dj = sycl::aligned_alloc_device<xe::Gemm2Job>(64, static_cast<size_t>(n_jobs), q);
        auto* dp = sycl::aligned_alloc_device<xe::Gemm2Place>(64, static_cast<size_t>(groups), q);
        if (!dj || !dp) {
            if (dj) sycl::free(dj, q);
            if (dp) sycl::free(dp, q);
            return false;
        }
        q.memcpy(dj, hj.data(), static_cast<size_t>(n_jobs) * sizeof(xe::Gemm2Job));
        q.memcpy(dp, hp.data(), static_cast<size_t>(groups) * sizeof(xe::Gemm2Place));
        q.wait();
        cached = W3DevState::CachedJobList{dj, dp, plan, groups};
        st.job_lists.emplace(key, cached);
    }

    auto emit_jobs = [&]() {
        for (int s = 0; s < n_slots; ++s) {
            const float* xin = slots[s].xf;
            if (slots[s].need_pack) {
                float* dst = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(st.d_jobs_xtmp) + slots[s].xtmp_off);
                const float* src = slots[s].xf;
                const size_t xcs = slots[s].xf_cs;
                const int K = slots[s].K;
                q.parallel_for(sycl::range<1>(static_cast<size_t>(slots[s].ncol) * K), [=](sycl::id<1> id) {
                    const size_t idx = id[0];
                    const int r = static_cast<int>(idx / static_cast<size_t>(K));
                    const int c = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(K));
                    dst[idx] = src[static_cast<size_t>(r) * xcs + c];
                });
                xin = dst;
            }
            launch_quantize2<F>(q, xe::ActArgs{xin, st.d_jobs_act + slots[s].act_off, slots[s].ncol, slots[s].K});
        }
        launch_gemm2_jobs<F>(q, cached.plan, xe::Gemm2Jobs{cached.d_jobs, cached.d_place, tbl}, cached.groups);
        if (any_epilogue) {
            for (int i = 0; i < n_jobs; ++i) {
                if (!job_epilogue[i]) continue;
                const float* ysrc = key.y[i];
                float* ydst = jobs[i].y;
                const float* bias = jobs[i].bias;
                const float alpha = jobs[i].alpha;
                const int N = jobs[i].N;
                const size_t ycs = jobs[i].ycs;
                q.parallel_for(sycl::range<1>(static_cast<size_t>(jobs[i].ncol) * N), [=](sycl::id<1> id) {
                    const size_t idx = id[0];
                    const int r = static_cast<int>(idx / static_cast<size_t>(N));
                    const int c = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(N));
                    float v = ysrc[idx] * alpha;
                    if (bias != nullptr) v += bias[c];
                    ydst[static_cast<size_t>(r) * ycs + c] = v;
                });
            }
        }
    };

#if DS4_W3_HAS_SYCL_GRAPH
    if (w3_graph_on() && !st.graph_broken && !any_epilogue && total_xtmp == 0 && q.is_in_order()) {
        auto git = st.job_graphs.find(key);
        if (git == st.job_graphs.end()) {
            try {
                if (st.job_graphs.size() >= 256u) {
                    q.wait();
                    st.job_graphs.clear();
                }
                namespace sg = sycl::ext::oneapi::experimental;
                sg::command_graph<sg::graph_state::modifiable> gr(q.get_context(), q.get_device());
                gr.begin_recording(q);
                emit_jobs();
                gr.end_recording(q);
                auto exec = std::make_unique<W3DevState::ExecGraph>(gr.finalize());
                git = st.job_graphs.emplace(key, std::move(exec)).first;
            } catch (const std::exception& ex) {
                st.graph_broken = true;
                std::fprintf(stderr, "[dsv41-w3] SYCL job graph fallback to eager: %s\n", ex.what());
                emit_jobs();
                return true;
            }
        }
        q.ext_oneapi_graph(*git->second);
        return true;
    }
#endif
    emit_jobs();
    return true;
}

template <class F>
bool run_set_gate_up_typed(sycl::queue& q, W3DevState& st, const iq::SetArgs& a) {
    const int D = a.n_embd, FF = a.n_ff;
    if (a.n_exp <= 0 || a.max_rows <= 0 || !a.bounds || !a.wbase || !a.h) return false;
    if ((D % F::BW) != 0 || (a.tr[0] & 3u) != 0u || (a.tr[1] & 3u) != 0u) return false;
    if (!a.xf && !a.xf16) return false;
    const uint8_t* tbl = st.table_for(a.tg);
    if constexpr (F::TABLE > 0) {
        if (!tbl) return false;
    }

    // One small D2H copy of expert row bounds (<= 385 ints = 1.5 KB) amortized across a large prefill chunk.
    std::vector<int> hbounds(static_cast<size_t>(a.n_exp) + 1);
    q.memcpy(hbounds.data(), a.bounds, hbounds.size() * sizeof(int)).wait();

    int max_nr = 0;
    for (int e = 0; e < a.n_exp; ++e) {
        const int nr = hbounds[e + 1] - hbounds[e];
        if (nr <= a.skip_le || (a.skip_ge > 0 && nr >= a.skip_ge)) continue;
        if (nr > max_nr) max_nr = nr;
    }
    if (max_nr <= 0) return true;

    const size_t act_b = xe::act2_bytes(F::A, max_nr, D);
    const size_t y_b = static_cast<size_t>(max_nr) * static_cast<size_t>(FF) * sizeof(float);
    const bool direct_pick = (a.xf != nullptr && a.ldx == D);
    if (!st.ensure_buf(q, st.d_act, st.cap_act, act_b) ||
        !st.ensure_buf(q, st.d_y, st.cap_y, y_b) ||
        !st.ensure_buf(q, st.d_y2, st.cap_y2, y_b)) {
        return false;
    }
    if (!direct_pick && !st.ensure_buf(q, st.d_xf32, st.cap_xf32, static_cast<size_t>(max_nr) * D * sizeof(float))) {
        return false;
    }

    const float limit = a.limit;
    for (int e = 0; e < a.n_exp; ++e) {
        const int lo = hbounds[e] - a.row0;
        const int hi = hbounds[e + 1] - a.row0;
        const int nr = hi - lo;
        if (nr <= 0 || nr <= a.skip_le || (a.skip_ge > 0 && nr >= a.skip_ge)) continue;
        const uint8_t* blob = a.wbase + static_cast<size_t>(e) * a.stride;
        if (((uintptr_t) blob & 3u) != 0u) return false;

        if (direct_pick) {
            launch_quantize2<F>(q, xe::ActArgs{a.xf, st.d_act, nr, D}, a.idx + lo);
        } else {
            float* dst = st.d_xf32;
            const float* xf = a.xf;
            const uint16_t* xf16 = a.xf16;
            const int* ridx = a.idx + lo;
            const int ldx = a.ldx;
            q.parallel_for(sycl::range<1>(static_cast<size_t>(nr) * D), [=](sycl::id<1> id) {
                const size_t i = id[0];
                const int r = static_cast<int>(i / static_cast<size_t>(D));
                const int c = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(D));
                const int sr = ridx[r];
                if (xf != nullptr) dst[i] = xf[static_cast<size_t>(sr) * ldx + c];
                else dst[i] = static_cast<float>(sycl::bit_cast<sycl::half>(xf16[static_cast<size_t>(sr) * ldx + c]));
            });
            launch_quantize2<F>(q, xe::ActArgs{dst, st.d_act, nr, D});
        }

        launch_iqx_or_gemm2<F>(q, st.cores, st.max_slm, blob + a.tr[0], st.d_act, st.d_y, nr, FF, D, tbl);
        launch_iqx_or_gemm2<F>(q, st.cores, st.max_slm, blob + a.tr[1], st.d_act, st.d_y2, nr, FF, D, tbl);

        const float* gbuf = st.d_y;
        const float* ubuf = st.d_y2;
        uint16_t* hdst = a.h + static_cast<size_t>(lo) * a.ldo;
        const int ldo = a.ldo;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(nr) * FF), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const int r = static_cast<int>(i / static_cast<size_t>(FF));
            const int c = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(FF));
            float gv = gbuf[i], uv = ubuf[i];
            if (limit > 0.0f) {
                gv = sycl::fmin(gv, limit);
                uv = sycl::fmin(sycl::fmax(uv, -limit), limit);
            }
            const float outv = (gv / (1.0f + sycl::exp(-gv))) * uv;
            hdst[static_cast<size_t>(r) * ldo + c] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(outv));
        });
    }
    return true;
}

template <class F>
bool run_set_down_typed(sycl::queue& q, W3DevState& st, const iq::SetArgs& a) {
    const int D = a.n_embd, FF = a.n_ff;
    if (a.n_exp <= 0 || a.max_rows <= 0 || !a.bounds || !a.wbase || !a.xh || !a.y) return false;
    if ((FF % F::BW) != 0 || (a.tr[2] & 3u) != 0u) return false;
    const uint8_t* tbl = st.table_for(a.td);
    if constexpr (F::TABLE > 0) {
        if (!tbl) return false;
    }

    std::vector<int> hbounds(static_cast<size_t>(a.n_exp) + 1);
    q.memcpy(hbounds.data(), a.bounds, hbounds.size() * sizeof(int)).wait();

    int max_nr = 0;
    for (int e = 0; e < a.n_exp; ++e) {
        const int nr = hbounds[e + 1] - hbounds[e];
        if (nr <= a.skip_le || (a.skip_ge > 0 && nr >= a.skip_ge)) continue;
        if (nr > max_nr) max_nr = nr;
    }
    if (max_nr <= 0) return true;

    const size_t act_b = xe::act2_bytes(F::A, max_nr, FF);
    const size_t xf_b = static_cast<size_t>(max_nr) * static_cast<size_t>(FF) * sizeof(float);
    const bool direct_y = (a.ldo == D);
    if (!st.ensure_buf(q, st.d_act, st.cap_act, act_b) ||
        !st.ensure_buf(q, st.d_xf32, st.cap_xf32, xf_b)) {
        return false;
    }
    if (!direct_y && !st.ensure_buf(q, st.d_y, st.cap_y, static_cast<size_t>(max_nr) * D * sizeof(float))) {
        return false;
    }

    for (int e = 0; e < a.n_exp; ++e) {
        const int lo = hbounds[e] - a.row0;
        const int hi = hbounds[e + 1] - a.row0;
        const int nr = hi - lo;
        if (nr <= 0 || nr <= a.skip_le || (a.skip_ge > 0 && nr >= a.skip_ge)) continue;
        const uint8_t* blob = a.wbase + static_cast<size_t>(e) * a.stride;
        if (((uintptr_t) blob & 3u) != 0u) return false;

        float* dst = st.d_xf32;
        const uint16_t* xh = a.xh + static_cast<size_t>(lo) * a.ldx;
        const int ldx = a.ldx;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(nr) * FF), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const int r = static_cast<int>(i / static_cast<size_t>(FF));
            const int c = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(FF));
            dst[i] = static_cast<float>(sycl::bit_cast<sycl::half>(xh[static_cast<size_t>(r) * ldx + c]));
        });

        launch_quantize2<F>(q, xe::ActArgs{dst, st.d_act, nr, FF});
        float* y_out = direct_y ? (a.y + static_cast<size_t>(lo) * a.ldo) : st.d_y;
        launch_iqx_or_gemm2<F>(q, st.cores, st.max_slm, blob + a.tr[2], st.d_act, y_out, nr, D, FF, tbl);

        if (!direct_y) {
            float* yd = a.y + static_cast<size_t>(lo) * a.ldo;
            const int ldo = a.ldo;
            q.parallel_for(sycl::range<1>(static_cast<size_t>(nr) * D), [=](sycl::id<1> id) {
                const size_t i = id[0];
                const int r = static_cast<int>(i / static_cast<size_t>(D));
                const int c = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(D));
                yd[static_cast<size_t>(r) * ldo + c] = y_out[i];
            });
        }
    }
    return true;
}

// Tiny replay test kernel (single pointer arg as required by xe2::Replay)
struct ReplayBumpArgs {
    uint32_t* buf;
    const xe::Note* note;
};
struct ReplayBumpKernel {
    const ReplayBumpArgs* a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const ReplayBumpArgs p = xe::args_from(a);
        const uint32_t tok = static_cast<uint32_t>(
            xe::es::block_load<int32_t, 1>(reinterpret_cast<const int32_t*>(p.note))[0]);
        const int i = static_cast<int>(it.get_global_id(0));
        if (i == 0) {
            auto v = xe::es::block_load<uint32_t, 1>(p.buf);
            v[0] = v[0] + tok + 1u;
            xe::es::block_store<uint32_t, 1>(p.buf, v);
        }
    }
};

}  // namespace

// ================================================================
// Public API
// ================================================================
bool w3_enabled(int dev) {
    if (!w3_master_on() || dev < 0 || dev >= kMaxDevs) return false;
    return sycl_rt::device_info(dev).is_bmg;
}

bool w3_win_experts_esimd(sycl::queue& q, int dev, const gguf::x3::WinArgs& a, int tg, int td,
                          bool force, uint32_t* gave_up_out) {
    if ((!force && !w3_moe_on()) || !format_supported_w3(tg) || !format_supported_w3(td)) return false;
    // Real-B70 A/B: Wave-2 q10_moe_*_esimd is faster for Q1_0 small decode (T<=4: 54us vs 87us),
    // while Wave-3 xe2_moe3 wins for Q1_0 verify (T>4: 1.24x) and all Q4_K/IQ4_NL/IQ2/IQ3 (2.0x-13.8x).
    if (!force && tg == iq::kQ1_0 && td == iq::kQ1_0 && a.T <= 4) return false;
    try {
    W3DevState* st = nullptr;
    if (!ensure_w3(q, dev, st)) return false;

    if (gave_up_out) {
        const uint32_t zero = 0;
        q.memcpy(st->d_state + xe::kGaveUp, &zero, sizeof(zero)).wait();
    }

    bool ok = false;
    if (tg == td) {
        switch (tg) {
            case iq::kQ1_0:    ok = run_win_experts_typed<xe::RawQ1_0,    xe::RawQ1_0>(q, *st, a, tg, td); break;
            case iq::kQ4_K:    ok = run_win_experts_typed<xe::RawQ4_K,    xe::RawQ4_K>(q, *st, a, tg, td); break;
            case iq::kIQ4_NL:  ok = run_win_experts_typed<RawIQ4NL,       RawIQ4NL>(q, *st, a, tg, td); break;
            case iq::kIQ2_XXS: ok = run_win_experts_typed<xe::RawIQ2_XXS, xe::RawIQ2_XXS>(q, *st, a, tg, td); break;
            case iq::kIQ2_XS:  ok = run_win_experts_typed<xe::RawIQ2_XS,  xe::RawIQ2_XS>(q, *st, a, tg, td); break;
            case iq::kIQ2_S:   ok = run_win_experts_typed<xe::RawIQ2_S,   xe::RawIQ2_S>(q, *st, a, tg, td); break;
            case iq::kIQ3_XXS: ok = run_win_experts_typed<xe::RawIQ3_XXS, xe::RawIQ3_XXS>(q, *st, a, tg, td); break;
            case iq::kIQ3_S:   ok = run_win_experts_typed<xe::RawIQ3_S,   xe::RawIQ3_S>(q, *st, a, tg, td); break;
            default:           ok = false; break;
        }
    } else if (tg == iq::kIQ2_XXS && td == iq::kIQ3_S) {
        ok = run_win_experts_typed<xe::RawIQ2_XXS, xe::RawIQ3_S>(q, *st, a, tg, td);
    } else if (tg == iq::kIQ2_XXS && td == iq::kQ4_K) {
        ok = run_win_experts_typed<xe::RawIQ2_XXS, xe::RawQ4_K>(q, *st, a, tg, td);
    } else if (tg == iq::kIQ2_XS && td == iq::kIQ3_S) {
        ok = run_win_experts_typed<xe::RawIQ2_XS, xe::RawIQ3_S>(q, *st, a, tg, td);
    } else if (tg == iq::kIQ2_XS && td == iq::kQ4_K) {
        ok = run_win_experts_typed<xe::RawIQ2_XS, xe::RawQ4_K>(q, *st, a, tg, td);
    } else if (tg == iq::kIQ3_S && td == iq::kQ4_K) {
        ok = run_win_experts_typed<xe::RawIQ3_S, xe::RawQ4_K>(q, *st, a, tg, td);
    }
    if (ok && gave_up_out) {
        q.memcpy(gave_up_out, st->d_state + xe::kGaveUp, sizeof(uint32_t)).wait();
    }
    return ok;
    } catch (const std::exception& e) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) std::fprintf(stderr, "[dsv41-w3] moe fallback (tg=%d td=%d T=%d): %s\n", tg, td, a.T, e.what());
        return false;
    }
}

bool w3_quant_mv_esimd(sycl::queue& q, int dev, int type,
                       const uint8_t* w, size_t ld,
                       const float* xf, size_t xf_cs,
                       float* y, size_t ycs, const float* bias, float alpha,
                       int N, int K, int ncol) {
    if (!w3_mv_on() || !format_supported_w3(type) || !w || !xf || !y) return false;
    const size_t rb = gg::type_row_bytes(type, K);
    if (rb == 0 || ld != rb) return false;
    try {
    W3DevState* st = nullptr;
    if (!ensure_w3(q, dev, st)) return false;

    switch (type) {
        case iq::kQ1_0:    return run_mv_typed<xe::RawQ1_0>(q, *st, w, xf, xf_cs, y, ycs, bias, alpha, N, K, ncol, type);
        case iq::kQ4_K:    return run_mv_typed<xe::RawQ4_K>(q, *st, w, xf, xf_cs, y, ycs, bias, alpha, N, K, ncol, type);
        case iq::kIQ4_NL:  return run_mv_typed<RawIQ4NL>(q, *st, w, xf, xf_cs, y, ycs, bias, alpha, N, K, ncol, type);
        case iq::kIQ2_XXS: return run_mv_typed<xe::RawIQ2_XXS>(q, *st, w, xf, xf_cs, y, ycs, bias, alpha, N, K, ncol, type);
        case iq::kIQ2_XS:  return run_mv_typed<xe::RawIQ2_XS>(q, *st, w, xf, xf_cs, y, ycs, bias, alpha, N, K, ncol, type);
        case iq::kIQ2_S:   return run_mv_typed<xe::RawIQ2_S>(q, *st, w, xf, xf_cs, y, ycs, bias, alpha, N, K, ncol, type);
        case iq::kIQ3_XXS: return run_mv_typed<xe::RawIQ3_XXS>(q, *st, w, xf, xf_cs, y, ycs, bias, alpha, N, K, ncol, type);
        case iq::kIQ3_S:   return run_mv_typed<xe::RawIQ3_S>(q, *st, w, xf, xf_cs, y, ycs, bias, alpha, N, K, ncol, type);
        default:           return false;
    }
    } catch (const std::exception& e) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) std::fprintf(stderr, "[dsv41-w3] mv fallback (t=%d N=%d K=%d M=%d): %s\n", type, N, K, ncol, e.what());
        return false;
    }
}

bool w3_quant_mv_jobs_esimd(sycl::queue& q, int dev, int type,
                            const W3MvJobDesc* jobs, int n_jobs, bool force) {
    if ((!force && !w3_jobs_on()) || !format_supported_w3(type) || !jobs || n_jobs < 1 || n_jobs > 16) return false;
    try {
        W3DevState* st = nullptr;
        if (!ensure_w3(q, dev, st)) return false;
        switch (type) {
            case iq::kQ1_0:    return run_mv_jobs_typed<xe::RawQ1_0>(q, *st, jobs, n_jobs, type);
            case iq::kQ4_K:    return run_mv_jobs_typed<xe::RawQ4_K>(q, *st, jobs, n_jobs, type);
            case iq::kIQ4_NL:  return run_mv_jobs_typed<RawIQ4NL>(q, *st, jobs, n_jobs, type);
            case iq::kIQ2_XXS: return run_mv_jobs_typed<xe::RawIQ2_XXS>(q, *st, jobs, n_jobs, type);
            case iq::kIQ2_XS:  return run_mv_jobs_typed<xe::RawIQ2_XS>(q, *st, jobs, n_jobs, type);
            case iq::kIQ2_S:   return run_mv_jobs_typed<xe::RawIQ2_S>(q, *st, jobs, n_jobs, type);
            case iq::kIQ3_XXS: return run_mv_jobs_typed<xe::RawIQ3_XXS>(q, *st, jobs, n_jobs, type);
            case iq::kIQ3_S:   return run_mv_jobs_typed<xe::RawIQ3_S>(q, *st, jobs, n_jobs, type);
            default:           return false;
        }
    } catch (const std::exception& e) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) std::fprintf(stderr, "[dsv41-w3] mv_jobs fallback (t=%d n=%d): %s\n", type, n_jobs, e.what());
        return false;
    }
}

bool w3_set_gate_up_esimd(sycl::queue& q, int dev, const gguf::iq::SetArgs& a) {
    if (!w3_set_on() || !format_supported_w3(a.tg)) return false;
    try {
    W3DevState* st = nullptr;
    if (!ensure_w3(q, dev, st)) return false;

    switch (a.tg) {
        case iq::kQ1_0:    return run_set_gate_up_typed<xe::RawQ1_0>(q, *st, a);
        case iq::kQ4_K:    return run_set_gate_up_typed<xe::RawQ4_K>(q, *st, a);
        case iq::kIQ4_NL:  return run_set_gate_up_typed<RawIQ4NL>(q, *st, a);
        case iq::kIQ2_XXS: return run_set_gate_up_typed<xe::RawIQ2_XXS>(q, *st, a);
        case iq::kIQ2_XS:  return run_set_gate_up_typed<xe::RawIQ2_XS>(q, *st, a);
        case iq::kIQ2_S:   return run_set_gate_up_typed<xe::RawIQ2_S>(q, *st, a);
        case iq::kIQ3_XXS: return run_set_gate_up_typed<xe::RawIQ3_XXS>(q, *st, a);
        case iq::kIQ3_S:   return run_set_gate_up_typed<xe::RawIQ3_S>(q, *st, a);
        default:           return false;
    }
    } catch (const std::exception& e) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) std::fprintf(stderr, "[dsv41-w3] set_gu fallback (t=%d): %s\n", a.tg, e.what());
        return false;
    }
}

bool w3_set_down_esimd(sycl::queue& q, int dev, const gguf::iq::SetArgs& a) {
    if (!w3_set_on() || !format_supported_w3(a.td)) return false;
    try {
    W3DevState* st = nullptr;
    if (!ensure_w3(q, dev, st)) return false;

    switch (a.td) {
        case iq::kQ1_0:    return run_set_down_typed<xe::RawQ1_0>(q, *st, a);
        case iq::kQ4_K:    return run_set_down_typed<xe::RawQ4_K>(q, *st, a);
        case iq::kIQ4_NL:  return run_set_down_typed<RawIQ4NL>(q, *st, a);
        case iq::kIQ2_XXS: return run_set_down_typed<xe::RawIQ2_XXS>(q, *st, a);
        case iq::kIQ2_XS:  return run_set_down_typed<xe::RawIQ2_XS>(q, *st, a);
        case iq::kIQ2_S:   return run_set_down_typed<xe::RawIQ2_S>(q, *st, a);
        case iq::kIQ3_XXS: return run_set_down_typed<xe::RawIQ3_XXS>(q, *st, a);
        case iq::kIQ3_S:   return run_set_down_typed<xe::RawIQ3_S>(q, *st, a);
        default:           return false;
    }
    } catch (const std::exception& e) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) std::fprintf(stderr, "[dsv41-w3] set_dn fallback (t=%d): %s\n", a.td, e.what());
        return false;
    }
}

bool w3_router_dsv41_esimd(sycl::queue& q, int dev,
                           const float* gate_w_f32, const float* x_f32,
                           const float* bias, const float* bias_vl, uint32_t vl_mask,
                           int M, int E, int D, int top_k, float route_scale,
                           float* logits_out,
                           int32_t* ids_out, int32_t* offsets_out, int32_t* tokens_out, float* weights_out,
                           uint8_t* plan_out, int moe_H, int moe_R) {
    if (M < 1 || M > xe::kMoe3Batch || E < 16 || E > xe::kRouterExperts || (E % 16) != 0 ||
        top_k < 1 || top_k > xe::kRouterTop || top_k > E || !logits_out || !plan_out) {
        return false;
    }
    if (gate_w_f32 != nullptr && (!x_f32 || D < 64 || (D % 64) != 0)) return false;
    W3DevState* st = nullptr;
    if (!ensure_w3(q, dev, st)) return false;

    const uint64_t rkey = (static_cast<uint64_t>(M) << 48) ^ (static_cast<uint64_t>(E) << 36) ^
                          (static_cast<uint64_t>(D) << 20) ^ (static_cast<uint64_t>(top_k) << 12) ^
                          static_cast<uint64_t>(moe_H);
    if (st->router_heads_key != rkey) {
        const xe::Moe3Shape z{M, D, moe_H, moe_R, st->cores, xe::cost2<xe::RawQ1_0>(), xe::cost2<xe::RawQ1_0>()};
        const std::vector<xe::Moe3Head> hh = xe::router_heads(E, top_k, z);
        const size_t hbytes = hh.size() * sizeof(xe::Moe3Head);
        if (!st->ensure_buf(q, st->d_router_heads, st->cap_router_heads, hbytes)) return false;
        q.memcpy(st->d_router_heads, hh.data(), hbytes).wait();
        st->router_heads_key = rkey;
    }

    xe::RouterArgs a{};
    a.logits = logits_out;
    a.w = reinterpret_cast<const uint8_t*>(gate_w_f32);
    a.table = nullptr;
    a.x = x_f32;
    a.bias = bias;
    a.heads = st->d_router_heads;
    a.plan = plan_out;
    a.ids = ids_out;
    a.offsets = offsets_out;
    a.tokens = tokens_out;
    a.weights = weights_out;
    a.state = st->d_router_state;
    a.M = M;
    a.E = E;
    a.D = D;
    a.top = top_k;
    a.score = xe::Score::SqrtSoftplus;
    a.norm = 1;
    a.scale = route_scale;
    a.bias_vl = bias_vl;
    a.vl_mask = vl_mask;

    if (gate_w_f32 == nullptr) {
        launch_router_t<xe::Given, 1>(q, a);
    } else if (M == 1) {
        launch_router_t<xe::RowsF32, 1>(q, a);
    } else {
        launch_router_t<xe::RowsF32, 8>(q, a);
    }
    return true;
}

bool w3_route_tokens_esimd(sycl::queue& q, int dev,
                           const float* logits_1024, const float* bias, const float* bias_vl, uint32_t vl_mask,
                           int T, int E, int top_k, float route_scale,
                           int32_t* idx_out, float* w_out) {
    if (!w3_router_on() || !logits_1024 || !idx_out || !w_out) return false;
    if (T < 1 || T > 16 || E < 16 || E > xe::kRouterExperts || (E % 16) != 0 || top_k < 1 || top_k > 8 || top_k > E) {
        return false;
    }
    try {
        W3DevState* st = nullptr;
        if (!ensure_w3(q, dev, st)) return false;

        const xe::Moe3Layout at = xe::router_layout(T, E, top_k);
        const size_t entries_max = static_cast<size_t>(at.entries);
        const size_t picks_max = static_cast<size_t>(T) * static_cast<size_t>(top_k);
        if (!st->ensure_buf(q, st->d_rplan, st->cap_rplan, static_cast<size_t>(at.bytes())) ||
            !st->ensure_buf(q, st->d_rids, st->cap_rids, entries_max * sizeof(int32_t)) ||
            !st->ensure_buf(q, st->d_roff, st->cap_roff, (entries_max + 1u) * sizeof(int32_t)) ||
            !st->ensure_buf(q, st->d_rtok, st->cap_rtok, picks_max * sizeof(int32_t)) ||
            !st->ensure_buf(q, st->d_rw, st->cap_rw, picks_max * sizeof(float))) {
            return false;
        }

        float* logits_in = const_cast<float*>(logits_1024);
        if (T > 1) {
            const size_t pack_b = static_cast<size_t>(T) * static_cast<size_t>(E) * sizeof(float);
            if (!st->ensure_buf(q, st->d_rlog_pack, st->cap_rlog_pack, pack_b)) return false;
            float* dst = st->d_rlog_pack;
            q.parallel_for(sycl::range<1>(static_cast<size_t>(T) * static_cast<size_t>(E)), [=](sycl::id<1> id) {
                const size_t i = id[0];
                const int t = static_cast<int>(i / static_cast<size_t>(E));
                const int e = static_cast<int>(i - static_cast<size_t>(t) * static_cast<size_t>(E));
                dst[i] = logits_1024[static_cast<size_t>(t) * 1024u + static_cast<size_t>(e)];
            });
            logits_in = dst;
        }

        if (!w3_router_dsv41_esimd(q, dev, nullptr, nullptr, bias, bias_vl, vl_mask,
                                   T, E, 0, top_k, route_scale, logits_in,
                                   st->d_rids, st->d_roff, st->d_rtok, st->d_rw, st->d_rplan)) {
            return false;
        }

        // Convert active-expert CSR (ids, offsets, tokens, weights) into DSV41 [T][8] (kPicks=8) layout.
        const uint8_t* plan_ptr = st->d_rplan;
        const int32_t* rids = st->d_rids;
        const int32_t* roff = st->d_roff;
        const int32_t* rtok = st->d_rtok;
        const float* rw = st->d_rw;
        q.parallel_for(sycl::range<1>(static_cast<size_t>(T)), [=](sycl::id<1> id) {
            const int t = static_cast<int>(id[0]);
            const int n_active = reinterpret_cast<const int32_t*>(plan_ptr + 64)[1];
            int cnt = 0;
            for (int a = 0; a < n_active && cnt < top_k; ++a) {
                const int s0 = roff[a], s1 = roff[a + 1];
                for (int p = s0; p < s1; ++p) {
                    if (rtok[p] == t) {
                        idx_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(cnt)] = rids[a];
                        w_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(cnt)] = rw[p];
                        ++cnt;
                        break;
                    }
                }
            }
            for (; cnt < top_k; ++cnt) {
                idx_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(cnt)] = 0;
                w_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(cnt)] = 0.0f;
            }
            // Keep descending weight order (tie-break: lower expert id) for deterministic combine summation order.
            for (int i = 1; i < top_k; ++i) {
                const int32_t ki = idx_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(i)];
                const float wi = w_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(i)];
                int j = i - 1;
                while (j >= 0 && (w_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(j)] < wi ||
                                  (w_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(j)] == wi &&
                                   idx_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(j)] > ki))) {
                    idx_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(j + 1)] = idx_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(j)];
                    w_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(j + 1)] = w_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(j)];
                    --j;
                }
                idx_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(j + 1)] = ki;
                w_out[static_cast<size_t>(t) * 8u + static_cast<size_t>(j + 1)] = wi;
            }
        });
        return true;
    } catch (...) {
        return false;
    }
}

bool w3_finish_rmsnorm_q8_esimd(sycl::queue& q, int dev,
                                float* x_inplace, const float* weight, float eps, int M, int K) {
    if (!w3_norm3_on() || !x_inplace || M < 1 || M > 16 || K < 256 || (K % 256) != 0 || K > 16384) return false;
    try {
        W3DevState* st = nullptr;
        if (!ensure_w3(q, dev, st)) return false;
        const size_t tok_stride = xe::act_tok_stride(xe::Act::Q8_0, K);
        const size_t need = static_cast<size_t>(M) * tok_stride;
        if (!st->ensure_buf(q, st->d_norm3_q8, st->cap_norm3_q8, need)) return false;
        if (!w3_residual_rmsnorm_q8_esimd(q, dev, x_inplace, nullptr, 0.0f, weight, eps,
                                          M, K, /*q8_k=*/false, x_inplace, st->d_norm3_q8, /*Out3::Token*/ 1)) {
            return false;
        }
        st->norm3_cache_ptr = x_inplace;
        st->norm3_cache_q = &q;
        st->norm3_cache_m = M;
        st->norm3_cache_k = K;
        return true;
    } catch (...) {
        return false;
    }
}

bool w3_norm3_try_reuse_q8(sycl::queue& q, int dev, const float* xf, int ncol, int K,
                           const int8_t*& out_q, const float*& out_d) {
    if (!w3_norm3_on() || dev < 0 || dev >= kMaxDevs || ncol != 1 || K < 256 || (K % 256) != 0) return false;
    W3DevState& st = g_w3[dev];
    if (!st.ok || st.norm3_cache_ptr != xf || st.norm3_cache_q != &q ||
        st.norm3_cache_m != ncol || st.norm3_cache_k != K || !st.d_norm3_q8) {
        return false;
    }
    // For M == 1 and K % 256 == 0, Out3::Token Act::Q8_0 writes planar int8_t[K] at offset 0 and float[K/32] at offset K.
    // Consume once so a subsequent overwrite of the buffer outside mv() can never alias a stale Q8 image.
    st.norm3_cache_ptr = nullptr;
    out_q = reinterpret_cast<const int8_t*>(st.d_norm3_q8);
    out_d = reinterpret_cast<const float*>(st.d_norm3_q8 + static_cast<size_t>(K));
    return true;
}

void w3_norm3_invalidate(int dev, const void* ptr) noexcept {
    if (dev < 0 || dev >= kMaxDevs || !ptr) return;
    W3DevState& st = g_w3[dev];
    if (st.norm3_cache_ptr == ptr) st.norm3_cache_ptr = nullptr;
}

bool w3_residual_rmsnorm_q8_esimd(sycl::queue& q, int dev,
                                  float* x_inplace, const float* add0, float scale0,
                                  const float* weight, float eps, int M, int K,
                                  bool q8_k, float* norm_f32_out, uint8_t* act_out, int out_mode) {
    if (!x_inplace || !act_out || M < 1 || K < 32 || xe::norm2_width(K) > 64) return false;
    const xe::Out3 o = (out_mode == 0) ? xe::Out3::Batch
                     : (out_mode == 1) ? xe::Out3::Token
                     : (out_mode == 2) ? xe::Out3::Q8_0
                     : (out_mode == 3) ? xe::Out3::Q8_1
                                       : xe::Out3::Q8_K;
    const xe::Act act_t = q8_k ? xe::Act::Q8_K : xe::Act::Q8_0;
    if ((K % xe::out3_multiple(o, act_t)) != 0) return false;
    W3DevState* st = nullptr;
    if (!ensure_w3(q, dev, st)) return false;

    xe::Norm3Args a{};
    a.x = x_inplace;
    a.add[0] = add0;
    a.scale[0] = scale0;
    a.weight = weight;
    a.v = norm_f32_out;
    a.act = act_out;
    a.M = M;
    a.K = K;
    a.streams = 1;
    a.tok_step = 1;
    a.stream_step = 0;
    a.coef_step = 0;
    a.eps = eps;

    if (q8_k) {
        if (o == xe::Out3::Batch) launch_norm3_o<xe::Act::Q8_K, xe::Out3::Batch>(q, a);
        else if (o == xe::Out3::Token) launch_norm3_o<xe::Act::Q8_K, xe::Out3::Token>(q, a);
        else if (o == xe::Out3::Q8_K) launch_norm3_o<xe::Act::Q8_K, xe::Out3::Q8_K>(q, a);
        else return false;
    } else {
        if (o == xe::Out3::Batch) launch_norm3_o<xe::Act::Q8_0, xe::Out3::Batch>(q, a);
        else if (o == xe::Out3::Token) launch_norm3_o<xe::Act::Q8_0, xe::Out3::Token>(q, a);
        else if (o == xe::Out3::Q8_0) launch_norm3_o<xe::Act::Q8_0, xe::Out3::Q8_0>(q, a);
        else if (o == xe::Out3::Q8_1) launch_norm3_o<xe::Act::Q8_0, xe::Out3::Q8_1>(q, a);
        else return false;
    }
    return true;
}

bool w3_l0_replay_possible(sycl::queue& q, bool may_change, std::string* why) {
#if defined(_WIN32)
    (void) q;
    (void) may_change;
    if (why) *why = "raw Level-Zero ImmediateAppendExp disabled on Windows WDDM (hangs driver 32.0.101.8976); use SYCL command_graph";
    return false;
#else
    return xe::Replay::possible(q, may_change, why);
#endif
}

bool w3_sycl_graph_selftest(sycl::queue& q, int dev, int n_launches,
                            double* eager_us_out, double* graph_us_out, std::string* msg) {
    if (n_launches < 1) n_launches = 100;
    W3DevState* st = nullptr;
    if (!ensure_w3(q, dev, st)) {
        if (msg) *msg = "not Xe2 Battlemage or DS4_SYCL_W3=0";
        return false;
    }
    try {
        namespace sg = sycl::ext::oneapi::experimental;
        xe::Mailbox mb(q);
        uint32_t* d_buf = sycl::aligned_alloc_device<uint32_t>(64, 16, q);
        ReplayBumpArgs* d_args = sycl::aligned_alloc_device<ReplayBumpArgs>(64, 1, q);
        const ReplayBumpArgs ha{d_buf, mb.note()};
        q.memcpy(d_args, &ha, sizeof(ha)).wait();

        sg::command_graph<sg::graph_state::modifiable> gr(q.get_context(), q.get_device());
        gr.begin_recording(q);
        q.parallel_for(sycl::nd_range<1>(1, 1), xe::Mailbox::Fetch{mb.args()});
        for (int i = 0; i < n_launches; ++i) {
            q.parallel_for(sycl::nd_range<1>(1, 1), ReplayBumpKernel{d_args});
        }
        gr.end_recording(q);
        auto exec = gr.finalize();

        // Correctness + 500-token ring wraparound endurance check (8-slot Mailbox ring).
        uint32_t zero = 0;
        q.memcpy(d_buf, &zero, sizeof(zero)).wait();
        uint32_t expected = 0;
        for (uint32_t tok = 1; tok <= 500; ++tok) {
            xe::Note n{};
            n.v[0] = static_cast<int32_t>(tok);
            mb.post(n);
            q.ext_oneapi_graph(exec);
            expected += static_cast<uint32_t>(n_launches) * (tok + 1u);
        }
        xe::drain(q);
        uint32_t got = 0;
        q.memcpy(&got, d_buf, sizeof(got)).wait();

        // Host-wall A/B timing (20 iterations eager vs 20 iterations SYCL command_graph)
        constexpr int kIters = 20;
        xe::Note tn{};
        tn.v[0] = 1;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            mb.post(tn);
            q.parallel_for(sycl::nd_range<1>(1, 1), xe::Mailbox::Fetch{mb.args()});
            for (int k = 0; k < n_launches; ++k) {
                q.parallel_for(sycl::nd_range<1>(1, 1), ReplayBumpKernel{d_args});
            }
            xe::drain(q);
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            mb.post(tn);
            q.ext_oneapi_graph(exec);
            xe::drain(q);
        }
        const auto t2 = std::chrono::steady_clock::now();

        sycl::free(d_buf, q);
        sycl::free(d_args, q);

        if (eager_us_out) *eager_us_out = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
        if (graph_us_out) *graph_us_out = std::chrono::duration<double, std::micro>(t2 - t1).count() / kIters;
        if (got != expected) {
            if (msg) *msg = "mismatch got=" + std::to_string(got) + " expected=" + std::to_string(expected);
            return false;
        }
        return true;
    } catch (const std::exception& ex) {
        if (msg) *msg = ex.what();
        return false;
    }
}

}  // namespace strata::ds4::sycl_w3
