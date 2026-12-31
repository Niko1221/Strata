// SPDX-License-Identifier: MIT
// engine/src/glimmer/sycl/glimmer_sycl_w3_bridge.dp.cpp
// Cleanroom Wave-3 Intel Xe2 Battlemage (bmg-g31 / bmg-g21, GRF128, 0 B spills) SYCL bridge.
// Instantiates ONLY raw-GGUF Wave-3 DPAS kernels (RawQ4_K, RawIQ2_*, RawIQ3_*), Q8_K quantize2,
// and wraps Rev-3 xe2_kv_q4_0_attn + xe2_fused_qkv_rope_kvpack.

#include "glimmer_sycl_w3.hpp"
#include "sycl_rt.hpp"
#include "nc_iq_tables.hpp"

#include "w3/xe2_core.hpp"
#include "w3/xe2_gemm2.hpp"
#include "w3/xe2_gemm2_api.hpp"
#include "w3/xe2_iqx.hpp"
#include "w3/xe2_iqx_api.hpp"
#include "w3/xe2_kv_q4_0_api.hpp"
#include "w3/xe2_kvpack_api.hpp"
#include "w3/xe2_raw_iq2.hpp"
#include "w3/xe2_raw_iq3.hpp"
#include "w3/xe2_raw_q4_k.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace strata::xe2 {
namespace {

template <class F, int G> struct W3Gemm2 {
    Gemm2Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm2_thread<F, G, false>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), Slm{});
    }
};
template <class F, int G> struct W3Gemm2Split {
    static constexpr bool kTogether = true;
    Gemm2Args a;
    Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm2_thread<F, G, true>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), slm);
    }
};
template <class F, int G> struct W3Gemm2Jobs {
    static constexpr bool kTogether = true;
    Gemm2Jobs l;
    Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm2_job_thread<F, G>(l, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), slm);
    }
};
template <class F, int G> struct W3Iqx {
    static constexpr bool kTogether = true;
    IqxArgs a;
    Local slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        iqx_thread<F, G>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), slm);
    }
};
struct W3Quantize2Q8K {
    ActArgs a;
    const int32_t* pick;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        act2_thread<Act::Q8_K>(a, static_cast<int>(it.get_global_id(0)), pick);
    }
};

template <class F, int G> sycl::event run_g2(sycl::queue& q, const Gemm2Args& a, const Deps& deps) {
    const size_t local = static_cast<size_t>(a.rows * a.split);
    const size_t global = static_cast<size_t>(gemm2_groups<G>(a)) * local;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        if (a.split == 1) {
            h.parallel_for(sycl::nd_range<1>(global, local), W3Gemm2<F, G>{a});
        } else {
            h.parallel_for(sycl::nd_range<1>(global, local), W3Gemm2Split<F, G>{a, Slm::of(h, gemm2_slm<G>(a))});
        }
    });
}

template <class F, int G> sycl::event run_g2_jobs(sycl::queue& q, JobPlan2 p, const Gemm2Jobs& l, int groups, const Deps& deps) {
    const size_t local = static_cast<size_t>(p.width);
    const size_t global = static_cast<size_t>(groups) * local;
    const int slm_bytes = p.width * G * 512;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(global, local), W3Gemm2Jobs<F, G>{l, Slm::of(h, slm_bytes)});
    });
}

template <class F, int G> sycl::event run_iqx(sycl::queue& q, const IqxArgs& a, const Deps& deps) {
    const size_t local = static_cast<size_t>(iqx_threads(a));
    const size_t global = static_cast<size_t>(iqx_groups<8 * G>(a)) * local;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(global, local),
                       W3Iqx<F, G>{a, Local::of(h, iqx_slm<F>(8 * G, a.share, a.rows, a.split))});
    });
}

}  // namespace

template <class F> sycl::event gemm2(sycl::queue& q, int tokens, const Gemm2Args& a, const Deps& deps) {
    switch (tokens) {
        case 8:  return run_g2<F, 1>(q, a, deps);
        case 16: return run_g2<F, 2>(q, a, deps);
        case 32: return run_g2<F, 4>(q, a, deps);
        default: throw std::invalid_argument("xe2 w3 gemm2: invalid tokens");
    }
}

template <class F> sycl::event gemm2_jobs(sycl::queue& q, JobPlan2 p, const Gemm2Jobs& l, int groups, const Deps& deps) {
    switch (p.tokens) {
        case 8:  return run_g2_jobs<F, 1>(q, p, l, groups, deps);
        case 16: return run_g2_jobs<F, 2>(q, p, l, groups, deps);
        case 32: return run_g2_jobs<F, 4>(q, p, l, groups, deps);
        default: throw std::invalid_argument("xe2 w3 gemm2_jobs: invalid tokens");
    }
}

template <class F> sycl::event iqx(sycl::queue& q, int tokens, const IqxArgs& a, const Deps& deps) {
    switch (tokens) {
        case 8:  return run_iqx<F, 1>(q, a, deps);
        case 16: return run_iqx<F, 2>(q, a, deps);
        case 24: if constexpr (Cut<F>::PLANES == 2) return run_iqx<F, 3>(q, a, deps); break;
        case 32: if constexpr (Cut<F>::PLANES == 1) return run_iqx<F, 4>(q, a, deps); break;
    }
    throw std::invalid_argument("xe2 w3 iqx: invalid tokens");
}

template <class F> sycl::event quantize2(sycl::queue& q, const ActArgs& a, const int32_t* pick, const Deps& deps) {
    const size_t t = static_cast<size_t>(act2_threads(a.M, a.K));
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(t, 4), W3Quantize2Q8K{a, pick});
    });
}

// Explicit instantiations ONLY for raw GGUF formats (keeps AOT build fast & lean, 0 B spills!).
template sycl::event quantize2<Q4_K>(sycl::queue&, const ActArgs&, const int32_t*, const Deps&);
template sycl::event gemm2<RawQ4_K>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawIQ2_XXS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawIQ2_XS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawIQ2_S>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawIQ3_XXS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawIQ3_S>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2_jobs<RawQ4_K>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawIQ2_XXS>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawIQ2_XS>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawIQ2_S>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawIQ3_XXS>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawIQ3_S>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event iqx<RawIQ2_XXS>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqx<RawIQ2_XS>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqx<RawIQ2_S>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqx<RawIQ3_XXS>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqx<RawIQ3_S>(sycl::queue&, int, const IqxArgs&, const Deps&);

}  // namespace strata::xe2

namespace strata::glimmer::sycl_kernels::w3 {

namespace {

bool is_bmg_device() noexcept {
    const auto& di = sycl_rt::device_info(sycl_rt::current_device());
    return di.arch == sycl_rt::IntelArch::BmgG31 || di.arch == sycl_rt::IntelArch::BmgG21;
}

int xe_cores_of(sycl::queue& q) noexcept {
    const int cu = static_cast<int>(q.get_device().get_info<sycl::info::device::max_compute_units>());
    return std::max(1, cu / 8);
}

// Per-queue scratch for Q4_0 split-KV attention + window pairs + Wave-3 IQ codebooks.
struct QueueW3State {
    uint8_t* kv4_part = nullptr;
    size_t kv4_part_bytes = 0;
    int32_t* kv4_done = nullptr;
    size_t kv4_done_elems = 0;
    int32_t* kv4_win = nullptr;
    size_t kv4_win_elems = 0;
    float* kv4_tmp_k = nullptr;
    float* kv4_tmp_v = nullptr;
    size_t kv4_tmp_elems = 0;

    // Codebooks for IQ2_XXS(0), IQ2_XS(1), IQ2_S(2), IQ3_XXS(3), IQ3_S(4)
    uint8_t* iq_tables[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    // Cached device Gemm2Job / Gemm2Place descriptors for zero-copy & graph-safe gemm2_jobs replay.
    struct CachedJobList {
        strata::xe2::Gemm2Job* d_jobs = nullptr;
        strata::xe2::Gemm2Place* d_place = nullptr;
        strata::xe2::JobPlan2 plan{8, 16};
        int groups = 0;
    };
    struct JobListKey {
        int qtype = 0, M = 0, K = 0, n_jobs = 0;
        const void* act = nullptr;
        const void* w[8] = {};
        float* y[8] = {};
        int N[8] = {};
        bool operator==(const JobListKey& o) const noexcept {
            if (qtype != o.qtype || M != o.M || K != o.K || n_jobs != o.n_jobs || act != o.act) return false;
            for (int i = 0; i < n_jobs; ++i) {
                if (w[i] != o.w[i] || y[i] != o.y[i] || N[i] != o.N[i]) return false;
            }
            return true;
        }
    };
    struct JobListKeyHash {
        size_t operator()(const JobListKey& k) const noexcept {
            size_t h = static_cast<size_t>(k.qtype) * 1315423911u ^ static_cast<size_t>(k.M * 31 + k.K) ^
                       (static_cast<size_t>(k.n_jobs) << 24) ^ reinterpret_cast<uintptr_t>(k.act);
            for (int i = 0; i < k.n_jobs; ++i) {
                h = h * 1099511628211ull ^ reinterpret_cast<uintptr_t>(k.w[i]);
                h = h * 1099511628211ull ^ reinterpret_cast<uintptr_t>(k.y[i]);
                h = h * 1099511628211ull ^ static_cast<size_t>(k.N[i]);
            }
            return h;
        }
    };
    std::unordered_map<JobListKey, CachedJobList, JobListKeyHash> job_lists;
};

std::mutex g_w3_mu;
std::unordered_map<const sycl::queue*, QueueW3State> g_w3_states;

QueueW3State& get_state(sycl::queue& q) {
    std::lock_guard<std::mutex> lk(g_w3_mu);
    return g_w3_states[&q];
}

int iq_table_slot(int qtype) noexcept {
    switch (qtype) {
        case 16: return 0;  // IQ2_XXS
        case 17: return 1;  // IQ2_XS
        case 22: return 2;  // IQ2_S
        case 18: return 3;  // IQ3_XXS
        case 21: return 4;  // IQ3_S
        default: return -1;
    }
}

const uint8_t* ensure_iq_table(sycl::queue& q, int qtype) {
    const int slot = iq_table_slot(qtype);
    if (slot < 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_w3_mu);
    auto& st = g_w3_states[&q];
    if (st.iq_tables[slot]) return st.iq_tables[slot];

    std::vector<uint8_t> host;
    namespace iq = strata::nemochonk::iq;
    switch (qtype) {
        case 16:
            host.resize(strata::xe2::IQ2_XXS::TABLE);
            strata::xe2::IQ2_XXS::make_table(host.data(), iq::iq2xxs_grid);
            break;
        case 17:
            host.resize(strata::xe2::IQ2_XS::TABLE);
            strata::xe2::IQ2_XS::make_table(host.data(), iq::iq2xs_grid);
            break;
        case 22:
            host.resize(strata::xe2::IQ2_S::TABLE);
            strata::xe2::IQ2_S::make_table(host.data(), iq::iq2s_grid);
            break;
        case 18:
            host.resize(strata::xe2::IQ3_XXS::TABLE);
            strata::xe2::IQ3_XXS::make_table(host.data(), iq::iq3xxs_grid);
            break;
        case 21:
            host.resize(strata::xe2::IQ3_S::TABLE);
            strata::xe2::IQ3_S::make_table(host.data(), iq::iq3s_grid);
            break;
        default:
            return nullptr;
    }
    uint8_t* dev = sycl::aligned_alloc_device<uint8_t>(64, host.size(), q);
    if (!dev) return nullptr;
    q.memcpy(dev, host.data(), host.size()).wait();
    st.iq_tables[slot] = dev;
    return dev;
}

struct PlanKey {
    int qtype, M, N, K, cores;
    bool operator==(const PlanKey& o) const noexcept {
        return qtype == o.qtype && M == o.M && N == o.N && K == o.K && cores == o.cores;
    }
};
struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.qtype);
        h = h * 1315423911u ^ static_cast<size_t>(k.M);
        h = h * 1315423911u ^ static_cast<size_t>(k.N);
        h = h * 1315423911u ^ static_cast<size_t>(k.K);
        h = h * 1315423911u ^ static_cast<size_t>(k.cores);
        return h;
    }
};

std::mutex g_plan_mu;
std::unordered_map<PlanKey, strata::xe2::IqPlan, PlanKeyHash> g_iq_plans;
std::unordered_map<PlanKey, strata::xe2::Plan2, PlanKeyHash> g_q4_plans;

template <class F>
strata::xe2::IqPlan cached_iq_plan(int qtype, int M, int N, int K, int cores) {
    const PlanKey key{qtype, M, N, K, cores};
    std::lock_guard<std::mutex> lk(g_plan_mu);
    auto it = g_iq_plans.find(key);
    if (it != g_iq_plans.end()) return it->second;
    strata::xe2::IqPlan p = strata::xe2::plan_iq<F>(M, N, K, cores);
    // For deterministic single-token vs verify-batch parity (T <= 32), keep split == 1 when M <= 16?
    // Wait: let plan_iq pick fastest split for prefill (M > 32); for M <= 16 keep split == 1 for bit-exact parity!
    if (M <= 16) p.split = 1;
    g_iq_plans.emplace(key, p);
    return p;
}

strata::xe2::Plan2 cached_q4_plan(int M, int N, int K, int cores) {
    const PlanKey key{12, M, N, K, cores};
    std::lock_guard<std::mutex> lk(g_plan_mu);
    auto it = g_q4_plans.find(key);
    if (it != g_q4_plans.end()) return it->second;
    strata::xe2::Plan2 p = strata::xe2::plan_gemm2<strata::xe2::RawQ4_K>(M, N, K, cores);
    if (M <= 16) p.split = 1;
    g_q4_plans.emplace(key, p);
    return p;
}

class KW3FillWin;
class KW3DeinterleaveKV;

}  // namespace

uint32_t feature_mask() noexcept {
    static const uint32_t mask = []() -> uint32_t {
        if (const char* env = std::getenv("STRATA_GLIMMER_W3_MASK"); env != nullptr && env[0] != '\0') {
            return static_cast<uint32_t>(std::strtoul(env, nullptr, 0));
        }
        return kDefaultW3Mask;
    }();
    return mask;
}

bool has_feature(uint32_t bit) noexcept {
    return is_bmg_device() && ((feature_mask() & bit) != 0u);
}

// ---- 1. Rev-3 Q4_0 Split-KV Flash Attention ----

bool kv4_active() noexcept {
    return has_feature(kW3KvQ4);
}

size_t kv4_cache_bytes(int n_kv, int head_dim, int cap) noexcept {
    return strata::xe2::KvQ4_0::bytes(n_kv, head_dim, cap);
}

void launch_kv4_append(sycl::queue& q, const float* k_buf, const float* v_buf, bool kv_stacked,
                       void* cache_k, void* cache_v, int T, int n_kv, int head_dim, int cap, int pos0) {
    if (T <= 0 || n_kv <= 0 || head_dim <= 0) return;
    const float* kp = k_buf;
    const float* vp = v_buf;
    if (kv_stacked) {
        const size_t kv_dim = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);
        const size_t need = static_cast<size_t>(T) * kv_dim;
        auto& st = get_state(q);
        if (need > st.kv4_tmp_elems) {
            q.wait();
            if (st.kv4_tmp_k) sycl::free(st.kv4_tmp_k, q);
            if (st.kv4_tmp_v) sycl::free(st.kv4_tmp_v, q);
            st.kv4_tmp_k = sycl::aligned_alloc_device<float>(64, need, q);
            st.kv4_tmp_v = sycl::aligned_alloc_device<float>(64, need, q);
            st.kv4_tmp_elems = need;
        }
        float* dk = st.kv4_tmp_k;
        float* dv = st.kv4_tmp_v;
        const size_t total = need;
        q.parallel_for<KW3DeinterleaveKV>(sycl::range<1>(total), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            const size_t t = i / kv_dim;
            const size_t d = i - t * kv_dim;
            dk[i] = k_buf[t * (2u * kv_dim) + d];
            dv[i] = k_buf[t * (2u * kv_dim) + kv_dim + d];
        });
        kp = dk;
        vp = dv;
    }
    strata::xe2::KvAppendArgs a{};
    a.k = kp;
    a.v = vp;
    a.kc = static_cast<uint8_t*>(cache_k);
    a.vc = static_cast<uint8_t*>(cache_v);
    a.vmax = nullptr;
    a.M = T;
    a.HKV = n_kv;
    a.D = head_dim;
    a.cap = cap;
    a.pos = pos0;
    strata::xe2::kv_q4_0_append(q, a);
}

bool launch_kv4_solo_attention(sycl::queue& q, const float* q_buf, const void* cache_k, const void* cache_v,
                               float* out, int pos0, int T, int n_head, int n_kv, int head_dim,
                               int sw_win, int cap, float scale) {
    if (!kv4_active() || T <= 0 || head_dim != 128) return false;
    using namespace strata::xe2;

    auto& st = get_state(q);
    const size_t need_win = static_cast<size_t>(T) * 2u;
    if (need_win > st.kv4_win_elems) {
        q.wait();
        if (st.kv4_win) sycl::free(st.kv4_win, q);
        st.kv4_win = sycl::aligned_alloc_device<int32_t>(64, need_win, q);
        st.kv4_win_elems = need_win;
    }
    int32_t* d_win = st.kv4_win;
    q.parallel_for<KW3FillWin>(sycl::range<1>(static_cast<size_t>(T)), [=](sycl::id<1> idx) {
        const int t = static_cast<int>(idx[0]);
        const int end = pos0 + t + 1;
        const int beg = (sw_win > 0 && end > sw_win) ? (end - sw_win) : 0;
        d_win[2 * t + 0] = beg;
        d_win[2 * t + 1] = end;
    });

    AttnArgs a{};
    a.q = q_buf;
    a.k = static_cast<const uint8_t*>(cache_k);
    a.v = static_cast<const uint8_t*>(cache_v);
    a.vmax = nullptr;
    a.win = d_win;
    a.y = out;
    a.M = T;
    a.H = n_head;
    a.HKV = n_kv;
    a.cap = cap;
    a.scale = scale;
    a.splits = 1;
    a.order = kv_q4_0_order(T);

    const int cells = (sw_win > 0) ? std::min(pos0 + T, sw_win + T) : (pos0 + T);
    const int L = kv_q4_0_lane_tiles(a, head_dim);
    const int cores = xe_cores_of(q);
    a.splits = kv_q4_0_splits(a, L, head_dim, std::max(1, cells), cores);

    const size_t np = (a.splits > 1) ? attn_part_bytes(a, L, head_dim) : 0u;
    const size_t nd = static_cast<size_t>(n_kv) * static_cast<size_t>(lane_groups(a, L));
    if (np > st.kv4_part_bytes) {
        q.wait();
        if (st.kv4_part) sycl::free(st.kv4_part, q);
        st.kv4_part = sycl::aligned_alloc_device<uint8_t>(64, np, q);
        st.kv4_part_bytes = np;
    }
    if (nd > st.kv4_done_elems) {
        q.wait();
        if (st.kv4_done) sycl::free(st.kv4_done, q);
        st.kv4_done = sycl::aligned_alloc_device<int32_t>(64, nd, q);
        st.kv4_done_elems = nd;
        q.memset(st.kv4_done, 0, nd * sizeof(int32_t)).wait();
    }
    a.part = st.kv4_part;
    a.done = st.kv4_done;

    kv_q4_0_attention(q, head_dim, Mode::exact, a);
    return true;
}

// ---- 2. Fused 1-Launch QK-Norm + NoPE KV Pack (Global layers: Q5_0 & Q4_0) ----

bool launch_kvpack_global_nope(sycl::queue& q, bool is_q4_0,
                               const float* q_in, const float* k_in, const float* v_in, bool kv_stacked,
                               const float* q_norm, const float* k_norm, float eps,
                               float* q_out, void* cache_k, void* cache_v,
                               int T, int n_head, int n_kv, int head_dim, int cap, int pos0) {
    if (!has_feature(kW3KvPack) || T <= 0 || head_dim != 128) return false;
    if ((cap % 32) != 0 || pos0 < 0 || pos0 + T > cap) return false;
    if (q_in != nullptr && (q_out == nullptr || q_in == q_out)) return false;

    const int kv_dim = n_kv * head_dim;
    strata::xe2::KvPackArgs a{};
    a.q = q_in;
    a.k = k_in;
    a.v = kv_stacked ? (k_in + kv_dim) : v_in;
    a.q_tok = n_head * head_dim;
    a.q_head = head_dim;
    a.k_tok = kv_stacked ? (2 * kv_dim) : kv_dim;
    a.k_head = head_dim;
    a.v_tok = kv_stacked ? (2 * kv_dim) : kv_dim;
    a.v_head = head_dim;
    a.M = T;
    a.H = (q_in != nullptr) ? n_head : 0;
    a.HKV = n_kv;
    a.Dk = head_dim;
    a.Dv = head_dim;
    a.norm = 1;
    a.eps = eps;
    a.qw = q_norm;
    a.kw = k_norm;
    a.rope = strata::xe2::Rope::Off;
    a.rot_at = 0;
    a.n_rot = 0;
    a.fine = nullptr;
    a.coarse = nullptr;
    a.pos0 = pos0;
    a.pos = nullptr;
    a.qo = q_out;
    a.kc = static_cast<uint8_t*>(cache_k);
    a.vc = static_cast<uint8_t*>(cache_v);
    a.vmax = nullptr;
    a.cap = cap;
    a.cell0 = pos0;
    a.runs = nullptr;
    a.items = nullptr;
    a.nruns = 0;

    if (is_q4_0) {
        strata::xe2::kvpack<strata::xe2::KvQ4_0>(q, a);
    } else {
        strata::xe2::kvpack<strata::xe2::KvQ5_0>(q, a);
    }
    return true;
}

// ---- 3. Shadow-VRAM-Free Raw GGUF IQ2/IQ3 (iqx/gemm2) & Raw GGUF Q4_K (gemm2) ----

bool supports_raw_qtype(int qtype) noexcept {
    if (qtype == 12) return has_feature(kW3RawQ4K);
    if (qtype == 16 || qtype == 17 || qtype == 18 || qtype == 21 || qtype == 22) {
        return has_feature(kW3RawIQ);
    }
    return false;
}

size_t raw_act2_bytes(int M, int K) noexcept {
    if (M <= 0 || K < 256 || (K & 255) != 0) return 0u;
    return strata::xe2::act2_bytes(strata::xe2::Act::Q8_K, M, K);
}

bool launch_raw_quantize_q8k(sycl::queue& q, const float* x_f32, void* act2_buf, size_t act2_cap_bytes,
                             int M, int K) {
    if (!is_bmg_device() || !x_f32 || !act2_buf || M <= 0 || K < 256 || (K & 255) != 0) return false;
    const size_t need = raw_act2_bytes(M, K);
    if (need == 0u || need > act2_cap_bytes) return false;
    strata::xe2::quantize2<strata::xe2::Q4_K>(
        q, strata::xe2::ActArgs{x_f32, static_cast<uint8_t*>(act2_buf), M, K});
    return true;
}

bool launch_raw_gemm(sycl::queue& q, int qtype, const void* W_raw, const void* act2_buf,
                     float* Y_f32, int M, int N, int K) {
    if (!supports_raw_qtype(qtype) || !W_raw || !act2_buf || !Y_f32) return false;
    if (M <= 0 || N <= 0 || K < 256 || (K & 255) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(W_raw) & 3u) != 0u) return false;

    const int cores = xe_cores_of(q);
    const auto* w = static_cast<const uint8_t*>(W_raw);
    const auto* act = static_cast<const uint8_t*>(act2_buf);

    if (qtype == 12) {
        if (static_cast<size_t>(N) * static_cast<size_t>(K / 256 * 144) > 0xFFFFFFFFull) return false;
        const auto p = cached_q4_plan(M, N, K, cores);
        strata::xe2::gemm2<strata::xe2::RawQ4_K>(
            q, p.tokens, strata::xe2::Gemm2Args{w, act, Y_f32, M, N, K, p.split, p.rows, nullptr});
        return true;
    }

    const uint8_t* tbl = ensure_iq_table(q, qtype);
    if (!tbl) return false;

    auto dispatch_iq = [&](auto tag) -> bool {
        using F = decltype(tag);
        if (static_cast<size_t>(N) * static_cast<size_t>(K / F::BW * F::BB) > 0xFFFFFFFFull) return false;
        const auto p = cached_iq_plan<F>(qtype, M, N, K, cores);
        strata::xe2::iq_gemm<F>(q, p, strata::xe2::IqArgs{w, act, Y_f32, M, N, K, tbl});
        return true;
    };

    switch (qtype) {
        case 16: return dispatch_iq(strata::xe2::RawIQ2_XXS{});
        case 17: return dispatch_iq(strata::xe2::RawIQ2_XS{});
        case 22: return dispatch_iq(strata::xe2::RawIQ2_S{});
        case 18: return dispatch_iq(strata::xe2::RawIQ3_XXS{});
        case 21: return dispatch_iq(strata::xe2::RawIQ3_S{});
        default: return false;
    }
}

// ---- 4. One-Launch Split-K Narrow GEMV List (`xe2_splitk_narrow_gemv` / `gemm2_jobs`) ----

bool launch_raw_gemm_jobs(sycl::queue& q, int qtype, const void* act2_buf, int M, int K,
                          const RawJobSpec* jobs, int n_jobs) {
    if (!has_feature(kW3Gemm2Jobs) || !supports_raw_qtype(qtype)) return false;
    if (!act2_buf || !jobs || n_jobs < 2 || n_jobs > 8) return false;
    if (M < 1 || M > 32 || K < 256 || (K & 255) != 0) return false;

    auto row_bytes_of = [&](int qt) -> size_t {
        switch (qt) {
            case 12: return static_cast<size_t>(K / 256) * 144u;
            case 16: return static_cast<size_t>(K / 256) * 66u;
            case 17: return static_cast<size_t>(K / 256) * 74u;
            case 22: return static_cast<size_t>(K / 256) * 82u;
            case 18: return static_cast<size_t>(K / 256) * 98u;
            case 21: return static_cast<size_t>(K / 256) * 110u;
            default: return 0u;
        }
    };
    const size_t rb = row_bytes_of(qtype);
    if (rb == 0u) return false;

    QueueW3State::JobListKey key{};
    key.qtype = qtype;
    key.M = M;
    key.K = K;
    key.n_jobs = n_jobs;
    key.act = act2_buf;
    for (int i = 0; i < n_jobs; ++i) {
        if (!jobs[i].w_raw || !jobs[i].y_f32 || jobs[i].N < 1) return false;
        if ((reinterpret_cast<uintptr_t>(jobs[i].w_raw) & 3u) != 0u) return false;
        if (static_cast<size_t>(jobs[i].N) * rb > 0xFFFFFFFFull) return false;
        key.w[i] = jobs[i].w_raw;
        key.y[i] = jobs[i].y_f32;
        key.N[i] = jobs[i].N;
    }

    const uint8_t* tbl = (qtype == 12) ? nullptr : ensure_iq_table(q, qtype);
    if (qtype != 12 && !tbl) return false;

    QueueW3State::CachedJobList cached{};
    {
        std::lock_guard<std::mutex> lk(g_w3_mu);
        auto& st = g_w3_states[&q];
        auto it = st.job_lists.find(key);
        if (it != st.job_lists.end()) {
            cached = it->second;
        } else {
            // Cap cache entries per queue so unit tests with dynamic pointers never leak unboundedly.
            if (st.job_lists.size() >= 1024u) {
                q.wait();
                for (auto& kv : st.job_lists) {
                    if (kv.second.d_jobs) sycl::free(kv.second.d_jobs, q);
                    if (kv.second.d_place) sycl::free(kv.second.d_place, q);
                }
                st.job_lists.clear();
            }
            const int cores = xe_cores_of(q);
            std::vector<strata::xe2::Gemm2Job> hj(static_cast<size_t>(n_jobs));
            for (int i = 0; i < n_jobs; ++i) {
                hj[static_cast<size_t>(i)] = strata::xe2::Gemm2Job{
                    static_cast<const uint8_t*>(jobs[i].w_raw),
                    static_cast<const uint8_t*>(act2_buf),
                    jobs[i].y_f32,
                    M, jobs[i].N, K, 1, 1, {0, 0, 0, 0, 0}
                };
            }
            const strata::xe2::JobPlan2 plan = strata::xe2::plan_jobs2(hj.data(), n_jobs, cores);
            const int groups = strata::xe2::gemm2_place(hj.data(), n_jobs, plan.tokens, nullptr);
            if (groups <= 0) return false;
            std::vector<strata::xe2::Gemm2Place> hp(static_cast<size_t>(groups));
            strata::xe2::gemm2_place(hj.data(), n_jobs, plan.tokens, hp.data());

            auto* dj = sycl::aligned_alloc_device<strata::xe2::Gemm2Job>(64, static_cast<size_t>(n_jobs), q);
            auto* dp = sycl::aligned_alloc_device<strata::xe2::Gemm2Place>(64, static_cast<size_t>(groups), q);
            if (!dj || !dp) {
                if (dj) sycl::free(dj, q);
                if (dp) sycl::free(dp, q);
                return false;
            }
            q.memcpy(dj, hj.data(), static_cast<size_t>(n_jobs) * sizeof(strata::xe2::Gemm2Job));
            q.memcpy(dp, hp.data(), static_cast<size_t>(groups) * sizeof(strata::xe2::Gemm2Place));
            q.wait();
            cached = QueueW3State::CachedJobList{dj, dp, plan, groups};
            st.job_lists.emplace(key, cached);
        }
    }

    const strata::xe2::Gemm2Jobs args{cached.d_jobs, cached.d_place, tbl};
    switch (qtype) {
        case 12: strata::xe2::gemm2_jobs<strata::xe2::RawQ4_K>(q, cached.plan, args, cached.groups); return true;
        case 16: strata::xe2::gemm2_jobs<strata::xe2::RawIQ2_XXS>(q, cached.plan, args, cached.groups); return true;
        case 17: strata::xe2::gemm2_jobs<strata::xe2::RawIQ2_XS>(q, cached.plan, args, cached.groups); return true;
        case 22: strata::xe2::gemm2_jobs<strata::xe2::RawIQ2_S>(q, cached.plan, args, cached.groups); return true;
        case 18: strata::xe2::gemm2_jobs<strata::xe2::RawIQ3_XXS>(q, cached.plan, args, cached.groups); return true;
        case 21: strata::xe2::gemm2_jobs<strata::xe2::RawIQ3_S>(q, cached.plan, args, cached.groups); return true;
        default: return false;
    }
}

}  // namespace strata::glimmer::sycl_kernels::w3
