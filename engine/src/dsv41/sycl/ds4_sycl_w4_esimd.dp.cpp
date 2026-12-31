// SPDX-License-Identifier: MIT
// engine/src/dsv41/sycl/ds4_sycl_w4_esimd.dp.cpp
// Cleanroom Wave-4 Intel Xe2 Battlemage (bmg-g31 / bmg-g21, GRF128, 0 B spills) ESIMD XMX DPAS adapters
// for DeepSeek-V4.1-Flash (`strata-dsv41`).
// Include xe2_* headers BEFORE any runtime headers so Windows macros never collide.

#include "xe2_w3/xe2_core.hpp"
#include "xe2_w3/xe2_gemm2.hpp"
#include "xe2_w3/xe2_gemm2_api.hpp"
#include "xe2_w3/xe2_head.hpp"
#include "xe2_w3/xe2_moep.hpp"
#include "xe2_w3/xe2_q5_k.hpp"
#include "xe2_w3/xe2_raw_iq2.hpp"
#include "xe2_w3/xe2_raw_iq3.hpp"
#include "xe2_w3/xe2_raw_iq4.hpp"
#include "xe2_w3/xe2_raw_q1_0.hpp"
#include "xe2_w3/xe2_raw_q4_k.hpp"

#include "ds4_sycl_w4_esimd.hpp"
#include "ds4_sycl_rt.hpp"
#include "ds4_iq.cuh"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace ds4_w4_cb {
#include "strata/quant/strata-quant-common.h"
}

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace strata::ds4::sycl_w4 {

namespace {

namespace xe = strata::xe2;
namespace iq = strata::ds4::gguf::iq;

struct Ds4W4Iq4Codes {
    static constexpr int at(int i) { return ds4_w4_cb::kvalues_iq4nl[i]; }
};
using RawIQ4NL = xe::RawIQ4_NL<Ds4W4Iq4Codes>;

constexpr int kMaxDevs = 16;

bool env_flag(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return std::atoi(v) != 0;
}

bool w4_master_on() noexcept {
    static const bool on = env_flag("DS4_SYCL_W4", true);
    return on;
}
bool w4_moep_on() noexcept {
    static const bool on = env_flag("DS4_SYCL_W4_MOEP", true);
    return on;
}
bool w4_q5k_on() noexcept {
    static const bool on = env_flag("DS4_SYCL_W4_Q5K", true);
    return on;
}
bool w4_head_on() noexcept {
    static const bool on = env_flag("DS4_SYCL_W4_HEAD", true);
    return on;
}

std::atomic<uint64_t> g_moep_hits{0};
std::atomic<uint32_t> g_moep_gave_up{0};
std::atomic<uint64_t> g_q5k_mv_hits{0};
std::atomic<uint64_t> g_head_hits{0};
std::atomic<uint64_t> g_head_argmax_hits{0};
std::atomic<uint64_t> g_q5k_repacks{0};
std::atomic<bool> g_banner_printed{false};

// Range registry of static VRAM Q5_K weight buffers repacked in-place into xe2::Q5_K tiles (0 B extra VRAM).
struct PackedQ5KRange {
    const uint8_t* begin = nullptr;
    const uint8_t* end = nullptr;
    size_t pstride = 0;
};
std::mutex g_packed_q5k_mu;
std::vector<PackedQ5KRange> g_packed_q5k;

struct W4DevState {
    std::mutex mu;
    bool initialized = false;
    bool ok = false;
    int cores = 1;
    size_t l2_bytes = 0;
    size_t max_slm = 65536;

    // IQ2/IQ3 codebook tables for moep (uploaded once per BMG device)
    uint8_t* tbl_iq2_xxs = nullptr;
    uint8_t* tbl_iq2_xs = nullptr;
    uint8_t* tbl_iq2_s = nullptr;
    uint8_t* tbl_iq3_xxs = nullptr;
    uint8_t* tbl_iq3_s = nullptr;

    // Prompt MoE (`xe2_moep`) reusable scratch buffers
    xe::Moe3Expert* d_moep_experts = nullptr;
    size_t cap_moep_experts = 0;
    xe::MoepLayer* d_moep_layer = nullptr;
    uint8_t* d_moep_plan = nullptr;
    size_t cap_moep_plan = 0;
    uint8_t* d_moep_work = nullptr;
    size_t cap_moep_work = 0;
    uint32_t* d_moep_state = nullptr;
    size_t cap_moep_state = 0;
    uint32_t* h_moep_gave_up = nullptr;
    float* d_moep_y = nullptr;
    size_t cap_moep_y = 0;

    // Q5_K verify GEMM + fused head reusable scratch buffers
    uint8_t* d_pack_tmp = nullptr;
    size_t cap_pack_tmp = 0;
    uint8_t* d_act = nullptr;
    size_t cap_act = 0;
    float* d_xf32 = nullptr;
    size_t cap_xf32 = 0;
    float* d_y = nullptr;
    size_t cap_y = 0;
    xe::HeadResult* d_head_out = nullptr;
    uint8_t* d_head_work = nullptr;
    size_t cap_head_work = 0;

    // Last fused head argmax cache (for zero-scan greedy sample_tokens)
    const sycl::queue* last_head_q = nullptr;
    const float* last_head_logits = nullptr;
    int last_head_rows = 0;
    int last_head_v = 0;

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

    const uint8_t* table_for(int t) const noexcept {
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

W4DevState g_w4[kMaxDevs];

struct W4TelemetryGuard {
    ~W4TelemetryGuard() {
        const uint64_t mh = g_moep_hits.load(std::memory_order_relaxed);
        const uint64_t qh = g_q5k_mv_hits.load(std::memory_order_relaxed);
        const uint64_t hh = g_head_hits.load(std::memory_order_relaxed);
        const uint64_t ah = g_head_argmax_hits.load(std::memory_order_relaxed);
        if (mh == 0 && qh == 0 && hh == 0 && ah == 0) return;
        // Read CPU-side atomics only (never call SYCL/Level-Zero after main() teardown).
        const uint32_t gave_up = g_moep_gave_up.load(std::memory_order_relaxed);
        std::fprintf(stderr,
                     "DS4_SYCL_W4_DISPATCH_STATS moep=%llu moep_gave_up=%u q5k_mv=%llu q5k_repacks=%llu head=%llu head_argmax=%llu\n",
                     (unsigned long long) mh, gave_up,
                     (unsigned long long) qh, (unsigned long long) g_q5k_repacks.load(std::memory_order_relaxed),
                     (unsigned long long) hh, (unsigned long long) ah);
        std::fflush(stderr);
    }
};
static W4TelemetryGuard g_w4_telemetry{};

bool ensure_w4(sycl::queue& q, int dev, W4DevState*& out) {
    if (!w4_master_on() || dev < 0 || dev >= kMaxDevs) return false;
    const auto& info = sycl_rt::device_info(dev);
    if (!info.is_bmg) return false;

    W4DevState& st = g_w4[dev];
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
        st.l2_bytes = q.get_device().get_info<sycl::info::device::global_mem_cache_size>();
    } catch (...) {
        st.l2_bytes = 0;
    }
    try {
        const size_t lm = q.get_device().get_info<sycl::info::device::local_mem_size>();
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
    xe::Iq2Base<xe::Iq2XxsBlock>::make_table(t_xxs.data(), ds4_w4_cb::iq2xxs_grid);
    std::vector<uint8_t> t_xs(xe::RawIQ2_XS::TABLE);
    xe::Iq2Base<xe::Iq2XsBlock>::make_table(t_xs.data(), ds4_w4_cb::iq2xs_grid);
    std::vector<uint8_t> t_s(xe::RawIQ2_S::TABLE);
    xe::Iq2Base<xe::Iq2SBlock>::make_table(t_s.data(), ds4_w4_cb::iq2s_grid);
    std::vector<uint8_t> t_3xxs(xe::RawIQ3_XXS::TABLE);
    xe::Iq3Base<xe::Iq3XxsBlock>::make_table(t_3xxs.data(), ds4_w4_cb::iq3xxs_grid);
    std::vector<uint8_t> t_3s(xe::RawIQ3_S::TABLE);
    xe::Iq3Base<xe::Iq3SBlock>::make_table(t_3s.data(), ds4_w4_cb::iq3s_grid);

    bool ok =
        upload_tbl(st.tbl_iq2_xxs, t_xxs) &&
        upload_tbl(st.tbl_iq2_xs, t_xs) &&
        upload_tbl(st.tbl_iq2_s, t_s) &&
        upload_tbl(st.tbl_iq3_xxs, t_3xxs) &&
        upload_tbl(st.tbl_iq3_s, t_3s);

    if (ok) {
        st.d_moep_layer = sycl::aligned_alloc_device<xe::MoepLayer>(64, 1, q);
        st.d_head_out = sycl::aligned_alloc_device<xe::HeadResult>(64, 1, q);
        st.h_moep_gave_up = sycl::malloc_host<uint32_t>(1, q);
        ok = (st.d_moep_layer != nullptr && st.d_head_out != nullptr && st.h_moep_gave_up != nullptr);
        if (ok) {
            st.h_moep_gave_up[0] = 0u;
            q.memset(st.d_head_out, 0, sizeof(xe::HeadResult)).wait();
        }
    }

    st.ok = ok;
    st.initialized = true;
    out = &st;
    if (ok && !g_banner_printed.exchange(true, std::memory_order_acq_rel)) {
        std::fprintf(stderr,
                     "DS4_SYCL_ACTIVE_FEATURES dev=%s cores=%d w4_moep=%d w4_q5k=%d w4_head=%d\n",
                     info.name.c_str(), st.cores,
                     w4_moep_on() ? 1 : 0, w4_q5k_on() ? 1 : 0, w4_head_on() ? 1 : 0);
        std::fflush(stderr);
    }
    return st.ok;
}

// ================================================================
// ESIMD Wave-4 Kernel Functors (GRF128, 0 B spills)
// ================================================================
template <class F, class FD>
struct W4MoepKernel {
    static constexpr bool kTogether = true, kStateful = true;
    xe::MoepArgs a;
    xe::Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::moep_worker<F, FD>(a, static_cast<int>(it.get_local_id(0)), slm);
    }
};

struct W4Quantize2Q8K {
    xe::ActArgs a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::act2_thread<xe::Act::Q8_K>(a, static_cast<int>(it.get_global_id(0)), nullptr);
    }
};

template <int G>
struct W4Gemm2Q5K {
    xe::Gemm2Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::gemm2_thread<xe::Q5_K, G, false>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), xe::Slm{});
    }
};

template <int G>
struct W4Gemm2Q5KSplit {
    static constexpr bool kTogether = true;
    xe::Gemm2Args a;
    xe::Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::gemm2_thread<xe::Q5_K, G, true>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)), slm);
    }
};

template <int T>
struct W4HeadQ5K {
    static constexpr bool kTogether = true, kStateful = true;
    xe::HeadArgs a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        xe::es::slm_init<(uint32_t) xe::head_slm(T)>();
        xe::head_thread<xe::Q5_K, T>(a, static_cast<int>(it.get_group(0)), static_cast<int>(it.get_local_id(0)));
    }
};

// ================================================================
// 1. One-Launch Prompt MoE (`xe2_prompt_moe_gemm`)
// ================================================================
template <class F, class FD>
bool run_moep_typed(sycl::queue& q, W4DevState& st,
                    const uint8_t* wbase, size_t stride, const size_t tr[3],
                    int tg, int td,
                    const int* d_bounds, int row0, int nrows, int n_exp,
                    int T, int top_k, int D, int H, float limit,
                    const float* x, const int* pos, const float* rw, float* acc) {
    if (T < 1 || T > 4096 || n_exp < 1 || n_exp > 512 || top_k < 1 || top_k > xe::kMoepTop) return false;
    if (nrows <= 0 || (D % F::BW) != 0 || (H % FD::BW) != 0) return false;
    if (((uintptr_t) wbase & 3u) != 0u || (stride & 3u) != 0u ||
        (tr[0] & 3u) != 0u || (tr[1] & 3u) != 0u || (tr[2] & 3u) != 0u) return false;
    const uint8_t* tbl_g = st.table_for(tg);
    const uint8_t* tbl_d = st.table_for(td);
    if constexpr (F::TABLE > 0) { if (!tbl_g) return false; }
    if constexpr (FD::TABLE > 0) { if (!tbl_d) return false; }

    // Shape for this batch: exact (T, n_exp, top_k, D, H, D) so work/plan fit tightly in VRAM
    const xe::MoepShape z{T, n_exp, top_k, D, H, D, st.cores, st.l2_bytes, {}};
    const xe::MoepLayout at{z.M, z.E, z.top};
    const size_t exp_b = static_cast<size_t>(n_exp) * sizeof(xe::Moe3Expert);
    const size_t plan_b = xe::moep_plan_bytes(z);
    const size_t work_b = xe::moep_work_bytes<F, FD>(z);
    const size_t state_b = xe::moep_state_bytes(z);
    const size_t y_b = static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(float);

    if (!st.ensure_buf(q, st.d_moep_experts, st.cap_moep_experts, exp_b) ||
        !st.ensure_buf(q, st.d_moep_plan, st.cap_moep_plan, plan_b) ||
        !st.ensure_buf(q, st.d_moep_work, st.cap_moep_work, work_b) ||
        !st.ensure_buf(q, st.d_moep_state, st.cap_moep_state, state_b) ||
        !st.ensure_buf(q, st.d_moep_y, st.cap_moep_y, y_b)) {
        return false;
    }
    // Always clear state (~2 KB) before each slab so varying n_exp/units across slabs start clean.
    q.memset(st.d_moep_state, 0, state_b);

    const int E_pad = xe::pad_to(n_exp, 16);
    const int n_blocks = at.blocks();
    const int who_at = at.who_at();
    const int weight_at = at.weight_at();
    const int mask_at = at.mask_at();
    const int place_at = at.place_at();
    const int units_at = at.units_at();
    const size_t mask_bytes = static_cast<size_t>(n_blocks) * static_cast<size_t>(E_pad) * sizeof(uint32_t);

    // 1. Zero mask array once (tiny: <= 128 * 384 * 4 = 192 KB)
    uint8_t* d_plan = st.d_moep_plan;
    q.memset(d_plan + mask_at, 0, mask_bytes);

    // 2. Build experts[], who[T][16], weight[T][16], and mask[blocks][E_pad] directly on GPU (0 host sync!)
    const int r1 = row0 + nrows;
    xe::Moe3Expert* d_exp = st.d_moep_experts;
    const size_t tr0 = tr[0], tr1 = tr[1], tr2 = tr[2];
    const size_t n_work = static_cast<size_t>(std::max(T, n_exp));
    q.parallel_for(sycl::range<1>(n_work), [=](sycl::id<1> id) {
        const int idx = static_cast<int>(id[0]);
        if (idx < n_exp) {
            const uint8_t* blob = wbase + static_cast<size_t>(idx) * stride;
            d_exp[idx] = xe::Moe3Expert{blob + tr0, blob + tr1, blob + tr2, nullptr};
        }
        if (idx < T) {
            int32_t* w_out = reinterpret_cast<int32_t*>(d_plan + who_at) + idx * 16;
            float* p_out = reinterpret_cast<float*>(d_plan + weight_at) + idx * 16;
            uint32_t* mask_row = reinterpret_cast<uint32_t*>(d_plan + mask_at) + (idx >> 5) * E_pad;
            const uint32_t bit = 1u << (idx & 31);
            int slot_out = 0;
            for (int k = 0; k < top_k; ++k) {
                const int r = pos[static_cast<size_t>(idx) * 8u + static_cast<size_t>(k)];
                if (r < row0 || r >= r1) continue;
                // Binary search monotonic d_bounds[0..n_exp] for e with d_bounds[e] <= r < d_bounds[e+1]
                int lo = 0, hi = n_exp;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (d_bounds[mid] <= r) lo = mid;
                    else hi = mid;
                }
                w_out[slot_out] = lo;
                p_out[slot_out] = rw[static_cast<size_t>(idx) * 8u + static_cast<size_t>(k)];
                ++slot_out;
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    mref(mask_row[lo]);
                mref.fetch_or(bit);
            }
            for (; slot_out < 16; ++slot_out) {
                w_out[slot_out] = -1;
                p_out[slot_out] = 0.0f;
            }
        }
    });

    // 3. Finalize MoepHead, place[blocks][E_pad], units[], and write MoepLayer (1 tiny single_task, 0 host sync!)
    const xe::MoepLayer layer_host = xe::moep_layer<F, FD>(
        z, st.d_moep_experts, x, d_plan, st.d_moep_work, st.d_moep_state, st.d_moep_y, tbl_g, tbl_d, limit);
    xe::MoepLayer* d_layer = st.d_moep_layer;
    q.single_task([=]() {
        *d_layer = layer_host;
        const uint32_t* mask_u = reinterpret_cast<const uint32_t*>(d_plan + mask_at);
        int32_t* place_i = reinterpret_cast<int32_t*>(d_plan + place_at);
        auto* unit_u = reinterpret_cast<xe::MoepUnit*>(d_plan + units_at);
        xe::MoepHead h{};
        h.tokens = T;
        for (int e = 0; e < n_exp; ++e) {
            const int first = h.slots;
            for (int b = 0; b < n_blocks; ++b) {
                place_i[b * E_pad + e] = h.slots;
                const uint32_t v = mask_u[b * E_pad + e];
                h.slots += static_cast<int>(sycl::popcount(v));
            }
            if (h.slots > first) {
                ++h.experts;
                for (int s = first; s < h.slots; s += xe::kMoepBlock) {
                    const int nt = (h.slots - s < xe::kMoepBlock) ? (h.slots - s) : xe::kMoepBlock;
                    unit_u[h.units++] = xe::MoepUnit{e, s, nt, 0};
                }
            }
        }
        *reinterpret_cast<xe::MoepHead*>(d_plan) = h;
    });

    // 4. ONE-LAUNCH Persistent Prompt MoE (gate + up + clamped SwiGLU + quant + down + weighted gather -> d_moep_y)
    const int workers = 2 * std::max(1, st.cores);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(workers) * xe::kMoepThreads, xe::kMoepThreads),
            W4MoepKernel<F, FD>{xe::MoepArgs{d_layer, workers, 0}, xe::Slm::of(h, xe::kMoepSlm)});
    });

    // 5. Accumulate d_moep_y[T][D] into acc[T][D] and mirror gave_up counter to host USM (0 sync!)
    const float* moep_y = st.d_moep_y;
    const uint32_t* d_state = st.d_moep_state;
    uint32_t* h_gave_up = st.h_moep_gave_up;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(D);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const size_t i = id[0];
        acc[i] += moep_y[i];
        if (i == 0 && h_gave_up != nullptr) {
            const uint32_t gu = d_state[xe::kMoepGaveUp];
            if (gu != 0u) h_gave_up[0] += gu;
        }
    });

    g_moep_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// ================================================================
// 2. In-Place GPU Tile Repack for Q5_K (0 B persistent extra VRAM)
// ================================================================
bool ensure_packed_q5k(sycl::queue& q, W4DevState* st, const uint8_t* w_const, int N, int K, bool keep_tmp) {
    if (!w_const || N <= 0 || K <= 0 || (N % 16) != 0 || (K % 256) != 0 || ((uintptr_t) w_const & 3u) != 0u) {
        return false;
    }
    const int nb = K / 256;
    const int n_panels = N / 16;
    const size_t pstride = static_cast<size_t>(nb) * 2816u;  // 16 * nb * 176 == nb * 2816 (EXACT same size!)
    const uint8_t* w_end = w_const + static_cast<size_t>(n_panels) * pstride;
    {
        std::lock_guard<std::mutex> lk(g_packed_q5k_mu);
        for (const auto& r : g_packed_q5k) {
            if (w_const >= r.begin && w_end <= r.end) {
                return r.pstride == pstride && ((static_cast<size_t>(w_const - r.begin) % pstride) == 0u);
            }
            if (w_const < r.end && w_end > r.begin) {
                return false;  // Partial/misaligned overlap: do not corrupt
            }
        }
    }

    uint8_t* w = const_cast<uint8_t*>(w_const);
    const int batch_panels = std::max(1, std::min(n_panels, static_cast<int>((16ull << 20) / std::max<size_t>(1u, pstride))));
    const size_t tmp_bytes = static_cast<size_t>(batch_panels) * pstride;

    uint8_t* tmp = nullptr;
    bool owned_tmp = false;
    if (keep_tmp && st != nullptr) {
        if (!st->ensure_buf(q, st->d_pack_tmp, st->cap_pack_tmp, tmp_bytes)) return false;
        tmp = st->d_pack_tmp;
    } else {
        tmp = sycl::aligned_alloc_device<uint8_t>(64, tmp_bytes, q);
        if (!tmp) return false;
        owned_tmp = true;
    }

    for (int p0 = 0; p0 < n_panels; p0 += batch_panels) {
        const int np = std::min(batch_panels, n_panels - p0);
        const size_t cur_bytes = static_cast<size_t>(np) * pstride;
        uint8_t* w_base = w + static_cast<size_t>(p0) * pstride;
        q.memset(tmp, 0, cur_bytes);
        const size_t n_tiles = static_cast<size_t>(np) * static_cast<size_t>(nb);
        q.parallel_for(sycl::range<1>(n_tiles), [=](sycl::id<1> id) {
            const size_t tid = id[0];
            const int lp = static_cast<int>(tid / static_cast<size_t>(nb));
            const int b = static_cast<int>(tid - static_cast<size_t>(lp) * static_cast<size_t>(nb));
            uint8_t* tile = tmp + static_cast<size_t>(lp) * pstride + static_cast<size_t>(b) * 2816u;
            const uint8_t* raw_panel = w_base + static_cast<size_t>(lp) * pstride;
            uint8_t* A = tile + 64;
            uint8_t* B = tile + 128;
            uint8_t* C = tile + 192;
            for (int r = 0; r < 16; ++r) {
                const uint8_t* blk = raw_panel + (static_cast<size_t>(r) * static_cast<size_t>(nb) + static_cast<size_t>(b)) * 176u;
                // KHead::pack(blk, tile, r)
                tile[2 * r] = blk[0];
                tile[2 * r + 1] = blk[1];
                tile[32 + 2 * r] = blk[2];
                tile[32 + 2 * r + 1] = blk[3];
                const uint8_t* sc_p = blk + 4;
                unsigned sc[8], mn[8];
                for (int i = 0; i < 4; ++i) {
                    sc[i] = sc_p[i] & 63u;
                    mn[i] = sc_p[4 + i] & 63u;
                    sc[4 + i] = (sc_p[8 + i] & 15u) | ((sc_p[i] >> 6) << 4);
                    mn[4 + i] = static_cast<unsigned>(sc_p[8 + i] >> 4) | (static_cast<unsigned>(sc_p[4 + i] >> 6) << 4);
                }
                for (int i = 0; i < 4; ++i) {
                    A[i * 16 + r] |= static_cast<uint8_t>(sc[i]);
                    B[i * 16 + r] |= static_cast<uint8_t>(sc[4 + i]);
                    C[r * 4 + i] |= static_cast<uint8_t>(mn[i]);
                    A[r * 4 + i] |= static_cast<uint8_t>((mn[4 + i] & 3u) << 6);
                    B[r * 4 + i] |= static_cast<uint8_t>(((mn[4 + i] >> 2) & 3u) << 6);
                    C[r * 4 + i] |= static_cast<uint8_t>((mn[4 + i] >> 4) << 6);
                }
                // Q5_K body pack
                for (int s = 0; s < 8; ++s) {
                    uint8_t* t = tile + 256 + s * 320;
                    for (int l = 0; l < 32; ++l) {
                        const unsigned v = ((blk[48 + (s >> 1) * 32 + l] >> ((s & 1) * 4)) & 15u) |
                                           (((blk[16 + l] >> s) & 1u) << 4);
                        const int i = (l & 15) >> 2;
                        const int at = i * 64 + r * 4 + (l & 3);
                        if (l < 16) t[at] |= static_cast<uint8_t>(v);
                        else {
                            t[at] |= static_cast<uint8_t>((v & 7u) << 5);
                            t[256 + r * 4 + (l & 3)] |= static_cast<uint8_t>((v >> 3) << (2 * i));
                        }
                    }
                }
            }
        });
        q.memcpy(w_base, tmp, cur_bytes);
        if (owned_tmp) q.wait();
    }
    if (owned_tmp) sycl::free(tmp, q);

    {
        std::lock_guard<std::mutex> lk(g_packed_q5k_mu);
        g_packed_q5k.push_back(PackedQ5KRange{w_const, w_end, pstride});
    }
    g_q5k_repacks.fetch_add(1, std::memory_order_relaxed);
    return true;
}

template <int G>
void launch_q5k_gemm2_g(sycl::queue& q, const xe::Gemm2Args& a) {
    const size_t local = static_cast<size_t>(a.rows * a.split);
    const size_t global = static_cast<size_t>(xe::gemm2_groups<G>(a)) * local;
    q.submit([&](sycl::handler& h) {
        if (a.split == 1) h.parallel_for(sycl::nd_range<1>(global, local), W4Gemm2Q5K<G>{a});
        else h.parallel_for(sycl::nd_range<1>(global, local), W4Gemm2Q5KSplit<G>{a, xe::Slm::of(h, xe::gemm2_slm<G>(a))});
    });
}

void launch_q5k_head(sycl::queue& q, const xe::HeadArgs& a) {
    const sycl::nd_range<1> r(
        static_cast<size_t>(xe::head_groups(a.V)) * xe::kHeadThreads,
        static_cast<size_t>(xe::kHeadThreads));
    const int T = xe::head_tokens(a.M);
    q.submit([&](sycl::handler& h) {
        if (T == 8) h.parallel_for(r, W4HeadQ5K<8>{a});
        else if (T == 16) h.parallel_for(r, W4HeadQ5K<16>{a});
        else h.parallel_for(r, W4HeadQ5K<32>{a});
    });
}

}  // namespace

// ================================================================
// Public API
// ================================================================
bool w4_prompt_moe_set_esimd(cudaStream_t s,
                             const uint8_t* wbase, size_t stride, const size_t tr[3],
                             int tg, int td,
                             const int* d_bounds, int row0, int nrows, int n_exp,
                             int T, int top_k, int D, int H, float limit,
                             const float* x, const int* pos, const float* rw, float* acc) {
    if (!w4_moep_on() || !wbase || !d_bounds || !x || !pos || !rw || !acc) return false;
    if (tg != td) return false;  // Homogeneous gate/up/down formats
    try {
        auto& q = sycl_rt::queue_from_stream(s);
        const int dev = sycl_rt::device_from_stream(s);
        W4DevState* st = nullptr;
        if (!ensure_w4(q, dev, st)) return false;

        switch (tg) {
            case iq::kQ1_0:
                return run_moep_typed<xe::RawQ1_0, xe::RawQ1_0>(
                    q, *st, wbase, stride, tr, tg, td, d_bounds, row0, nrows, n_exp, T, top_k, D, H, limit, x, pos, rw, acc);
            case iq::kQ4_K:
                return run_moep_typed<xe::RawQ4_K, xe::RawQ4_K>(
                    q, *st, wbase, stride, tr, tg, td, d_bounds, row0, nrows, n_exp, T, top_k, D, H, limit, x, pos, rw, acc);
            case iq::kIQ4_NL:
                return run_moep_typed<RawIQ4NL, RawIQ4NL>(
                    q, *st, wbase, stride, tr, tg, td, d_bounds, row0, nrows, n_exp, T, top_k, D, H, limit, x, pos, rw, acc);
            case iq::kIQ2_XS:
                return run_moep_typed<xe::RawIQ2_XS, xe::RawIQ2_XS>(
                    q, *st, wbase, stride, tr, tg, td, d_bounds, row0, nrows, n_exp, T, top_k, D, H, limit, x, pos, rw, acc);
            case iq::kIQ2_XXS:
                return run_moep_typed<xe::RawIQ2_XXS, xe::RawIQ2_XXS>(
                    q, *st, wbase, stride, tr, tg, td, d_bounds, row0, nrows, n_exp, T, top_k, D, H, limit, x, pos, rw, acc);
            case iq::kIQ2_S:
                return run_moep_typed<xe::RawIQ2_S, xe::RawIQ2_S>(
                    q, *st, wbase, stride, tr, tg, td, d_bounds, row0, nrows, n_exp, T, top_k, D, H, limit, x, pos, rw, acc);
            case iq::kIQ3_XXS:
                return run_moep_typed<xe::RawIQ3_XXS, xe::RawIQ3_XXS>(
                    q, *st, wbase, stride, tr, tg, td, d_bounds, row0, nrows, n_exp, T, top_k, D, H, limit, x, pos, rw, acc);
            case iq::kIQ3_S:
                return run_moep_typed<xe::RawIQ3_S, xe::RawIQ3_S>(
                    q, *st, wbase, stride, tr, tg, td, d_bounds, row0, nrows, n_exp, T, top_k, D, H, limit, x, pos, rw, acc);
            default:
                return false;
        }
    } catch (const std::exception& e) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            std::fprintf(stderr, "[dsv41-w4] prompt_moe fallback (tg=%d T=%d n_exp=%d): %s\n", tg, T, n_exp, e.what());
        }
        return false;
    }
}

bool w4_q5k_mv_esimd(sycl::queue& q, int dev,
                     const uint8_t* w, size_t ld,
                     const float* xf, size_t xf_cs,
                     float* y, size_t ycs, const float* bias, float alpha,
                     int N, int K, int ncol) {
    // Only vocab LM head (129280); never match MLA kv_b_proj (N=32768)!
    const bool is_head = (N >= 65536 && bias == nullptr && alpha == 1.0f && (ncol == 1 || ycs == static_cast<size_t>(N)));
    if (is_head && !w4_head_on() && !w4_q5k_on()) return false;
    if (!is_head && !w4_q5k_on()) return false;
    if (!w || !xf || !y || ncol < 1 || ncol > 16 || N < 16 || (N % 16) != 0 || K < 256 || (K % 256) != 0) return false;
    const size_t rb = static_cast<size_t>(K / 256) * 176u;
    if (ld != rb || ((uintptr_t) w & 3u) != 0u) return false;

    try {
        W4DevState* st = nullptr;
        if (!ensure_w4(q, dev, st)) return false;
        if (st->d_pack_tmp != nullptr) w4_release_pack_scratch(dev);
        if (!ensure_packed_q5k(q, st, w, N, K, false)) return false;

        const size_t act_bytes = xe::act2_bytes(xe::Act::Q8_K, ncol, K);
        const bool need_pack_x = (ncol > 1 && xf_cs != static_cast<size_t>(K));
        if (!st->ensure_buf(q, st->d_act, st->cap_act, act_bytes)) return false;
        if (need_pack_x && !st->ensure_buf(q, st->d_xf32, st->cap_xf32, static_cast<size_t>(ncol) * K * sizeof(float))) return false;

        const float* x_in = xf;
        if (need_pack_x) {
            float* dst = st->d_xf32;
            q.parallel_for(sycl::range<1>(static_cast<size_t>(ncol) * K), [=](sycl::id<1> id) {
                const size_t i = id[0];
                const int r = static_cast<int>(i / static_cast<size_t>(K));
                const int c = static_cast<int>(i - static_cast<size_t>(r) * static_cast<size_t>(K));
                dst[i] = xf[static_cast<size_t>(r) * xf_cs + c];
            });
            x_in = dst;
        }

        // Quantize activations to Q8_K once
        const size_t qt = static_cast<size_t>(xe::act2_threads(ncol, K));
        const size_t qloc = (qt % 4u == 0u) ? 4u : ((qt % 2u == 0u) ? 2u : 1u);
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(qt, qloc), W4Quantize2Q8K{xe::ActArgs{x_in, st->d_act, ncol, K}});
        });

        // Path A: Fused LM-Head + Greedy Argmax (`xe2_fused_head_sample`) for output.weight (129280x5120 Q5_K)
        if (is_head && w4_head_on()) {
            const size_t wb = xe::head_work_bytes(16, N, 1);
            const bool need_zero = (wb > st->cap_head_work || st->d_head_work == nullptr);
            if (st->ensure_buf(q, st->d_head_work, st->cap_head_work, wb)) {
                if (need_zero) q.memset(st->d_head_work, 0, xe::kHeadState);
                xe::HeadArgs ha{};
                ha.w = w;
                ha.act = st->d_act;
                ha.work = st->d_head_work;
                ha.out = st->d_head_out;
                ha.logits = y;  // Write full logits AND compute exact argmax in 1 pass
                ha.V = N;
                ha.K = K;
                ha.M = ncol;
                ha.k = 1;
                launch_q5k_head(q, ha);
                st->last_head_q = &q;
                st->last_head_logits = y;
                st->last_head_rows = ncol;
                st->last_head_v = N;
                g_head_hits.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }

        // Path B: Packed Q5_K Verify/Decode GEMM (`xe2_verify_gemm_q5_k`)
        const bool need_tmp_y = (ncol > 1 && ycs != static_cast<size_t>(N)) || bias != nullptr || alpha != 1.0f;
        if (need_tmp_y && !st->ensure_buf(q, st->d_y, st->cap_y, static_cast<size_t>(ncol) * N * sizeof(float))) return false;
        float* y_dst = need_tmp_y ? st->d_y : y;

        const int want_t = (ncol <= 8) ? 8 : 16;
        xe::Plan2 p = xe::plan_gemm2<xe::Q5_K>(ncol, N, K, st->cores, want_t);
        const int g = (p.tokens == 8) ? 1 : (p.tokens == 16 ? 2 : 4);
        const size_t slm_need = p.split > 1 ? static_cast<size_t>(p.rows) * static_cast<size_t>(p.split) * static_cast<size_t>(g) * 512u : 0u;
        if (slm_need > st->max_slm || (p.split > 1 && p.rows * p.split > 32)) {
            p.split = 1;
            p.rows = std::max(1, std::min(p.rows, 32));
        }
        const xe::Gemm2Args ga{w, st->d_act, y_dst, ncol, N, K, p.split, p.rows, nullptr};
        if (p.tokens == 8) launch_q5k_gemm2_g<1>(q, ga);
        else if (p.tokens == 16) launch_q5k_gemm2_g<2>(q, ga);
        else launch_q5k_gemm2_g<4>(q, ga);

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
        g_q5k_mv_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    } catch (const std::exception& e) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            std::fprintf(stderr, "[dsv41-w4] q5k fallback (N=%d K=%d M=%d): %s\n", N, K, ncol, e.what());
        }
        return false;
    }
}

bool w4_try_consume_head_argmax(sycl::queue& q, int dev,
                                const float* logits, int T, int V, int32_t* out_tok) {
    if (!w4_head_on() || dev < 0 || dev >= kMaxDevs || !logits || !out_tok || T < 1 || T > 16) return false;
    W4DevState& st = g_w4[dev];
    if (!st.ok || !st.d_head_out || st.last_head_q != &q || st.last_head_v != V) return false;
    if (st.last_head_logits == nullptr || st.last_head_rows < 1) return false;

    const ptrdiff_t diff = logits - st.last_head_logits;
    if (diff < 0 || (diff % V) != 0) return false;
    const int row0 = static_cast<int>(diff / V);
    if (row0 + T > st.last_head_rows) return false;

    const int32_t* src = st.d_head_out->token + row0;
    q.memcpy(out_tok, src, static_cast<size_t>(T) * sizeof(int32_t));
    // Consume only when reading the last row(s) of the head window so sequential row reads also hit
    if (row0 + T >= st.last_head_rows) st.last_head_logits = nullptr;
    g_head_argmax_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void w4_invalidate_head_argmax(int dev, const float* logits) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return;
    W4DevState& st = g_w4[dev];
    if (!st.last_head_logits || !logits) return;
    const float* beg = st.last_head_logits;
    const float* end = beg + static_cast<size_t>(st.last_head_rows) * static_cast<size_t>(st.last_head_v);
    if (logits >= beg && logits < end) {
        st.last_head_logits = nullptr;
    }
}

bool w4_is_packed_q5k(const void* ptr) noexcept {
    if (!ptr) return false;
    const auto* p = static_cast<const uint8_t*>(ptr);
    std::lock_guard<std::mutex> lk(g_packed_q5k_mu);
    for (const auto& r : g_packed_q5k) {
        if (p >= r.begin && p < r.end) return true;
    }
    return false;
}

bool w4_dequant_packed_q5k_rows(sycl::queue& q, int /*dev*/,
                                const void* raw, size_t /*ld*/, int k, int n,
                                uint16_t* dst, int ldd, bool bf16) {
    if (!raw || !dst || n <= 0 || k <= 0 || (k % 256) != 0) return false;
    const uint8_t* w = static_cast<const uint8_t*>(raw);
    const int nb = k / 256;
    const size_t pstride = static_cast<size_t>(nb) * 2816u;
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
    q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const size_t idx = id[0];
        const int row = static_cast<int>(idx / static_cast<size_t>(k));
        const int col = static_cast<int>(idx - static_cast<size_t>(row) * static_cast<size_t>(k));
        const int panel = row >> 4;
        const int r = row & 15;
        const int b = col >> 8;
        const int j = col & 255;
        const int s = j >> 5;
        const int l = j & 31;
        const uint8_t* tile = w + static_cast<size_t>(panel) * pstride + static_cast<size_t>(b) * 2816u;
        const uint16_t d16 = static_cast<uint16_t>(tile[2 * r]) | (static_cast<uint16_t>(tile[2 * r + 1]) << 8);
        const uint16_t dm16 = static_cast<uint16_t>(tile[32 + 2 * r]) | (static_cast<uint16_t>(tile[32 + 2 * r + 1]) << 8);
        const float d = static_cast<float>(sycl::bit_cast<sycl::half>(d16));
        const float dmin = static_cast<float>(sycl::bit_cast<sycl::half>(dm16));
        const uint8_t* A = tile + 64;
        const uint8_t* B = tile + 128;
        const uint8_t* C = tile + 192;
        unsigned sc = 0, mn = 0;
        if (s < 4) {
            sc = A[s * 16 + r] & 63u;
            mn = C[r * 4 + s] & 63u;
        } else {
            const int ii = s - 4;
            sc = B[ii * 16 + r] & 63u;
            mn = static_cast<unsigned>(A[r * 4 + ii] >> 6) |
                 (static_cast<unsigned>(B[r * 4 + ii] >> 6) << 2) |
                 (static_cast<unsigned>(C[r * 4 + ii] >> 6) << 4);
        }
        const uint8_t* t = tile + 256 + s * 320;
        const int qi = (l & 15) >> 2;
        const int at = qi * 64 + r * 4 + (l & 3);
        const unsigned qv = (l < 16)
            ? (t[at] & 31u)
            : (static_cast<unsigned>(t[at] >> 5) |
               ((static_cast<unsigned>(t[256 + r * 4 + (l & 3)] >> (2 * qi)) & 3u) << 3));
        const float val = d * static_cast<float>(sc) * static_cast<float>(qv) - dmin * static_cast<float>(mn);
        uint16_t out_bits = 0;
        if (bf16) {
            const uint32_t u = sycl::bit_cast<uint32_t>(val);
            out_bits = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        } else {
            out_bits = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(val));
        }
        dst[static_cast<size_t>(row) * static_cast<size_t>(ldd) + static_cast<size_t>(col)] = out_bits;
    });
    return true;
}

void w4_prepack_q5k_device(cudaStream_t s, const uint8_t* w, int N, int K) {
    if (!w4_master_on()) return;
    const bool want = w4_q5k_on() || (N >= 65536 && w4_head_on());
    if (!want || !w || N < 16 || (N % 16) != 0 || K < 256 || (K % 256) != 0) return;
    try {
        auto& q = sycl_rt::queue_from_stream(s);
        const int dev = sycl_rt::device_from_stream(s);
        W4DevState* st = nullptr;
        if (!ensure_w4(q, dev, st)) return;
        ensure_packed_q5k(q, st, w, N, K, true);
    } catch (...) {}
}

void w4_release_pack_scratch(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return;
    W4DevState& st = g_w4[dev];
    if (!st.ok || st.d_pack_tmp == nullptr) return;
    try {
        auto& q = sycl_rt::queue_of(dev);
        q.wait();
        sycl::free(st.d_pack_tmp, q);
        st.d_pack_tmp = nullptr;
        st.cap_pack_tmp = 0;
    } catch (...) {}
}

void w4_on_device_free(const void* ptr) noexcept {
    // Snapshot host-USM moep_gave_up into plain CPU atomic while SYCL/L0 runtime is still alive.
    uint32_t gu = 0;
    for (int d = 0; d < kMaxDevs; ++d) {
        if (g_w4[d].ok && g_w4[d].h_moep_gave_up != nullptr) gu += g_w4[d].h_moep_gave_up[0];
    }
    if (gu != 0u) g_moep_gave_up.store(gu, std::memory_order_relaxed);
    if (!ptr) return;
    const auto* p = static_cast<const uint8_t*>(ptr);
    std::lock_guard<std::mutex> lk(g_packed_q5k_mu);
    g_packed_q5k.erase(
        std::remove_if(g_packed_q5k.begin(), g_packed_q5k.end(),
                       [p](const PackedQ5KRange& r) { return p >= r.begin && p < r.end; }),
        g_packed_q5k.end());
}

}  // namespace strata::ds4::sycl_w4
