// =============================================================================
// ncsy_xe2_iqx.cpp - Multi-format SYCL ESIMD launchers for Wave-3 Xe2
// xe2_iq_fast_unpack_dpas (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS_A, IQ3_S_A),
// xe2_gated_deltanet (NemoChonk 32 GDP layers), xe2_norm3, and xe2_replay probe.
// Compiled with default GRF128 (/fp:precise on Win, -ffp-model=precise on Linux).
// =============================================================================
#include "ncsy_xe2.hpp"

#include "xe2/xe2_gdn_api.hpp"
#include "xe2/xe2_gemm2_api.hpp"
#include "xe2/xe2_iqx_api.hpp"
#include "xe2/xe2_norm3_api.hpp"
#include "xe2/xe2_raw_iq2.hpp"
#include "xe2/xe2_raw_iq3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

// -----------------------------------------------------------------------------
// Explicit Wave-3 template launcher instantiations for all 5 NemoChonk IQ codecs
// (single TU, zero format.hpp collisions, zero raw bloat, GRF128 -> 0 B spills).
// -----------------------------------------------------------------------------
namespace strata::xe2 {
namespace {

template <class F, int G> struct NcsyGemm2 {
    Gemm2Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm2_thread<F, G, false>(a, (int) it.get_group(0), (int) it.get_local_id(0), Slm{});
    }
};
template <class F, int G> struct NcsyGemm2Split {
    static constexpr bool kTogether = true;
    Gemm2Args a; Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm2_thread<F, G, true>(a, (int) it.get_group(0), (int) it.get_local_id(0), slm);
    }
};
template <class F> struct NcsyQuantize2 {
    ActArgs a; const int32_t* pick;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        act2_thread<F::A>(a, (int) it.get_global_id(0), pick);
    }
};
template <class F, int G> struct NcsyIqx {
    static constexpr bool kTogether = true;
    IqxArgs a; Local slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        iqx_thread<F, G>(a, (int) it.get_group(0), (int) it.get_local_id(0), slm);
    }
};
template <class F, int G> struct NcsyIqa {
    static constexpr bool kTogether = true;
    Gemm2Args a; Local slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        iqa_thread<F, G>(a, (int) it.get_group(0), (int) it.get_local_id(0), slm);
    }
};

template <class F, int G> sycl::event run_g2(sycl::queue& q, const Gemm2Args& a, const Deps& deps) {
    const size_t local = (size_t) a.rows * a.split, global = (size_t) gemm2_groups<G>(a) * local;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        if (a.split == 1) h.parallel_for(sycl::nd_range<1>(global, local), NcsyGemm2<F, G>{a});
        else h.parallel_for(sycl::nd_range<1>(global, local), NcsyGemm2Split<F, G>{a, Slm::of(h, gemm2_slm<G>(a))});
    });
}
template <class F, int G> sycl::event run_iqx_k(sycl::queue& q, const IqxArgs& a, const Deps& deps) {
    const size_t local = (size_t) iqx_threads(a), global = (size_t) iqx_groups<8 * G>(a) * local;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(global, local), NcsyIqx<F, G>{a, Local::of(h, iqx_slm<F>(8 * G, a.share, a.rows, a.split))});
    });
}
template <class F, int G> sycl::event run_iqa_k(sycl::queue& q, const Gemm2Args& a, const Deps& deps) {
    const size_t local = (size_t) (a.rows * a.split), global = (size_t) gemm2_groups<G>(a) * local;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(global, local), NcsyIqa<F, G>{a, Local::of(h, iqa_slm<F>(8 * G, a.rows, a.split))});
    });
}

}  // namespace

template <class F> sycl::event gemm2(sycl::queue& q, int tokens, const Gemm2Args& a, const Deps& deps) {
    if (a.M < 1 || a.N < 1 || a.K < F::BW || a.K % F::BW) throw std::invalid_argument("xe2 gemm2: invalid M/N/K");
    if (a.split < 1 || a.rows < 1 || a.split * a.rows > 64 || a.split > pad_to(a.K, 256) / 256) throw std::invalid_argument("xe2 gemm2: invalid split/rows");
    switch (tokens) {
        case 8:  return run_g2<F, 1>(q, a, deps);
        case 16: return run_g2<F, 2>(q, a, deps);
        case 32: return run_g2<F, 4>(q, a, deps);
        default: throw std::invalid_argument("xe2 gemm2: tokens must be 8, 16 or 32");
    }
}

template <class F> sycl::event quantize2(sycl::queue& q, const ActArgs& a, const int32_t* pick, const Deps& deps) {
    if (a.M < 1 || a.K < 32 || a.K % 32) throw std::invalid_argument("xe2 quantize2: invalid M/K");
    const size_t t = (size_t) act2_threads(a.M, a.K);
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(t, 4), NcsyQuantize2<F>{a, pick});
    });
}

template <class F> sycl::event iqx(sycl::queue& q, int tokens, const IqxArgs& a, const Deps& deps) {
    if (a.M < 1 || a.N < 1 || a.K < 256 || a.K % 256) throw std::invalid_argument("xe2 iqx: invalid M/N/K");
    if (a.share < 1 || a.rows < 1 || a.split < 1 || a.share > 64 || a.rows > 64 || a.split > a.K / 256 || iqx_threads(a) > 64)
        throw std::invalid_argument("xe2 iqx: invalid share/rows/split");
    if (iqx_slm<F>(tokens, a.share, a.rows, a.split) > 128 * 1024) throw std::invalid_argument("xe2 iqx: slm > 128 KB");
    if (!a.table) throw std::invalid_argument("xe2 iqx: missing codebook");
    switch (tokens) {
        case 8:  return run_iqx_k<F, 1>(q, a, deps);
        case 16: return run_iqx_k<F, 2>(q, a, deps);
        case 24: if constexpr (Cut<F>::PLANES == 2) return run_iqx_k<F, 3>(q, a, deps); break;
        case 32: if constexpr (Cut<F>::PLANES == 1) return run_iqx_k<F, 4>(q, a, deps); break;
    }
    throw std::invalid_argument("xe2 iqx: invalid tokens");
}

template <class F> sycl::event iqa(sycl::queue& q, int tokens, const Gemm2Args& a, const Deps& deps) {
    if constexpr (!IsPlaced<F>::value) throw std::invalid_argument("xe2 iqa: requires placed tiles");
    else {
        if (a.M < 1 || a.N < 1 || a.K < 256 || a.K % 256) throw std::invalid_argument("xe2 iqa: invalid M/N/K");
        if (a.rows < 1 || a.split < 1 || a.rows > 64 || a.split > a.K / 256 || a.rows * a.split > 64)
            throw std::invalid_argument("xe2 iqa: invalid rows/split");
        if (iqa_slm<F>(tokens, a.rows, a.split) > 128 * 1024) throw std::invalid_argument("xe2 iqa: slm > 128 KB");
        if (!a.table) throw std::invalid_argument("xe2 iqa: missing codebook");
        switch (tokens) {
            case 8:  return run_iqa_k<F, 1>(q, a, deps);
            case 16: return run_iqa_k<F, 2>(q, a, deps);
            case 32: return run_iqa_k<F, 4>(q, a, deps);
        }
        throw std::invalid_argument("xe2 iqa: tokens must be 8, 16 or 32");
    }
}

// Explicit instantiations for the 5 NemoChonk GSQ-RCO IQ tile formats
template sycl::event quantize2<IQ3_S>(sycl::queue&, const ActArgs&, const int32_t*, const Deps&);
template sycl::event gemm2<IQ2_XXS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<IQ2_XS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<IQ2_S>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event iqx<IQ2_XXS>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqx<IQ2_XS>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqx<IQ2_S>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqa<IQ3_XXS_A>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event iqa<IQ3_S_A>(sycl::queue&, int, const Gemm2Args&, const Deps&);

}  // namespace strata::xe2

// -----------------------------------------------------------------------------
// ncsy::Xe2State implementation
// -----------------------------------------------------------------------------
namespace ncsy {

namespace x2 = strata::xe2;

static constexpr x2::GdnShape kNcsyGdnShape = x2::gdn_fused(24, 24, 64, 3);  // C=16896, Hk=24, Hv=24, Dv=64, nh=3

static int xe2_idx(int xe2_code) {
    return xe2_code - C_XE2_IQ2_XXS;  // 0..4
}

static bool env_on(const char* name, bool def_val = false) {
    const char* s = std::getenv(name);
    if (!s) return def_val;
    return std::atoi(s) != 0;
}

template <class F>
static void pack_parallel(const uint8_t* gguf, uint8_t* out, int N, int K, const uint8_t* table, int nthreads) {
    const size_t total = x2::packed_bytes<F>(N, K);
    std::memset(out, 0, total);
    const int n_panels = (N + 15) / 16;
    const size_t row_b = (size_t) (K / F::BW) * (size_t) F::BB;
    const size_t pstride = x2::panel_stride<F>(K);
    const int nt = std::max(1, std::min(nthreads, n_panels));
    if (nt == 1) {
        x2::pack_weights<F>(gguf, out, N, K, table);
        return;
    }
    std::vector<std::thread> th;
    th.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        const int p0 = (n_panels * t) / nt;
        const int p1 = (n_panels * (t + 1)) / nt;
        if (p0 >= p1) continue;
        th.emplace_back([=]() {
            const int r0 = p0 * 16;
            const int r1 = std::min(N, p1 * 16);
            x2::pack_weights<F>(gguf + (size_t) r0 * row_b, out + (size_t) p0 * pstride, r1 - r0, K, table);
        });
    }
    for (auto& t : th) t.join();
}

void Xe2State::init(sycl::queue& q, int max_chunk, bool is_gguf) {
    if (initialized) return;
    initialized = true;
    xe_cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8);

    // Strictly A/B-gated until real devcloud2 B70 silicon ledger + A/B sign-off!
    iqx_on    = is_gguf && env_on("NCSY_XE2_IQX", false);
    gdn_on    = env_on("NCSY_XE2_GDN", false);
    router_on = env_on("NCSY_XE2_ROUTER", false);
    norm3_on  = iqx_on && env_on("NCSY_XE2_NORM3", false);

    if (iqx_on) {
        const IqHostTables& ht = iq_host_tables();
        h_tbl[0].resize(x2::IQ2_XXS::TABLE);   x2::IQ2_XXS::make_table(h_tbl[0].data(), ht.iq2xxs_grid);
        h_tbl[1].resize(x2::IQ2_XS::TABLE);    x2::IQ2_XS::make_table(h_tbl[1].data(), ht.iq2xs_grid);
        h_tbl[2].resize(x2::IQ2_S::TABLE);     x2::IQ2_S::make_table(h_tbl[2].data(), ht.iq2s_grid);
        h_tbl[3].resize(x2::IQ3_XXS_A::TABLE); x2::IQ3_XXS_A::make_table(h_tbl[3].data(), ht.iq3xxs_grid);
        h_tbl[4].resize(x2::IQ3_S_A::TABLE);   x2::IQ3_S_A::make_table(h_tbl[4].data(), ht.iq3s_grid);
        for (int i = 0; i < 5; ++i) {
            d_tbl[i] = sycl::aligned_alloc_device<uint8_t>(64, h_tbl[i].size(), q);
            if (!d_tbl[i]) throw std::bad_alloc();
            q.memcpy(d_tbl[i], h_tbl[i].data(), h_tbl[i].size());
        }
        ensure_act_q8k(q, std::max(max_chunk, 32), 12288);
    }

    if (router_on) {
        d_router_state = sycl::aligned_alloc_device<uint32_t>(64, 16, q);
        if (!d_router_state) throw std::bad_alloc();
        q.memset(d_router_state, 0, 64);
    }

    q.wait();

    if (iqx_on || gdn_on || router_on || norm3_on) {
        std::fprintf(stderr, "[ncsy-xe2] Wave-3 Xe2 (%d Xe-cores): iqx=%d gdn=%d router=%d norm3=%d (graph=sycl_command_graph)\n",
                     xe_cores, (int) iqx_on, (int) gdn_on, (int) router_on, (int) norm3_on);
    }
}

void Xe2State::free_all(sycl::queue& q) {
    for (int i = 0; i < 5; ++i) { if (d_tbl[i]) { sycl::free(d_tbl[i], q); d_tbl[i] = nullptr; } }
    if (d_act_q8k) { sycl::free(d_act_q8k, q); d_act_q8k = nullptr; act_q8k_bytes = 0; }
    if (d_router_state) { sycl::free(d_router_state, q); d_router_state = nullptr; }
    if (d_gdn_work) { sycl::free(d_gdn_work, q); d_gdn_work = nullptr; }
    for (auto*& p : d_gdn_state) { if (p) { sycl::free(p, q); p = nullptr; } }
    for (auto*& p : d_gdn_taps)  { if (p) { sycl::free(p, q); p = nullptr; } }
    for (auto*& p : d_gdn_gain)  { if (p) { sycl::free(p, q); p = nullptr; } }
    d_gdn_state.clear();
    d_gdn_taps.clear();
    d_gdn_gain.clear();
    gdn_cur.clear();
}

size_t Xe2State::iq_packed_bytes(int xe2_code, int N, int K) {
    switch (xe2_code) {
        case C_XE2_IQ2_XXS:   return x2::packed_bytes<x2::IQ2_XXS>(N, K);
        case C_XE2_IQ2_XS:    return x2::packed_bytes<x2::IQ2_XS>(N, K);
        case C_XE2_IQ2_S:     return x2::packed_bytes<x2::IQ2_S>(N, K);
        case C_XE2_IQ3_XXS_A: return x2::packed_bytes<x2::IQ3_XXS_A>(N, K);
        case C_XE2_IQ3_S_A:   return x2::packed_bytes<x2::IQ3_S_A>(N, K);
        default:              return 0;
    }
}

void Xe2State::iq_pack_weights(int xe2_code, const uint8_t* gguf_src, uint8_t* dst, int N, int K, int nthreads) const {
    const int idx = xe2_idx(xe2_code);
    if (idx < 0 || idx >= 5 || h_tbl[idx].empty()) throw std::runtime_error("ncsy-xe2: codebook not initialized");
    const uint8_t* tbl = h_tbl[idx].data();
    switch (xe2_code) {
        case C_XE2_IQ2_XXS:   pack_parallel<x2::IQ2_XXS>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ2_XS:    pack_parallel<x2::IQ2_XS>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ2_S:     pack_parallel<x2::IQ2_S>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ3_XXS_A: pack_parallel<x2::IQ3_XXS_A>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ3_S_A:   pack_parallel<x2::IQ3_S_A>(gguf_src, dst, N, K, tbl, nthreads); break;
        default: throw std::invalid_argument("ncsy-xe2: unsupported xe2_code");
    }
}

size_t Xe2State::q8k_act_bytes(int M, int K) {
    return x2::act2_bytes(x2::Act::Q8_K, M, K);
}

void Xe2State::ensure_act_q8k(sycl::queue& q, int M, int K) {
    const size_t need = x2::act2_bytes(x2::Act::Q8_K, M, K);
    if (need <= act_q8k_bytes && d_act_q8k) return;
    if (d_act_q8k) { q.wait(); sycl::free(d_act_q8k, q); }
    d_act_q8k = sycl::aligned_alloc_device<uint8_t>(64, need, q);
    if (!d_act_q8k) throw std::bad_alloc();
    act_q8k_bytes = need;
}

void Xe2State::quantize_q8k(sycl::queue& q, const float* X, int M, int K) {
    ensure_act_q8k(q, M, K);
    x2::quantize2<x2::IQ3_S>(q, {X, d_act_q8k, M, K});
}

void Xe2State::norm3_rms_q8k(sycl::queue& q, float* x, const float* weight, float* v_out, int M, int K, float eps) {
    ensure_act_q8k(q, M, K);
    x2::Norm3Args a{};
    a.x = x;
    a.weight = weight;
    a.v = v_out;
    a.act = d_act_q8k;
    a.M = M;
    a.K = K;
    a.streams = 1;
    a.tok_step = 1;
    a.eps = eps;
    x2::norm3<x2::Act::Q8_K>(q, x2::Out3::Batch, a);
}

template <class Tiles>
static bool run_iq_cached(Xe2State& st, sycl::queue& q, int xe2_code, const uint8_t* w_tiles,
                          float* y, int M, int N, int K, const uint8_t* tbl) {
    // Force split=1 for M <= 8 so T=1 plain decode and T=2..8 DMTP-5 verify produce identical bits!
    const bool lock_bits = (M <= 8);
    const uint64_t key = ((uint64_t) (xe2_code & 0xFF) << 56) |
                         ((uint64_t) (lock_bits ? 1 : 0) << 55) |
                         ((uint64_t) (M & 0x3FFF) << 40) |
                         ((uint64_t) (N & 0xFFFFF) << 20) |
                         (uint64_t) (K & 0xFFFFF);
    auto it = st.plan_cache.find(key);
    x2::IqPlan p{};
    if (it != st.plan_cache.end()) {
        p = {static_cast<x2::IqPlan::Kernel>(it->second.kernel), it->second.tokens, it->second.share, it->second.rows, it->second.split};
    } else {
        // Real-silicon B70 Wave-3 ledger gate: on packed IQ2_XS / IQ2_S, iqx wins at M=128..256 (+6..29%)
        // while gemm2 wins at M<=64 and M>=512 (+3..10%); keep gemm2 outside [128, 256] for packed IQ2_XS/IQ2_S.
        if constexpr (std::is_same_v<Tiles, x2::IQ2_XS> || std::is_same_v<Tiles, x2::IQ2_S>) {
            if (M >= 128 && M <= 256) {
                p = x2::plan_iq<Tiles>(M, N, K, st.xe_cores);
            } else {
                const x2::Plan2 p2 = x2::plan_gemm2<Tiles>(M, N, K, st.xe_cores);
                p = {x2::IqPlan::Gemm2, p2.tokens, 1, p2.rows, p2.split};
            }
        } else {
            p = x2::plan_iq<Tiles>(M, N, K, st.xe_cores);
        }
        if (lock_bits) p.split = 1;
        st.plan_cache.emplace(key, Xe2State::PlanEntry{static_cast<int>(p.kernel), p.tokens, p.share, p.rows, p.split});
    }
    x2::iq_gemm<Tiles>(q, p, {w_tiles, st.d_act_q8k, y, M, N, K, tbl});
    return true;
}

bool Xe2State::iq_gemm_prequant(sycl::queue& q, int xe2_code, const uint8_t* w_tiles, float* y, int M, int N, int K) {
    const int idx = xe2_idx(xe2_code);
    if (idx < 0 || idx >= 5 || !d_tbl[idx] || !d_act_q8k) return false;
    switch (xe2_code) {
        case C_XE2_IQ2_XXS:   return run_iq_cached<x2::IQ2_XXS>(*this, q, xe2_code, w_tiles, y, M, N, K, d_tbl[0]);
        case C_XE2_IQ2_XS:    return run_iq_cached<x2::IQ2_XS>(*this, q, xe2_code, w_tiles, y, M, N, K, d_tbl[1]);
        case C_XE2_IQ2_S:     return run_iq_cached<x2::IQ2_S>(*this, q, xe2_code, w_tiles, y, M, N, K, d_tbl[2]);
        case C_XE2_IQ3_XXS_A: return run_iq_cached<x2::IQ3_XXS_A>(*this, q, xe2_code, w_tiles, y, M, N, K, d_tbl[3]);
        case C_XE2_IQ3_S_A:   return run_iq_cached<x2::IQ3_S_A>(*this, q, xe2_code, w_tiles, y, M, N, K, d_tbl[4]);
        default:              return false;
    }
}

bool Xe2State::iq_gemm(sycl::queue& q, int xe2_code, const uint8_t* w_tiles, const float* X, float* y, int M, int N, int K) {
    quantize_q8k(q, X, M, K);
    return iq_gemm_prequant(q, xe2_code, w_tiles, y, M, N, K);
}

// -----------------------------------------------------------------------------
// Wave-3 Gated DeltaProduct (32 GDP layers, gdn_fused(24, 24, 64, 3))
// -----------------------------------------------------------------------------
void Xe2State::init_gdn(sycl::queue& q, int n_gdp, int max_chunk) {
    if (!gdn_on || n_gdp <= 0) return;
    gdn_state_nbytes = x2::gdn_state_bytes(kNcsyGdnShape);
    const int pass_toks = std::max(32, std::min(max_chunk, 512));
    gdn_work_nbytes = x2::gdn_work_bytes(kNcsyGdnShape, pass_toks);
    d_gdn_work = sycl::aligned_alloc_device<uint8_t>(64, gdn_work_nbytes, q);
    if (!d_gdn_work) throw std::bad_alloc();
    d_gdn_state.resize((size_t) n_gdp, nullptr);
    d_gdn_taps.resize((size_t) n_gdp, nullptr);
    d_gdn_gain.resize((size_t) n_gdp, nullptr);
    gdn_cur.assign((size_t) n_gdp, Xe2GdnCursor{0, 0});
    for (int i = 0; i < n_gdp; ++i) {
        d_gdn_state[i] = sycl::aligned_alloc_device<uint8_t>(64, gdn_state_nbytes, q);
        d_gdn_taps[i]  = sycl::aligned_alloc_device<float>(64, 4u * 16896u, q);
        d_gdn_gain[i]  = sycl::aligned_alloc_device<float>(64, 24u, q);
        if (!d_gdn_state[i] || !d_gdn_taps[i] || !d_gdn_gain[i]) throw std::bad_alloc();
    }
    gdn_reset_all(q);
    q.wait();
    std::fprintf(stderr, "[ncsy-xe2] GDN Wave-3 allocated: %d layers x %.2f MiB state + %.2f MiB shared work\n",
                 n_gdp, gdn_state_nbytes / 1048576.0, gdn_work_nbytes / 1048576.0);
}

void Xe2State::upload_gdn_layer(sycl::queue& q, int gi, const uint8_t* w_conv_host, bool conv_is_f32, const float* a_log_host) {
    if (!gdn_on || gi < 0 || gi >= (int) d_gdn_taps.size()) return;
    constexpr int C = 16896;
    std::vector<float> conv_f32((size_t) C * 4);
    if (conv_is_f32) {
        std::memcpy(conv_f32.data(), w_conv_host, (size_t) C * 4 * sizeof(float));
    } else {
        const uint16_t* bf = reinterpret_cast<const uint16_t*>(w_conv_host);
        for (size_t i = 0; i < (size_t) C * 4; ++i) {
            const uint32_t u = (uint32_t) bf[i] << 16;
            float f;
            std::memcpy(&f, &u, 4);
            conv_f32[i] = f;
        }
    }
    const std::vector<float> taps = x2::gdn_taps(conv_f32.data(), C);
    q.memcpy(d_gdn_taps[gi], taps.data(), taps.size() * sizeof(float));

    float gain[24];
    for (int h = 0; h < 24; ++h) gain[h] = std::exp(a_log_host[h]);
    q.memcpy(d_gdn_gain[gi], gain, sizeof(gain));
    q.wait();
}

void Xe2State::gdn_reset_all(sycl::queue& q) {
    if (!gdn_on) return;
    for (size_t i = 0; i < d_gdn_state.size(); ++i) {
        x2::GdnCursor c{};
        x2::gdn_reset(q, kNcsyGdnShape, d_gdn_state[i], c);
        gdn_cur[i] = {c.pos, c.base};
    }
}

void Xe2State::gdn_run(sycl::queue& q, int gi, const float* proj, const float* dt_bias_dev, float* gout, int Tn) {
    x2::GdnArgs g{};
    g.s = kNcsyGdnShape;
    g.M = Tn;
    g.x = proj;
    g.x_tok = 18528;
    g.w = d_gdn_taps[gi];
    g.silu = true;
    g.unit = true;
    g.eps_unit = 1e-6f;
    g.q_scale = 0.08838834764831845f;  // 1 / sqrt(128)
    g.k_scale = 1.0f;
    g.a = proj + 18432;
    g.a_tok = 18528;
    g.a_head = 1;
    g.gain = d_gdn_gain[gi];
    g.bias = dt_bias_dev;
    g.b = proj + 18456;
    g.b_tok = 18528;
    g.b_head = 3;
    g.b_sub = 1;
    g.beta_scale = 1.0f;
    // CRITICAL NemoChonk math invariant: NemoChonk gates BEFORE RMSNorm (gdp_post: RMSNorm(out * silu(z), 1e-5f) * o_norm),
    // whereas xe2_gdn gates AFTER RMSNorm. Keeping z=nullptr & weight=nullptr outputs exact raw S'q to gout for gdp_post!
    g.z = nullptr;
    g.weight = nullptr;
    g.out = gout;
    g.state = d_gdn_state[gi];
    g.work = d_gdn_work;
    g.work_bytes = gdn_work_nbytes;

    x2::GdnCursor cur{gdn_cur[gi].pos, gdn_cur[gi].base};
    if (Tn > 16) {
        x2::gdn_prefill(q, g, cur);
    } else {
        // Staggered write-back cadence (6 + gi % 5) spreads S stores across steps while supporting up to 15-token rewind!
        x2::gdn_step(q, g, cur, {}, 6 + (gi % 5));
    }
    gdn_cur[gi] = {cur.pos, cur.base};
}

void Xe2State::gdn_rewind_all(int drop_n) {
    if (!gdn_on || drop_n <= 0) return;
    for (size_t i = 0; i < gdn_cur.size(); ++i) {
        x2::GdnCursor cur{gdn_cur[i].pos, gdn_cur[i].base};
        x2::gdn_rewind(cur, drop_n);
        gdn_cur[i] = {cur.pos, cur.base};
    }
}

}  // namespace ncsy
