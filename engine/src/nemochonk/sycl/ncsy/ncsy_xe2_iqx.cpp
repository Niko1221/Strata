// =============================================================================
// ncsy_xe2_iqx.cpp - Multi-format SYCL ESIMD launchers for Wave-3 Xe2
// xe2_iq_fast_unpack_dpas (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS_A, IQ3_S_A),
// xe2_splitk_narrow_gemv (gemm2_jobs across IQ2_*, IQ3_*, IQ4_XS, Q4_K, Q8_0),
// and xe2_norm3.
// Compiled with default GRF128 (/fp:precise on Win, -ffp-model=precise on Linux).
// =============================================================================
#include "ncsy_xe2.hpp"

#include "xe2/xe2_gemm2_api.hpp"
#include "xe2/xe2_iq4.hpp"
#include "xe2/xe2_iqx_api.hpp"
#include "xe2/xe2_norm3_api.hpp"
#include "xe2/xe2_q4_k.hpp"
#include "xe2/xe2_q8_0.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

// -----------------------------------------------------------------------------
// Explicit Wave-3 template launcher instantiations (single TU, GRF128 -> 0 B spills).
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
template <class F, int G> struct NcsyGemm2List {
    static constexpr bool kTogether = true;
    Gemm2Jobs l; Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm2_job_thread<F, G>(l, (int) it.get_group(0), (int) it.get_local_id(0), slm);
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
template <class F, int G> sycl::event run_g2_list(sycl::queue& q, int width, const Gemm2Jobs& l, int groups, const Deps& deps) {
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>((size_t) groups * width, (size_t) width),
                       NcsyGemm2List<F, G>{l, Slm::of(h, width * G * 512)});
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

template <class F> sycl::event gemm2_jobs(sycl::queue& q, JobPlan2 p, const Gemm2Jobs& l, int groups, const Deps& deps) {
    if (groups < 1 || p.width < 1 || p.width > 64) throw std::invalid_argument("xe2 gemm2_jobs: invalid groups/width");
    switch (p.tokens) {
        case 8:  return run_g2_list<F, 1>(q, p.width, l, groups, deps);
        case 16: return run_g2_list<F, 2>(q, p.width, l, groups, deps);
        case 32: return run_g2_list<F, 4>(q, p.width, l, groups, deps);
        default: throw std::invalid_argument("xe2 gemm2_jobs: tokens must be 8, 16 or 32");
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

// Explicit instantiations for NemoChonk GSQ-RCO IQ + K/Q8 narrow projection formats (all verified 0 B spills on bmg-g31)
template sycl::event quantize2<IQ3_S>(sycl::queue&, const ActArgs&, const int32_t*, const Deps&);
template sycl::event quantize2<Q8_0>(sycl::queue&, const ActArgs&, const int32_t*, const Deps&);

template sycl::event gemm2<IQ2_XXS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<IQ2_XS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<IQ2_S>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<IQ3_XXS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<IQ3_S>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<IQ4_XS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<Q4_K>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<Q8_0>(sycl::queue&, int, const Gemm2Args&, const Deps&);

template sycl::event gemm2_jobs<IQ2_XXS>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<IQ2_XS>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<IQ2_S>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<IQ3_XXS>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<IQ3_S>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<IQ4_XS>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<Q4_K>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<Q8_0>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);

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

static int xe2_tbl_idx(int xe2_code) {
    switch (xe2_code) {
        case C_XE2_IQ2_XXS:   return 0;
        case C_XE2_IQ2_XS:    return 1;
        case C_XE2_IQ2_S:     return 2;
        case C_XE2_IQ3_XXS_A:
        case C_XE2_IQ3_XXS:   return 3;
        case C_XE2_IQ3_S_A:
        case C_XE2_IQ3_S:     return 4;
        case C_XE2_IQ4_XS:    return 5;
        default:              return -1;  // Q4_K, Q8_0 have no codebook table
    }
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
    const int nb = K / F::BW;
    const size_t pstride = x2::panel_stride<F>(K);
    const int nt = std::max(1, std::min(nthreads, n_panels));
    auto work = [=](int p0, int p1) {
        const int r0 = p0 * 16;
        const int r1 = std::min(N, p1 * 16);
        for (int r = r0; r < r1; ++r) {
            for (int b = 0; b < nb; ++b) {
                const uint8_t* from = gguf + ((size_t) r * nb + b) * F::BB;
                uint8_t* to = out + (size_t) (r / 16) * pstride + (size_t) (b * F::BW / F::TW) * F::TB;
                if constexpr (F::TABLE > 0) F::pack(from, to, r % 16, b * F::BW % F::TW / 32, table);
                else F::pack(from, to, r % 16, b * F::BW % F::TW / 32);
            }
        }
    };
    if (nt <= 1) {
        work(0, n_panels);
        return;
    }
    std::vector<std::thread> th;
    th.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        const int p0 = (n_panels * t) / nt;
        const int p1 = (n_panels * (t + 1)) / nt;
        if (p0 < p1) th.emplace_back(work, p0, p1);
    }
    for (auto& t : th) t.join();
}

void Xe2State::init(sycl::queue& q, int max_chunk, bool is_gguf, bool force_jobs) {
    if (initialized) return;
    initialized = true;
    xe_cores = std::max(1, (int) q.get_device().get_info<sycl::info::device::max_compute_units>() / 8);

    // Real-silicon Arc Pro B70 A/B defaults (2.75.gguf, 32 GB B70 / 31.5 GB RAM):
    //   NCSY_XE2_ROUTER=1     : PROMOTED DEFAULT-ON (+3.0% short dec 87.10->89.70, +1.9% 2K dec, +1.8% 4K dec, +0.6% DMTP-5, 64/64 exact, 0 B spills)
    //   NCSY_XE2_GEMM2_JOBS=0 : KEPT OFF (regressed all metrics vs Wave-2 R4_SOA16: -1.2% dec, -2.8% DMTP-5, -1.9% 2K PP, -1.5% 4K PP)
    //   NCSY_XE2_IQX=0        : KEPT OFF (even with M=1 K-split fix: -0.6% dec, -1.8% DMTP-5, -0.1% 2K/4K PP vs R4_SOA16)
    //   NCSY_XE2_NORM3=0      : KEPT OFF (coupled to iqx_on; IQX+NORM3 regressed -3.3% DMTP-5 84.04->81.27)
    iqx_on        = is_gguf && env_on("NCSY_XE2_IQX", false);
    gemm2_jobs_on = force_jobs || (is_gguf && env_on("NCSY_XE2_GEMM2_JOBS", false));
    router_on     = env_on("NCSY_XE2_ROUTER", true);
    norm3_on      = iqx_on && env_on("NCSY_XE2_NORM3", false);

    if (iqx_on || gemm2_jobs_on) {
        const IqHostTables& ht = iq_host_tables();
        h_tbl[0].resize(x2::IQ2_XXS::TABLE);   x2::IQ2_XXS::make_table(h_tbl[0].data(), ht.iq2xxs_grid);
        h_tbl[1].resize(x2::IQ2_XS::TABLE);    x2::IQ2_XS::make_table(h_tbl[1].data(), ht.iq2xs_grid);
        h_tbl[2].resize(x2::IQ2_S::TABLE);     x2::IQ2_S::make_table(h_tbl[2].data(), ht.iq2s_grid);
        h_tbl[3].resize(x2::IQ3_XXS::TABLE);   x2::IQ3_XXS::make_table(h_tbl[3].data(), ht.iq3xxs_grid);
        h_tbl[4].resize(x2::IQ3_S::TABLE);     x2::IQ3_S::make_table(h_tbl[4].data(), ht.iq3s_grid);
        int8_t iq4_cb[16];
        for (int i = 0; i < 16; ++i) iq4_cb[i] = static_cast<int8_t>(iq4nl_val(i));
        h_tbl[5].resize(x2::IQ4_XS::TABLE);    x2::IQ4_XS::make_table(h_tbl[5].data(), iq4_cb);
        for (int i = 0; i < 6; ++i) {
            d_tbl[i] = sycl::aligned_alloc_device<uint8_t>(64, h_tbl[i].size(), q);
            if (!d_tbl[i]) throw std::bad_alloc();
            q.memcpy(d_tbl[i], h_tbl[i].data(), h_tbl[i].size());
        }
        ensure_act_q8k(q, std::max(max_chunk, 32), iqx_on ? 12288 : 4096);
        if (gemm2_jobs_on) {
            ensure_act_q80(q, std::max(max_chunk, 32), 4096);
        }
    }

    if (router_on) {
        d_router_state = sycl::aligned_alloc_device<uint32_t>(64, 16, q);
        if (!d_router_state) throw std::bad_alloc();
        q.memset(d_router_state, 0, 64);
    }

    q.wait();

    std::fprintf(stderr, "NCSY_SYCL_ACTIVE_FEATURES xe_cores=%d iqx=%d gemm2_jobs=%d router=%d norm3=%d graph=sycl_command_graph\n",
                 xe_cores, (int) iqx_on, (int) gemm2_jobs_on, (int) router_on, (int) norm3_on);
    if (iqx_on || gemm2_jobs_on || router_on || norm3_on) {
        std::fprintf(stderr, "[ncsy-xe2] Wave-3 Xe2 (%d Xe-cores): iqx=%d gemm2_jobs=%d router=%d norm3=%d (graph=sycl_command_graph)\n",
                     xe_cores, (int) iqx_on, (int) gemm2_jobs_on, (int) router_on, (int) norm3_on);
    }
}

void Xe2State::print_dispatch_stats() const {
    if (!initialized) return;
    std::fprintf(stderr, "NCSY_SYCL_W3_DISPATCH_STATS iqx=%llu gemm2_jobs=%llu router=%llu norm3=%llu\n",
                 (unsigned long long) hits_iqx,
                 (unsigned long long) hits_gemm2_jobs,
                 (unsigned long long) hits_router,
                 (unsigned long long) hits_norm3);
}

void Xe2State::free_all(sycl::queue& q) {
    print_dispatch_stats();
    for (int i = 0; i < 6; ++i) { if (d_tbl[i]) { sycl::free(d_tbl[i], q); d_tbl[i] = nullptr; } }
    if (d_act_q8k) { sycl::free(d_act_q8k, q); d_act_q8k = nullptr; act_q8k_bytes = 0; }
    if (d_act_q80) { sycl::free(d_act_q80, q); d_act_q80 = nullptr; act_q80_bytes = 0; }
    if (d_router_state) { sycl::free(d_router_state, q); d_router_state = nullptr; }
    for (auto& kv : job_cache) {
        if (kv.second.d_jobs) sycl::free(kv.second.d_jobs, q);
        if (kv.second.d_place) sycl::free(kv.second.d_place, q);
    }
    job_cache.clear();
    plan_cache.clear();
}

size_t Xe2State::iq_packed_bytes(int xe2_code, int N, int K) {
    switch (xe2_code) {
        case C_XE2_IQ2_XXS:   return x2::packed_bytes<x2::IQ2_XXS>(N, K);
        case C_XE2_IQ2_XS:    return x2::packed_bytes<x2::IQ2_XS>(N, K);
        case C_XE2_IQ2_S:     return x2::packed_bytes<x2::IQ2_S>(N, K);
        case C_XE2_IQ3_XXS_A: return x2::packed_bytes<x2::IQ3_XXS_A>(N, K);
        case C_XE2_IQ3_S_A:   return x2::packed_bytes<x2::IQ3_S_A>(N, K);
        case C_XE2_IQ3_XXS:   return x2::packed_bytes<x2::IQ3_XXS>(N, K);
        case C_XE2_IQ3_S:     return x2::packed_bytes<x2::IQ3_S>(N, K);
        case C_XE2_IQ4_XS:    return x2::packed_bytes<x2::IQ4_XS>(N, K);
        case C_XE2_Q4_K:      return x2::packed_bytes<x2::Q4_K>(N, K);
        case C_XE2_Q8_0:      return x2::packed_bytes<x2::Q8_0>(N, K);
        default:              return 0;
    }
}

void Xe2State::iq_pack_weights(int xe2_code, const uint8_t* gguf_src, uint8_t* dst, int N, int K, int nthreads) const {
    const int idx = xe2_tbl_idx(xe2_code);
    const uint8_t* tbl = nullptr;
    if (idx >= 0) {
        if (h_tbl[idx].empty()) throw std::runtime_error("ncsy-xe2: codebook not initialized");
        tbl = h_tbl[idx].data();
    }
    switch (xe2_code) {
        case C_XE2_IQ2_XXS:   pack_parallel<x2::IQ2_XXS>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ2_XS:    pack_parallel<x2::IQ2_XS>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ2_S:     pack_parallel<x2::IQ2_S>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ3_XXS_A: pack_parallel<x2::IQ3_XXS_A>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ3_S_A:   pack_parallel<x2::IQ3_S_A>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ3_XXS:   pack_parallel<x2::IQ3_XXS>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ3_S:     pack_parallel<x2::IQ3_S>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_IQ4_XS:    pack_parallel<x2::IQ4_XS>(gguf_src, dst, N, K, tbl, nthreads); break;
        case C_XE2_Q4_K:      pack_parallel<x2::Q4_K>(gguf_src, dst, N, K, nullptr, nthreads); break;
        case C_XE2_Q8_0:      pack_parallel<x2::Q8_0>(gguf_src, dst, N, K, nullptr, nthreads); break;
        default: throw std::invalid_argument("ncsy-xe2: unsupported xe2_code");
    }
}

void Xe2State::ensure_act_q8k(sycl::queue& q, int M, int K) {
    const size_t need = x2::act2_bytes(x2::Act::Q8_K, M, K);
    if (need <= act_q8k_bytes && d_act_q8k) return;
    if (d_act_q8k) { q.wait(); sycl::free(d_act_q8k, q); }
    d_act_q8k = sycl::aligned_alloc_device<uint8_t>(64, need, q);
    if (!d_act_q8k) throw std::bad_alloc();
    act_q8k_bytes = need;
}

void Xe2State::ensure_act_q80(sycl::queue& q, int M, int K) {
    const size_t need = x2::act2_bytes(x2::Act::Q8_0, M, K);
    if (need <= act_q80_bytes && d_act_q80) return;
    if (d_act_q80) { q.wait(); sycl::free(d_act_q80, q); }
    d_act_q80 = sycl::aligned_alloc_device<uint8_t>(64, need, q);
    if (!d_act_q80) throw std::bad_alloc();
    act_q80_bytes = need;
}

void Xe2State::quantize_q8k(sycl::queue& q, const float* X, int M, int K) {
    ensure_act_q8k(q, M, K);
    x2::quantize2<x2::IQ3_S>(q, {X, d_act_q8k, M, K});
}

void Xe2State::quantize_q80(sycl::queue& q, const float* X, int M, int K) {
    ensure_act_q80(q, M, K);
    x2::quantize2<x2::Q8_0>(q, {X, d_act_q80, M, K});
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
    ++hits_norm3;
}

template <class Tiles>
static bool run_iq_cached(Xe2State& st, sycl::queue& q, int xe2_code, const uint8_t* w_tiles,
                          float* y, int M, int N, int K, const uint8_t* tbl) {
    // Lock plan to M=1, T=8 for all M <= 8 so T=1 plain decode and T=2..8 DMTP-5 verify execute
    // the exact same split-K cut and reduction order (100% bit-exact parity WITH full K-splitting!).
    const bool lock_bits = (M <= 8);
    static const bool no_split_dec = env_on("NCSY_XE2_NO_SPLIT_DEC", false);
    const int M_key = lock_bits ? 1 : M;
    const uint64_t key = ((uint64_t) (xe2_code & 0xFF) << 56) |
                         ((uint64_t) (lock_bits ? 1 : 0) << 55) |
                         ((uint64_t) (M_key & 0x3FFF) << 40) |
                         ((uint64_t) (N & 0xFFFFF) << 20) |
                         (uint64_t) (K & 0xFFFFF);
    auto it = st.plan_cache.find(key);
    x2::IqPlan p{};
    if (it != st.plan_cache.end()) {
        p = {static_cast<x2::IqPlan::Kernel>(it->second.kernel), it->second.tokens, it->second.share, it->second.rows, it->second.split};
    } else {
        // Real-silicon B70 Wave-3 ledger gate: on packed IQ2_XS / IQ2_S, iqx wins at M=128..256 (+6..29%)
        // while gemm2 wins at M<=64 and M>=512 (+3..10%); keep gemm2 outside [128, 256] for packed IQ2_XS/IQ2_S.
        if (lock_bits) {
            if constexpr (x2::IsPlaced<Tiles>::value) {
                const x2::Plan2 p2 = x2::plan_iqa<Tiles>(1, N, K, st.xe_cores, 8);
                p = {x2::IqPlan::Places, 8, 1, p2.rows, no_split_dec ? 1 : p2.split};
            } else {
                const x2::Plan2 p2 = x2::plan_gemm2<Tiles>(1, N, K, st.xe_cores, 8);
                p = {x2::IqPlan::Gemm2, 8, 1, p2.rows, no_split_dec ? 1 : p2.split};
            }
        } else if constexpr (std::is_same_v<Tiles, x2::IQ2_XS> || std::is_same_v<Tiles, x2::IQ2_S>) {
            if (M >= 128 && M <= 256) {
                p = x2::plan_iq<Tiles>(M, N, K, st.xe_cores);
            } else {
                const x2::Plan2 p2 = x2::plan_gemm2<Tiles>(M, N, K, st.xe_cores);
                p = {x2::IqPlan::Gemm2, p2.tokens, 1, p2.rows, p2.split};
            }
        } else {
            p = x2::plan_iq<Tiles>(M, N, K, st.xe_cores);
        }
        st.plan_cache.emplace(key, Xe2State::PlanEntry{static_cast<int>(p.kernel), p.tokens, p.share, p.rows, p.split});
    }
    x2::iq_gemm<Tiles>(q, p, {w_tiles, st.d_act_q8k, y, M, N, K, tbl});
    ++st.hits_iqx;
    return true;
}

template <class F>
static bool run_gemm2_cached(Xe2State& st, sycl::queue& q, int xe2_code, const uint8_t* w_tiles,
                             const uint8_t* act_ptr, float* y, int M, int N, int K, const uint8_t* tbl) {
    const bool lock_bits = (M <= 8);
    static const bool no_split_dec = env_on("NCSY_XE2_NO_SPLIT_DEC", false);
    const int M_key = lock_bits ? 1 : M;
    const uint64_t key = ((uint64_t) (xe2_code & 0xFF) << 56) |
                         ((uint64_t) (lock_bits ? 1 : 0) << 55) |
                         ((uint64_t) (M_key & 0x3FFF) << 40) |
                         ((uint64_t) (N & 0xFFFFF) << 20) |
                         (uint64_t) (K & 0xFFFFF);
    auto it = st.plan_cache.find(key);
    x2::Plan2 p{};
    if (it != st.plan_cache.end()) {
        p = {it->second.tokens, it->second.split, it->second.rows};
    } else {
        p = lock_bits ? x2::plan_gemm2<F>(1, N, K, st.xe_cores, 8) : x2::plan_gemm2<F>(M, N, K, st.xe_cores);
        if (lock_bits && no_split_dec) p.split = 1;
        st.plan_cache.emplace(key, Xe2State::PlanEntry{0, p.tokens, 1, p.rows, p.split});
    }
    x2::gemm2<F>(q, p.tokens, {w_tiles, act_ptr, y, M, N, K, p.split, p.rows, tbl});
    ++st.hits_iqx;
    return true;
}

bool Xe2State::iq_gemm_prequant(sycl::queue& q, int xe2_code, const uint8_t* w_tiles, float* y, int M, int N, int K) {
    const uint8_t* act_ptr = xe2_uses_q8_0(xe2_code) ? d_act_q80 : d_act_q8k;
    if (!act_ptr) return false;
    const int idx = xe2_tbl_idx(xe2_code);
    const uint8_t* tbl = (idx >= 0) ? d_tbl[idx] : nullptr;
    if (idx >= 0 && !tbl) return false;
    switch (xe2_code) {
        case C_XE2_IQ2_XXS:   return run_iq_cached<x2::IQ2_XXS>(*this, q, xe2_code, w_tiles, y, M, N, K, tbl);
        case C_XE2_IQ2_XS:    return run_iq_cached<x2::IQ2_XS>(*this, q, xe2_code, w_tiles, y, M, N, K, tbl);
        case C_XE2_IQ2_S:     return run_iq_cached<x2::IQ2_S>(*this, q, xe2_code, w_tiles, y, M, N, K, tbl);
        case C_XE2_IQ3_XXS_A: return run_iq_cached<x2::IQ3_XXS_A>(*this, q, xe2_code, w_tiles, y, M, N, K, tbl);
        case C_XE2_IQ3_S_A:   return run_iq_cached<x2::IQ3_S_A>(*this, q, xe2_code, w_tiles, y, M, N, K, tbl);
        case C_XE2_IQ3_XXS:   return run_gemm2_cached<x2::IQ3_XXS>(*this, q, xe2_code, w_tiles, act_ptr, y, M, N, K, tbl);
        case C_XE2_IQ3_S:     return run_gemm2_cached<x2::IQ3_S>(*this, q, xe2_code, w_tiles, act_ptr, y, M, N, K, tbl);
        case C_XE2_IQ4_XS:    return run_gemm2_cached<x2::IQ4_XS>(*this, q, xe2_code, w_tiles, act_ptr, y, M, N, K, tbl);
        case C_XE2_Q4_K:      return run_gemm2_cached<x2::Q4_K>(*this, q, xe2_code, w_tiles, act_ptr, y, M, N, K, nullptr);
        case C_XE2_Q8_0:      return run_gemm2_cached<x2::Q8_0>(*this, q, xe2_code, w_tiles, act_ptr, y, M, N, K, nullptr);
        default:              return false;
    }
}

bool Xe2State::iq_gemm(sycl::queue& q, int xe2_code, const uint8_t* w_tiles, const float* X, float* y, int M, int N, int K) {
    if (xe2_uses_q8_0(xe2_code)) quantize_q80(q, X, M, K);
    else quantize_q8k(q, X, M, K);
    return iq_gemm_prequant(q, xe2_code, w_tiles, y, M, N, K);
}

bool Xe2State::gemm2_jobs_prequant(sycl::queue& q, sycl::queue& qc, int xe2_code,
                                   const JobSpec* specs, int n_jobs, int M, int K) {
    if (!is_xe2_jobs_code(xe2_code) || !specs || n_jobs < 1 || n_jobs > kMaxFusedJobs || M < 1 || K < 256 || (K % 256) != 0) {
        return false;
    }
    const uint8_t* act_ptr = xe2_uses_q8_0(xe2_code) ? d_act_q80 : d_act_q8k;
    if (!act_ptr) return false;
    const int idx = xe2_tbl_idx(xe2_code);
    const uint8_t* tbl = (idx >= 0) ? d_tbl[idx] : nullptr;
    if (idx >= 0 && !tbl) return false;

    JobKey key{};
    key.xe2_code = xe2_code;
    key.M = M;
    key.K = K;
    key.n = n_jobs;
    key.act = reinterpret_cast<uintptr_t>(act_ptr);
    for (int i = 0; i < n_jobs; ++i) {
        if (!specs[i].w || !specs[i].y || specs[i].N < 1) return false;
        key.w[i] = reinterpret_cast<uintptr_t>(specs[i].w);
        key.y[i] = reinterpret_cast<uintptr_t>(specs[i].y);
        key.N[i] = specs[i].N;
    }

    auto it = job_cache.find(key);
    if (it == job_cache.end()) {
        // Keep long-running serve memory bounded: cap transient prefill (M > 8) entries while never evicting graphed M <= 8 entries.
        if (M > 8 && job_cache.size() >= 256) {
            size_t n_prefill = 0;
            for (const auto& kv : job_cache) if (kv.first.M > 8) ++n_prefill;
            if (n_prefill >= 128) {
                q.wait();
                for (auto jt = job_cache.begin(); jt != job_cache.end(); ) {
                    if (jt->first.M > 8) {
                        if (jt->second.d_jobs) sycl::free(jt->second.d_jobs, q);
                        if (jt->second.d_place) sycl::free(jt->second.d_place, q);
                        jt = job_cache.erase(jt);
                    } else {
                        ++jt;
                    }
                }
            }
        }
        std::vector<x2::Gemm2Job> h_jobs(static_cast<size_t>(n_jobs));
        for (int i = 0; i < n_jobs; ++i) {
            x2::Gemm2Job j{};
            j.w = specs[i].w;
            j.act = act_ptr;
            j.y = specs[i].y;
            j.M = M;
            j.N = specs[i].N;
            j.K = K;
            h_jobs[static_cast<size_t>(i)] = j;
        }
        // plan_jobs2 picks identical T=8, split, rows for all M in [1..8] -> 100% bit-exact DMTP-5 verify parity!
        const x2::JobPlan2 plan = x2::plan_jobs2(h_jobs.data(), n_jobs, xe_cores);
        const int groups = x2::gemm2_place(h_jobs.data(), n_jobs, plan.tokens, nullptr);
        if (groups < 1) return false;
        std::vector<x2::Gemm2Place> h_place(static_cast<size_t>(groups));
        x2::gemm2_place(h_jobs.data(), n_jobs, plan.tokens, h_place.data());

        // Upload static job descriptors on copy queue qc (never in graph recording mode!) so command_graph capture stays 100% clean.
        auto* d_jobs = sycl::aligned_alloc_device<x2::Gemm2Job>(64, static_cast<size_t>(n_jobs), qc);
        auto* d_place = sycl::aligned_alloc_device<x2::Gemm2Place>(64, static_cast<size_t>(groups), qc);
        if (!d_jobs || !d_place) {
            if (d_jobs) sycl::free(d_jobs, qc);
            if (d_place) sycl::free(d_place, qc);
            return false;
        }
        qc.memcpy(d_jobs, h_jobs.data(), static_cast<size_t>(n_jobs) * sizeof(x2::Gemm2Job));
        qc.memcpy(d_place, h_place.data(), static_cast<size_t>(groups) * sizeof(x2::Gemm2Place));
        qc.wait();
        it = job_cache.emplace(key, CachedJobList{plan.tokens, plan.width, groups, d_jobs, d_place}).first;
    }

    const CachedJobList& c = it->second;
    const x2::JobPlan2 p{c.tokens, c.width};
    const x2::Gemm2Jobs l{static_cast<const x2::Gemm2Job*>(c.d_jobs),
                          static_cast<const x2::Gemm2Place*>(c.d_place),
                          tbl};
    switch (xe2_code) {
        case C_XE2_IQ2_XXS: x2::gemm2_jobs<x2::IQ2_XXS>(q, p, l, c.groups); ++hits_gemm2_jobs; return true;
        case C_XE2_IQ2_XS:  x2::gemm2_jobs<x2::IQ2_XS>(q, p, l, c.groups);  ++hits_gemm2_jobs; return true;
        case C_XE2_IQ2_S:   x2::gemm2_jobs<x2::IQ2_S>(q, p, l, c.groups);   ++hits_gemm2_jobs; return true;
        case C_XE2_IQ3_XXS: x2::gemm2_jobs<x2::IQ3_XXS>(q, p, l, c.groups); ++hits_gemm2_jobs; return true;
        case C_XE2_IQ3_S:   x2::gemm2_jobs<x2::IQ3_S>(q, p, l, c.groups);   ++hits_gemm2_jobs; return true;
        case C_XE2_IQ4_XS:  x2::gemm2_jobs<x2::IQ4_XS>(q, p, l, c.groups);  ++hits_gemm2_jobs; return true;
        case C_XE2_Q4_K:    x2::gemm2_jobs<x2::Q4_K>(q, p, l, c.groups);    ++hits_gemm2_jobs; return true;
        case C_XE2_Q8_0:    x2::gemm2_jobs<x2::Q8_0>(q, p, l, c.groups);    ++hits_gemm2_jobs; return true;
        default:            return false;
    }
}

bool Xe2State::gemm2_jobs_run(sycl::queue& q, sycl::queue& qc, int xe2_code,
                              const JobSpec* specs, int n_jobs, const float* X, int M, int K) {
    if (xe2_uses_q8_0(xe2_code)) quantize_q80(q, X, M, K);
    else quantize_q8k(q, X, M, K);
    return gemm2_jobs_prequant(q, qc, xe2_code, specs, n_jobs, M, K);
}

}  // namespace ncsy
