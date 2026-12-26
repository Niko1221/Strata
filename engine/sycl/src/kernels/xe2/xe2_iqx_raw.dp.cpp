// SPDX-License-Identifier: MIT
// xe2_iqx_raw.dp.cpp - Wave-3 Xe2 fast shared-unpack IQ2/IQ3 DPAS + gemm2 raw-GGUF launchers.
#include "strata/xe2/xe2_iqx_api.hpp"
#include "strata/xe2/xe2_qwen4_formats.hpp"

#include <stdexcept>

namespace strata::xe2 {
namespace {

template <class F, int G> struct Iqx {
    static constexpr bool kTogether = true;
    IqxArgs a;
    Local slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        iqx_thread<F, G>(a, (int) it.get_group(0), (int) it.get_local_id(0), slm);
    }
};

template <class F, int G> sycl::event run_iqx(sycl::queue& q, const IqxArgs& a, const Deps& deps) {
    const size_t local = (size_t) iqx_threads(a);
    const size_t global = (size_t) iqx_groups<8 * G>(a) * local;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(global, local),
                       Iqx<F, G>{a, Local::of(h, iqx_slm<F>(8 * G, a.share, a.rows, a.split))});
    });
}

template <class F, int G> struct Gemm2 {
    Gemm2Args a;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm2_thread<F, G, false>(a, (int) it.get_group(0), (int) it.get_local_id(0), Slm{});
    }
};

template <class F, int G> struct Gemm2Split {
    static constexpr bool kTogether = true;
    Gemm2Args a;
    Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm2_thread<F, G, true>(a, (int) it.get_group(0), (int) it.get_local_id(0), slm);
    }
};

template <class F, int G> sycl::event run_gemm2(sycl::queue& q, const Gemm2Args& a, const Deps& deps) {
    const size_t local = (size_t) a.rows * a.split;
    const size_t global = (size_t) gemm2_groups<G>(a) * local;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        if (a.split == 1) h.parallel_for(sycl::nd_range<1>(global, local), Gemm2<F, G>{a});
        else h.parallel_for(sycl::nd_range<1>(global, local), Gemm2Split<F, G>{a, Slm::of(h, gemm2_slm<G>(a))});
    });
}

template <class F, int G> struct Gemm2JobsKernel {
    static constexpr bool kTogether = true;
    Gemm2Jobs l;
    Slm slm;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        gemm2_job_thread<F, G>(l, (int) it.get_group(0), (int) it.get_local_id(0), slm);
    }
};

template <class F, int G> sycl::event run_gemm2_jobs(sycl::queue& q, int width, const Gemm2Jobs& l, int groups, const Deps& deps) {
    const size_t local = (size_t) width;
    const size_t global = (size_t) groups * local;
    const int slm_bytes = width * G * 512;
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::nd_range<1>(global, local), Gemm2JobsKernel<F, G>{l, Slm::of(h, slm_bytes)});
    });
}

}  // namespace

template <class F> sycl::event iqx(sycl::queue& q, int tokens, const IqxArgs& a, const Deps& deps) {
    if (a.M < 1 || a.N < 1 || a.K < 256 || a.K % 256)
        throw std::invalid_argument("xe2 iqx: K must be a positive multiple of 256");
    if (a.share < 1 || a.rows < 1 || a.split < 1 || a.share > 64 || a.rows > 64 ||
        a.split > a.K / 256 || iqx_threads(a) > 64)
        throw std::invalid_argument("xe2 iqx: invalid share/rows/split");
    if (iqx_slm<F>(tokens, a.share, a.rows, a.split) > 128 * 1024)
        throw std::invalid_argument("xe2 iqx: SLM exceeds 128 KB");
    if (!a.table) throw std::invalid_argument("xe2 iqx: missing codebook table");
    if constexpr (IsRaw<F>::value) {
        if (((uintptr_t) a.w & 3) || (size_t) a.N * (size_t) (a.K / F::BW * F::BB) > 0xFFFFFFFFull)
            throw std::invalid_argument("xe2 iqx: raw rows must be 4B-aligned and < 4 GiB");
    }
    switch (tokens) {
        case 8: return run_iqx<F, 1>(q, a, deps);
        case 16: return run_iqx<F, 2>(q, a, deps);
        case 24: if constexpr (Cut<F>::PLANES == 2) return run_iqx<F, 3>(q, a, deps); break;
        case 32: if constexpr (Cut<F>::PLANES == 1) return run_iqx<F, 4>(q, a, deps); break;
    }
    throw std::invalid_argument("xe2 iqx: unsupported tokens per thread");
}

template <class F> sycl::event gemm2(sycl::queue& q, int tokens, const Gemm2Args& a, const Deps& deps) {
    if (a.M < 1 || a.N < 1 || a.K < F::BW || a.K % F::BW)
        throw std::invalid_argument("xe2 gemm2: invalid M/N/K");
    if (a.split < 1 || a.rows < 1 || a.split * a.rows > 64 || a.split > pad_to(a.K, 256) / 256)
        throw std::invalid_argument("xe2 gemm2: invalid split/rows");
    if constexpr (IsRaw<F>::value) {
        if (((uintptr_t) a.w & 3) || (size_t) a.N * (size_t) (a.K / F::BW * F::BB) > 0xFFFFFFFFull)
            throw std::invalid_argument("xe2 gemm2: raw rows must be 4B-aligned and < 4 GiB");
    }
    switch (tokens) {
        case 8: return run_gemm2<F, 1>(q, a, deps);
        case 16: return run_gemm2<F, 2>(q, a, deps);
        case 32:
            if constexpr (!std::is_same_v<F, RawQ8_0>) return run_gemm2<F, 4>(q, a, deps);
            break;
        default: break;
    }
    throw std::invalid_argument("xe2 gemm2: unsupported tokens per thread");
}

template <class F> sycl::event gemm2_jobs(sycl::queue& q, JobPlan2 p, const Gemm2Jobs& l, int groups, const Deps& deps) {
    if (groups < 1 || p.width < 1 || p.width > 32 || !l.jobs || !l.place)
        throw std::invalid_argument("xe2 gemm2_jobs: invalid groups/width/descriptors");
    switch (p.tokens) {
        case 8: return run_gemm2_jobs<F, 1>(q, p.width, l, groups, deps);
        case 16: return run_gemm2_jobs<F, 2>(q, p.width, l, groups, deps);
        case 32:
            if constexpr (!std::is_same_v<F, RawQ8_0>) return run_gemm2_jobs<F, 4>(q, p.width, l, groups, deps);
            break;
        default: break;
    }
    throw std::invalid_argument("xe2 gemm2_jobs: unsupported tokens per thread");
}

template sycl::event iqx<RawIQ2_XS>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqx<RawIQ3_XXS>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqx<RawIQ3_S>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqx<RawIQ2_S>(sycl::queue&, int, const IqxArgs&, const Deps&);
template sycl::event iqx<RawIQ2_XXS>(sycl::queue&, int, const IqxArgs&, const Deps&);

template sycl::event gemm2<RawIQ2_XS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawIQ3_XXS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawIQ3_S>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawIQ2_S>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawIQ2_XXS>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawQ4_K>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawIQ4_NL_Q4>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawQ4_0>(sycl::queue&, int, const Gemm2Args&, const Deps&);
template sycl::event gemm2<RawQ8_0>(sycl::queue&, int, const Gemm2Args&, const Deps&);

template sycl::event gemm2_jobs<RawIQ2_XS>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawIQ3_XXS>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawIQ3_S>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawIQ2_S>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawIQ2_XXS>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawQ4_K>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawIQ4_NL_Q4>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawQ4_0>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);
template sycl::event gemm2_jobs<RawQ8_0>(sycl::queue&, JobPlan2, const Gemm2Jobs&, int, const Deps&);

}  // namespace strata::xe2
