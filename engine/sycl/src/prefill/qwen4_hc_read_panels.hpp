#pragma once
#ifdef STRATA_HAS_QWEN4_GDN_C16
#include "bmg_gdn_residual.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
namespace strata::prefill::hc_read_panels {
inline constexpr int input=8192, rank=256, channels=4;
inline bool canonical_gemm_settings(){
    const char *own=std::getenv("STRATA_DENSE_XMX"), *det=std::getenv("STRATA_SYCL_BF16_DET");
    const char *f16=std::getenv("STRATA_BF16_TC");
    return !(own&&own[0]=='1') && (!det||!det[0]||std::atoi(det)==1) && !(f16&&std::atoi(f16)!=0);
}
// Stack the four injection rows below the low-rank projection. The BF16
// input is then consumed by one GEMM. The next projection reuses the gate
// buffer only after the activation and injection values have been split.
inline bool combined(Gemm& gm, const uint16_t* x, const uint16_t* down, const uint16_t* iw,
                     float* gates, uint16_t* low, float* inj, int rows) {
#ifdef STRATA_SYCL_NO_ONEMKL
    return false;
#else
    constexpr int outputs = rank + channels;
    auto& q = *strata::q_of(gm.stream());
    if (!q.is_in_order() || !gm.scratch() || gm.scratch_elems() < outputs * input ||
        rows < 512 || !x || !down || !iw || !gates || !low || !inj || !canonical_gemm_settings()) return false;
    uint16_t* packed = gm.scratch();
    q.memcpy(packed, down, size_t(rank) * input * sizeof(uint16_t));
    q.memcpy(packed + rank * input, iw, size_t(channels) * input * sizeof(uint16_t));
    gm.bf16(x, packed, gates, rows, outputs, input, outputs);
    strata::kprof::kp(&q, __FILE__, "hc_split_silu", __LINE__)->parallel_for(
        sycl::nd_range<1>{size_t(rows) * rank, rank}, [=](sycl::nd_item<1> it) {
            const size_t r = it.get_group(0), c = it.get_local_id(0);
            const float value = gates[r * outputs + c] / float(channels);
            low[r * rank + c] = bmg_gdn_residual::bf(value / (1.f + sycl::native::exp(-value)));
            if (c < channels) inj[r * channels + c] = gates[r * outputs + rank + c];
        });
    return true;
#endif
}

} // namespace strata::prefill::hc_read_panels
#endif // STRATA_HAS_QWEN4_GDN_C16
