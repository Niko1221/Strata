#pragma once
#include "../qwen4_bmg.hpp"
#include "bmg_gdn_residual.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
namespace strata::prefill::hc_read_panels {
inline constexpr int input=8192, rank=256, channels=4;
#ifdef STRATA_HAS_TLA_HC_UPMIX
inline constexpr int split_limit = 2688;
bool project_down(sycl::queue& q, const uint16_t* x, const uint16_t* down, const uint16_t* inject,
                  float* gates, float* partial, int rows);

// d = 1 + exp(-gate) is at least one. Correct the native reciprocal
// with a fused residual. A subnormal result has a fixed spacing of
// 2^-149. Compare the residual with d times half that spacing.
inline float gate_reciprocal(float d) {
    const float r = sycl::native::recip(d);
    float y = sycl::fma(r, sycl::fma(-d, r, 1.f), r);
    if (d > 0x1p126f) {
        if (d == std::numeric_limits<float>::infinity()) return 0.f;
        const float residual = sycl::fma(-d, y, 1.f);
        // Subtract 150 from the exponent to form d * 2^-150 directly.
        const float half_step = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(d) - (150u << 23));
        if (sycl::fabs(residual) > half_step) {
            const uint32_t bits = sycl::bit_cast<uint32_t>(y);
            y = sycl::bit_cast<float>(residual > 0.f ? bits + 1 : bits - 1);
        }
    }
    return y;
}

// Reuse the tightly packed, normalized BF16 input of the HC down projection.
bool upmix_image(const uint16_t* low, const uint16_t* up, const uint16_t* image, uint16_t* mixed_bf,
                 uint16_t* mixed_h, int64_t rows, void* stream);
#endif
inline bool requested() { return qwen4_bmg::hc(); }
inline bool canonical_gemm_settings(){
    const char *own=std::getenv("STRATA_DENSE_XMX"), *det=std::getenv("STRATA_SYCL_BF16_DET");
    const char *f16=std::getenv("STRATA_BF16_TC");
    return !(own&&own[0]=='1') && (!det||!det[0]||std::atoi(det)==1) && !(f16&&std::atoi(f16)!=0);
}
// Each subgroup owns one token and the same four outputs as the canonical
// deterministic BF16 projection. Block loads deliver eight K pairs per lane
// in canonical order (pair index lane + i * subgroup_width).
inline void inject(sycl::queue& q,const uint16_t* x,const uint16_t* w,float* y,int rows,int pitch) {
    constexpr int width=16,subgroups=4,vec=8;
    const size_t groups=(size_t(rows)+subgroups-1)/subgroups;
    strata::kprof::kp(&q,__FILE__,__func__,__LINE__)->parallel_for(
        sycl::nd_range<1>{groups*width*subgroups,width*subgroups},
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg=it.get_sub_group();
            const int t=it.get_group_linear_id()*subgroups+sg.get_group_linear_id();
            if(t>=rows)return;
            const uint32_t* xp=reinterpret_cast<const uint32_t*>(x+size_t(t)*pitch);
            const uint32_t* wp=reinterpret_cast<const uint32_t*>(w);
            float sums[channels]{};
            for(int off=0;off<input/2;off+=width*vec){
                const auto x8=sg.load<vec>(sycl::address_space_cast<sycl::access::address_space::global_space,
                    sycl::access::decorated::yes>(xp+off));
#pragma unroll
                for(int c=0;c<channels;++c){
                    const auto w8=sg.load<vec>(sycl::address_space_cast<sycl::access::address_space::global_space,
                        sycl::access::decorated::yes>(wp+c*input/2+off));
#pragma unroll
                    for(int j=0;j<vec;++j){
                        const uint32_t xx=x8[j], ww=w8[j];
                        sums[c]=sycl::fma(sycl::bit_cast<float>(ww<<16),sycl::bit_cast<float>(xx<<16),sums[c]);
                        sums[c]=sycl::fma(sycl::bit_cast<float>(ww&0xffff0000u),sycl::bit_cast<float>(xx&0xffff0000u),sums[c]);
                    }
                }
            }
#pragma unroll
            for(int c=0;c<channels;++c) {
                const float s=sycl::reduce_over_group(sg,sums[c],sycl::plus<float>());
                if(!sg.get_local_linear_id()) y[size_t(t)*channels+c]=s;
            }
        });
}

// Stack the four injection rows below the low-rank projection. The BF16
// input is then consumed by one GEMM. The next projection reuses the gate
// buffer only after the activation and injection values have been split.
inline bool combined(Gemm& gm, const uint16_t* x, const uint16_t* down, const uint16_t* iw,
                     float* gates, uint16_t* low, float* inj, int rows, bool tiled = false) {
#ifdef STRATA_SYCL_NO_ONEMKL
    return false;
#else
    constexpr int outputs = rank + channels;
    auto& q = *strata::q_of(gm.stream());
    if (!q.is_in_order() || !gm.scratch() || gm.scratch_elems() < outputs * input ||
        rows < 512 || !x || !down || !iw || !gates || !low || !inj || !canonical_gemm_settings()) return false;
    uint16_t* packed = gm.scratch();
    float* partial = nullptr;
    bool projected = false;
#ifdef STRATA_HAS_TLA_HC_UPMIX
    if (tiled) {
        // The two halves write disjoint FP32 panels. The second one
        // takes less space than the stacked BF16 weights it replaces.
        static_assert(2 * split_limit <= input);
        auto* scratch = reinterpret_cast<float*>(packed);
        projected = project_down(q, x, down, iw, gates, scratch, rows);
        if (projected && rows <= split_limit) partial = scratch;
    }
#else
    (void)tiled;
#endif
    if (!projected) {
        q.memcpy(packed, down, size_t(rank) * input * sizeof(uint16_t));
        q.memcpy(packed + rank * input, iw, size_t(channels) * input * sizeof(uint16_t));
        gm.bf16(x, packed, gates, rows, outputs, input, outputs);
    }
    strata::kprof::kp(&q, __FILE__, "hc_split_silu", __LINE__)->parallel_for(
        sycl::nd_range<1>{size_t(rows) * rank, rank}, [=](sycl::nd_item<1> it) {
            const size_t r = it.get_group(0), c = it.get_local_id(0);
            const auto read = [=](size_t col) {
                const size_t index = r * outputs + col;
                return partial ? gates[index] + partial[index] : gates[index];
            };
            const float value = read(c) / float(channels);
            low[r * rank + c] = bmg_gdn_residual::bf(value / (1.f + sycl::native::exp(-value)));
            if (c < channels) inj[r * channels + c] = read(rank + c);
        });
    return true;
#endif
}

// The caller supplies the numerical panel boundary of its current production
// PromptPanelScope. Down uses the existing oneMKL entry and the original panel
// sizes. Issue one blocked inject after the down projection.
inline bool run(Gemm& gm,const uint16_t* x,const uint16_t* down,const uint16_t* iw,
                float* low,float* out,int rows,int pitch) {
    if(!canonical_gemm_settings() || rows<512 || pitch<input || (pitch%32) ||
       ((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(iw))&63)) return false;
    gm.bf16(x,down,low,rows,rank,input,rank,0.f,pitch);
    inject(*strata::q_of(gm.stream()),x,iw,out,rows,pitch);
    return true;
}
} // namespace strata::prefill::hc_read_panels
