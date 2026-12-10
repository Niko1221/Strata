#pragma once
#include "../qwen4_bmg.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
namespace strata::prefill::hc_read_panels {
inline constexpr int input=8192, rank=256, channels=4;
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
