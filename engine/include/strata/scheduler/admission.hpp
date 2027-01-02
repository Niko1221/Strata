#pragma once

#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include <algorithm>
#include <cstdint>
#include <cstddef>
namespace strata::scheduler {
struct WindowBudget {
    int maximum;
    int explicit_cap;
    constexpr int limit() const {
        if(maximum<=0)return 0;
        if(explicit_cap<=0)return maximum;
        return std::clamp(explicit_cap,(std::min)(8,maximum),maximum);
    }
};
struct AdmissionPlan {
    bool allow_clone=false;
    bool allow_new_cut=false;
    int64_t block=0;
    constexpr bool aligned(int64_t cells) const noexcept {
        return block>0 && cells>=256 && cells%block==0;
    }
    // A new prefix cut can change FP32 logits. Require the pre-existing chunk
    // and verify that each destination has at least one remaining prompt row.
    template<class Followers>
    int64_t reusable(int64_t match, int64_t requested, int64_t resolved,
                     int64_t start, int64_t n, int64_t alignment, const Followers& others) const {
        if (!allow_clone || allow_new_cut || start!=0 || alignment!=block || !aligned(match) ||
            requested!=match || resolved!=match || n<=match || n-match<2 || others.size()<2) return 0;
        for (const auto& f:others) if(f.size<=match || f.size-match<2)return 0;
        return match;
    }
    // Reserve a lead only if the remaining admission has substantial shared work.
    template<class Rows> bool split(const Rows& rows,int64_t chunk) const {
        if (!allow_clone || allow_new_cut || rows.size()<3 || !aligned(chunk)) return false;
        auto cut=[this](const auto& a,const auto& b) {
            auto end=(std::min)(a.size(),b.size());
            size_t i=0;
            while(i+1<end && a[i]==b[i])++i;
            return i>1?int64_t(i-1)/block*block:int64_t(0);
        };
        for(size_t i=1;i<rows.size();++i)if(cut(rows[0],rows[i])>=256)return false;
        int64_t common=cut(rows[1],rows[2]);
        for(size_t i=2;i<rows.size();++i)common=(std::min)(common,cut(rows[1],rows[i]));
        return common==chunk && rows.size()-2>=size_t(1+2047/common);
    }
};
}

#pragma pop_macro("max")
#pragma pop_macro("min")
