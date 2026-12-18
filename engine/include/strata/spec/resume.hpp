#pragma once
#include "strata/spec/span_proposers.hpp"
namespace strata::spec {
// The sole source is this request, including any previous assistant messages
// already included by the caller. There is no global or cross-session history.
class ResumeProposer final : public DraftController::Proposer {
public:
    enum class Budget { full, adaptive, smooth };
private:
    using Ids=DraftController::Ids;
    const Ids text_;
    ShadowCodec codec_;
    const Budget budget_;
    size_t source_end_=0, history_end_=0;
    bool unique(const Ids& h,size_t anchor,size_t lo,size_t hi,size_t& end) const {
        if(h.size()<anchor || lo>hi || hi>text_.size() || hi-lo<anchor)return false;
        auto e=text_.begin()+hi;
        auto a=std::search(text_.begin()+lo,e,h.end()-anchor,h.end());
        if(a==e || std::search(a+1,e,h.end()-anchor,h.end())!=e)return false;
        end=size_t(a-text_.begin())+anchor;
        return true;
    }
public:
    ResumeProposer(const Ids& prompt,ShadowCodec codec,Budget budget=Budget::full)
        :text_(prompt),codec_(codec),budget_(budget){}
    DraftController::Source source()const override{return DraftController::Source::resume;}
    void reset()override{source_end_=history_end_=0;}
    int propose(const Ids& h,int32_t* out,int cap)override{
        if(!out || cap<7 || h.size()<12 || text_.size()>32768 || !codec_.decode || !codec_.encode)return 0;
        size_t end=0,anchor=12;
        if(!unique(h,anchor,0,text_.size(),end)){
            // Re-enter a nearby unique suffix only following a committed long match.
            // Never align a field using speculative or unverified progress.
            if(!history_end_ || h.size()<history_end_+5 || h.size()-history_end_>48)return 0;
            anchor=5;
            size_t delta=h.size()-history_end_;
            size_t lo=source_end_+(delta>anchor+12 ? delta-anchor-12 : 0);
            size_t hi=std::min(text_.size(),source_end_+delta+12);
            if(!unique(h,anchor,lo,hi,end))return 0;
        }
        const size_t left=text_.size()-end;
        // Grow only after a committed continuation at the same source offset.
        // A repaired edit, a first match or an ambiguous offset starts narrow.
        const bool continuous=history_end_ && h.size()>=history_end_+7 &&
            h.size()-history_end_<=16 && end==source_end_+h.size()-history_end_ &&
            anchor==12 && std::equal(h.begin()+history_end_,h.end(),text_.begin()+source_end_);
        if (budget_==Budget::smooth || (budget_==Budget::adaptive && !continuous))
            cap=std::min(cap,7);
        for(int n:{15,7}){
            if(cap<n || left<size_t(n))continue;
            std::string bytes;
            Ids check;
            auto start=text_.data()+end-anchor;
            if(!codec_.decode(codec_.ctx,start,anchor+n,bytes) ||
               !records::exact(codec_,bytes,check) || check.size()!=anchor+n ||
               !std::equal(check.begin(),check.end(),start))continue;
            std::copy_n(text_.data()+end,n,out);
            source_end_=end;history_end_=h.size();
            return n;
        }
        return 0;
    }
};
}
