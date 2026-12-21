#pragma once
#include "strata/spec/draft_copy.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/linear_draft_plan.hpp"
#include <array>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace strata::spec {
// One per slot. The adapter owns the cost learner and verifier, the controller
// owns proposal validation and the lifetime of a reservation. No device types.
class DraftController {
public:
    enum class Source { anchor, mtp, df2, suffix, schema, offset, chain, record, verbatim, resume, count };
    static bool plugin(Source s){return s==Source::record || s==Source::verbatim || s==Source::resume;}
    using Ids=std::vector<int32_t>;
    struct Proposer {
        virtual ~Proposer()=default;
        virtual Source source()const=0;
        virtual int propose(const Ids& committed,int32_t* output,int capacity)=0;
        virtual void reset()=0;
    };
    struct Span {
        Source source=Source::anchor;
        int width=0;
        std::array<int32_t,15> ids{};
    };
    bool attach(std::unique_ptr<Proposer> p) {
        if(!p || started_ || !plugin(p->source()))return false;
        for(const auto& q:plugins_)if(q->source()==p->source())return false;
        plugins_.push_back(std::move(p));
        return true;
    }
    Span offer_span(int64_t remaining) {
        if(remaining<8 || live_ || closed_ || !started_ || history_.empty())return {};
        const int cap=remaining>=16?15:7;
        for(auto& p:plugins_) {
            if(misses_[size_t(p->source())]>=2)continue;
            Span s;
            const int n=p->propose(history_,s.ids.data(),cap);
            if((n==7 || n==15) && n<=cap && std::all_of(s.ids.begin(),s.ids.begin()+n,[](int id){return id>=0;})) {
                s.width=n+1;s.source=p->source();return s;
            }
        }
        return {};
    }
    enum class Readiness { none, ready, deferred, probabilistic };
    struct Lookup {
        const int32_t* ids;
        int length, match, source;
        bool copy;
    };
    struct Incumbent {
        int width;
        Readiness status;
        const int32_t* first;
        bool may_skip=false;
    };
    struct Offer {
        DraftPolicy::Pick pick{};
        int available=0;
        bool eligible=false;
    };
    struct Count {
        uint64_t offered=0, accepted=0, windows=0, committed=0;
    };
    struct Budget {
        int capacity, used=0, remaining_slots=0;
        bool take(int width) {
            if (width<1 || used<0 || capacity<used || remaining_slots<1 ||
                width>capacity-used-(remaining_slots-1)) return false;
            used+=width; --remaining_slots; return true;
        }
    };
    struct Ticket { uint64_t id=0; int slot=-1; uint64_t generation=0; };
    static Source source(bool lookup,int src,bool mtp,bool df2) {
        if(lookup)return src==kSourceDraftCopySchema?Source::schema:
                         src==kSourceDraftCopySource?Source::offset:Source::suffix;
        return df2?Source::df2:mtp?Source::mtp:Source::anchor;
    }
    // With probabilistic proposals the sampled first token must never be
    // inspected. Deferred availability is supplied by the slot scheduler.
    template<class Policy>
    static Offer offer(const Policy& policy,Lookup lookup,Incumbent base,int available,int pad_cap=0) {
        if (!lookup.ids || lookup.length<1 || available<1 || base.width<1) return {};
        if (base.status==Readiness::deferred && !base.may_skip)return {};
        if (base.status==Readiness::ready && (!base.first ||
            (*base.first!=lookup.ids[0] && !draft_copy_veto_bypass(lookup.copy,lookup.source,lookup.length))))return {};
        const int k=std::min(available,lookup.length);
        auto pick=policy.choose(base.width,k,lookup.match,base.status==Readiness::probabilistic?0:pad_cap);
        if(pick.lookup && (pick.t<2 || pick.pad<0 || pick.pad>pad_cap || pick.t-1-pick.pad>k))return {};
        return {pick,k,true};
    }
    // Row snapping and graph fallback are decided by the adapter. Reserve only
    // the selected width and keep an owned snapshot of its non-padding tokens.
    Ticket reserve(Budget& budget,linear::Anchor at,Source src,const int32_t* input,
                   int width,int padding=0,int tail=0) {
        if(at.position<0 || at.position>(std::numeric_limits<int64_t>::max)()-linear::max_rows ||
           at.slot<0 || at.token<0 || width<1 || width>linear::max_rows ||
           !input || input[0]!=at.token || padding<0 || padding>=width || tail<0 || tail>=width-padding ||
           unsigned(src)>=unsigned(Source::count) || live_ || (started_ && (at.slot!=slot_ || at.generation<generation_ ||
            (at.generation==generation_ && (closed_ || at.position<next_)))))return {};
        if(!budget.take(width))return {};
        if(!started_ || generation_!=at.generation) {
            slot_=at.slot;generation_=at.generation;closed_=false;started_=true;counts_={};committed_=0;next_=0;
            history_.clear();misses_={};
            for(auto& p:plugins_)p->reset();
        }
        origin_=at; source_=src; width_=width; real_=width-1-padding; tail_=tail;
        std::copy_n(input+1,real_,ids_.begin());
        live_=++serial_;
        return {live_,slot_,generation_};
    }
    bool cancel(Ticket ticket){
        if(!owns(ticket))return false;
        live_=0;return true;
    }
    bool commit(Ticket ticket,linear::Anchor at,const int32_t* verified,int emitted,
                int accepted,bool terminal=false,bool check_ids=true){
        if(!owns(ticket) || at.slot!=slot_ || at.generation!=generation_ ||
           at.position!=origin_.position || at.token!=origin_.token || !verified ||
           emitted<1 || emitted>width_ || accepted<0 || accepted>=width_ || accepted>emitted)return false;
        const int matched=std::min(accepted,real_);
        if(check_ids && !std::equal(ids_.begin(),ids_.begin()+matched,verified))return false;
        auto& c=counts_[size_t(source_)];
        c.offered+=real_-tail_;c.accepted+=std::min(matched,real_-tail_);++c.windows;
        const int tail_hits=std::max(0,matched-(real_-tail_));
        c.committed+=emitted-tail_hits;
        if(plugin(source_) && matched<4 && !terminal)++misses_[size_t(source_)];
        if(!plugins_.empty())history_.insert(history_.end(),verified,verified+emitted);
        if(tail_) {
            auto& t=counts_[size_t(Source::chain)];
            t.offered+=tail_;t.accepted+=std::max(0,matched-(real_-tail_));++t.windows;
            t.committed+=tail_hits;
        }
        committed_+=emitted;next_=at.position+emitted;closed_=terminal;live_=0;
        return true;
    }
    Count counts(Source src)const {return counts_.at(size_t(src));}
    uint64_t committed()const{return committed_;}
    uint64_t generation()const{return generation_;}
private:
    bool owns(Ticket t)const {
        return live_ && t.id==live_ && t.slot==slot_ && t.generation==generation_;
    }
    std::array<int32_t,linear::max_rows> ids_{};
    std::array<Count,size_t(Source::count)> counts_{};
    std::vector<std::unique_ptr<Proposer>> plugins_;
    Ids history_;
    std::array<int,size_t(Source::count)> misses_{};
    uint64_t serial_=0,live_=0,generation_=0,committed_=0;
    linear::Anchor origin_{};
    Source source_=Source::anchor;
    int slot_=0,width_=0,real_=0,tail_=0;
    int64_t next_=0;
    bool started_=false,closed_=false;
};
}
