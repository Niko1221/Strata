#pragma once
#include "strata/execution/runtime_policy.hpp"
#include "strata/spec/span_proposers.hpp"
#include "strata/spec/resume.hpp"
#include <cstdio>
#include <cstdlib>
namespace strata::spec {
// B may execute speculatively, but only the oldest on-path window holds
// a reservation. Its sequence must match the verifier's eventual verdict.
class PipelineDraftAdapter {
    DraftController& ctl_;
    DraftController::Ticket pending_{};
    int seq_=-1;
public:
    explicit PipelineDraftAdapter(DraftController& c):ctl_(c){}
    template<class Window>bool reserve(const Window& w,int cap){
        if(pending_.id || w.seq<=seq_ || w.T<1)return false;
        DraftController::Budget rows{cap,0,1};
        pending_=ctl_.reserve(rows,{0,1,w.p,w.tok[0]},
            DraftController::source(w.sfx||w.lk,w.sfx_src,w.seq>0,false),w.tok,w.T);
        if(pending_.id)seq_=w.seq;
        return pending_.id!=0;
    }
    template<class Window>static bool on_path(const Window& next,bool finite,
                                           int width,int accepted,const int32_t* verified){
        return finite && next.launched && width>0 && accepted==width-1 && verified && next.tok[0]==verified[width-1];
    }
    template<class Window>bool finish(const Window& w,const int32_t* ids,int emitted,int accepted,bool terminal){
        if(w.seq!=seq_ || !pending_.id)return false;
        const bool ok=emitted==0 ? ctl_.cancel(pending_) :
            ctl_.commit(pending_,{0,1,w.p,w.tok[0]},ids,emitted,std::min(emitted,accepted),terminal);
        if(ok)pending_={};
        return ok;
    }
};
struct DraftAdapter {
    bool records_on=false,verbatim_on=false,report=false,resume_on=false;
    ResumeProposer::Budget budget=ResumeProposer::Budget::full;
    static DraftAdapter read(const execution::SpecPolicy& policy) {
        const auto& requested=policy.proposers;
        const bool adaptive=requested=="record,verbatim,resume-auto";
        const bool smooth=requested=="record,verbatim,resume8";
        const bool both=adaptive || smooth || requested=="record,verbatim,resume" || requested=="record,verbatim" || requested=="verbatim,record";
        return {both || requested=="record", both || requested=="verbatim",policy.counts,
                adaptive || smooth || requested=="resume" || requested=="record,verbatim,resume",
                adaptive ? ResumeProposer::Budget::adaptive : smooth ? ResumeProposer::Budget::smooth : ResumeProposer::Budget::full};
    }
    bool enabled()const{return records_on || verbatim_on || resume_on;}
    template<typename Input>
    bool connect(DraftController& controller,const Input& input,ShadowCodec codec)const{
        if(!enabled() || !codec.encode || !codec.decode || input.size()>32768)return false;
        DraftController::Ids prompt(input.begin(),input.end());
        if(resume_on && !controller.attach(std::make_unique<ResumeProposer>(prompt,codec,budget)))return false;
        if(records_on && !controller.attach(std::make_unique<RecordTransformProposer>(prompt,codec)))return false;
        if(verbatim_on && !controller.attach(std::make_unique<VerbatimAnchorProposer>(prompt,codec)))return false;
        return true;
    }
    void finish(const DraftController& ctl,const char* path,int slot)const{
        if(!report)return;
        static constexpr const char* names[]={"anchor","mtp","dflash2","suffix","schema","offset","chain","record","verbatim","resume"};
        static_assert(sizeof(names)/sizeof(names[0])==size_t(DraftController::Source::count));
        std::string row="draft_counts path="+std::string(path)+" slot="+std::to_string(slot)+
            " generation="+std::to_string(ctl.generation())+" committed="+std::to_string(ctl.committed());
        for(unsigned i=0;i<unsigned(DraftController::Source::count);++i) {
            auto c=ctl.counts(DraftController::Source(i));
            if(!c.windows)continue;
            row+=" "+std::string(names[i])+"="+std::to_string(c.windows)+","+std::to_string(c.offered)+
                 ","+std::to_string(c.accepted)+","+std::to_string(c.committed);
        }
        std::fprintf(stderr,"%s\n",row.c_str());
    }
};
}
