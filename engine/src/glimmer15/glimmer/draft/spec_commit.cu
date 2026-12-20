#include "dflash_engine.hpp"
namespace glimmer::draft {
__global__ void accept(State* s,const int* ids,const int* target,RoundOutput* out){
    RoundOutput r{};
    for(int i=0;i<M && !s->stopped && s->remaining>0;i++){
        int next=target[i];
        r.emitted_ids[r.count++]=next;
        s->anchor=next;
        --s->remaining;
        if(next==200001 || next==200008 || !s->remaining){s->stopped=1;break;}
        if(i==M-1 || next!=ids[i+1])break;
    }
    s->committed_count=r.count;
    s->commit_k=r.count-1;
    s->pos+=r.count;
    r.pos=s->pos;
    r.stop_flag=s->stopped|=(s->remaining<=0);
    *out=r;
}
void commit(State* s,const int* ids,const int* target,RoundOutput* out,cudaStream_t stream){
    accept<<<1,1,0,stream>>>(s,ids,target,out);
}
cudaError_t Round::capture(const Model& m,const Ops& o,State* s,B* taps,Cache* c,Scratch* w,RoundOutput* out,RoundOutput* host,cudaStream_t stream){
    if(!o.linear||!o.embed||!o.head||!o.verify||!o.publish)return cudaErrorInvalidValue;
    return graph.capture(stream,[&](cudaStream_t st){
        auto rc=append(m,o,s,taps,c,w,st);
        if(!rc)rc=draft16(m,o,s,c,w,st);
        if(!rc)rc=o.verify(o.user,s,w->ids,w->target,taps,st);
        if(!rc){commit(s,w->ids,w->target,out,st);rc=cudaGetLastError();}
        if(!rc)rc=o.publish(o.user,s,st);
        if(!rc && host)rc=cudaMemcpyAsync(host,out,sizeof(*out),cudaMemcpyDeviceToHost,st);
        return rc;
    });
}
}
