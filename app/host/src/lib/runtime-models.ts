import type { Hardware, MonitorState, RuntimeModel, RuntimeModels, ServeRequest } from './types';
import { gpuId } from './monitor-hardware';
import { aggregatePhase, latestCompleted, phaseLabel } from './monitor-activity';
export function deviceLabel(ids:string[],hardware:Hardware|null){
  if(!ids.length)return 'GPU unavailable';
  return ids.map(id=>{const index=hardware?.gpus.findIndex(g=>gpuId(g)===id)??-1;return index>=0?`GPU ${index+1}`:'GPU unavailable';}).join(' + ');
}
export function scopedMonitor(live:MonitorState|null,runtime:RuntimeModels|null,id:string,requests:ServeRequest[]):MonitorState|null{
  if(!live || !runtime)return live;
  const selected=runtime.instances.find(i=>i.id===id);
  const entries=selected?[selected]:runtime.instances;
  const ids=new Set(entries.map(i=>i.id));
  // The original single-engine log predates instance IDs.
  const original=runtime.mode==='real' && runtime.instances.length===1 && !requests.length;
  const source=original ? (live.requests??[]).map(r=>({...r,instanceId:r.instanceId??runtime.instances[0].id})) : requests;
  const latestByModel=latestCompleted(source);
  const log=selected?source.filter(r=>r.instanceId===selected.id):source;
  if(runtime.mode==='real')return {...live,requests:log,latestByModel};
  const done=log.filter(r=>r.state==='done');
  const running=log.filter(r=>ids.has(r.instanceId??'')&&r.state==='generating').length;
  const observed=aggregatePhase(entries);
  const phase=observed==='idle'&&running?'generating':observed;
  const active=['generating','thinking','reading'].includes(phase);
  const instance=selected??(entries.length===1?entries[0]:undefined);
  const prompt=instance?.prompt??{done:0,total:0,pct:0};
  const count=(key:'tokensIn'|'tokensOut')=>done.reduce((n,r)=>n+(r[key]??0),0);
  return {...live,variantId:instance?.variantId??null,phase,phaseLabel:phaseLabel[phase],latestByModel,prompt,generation:{done:null,total:null},outputTps:NaN,promptTps:NaN,
    queue:{running,waiting:log.filter(r=>ids.has(r.instanceId??'')&&r.state==='queued').length},
    context:instance?.context??{usedTokens:0,maxTokens:0,pct:0},
    telemetry:{thermals:'unavailable',memory:'unavailable',...live.telemetry,throughput:active?'unavailable':done.length?'demo':'unavailable',context:instance&&instance.context.usedTokens>0?'demo':'unavailable'},
    expertCache:{used:0,total:0,source:'unavailable'},conversationCache:undefined,
    history:live.history.map(s=>({...s,outputTps:null,promptTps:null})),requests:log,
    totals:{...live.totals,tokensIn:count('tokensIn'),tokensOut:count('tokensOut'),requests:done.length,cachedTokens:0,uncachedTokens:count('tokensIn'),promptMs:undefined,decodeMs:undefined,avgTps:0}
  };
}
// A quantisation tag is written the way the rest of the app writes it: Q2_0, not q2_0.
// The catalogue stores the id in lower case, so labels read as a typo beside the
// Models screen without this.
const quantLabel=(name:string)=>/^q\d/i.test(name)?name.toUpperCase():name;
export const instanceLabel=(i:RuntimeModel)=>`${i.family}${i.family.toLowerCase().endsWith(i.name.toLowerCase())?"":` · ${quantLabel(i.name)}`}${i.memory.context>0?` · ${i.memory.context/1024}K`:""}`;
