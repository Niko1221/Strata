const MEASURES=['temperatureC','utilizationPct','memoryUsedGb','powerW','powerLimitW','pcieGen','pcieGenMax','pcieWidth','pcieRxMbs'];
/** The engine's numbers win; a number the engine leaves out comes from the host's own reading of the same card. */
export function mergeOwnReading(engine,own) {
  if(!own)return engine;
  const merged={...own,...Object.fromEntries(Object.entries(engine).filter(([,v])=>v!==null&&v!==undefined))};
  const engineGave=MEASURES.some(k=>typeof engine[k]==='number');
  return {...merged,source:engineGave?'engine':own.source,sampledAt:engineGave?engine.sampledAt:own.sampledAt};
}

/** Translate the original Strata /metrics dashboard without inventing missing sensors. */
export function originalDashboard(raw, hardware, fallback) {
  const live=raw.live,engine=raw.engine,hw=raw.hardware??{},history=raw.history??{},cache=raw.conversation_cache,totals=raw.totals;
  const finite=n=>typeof n==='number'&&Number.isFinite(n);
  const gb=n=>finite(n)?n/1024**3:null;
  const stamp=seconds=>finite(seconds)&&seconds>0&&seconds<=8.64e12?Math.trunc(seconds*1000):undefined;
  const iso=seconds=>stamp(seconds)==null?'':new Date(stamp(seconds)).toISOString();
  const sampledAt=stamp(raw.time);
  const devices=hardware?.gpus??[];
  // The host's own sensor readings (nvidia-smi, amdgpu sysfs, the Windows GPU counters) fill in what the engine does not report:
  // an AMD card on Windows has no engine reader at all, and the engine never gives the fan or the clock (#3727).
  const own=new Map((fallback?.hardware?.gpus??[]).map(r=>[r.id,r]));
  const readings=(hw.gpus??(devices.length===1?[{index:devices[0].index,util:hw.gpu_util,mem_used:hw.gpu_mem_used,temp:hw.gpu_temp,power:hw.gpu_power,power_limit:hw.gpu_power_limit,pcie_gen:hw.pcie_gen??hw.gpu_pcie_gen,pcie_gen_max:hw.pcie_gen_max??hw.gpu_pcie_gen_max,pcie_width:hw.pcie_width??hw.gpu_pcie_width,pcie_rx_mb:hw.pcie_rx_mb??hw.gpu_pcie_rx_mb}]:[])).map(g=>{
    const device=devices.find(d=>d.index===g.index);
    const id=device?.id??`${device?.vendor??'unknown'}:${g.index}`;
    return mergeOwnReading({id,source:'engine',sampledAt:iso(raw.time),temperatureC:g.temp??null,utilizationPct:g.util??null,memoryUsedGb:gb(g.mem_used),powerW:g.power??null,powerLimitW:g.power_limit??null,pcieGen:g.pcie_gen??null,pcieGenMax:g.pcie_gen_max??null,pcieWidth:g.pcie_width??null,pcieRxMbs:g.pcie_rx_mb??null},own.get(id));
  });
  const requests=(Array.isArray(raw.requests)?raw.requests:[]).filter(Boolean).map((r,i)=>{
    const finishReason=String(r.finish_reason??r.finish??'').toLowerCase()||null;
    const failed=!!r.error||['error','failed'].includes(finishReason);
    const stopped=['cancel','cancelled','canceled','disconnect','disconnected','aborted','stopped'].includes(finishReason);
    const validPrompt=finite(r.prompt_ms)&&r.prompt_ms>0&&finite(r.prompt_tokens)&&finite(r.reused)&&r.reused>=0&&r.reused<=r.prompt_tokens;
    return {
      id:r.id??`engine-${r.time}-${i}`,at:iso(r.time),client:'Local engine',endpoint:'/chat/completions',
      state:failed?'error':'done',cancelRequested:stopped,finishReason,
      tokensIn:r.prompt_tokens??null,tokensOut:r.output_tokens??null,cachedTokens:r.reused??null,tps:r.decode_tok_s??null,
      promptTps:validPrompt?(r.prompt_tokens-r.reused)/(r.prompt_ms/1000):null,
      hitRate:r.hit_rate??null,pcieShare:r.pcie_share??null,durationMs:finite(r.duration_s)?r.duration_s*1000:null,
      usageSource:'reported',model:engine.model,
    };
  }).sort((a,b)=>a.at<b.at?1:a.at>b.at?-1:0);
  const last=requests.find(r=>r.state==='done'&&!r.cancelRequested);
  const phase=live.state==='unloaded'||live.state==='queued'?'idle':live.state;
  const active=['generating','reading','thinking'].includes(phase);
  const input=active?live.prompt_tokens:last?.tokensIn,output=active?live.generated:last?.tokensOut;
  const used=phase==='reading'&&finite(live.prompt_total)?live.prompt_total:finite(input)&&finite(output)?input+output:null;
  const maximum=engine.max_context??fallback.context.maxTokens;
  const sampleCount=Math.max(0,...Object.values(history).filter(Array.isArray).map(v=>v.length));
  // These arrays are indexed. Keep their latest endpoints aligned and never
  // substitute the time of this UI projection for the engine's source clock.
  const samples=Array.from({length:sampleCount},(_,i)=>{
    const at=key=>history[key]?.at?.(i-sampleCount)??null;
    return {
      t:sampledAt==null?null:sampledAt-(sampleCount-1-i)*1000,
      outputTps:at('tok_s'),promptTps:at('prefill_tok_s_mean'),gpuLoad:at('gpu_util'),
      vramUsedGb:gb(at('gpu_mem_used')),gpuTempC:at('gpu_temp'),powerW:at('gpu_power'),
      pcieRxMbs:at('pcie_rx_mb')??at('gpu_pcie_rx_mb'),cpuLoad:at('cpu'),ramUsedGb:gb(at('ram_used')),
      diskReadGbs:finite(at('disk_read_mb'))?at('disk_read_mb')/1024:null,
    };
  });
  const maxPct=(used,total)=>finite(used)&&finite(total)&&total>0?Math.min(100,used/total*100):null;
  return {
    ...fallback,phase,sampledAt,
    phaseLabel:phase==='generating'?(live.phase??'Generating response'):phase==='reading'?'Reading prompt':phase==='thinking'?'Thinking':'Waiting for a request',
    prompt:{done:live.prompt_read??null,total:live.prompt_total??null,pct:maxPct(live.prompt_read,live.prompt_total)},
    outputTps:finite(live.tok_s)?live.tok_s:null,promptTps:finite(live.prefill_tok_s_mean)?live.prefill_tok_s_mean:null,
    generation:{done:live.generated??null,total:live.max_tokens??null},
    queue:{running:live.running??(active?1:0),waiting:live.queued??0},context:{usedTokens:used,maxTokens:maximum,pct:maxPct(used,maximum)},
    expertCache:{used:engine.expert_slots??0,total:engine.experts??0,memoryGb:finite(engine.expert_cache_mib)?engine.expert_cache_mib/1024:null,source:finite(engine.expert_slots)?'engine':'none'},
    hardware:{...fallback.hardware,gpus:readings.length?readings:fallback.hardware.gpus,gpuLoad:hw.gpu_util??fallback.hardware?.gpuLoad??null,vramUsedGb:gb(hw.gpu_mem_used)??fallback.hardware?.vramUsedGb??null,vramTotalGb:gb(hw.gpu_mem_total)??fallback.hardware.vramTotalGb,gpuTempC:hw.gpu_temp??fallback.hardware?.gpuTempC??null,powerW:hw.gpu_power??fallback.hardware?.powerW??null,powerLimitW:hw.gpu_power_limit??fallback.hardware?.powerLimitW??null,pcieRxMbs:hw.pcie_rx_mb??hw.gpu_pcie_rx_mb??fallback.hardware?.pcieRxMbs??null,cpuLoad:hw.cpu??fallback.hardware.cpuLoad,ramUsedGb:gb(hw.ram_used)??fallback.hardware.ramUsedGb,ramTotalGb:gb(hw.ram_total)??fallback.hardware.ramTotalGb,diskReadGbs:finite(hw.disk_read_mb)?hw.disk_read_mb/1024:fallback.hardware.diskReadGbs??null,diskWriteMbs:hw.disk_write_mb??fallback.hardware.diskWriteMbs??null},
    history:samples.length?samples:fallback.history,requests,
    totals:totals?{...fallback.totals,requests:totals.requests??0,tokensIn:totals.prompt_tokens??0,tokensOut:totals.output_tokens??0,cachedTokens:totals.reused??0,uncachedTokens:(totals.prompt_tokens??0)-(totals.reused??0),promptMs:totals.prompt_ms,decodeMs:totals.decode_ms,since:iso(totals.since)||fallback.totals.since}:fallback.totals,
    conversationCache:cache?{source:'engine',enabled:cache.enabled,parked:cache.parked,slots:cache.slots,memoryGb:gb(cache.bytes),budgetGb:finite(cache.budget_mib)?cache.budget_mib/1024:null,parks:cache.parks,restores:cache.restores,evictions:cache.evictions,lastEvent:cache.last_event,lastAt:cache.last_at,lastTokens:cache.last_tokens,requests:cache.requests,requestsReused:cache.requests_reused,lastPrompt:cache.last_prompt,lastReused:cache.last_reused,diskOn:cache.disk_on===true,diskFiles:cache.disk_files,diskMemoryGb:finite(cache.disk_mib)?cache.disk_mib/1024:null,diskWrites:cache.disk_writes,diskReads:cache.disk_reads}:fallback.conversationCache,
    mcp:raw.mcp?{tools:raw.mcp.tools,servers:(raw.mcp.servers??[]).map(server=>({name:server.name,state:server.state??server.status??'unknown',transport:server.transport,info:server.info,error:server.error,tools:(server.tools??[]).map(tool=>({name:tool.tool??tool.name,description:tool.description}))}))}:undefined,
    telemetry:{...fallback.telemetry,throughput:'engine',context:finite(used)?'reported':'unavailable',memory:'engine',thermals:'engine'},
  };
}
