import {test} from 'node:test';
import assert from 'node:assert/strict';
import {build} from 'esbuild';
const result=await build({entryPoints:['src/lib/native-monitor.ts'],bundle:true,platform:'node',format:'esm',write:false});
const {nativeMonitorData}=await import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
const inventory={memory:{totalGb:64},gpus:[{id:'gpu0',index:0,vramGb:24,unified:false}]};
const instance={id:'one',model:'q2_0',label:'Qwen3.8-Flash-Next',context:32768,gpus:[0],phase:'generating',loadedAt:'2026-10-14T10:00:00Z',metrics:{time:100,live:{state:'generating',prompt_tokens:1000,generated:20,tok_s:12,prefill_tok_s_mean:250,queued:0},engine:{max_context:32768,expert_slots:32,experts:256},hardware:{cpu:30,ram_used:16*1024**3,ram_total:64*1024**3,gpu_mem_used:10*1024**3,gpu_util:80,gpu_temp:60},history:{tok_s:[10,null,12],gpu_mem_used:[9*1024**3,null,10*1024**3]},requests:[{id:'request',time:90,prompt_tokens:1000,reused:500,output_tokens:100,decode_tok_s:10,prompt_ms:2000,duration_s:10,hit_rate:0.72,pcie_share:0.11,finish:'stop'}],totals:{requests:1,prompt_tokens:1000,reused:500,output_tokens:100,prompt_ms:2000,decode_ms:10000}}};
test('native facts feed existing charts, context and request history with correct units',()=>{
 const data=nativeMonitorData({instances:[instance],hardware:{gpus:[{index:0}]}},inventory);
 assert.equal(data.outputTps,12);assert.equal(data.context.usedTokens,1020);assert.equal(data.hardware.ramUsedGb,16);assert.equal(data.hardware.gpus[0].memoryUsedGb,10);
 assert.deepEqual(data.history.map(sample=>sample.outputTps),[10,null,12]);assert.deepEqual(data.history.map(sample=>sample.t),[98000,99000,100000]);assert.equal(data.requests[0].promptTps,250);assert.equal(data.requests[0].hitRate,0.72);assert.equal(data.requests[0].pcieShare,0.11);assert.equal(data.requests[0].finishReason,'stop');assert.equal(data.totals.cachedTokens,500);
});
test('missing native measurements stay unknown and do not use demo readings',()=>{
 const data=nativeMonitorData({instances:[{...instance,metrics:null}],hardware:{gpus:[{index:0}]}},inventory);
 assert(Number.isNaN(data.outputTps));assert.equal(data.hardware.ramUsedGb,null);assert.equal(data.hardware.gpus[0].utilizationPct,null);assert.equal(data.telemetry.throughput,'unavailable');assert.deepEqual(data.history,[]);assert(Number.isNaN(data.context.usedTokens));
});
test('model scope filters requests and does not add system RAM once per model',()=>{
 const other={...instance,id:'two',model:'other',metrics:{...instance.metrics,time:101,hardware:{...instance.metrics.hardware,ram_used:20*1024**3},requests:[]}};
 const data=nativeMonitorData({instances:[instance,other],hardware:{gpus:[{index:0}]}},inventory,'one');assert.equal(data.requests.length,1);assert.equal(data.requests[0].instanceId,'one');assert.equal(data.hardware.ramUsedGb,20);
});

test('GPU histories retain their device scope and never spread one card reading across multiple GPUs',()=>{
 const two={...inventory,gpus:[...inventory.gpus,{id:'gpu1',index:1,vramGb:24,unified:false}]};
 const data=nativeMonitorData({instances:[instance],hardware:{gpus:[{index:0},{index:1}]}},two);
 assert.deepEqual(data.history[0].gpuIds,['gpu0']);assert.equal(data.history[0].gpus.length,1);assert.equal(data.hardware.gpus[1].utilizationPct,null);
 const split={...instance,gpus:[0,1],metrics:{...instance.metrics,hardware:{...instance.metrics.hardware,gpus:[{index:0,util:40},{index:1,util:80}]}}};
 const across=nativeMonitorData({instances:[split],hardware:{gpus:[{index:0},{index:1}]}},two);
 assert.deepEqual(across.history[0].gpuIds,['gpu0','gpu1']);assert.equal(across.history[0].gpus,undefined);assert.deepEqual(across.hardware.gpus.map(gpu=>gpu.utilizationPct),[40,80]);
});

test('a request reading of 0 stays 0; a missing, null or not-a-number reading stays unknown (a Mac has no hit rate) (#6079)',()=>{
 const rows=[{hit_rate:0,pcie_share:0,finish_reason:'length',finish:'stop'},{hit_rate:null,pcie_share:null},{},{hit_rate:Number.NaN,pcie_share:'0.5'}].map((r,i)=>({...instance.metrics.requests[0],id:'r'+i,time:90-i,hit_rate:undefined,pcie_share:undefined,finish:undefined,...r}));
 const data=nativeMonitorData({instances:[{...instance,metrics:{...instance.metrics,requests:rows}}],hardware:{gpus:[{index:0}]}},inventory);
 assert.deepEqual(data.requests.map(r=>[r.hitRate,r.pcieShare]),[[0,0],[null,null],[null,null],[null,null]]);
 assert.equal(data.requests[0].finishReason,'length','the OpenAI spelling wins when a row carries both');
 assert.equal(data.requests[2].finishReason,undefined);
});

test('native conversation parking belongs to the selected model',()=>{
 const raw={enabled:true,parked:4,slots:4,bytes:4601441048,budget_mib:24320,parks:7,restores:3,evictions:0,
  last_event:'restored',last_at:96,last_tokens:2048,requests:41,requests_reused:32,last_prompt:168908,last_reused:150000,
  disk_on:true,disk_files:2,disk_mib:512,disk_writes:4,disk_reads:0};
 const active={...instance,metrics:{...instance.metrics,conversation_cache:raw}};
 const old={...instance,id:'old',metrics:{...instance.metrics,time:101}};
 const off={...instance,id:'off',metrics:{...instance.metrics,conversation_cache:{enabled:false,parked:0,slots:0,bytes:0,budget_mib:0}}};
 const state={instances:[active],hardware:{gpus:[{index:0}]}};
 const expected={source:'engine',enabled:true,parked:4,slots:4,memoryGb:4601441048/1024**3,budgetGb:23.75,parks:7,restores:3,evictions:0,
  lastEvent:'restored',lastAt:96,lastTokens:2048,requests:41,requestsReused:32,lastPrompt:168908,lastReused:150000,
  diskOn:true,diskFiles:2,diskMemoryGb:.5,diskWrites:4,diskReads:0};
 assert.deepEqual(nativeMonitorData(state,inventory).conversationCache,expected);
 const multi={...state,instances:[active,old,off]};
 assert.equal(nativeMonitorData(multi,inventory).conversationCache,undefined);
 assert.equal(nativeMonitorData(multi,inventory,'old').conversationCache,undefined);
 assert.deepEqual(nativeMonitorData(multi,inventory,'one').conversationCache,expected);
 const disabled=nativeMonitorData(multi,inventory,'off').conversationCache;
 assert.equal(disabled.enabled,false);
 assert.equal(disabled.parked,0);
 assert.equal(disabled.memoryGb,0);
 assert.equal(disabled.budgetGb,0);
});

test('a held engine is named on the Monitor, a missed reading waits for the next one',()=>{
 const label=more=>nativeMonitorData({instances:[{...instance,status:'ready',phase:'unavailable',...more}],hardware:{gpus:[{index:0}]}},inventory).phaseLabel;
 assert.match(label({held:true}),/engine stopped several times/);assert.match(label({}),/Waiting for engine telemetry/);
});
