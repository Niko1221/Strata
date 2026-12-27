import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const result = await build({
  stdin: {resolveDir:process.cwd(), contents:`
    export { nativeRouting } from './src/lib/native';
    export { nativeMonitorData, withHostSensors } from './src/lib/native-monitor';
    export { scopedMonitor } from './src/lib/runtime-models';
  `},
  bundle:true, write:false, platform:'node', format:'esm',
  alias:{react:fileURLToPath(new URL('./helpers/react-stub.mjs', import.meta.url))},
});
const {nativeRouting, nativeMonitorData, withHostSensors, scopedMonitor} =
  await import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);

const hardware = {
  memory:{totalGb:32},
  gpus:[{id:'one', index:0, vramGb:12}, {id:'two', index:1, vramGb:12}],
};
function model(id, phase='idle', index=0) {
  return {
    id, model:'q4', label:'Example '+id, status:'ready', phase, gpus:[index], context:8192,
    metrics:{
      time:100, live:{state:phase, generated:25, queued:0, tok_s:10, prefill_tok_s_mean:150},
      requests:[{time:95, output_tokens:20, prompt_tokens:30, finish:'stop', decode_tok_s:11}],
      hardware:{gpu_util:60, cpu_pct:30, ram_used:16 * 1024 ** 3},
      history:{tok_s:[8,9,10]},
    },
  };
}

test('Monitor sees transitional statuses while request routing includes only ready models',()=>{
  const ready=model('a','generating');
  const retained = { ...ready, phase: 'unavailable', metrics: null };
  assert.equal(nativeRouting({ instances: [retained] },hardware).instances.length, 0);
  assert.equal(nativeRouting({ instances: [retained] },hardware,true).instances[0].id, ready.id);
  const loading={...model('b'), status:'loading', metrics:null};
  const failed={...model('c','generating'), status:'error', error:'This model stopped.'};
  const unloading={...model('d','generating'), status:'unloading'};
  const state={instances:[ready, loading, failed, unloading]};
  assert.deepEqual(nativeRouting(state,hardware).instances.map(m=>m.id),['a']);
  const rows=nativeRouting(state,hardware,true).instances;
  assert.deepEqual(rows.map(m=>[m.status,m.phase,m.active]), [
    ['ready','generating',1], ['loading','loading',0], ['error','error',0], ['unloading','loading',0],
  ]);
  assert.equal(rows[1].family,'Example b');
  assert.equal(rows[0].sampledAt,100000);
  assert.equal(nativeMonitorData(state,hardware,'c').phaseLabel,failed.error);
  for(const row of rows)assert.equal(nativeMonitorData(state,hardware,row.id).phase,row.phase);
  const all=nativeMonitorData(state,hardware);
  assert.equal(all.phase,'generating');
  assert.equal(all.queue.running,1);
  assert.equal(all.variantId,null);
  assert.ok(Number.isNaN(all.context.usedTokens));
  assert.ok(Number.isNaN(all.outputTps));
  assert.equal(nativeMonitorData({instances:[loading]},hardware).phase,'loading');
});

test('thinking counts as active even with a missing rate, and true zero is preserved',()=>{
  const thinking=model('one','thinking');
  delete thinking.metrics.live.tok_s;
  thinking.metrics.live.prefill_tok_s_mean=0;
  const state={instances:[thinking, model('other')]};
  const data=nativeMonitorData(state,hardware,'one');
  const row=nativeRouting(state,hardware,true).instances[0];
  assert.equal(data.phaseLabel,'Thinking');
  assert.equal(row.phase,'thinking');
  assert.equal(row.active,1);
  assert.ok(Number.isNaN(row.outputTps));
  assert.ok(Number.isNaN(data.outputTps));
  assert.equal(data.promptTps,0);
  assert.equal(nativeMonitorData(state,hardware).phase,'thinking');
  assert.equal(nativeMonitorData(state,hardware).queue.running,1);
  assert.equal(nativeMonitorData(state,hardware,'removed').variantId,null);
});

test('ready awaiting a first sample differs from a missed poll, and no clock is invented',()=>{
  const first={...model('first'), metrics:null};
  const missed={...model('missed','unavailable'), metrics:null};
  const state={instances:[first,missed]};
  const rows=nativeRouting(state,hardware,true).instances;
  assert.deepEqual(rows.map(m=>[m.status,m.phase,m.sampledAt]), [
    ['ready','idle',undefined],['ready','error',undefined],
  ]);
  assert.equal(nativeMonitorData(state,hardware,'missed').phaseLabel,'Waiting for engine telemetry…');
  assert.ok(Number.isNaN(rows[1].active));
  const unknown=model('untimed');
  delete unknown.metrics.time;
  unknown.metrics.requests[0].time=Infinity;
  const live=nativeMonitorData({instances:[unknown]},hardware);
  assert.equal(live.sampledAt,undefined);
  assert.ok(live.history.every(point=>Number.isNaN(point.t)));
  assert.equal(live.hardware.gpus[0].sampledAt,'');
  assert.equal(live.requests[0].at,'');
});

test('pagination anchors survive new requests without native IDs',()=>{
  const a=model('a');
  const state={instances:[a]};
  a.metrics.requests.unshift({time:95,finish:'error'});
  const before=nativeMonitorData(state,hardware).requests.map(r=>r.id);
  assert.notEqual(before[0],before[1]);
  a.metrics.requests.unshift({time:96,finish:'stop'});
  assert.deepEqual(nativeMonitorData(state,hardware).requests.slice(1).map(r=>r.id),before);
});

test('one automatically assigned GPU receives the correct memory denominator',()=>{
  const instance=model('a');
  instance.gpus=[];
  instance.metrics.hardware.gpu_mem_total=10*1024**3;
  const state={instances:[instance],hardware:{gpus:[{index:1}]}};
  const data=nativeMonitorData(state,hardware);
  assert.equal(data.hardware.gpus[0].memoryTotalGb,null);
  assert.equal(data.hardware.gpus[1].memoryTotalGb,10);
  assert.deepEqual(data.history[0].gpuIds,['two']);
});

test('request selection preserves best known completed results for the other model',()=>{
  const a=model('a'), b=model('b','idle',1);
  b.metrics.time=110;
  a.metrics.requests.push(
    {time:100, finish:'stop', finish_reason:'error'},
    {time:99, finish:'error'},
    {time:98, finish:'disconnect'},
    {time:97, finish:'aborted'},
    {time:93, finish:'length'},
  );
  const data=nativeMonitorData({instances:[a,b]},hardware,'a');
  assert.equal(data.sampledAt,100000);
  assert.deepEqual(data.hardware.gpus.map(g=>Date.parse(g.sampledAt)),[100000,110000]);
  assert.ok(data.requests.every(r=>r.instanceId==='a'));
  assert.deepEqual(data.requests.slice(0,2).map(r=>r.state),['error','error']);
  assert.equal(data.latestByModel.a.tps,11);
  assert.equal(data.latestByModel.b.tps,11);
  assert.equal(data.context.usedTokens,50);
  const demo=scopedMonitor(data,nativeRouting({instances:[a,b]},hardware,true),'a',
    Object.values(data.latestByModel));
  assert.equal(demo.requests.length,1);
  assert.equal(demo.latestByModel.b.tps,11);
});

test('both MCP wire formats survive missing lists and malformed tool entries',()=>{
  const instance=model('a');
  instance.metrics.mcp={servers:[
    {name:'a',status:'ready',tools:[{tool:'first'},null,{name:'second'}]},
    {name:'b',state:'stopped'},
    {name:'c',status:'failed',tools:null},
  ]};
  const {mcp}=nativeMonitorData({instances:[instance]},hardware);
  assert.deepEqual(mcp.servers.map(s=>s.state),['ready','stopped','failed']);
  assert.deepEqual(mcp.servers[0].tools.map(t=>t.name),['first','second']);
  assert.deepEqual(mcp.servers[1].tools,[]);
  assert.equal(mcp.tools,2);
});

test('fresh host sensors fill missing native fields and take precedence on stale engine readings',()=>{
  const live=nativeMonitorData({instances:[model('a')]},hardware);
  const host={hardware:{
    gpus:[{id:'one',utilizationPct:0,temperatureC:54,source:'sensor',sampledAt:'host'}],
    cpuLoad:0,cpus:[{id:'socket-0',utilizationPct:0}],ramUsedGb:9,ramTotalGb:32,diskReadGbs:1.2,diskWriteMbs:0,
  }};
  const merged=withHostSensors(live,host).hardware;
  assert.equal(merged.ramUsedGb,16);
  assert.equal(merged.cpuLoad,30);
  assert.deepEqual(merged.cpus,host.hardware.cpus);
  assert.equal(merged.diskReadGbs,1.2);
  assert.equal(merged.diskWriteMbs,0);
  assert.equal(merged.gpus[0].utilizationPct,60);
  assert.equal(merged.gpus[0].temperatureC,54);
  const resumed=withHostSensors(live,host,true).hardware;
  assert.equal(resumed.gpus[0].utilizationPct,0);
  assert.equal(resumed.gpus[0].sampledAt,'host');
  assert.equal(resumed.gpus[1].utilizationPct,null);
  assert.equal(resumed.cpuLoad,0);
  assert.equal(resumed.ramUsedGb,9);
  assert.equal(live.hardware.cpuLoad,30);
  const demo=structuredClone(host);
  demo.telemetry={throughput:'demo',thermals:'demo',memory:'demo'};
  demo.hardware.gpus[0].source='demo';
  const fallback=withHostSensors(live,demo,true).hardware;
  assert.equal(fallback.gpus[0].utilizationPct,60);
  assert.equal(fallback.gpus[0].temperatureC,null);
  assert.equal(fallback.cpuLoad,30);
  assert.equal(fallback.ramUsedGb,16);
});

test('original engine projection keeps untimed activity and missing rates distinct from zero', async ()=>{
  const {originalDashboard}=await import('../server/monitor-dashboard.mjs');
  const raw={engine:{max_context:4096},live:{state:'thinking'},history:{tok_s:[1,2],cpu:[12]},
    requests:[{time:95,finish:'error'},{time:96,finish_reason:'error'},{finish:'stop'}]};
  const fallback={context:{},hardware:{},history:[],totals:{},telemetry:{}};
  const data=originalDashboard(raw,hardware,fallback);
  assert.equal(data.phaseLabel,'Thinking');
  assert.equal(data.queue.running,1);
  assert.equal(data.outputTps,null);
  assert.equal(data.context.usedTokens,null);
  assert.equal(data.sampledAt,undefined);
  assert.deepEqual(data.history.map(s=>s.t),[null,null]);
  assert.deepEqual(data.history.map(s=>s.cpuLoad),[null,12]);
  assert.deepEqual(data.requests.map(r=>r.state),['error','error','done']);
  assert.equal(data.requests[2].at,'');
  const measured=originalDashboard({...raw,time:100,live:{state:'generating',tok_s:0}},hardware,fallback);
  assert.equal(measured.outputTps,0);
  assert.equal(measured.sampledAt,100000);
  assert.deepEqual(measured.history.map(s=>s.t),[99000,100000]);
});

test('both flat PCIe spellings populate device and transfer history, including a real zero', async ()=>{
  const {originalDashboard}=await import('../server/monitor-dashboard.mjs');
  const inventory={...hardware,gpus:[hardware.gpus[0]]};
  for (const prefix of ['gpu_pcie_','pcie_']) {
    const a=model('a');
    Object.assign(a.metrics.hardware,{
      [prefix+'rx_mb']:240,[prefix+'gen']:4,[prefix+'gen_max']:5,[prefix+'width']:16,
    });
    a.metrics.history[prefix+'rx_mb']=[0,null,240];
    const native=nativeMonitorData({instances:[a]},inventory);
    assert.deepEqual(native.history.map(s=>s.gpus[0].pcieRxMbs),[0,null,240]);
    const original=originalDashboard({...a.metrics,engine:{}},inventory,{context:{},hardware:{},history:[],telemetry:{}});
    for (const data of [native,original]) {
      const [gpu]=data.hardware.gpus;
      assert.deepEqual([gpu.pcieGen,gpu.pcieGenMax,gpu.pcieWidth,gpu.pcieRxMbs],[4,5,16,240]);
      assert.equal(data.hardware.pcieRxMbs,240);
      assert.deepEqual(data.history.map(s=>s.pcieRxMbs),[0,null,240]);
    }
  }
});
