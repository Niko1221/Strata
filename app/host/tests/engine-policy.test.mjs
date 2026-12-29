import test from 'node:test';
import assert from 'node:assert/strict';
import { createEngineLibrary } from '../server/engine-library.mjs';
import { createControl } from '../server/control-runtime.mjs';

async function fixture(t) {
  const calls = [];
  const selected = {family:'qwen', component:'strata-engine', folder:'a', identity:'a'.repeat(64), version:'1', fits:true, active:true, can_delete:false};
  const candidate = {...selected, folder:'b', identity:'b'.repeat(64), version:'2', active:false, can_use:true, can_delete:true};
  const listing = {policy_version:1, families:[{family:'qwen', engines:[selected, candidate]}]};
  const state = {jobs:[], instances:[], installed:{models:[{model:'m', engineComponent:'strata-engine'}]}};
  const control = {
    engines:async()=>listing,
    useEngine:async args=>calls.push(['use',args]),
    removeEngine:async args=>calls.push(['remove',args]),
    updateCheck:async()=>({engine:{status:'available', offered:{version:'3',manifest_sha256:'c'.repeat(64)},download_bytes:25}}),
  };
  const native = {
    state:()=>state,
    engineJob:(kind,run)=>{void run({},()=>{}); return {kind};},
    operation:(...args)=>{calls.push(args);return {kind:args[0]};},
  };
  const lib=createEngineLibrary({control,native,pollMs:60000});
  t.after(lib.close);
  const review = (await lib.inventory()).body.families[0];
  const body={family:'qwen',folder:'b',identity:candidate.identity,revision:review.revision,policy:'keep',whenIdle:true};
  return {lib,calls,state,listing,body,candidate,review,control};
}

test('queued selection waits through local and external serving, then activates once',async t=>{
  const {lib,calls,state,listing,body,review}=await fixture(t);
  assert.deepEqual(review.models.map(m=>m.id),['m']);
  state.instances.push({status:'ready'});
  const queued=await lib.act('use',body);
  assert.equal(queued.body.queued.version,'2');
  await lib.tick();
  assert.equal((await lib.act('remove',body)).status,409);
  state.instances.length=0;
  listing.serving=true;
  await lib.tick();
  assert.deepEqual(calls,[]);
  listing.serving=false;
  await Promise.all([lib.tick(),lib.tick()]);
  assert.deepEqual(calls,[['use',{family:'qwen',folder:'b',identity:body.identity,policy:'keep',baseline:'a'.repeat(64)}]]);
  assert.equal((await lib.inventory()).body.queued,null);
});

test('a Control without the version policy still switches and deletes by folder, at once or not at all', async t => {
  const {lib,calls,state,listing,body}=await fixture(t);
  delete listing.policy_version;
  for (const engine of listing.families[0].engines) delete engine.identity;
  const {revision}=(await lib.inventory()).body.families[0];
  const old={family:'qwen',folder:'b',revision};
  assert.equal((await lib.act('use',{...old,folder:'../b'})).status,409);
  assert.equal((await lib.act('use',{...old,revision:'stale'})).status,409);
  state.instances.push({status:'ready'});
  assert.equal((await lib.act('use',old)).status,409,'nothing waits in the background');
  assert.equal((await lib.inventory()).body.queued,null);
  state.instances.length=0;
  assert.deepEqual(calls,[]);
  assert.equal((await lib.act('use',old)).status,200);
  assert.equal((await lib.act('remove',old)).status,200);
  assert.deepEqual(calls,[['use',{family:'qwen',folder:'b'}],['remove',{family:'qwen',folder:'b'}]]);
  // With the policy an engine is named by its package identity, never by the folder alone.
  listing.policy_version=1;
  assert.equal((await lib.act('use',{...body,identity:undefined})).status,400);
});

test('a changed package or affected model list invalidates a queued review, cancellation is scoped to the intent',async t=>{
  for (const reason of ['package','model','cancel']) {
    const {lib,calls,state,candidate,body}=await fixture(t);
    state.instances.push({status:'ready'});
    const {queued}=(await lib.act('use',body)).body;
    if(reason==='package') candidate.identity='e'.repeat(64);
    if(reason==='model') state.installed.models.push({model:'other',engineComponent:'strata-engine'});
    if(reason==='cancel') {
      assert.equal((await lib.act('cancel',{id:'wrong'})).status,409);
      assert.equal((await lib.act('cancel',{id:queued.id})).status,200);
    }
    state.instances.length=0;
    await lib.tick();
    const status=(await lib.inventory()).body;
    assert.equal(status.queued,null);
    assert.match(status.notice,/Review|cancelled/);
    assert.deepEqual(calls,[]);
  }
});

test('only one renderer can reserve a switch, including during inventory reads and shutdown',async t=>{
  const {lib,control,state,listing,body,calls}=await fixture(t);
  state.instances.push({status:'ready'});
  listing.reservations=true;
  const started=Promise.withResolvers(), reserved=Promise.withResolvers();
  control.reserveEngine=async(intent,release=false)=>{
    calls.push([intent.id,release]);
    started.resolve();
    await reserved.promise;
  };
  const first=lib.act('use',body);
  const second=lib.act('use',body);
  await started.promise;
  assert.equal((await second).status,409);
  for (const action of ['use','stage','compare','remove']) assert.equal((await lib.act(action,body)).status,409);
  const closing=lib.close();
  reserved.resolve();
  await closing;
  assert.equal((await first).status,409);
  assert.deepEqual(calls,[[calls[0][0],false],[calls[0][0],true]]);
  assert.equal((await lib.inventory()).body.queued,null);
});

test('older Control is read-only, removal rechecks protection, stage uses only the signed offer',async t=>{
  const {lib,listing,candidate,body,calls}=await fixture(t);
  listing.policy_version=undefined;
  assert.equal((await lib.act('use',body)).status,501);
  listing.policy_version=1;
  candidate.can_delete=false;
  assert.equal((await lib.act('remove',body)).status,409);
  assert.equal((await lib.act('stage',body)).status,409);
  const {offers}=(await lib.act('check')).body;
  await lib.act('stage',{...body,identity:offers[0].identity,stopModel:true});
  assert.deepEqual(calls,[['update-engine',{stageEngine:'c'.repeat(64)}]]);
});

test('Control CLI receives exact manifest identities and isolated comparison stays offline',async()=>{
  const calls=[];
  const control=createControl({control:{dir:'/c',python:'/p',cli:'/c/strata.py'},env:{},run:async(args,options)=>{
    calls.push([args,!!options.acquire]);
    return {code:0,json:{ok:true,comparison:{}}};
  }});
  const options={family:'qwen',folder:'engine',identity:'a'.repeat(64)};
  await control.useEngine({...options,policy:'keep'});
  await control.useEngine({...options,policy:'follow'});
  await control.compareEngines({...options,baseline:'b'.repeat(64),modelConfig:'/installed/run.json'});
  assert.ok(calls[0][0].includes('--keep'));
  assert.ok(calls[1][0].includes('--follow'));
  assert.ok(calls[2][0].includes('--compare-with'));
  assert.ok(calls.every(([args,acquire])=>!acquire && args.includes('--expected-id') && args.includes(options.identity)));
});
