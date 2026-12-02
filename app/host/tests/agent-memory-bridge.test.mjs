import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {createAgentMemoryBridge,AGENT_MEMORY_BRIDGE_LIMITS} from '../server/agent-memory-bridge.mjs';
import {createCognitiveMemoryStore} from '../server/cognitive-memory.mjs';

const workspace=resolve('synthetic-workspace-a'),other=resolve('synthetic-workspace-b');
const note=(content='synthetic note')=>({scope:'workspace',workspacePath:workspace,title:'Synthetic',content});
function fixture(options={}) {
  const calls=[];
  const bridge=createAgentMemoryBridge({enabled:()=>true,workspaces:()=>[{id:'a',path:workspace},{id:'b',path:other}],
    recall:args=>{calls.push(args);return [note()];},...options});
  const session=bridge.openSession('runtime-a');
  const args={consent:{read:true,workspace_id:'a',session_id:session},runtimeId:'runtime-a',
    messages:[{role:'user',content:'synthetic question'}],saveSummary:false};
  return {bridge,args,calls};
}

test('bridge is default off and requires explicit turn consent',async()=>{
  const f=fixture({enabled:()=>false});
  assert.equal((await f.bridge.recallForTurn(f.args)).status,'disabled');
  assert.equal(f.calls.length,0);
  for(const consent of [undefined,{...f.args.consent,read:false},{...f.args.consent,root:workspace}])
    await assert.rejects(f.bridge.recallForTurn({...f.args,consent}),{status:400});
  const off=createAgentMemoryBridge({recall:()=>assert.fail('default must not read'),workspaces:()=>[{id:'a',path:workspace}]});
  assert.equal((await off.recallForTurn({...f.args,consent:{...f.args.consent,session_id:off.openSession('runtime-a')}})).status,'disabled');
});

test('only selected workspace notes cross the boundary without touching strength or usage',async()=>{
  let captured;
  const f=fixture({recall:args=>{captured=args;return [note(),{...note('global-secret'),scope:'global'},
    {...note('other-secret'),workspacePath:other},{...note('stale-secret'),stale:true}];}});
  const result=await f.bridge.recallForTurn(f.args);
  assert.equal(result.status,'used');assert.equal(result.count,1);
  assert.match(result.context,/synthetic note/);
  assert.doesNotMatch(result.context,/global-secret|other-secret|stale-secret/);
  assert.deepEqual(captured,{query:'synthetic question',workspacePath:workspace,limit:4,touch:false});
});

test('dialog scope pins workspace and runtime; unknown, expired and evicted sessions cannot read',async()=>{
  let clock=100;
  const f=fixture({now:()=>clock,limits:{...AGENT_MEMORY_BRIDGE_LIMITS,sessions:1,sessionMs:1000}});
  await assert.rejects(f.bridge.recallForTurn({...f.args,consent:{...f.args.consent,workspace_id:'unknown'}}),{status:400});
  await assert.rejects(f.bridge.recallForTurn({...f.args,runtimeId:'runtime-b'}),{status:409});
  await f.bridge.recallForTurn(f.args);
  await assert.rejects(f.bridge.recallForTurn({...f.args,consent:{...f.args.consent,workspace_id:'b'}}),{status:409});
  clock+=1000;
  await assert.rejects(f.bridge.recallForTurn(f.args),{status:409});
  const next=f.bridge.openSession('runtime-a');
  f.bridge.openSession('runtime-a');
  await assert.rejects(f.bridge.recallForTurn({...f.args,consent:{...f.args.consent,session_id:next}}),{status:409});
});

test('separate dialog sessions may select different workspaces without sharing reference results',async()=>{
  const f=fixture({recall:({workspacePath})=>[{...note(workspacePath===workspace?'alpha-only':'beta-only'),workspacePath}]});
  const second=f.bridge.openSession('runtime-a');
  const a=await f.bridge.recallForTurn(f.args);
  const b=await f.bridge.recallForTurn({...f.args,consent:{read:true,workspace_id:'b',session_id:second}});
  assert.match(a.context,/alpha-only/);assert.doesNotMatch(a.context,/beta-only/);
  assert.match(b.context,/beta-only/);assert.doesNotMatch(b.context,/alpha-only/);
});

test('bounded query/reference payload and no bridge data when the message budget is full',async()=>{
  let captured;
  const f=fixture({recall:args=>{captured=args;return Array.from({length:25},()=>note('"\\\n'.repeat(1000)));}});
  const result=await f.bridge.recallForTurn({...f.args,messages:[{role:'user',content:'q'.repeat(16000)}]});
  assert.equal(captured.query.length,512);
  assert.ok(result.context.length<=2400);assert.ok(result.count<=4);
  assert.ok(result.count>0);
  assert.equal((await f.bridge.recallForTurn({...f.args,messages:Array.from({length:32},()=>({role:'user',content:'query'}))})).status,'budget');
  assert.equal((await f.bridge.recallForTurn({...f.args,messages:[{role:'assistant',content:'h'.repeat(65400)},f.args.messages[0]]})).status,'budget');
});

test('provider errors, malformed output, timeout and cancellation are isolated with no private diagnostic reflection',async()=>{
  for(const recall of [()=>{throw new Error('private-diagnostic');},()=>({private:'secret'}),()=>new Promise(()=>{})]) {
    const f=fixture({recall,limits:{...AGENT_MEMORY_BRIDGE_LIMITS,timeoutMs:10}});
    assert.deepEqual(await f.bridge.recallForTurn(f.args),{status:'unavailable',count:0,context:''});
  }
  const abort=new AbortController();
  const f=fixture({recall:()=>new Promise(()=>{})});
  const pending=f.bridge.recallForTurn({...f.args,signal:abort.signal});abort.abort();
  assert.equal((await pending).status,'unavailable');
});

test('real upstream public recall API leaves stored usage unchanged and excludes global/other workspace',async t=>{
  const dataDir=mkdtempSync(join(tmpdir(),'strata-agent-bridge-'));
  const store=createCognitiveMemoryStore({dataDir});
  t.after(()=>{store.close();rmSync(dataDir,{recursive:true,force:true});});
  store.remember({title:'Synthetic rule',content:'Use synthetic naming convention',scope:'workspace',workspacePath:workspace});
  store.remember({title:'Synthetic other',content:'Use synthetic other convention',scope:'workspace',workspacePath:other});
  store.remember({title:'Synthetic global',content:'Use synthetic global convention',scope:'global'});
  const f=fixture({recall:args=>store.recall(args)});
  const before=store.list({workspacePath:workspace});
  const result=await f.bridge.recallForTurn({...f.args,messages:[{role:'user',content:'synthetic naming convention'}]});
  assert.equal(result.status,'used');assert.match(result.context,/Synthetic rule/);
  assert.doesNotMatch(result.context,/Synthetic other|Synthetic global/);
  assert.deepEqual(store.list({workspacePath:workspace}),before);
});
