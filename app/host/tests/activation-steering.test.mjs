import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import {resolve,join} from 'node:path';
import {readFileSync,writeFileSync} from 'node:fs';
import {nativeFixture,finishJob} from './helpers/native-fixture.mjs';
import {projectionVectorPath,probeRefusalProjection} from '../server/refusal-projection.mjs';
import {validateSteering,steeringArgs,probeDenseSteering,admitSteering} from '../server/activation-steering.mjs';
const path=projectionVectorPath(resolve(import.meta.dirname,'../../../terminal'));
const v={enabled:true,path,start:4,end:44,scale:-0.5,mode:'add'};
const model='iq2_xs';
const probe=()=>({project:true});
test('save → launch-only arguments, no spill to the other model, disable',async()=>{
 const f=nativeFixture({packaged:true,refusalCapabilityProbe:probe});
 try {
  await f.control.refresh(true);
  assert.equal(f.control.settings(model).values.activation_steering.enabled,false);
  const save=x=>f.control.saveChecked(model,{values:{activation_steering:x}});
  const saved=await save(v);
  assert.equal(saved.activationSteering.supported,true);
  assert.deepEqual(saved.values.activation_steering,v);
  assert.equal(saved.values.args.includes('--cvec-mode'),false);
  assert.equal(f.control.settings('iq3_s').values.activation_steering.enabled,false);
  const launch=async()=>{const job=await finishJob(f.control,f.control.operation('load',{model,vision:'no'}).id);assert.equal(job.state,'done',job.summary);return JSON.parse(readFileSync(f.launchConfigs.at(-1),'utf8'));};
  const cfg=await launch();assert.deepEqual(cfg.args.slice(-9),steeringArgs(v));assert.match(cfg.ui_steering_sha256,/^[a-f0-9]{64}$/);
  await save({...v,enabled:false});assert.equal((await launch()).args.includes('--cvec-mode'),false);
  const bad=join(f.repo,'bad.gguf');writeFileSync(bad,'GGUF');
  await assert.rejects(save({...v,path:bad}),/GGUF/);
  assert.throws(()=>f.control.operation('load',{model,values:{activation_steering:v,args:['--cvec-mode=add']}}),/manual/);
 } finally {await f.cleanup();}
});
test('reject malformed steering, conflicting preset, unavailable engine',()=>{
 for(const patch of [{start:0},{end:3},{start:1.5},{scale:NaN},{scale:0},{enabled:1},{mode:'x'},{path:'a.gguf'},{path:path+',x.gguf'}])assert.throws(()=>validateSteering({...v,...patch}));
 const ctx={family:'qwen',policy:{id:'q38'},probe,exe:'runner'};
 for(const config of [{refusal_direction_removal:true},{refusal_projection:true},{user_args:['--control-vector','x']},{backend:'prism'}])assert.throws(()=>admitSteering({...config,activation_steering:v},ctx));
 assert.throws(()=>admitSteering({activation_steering:v},{...ctx,probe:()=>null}));
});
test('independent Dense help contract, trunk excludes MTP, bundled width rejected',()=>{
 const cfg={arch:'qwen38_dense',native_runner:'qwen38_dense',backend:'cuda',args:['--model',path],activation_steering:{...v,start:1,end:2}};
 const help='strata-q38 own-native CUDA\n--serve\n--control-vector-scaled FILE:SCALE --control-vector-layer-range START END (1-based inclusive, default: all trunk layers) --cvec-mode project|add --cvec-dir per-layer\n--inspect';
 for(const [profile,maxLayer,width] of [['q38-9b',32,4096],['q38-27b',64,5120]]){
  const hash=()=> 'a'.repeat(64),run=(_,args)=>({status:0,stdout:args.includes('--help')?help:`GGUF own-native qwen35 dense profile=${profile} layers=${maxLayer} tensors=100 hidden=${width} vocab=100 nextn=1 mtp_tensors=2`});
  assert.equal(probeRefusalProjection('exe',{run,hash}),null);
  const denseProbe=(e,c)=>probeDenseSteering(e,c,{run,hash});
  assert.deepEqual(denseProbe('exe',cfg),{maxLayer,width});
  const ctx={policy:{id:'q38dense'},denseProbe,exe:'exe'};
  assert.throws(()=>admitSteering(cfg,ctx),/GGUF/);
  assert.throws(()=>admitSteering({...cfg,activation_steering:{...v,end:maxLayer+1}},ctx),/trunk/);
  assert.equal(probeDenseSteering('exe',cfg,{hash,run:()=>({status:0,stdout:help.replace('project|add','add|project')})}),null);
 }
});
